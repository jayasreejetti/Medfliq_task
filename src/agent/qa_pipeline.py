"""LangGraph Agentic Clinical Q&A Pipeline grounded in the ICMR Knowledge Graph."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from configs.settings import GEMINI_API_KEY, GROQ_API_KEY, LLM_MODEL, OPENAI_API_KEY
from src.agent.memory import ConversationMemory
from src.agent.tools import ClinicalKGToolbox
from src.kg.store import KnowledgeGraphStore
from src.retrieval.hybrid_retriever import HybridGraphRetriever, RetrievalResult, RetrievedGuideline
from src.retrieval.vector_index import VectorIndex


class AgentState(TypedDict, total=False):
    question: str
    resolved_question: str
    session_id: str
    top_k: int
    intent: str
    tools_used: List[str]
    retrieval: RetrievalResult
    tool_findings: Dict[str, Any]
    answer: str
    citations: List[dict]
    grounding_verified: bool
    verification_notes: List[str]
    llm_provider: str


def _optional_llm_synthesize(prompt: str) -> Optional[tuple[str, str]]:
    """Use Gemini, Groq, or OpenAI if an API key is configured; otherwise return None."""
    if GEMINI_API_KEY:
        try:
            from google import genai

            client = genai.Client(api_key=GEMINI_API_KEY)
            resp = client.models.generate_content(model=LLM_MODEL, contents=prompt)
            if resp and resp.text:
                return resp.text.strip(), f"gemini:{LLM_MODEL}"
        except Exception:
            pass

    if GROQ_API_KEY:
        try:
            from langchain_groq import ChatGroq

            llm = ChatGroq(api_key=GROQ_API_KEY, model="llama-3.3-70b-versatile", temperature=0.1)
            msg = llm.invoke(prompt)
            if msg and msg.content:
                return str(msg.content).strip(), "groq:llama-3.3-70b-versatile"
        except Exception:
            pass

    if OPENAI_API_KEY:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=OPENAI_API_KEY)
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}],
            )
            txt = resp.choices[0].message.content
            if txt:
                return txt.strip(), "openai:gpt-4o-mini"
        except Exception:
            pass

    return None


def _build_llm_prompt(question: str, intent: str, primary: RetrievedGuideline, secondary: List[RetrievedGuideline], tool_findings: dict) -> str:
    context_blocks = []
    for g in [primary] + secondary[:2]:
        lines = [
            f"### {g.condition_name} (Specialty: {g.specialty} | Source: {g.doc_title}, {g.edition}, pp.{g.page_start}-{g.page_end} | ICD: {', '.join(g.icd_codes) or 'N/A'})"
        ]
        if g.medications:
            lines.append(f"Medications in KG: {', '.join(g.medications[:15])}")
        if g.dosage_regimens:
            lines.append(f"Dosage Regimens in KG: {'; '.join(g.dosage_regimens[:10])}")
        if g.investigations:
            lines.append(f"Investigations in KG: {', '.join(g.investigations[:12])}")
        if g.thresholds:
            lines.append(f"Clinical Thresholds in KG: {'; '.join(g.thresholds[:10])}")
        for sec_name, st_list in list(g.sections.items())[:8]:
            lines.append(f"**{sec_name}:**")
            for st in st_list[:6]:
                lines.append(f"  - [p.{st['page_number']}] {st['text']}")
        context_blocks.append("\n".join(lines))

    return (
        "You are an evidence-based Clinical Decision Support AI grounded strictly in official Indian Council of Medical Research (ICMR) Standard Treatment Workflows (STWs) and clinical guidelines.\n"
        "Answer the clinical question accurately using ONLY the provided ICMR Knowledge Graph evidence below. "
        "Include exact drug regimens, diagnostic criteria, investigations, targets/thresholds, and red flags when present, and cite the exact ICMR guideline title, edition, and page numbers.\n\n"
        f"Question: {question}\n"
        f"Detected Clinical Intent: {intent}\n\n"
        "Retrieved ICMR Knowledge Graph Subgraph:\n"
        + "\n\n".join(context_blocks)
    )


def _deterministic_clinical_synthesis(
    question: str,
    intent: str,
    guidelines: List[RetrievedGuideline],
    tool_findings: Dict[str, Any],
) -> str:
    """Zero-hallucination clinical synthesis directly from verified ICMR KG subgraph."""
    if not guidelines:
        return (
            "No matching ICMR Standard Treatment Workflow or clinical guideline was found for this query. "
            "Try specifying the clinical condition, symptom, drug, or ICD code."
        )

    primary = guidelines[0]
    parts: List[str] = []

    icd_str = f" | **ICD:** {', '.join(primary.icd_codes)}" if primary.icd_codes else ""
    parts.append(
        f"### Primary ICMR Guideline: {primary.condition_name}\n"
        f"- **Specialty:** {primary.specialty}{icd_str}\n"
        f"- **Source:** {primary.doc_title} (*{primary.edition}*, pp. {primary.page_start}–{primary.page_end})"
    )

    # Highlight direct statement matches from BM25/KG if relevant
    q_tokens = {
        t
        for t in re.findall(r"[a-z0-9]{3,}", question.lower())
        if t not in {"what", "when", "which", "how", "the", "for", "and", "with", "icmr", "guideline", "guidelines", "treatment", "management"}
    }

    scored_stmts: List[tuple[int, int, str, str]] = []
    for sec_name, st_list in primary.sections.items():
        for st in st_list:
            txt = st["text"]
            low = txt.lower()
            overlap = sum(1 for t in q_tokens if t in low)
            # Bonus if section category matches intent
            cat = st.get("category", "")
            intent_bonus = 0
            if intent == "pharmacotherapy" and cat in ("Pharmacotherapy", "Management"):
                intent_bonus = 3
            elif intent == "investigations" and cat in ("Investigations",):
                intent_bonus = 3
            elif intent == "diagnosis" and cat in ("Diagnosis & Clinical Features", "Risk Factors & Etiology"):
                intent_bonus = 3
            elif intent == "monitoring" and cat in ("Monitoring & Targets",):
                intent_bonus = 3
            elif intent == "red_flags" and cat in ("Red Flags & Referral", "Complications & Cautions"):
                intent_bonus = 3
            elif intent == "lifestyle" and cat in ("Lifestyle & Prevention",):
                intent_bonus = 3
            scored_stmts.append((overlap + intent_bonus, st["page_number"], sec_name, txt))

    scored_stmts.sort(key=lambda x: x[0], reverse=True)

    # Structured section breakdown (preserve diverse section coverage)
    section_buckets: Dict[str, List[str]] = {}
    for _, pg, sec_name, txt in scored_stmts[:50]:
        entry = f"{txt} *(p. {pg})*"
        section_buckets.setdefault(sec_name, [])
        if entry not in section_buckets[sec_name] and len(section_buckets[sec_name]) < 5:
            section_buckets[sec_name].append(entry)
        if len(section_buckets) >= 7 and all(len(v) >= 3 for v in list(section_buckets.values())[:5]):
            break

    parts.append("\n#### Key Guideline Recommendations")
    for sec_name, items in list(section_buckets.items())[:7]:
        parts.append(f"**{sec_name}:**")
        for item in items:
            parts.append(f"- {item}")

    # Knowledge Graph entity summary
    kg_facts: List[str] = []
    if primary.medications:
        kg_facts.append(f"- **Recommended / Mentioned Medications:** {', '.join(primary.medications[:14])}")
    if primary.dosage_regimens:
        kg_facts.append(f"- **Dosage Regimens:** {'; '.join(primary.dosage_regimens[:8])}")
    if primary.investigations:
        kg_facts.append(f"- **Diagnostic Investigations:** {', '.join(primary.investigations[:12])}")
    if primary.thresholds:
        kg_facts.append(f"- **Clinical Thresholds & Targets:** {'; '.join(primary.thresholds[:8])}")
    if tool_findings.get("red_flags_statements"):
        kg_facts.append(f"- **Red Flags / Monitoring Highlights:** {'; '.join(tool_findings['red_flags_statements'][:4])}")

    if kg_facts:
        parts.append("\n#### Knowledge Graph Clinical Entities")
        parts.extend(kg_facts)

    if len(guidelines) > 1:
        parts.append("\n#### Related ICMR Guidelines & Cross-References")
        for alt in guidelines[1:4]:
            alt_icd = f" ({', '.join(alt.icd_codes)})" if alt.icd_codes else ""
            parts.append(
                f"- **{alt.condition_name}**{alt_icd} — *{alt.specialty}*, {alt.doc_title} ({alt.edition}, pp. {alt.page_start}–{alt.page_end})"
            )

    if primary.related_conditions:
        parts.append(f"\n**Linked Conditions in KG:** {', '.join(primary.related_conditions[:6])}")

    return "\n".join(parts)


class ClinicalQAPipeline:
    """LangGraph-orchestrated Knowledge Graph Clinical Q&A Pipeline."""

    def __init__(
        self,
        kg: Optional[KnowledgeGraphStore] = None,
        vector_index: Optional[VectorIndex] = None,
    ) -> None:
        self.kg = kg or KnowledgeGraphStore()
        self.vector_index = vector_index or VectorIndex()
        self.vector_index.load()
        self.retriever = HybridGraphRetriever(self.kg, self.vector_index)
        self.toolbox = ClinicalKGToolbox(self.kg, self.retriever)
        self.memory = ConversationMemory()
        self.app = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("plan_and_contextualize", self._node_plan)
        workflow.add_node("retrieve_kg_subgraph", self._node_retrieve)
        workflow.add_node("synthesize_answer", self._node_synthesize)
        workflow.add_node("verify_citations", self._node_verify)

        workflow.set_entry_point("plan_and_contextualize")
        workflow.add_edge("plan_and_contextualize", "retrieve_kg_subgraph")
        workflow.add_edge("retrieve_kg_subgraph", "synthesize_answer")
        workflow.add_edge("synthesize_answer", "verify_citations")
        workflow.add_edge("verify_citations", END)
        return workflow.compile()

    def _node_plan(self, state: AgentState) -> AgentState:
        q = state["question"]
        sid = state.get("session_id", "default")
        resolved = self.memory.resolve_followup(q, sid)
        return {
            "resolved_question": resolved,
            "tools_used": ["memory.resolve_followup"],
        }

    def _node_retrieve(self, state: AgentState) -> AgentState:
        resolved = state["resolved_question"]
        top_k = state.get("top_k", 4)
        tools_used = list(state.get("tools_used", []))

        res = self.toolbox.retrieve_guidelines(resolved, top_k=top_k)
        tools_used.append("hybrid_graph_retriever.retrieve")

        tool_findings: Dict[str, Any] = {}
        if res.guidelines:
            cid = res.guidelines[0].condition_id
            if res.intent == "pharmacotherapy":
                tool_findings["pharmacotherapy"] = self.toolbox.lookup_pharmacotherapy(cid)
                tools_used.append("kg_toolbox.lookup_pharmacotherapy")
            elif res.intent == "investigations":
                tool_findings["investigations"] = self.toolbox.lookup_investigations(cid)
                tools_used.append("kg_toolbox.lookup_investigations")
            elif res.intent in ("red_flags", "monitoring"):
                rf = self.toolbox.lookup_thresholds_and_red_flags(cid)
                tool_findings["red_flags_statements"] = rf["statements"]
                tools_used.append("kg_toolbox.lookup_thresholds_and_red_flags")

        return {
            "intent": res.intent,
            "retrieval": res,
            "tool_findings": tool_findings,
            "tools_used": tools_used,
        }

    def _node_synthesize(self, state: AgentState) -> AgentState:
        res: RetrievalResult = state["retrieval"]
        tool_findings = state.get("tool_findings", {})
        answer = ""
        provider = "deterministic-kg-synthesizer"

        if res.guidelines:
            prompt = _build_llm_prompt(
                state["resolved_question"],
                res.intent,
                res.guidelines[0],
                res.guidelines[1:],
                tool_findings,
            )
            llm_out = _optional_llm_synthesize(prompt)
            if llm_out:
                answer, provider = llm_out

        if not answer:
            answer = _deterministic_clinical_synthesis(
                state["resolved_question"],
                res.intent,
                res.guidelines,
                tool_findings,
            )

        citations = [
            {
                "condition_id": g.condition_id,
                "condition": g.condition_name,
                "specialty": g.specialty,
                "doc_title": g.doc_title,
                "doc_filename": g.doc_filename,
                "edition": g.edition,
                "pages": f"{g.page_start}-{g.page_end}",
                "icd_codes": g.icd_codes,
                "score": g.score,
            }
            for g in res.guidelines
        ]
        return {
            "answer": answer,
            "citations": citations,
            "llm_provider": provider,
        }

    def _node_verify(self, state: AgentState) -> AgentState:
        res: RetrievalResult = state["retrieval"]
        citations = state.get("citations", [])
        notes: List[str] = []
        verified = True

        if not citations:
            verified = False
            notes.append("No matching ICMR guideline nodes retrieved.")
        else:
            for c in citations:
                node = self.kg.get_node(c["condition_id"])
                if not node:
                    verified = False
                    notes.append(f"Missing KG node for {c['condition_id']}")
            if verified:
                notes.append(
                    f"Verified {len(citations)} ICMR guideline citation(s) across {res.seed_nodes_visited} KG seed nodes."
                )

        # Save turn to conversation memory
        top_cond = citations[0]["condition"] if citations else ""
        top_spec = citations[0]["specialty"] if citations else ""
        self.memory.record_turn(
            session_id=state.get("session_id", "default"),
            question=state["question"],
            resolved_question=state["resolved_question"],
            top_condition=top_cond,
            specialty=top_spec,
            answer_summary=state.get("answer", ""),
        )

        return {
            "grounding_verified": verified,
            "verification_notes": notes,
        }

    def ask(self, question: str, session_id: str = "default", top_k: int = 4) -> dict:
        """Run the full LangGraph Clinical Q&A workflow for a user question."""
        out = self.app.invoke(
            {
                "question": question,
                "session_id": session_id,
                "top_k": top_k,
            }
        )
        res: RetrievalResult = out["retrieval"]
        return {
            "question": question,
            "resolved_question": out["resolved_question"],
            "intent": out["intent"],
            "answer": out["answer"],
            "citations": out["citations"],
            "extracted_entities": res.extracted_entities,
            "traversal_paths": res.traversal_paths,
            "seed_nodes_visited": res.seed_nodes_visited,
            "tools_used": out["tools_used"],
            "llm_provider": out["llm_provider"],
            "grounding_verified": out["grounding_verified"],
            "verification_notes": out["verification_notes"],
            "primary_guideline_details": (
                {
                    "condition_id": res.guidelines[0].condition_id,
                    "medications": res.guidelines[0].medications,
                    "dosage_regimens": res.guidelines[0].dosage_regimens,
                    "investigations": res.guidelines[0].investigations,
                    "symptoms": res.guidelines[0].symptoms,
                    "thresholds": res.guidelines[0].thresholds,
                    "related_conditions": res.guidelines[0].related_conditions,
                }
                if res.guidelines
                else {}
            ),
        }

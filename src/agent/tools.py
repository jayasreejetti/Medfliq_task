"""Agentic clinical Knowledge Graph tools."""

from __future__ import annotations

from typing import Dict, List

from src.kg.store import KnowledgeGraphStore
from src.retrieval.hybrid_retriever import HybridGraphRetriever, RetrievalResult


class ClinicalKGToolbox:
    """Encapsulates structured Knowledge Graph tools invoked by the LangGraph agent."""

    def __init__(self, kg: KnowledgeGraphStore, retriever: HybridGraphRetriever) -> None:
        self.kg = kg
        self.retriever = retriever

    def retrieve_guidelines(self, query: str, top_k: int = 4) -> RetrievalResult:
        """Primary hybrid Graph-RAG tool: fetches relevant ICMR workflows & KG subgraphs."""
        return self.retriever.retrieve(query, top_k_conditions=top_k)

    def lookup_pharmacotherapy(self, condition_id: str) -> Dict[str, List[str]]:
        """Traverse Condition -> RECOMMENDS_DRUG & HAS_DOSAGE_REGIMEN & Pharmacotherapy statements."""
        sub = self.kg.expand_condition_subgraph(
            condition_id,
            section_categories=("Pharmacotherapy", "Management", "Complications & Cautions"),
            max_statements=20,
        )
        if not sub:
            return {"medications": [], "dosage_regimens": [], "statements": []}
        stmts = []
        for sec_stmts in sub["sections"].values():
            stmts.extend(s["text"] for s in sec_stmts)
        return {
            "medications": sub["medications"],
            "dosage_regimens": sub["dosage_regimens"],
            "statements": stmts[:15],
        }

    def lookup_investigations(self, condition_id: str) -> Dict[str, List[str]]:
        """Traverse Condition -> REQUIRES_INVESTIGATION & Investigations sections."""
        sub = self.kg.expand_condition_subgraph(
            condition_id,
            section_categories=("Investigations", "Diagnosis & Clinical Features"),
            max_statements=20,
        )
        if not sub:
            return {"investigations": [], "statements": []}
        stmts = []
        for sec_stmts in sub["sections"].values():
            stmts.extend(s["text"] for s in sec_stmts)
        return {
            "investigations": sub["investigations"],
            "statements": stmts[:15],
        }

    def lookup_thresholds_and_red_flags(self, condition_id: str) -> Dict[str, List[str]]:
        """Traverse Condition -> HAS_THRESHOLD & Red Flags / Monitoring sections."""
        sub = self.kg.expand_condition_subgraph(
            condition_id,
            section_categories=("Red Flags & Referral", "Monitoring & Targets", "Complications & Cautions"),
            max_statements=20,
        )
        if not sub:
            return {"thresholds": [], "statements": []}
        stmts = []
        for sec_stmts in sub["sections"].values():
            stmts.extend(s["text"] for s in sec_stmts)
        return {
            "thresholds": sub["thresholds"],
            "statements": stmts[:15],
        }

    def lookup_entity_conditions(self, entity_name: str, limit: int = 8) -> List[dict]:
        """Find all ICMR conditions connected to a given drug, investigation, symptom, or pathogen."""
        hits = self.kg.fts_search(
            entity_name,
            limit=3,
            node_types=("Medication", "Investigation", "Symptom", "Pathogen", "ICDCode"),
        )
        out = []
        seen = set()
        for nid, _ in hits:
            for src, _, _ in self.kg.graph.in_edges(nid, data=True):
                nd = self.kg.graph.nodes[src]
                if nd.get("node_type") == "Condition" and src not in seen:
                    seen.add(src)
                    out.append(
                        {
                            "condition_id": src,
                            "condition": nd["label"],
                            "specialty": nd["specialty"],
                            "doc_title": nd["doc_title"],
                            "edition": nd["edition"],
                        }
                    )
                    if len(out) >= limit:
                        return out
        return out

"""Hybrid Graph-RAG Retriever: combines Entity Linking, FAISS Dense Retrieval, SQLite FTS5 BM25, and 2-hop KG Traversal."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.kg.entity_extractor import extract_entities
from src.kg.store import KnowledgeGraphStore
from src.retrieval.vector_index import VectorIndex

CLINICAL_ACRONYMS: Dict[str, str] = {
    "htn": "hypertension",
    "dm": "diabetes mellitus",
    "t2dm": "diabetes mellitus type 2",
    "t1dm": "diabetes mellitus type 1",
    "dka": "diabetic ketoacidosis",
    "af": "atrial fibrillation",
    "aki": "acute kidney injury",
    "ckd": "chronic kidney disease",
    "uti": "urinary tract infection",
    "pph": "postpartum haemorrhage",
    "copd": "chronic obstructive pulmonary",
    "stemi": "stemi acute coronary",
    "nstemi": "nstemi unstable angina",
    "cad": "coronary artery disease",
    "hf": "heart failure",
    "tb": "tuberculosis",
    "tbm": "tubercular meningitis",
    "eptb": "extrapulmonary tuberculosis",
    "att": "antitubercular therapy",
    "ntep": "national tb elimination programme",
    "sam": "severe acute malnutrition",
    "aes": "acute encephalitis syndrome",
    "cro": "carbapenem resistant organisms",
    "cadr": "cutaneous adverse drug reactions",
    "oa": "osteoarthritis",
    "arf": "acute rheumatic fever",
    "gi": "gastrointestinal",
    "bph": "urinary retention",
    "bp": "blood pressure",
    "sbp": "systolic blood pressure",
    "dbp": "diastolic blood pressure",
    "amr": "antimicrobial resistance",
    "cap": "community acquired pneumonia",
    "hap": "hospital acquired pneumonia",
}

INTENT_SECTION_PRIORITY: Dict[str, Tuple[str, ...]] = {
    "pharmacotherapy": ("Pharmacotherapy", "Management", "Complications & Cautions"),
    "diagnosis": ("Diagnosis & Clinical Features", "Risk Factors & Etiology", "Investigations"),
    "investigations": ("Investigations", "Diagnosis & Clinical Features"),
    "monitoring": ("Monitoring & Targets", "Management", "Lifestyle & Prevention"),
    "red_flags": ("Red Flags & Referral", "Complications & Cautions", "Management"),
    "lifestyle": ("Lifestyle & Prevention", "Monitoring & Targets", "Management"),
    "general": (
        "Diagnosis & Clinical Features",
        "Investigations",
        "Pharmacotherapy",
        "Management",
        "Monitoring & Targets",
        "Red Flags & Referral",
        "Lifestyle & Prevention",
    ),
}


def expand_clinical_query(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9\-]+", query)
    extras = []
    for tok in tokens:
        low = tok.lower()
        if low in CLINICAL_ACRONYMS and CLINICAL_ACRONYMS[low] not in query.lower():
            extras.append(CLINICAL_ACRONYMS[low])
    return f"{query} {' '.join(extras)}".strip() if extras else query


def detect_query_intent(query: str) -> str:
    q = query.lower()
    if any(k in q for k in ("drug", "medicine", "medication", "dose", "dosage", "regimen", "antibiotic", "antimicrobial", "first-line", "first line", "pharmacotherapy", "treat", "therapy", "prescribe", "tablet", "injection")):
        return "pharmacotherapy"
    if any(k in q for k in ("red flag", "refer", "referral", "emergency", "urgency", "hospitalize", "admit", "danger sign", "icu")):
        return "red_flags"
    if any(k in q for k in ("test", "investigation", "workup", "work-up", "lab", "imaging", "scan", "biopsy", "culture", "x-ray", "ecg", "echo", "diagnostic test")):
        return "investigations"
    if any(k in q for k in ("target", "goal", "monitor", "follow up", "follow-up", "hba1c", "bp target", "cutoff", "cut-off", "threshold")):
        return "monitoring"
    if any(k in q for k in ("diagnos", "criteria", "symptom", "sign", "suspect", "present", "clinical feature", "risk factor", "when to")):
        return "diagnosis"
    if any(k in q for k in ("lifestyle", "diet", "salt", "exercise", "bmi", "prevent", "counsel")):
        return "lifestyle"
    return "general"


def _edition_boost(edition: str) -> float:
    ed = (edition or "").lower()
    if "2026" in ed:
        return 1.25
    if "2025" in ed:
        return 1.18
    if "2024" in ed:
        return 1.12
    if "2022" in ed:
        return 1.06
    return 1.0


@dataclass
class RetrievedGuideline:
    condition_id: str
    condition_name: str
    specialty: str
    doc_title: str
    doc_filename: str
    edition: str
    page_start: int
    page_end: int
    score: float
    icd_codes: List[str] = field(default_factory=list)
    matched_evidence: List[dict] = field(default_factory=list)
    medications: List[str] = field(default_factory=list)
    dosage_regimens: List[str] = field(default_factory=list)
    investigations: List[str] = field(default_factory=list)
    symptoms: List[str] = field(default_factory=list)
    thresholds: List[str] = field(default_factory=list)
    sections: Dict[str, List[dict]] = field(default_factory=dict)
    related_conditions: List[str] = field(default_factory=list)


@dataclass
class RetrievalResult:
    query: str
    expanded_query: str
    intent: str
    extracted_entities: dict
    guidelines: List[RetrievedGuideline]
    seed_nodes_visited: int
    traversal_paths: List[str]


class HybridGraphRetriever:
    """Multi-channel Graph-RAG retriever over the ICMR Knowledge Graph."""

    def __init__(self, kg: KnowledgeGraphStore, vector_index: VectorIndex) -> None:
        self.kg = kg
        self.vector_index = vector_index
        self._conditions = self.kg.get_condition_nodes(limit=1000)

    def _find_parent_conditions(self, node_id: str) -> List[str]:
        """Resolve any KG node (Statement, Section, Entity, Condition) up to Condition node(s)."""
        nd = self.kg.get_node(node_id)
        if not nd:
            return []
        ntype = nd["node_type"]
        if ntype == "Condition":
            return [node_id]
        if ntype == "Section":
            return [
                src
                for src, _, ed in self.kg.graph.in_edges(node_id, data=True)
                if ed.get("relation") == "HAS_SECTION"
            ]
        if ntype == "ClinicalStatement":
            conds = []
            for sec_id, _, ed in self.kg.graph.in_edges(node_id, data=True):
                if ed.get("relation") == "CONTAINS_STATEMENT":
                    for c_id, _, ced in self.kg.graph.in_edges(sec_id, data=True):
                        if ced.get("relation") == "HAS_SECTION":
                            conds.append(c_id)
            return conds
        # Entity nodes: ICDCode, Medication, DosageRegimen, Investigation, Symptom, Pathogen, ClinicalThreshold
        conds = [
            src
            for src, _, ed in self.kg.graph.in_edges(node_id, data=True)
            if self.kg.graph.nodes[src].get("node_type") == "Condition"
        ]
        return conds[:12]

    def retrieve(self, query: str, top_k_conditions: int = 4) -> RetrievalResult:
        expanded = expand_clinical_query(query)
        intent = detect_query_intent(query)
        q_entities = extract_entities(expanded)

        cond_scores: Dict[str, float] = defaultdict(float)
        cond_evidence: Dict[str, List[dict]] = defaultdict(list)
        traversal_paths: List[str] = []
        visited_seeds = set()

        # Channel 1: Direct Condition Title & ICD Matching
        q_low = expanded.lower()
        q_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", q_low) if t not in {"what", "when", "which", "how", "the", "for", "and", "with", "icmr", "guideline", "guidelines", "treatment", "management", "patient", "adults", "children"}}
        for c in self._conditions:
            clabel = c["label"].lower()
            clabel_tokens = set(re.findall(r"[a-z0-9]{3,}", clabel))
            if not clabel_tokens:
                continue
            overlap = len(q_tokens & clabel_tokens)
            # Exact phrase match boost
            if len(clabel) >= 5 and clabel in q_low:
                cond_scores[c["id"]] += 4.5
                traversal_paths.append(f"TitleMatch -> {c['label']} ({c['edition']})")
            elif overlap > 0:
                jaccard = overlap / len(clabel_tokens)
                cond_scores[c["id"]] += 1.6 * jaccard + 0.35 * overlap

        # Channel 2: Dense FAISS Semantic Search
        vec_hits = self.vector_index.search(expanded, top_k=30)
        for rank, (nid, sim) in enumerate(vec_hits):
            visited_seeds.add(nid)
            rrf = 1.0 / (25 + rank)
            for cid in self._find_parent_conditions(nid):
                cond_scores[cid] += (rrf * 18.0) + max(0.0, sim) * 0.65
                nd = self.kg.get_node(nid)
                if nd and nd["node_type"] in ("Section", "DosageRegimen", "ClinicalThreshold"):
                    cond_evidence[cid].append(
                        {"source": "semantic", "node_id": nid, "type": nd["node_type"], "text": nd["text"], "page": nd["page_number"], "score": round(sim, 3)}
                    )

        # Channel 3: SQLite FTS5 BM25 Search across ALL 34k nodes (including ClinicalStatements)
        fts_hits = self.kg.fts_search(expanded, limit=45)
        for rank, (nid, bm25_score) in enumerate(fts_hits):
            visited_seeds.add(nid)
            rrf = 1.0 / (20 + rank)
            nd = self.kg.get_node(nid)
            for cid in self._find_parent_conditions(nid):
                cond_scores[cid] += rrf * 20.0
                if nd and nd["node_type"] in ("ClinicalStatement", "DosageRegimen", "ClinicalThreshold", "Section"):
                    cond_evidence[cid].append(
                        {"source": "bm25_kg", "node_id": nid, "type": nd["node_type"], "text": nd["text"], "page": nd["page_number"], "score": round(bm25_score, 3)}
                    )

        # Channel 4: Biomedical Entity Graph Linking
        entity_labels = (
            list(q_entities.medications)
            + list(q_entities.investigations)
            + list(q_entities.symptoms)
            + list(q_entities.pathogens)
        )
        for ent_label in entity_labels:
            ent_hits = self.kg.fts_search(ent_label, limit=3, node_types=("Medication", "Investigation", "Symptom", "Pathogen"))
            for nid, _ in ent_hits:
                visited_seeds.add(nid)
                nd = self.kg.get_node(nid)
                if nd and nd["label"].lower() == ent_label.lower():
                    traversal_paths.append(f"Entity({nd['node_type']}:{nd['label']}) -[:LINKED]-> Conditions")
                    for cid in self._find_parent_conditions(nid):
                        cond_scores[cid] += 0.55

        # Apply edition recency boost & down-weight generic overview chapters
        ranked_conditions: List[Tuple[str, float]] = []
        for cid, raw_score in cond_scores.items():
            cnode = self.kg.get_node(cid)
            if not cnode:
                continue
            mult = _edition_boost(cnode.get("edition", ""))
            lbl_low = cnode["label"].lower()
            if "overview" in lbl_low or "volume i" in lbl_low or "volume iii" in lbl_low or "volume iv" in lbl_low:
                mult *= 0.45
            ranked_conditions.append((cid, raw_score * mult))

        ranked_conditions.sort(key=lambda x: x[1], reverse=True)

        # Expand top-K Condition subgraphs with intent-aware section filtering
        priority_cats = INTENT_SECTION_PRIORITY.get(intent, INTENT_SECTION_PRIORITY["general"])
        guidelines: List[RetrievedGuideline] = []

        for cid, score in ranked_conditions[:top_k_conditions]:
            sub = self.kg.expand_condition_subgraph(cid, max_statements=36)
            if not sub:
                continue
            cnode = sub["condition"]
            # Re-order sections according to clinical intent
            ordered_sections: Dict[str, List[dict]] = {}
            for cat in priority_cats:
                for sec_name, st_list in sub["sections"].items():
                    if st_list and st_list[0]["category"] == cat and sec_name not in ordered_sections:
                        ordered_sections[sec_name] = st_list
            for sec_name, st_list in sub["sections"].items():
                if sec_name not in ordered_sections:
                    ordered_sections[sec_name] = st_list

            # Also pull direct FTS ClinicalStatements inside this condition for exact answer precision
            cond_fts = [
                ev
                for ev in cond_evidence.get(cid, [])
                if ev["type"] in ("ClinicalStatement", "DosageRegimen", "ClinicalThreshold")
            ]
            # Deduplicate matched evidence
            seen_txt = set()
            dedup_ev = []
            for ev in cond_fts:
                if ev["text"] not in seen_txt:
                    seen_txt.add(ev["text"])
                    dedup_ev.append(ev)

            # Related conditions via KG edges
            related = []
            for _, tgt, ed in self.kg.graph.out_edges(cid, data=True):
                if ed.get("relation") in ("RELATED_CONDITION", "RELATED_EDITION"):
                    related.append(self.kg.graph.nodes[tgt]["label"])

            meta_json = {}
            row = self.kg.conn.execute("SELECT metadata_json FROM nodes WHERE id = ?", (cid,)).fetchone()
            if row:
                import json
                meta_json = json.loads(row["metadata_json"] or "{}")

            guidelines.append(
                RetrievedGuideline(
                    condition_id=cid,
                    condition_name=cnode["label"],
                    specialty=cnode["specialty"],
                    doc_title=cnode["doc_title"],
                    doc_filename=cnode["doc_filename"],
                    edition=cnode["edition"],
                    page_start=meta_json.get("page_start", cnode["page_number"]),
                    page_end=meta_json.get("page_end", cnode["page_number"]),
                    score=round(score, 4),
                    icd_codes=sub["icd_codes"],
                    matched_evidence=dedup_ev[:10],
                    medications=sub["medications"],
                    dosage_regimens=sub["dosage_regimens"],
                    investigations=sub["investigations"],
                    symptoms=sub["symptoms"],
                    thresholds=sub["thresholds"],
                    sections=ordered_sections,
                    related_conditions=sorted(set(related)),
                )
            )
            traversal_paths.append(
                f"Condition({cnode['label']}) -> {len(ordered_sections)} sections, {len(sub['medications'])} drugs, {len(sub['investigations'])} tests"
            )

        return RetrievalResult(
            query=query,
            expanded_query=expanded,
            intent=intent,
            extracted_entities={
                "medications": sorted(q_entities.medications),
                "investigations": sorted(q_entities.investigations),
                "symptoms": sorted(q_entities.symptoms),
                "pathogens": sorted(q_entities.pathogens),
                "thresholds": sorted(q_entities.thresholds),
            },
            guidelines=guidelines,
            seed_nodes_visited=len(visited_seeds),
            traversal_paths=traversal_paths[:15],
        )

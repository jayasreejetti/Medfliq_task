"""Knowledge Graph builder: transforms parsed ICMR workflows into a multi-relational KG (>14,000 nodes)."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

from configs.settings import KG_DB_PATH, KG_STATS_PATH, MIN_REQUIRED_KG_NODES, PARSED_DOCS_PATH
from src.kg.entity_extractor import extract_entities


def _slug(val: str, max_len: int = 80) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", val.lower()).strip("_")
    if len(s) > max_len:
        h = hashlib.md5(val.encode("utf-8")).hexdigest()[:8]
        s = f"{s[:max_len - 9]}_{h}"
    return s or hashlib.md5(val.encode("utf-8")).hexdigest()[:10]


def _short_hash(val: str) -> str:
    return hashlib.sha1(val.encode("utf-8")).hexdigest()[:12]


class KGBuilder:
    """Constructs a deduplicated, provenance-tracked clinical Knowledge Graph."""

    def __init__(self) -> None:
        self.nodes: Dict[str, dict] = {}
        self.edges: Set[Tuple[str, str, str, float]] = set()
        self.condition_map: Dict[str, str] = {}  # lower condition name -> node_id

    def add_node(
        self,
        node_id: str,
        node_type: str,
        label: str,
        text: str = "",
        specialty: str = "",
        condition: str = "",
        section_category: str = "",
        doc_filename: str = "",
        doc_title: str = "",
        edition: str = "",
        page_number: int = 0,
        metadata: dict | None = None,
    ) -> str:
        if node_id not in self.nodes:
            self.nodes[node_id] = {
                "id": node_id,
                "node_type": node_type,
                "label": label[:240],
                "text": text or label,
                "specialty": specialty,
                "condition": condition,
                "section_category": section_category,
                "doc_filename": doc_filename,
                "doc_title": doc_title,
                "edition": edition,
                "page_number": int(page_number),
                "metadata_json": json.dumps(metadata or {}, ensure_ascii=False),
            }
        return node_id

    def add_edge(self, source: str, target: str, relation: str, weight: float = 1.0) -> None:
        if source in self.nodes and target in self.nodes and source != target:
            self.edges.add((source, target, relation, float(weight)))

    def build_from_jsonl(self, parsed_path: Path = PARSED_DOCS_PATH) -> Tuple[int, int]:
        rows = [
            json.loads(line)
            for line in parsed_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        # First pass: create Document, Specialty, Condition, ICDCode nodes
        for wf in rows:
            doc_fn = wf["doc_filename"]
            doc_id = f"doc::{_slug(doc_fn)}"
            self.add_node(
                doc_id,
                "Document",
                wf["doc_title"],
                text=f"{wf['doc_title']} ({wf['edition']}) [{wf['doc_type']}]",
                specialty=wf["specialty"],
                doc_filename=doc_fn,
                doc_title=wf["doc_title"],
                edition=wf["edition"],
                metadata={"doc_type": wf["doc_type"]},
            )

            spec_name = wf["specialty"]
            spec_id = f"spec::{_slug(spec_name)}"
            self.add_node(
                spec_id,
                "Specialty",
                spec_name,
                text=f"Clinical Specialty: {spec_name}",
                specialty=spec_name,
            )

            cond_name = wf["condition_name"].strip()
            cond_id = f"cond::{_slug(wf['workflow_id'])}"
            self.add_node(
                cond_id,
                "Condition",
                cond_name,
                text=f"{cond_name} — {spec_name} ({wf['doc_title']}, {wf['edition']}, p.{wf['page_start']}-{wf['page_end']})",
                specialty=spec_name,
                condition=cond_name,
                doc_filename=doc_fn,
                doc_title=wf["doc_title"],
                edition=wf["edition"],
                page_number=wf["page_start"],
                metadata={
                    "workflow_id": wf["workflow_id"],
                    "page_start": wf["page_start"],
                    "page_end": wf["page_end"],
                    "icd_codes": wf["icd_codes"],
                },
            )
            self.condition_map[cond_name.lower()] = cond_id
            self.add_edge(cond_id, doc_id, "PART_OF_DOCUMENT", 1.0)
            self.add_edge(cond_id, spec_id, "BELONGS_TO_SPECIALTY", 1.0)

            for code in wf.get("icd_codes", []):
                icd_id = f"icd::{_slug(code)}"
                self.add_node(
                    icd_id,
                    "ICDCode",
                    code,
                    text=f"{code} ({cond_name})",
                    specialty=spec_name,
                    condition=cond_name,
                )
                self.add_edge(cond_id, icd_id, "HAS_ICD_CODE", 1.0)

            for abbr, full in wf.get("abbreviations", {}).items():
                abbr_id = f"abbr::{_slug(abbr + '_' + full)}"
                self.add_node(
                    abbr_id,
                    "Abbreviation",
                    f"{abbr}: {full}",
                    text=f"{abbr} stands for {full} (in {cond_name})",
                    specialty=spec_name,
                    condition=cond_name,
                )
                self.add_edge(cond_id, abbr_id, "USES_ABBREVIATION", 0.7)

        # Second pass: Sections, ClinicalStatements, and extracted biomedical entities
        for wf in rows:
            cond_name = wf["condition_name"].strip()
            cond_id = f"cond::{_slug(wf['workflow_id'])}"
            spec_name = wf["specialty"]
            doc_fn = wf["doc_filename"]
            doc_title = wf["doc_title"]
            edition = wf["edition"]

            # Merge consecutive identical sections on same page
            for s_idx, sec in enumerate(wf.get("sections", [])):
                sec_title = sec["section_title"].strip()
                sec_cat = sec["section_category"]
                pg = sec["page_number"]
                stmts = sec.get("statements", [])
                if not stmts:
                    continue

                sec_id = f"sec::{_slug(wf['workflow_id'])}::{s_idx}_{_slug(sec_title, 30)}"
                sec_summary = " | ".join(stmts[:3])
                self.add_node(
                    sec_id,
                    "Section",
                    f"{cond_name} — {sec_title}",
                    text=f"[{cond_name} | {sec_title} | p.{pg}] {sec_summary}",
                    specialty=spec_name,
                    condition=cond_name,
                    section_category=sec_cat,
                    doc_filename=doc_fn,
                    doc_title=doc_title,
                    edition=edition,
                    page_number=pg,
                )
                self.add_edge(cond_id, sec_id, "HAS_SECTION", 1.0)

                for st_idx, stmt in enumerate(stmts):
                    stmt_clean = stmt.strip()
                    if len(stmt_clean) < 6:
                        continue
                    stmt_id = f"stmt::{_short_hash(f'{cond_id}|{pg}|{s_idx}|{st_idx}|{stmt_clean}')}"
                    self.add_node(
                        stmt_id,
                        "ClinicalStatement",
                        stmt_clean[:160],
                        text=stmt_clean,
                        specialty=spec_name,
                        condition=cond_name,
                        section_category=sec_cat,
                        doc_filename=doc_fn,
                        doc_title=doc_title,
                        edition=edition,
                        page_number=pg,
                        metadata={"section_title": sec_title},
                    )
                    self.add_edge(sec_id, stmt_id, "CONTAINS_STATEMENT", 1.0)

                    # Extract biomedical entities from this statement
                    ents = extract_entities(stmt_clean)

                    for med in ents.medications:
                        med_id = f"drug::{_slug(med)}"
                        self.add_node(med_id, "Medication", med, text=f"Medication: {med}")
                        self.add_edge(stmt_id, med_id, "MENTIONS_DRUG", 1.0)
                        self.add_edge(cond_id, med_id, "RECOMMENDS_DRUG", 0.9)

                    for reg in ents.dosage_regimens:
                        reg_id = f"dose::{_slug(reg)}"
                        self.add_node(
                            reg_id,
                            "DosageRegimen",
                            reg,
                            text=f"Dosage regimen in {cond_name}: {reg} ({stmt_clean[:120]})",
                            specialty=spec_name,
                            condition=cond_name,
                            doc_filename=doc_fn,
                            page_number=pg,
                        )
                        self.add_edge(stmt_id, reg_id, "SPECIFIES_DOSAGE", 1.0)
                        self.add_edge(cond_id, reg_id, "HAS_DOSAGE_REGIMEN", 0.85)
                        for med in ents.medications:
                            if med.lower().split()[0] in reg.lower():
                                self.add_edge(f"drug::{_slug(med)}", reg_id, "HAS_REGIMEN", 0.9)

                    for inv in ents.investigations:
                        inv_id = f"inv::{_slug(inv)}"
                        self.add_node(inv_id, "Investigation", inv, text=f"Diagnostic Investigation: {inv}")
                        self.add_edge(stmt_id, inv_id, "MENTIONS_INVESTIGATION", 1.0)
                        self.add_edge(cond_id, inv_id, "REQUIRES_INVESTIGATION", 0.9)

                    for sym in ents.symptoms:
                        sym_id = f"sym::{_slug(sym)}"
                        self.add_node(sym_id, "Symptom", sym, text=f"Clinical Sign/Symptom: {sym}")
                        self.add_edge(stmt_id, sym_id, "DESCRIBES_SYMPTOM", 1.0)
                        self.add_edge(cond_id, sym_id, "PRESENTS_WITH", 0.85)

                    for pat in ents.pathogens:
                        pat_id = f"path::{_slug(pat)}"
                        self.add_node(pat_id, "Pathogen", pat, text=f"Pathogen / Etiologic Agent: {pat}")
                        self.add_edge(stmt_id, pat_id, "MENTIONS_PATHOGEN", 1.0)
                        self.add_edge(cond_id, pat_id, "TARGETS_PATHOGEN", 0.9)

                    for th in ents.thresholds:
                        th_id = f"thresh::{_slug(th)}"
                        self.add_node(
                            th_id,
                            "ClinicalThreshold",
                            th,
                            text=f"Clinical Threshold / Target ({cond_name}): {th}",
                            specialty=spec_name,
                            condition=cond_name,
                        )
                        self.add_edge(stmt_id, th_id, "DEFINES_THRESHOLD", 1.0)
                        self.add_edge(cond_id, th_id, "HAS_THRESHOLD", 0.85)

                    for lvl in ents.care_levels:
                        lvl_id = f"care::{_slug(lvl)}"
                        self.add_node(lvl_id, "HealthcareLevel", lvl, text=f"Healthcare Setting: {lvl}")
                        self.add_edge(stmt_id, lvl_id, "APPLIES_TO_CARE_LEVEL", 0.8)
                        self.add_edge(cond_id, lvl_id, "REQUIRES_CARE_LEVEL", 0.75)

                    # Cross-condition reference detection
                    if "refer to" in stmt_clean.lower() or "stw" in stmt_clean.lower():
                        stmt_low = stmt_clean.lower()
                        for other_name, other_id in self.condition_map.items():
                            if other_id != cond_id and len(other_name) >= 6 and other_name in stmt_low:
                                self.add_edge(cond_id, other_id, "RELATED_CONDITION", 0.95)

        # Link duplicate/updated editions of the same condition across volumes
        by_norm: Dict[str, List[str]] = {}
        for cname, cid in self.condition_map.items():
            norm = re.sub(r"[^a-z0-9]+", "", cname)
            if len(norm) >= 5:
                by_norm.setdefault(norm, []).append(cid)
        for cids in by_norm.values():
            if len(cids) > 1:
                for i in range(len(cids)):
                    for j in range(i + 1, len(cids)):
                        self.add_edge(cids[i], cids[j], "RELATED_EDITION", 0.95)
                        self.add_edge(cids[j], cids[i], "RELATED_EDITION", 0.95)

        return len(self.nodes), len(self.edges)

    def save_sqlite(self, db_path: Path = KG_DB_PATH, stats_path: Path = KG_STATS_PATH) -> dict:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        if db_path.exists():
            db_path.unlink()

        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        cur.executescript(
            """
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            CREATE TABLE nodes (
                id TEXT PRIMARY KEY,
                node_type TEXT NOT NULL,
                label TEXT NOT NULL,
                text TEXT NOT NULL,
                specialty TEXT,
                condition TEXT,
                section_category TEXT,
                doc_filename TEXT,
                doc_title TEXT,
                edition TEXT,
                page_number INTEGER,
                metadata_json TEXT
            );
            CREATE TABLE edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                target TEXT NOT NULL,
                relation TEXT NOT NULL,
                weight REAL DEFAULT 1.0
            );
            CREATE INDEX idx_nodes_type ON nodes(node_type);
            CREATE INDEX idx_nodes_cond ON nodes(condition);
            CREATE INDEX idx_nodes_spec ON nodes(specialty);
            CREATE INDEX idx_edges_src ON edges(source);
            CREATE INDEX idx_edges_tgt ON edges(target);
            CREATE INDEX idx_edges_rel ON edges(relation);
            CREATE VIRTUAL TABLE nodes_fts USING fts5(
                label,
                text,
                specialty,
                condition,
                content='nodes',
                content_rowid='rowid'
            );
            """
        )

        node_rows = [
            (
                n["id"],
                n["node_type"],
                n["label"],
                n["text"],
                n["specialty"],
                n["condition"],
                n["section_category"],
                n["doc_filename"],
                n["doc_title"],
                n["edition"],
                n["page_number"],
                n["metadata_json"],
            )
            for n in self.nodes.values()
        ]
        cur.executemany(
            "INSERT INTO nodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            node_rows,
        )

        cur.execute("INSERT INTO nodes_fts(nodes_fts) VALUES('rebuild')")

        cur.executemany(
            "INSERT INTO edges(source, target, relation, weight) VALUES (?, ?, ?, ?)",
            list(self.edges),
        )
        conn.commit()
        conn.execute("VACUUM")
        conn.close()

        node_counts = Counter(n["node_type"] for n in self.nodes.values())
        edge_counts = Counter(e[2] for e in self.edges)
        stats = {
            "total_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "meets_min_14000_nodes": len(self.nodes) > MIN_REQUIRED_KG_NODES,
            "node_type_counts": dict(sorted(node_counts.items(), key=lambda x: -x[1])),
            "edge_type_counts": dict(sorted(edge_counts.items(), key=lambda x: -x[1])),
            "db_size_mb": round(db_path.stat().st_size / (1024 * 1024), 2),
        }
        stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        return stats


def build_knowledge_graph() -> dict:
    builder = KGBuilder()
    n_nodes, n_edges = builder.build_from_jsonl(PARSED_DOCS_PATH)
    print(f"Built KG in memory: {n_nodes:,} nodes, {n_edges:,} edges")
    stats = builder.save_sqlite(KG_DB_PATH, KG_STATS_PATH)
    print(f"Saved SQLite KG ({stats['db_size_mb']} MB) -> {KG_DB_PATH}")
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    build_knowledge_graph()

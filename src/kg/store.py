"""Knowledge Graph runtime store: NetworkX MultiDiGraph + SQLite FTS5 hybrid traversal."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx

from configs.settings import KG_DB_PATH, KG_STATS_PATH


class KnowledgeGraphStore:
    """Loads the persisted ICMR Clinical Knowledge Graph into NetworkX + SQLite FTS5."""

    def __init__(self, db_path: Path = KG_DB_PATH) -> None:
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.graph = nx.MultiDiGraph()
        self._load_graph()

    def _load_graph(self) -> None:
        cur = self.conn.cursor()
        for row in cur.execute("SELECT * FROM nodes"):
            self.graph.add_node(
                row["id"],
                node_type=row["node_type"],
                label=row["label"],
                text=row["text"],
                specialty=row["specialty"] or "",
                condition=row["condition"] or "",
                section_category=row["section_category"] or "",
                doc_filename=row["doc_filename"] or "",
                doc_title=row["doc_title"] or "",
                edition=row["edition"] or "",
                page_number=row["page_number"] or 0,
            )
        for row in cur.execute("SELECT source, target, relation, weight FROM edges"):
            self.graph.add_edge(
                row["source"],
                row["target"],
                relation=row["relation"],
                weight=row["weight"],
            )

    def stats(self) -> dict:
        if KG_STATS_PATH.exists():
            return json.loads(KG_STATS_PATH.read_text(encoding="utf-8"))
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
        }

    def get_node(self, node_id: str) -> Optional[dict]:
        if node_id not in self.graph:
            return None
        data = dict(self.graph.nodes[node_id])
        data["id"] = node_id
        return data

    def fts_search(
        self,
        query: str,
        limit: int = 30,
        node_types: Optional[Tuple[str, ...]] = None,
    ) -> List[Tuple[str, float]]:
        """BM25 keyword search via SQLite FTS5."""
        tokens = re.findall(r"[a-zA-Z0-9]{2,}", query)
        if not tokens:
            return []
        # Use OR query over meaningful tokens for high recall; BM25 ranks multi-term matches highest
        stop = {"what", "when", "which", "where", "how", "the", "for", "and", "with", "from", "that", "this", "are", "does", "should", "icmr", "guideline", "guidelines", "treatment", "workflow", "management", "patient", "patients"}
        filtered = [t for t in tokens if t.lower() not in stop] or tokens
        fts_expr = " OR ".join(f'"{t}"' for t in filtered[:12])
        sql = (
            "SELECT n.id, n.node_type, bm25(nodes_fts) AS score "
            "FROM nodes_fts JOIN nodes n ON nodes_fts.rowid = n.rowid "
            "WHERE nodes_fts MATCH ?"
        )
        params: List = [fts_expr]
        if node_types:
            placeholders = ",".join("?" for _ in node_types)
            sql += f" AND n.node_type IN ({placeholders})"
            params.extend(node_types)
        sql += " ORDER BY score LIMIT ?"
        params.append(limit)
        try:
            rows = self.conn.execute(sql, params).fetchall()
            # SQLite bm25 returns negative values (more negative = better match)
            return [(r["id"], -float(r["score"])) for r in rows]
        except sqlite3.OperationalError:
            return []

    def get_condition_nodes(self, limit: int = 500) -> List[dict]:
        rows = self.conn.execute(
            "SELECT * FROM nodes WHERE node_type='Condition' ORDER BY specialty, label LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def expand_condition_subgraph(
        self,
        condition_id: str,
        section_categories: Optional[Tuple[str, ...]] = None,
        max_statements: int = 40,
    ) -> dict:
        """Traverse Condition -> Section -> ClinicalStatement + linked Drugs/Investigations/Thresholds/ICDs."""
        if condition_id not in self.graph:
            return {}
        cond = self.get_node(condition_id)
        sections: Dict[str, List[dict]] = {}
        meds, invs, syms, thresholds, icds, doses = set(), set(), set(), set(), set(), set()

        for _, tgt, edata in self.graph.out_edges(condition_id, data=True):
            rel = edata.get("relation")
            tnode = self.graph.nodes[tgt]
            if rel == "HAS_ICD_CODE":
                icds.add(tnode["label"])
            elif rel == "RECOMMENDS_DRUG":
                meds.add(tnode["label"])
            elif rel == "REQUIRES_INVESTIGATION":
                invs.add(tnode["label"])
            elif rel == "PRESENTS_WITH":
                syms.add(tnode["label"])
            elif rel == "HAS_THRESHOLD":
                thresholds.add(tnode["label"])
            elif rel == "HAS_DOSAGE_REGIMEN":
                doses.add(tnode["label"])
            elif rel == "HAS_SECTION":
                cat = tnode.get("section_category", "Clinical Guidance")
                if section_categories and cat not in section_categories:
                    continue
                sec_label = tnode["label"].split("—", 1)[-1].strip()
                stmts = []
                for _, st_id, s_edata in self.graph.out_edges(tgt, data=True):
                    if s_edata.get("relation") == "CONTAINS_STATEMENT":
                        st_node = self.graph.nodes[st_id]
                        stmts.append(
                            {
                                "id": st_id,
                                "text": st_node["text"],
                                "page_number": st_node["page_number"],
                                "category": st_node["section_category"],
                            }
                        )
                if stmts:
                    sections.setdefault(sec_label, []).extend(stmts)

        # Trim statements deterministically while keeping high-value categories
        total_kept = 0
        trimmed_sections: Dict[str, List[dict]] = {}
        for sec_name, st_list in sections.items():
            if total_kept >= max_statements:
                break
            take = st_list[: max(2, max_statements - total_kept)]
            trimmed_sections[sec_name] = take
            total_kept += len(take)

        return {
            "condition": cond,
            "icd_codes": sorted(icds),
            "medications": sorted(meds),
            "dosage_regimens": sorted(doses)[:20],
            "investigations": sorted(invs),
            "symptoms": sorted(syms),
            "thresholds": sorted(thresholds)[:20],
            "sections": trimmed_sections,
        }

    def get_neighbors_subgraph(self, node_id: str, max_hops: int = 1, max_nodes: int = 60) -> dict:
        """Return a JSON-serializable ego subgraph around a node for UI/API visualization."""
        if node_id not in self.graph:
            return {"nodes": [], "edges": []}
        visited = {node_id}
        frontier = [node_id]
        edges_out = []
        for _ in range(max_hops):
            next_frontier = []
            for u in frontier:
                for _, v, edata in list(self.graph.out_edges(u, data=True))[:25]:
                    edges_out.append({"source": u, "target": v, "relation": edata.get("relation", "")})
                    if v not in visited and len(visited) < max_nodes:
                        visited.add(v)
                        next_frontier.append(v)
                for p, _, edata in list(self.graph.in_edges(u, data=True))[:15]:
                    edges_out.append({"source": p, "target": u, "relation": edata.get("relation", "")})
                    if p not in visited and len(visited) < max_nodes:
                        visited.add(p)
                        next_frontier.append(p)
            frontier = next_frontier

        nodes_out = []
        for nid in visited:
            nd = self.graph.nodes[nid]
            nodes_out.append(
                {
                    "id": nid,
                    "node_type": nd["node_type"],
                    "label": nd["label"],
                    "specialty": nd.get("specialty", ""),
                    "condition": nd.get("condition", ""),
                }
            )
        filtered_edges = [e for e in edges_out if e["source"] in visited and e["target"] in visited]
        return {"nodes": nodes_out, "edges": filtered_edges}

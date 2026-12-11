"""Verify Knowledge Graph integrity and >14,000 node requirement."""

from __future__ import annotations

from configs.settings import MIN_REQUIRED_KG_NODES
from src.kg.store import KnowledgeGraphStore


def test_kg_exceeds_14000_nodes():
    kg = KnowledgeGraphStore()
    stats = kg.stats()
    assert stats["total_nodes"] > MIN_REQUIRED_KG_NODES, (
        f"Expected >{MIN_REQUIRED_KG_NODES} nodes, got {stats['total_nodes']}"
    )
    assert kg.graph.number_of_nodes() == stats["total_nodes"]
    assert kg.graph.number_of_edges() == stats["total_edges"]


def test_kg_has_rich_clinical_node_and_edge_types():
    kg = KnowledgeGraphStore()
    stats = kg.stats()
    node_types = stats["node_type_counts"]
    for required in ("Document", "Specialty", "Condition", "Section", "ClinicalStatement", "Medication", "Investigation", "ICDCode"):
        assert node_types.get(required, 0) > 0, f"Missing node type: {required}"

    edge_types = stats["edge_type_counts"]
    for rel in ("PART_OF_DOCUMENT", "BELONGS_TO_SPECIALTY", "HAS_SECTION", "CONTAINS_STATEMENT", "RECOMMENDS_DRUG", "REQUIRES_INVESTIGATION"):
        assert edge_types.get(rel, 0) > 0, f"Missing edge type: {rel}"


def test_kg_fts_search_returns_grounded_nodes():
    kg = KnowledgeGraphStore()
    hits = kg.fts_search("hypertension aspirin creatinine", limit=10)
    assert len(hits) > 0
    for nid, _ in hits:
        assert kg.get_node(nid) is not None

"""FastAPI endpoint tests for the ICMR Clinical Knowledge Graph Q&A API."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from src.api.app import (
    AskRequest,
    app,
    ask_clinical_question,
    get_pipeline,
    get_subgraph,
    health,
    list_conditions,
    search_by_entity,
    stats,
)


def test_registered_routes():
    paths = {route.path for route in app.routes}
    for expected in ("/health", "/stats", "/ask", "/conditions", "/graph/subgraph/{node_id}", "/entity/search"):
        assert expected in paths


def test_health_and_stats():
    get_pipeline()
    h = health()
    assert h["status"] == "ok"
    assert h["total_kg_nodes"] > 14000
    assert h["meets_14000_node_requirement"] is True

    s = stats()
    assert s["total_nodes"] == h["total_kg_nodes"]


def test_ask_and_entity_endpoints():
    get_pipeline()
    req = AskRequest(
        question="What are the investigations and treatment for stable angina?",
        top_k=3,
    )
    body = ask_clinical_question(req)
    assert body["grounding_verified"] is True
    assert any("angina" in c["condition"].lower() for c in body["citations"])

    cid = body["citations"][0]["condition_id"]
    sub = get_subgraph(cid, hops=1, max_nodes=25)
    assert len(sub["nodes"]) >= 5

    conds = list_conditions(specialty="Cardiology", limit=20)
    assert conds["count"] >= 1

    ent = search_by_entity(name="Metformin", limit=10)
    assert ent["count"] >= 1

    with pytest.raises(HTTPException) as exc:
        get_subgraph("nonexistent::node_id")
    assert exc.value.status_code == 404

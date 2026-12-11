"""FastAPI REST API for the ICMR Clinical Knowledge Graph Q&A Pipeline."""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent.qa_pipeline import ClinicalQAPipeline

_pipeline: Optional[ClinicalQAPipeline] = None


def get_pipeline() -> ClinicalQAPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = ClinicalQAPipeline()
    return _pipeline


app = FastAPI(
    title="ICMR Clinical Knowledge Graph Q&A API",
    description="Knowledge Graph-based Clinical Q&A over official ICMR Standard Treatment Workflows (STWs) and clinical guidelines (>34,000 KG nodes).",
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Clinical question to answer from ICMR guidelines.")
    session_id: str = Field(default="default", description="Session identifier for follow-up memory.")
    top_k: int = Field(default=4, ge=1, le=10, description="Number of top ICMR workflows to retrieve.")


@app.get("/health")
def health() -> dict:
    pipe = get_pipeline()
    stats = pipe.kg.stats()
    return {
        "status": "ok",
        "total_kg_nodes": stats.get("total_nodes", 0),
        "total_kg_edges": stats.get("total_edges", 0),
        "meets_14000_node_requirement": stats.get("total_nodes", 0) > 14000,
    }


@app.get("/stats")
def stats() -> dict:
    return get_pipeline().kg.stats()


@app.post("/ask")
def ask_clinical_question(req: AskRequest) -> dict:
    return get_pipeline().ask(req.question, session_id=req.session_id, top_k=req.top_k)


@app.get("/conditions")
def list_conditions(specialty: Optional[str] = None, limit: int = 100) -> dict:
    pipe = get_pipeline()
    conds = pipe.kg.get_condition_nodes(limit=500)
    if specialty:
        conds = [c for c in conds if specialty.lower() in (c.get("specialty") or "").lower()]
    return {"count": len(conds[:limit]), "conditions": conds[:limit]}


@app.get("/graph/subgraph/{node_id}")
def get_subgraph(node_id: str, hops: int = 1, max_nodes: int = 60) -> dict:
    pipe = get_pipeline()
    sub = pipe.kg.get_neighbors_subgraph(node_id, max_hops=min(hops, 2), max_nodes=min(max_nodes, 150))
    if not sub["nodes"]:
        raise HTTPException(status_code=404, detail=f"Node {node_id} not found")
    return sub


@app.get("/entity/search")
def search_by_entity(name: str, limit: int = 10) -> dict:
    pipe = get_pipeline()
    matches = pipe.toolbox.lookup_entity_conditions(name, limit=limit)
    return {"entity": name, "count": len(matches), "conditions": matches}

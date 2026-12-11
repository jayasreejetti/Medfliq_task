"""Verify Hybrid Graph-RAG retrieval and LangGraph Clinical Q&A grounding."""

from __future__ import annotations

import pytest

from src.agent.qa_pipeline import ClinicalQAPipeline


@pytest.fixture(scope="module")
def pipeline() -> ClinicalQAPipeline:
    return ClinicalQAPipeline()


@pytest.mark.parametrize(
    "question,expected_substr",
    [
        ("What is the diagnostic blood pressure threshold for hypertension in adults?", "hypertension"),
        ("What anti-platelets and statins are recommended in stable angina?", "angina"),
        ("How is diabetic ketoacidosis (DKA) treated?", "ketoacidosis"),
        ("What is the NTEP regimen for paediatric abdominal tuberculosis?", "tuberculosis"),
        ("How is postpartum haemorrhage (PPH) managed?", "haemorrhage"),
        ("What are the investigations for acute kidney injury?", "kidney"),
    ],
)
def test_clinical_qa_fetches_correct_guideline(pipeline: ClinicalQAPipeline, question: str, expected_substr: str):
    res = pipeline.ask(question, session_id="pytest_session")
    assert res["grounding_verified"] is True
    assert len(res["citations"]) >= 1
    top_two = " ".join(c["condition"].lower() for c in res["citations"][:2])
    assert expected_substr in top_two, f"Expected '{expected_substr}' in {top_two}"
    assert len(res["answer"]) > 100


def test_followup_memory_resolves_context(pipeline: ClinicalQAPipeline):
    sid = "followup_test"
    r1 = pipeline.ask("How is atrial fibrillation categorized in ICMR STW?", session_id=sid)
    assert "atrial fibrillation" in r1["citations"][0]["condition"].lower()
    r2 = pipeline.ask("What are its investigations?", session_id=sid)
    assert "atrial fibrillation" in r2["resolved_question"].lower()
    assert r2["intent"] == "investigations"

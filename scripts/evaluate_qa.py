"""Benchmark evaluation suite across 14 clinical scenarios grounded in official ICMR guidelines."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent.qa_pipeline import ClinicalQAPipeline

EVAL_CASES = [
    {
        "id": "htn_diagnosis_drugs",
        "question": "What are the diagnostic BP criteria and lifestyle modifications for hypertension in adults?",
        "expected_keywords": ["hypertension"],
        "expected_evidence": ["140", "90"],
    },
    {
        "id": "stable_angina_drugs",
        "question": "What anti-platelets and anti-ischemic medications are recommended for stable angina?",
        "expected_keywords": ["stable angina", "angina"],
        "expected_evidence": ["aspirin", "atorvastatin", "metoprolol"],
    },
    {
        "id": "stemi_management",
        "question": "What is the initial emergency management and fibrinolysis or PCI workflow for STEMI?",
        "expected_keywords": ["stemi", "myocardial", "coronary"],
        "expected_evidence": ["aspirin", "ecg"],
    },
    {
        "id": "atrial_fibrillation",
        "question": "How is atrial fibrillation categorized and managed according to ICMR STW?",
        "expected_keywords": ["atrial fibrillation"],
        "expected_evidence": ["paroxysmal", "af"],
    },
    {
        "id": "paed_abdominal_tb",
        "question": "What is the NTEP antitubercular regimen and steroid recommendation for paediatric abdominal tuberculosis?",
        "expected_keywords": ["paediatric abdominal tuberculosis", "tuberculosis"],
        "expected_evidence": ["2hrze", "pyridoxine"],
    },
    {
        "id": "dka_management",
        "question": "How should diabetic ketoacidosis (DKA) be diagnosed and treated?",
        "expected_keywords": ["diabetic ketoacidosis", "ketoacidosis"],
        "expected_evidence": ["insulin"],
    },
    {
        "id": "t2dm_targets",
        "question": "What are the HbA1c, fasting glucose, and blood pressure targets for Type 2 diabetes?",
        "expected_keywords": ["diabetes"],
        "expected_evidence": ["hba1c", "metformin"],
    },
    {
        "id": "aki_workup",
        "question": "What investigations and management steps are recommended for Acute Kidney Injury (AKI)?",
        "expected_keywords": ["acute kidney injury"],
        "expected_evidence": ["creatinine"],
    },
    {
        "id": "uti_treatment",
        "question": "How should urinary tract infection (UTI) be evaluated and treated?",
        "expected_keywords": ["urinary tract infection"],
        "expected_evidence": ["urine"],
    },
    {
        "id": "pph_emergency",
        "question": "What defines postpartum haemorrhage (PPH) and what uterotonics are recommended?",
        "expected_keywords": ["postpartum haemorrhage", "post partum haemorrhage"],
        "expected_evidence": ["oxytocin", "500"],
    },
    {
        "id": "stroke_neuro",
        "question": "What is the acute evaluation and management workflow for stroke?",
        "expected_keywords": ["stroke"],
        "expected_evidence": ["ct"],
    },
    {
        "id": "paed_sam",
        "question": "How is Severe Acute Malnutrition (SAM) with complications managed in children?",
        "expected_keywords": ["severe acute malnutrition"],
        "expected_evidence": ["malnutrition"],
    },
    {
        "id": "dermatophytosis",
        "question": "What antifungal therapy is recommended for dermatophytoses (tinea)?",
        "expected_keywords": ["dermatophytoses"],
        "expected_evidence": ["tinea", "antifungal", "miconazole", "terbinafine"],
    },
    {
        "id": "cro_antimicrobial",
        "question": "How should Carbapenem Resistant Organisms (CROs) be diagnosed and managed?",
        "expected_keywords": ["carbapenem resistant"],
        "expected_evidence": ["carbapenem"],
    },
]


def run_eval() -> dict:
    pipe = ClinicalQAPipeline()
    passed = 0
    results = []

    for case in EVAL_CASES:
        t0 = time.perf_counter()
        out = pipe.ask(case["question"], session_id=f"eval_{case['id']}")
        dt_ms = round((time.perf_counter() - t0) * 1000, 1)

        cits = [c["condition"].lower() for c in out["citations"]]
        top_cond = cits[0] if cits else ""
        cond_hit = any(any(kw in c for kw in case["expected_keywords"]) for c in cits[:2])
        top1_hit = any(kw in top_cond for kw in case["expected_keywords"])

        ans_low = out["answer"].lower()
        ev_hits = [ev for ev in case["expected_evidence"] if ev in ans_low]
        ev_pass = len(ev_hits) >= 1
        ok = cond_hit and ev_pass and out["grounding_verified"]
        if ok:
            passed += 1

        results.append(
            {
                "id": case["id"],
                "passed": ok,
                "top1_match": top1_hit,
                "top2_match": cond_hit,
                "top_condition": out["citations"][0]["condition"] if out["citations"] else None,
                "edition": out["citations"][0]["edition"] if out["citations"] else None,
                "evidence_hits": ev_hits,
                "latency_ms": dt_ms,
            }
        )

    summary = {
        "total_cases": len(EVAL_CASES),
        "passed": passed,
        "pass_rate": round(passed / len(EVAL_CASES), 4),
        "top1_accuracy": round(sum(1 for r in results if r["top1_match"]) / len(EVAL_CASES), 4),
        "top2_recall": round(sum(1 for r in results if r["top2_match"]) / len(EVAL_CASES), 4),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / len(EVAL_CASES), 1),
        "cases": results,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_eval()

"""Streamlit Interactive UI for the ICMR Clinical Knowledge Graph Q&A Pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.agent.qa_pipeline import ClinicalQAPipeline

st.set_page_config(
    page_title="MedFliq — ICMR Clinical Knowledge Graph Q&A",
    page_icon="🩺",
    layout="wide",
)


@st.cache_resource
def load_pipeline() -> ClinicalQAPipeline:
    return ClinicalQAPipeline()


def main() -> None:
    st.title("ICMR Clinical Knowledge Graph Q&A")
    st.caption(
        "Evidence-based Clinical Decision Support powered by official Indian Council of Medical Research (ICMR) "
        "Standard Treatment Workflows (STWs) & Clinical Guidelines."
    )

    pipe = load_pipeline()
    stats = pipe.kg.stats()

    with st.sidebar:
        st.header("Knowledge Graph Metrics")
        c1, c2 = st.columns(2)
        c1.metric("KG Nodes", f"{stats.get('total_nodes', 0):,}")
        c2.metric("KG Edges", f"{stats.get('total_edges', 0):,}")
        st.success(
            f">14,000 Nodes Requirement: {'PASS' if stats.get('total_nodes', 0) > 14000 else 'FAIL'}"
        )
        with st.expander("Node Types Breakdown"):
            for k, v in stats.get("node_type_counts", {}).items():
                st.write(f"- **{k}**: {v:,}")

        st.divider()
        st.subheader("Sample Clinical Queries")
        samples = [
            "What is the diagnostic threshold and first-line pharmacotherapy for hypertension in adults?",
            "How should paediatric tubercular meningitis or abdominal TB be treated under NTEP?",
            "What are the investigations and anti-ischemic drugs for stable angina?",
            "What are the glycemic targets and HbA1c cutoffs in Type 2 diabetes?",
            "How is postpartum haemorrhage (PPH) managed and what are the red flag signs?",
            "What is the recommended treatment for diabetic ketoacidosis (DKA)?",
            "What is the empirical antimicrobial guideline for community-onset acute fever or UTI?",
        ]
        for s in samples:
            if st.button(s, use_container_width=True):
                st.session_state["prefill_q"] = s

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    prefill = st.session_state.pop("prefill_q", None)
    user_q = st.chat_input("Ask a clinical question grounded in ICMR STWs & guidelines...")
    query = prefill or user_q

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if query:
        st.session_state["messages"].append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Traversing ICMR Knowledge Graph..."):
                result = pipe.ask(query, session_id="streamlit_ui", top_k=4)

            st.markdown(result["answer"])

            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Detected Intent", result["intent"])
            col_b.metric("KG Seed Nodes", result["seed_nodes_visited"])
            col_c.metric("Citation Grounding", "Verified" if result["grounding_verified"] else "Unverified")

            with st.expander("Retrieved ICMR Citations & Graph Subgraph Details"):
                for cit in result["citations"]:
                    st.markdown(
                        f"**{cit['condition']}** ({cit['specialty']}) — *{cit['doc_title']}* "
                        f"[{cit['edition']}, pp. {cit['pages']}] | Score: `{cit['score']}`"
                    )
                if result.get("traversal_paths"):
                    st.markdown("**Graph Traversal Paths:**")
                    for tp in result["traversal_paths"]:
                        st.code(tp, language="text")
                details = result.get("primary_guideline_details", {})
                if details.get("condition_id"):
                    sub = pipe.kg.get_neighbors_subgraph(details["condition_id"], max_hops=1, max_nodes=35)
                    st.markdown(f"**Ego Subgraph (`{details['condition_id']}`): {len(sub['nodes'])} nodes, {len(sub['edges'])} edges**")
                    st.dataframe(sub["nodes"], use_container_width=True)

        st.session_state["messages"].append({"role": "assistant", "content": result["answer"]})


if __name__ == "__main__":
    main()

# MedFliq — ICMR Clinical Knowledge Graph Q&A Pipeline

An agentic, Knowledge Graph-based Clinical Question Answering (Graph-RAG) pipeline built on official **Indian Council of Medical Research (ICMR)** Standard Treatment Workflows (STWs) and national clinical guidelines.

## Key Highlights

- **Official ICMR Corpus (18 PDFs, 862 pages):**
  - ICMR Standard Treatment Workflows (STWs) **Volumes I, II (Paediatric & Extrapulmonary TB), III, and IV**
  - Updated 2024–2026 STW specialty/condition releases (**Cardiology, Nephrology, Endocrinology, OBG, Urology, Hypertension in Adults May 2026, Bradyarrhythmias, Male Infertility, Tibial Plateau Fractures**)
  - Official ICMR Clinical Guidelines (**Antimicrobial Use in Common Syndromes 2019, Type 1 Diabetes, Type 2 Diabetes, Carbapenem Resistant Organisms (CROs), National Essential Diagnostics List**)
- **Knowledge Graph Scale (>14,000 Node Requirement Exceeded):**
  - **34,340 Nodes** across 14 clinical entity types (`ClinicalStatement`: 22,066 | `Section`: 10,179 | `DosageRegimen`: 820 | `Abbreviation`: 349 | `Condition`: 258 | `Medication`: 190 | `ClinicalThreshold`: 169 | `ICDCode`: 131 | `Investigation`: 58 | `Symptom`: 45 | `Pathogen`: 28 | `Specialty`: 26 | `Document`: 18 | `HealthcareLevel`: 3)
  - **49,520 Typed Edges** across 23 relation types (`CONTAINS_STATEMENT`, `HAS_SECTION`, `MENTIONS_DRUG`, `RECOMMENDS_DRUG`, `SPECIFIES_DOSAGE`, `REQUIRES_INVESTIGATION`, `PRESENTS_WITH`, `HAS_THRESHOLD`, `TARGETS_PATHOGEN`, `HAS_ICD_CODE`, `RELATED_CONDITION`, etc.)
  - Persisted in SQLite (`data/processed/icmr_kg.db`) with external-content FTS5 BM25 indexing and loaded at runtime into a NetworkX `MultiDiGraph`.
- **Hybrid Graph-RAG + LangGraph Agentic Workflow:**
  1. `plan_and_contextualize`: Resolves multi-turn follow-ups via `ConversationMemory`, classifies clinical intent (`pharmacotherapy`, `diagnosis`, `investigations`, `monitoring`, `red_flags`, `lifestyle`, `general`), and extracts biomedical entities.
  2. `retrieve_kg_subgraph`: Fuses **Direct Condition/ICD Matching**, **FAISS Dense Semantic Search** (`all-MiniLM-L6-v2` over 11,878 KG nodes), **SQLite FTS5 BM25** (over all 34,340 nodes), and **Biomedical Entity Graph Linking** with 2-hop KG traversal and edition recency prioritization.
  3. `synthesize_answer`: Uses an optional LLM (`GEMINI_API_KEY`, `GROQ_API_KEY`, or `OPENAI_API_KEY`) when configured, or a deterministic zero-hallucination clinical evidence synthesizer grounded strictly in the retrieved KG subgraph.
  4. `verify_citations`: Audits every cited condition, ICD code, and page reference against the Knowledge Graph.
- **Verified Accuracy & Speed:**
  - **14/14 (100%) Top-1 Condition Accuracy & Pass Rate** on the multi-specialty clinical evaluation benchmark (`scripts/evaluate_qa.py`), with **87.1 ms** average query latency.
  - **13/13 Pytest tests passing** (`tests/`).

## Project Structure

```text
MedFliq/
├── configs/settings.py           # Paths, embedding & optional LLM settings
├── data/
│   ├── raw_pdfs/                 # Official ICMR PDFs (gitignored; fetch via download_icmr.py)
│   └── processed/                # Prebuilt KG (icmr_kg.db), FAISS index, catalog & stats
├── scripts/
│   ├── build_pipeline.py         # End-to-end PDF parse -> KG build -> FAISS index build
│   └── evaluate_qa.py            # 14-case multi-specialty clinical Q&A evaluation suite
├── src/
│   ├── ingest/
│   │   ├── download_icmr.py      # Scraper & downloader for icmr.gov.in STWs & guidelines
│   │   └── pdf_parser.py         # Layout-aware PyMuPDF parser for STW cards & manuals
│   ├── kg/
│   │   ├── entity_extractor.py   # Biomedical entity, dosage, threshold & care-level extractor
│   │   ├── builder.py            # NetworkX + SQLite FTS5 Knowledge Graph builder
│   │   └── store.py              # KnowledgeGraphStore & subgraph traversal engine
│   ├── retrieval/
│   │   ├── vector_index.py       # FAISS IndexFlatIP semantic vector store
│   │   └── hybrid_retriever.py   # Multi-channel RRF + KG traversal + edition ranking
│   ├── agent/
│   │   ├── memory.py             # Multi-turn clinical session memory
│   │   ├── tools.py              # Structured KG tools (drugs, labs, thresholds, entities)
│   │   └── qa_pipeline.py        # LangGraph 4-node agentic Clinical Q&A pipeline
│   ├── api/app.py                # FastAPI REST service
│   ├── ui/streamlit_app.py       # Interactive Streamlit Clinical Q&A & KG explorer
│   └── cli.py                    # Command-line Q&A runner
└── tests/                        # KG integrity, retrieval grounding, and API tests
```

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Query via CLI (Prebuilt Knowledge Graph Included)
```bash
python -m src.cli -q "What are the diagnostic BP criteria and first-line drugs for hypertension in adults?"
```

### 3. Launch FastAPI Server
```bash
uvicorn src.api.app:app --reload --port 8000
```
Endpoints:
- `GET /health` — Knowledge Graph readiness & node/edge counts
- `GET /stats` — Full node-type and edge-type breakdown
- `POST /ask` — Ask a clinical question (`{"question": "...", "session_id": "default", "top_k": 4}`)
- `GET /conditions?specialty=Cardiology` — Browse indexed ICMR conditions
- `GET /graph/subgraph/{node_id}?hops=1` — Retrieve ego subgraph JSON for a KG node
- `GET /entity/search?name=Metformin` — Find all ICMR conditions linked to a medication/test/pathogen

### 4. Launch Streamlit UI
```bash
streamlit run src/ui/streamlit_app.py
```

### 5. Rebuild from Official ICMR PDFs (Optional)
```bash
python scripts/build_pipeline.py --download
```

### 6. Run Tests & Evaluation
```bash
pytest -v
python scripts/evaluate_qa.py
```

## Optional LLM Synthesis

By default, the pipeline runs **100% offline** using `all-MiniLM-L6-v2` + the deterministic KG evidence synthesizer. To enable natural-language synthesis on top of the retrieved KG subgraph, set any one of:
- `GEMINI_API_KEY` (default model: `gemini-2.5-flash`, configurable via `MEDFLIQ_LLM_MODEL`)
- `GROQ_API_KEY`
- `OPENAI_API_KEY`

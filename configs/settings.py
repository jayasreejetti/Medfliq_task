"""Central configuration for the ICMR Clinical Knowledge Graph Q&A Pipeline."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_PDF_DIR = DATA_DIR / "raw_pdfs"
PROCESSED_DIR = DATA_DIR / "processed"

PARSED_DOCS_PATH = PROCESSED_DIR / "parsed_documents.jsonl"
KG_DB_PATH = PROCESSED_DIR / "icmr_kg.db"
KG_STATS_PATH = PROCESSED_DIR / "kg_stats.json"
FAISS_INDEX_PATH = PROCESSED_DIR / "faiss_index.bin"
FAISS_META_PATH = PROCESSED_DIR / "faiss_meta.json"
STW_CATALOG_PATH = PROCESSED_DIR / "icmr_stw_catalog.json"

EMBEDDING_MODEL_NAME = os.getenv(
    "MEDFLIQ_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
MIN_REQUIRED_KG_NODES = 14_000

# Optional LLM configuration (uses deterministic grounded clinical synthesizer if unset)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = os.getenv("MEDFLIQ_LLM_MODEL", "gemini-2.5-flash")

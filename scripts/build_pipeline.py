"""End-to-end build script: ingest PDFs -> build >14k-node Knowledge Graph -> build FAISS index."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.settings import PROCESSED_DIR, RAW_PDF_DIR, STW_CATALOG_PATH
from src.ingest.download_icmr import CURATED_CORE_URLS, download_pdfs, scrape_stw_catalog
from src.ingest.pdf_parser import parse_all_pdfs
from src.kg.builder import build_knowledge_graph
from src.retrieval.vector_index import VectorIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ICMR Clinical Knowledge Graph Q&A pipeline")
    parser.add_argument("--download", action="store_true", help="Download official ICMR PDFs before parsing")
    args = parser.parse_args()

    if args.download:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        catalog = scrape_stw_catalog()
        STW_CATALOG_PATH.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
        download_pdfs(CURATED_CORE_URLS, RAW_PDF_DIR)

    parse_all_pdfs()
    stats = build_knowledge_graph()
    vi = VectorIndex()
    vi.build_from_kg()
    print(
        f"\n[DONE] Total KG nodes: {stats['total_nodes']:,} | "
        f"Total edges: {stats['total_edges']:,} | "
        f"Meets >14k requirement: {stats['meets_min_14000_nodes']}"
    )


if __name__ == "__main__":
    main()

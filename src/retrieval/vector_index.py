"""FAISS dense semantic index over Knowledge Graph clinical nodes."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from configs.settings import EMBEDDING_MODEL_NAME, FAISS_INDEX_PATH, FAISS_META_PATH, KG_DB_PATH

INDEXED_NODE_TYPES = (
    "Condition",
    "Section",
    "DosageRegimen",
    "ClinicalThreshold",
    "Medication",
    "Investigation",
    "Symptom",
    "Pathogen",
    "ICDCode",
)


def _load_embedder(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


class VectorIndex:
    """Manages FAISS cosine-similarity search over Knowledge Graph nodes."""

    def __init__(
        self,
        index_path: Path = FAISS_INDEX_PATH,
        meta_path: Path = FAISS_META_PATH,
        model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        self.index_path = index_path
        self.meta_path = meta_path
        self.model_name = model_name
        self._embedder: SentenceTransformer | None = None
        self.index: faiss.Index | None = None
        self.node_ids: List[str] = []

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = _load_embedder(self.model_name)
        return self._embedder

    def build_from_kg(self, db_path: Path = KG_DB_PATH, batch_size: int = 256) -> int:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        placeholders = ",".join("?" for _ in INDEXED_NODE_TYPES)
        rows = conn.execute(
            f"SELECT id, node_type, label, text, specialty, condition FROM nodes WHERE node_type IN ({placeholders})",
            INDEXED_NODE_TYPES,
        ).fetchall()
        conn.close()

        texts: List[str] = []
        node_ids: List[str] = []
        for r in rows:
            node_ids.append(r["id"])
            if r["node_type"] == "Condition":
                texts.append(f"Condition: {r['label']} | Specialty: {r['specialty']} | {r['text']}")
            else:
                texts.append(r["text"])

        print(f"[vector] Encoding {len(texts):,} KG nodes with {self.model_name}...")
        embeddings = self.embedder.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        mat = np.asarray(embeddings, dtype="float32")
        dim = mat.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(mat)

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))
        self.meta_path.write_text(json.dumps(node_ids), encoding="utf-8")
        self.index = index
        self.node_ids = node_ids
        sz_mb = self.index_path.stat().st_size / (1024 * 1024)
        print(f"[vector] Saved FAISS index ({len(node_ids):,} vectors, {sz_mb:.2f} MB) -> {self.index_path}")
        return len(node_ids)

    def load(self) -> None:
        if not self.index_path.exists() or not self.meta_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found at {self.index_path}. Run scripts/build_pipeline.py first."
            )
        self.index = faiss.read_index(str(self.index_path))
        self.node_ids = json.loads(self.meta_path.read_text(encoding="utf-8"))

    def search(self, query: str, top_k: int = 25) -> List[Tuple[str, float]]:
        if self.index is None:
            self.load()
        q_emb = self.embedder.encode([query], normalize_embeddings=True)
        scores, idxs = self.index.search(np.asarray(q_emb, dtype="float32"), top_k)
        results: List[Tuple[str, float]] = []
        for score, idx in zip(scores[0], idxs[0]):
            if 0 <= idx < len(self.node_ids):
                results.append((self.node_ids[idx], float(score)))
        return results


if __name__ == "__main__":
    vi = VectorIndex()
    vi.build_from_kg()

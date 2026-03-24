from __future__ import annotations

from typing import Any

import numpy as np
from sentence_transformers import CrossEncoder

from app.store.bm25_store import BM25Store
from app.store.vector_store import VectorStore


class HybridRetriever:
    def __init__(
        self,
        vector_store: VectorStore,
        bm25_store: BM25Store,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        candidate_pool: int = 20,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.candidate_pool = max(candidate_pool, 4)
        self.reranker: CrossEncoder | None = None
        try:
            self.reranker = CrossEncoder(reranker_model)
        except Exception:
            self.reranker = None

    @staticmethod
    def _merge_hits(
        vector_hits: list[dict[str, Any]],
        bm25_hits: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}

        for hit in vector_hits:
            chunk_id = hit["chunk_id"]
            merged[chunk_id] = {
                "chunk_id": chunk_id,
                "text": hit["text"],
                "metadata": hit.get("metadata", {}),
                "vector_score": float(hit.get("score", 0.0)),
                "bm25_score": 0.0,
            }

        for hit in bm25_hits:
            chunk_id = hit["chunk_id"]
            if chunk_id not in merged:
                merged[chunk_id] = {
                    "chunk_id": chunk_id,
                    "text": hit["text"],
                    "metadata": hit.get("metadata", {}),
                    "vector_score": 0.0,
                    "bm25_score": float(hit.get("score", 0.0)),
                }
            else:
                merged[chunk_id]["bm25_score"] = float(hit.get("score", 0.0))

        reranked = []
        for chunk_id, item in merged.items():
            hybrid_score = 0.55 * item["vector_score"] + 0.45 * item["bm25_score"]
            reranked.append(
                {
                    "chunk_id": chunk_id,
                    "text": item["text"],
                    "metadata": item["metadata"],
                    "vector_score": item["vector_score"],
                    "bm25_score": item["bm25_score"],
                    "score": hybrid_score,
                }
            )

        reranked.sort(key=lambda x: x["score"], reverse=True)
        return reranked[:top_k]

    def _rerank(self, query: str, candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        if not candidates:
            return []
        if not self.reranker:
            return candidates[:top_k]

        pairs = [(query, candidate["text"]) for candidate in candidates]
        scores = self.reranker.predict(pairs)
        scores = np.array(scores, dtype=float)

        # Min-max normalization to blend with hybrid score.
        min_score = float(scores.min()) if len(scores) else 0.0
        max_score = float(scores.max()) if len(scores) else 1.0
        scale = max(max_score - min_score, 1e-8)

        reranked = []
        for idx, candidate in enumerate(candidates):
            rerank_score = (float(scores[idx]) - min_score) / scale
            combined = 0.75 * rerank_score + 0.25 * float(candidate.get("score", 0.0))
            enriched = dict(candidate)
            enriched["rerank_score"] = rerank_score
            enriched["score"] = combined
            reranked.append(enriched)

        reranked.sort(key=lambda x: x["score"], reverse=True)
        return reranked[:top_k]

    def retrieve(self, query: str, source_file: str | None = None, top_k: int = 8) -> list[dict[str, Any]]:
        pool = max(self.candidate_pool, top_k * 2)
        vector_hits = self.vector_store.query(query=query, top_k=pool, source_file=source_file)
        bm25_hits = self.bm25_store.query(query=query, top_k=pool, source_file=source_file)
        merged = self._merge_hits(vector_hits=vector_hits, bm25_hits=bm25_hits, top_k=pool)
        return self._rerank(query=query, candidates=merged, top_k=top_k)

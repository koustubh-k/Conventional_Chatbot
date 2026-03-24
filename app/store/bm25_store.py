from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi


TOKEN_PATTERN = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


class BM25Store:
    def __init__(self, persist_dir: str, filename: str = "bm25_chunks.json") -> None:
        self.persist_path = Path(persist_dir) / filename
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)

        self._docs: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self._load()

    def _load(self) -> None:
        if not self.persist_path.exists():
            return
        with self.persist_path.open("r", encoding="utf-8") as f:
            self._docs = json.load(f)
        self._rebuild_index()

    def _save(self) -> None:
        with self.persist_path.open("w", encoding="utf-8") as f:
            json.dump(self._docs, f, ensure_ascii=True, indent=2)

    def _rebuild_index(self) -> None:
        if not self._docs:
            self._bm25 = None
            return
        tokenized_corpus = [doc["tokens"] for doc in self._docs]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def add_chunks(self, chunks: list[dict[str, Any]]) -> None:
        if not chunks:
            return

        existing_ids = {doc["chunk_id"] for doc in self._docs}
        new_docs = []
        for chunk in chunks:
            chunk_id = chunk["chunk_id"]
            if chunk_id in existing_ids:
                continue
            text = chunk.get("text", "")
            metadata = {k: v for k, v in chunk.items() if k != "text"}
            new_docs.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "tokens": _tokenize(text),
                    "metadata": metadata,
                }
            )

        if not new_docs:
            return

        self._docs.extend(new_docs)
        self._rebuild_index()
        self._save()

    def query(self, query: str, top_k: int = 8, source_file: str | None = None) -> list[dict[str, Any]]:
        if not self._bm25 or not self._docs:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        raw_scores = self._bm25.get_scores(query_tokens)
        indexed_scores = list(enumerate(raw_scores))
        if source_file:
            indexed_scores = [
                (idx, score)
                for idx, score in indexed_scores
                if self._docs[idx]["metadata"].get("source_file") == source_file
            ]
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        best = indexed_scores[:top_k]
        if not best:
            return []

        max_score = max(score for _, score in best) or 1.0
        hits: list[dict[str, Any]] = []
        for idx, score in best:
            doc = self._docs[idx]
            hits.append(
                {
                    "chunk_id": doc["chunk_id"],
                    "text": doc["text"],
                    "score": float(score) / float(max_score),
                    "source": "bm25",
                    "metadata": doc["metadata"],
                }
            )
        return hits

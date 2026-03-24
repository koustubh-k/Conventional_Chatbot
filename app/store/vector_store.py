from __future__ import annotations

from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer


class VectorStore:
    def __init__(self, persist_dir: str, embedding_model: str, collection_name: str = "rag_chunks") -> None:
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embedding_model = SentenceTransformer(embedding_model)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[dict[str, Any]]) -> None:
        if not chunks:
            return

        ids = [chunk["chunk_id"] for chunk in chunks]
        texts = [chunk["text"] for chunk in chunks]
        metadatas = [
            {k: v for k, v in chunk.items() if k not in {"text"}}
            for chunk in chunks
        ]
        embeddings = self.embedding_model.encode(texts, normalize_embeddings=True).tolist()

        self.collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    def query(self, query: str, top_k: int = 8, source_file: str | None = None) -> list[dict[str, Any]]:
        where: dict[str, Any] | None = {"source_file": source_file} if source_file else None
        query_embedding = self.embedding_model.encode([query], normalize_embeddings=True).tolist()

        result = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            where=where,
        )

        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        hits: list[dict[str, Any]] = []
        for idx, chunk_id in enumerate(ids):
            distance = distances[idx] if idx < len(distances) else 1.0
            score = max(0.0, 1.0 - float(distance))
            metadata = metadatas[idx] if idx < len(metadatas) else {}
            hits.append(
                {
                    "chunk_id": chunk_id,
                    "text": docs[idx] if idx < len(docs) else "",
                    "score": score,
                    "source": "vector",
                    "metadata": metadata,
                }
            )
        return hits

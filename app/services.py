from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from groq import Groq

from app.agent.graph import build_retrieval_graph
from app.agent.nodes import AgentNodes
from app.agent.retriever import HybridRetriever
from app.config import get_settings
from app.store.bm25_store import BM25Store
from app.store.vector_store import VectorStore


settings = get_settings()
groq_client = Groq(api_key=settings.groq_api_key) if settings.groq_api_key else None
vector_store = VectorStore(
    persist_dir=str(settings.vector_db_path),
    embedding_model=settings.retrieval_embedding_model,
)
bm25_store = BM25Store(persist_dir=str(settings.bm25_path))
retriever = HybridRetriever(
    vector_store=vector_store,
    bm25_store=bm25_store,
    reranker_model=settings.retrieval_reranker_model,
    candidate_pool=settings.retrieval_candidate_pool,
)
agent_nodes = AgentNodes(retriever=retriever, groq_client=groq_client, settings=settings) if groq_client else None
retrieval_graph = build_retrieval_graph(agent_nodes) if agent_nodes else None

_DOC_REGISTRY_PATH = Path(settings.output_path) / "doc_registry.json"
_SESSIONS: dict[str, dict[str, Any]] = {}


def _load_registry() -> dict[str, Any]:
    if not _DOC_REGISTRY_PATH.exists():
        return {}
    with _DOC_REGISTRY_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_registry(payload: dict[str, Any]) -> None:
    with _DOC_REGISTRY_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=True, indent=2)


def summarize_chunks(chunks: list[dict[str, Any]], max_chunks: int = 5, max_chars: int = 1500) -> str:
    if not chunks:
        return ""
    texts = [chunk.get("text", "") for chunk in chunks[:max_chunks]]
    summary = "\n".join(texts)
    return summary[:max_chars]


def save_document_metadata(source_file: str, chunk_count: int, summary: str, suggestions: list[str]) -> None:
    registry = _load_registry()
    registry[source_file] = {
        "source_file": source_file,
        "chunk_count": chunk_count,
        "summary": summary,
        "suggestions": suggestions,
    }
    _save_registry(registry)


def get_document_metadata(source_file: str) -> dict[str, Any] | None:
    return _load_registry().get(source_file)


def get_session(session_id: str) -> dict[str, Any]:
    if session_id not in _SESSIONS:
        _SESSIONS[session_id] = {
            "asked_questions": [],
            "last_followups": [],
            "last_answer": "",
            "source_file": None,
        }
    return _SESSIONS[session_id]

from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.ingest.docx_loader import load_docx_chunks
from app.ingest.pdf_loader import load_pdf_chunks
from app.services import (
    agent_nodes,
    bm25_store,
    save_document_metadata,
    settings,
    summarize_chunks,
    vector_store,
)


router = APIRouter(prefix="/ingest", tags=["ingest"])


@router.post("")
async def ingest_document(
    file: UploadFile = File(...),
    use_semantic_chunking: bool = Form(default=True),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename missing")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pdf", ".docx"}:
        raise HTTPException(status_code=400, detail="Only PDF and DOCX are supported")

    file_bytes = await file.read()
    file_hash = hashlib.md5(file_bytes).hexdigest()
    target_path = settings.upload_path / file.filename
    target_path.write_bytes(file_bytes)

    if suffix == ".pdf":
        chunks = load_pdf_chunks(
            file_path=target_path,
            settings=settings,
            use_semantic_chunking=use_semantic_chunking,
        )
    else:
        chunks = load_docx_chunks(
            file_path=target_path,
            settings=settings,
            use_semantic_chunking=use_semantic_chunking,
        )

    if not chunks:
        raise HTTPException(status_code=400, detail="No extractable text found in document")

    vector_store.add_chunks(chunks)
    bm25_store.add_chunks(chunks)

    summary = summarize_chunks(chunks)
    suggestions = agent_nodes.suggest_initial_questions(chunks, count=5) if agent_nodes else []
    fallback = agent_nodes.default_initial_questions() if agent_nodes else [
        "Summarize this document in 8 key points.",
        "What are the main goals and conclusions?",
        "What should I ask next to understand this better?",
    ]
    merged_suggestions: list[str] = []
    seen: set[str] = set()
    for question in suggestions + fallback:
        key = question.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        merged_suggestions.append(question.strip())
        if len(merged_suggestions) >= 7:
            break

    save_document_metadata(
        source_file=file.filename,
        chunk_count=len(chunks),
        summary=summary,
        suggestions=merged_suggestions,
    )

    return {
        "source_file": file.filename,
        "file_hash": file_hash,
        "chunks_indexed": len(chunks),
        "semantic_chunking": use_semantic_chunking,
        "suggested_questions": merged_suggestions,
    }

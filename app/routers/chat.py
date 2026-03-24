from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.services import (
    agent_nodes,
    get_document_metadata,
    get_session,
    groq_client,
    retrieval_graph,
    settings,
)


router = APIRouter(prefix="/chat", tags=["chat"])


class ChatRequest(BaseModel):
    question: str = Field(min_length=2)
    session_id: str = Field(min_length=2)
    source_file: str | None = None


def _build_context(docs: list[dict[str, Any]], max_docs: int = 6, max_chars: int = 1200) -> str:
    lines = []
    for doc in docs[:max_docs]:
        metadata = doc.get("metadata", {})
        heading = metadata.get("section_heading") or metadata.get("page") or ""
        text = (doc.get("text") or "").replace("\n", " ").strip()
        lines.append(f"[{doc.get('chunk_id')} | {heading}] {text[:max_chars]}")
    return "\n\n".join(lines)


@router.post("")
async def chat(req: ChatRequest):
    if not groq_client or not retrieval_graph or not agent_nodes:
        raise HTTPException(status_code=500, detail="LLM services are not configured")

    session = get_session(req.session_id)
    asked_questions = list(session.get("asked_questions", []))
    metadata = get_document_metadata(req.source_file) if req.source_file else None
    doc_summary = (metadata or {}).get("summary", "")

    retrieval_state = {
        "question": req.question,
        "current_question": req.question,
        "source_file": req.source_file,
        "retry_count": 0,
        "max_retries": settings.max_query_retries,
    }
    try:
        graph_result = retrieval_graph.invoke(retrieval_state)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval pipeline failed: {exc}") from exc
    docs = graph_result.get("filtered_docs") or graph_result.get("retrieved_docs", [])
    context = _build_context(docs)

    if not context:
        async def empty_stream():
            payload = {
                "answer": "I could not find relevant content in the uploaded document.",
                "followups": agent_nodes.default_followups(req.question),
            }
            yield f"event: done\ndata: {json.dumps(payload)}\n\n"

        return StreamingResponse(
            empty_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    prompt = (
        "Answer the question using only the retrieved context.\n"
        "If context is insufficient, say what is missing.\n"
        "Cite chunk ids inline like [chunk_id].\n\n"
        f"Question: {req.question}\n\n"
        f"Context:\n{context}"
    )

    async def event_stream():
        answer_parts: list[str] = []
        try:
            stream = groq_client.chat.completions.create(
                model=settings.groq_model,
                temperature=0.2,
                messages=[{"role": "user", "content": prompt}],
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                if not delta:
                    continue
                answer_parts.append(delta)
                yield f"event: token\ndata: {json.dumps({'text': delta})}\n\n"
        except Exception as exc:
            partial_answer = "".join(answer_parts).strip()
            if not partial_answer:
                partial_answer = f"I hit a streaming issue while generating the answer: {exc}"

            history = asked_questions + [req.question]
            fallback_followups = agent_nodes.default_followups(req.question)
            session["asked_questions"] = history
            session["last_followups"] = fallback_followups
            session["last_answer"] = partial_answer
            session["source_file"] = req.source_file
            error_payload = {
                "answer": partial_answer,
                "followups": fallback_followups,
                "error": "stream_interrupted",
            }
            yield f"event: done\ndata: {json.dumps(error_payload)}\n\n"
            return

        answer = "".join(answer_parts).strip()
        history = asked_questions + [req.question]
        followups = agent_nodes.suggest_followup_questions(
            original_question=req.question,
            answer=answer,
            doc_summary=doc_summary,
            chat_history_questions=history,
            count=3,
        )
        if not followups:
            followups = agent_nodes.default_followups(req.question)

        session["asked_questions"] = history
        session["last_followups"] = followups
        session["last_answer"] = answer
        session["source_file"] = req.source_file

        done_payload = {"answer": answer, "followups": followups}
        yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

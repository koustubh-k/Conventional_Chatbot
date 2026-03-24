from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.services import get_document_metadata, get_session


router = APIRouter(prefix="/suggest", tags=["suggest"])


@router.get("")
async def suggest_initial_questions(source_file: str = Query(...)):
    metadata = get_document_metadata(source_file)
    if not metadata:
        raise HTTPException(status_code=404, detail="Document metadata not found")
    return {
        "source_file": source_file,
        "suggestions": metadata.get("suggestions", []),
    }


@router.get("/followup")
async def suggest_followup_questions(session_id: str = Query(...)):
    session = get_session(session_id)
    return {
        "session_id": session_id,
        "followups": session.get("last_followups", []),
    }

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers.chat import router as chat_router
from app.routers.ingest import router as ingest_router
from app.routers.suggest import router as suggest_router


app = FastAPI(title="Conventional Chatbot - Agentic RAG")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingest_router)
app.include_router(chat_router)
app.include_router(suggest_router)


@app.get("/health")
async def health():
    return {"status": "ok"}

# Conventional Chatbot (Agentic RAG)

## Setup And Run Guide (Detailed)

This section is intentionally first so you can go from zero to running quickly.

### 1. Prerequisites

- Python 3.10+ (Python 3.13 is also compatible in this project).
- `pip` (comes with Python).
- Git (for version control and pushing to GitHub).
- A valid Groq API key.

Check your Python version:

```powershell
python --version
```

### 2. Get The Project

If you do not already have the code locally:

```powershell
git clone https://github.com/koustubh-k/Conventional_Chatbot.git
cd Conventional_Chatbot
```

If you already have this folder, just open terminal in the project root.

### 3. Create And Activate Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create `.env` from `.env.example`:

```powershell
Copy-Item .env.example .env
```

Then open `.env` and set at least:

- `GROQ_API_KEY` (required for chat responses and generated suggestions)

You can keep the default values for everything else at first.

### 6. Run The Backend (FastAPI)

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Backend should be available at:

- API root: `http://127.0.0.1:8000`
- Health check: `http://127.0.0.1:8000/health`
- Swagger docs: `http://127.0.0.1:8000/docs`

### 7. Run The Frontend (Streamlit)

Open a second terminal in the same project, activate virtual env, then:

```powershell
streamlit run ui/streamlit_app.py --server.port 8501
```

UI will be available at:

- `http://localhost:8501`

Optional: if backend is not on `127.0.0.1:8000`, set:

```powershell
$env:API_BASE_URL="http://<your-host>:<port>"
streamlit run ui/streamlit_app.py
```

### 8. First End-To-End Check

1. Open Streamlit UI.
2. Upload a `.pdf` or `.docx`.
3. Wait for successful ingestion message.
4. Ask a question.
5. Confirm answer streams token-by-token and follow-up suggestions appear.

---

## What This Project Does

Conventional Chatbot is an Agentic RAG application for document Q&A:

- Ingests PDF and DOCX documents.
- Chunks content using semantic or standard chunking.
- Indexes chunks into:
  - ChromaDB (dense vector search)
  - BM25 (keyword retrieval)
- Performs hybrid retrieval + reranking.
- Uses a LangGraph retrieval loop to:
  - retrieve docs
  - grade relevance
  - rewrite query and retry when needed
- Streams grounded answers from Groq LLM.
- Generates initial and follow-up question suggestions.

---

## Usage Workflow

1. Upload document (`/ingest`).
2. Backend extracts sections and chunks text.
3. Chunks are indexed in vector + BM25 stores.
4. Ask question (`/chat`).
5. Retrieval graph pulls best chunks (with retry rewrite if weak/no context).
6. LLM answers from retrieved context only and cites chunk IDs.
7. Follow-up suggestions are generated and stored per session.

---

## Architecture Summary

### Components

- **API Layer (FastAPI)**: routing for ingest/chat/suggest.
- **Ingestion Layer**: PDF/DOCX parsing + semantic/standard chunking.
- **Storage Layer**:
  - ChromaDB persistent vector index
  - BM25 JSON index
  - document metadata registry JSON
- **Retrieval Layer**:
  - hybrid merge of vector + BM25
  - cross-encoder reranker
- **Agent Layer (LangGraph)**:
  - `retrieve -> grade -> (rewrite -> retrieve)* -> answerable`
- **UI Layer (Streamlit)**: upload, chat, token stream, suggestions.

### High-Level Flow

```text
Streamlit UI
  -> POST /ingest
      -> loader (PDF/DOCX)
      -> chunker (semantic or standard)
      -> VectorStore + BM25Store
      -> metadata + initial suggestions

Streamlit UI
  -> POST /chat (SSE stream)
      -> LangGraph retrieval loop
      -> filtered context
      -> Groq streamed answer
      -> follow-up suggestions
```

---

## API Reference

### `GET /health`

- Returns service health.
- Response:

```json
{"status":"ok"}
```

### `POST /ingest`

- Multipart form-data:
  - `file`: `.pdf` or `.docx`
  - `use_semantic_chunking`: `true|false` (optional, default `true`)
- Returns indexed chunk count and suggested starter questions.

### `POST /chat`

- JSON body:

```json
{
  "question": "What are the key conclusions?",
  "session_id": "unique-session-id",
  "source_file": "your_file.pdf"
}
```

- Returns Server-Sent Events:
  - `event: token` for incremental text
  - `event: done` with final answer + followups

### `GET /suggest?source_file=<file>`

- Returns initial suggestions saved for that ingested file.

### `GET /suggest/followup?session_id=<id>`

- Returns latest follow-up suggestions for a chat session.

---

## Configuration Reference

Environment variables loaded by backend (`app/config.py`):

| Variable | Default | Required | Purpose |
|---|---|---|---|
| `GROQ_API_KEY` | `""` | Yes | Enables LLM-powered chat and suggestions |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | No | Main answer and suggestion model |
| `GRADE_MODEL` | `llama-3.1-8b-instant` | No | Retrieval grading and query rewrite model |
| `OUTPUT_DIR` | `outputs` | No | Base persistence folder |
| `RETRIEVAL_CHUNK_SIZE` | `700` | No | Chunk size for splitter |
| `RETRIEVAL_OVERLAP` | `120` | No | Chunk overlap |
| `RETRIEVAL_WEAK_THRESHOLD` | `0.35` | No | Score fallback threshold when grading returns empty |
| `RETRIEVAL_BACKEND` | `hybrid` | No | Reserved toggle (current implementation is hybrid) |
| `RETRIEVAL_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | No | Embedding model |
| `RETRIEVAL_RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | No | Cross-encoder reranker |
| `RETRIEVAL_CANDIDATE_POOL` | `20` | No | Candidate pool before rerank |
| `MAX_QUERY_RETRIES` | `2` | No | Max query rewrite retries in graph |
| `TARGET_SIMILARITY_SCORE` | `80` | No | Reserved score target (currently not used in routing) |
| `WEB_SEARCH_MODE` | `domain_once` | No | Reserved for future web-search expansion |
| `WEB_SEARCH_TOP_K` | `3` | No | Reserved for future web-search expansion |
| `WEB_SEARCH_TIMEOUT_SECONDS` | `12` | No | Reserved for future web-search expansion |

Frontend env variable:

| Variable | Default | Required | Purpose |
|---|---|---|---|
| `API_BASE_URL` | `http://127.0.0.1:8000` | No | Streamlit target backend base URL |

---

## Project Structure

```text
Conventional_Chatbot/
|-- app/
|   |-- agent/          # LangGraph state, nodes, retriever integration
|   |-- ingest/         # PDF/DOCX loaders + chunking
|   |-- routers/        # FastAPI endpoints (ingest/chat/suggest)
|   |-- store/          # Chroma vector store + BM25 store
|   |-- config.py       # Environment-driven settings
|   |-- services.py     # Shared singletons and registry/session helpers
|   `-- main.py         # FastAPI app entrypoint
|-- ui/
|   `-- streamlit_app.py
|-- outputs/            # Runtime data (ignored by git)
|-- requirements.txt
|-- .env.example
`-- README.md
```

---

## Persistence And Runtime Files

By default, runtime artifacts are written to `outputs/`:

- `outputs/uploads/` uploaded source documents
- `outputs/vector_db/` ChromaDB files
- `outputs/bm25/bm25_chunks.json` BM25 corpus index
- `outputs/doc_registry.json` document-level metadata and suggestions

If you want a clean reset of indexed data, stop services and delete `outputs/`.

---

## Troubleshooting

### `LLM services are not configured` on `/chat`

- Cause: `GROQ_API_KEY` missing/invalid.
- Fix: set valid key in `.env`, restart backend.

### Streamlit shows ingestion/chat request failures

- Confirm backend is running and reachable at `API_BASE_URL`.
- Check `http://127.0.0.1:8000/health`.
- Verify firewall/proxy is not blocking local ports.

### Slow first run

- Sentence-transformer models download on first use.
- This is expected; later runs are faster due to local cache.

### No meaningful answers

- Ensure document has extractable text (not scanned image-only PDF).
- Try disabling semantic chunking for certain document layouts.
- Increase `RETRIEVAL_CANDIDATE_POOL` if recall is too low.

---

## Developer Notes

- Chat responses are intentionally constrained to retrieved context.
- Chunk IDs are included as inline citations in model prompt instructions.
- Sessions are in-memory (`_SESSIONS` in `app/services.py`) and reset when backend restarts.
- CORS is currently open (`allow_origins=["*"]`) for local/dev convenience.

---

## Security Notes

- Do not commit `.env` or API keys.
- Rotate API keys if they were ever exposed.
- For production, restrict CORS and add auth/rate limiting.


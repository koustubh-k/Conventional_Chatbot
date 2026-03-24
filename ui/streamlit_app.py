from __future__ import annotations

import hashlib
import json
import os
import uuid

import requests
import streamlit as st
from requests.exceptions import ChunkedEncodingError, RequestException


API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


def _ensure_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "source_file" not in st.session_state:
        st.session_state.source_file = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "initial_suggestions" not in st.session_state:
        st.session_state.initial_suggestions = []
    if "followups" not in st.session_state:
        st.session_state.followups = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = ""
    if "last_uploaded_hash" not in st.session_state:
        st.session_state.last_uploaded_hash = None
    if "last_semantic_flag" not in st.session_state:
        st.session_state.last_semantic_flag = None
    if "upload_error" not in st.session_state:
        st.session_state.upload_error = ""


def ingest_file(uploaded_file, use_semantic_chunking: bool) -> None:
    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
    data = {"use_semantic_chunking": str(use_semantic_chunking).lower()}
    response = requests.post(f"{API_BASE}/ingest", files=files, data=data, timeout=180)
    response.raise_for_status()
    payload = response.json()
    st.session_state.source_file = payload["source_file"]
    st.session_state.initial_suggestions = payload.get("suggested_questions", [])
    st.success(f"Indexed {payload['chunks_indexed']} chunks from {payload['source_file']}.")


def _get_default_followups(question: str) -> list[str]:
    return [
        f"Can you summarize the answer to: {question}?",
        "What is the evidence from the document for this?",
        "What should I ask next to go deeper?",
    ]


def stream_chat(question: str) -> tuple[str, list[str]]:
    payload = {
        "question": question,
        "session_id": st.session_state.session_id,
        "source_file": st.session_state.source_file,
    }

    placeholder = st.empty()
    answer = ""
    followups: list[str] = []
    event = None

    try:
        with requests.post(
            f"{API_BASE}/chat",
            json=payload,
            stream=True,
            timeout=(20, 300),
        ) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if line.startswith("event:"):
                    event = line.split(":", 1)[1].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                data = line.split(":", 1)[1].strip()
                try:
                    packet = json.loads(data)
                except json.JSONDecodeError:
                    continue

                if event == "token":
                    token = packet.get("text", "")
                    answer += token
                    placeholder.markdown(answer)
                elif event == "done":
                    followups = packet.get("followups", [])
                    if packet.get("answer"):
                        answer = packet["answer"]
                        placeholder.markdown(answer)
    except ChunkedEncodingError:
        if not answer:
            answer = (
                "The connection dropped while streaming the response. "
                "Please retry the same question."
            )
        placeholder.markdown(answer)
        followups = followups or _get_default_followups(question)
    except RequestException as exc:
        answer = f"Request failed: {exc}"
        placeholder.markdown(answer)
        followups = followups or _get_default_followups(question)

    if not followups:
        followups = _get_default_followups(question)

    return answer, followups


def render_suggestion_buttons(items: list[str], key_prefix: str) -> None:
    for idx, item in enumerate(items):
        if st.button(item, key=f"{key_prefix}_{idx}", use_container_width=True):
            st.session_state.pending_question = item


def main() -> None:
    st.set_page_config(page_title="Conventional Chatbot", page_icon="C", layout="wide")
    _ensure_state()

    st.title("Agentic RAG Chatbot")
    st.caption("Upload a PDF or DOCX, then ask questions with hybrid retrieval + follow-up suggestions.")

    with st.sidebar:
        st.subheader("Document")
        use_semantic = st.checkbox(
            "Use semantic chunking",
            value=True,
            help="Keeps sentence-level meaning grouped for structured sections.",
        )
        uploaded_file = st.file_uploader("Upload PDF or DOCX", type=["pdf", "docx"])
        if uploaded_file:
            uploaded_bytes = uploaded_file.getvalue()
            upload_hash = hashlib.md5(uploaded_bytes).hexdigest()
            should_reingest = (
                upload_hash != st.session_state.last_uploaded_hash
                or use_semantic != st.session_state.last_semantic_flag
            )
            if should_reingest:
                with st.spinner("Ingesting document..."):
                    try:
                        ingest_file(uploaded_file, use_semantic_chunking=use_semantic)
                        st.session_state.last_uploaded_hash = upload_hash
                        st.session_state.last_semantic_flag = use_semantic
                        st.session_state.upload_error = ""
                    except RequestException as exc:
                        st.session_state.upload_error = str(exc)

        if st.session_state.upload_error:
            st.error(f"Ingestion failed: {st.session_state.upload_error}")

        if st.session_state.source_file:
            st.info(f"Current source: {st.session_state.source_file}")

    if st.session_state.initial_suggestions:
        st.subheader("Try These Questions")
        render_suggestion_buttons(st.session_state.initial_suggestions, "initial")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask a question about your uploaded document")
    if st.session_state.pending_question:
        question = st.session_state.pending_question
        st.session_state.pending_question = ""

    if question:
        if not st.session_state.source_file:
            st.warning("Upload and ingest a document before asking questions.")
            return
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            answer, followups = stream_chat(question)
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.session_state.followups = followups

    if st.session_state.followups:
        st.subheader("Follow-up Questions")
        render_suggestion_buttons(st.session_state.followups, "followup")


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
from typing import Any

from groq import Groq

from app.agent.retriever import HybridRetriever
from app.agent.state import AgentState
from app.config import Settings


def _safe_json_parse(text: str, default: Any) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
    return default


def _format_docs_for_prompt(docs: list[dict[str, Any]], limit: int = 8, max_chars: int = 800) -> str:
    lines = []
    for doc in docs[:limit]:
        text = doc.get("text", "").strip().replace("\n", " ")
        lines.append(
            f"- id={doc.get('chunk_id')} score={doc.get('score', 0):.3f} "
            f"section={doc.get('metadata', {}).get('section_heading', '')}: {text[:max_chars]}"
        )
    return "\n".join(lines)


class AgentNodes:
    def __init__(self, retriever: HybridRetriever, groq_client: Groq, settings: Settings) -> None:
        self.retriever = retriever
        self.client = groq_client
        self.settings = settings

    def retrieve_docs(self, state: AgentState) -> AgentState:
        query = state.get("current_question") or state.get("question", "")
        source_file = state.get("source_file")
        docs = self.retriever.retrieve(query=query, source_file=source_file, top_k=10)
        return {"retrieved_docs": docs}

    def grade_docs(self, state: AgentState) -> AgentState:
        docs = state.get("retrieved_docs", [])
        if not docs:
            return {"filtered_docs": []}

        prompt = (
            "You are a retrieval relevance grader.\n"
            "Given a user question and candidate chunks, return JSON with relevant_ids array.\n"
            "Only include ids that directly help answer the question.\n"
            "Output format: {\"relevant_ids\": [\"id1\", \"id2\"]}\n\n"
            f"Question: {state.get('question', '')}\n"
            f"Candidates:\n{_format_docs_for_prompt(docs)}"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.settings.grade_model,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.choices[0].message.content or ""
            payload = _safe_json_parse(text, default={"relevant_ids": []})
            relevant_ids = set(payload.get("relevant_ids", []))
        except Exception:
            relevant_ids = set()

        filtered = [doc for doc in docs if doc.get("chunk_id") in relevant_ids]
        if not filtered:
            fallback = [
                doc
                for doc in docs
                if float(doc.get("score", 0.0)) >= self.settings.retrieval_weak_threshold
            ]
            filtered = fallback[:4]

        return {"filtered_docs": filtered}

    def should_rewrite(self, state: AgentState) -> str:
        docs = state.get("filtered_docs", [])
        retry_count = int(state.get("retry_count", 0))
        if docs:
            return "answerable"
        if retry_count < state.get("max_retries", self.settings.max_query_retries):
            return "retry"
        return "answerable"

    def rewrite_query(self, state: AgentState) -> AgentState:
        retry_count = int(state.get("retry_count", 0)) + 1
        original_question = state.get("question", "")
        query = state.get("current_question", original_question)

        prompt = (
            "Rewrite the user question for better document retrieval.\n"
            "Keep intent unchanged, add concrete keywords, and be concise.\n"
            f"Original question: {original_question}\n"
            f"Current query: {query}\n"
            "Return one line only."
        )

        rewritten = query
        try:
            response = self.client.chat.completions.create(
                model=self.settings.grade_model,
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}],
            )
            candidate = (response.choices[0].message.content or "").strip()
            if candidate:
                rewritten = candidate.splitlines()[0].strip()
        except Exception:
            pass

        return {"retry_count": retry_count, "current_question": rewritten}

    def suggest_initial_questions(self, chunks: list[dict[str, Any]], count: int = 5) -> list[str]:
        if not chunks:
            return []

        sample = []
        if len(chunks) <= 3:
            sample = chunks
        else:
            sample = [chunks[0], chunks[len(chunks) // 2], chunks[-1]]
        excerpt = "\n\n".join(chunk.get("text", "")[:800] for chunk in sample)

        prompt = (
            "Based on this document excerpt, generate specific, insightful questions.\n"
            f"Return a JSON array with exactly {count} strings.\n\n"
            f"{excerpt}"
        )
        try:
            response = self.client.chat.completions.create(
                model=self.settings.groq_model,
                temperature=0.2,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.choices[0].message.content or "[]"
            parsed = _safe_json_parse(text, default=[])
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()][:count]
        except Exception:
            pass
        return []

    def suggest_followup_questions(
        self,
        original_question: str,
        answer: str,
        doc_summary: str,
        chat_history_questions: list[str],
        count: int = 3,
    ) -> list[str]:
        history_text = ", ".join(chat_history_questions[-10:])
        prompt = (
            "Given the question, answer, and doc summary, suggest natural follow-up questions.\n"
            f"Avoid repeating these existing questions: {history_text}\n"
            f"Return a JSON array with exactly {count} strings.\n\n"
            f"Question: {original_question}\n\n"
            f"Answer: {answer[:1200]}\n\n"
            f"Doc summary: {doc_summary[:1200]}"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.settings.groq_model,
                temperature=0.3,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.choices[0].message.content or "[]"
            parsed = _safe_json_parse(text, default=[])
            if isinstance(parsed, list):
                seen = {q.strip().lower() for q in chat_history_questions}
                unique = []
                for item in parsed:
                    question = str(item).strip()
                    if not question or question.lower() in seen:
                        continue
                    seen.add(question.lower())
                    unique.append(question)
                    if len(unique) >= count:
                        break
                return unique
        except Exception:
            pass
        return []

    @staticmethod
    def default_initial_questions() -> list[str]:
        return [
            "Summarize this document in 8 key points.",
            "What would you like to know about this document?",
            "What are the main goals and conclusions?",
            "What should I ask next to understand this better?",
            "List important terms, entities, and metrics.",
            "Are there risks, assumptions, or gaps to watch?",
        ]

    @staticmethod
    def default_followups(last_question: str) -> list[str]:
        cleaned = last_question.strip()
        if cleaned.endswith("?"):
            cleaned = cleaned[:-1]
        return [
            f"Can you give a concise summary related to: {cleaned}?",
            "What evidence in the document supports that answer?",
            "What are the most important next questions to ask?",
        ]

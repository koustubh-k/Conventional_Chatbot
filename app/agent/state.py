from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    question: str
    current_question: str
    source_file: str | None
    retrieved_docs: list[dict[str, Any]]
    filtered_docs: list[dict[str, Any]]
    retry_count: int
    max_retries: int
    asked_questions: list[str]
    answer: str
    followup_questions: list[str]

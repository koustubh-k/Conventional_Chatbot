from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")


@lru_cache(maxsize=2)
def _get_embedder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def _split_sentences(text: str) -> list[str]:
    sentences = [s.strip() for s in SENTENCE_PATTERN.split(text) if s.strip()]
    return sentences or [text]


def semantic_chunk_text(
    text: str,
    model_name: str,
    chunk_size: int,
    chunk_overlap: int,
    similarity_floor: float = 0.65,
) -> list[str]:
    sentences = _split_sentences(text)
    if len(sentences) <= 2:
        return [text]

    embedder = _get_embedder(model_name)
    sentence_embeddings = embedder.encode(sentences, normalize_embeddings=True)

    chunks: list[str] = []
    current: list[str] = [sentences[0]]
    current_len = len(sentences[0])

    for idx in range(1, len(sentences)):
        sentence = sentences[idx]
        prev_vector = sentence_embeddings[idx - 1]
        next_vector = sentence_embeddings[idx]
        similarity = float(np.dot(prev_vector, next_vector))

        should_split = similarity < similarity_floor or (current_len + len(sentence) + 1) > chunk_size
        if should_split:
            chunks.append(" ".join(current).strip())
            if chunk_overlap > 0 and chunks:
                overlap_tail = chunks[-1][-chunk_overlap:]
                current = [overlap_tail, sentence]
                current_len = len(overlap_tail) + len(sentence) + 1
            else:
                current = [sentence]
                current_len = len(sentence)
        else:
            current.append(sentence)
            current_len += len(sentence) + 1

    if current:
        chunks.append(" ".join(current).strip())

    return [c for c in chunks if c]


def standard_chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return [chunk for chunk in splitter.split_text(text) if chunk.strip()]


def chunk_sections(
    sections: list[dict[str, Any]],
    source_file: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
    use_semantic_chunking: bool,
) -> list[dict[str, Any]]:
    all_chunks: list[dict[str, Any]] = []
    global_chunk_idx = 0

    for section in sections:
        section_text = section.get("text", "").strip()
        if not section_text:
            continue

        semantic_candidate = use_semantic_chunking and len(section_text) > chunk_size
        if semantic_candidate:
            section_chunks = semantic_chunk_text(
                text=section_text,
                model_name=embedding_model,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        else:
            section_chunks = standard_chunk_text(
                text=section_text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

        char_start = 0
        for local_chunk_idx, chunk_text in enumerate(section_chunks):
            all_chunks.append(
                {
                    "chunk_id": f"{source_file}_chunk_{global_chunk_idx:04d}",
                    "text": chunk_text,
                    "source_file": source_file,
                    "page": section.get("page"),
                    "page_estimate": section.get("page_estimate"),
                    "section_heading": section.get("section_heading", ""),
                    "char_start": char_start,
                    "section_index": section.get("section_index"),
                    "section_chunk_index": local_chunk_idx,
                }
            )
            global_chunk_idx += 1
            char_start += len(chunk_text)

    return all_chunks

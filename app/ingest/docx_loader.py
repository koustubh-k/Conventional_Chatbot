from __future__ import annotations

from pathlib import Path
from typing import Any

from docx import Document

from app.config import Settings
from app.ingest.chunking import chunk_sections


def _extract_docx_sections(file_path: Path) -> list[dict[str, Any]]:
    doc = Document(str(file_path))
    sections: list[dict[str, Any]] = []

    current_heading = "Document"
    current_lines: list[str] = []
    current_page_estimate = 1

    def flush_section() -> None:
        if not current_lines:
            return
        sections.append(
            {
                "section_heading": current_heading,
                "page_estimate": current_page_estimate,
                "text": "\n".join(current_lines).strip(),
                "section_index": len(sections),
            }
        )

    for idx, paragraph in enumerate(doc.paragraphs):
        text = paragraph.text.strip()
        if not text:
            continue
        style_name = paragraph.style.name if paragraph.style else ""
        is_heading = style_name.lower().startswith("heading")

        if is_heading:
            flush_section()
            current_heading = text
            current_page_estimate = (idx // 40) + 1
            current_lines = []
            continue

        current_lines.append(text)

    flush_section()
    return sections


def load_docx_chunks(
    file_path: str | Path,
    settings: Settings,
    use_semantic_chunking: bool = True,
) -> list[dict[str, Any]]:
    path = Path(file_path)
    source_file = path.name
    sections = _extract_docx_sections(path)

    if not sections:
        return []

    chunks = chunk_sections(
        sections=sections,
        source_file=source_file,
        chunk_size=settings.retrieval_chunk_size,
        chunk_overlap=settings.retrieval_overlap,
        embedding_model=settings.retrieval_embedding_model,
        use_semantic_chunking=use_semantic_chunking,
    )
    return chunks

from __future__ import annotations

from pathlib import Path
from typing import Any

import fitz
import numpy as np

from app.config import Settings
from app.ingest.chunking import chunk_sections


def _extract_pdf_sections(file_path: Path) -> list[dict[str, Any]]:
    sections: list[dict[str, Any]] = []
    doc = fitz.open(file_path)

    font_sizes: list[float] = []
    extracted_lines: list[dict[str, Any]] = []
    for page_number, page in enumerate(doc, start=1):
        page_dict = page.get_text("dict")
        for block in page_dict.get("blocks", []):
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                text = "".join(span.get("text", "") for span in spans).strip()
                if not text:
                    continue
                max_font = max((float(span.get("size", 0)) for span in spans), default=0.0)
                font_sizes.append(max_font)
                extracted_lines.append(
                    {
                        "text": text,
                        "font_size": max_font,
                        "page": page_number,
                    }
                )

    if not extracted_lines:
        return []

    threshold = float(np.percentile(font_sizes, 80)) if font_sizes else 0.0
    current_heading = "Document"
    current_page = 1
    current_lines: list[str] = []

    def flush_section() -> None:
        if not current_lines:
            return
        sections.append(
            {
                "section_heading": current_heading,
                "page": current_page,
                "text": "\n".join(current_lines).strip(),
                "section_index": len(sections),
            }
        )

    for line in extracted_lines:
        text = line["text"]
        font_size = line["font_size"]
        is_heading = font_size >= (threshold + 0.5) and len(text) <= 160
        if is_heading:
            flush_section()
            current_heading = text
            current_page = line["page"]
            current_lines = []
            continue
        current_lines.append(text)

    flush_section()
    doc.close()

    return sections


def load_pdf_chunks(
    file_path: str | Path,
    settings: Settings,
    use_semantic_chunking: bool = True,
) -> list[dict[str, Any]]:
    path = Path(file_path)
    source_file = path.name
    sections = _extract_pdf_sections(path)

    if not sections:
        doc = fitz.open(path)
        page_sections = []
        for page_number, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if text.strip():
                page_sections.append(
                    {
                        "section_heading": f"Page {page_number}",
                        "page": page_number,
                        "text": text,
                        "section_index": len(page_sections),
                    }
                )
        doc.close()
        sections = page_sections

    chunks = chunk_sections(
        sections=sections,
        source_file=source_file,
        chunk_size=settings.retrieval_chunk_size,
        chunk_overlap=settings.retrieval_overlap,
        embedding_model=settings.retrieval_embedding_model,
        use_semantic_chunking=use_semantic_chunking,
    )
    return chunks

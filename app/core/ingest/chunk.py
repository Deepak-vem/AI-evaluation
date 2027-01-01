from __future__ import annotations

import json
import re
from pathlib import Path

from app.core.schemas import ChunkRecord, ExtractedPage


def _estimate_tokens(text: str) -> int:
    return max(1, len(re.findall(r"\S+", text)))


def _split_paragraphs(page_text: str) -> list[str]:
    parts = [part.strip() for part in re.split(r"\n\s*\n", page_text) if part.strip()]
    if parts:
        return parts
    return [line.strip() for line in page_text.splitlines() if line.strip()]


def _section_title(candidate: str) -> str | None:
    compact = " ".join(candidate.split())
    if not compact:
        return None
    if len(compact) <= 120 and (compact.isupper() or compact.endswith(":")):
        return compact
    return None


def build_chunks(
    pages: list[ExtractedPage],
    chunk_size_tokens: int,
    overlap_tokens: int,
) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    by_doc: dict[str, list[ExtractedPage]] = {}
    for row in pages:
        by_doc.setdefault(row.doc_name, []).append(row)

    for doc_name, doc_pages in by_doc.items():
        doc_pages = sorted(doc_pages, key=lambda row: row.page_number)
        active_title: str | None = None
        chunk_index = 0

        for page in doc_pages:
            paragraphs = _split_paragraphs(page.page_text)
            current_parts: list[str] = []
            current_tokens = 0

            for paragraph in paragraphs:
                maybe_title = _section_title(paragraph)
                if maybe_title:
                    active_title = maybe_title

                p_tokens = _estimate_tokens(paragraph)
                if current_tokens + p_tokens > chunk_size_tokens and current_parts:
                    chunk_index += 1
                    text = "\n\n".join(current_parts).strip()
                    chunks.append(
                        ChunkRecord(
                            chunk_id=f"{doc_name}-{page.page_number}-{chunk_index}",
                            doc_name=doc_name,
                            page_start=page.page_number,
                            page_end=page.page_number,
                            section_title=active_title,
                            text=text,
                        )
                    )

                    if overlap_tokens > 0:
                        overlap_parts: list[str] = []
                        overlap_count = 0
                        for part in reversed(current_parts):
                            overlap_parts.insert(0, part)
                            overlap_count += _estimate_tokens(part)
                            if overlap_count >= overlap_tokens:
                                break
                        current_parts = overlap_parts
                        current_tokens = sum(_estimate_tokens(part) for part in current_parts)
                    else:
                        current_parts = []
                        current_tokens = 0

                current_parts.append(paragraph)
                current_tokens += p_tokens

            if current_parts:
                chunk_index += 1
                text = "\n\n".join(current_parts).strip()
                chunks.append(
                    ChunkRecord(
                        chunk_id=f"{doc_name}-{page.page_number}-{chunk_index}",
                        doc_name=doc_name,
                        page_start=page.page_number,
                        page_end=page.page_number,
                        section_title=active_title,
                        text=text,
                    )
                )

    return chunks


def write_chunks_jsonl(chunks: list[ChunkRecord], output_path: str) -> None:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.model_dump(), ensure_ascii=False) + "\n")

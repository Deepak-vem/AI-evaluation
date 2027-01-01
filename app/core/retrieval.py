"""Legacy in-memory keyword retrieval. The app itself retrieves from Chroma via app.core.rag.retrieve."""

from __future__ import annotations

import re
from pathlib import Path

from app.core.models import RuntimeSettings


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []

    if chunk_size <= 0:
        return [cleaned]

    step = max(1, chunk_size - max(0, overlap))
    chunks: list[str] = []
    cursor = 0
    text_len = len(cleaned)

    while cursor < text_len:
        end = min(text_len, cursor + chunk_size)
        chunk = cleaned[cursor:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        cursor += step

    return chunks


def _load_source_library_text(sources_dir: str = "data/sources") -> str:
    root = Path(sources_dir)
    if not root.exists() or not root.is_dir():
        return ""

    texts: list[str] = []
    for file in sorted(root.glob("*")):
        if not file.is_file():
            continue
        if file.suffix.lower() not in {".txt", ".md", ".rst"}:
            continue
        try:
            content = file.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if content:
            texts.append(content)
    return "\n\n".join(texts)


def _score_chunk(question_tokens: set[str], chunk: str) -> float:
    chunk_tokens = _tokenize(chunk)
    if not question_tokens or not chunk_tokens:
        return 0.0

    chunk_token_set = set(chunk_tokens)
    overlap = len(question_tokens.intersection(chunk_token_set))
    if overlap == 0:
        return 0.0

    overlap_ratio = overlap / max(1, len(question_tokens))
    token_density = overlap / max(1, len(chunk_tokens))
    return (0.8 * overlap_ratio) + (0.2 * token_density)


def build_rag_context(
    question: str,
    source_text: str,
    settings: RuntimeSettings,
    sources_dir: str = "data/sources",
) -> tuple[str, dict[str, int | bool]]:
    if not settings.rag_enabled:
        return source_text[: settings.max_source_chars], {
            "rag_enabled": False,
            "chunks_considered": 0,
            "chunks_selected": 0,
        }

    corpus_parts = [source_text.strip()]
    if settings.rag_include_source_library:
        library_text = _load_source_library_text(sources_dir=sources_dir)
        if library_text:
            corpus_parts.append(library_text)

    corpus_text = "\n\n".join(part for part in corpus_parts if part)
    chunks = _chunk_text(
        corpus_text,
        chunk_size=settings.rag_chunk_size,
        overlap=settings.rag_chunk_overlap,
    )

    if not chunks:
        return source_text[: settings.max_source_chars], {
            "rag_enabled": True,
            "chunks_considered": 0,
            "chunks_selected": 0,
        }

    question_tokens = set(_tokenize(question))
    scored = [(_score_chunk(question_tokens, chunk), chunk) for chunk in chunks]
    scored.sort(key=lambda item: item[0], reverse=True)

    selected_chunks = [
        chunk for score, chunk in scored[: settings.rag_top_k] if score > 0
    ]
    if not selected_chunks:
        return "", {
            "rag_enabled": True,
            "chunks_considered": len(chunks),
            "chunks_selected": 0,
        }

    retrieved_context = "\n\n---\n\n".join(selected_chunks)
    retrieved_context = retrieved_context[: settings.max_source_chars]

    return retrieved_context, {
        "rag_enabled": True,
        "chunks_considered": len(chunks),
        "chunks_selected": len(selected_chunks),
    }

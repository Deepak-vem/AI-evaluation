from __future__ import annotations

import sys

from app.core.ingest.embed import EmbeddingClient
from app.core.schemas import RetrievalChunk, RuntimeSettings


def retrieve_top_chunks(
    question: str,
    settings: RuntimeSettings,
    embed_client: EmbeddingClient,
) -> list[RetrievalChunk]:
    try:
        import chromadb
    except Exception as exc:
        python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        raise RuntimeError(
            "Unable to import Chroma. Install dependencies from requirements.txt "
            "in a Python 3.11/3.12 environment "
            f"(current interpreter: {python_version})."
        ) from exc

    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    collection = client.get_or_create_collection(name=settings.chroma_collection_name)

    question_vector = embed_client.embed_one(question)
    result = collection.query(
        query_embeddings=[question_vector],
        n_results=settings.retrieval_top_k,
        include=["documents", "metadatas", "distances"],
    )

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    ids = result.get("ids", [[]])[0]

    rows: list[RetrievalChunk] = []
    for chunk_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
        if not document:
            continue
        rows.append(
            RetrievalChunk(
                chunk_id=chunk_id,
                text=document,
                doc_name=str((metadata or {}).get("doc_name", "unknown")),
                page_start=int((metadata or {}).get("page_start", 0)),
                page_end=int((metadata or {}).get("page_end", 0)),
                section_title=(metadata or {}).get("section_title") or None,
                distance=float(distance) if distance is not None else None,
            )
        )
    return rows


def format_chunks_as_context(chunks: list[RetrievalChunk], max_context_chars: int) -> str:
    parts = []
    for row in chunks:
        parts.append(
            f"[Doc: {row.doc_name} | Pages: {row.page_start}-{row.page_end}]\n{row.text}"
        )
    return "\n\n---\n\n".join(parts)[:max_context_chars]

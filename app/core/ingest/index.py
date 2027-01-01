"""Write embedded chunks into the local Chroma collection."""

from __future__ import annotations

from app.core.schemas import ChunkRecord, RuntimeSettings


def _collection(settings: RuntimeSettings):
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "chromadb is not installed. Install dependencies from requirements.txt "
            "in a Python 3.11/3.12 environment."
        ) from exc
    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    return client, client.get_or_create_collection(name=settings.chroma_collection_name)


def reset_collection(settings: RuntimeSettings) -> None:
    """Drop the collection (needed when the embedding model/dimension changes)."""
    client, _ = _collection(settings)
    try:
        client.delete_collection(name=settings.chroma_collection_name)
    except Exception:
        pass  # Collection did not exist yet.


def index_chunks(
    settings: RuntimeSettings,
    chunks: list[ChunkRecord],
    embeddings: list[list[float]],
) -> int:
    if not chunks:
        return 0
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must have the same length.")

    _, collection = _collection(settings)
    ids = [row.chunk_id for row in chunks]
    collection.upsert(
        ids=ids,
        documents=[row.text for row in chunks],
        embeddings=embeddings,
        metadatas=[
            {
                "doc_name": row.doc_name,
                "page_start": row.page_start,
                "page_end": row.page_end,
                "section_title": row.section_title or "",
            }
            for row in chunks
        ],
    )
    return len(ids)

#!/usr/bin/env python3
"""Build (or rebuild) the local Chroma index from source documents.

Examples:
    # Offline demo with the bundled synthetic sample (no API key):
    LLM_PROVIDER=mock EMBEDDING_PROVIDER=mock \
        python scripts/ingest.py --input-dir data/sample --reset

    # Your own PDFs in data/raw_pdfs/ with the configured provider:
    python scripts/ingest.py --reset

    # Count pages/chunks without embedding or writing an index:
    python scripts/ingest.py --input-dir data/sample --dry-run

Supported inputs: .pdf, .txt, .md. Re-run with --reset whenever you change
the embedding provider/model, because vector dimensions may differ.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import load_runtime_settings  # noqa: E402
from app.core.ingest.chunk import build_chunks, write_chunks_jsonl  # noqa: E402
from app.core.ingest.embed import EmbeddingClient  # noqa: E402
from app.core.ingest.extract import extract_from_folder  # noqa: E402
from app.core.ingest.index import index_chunks, reset_collection  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input-dir",
        default=None,
        help="Folder with .pdf/.txt/.md sources (default: storage.pdf_input_dir).",
    )
    parser.add_argument(
        "--settings",
        default="configs/settings.yaml",
        help="Path to settings YAML (default: configs/settings.yaml).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop the existing Chroma collection before indexing.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Extract and chunk only; do not embed or write the index.",
    )
    args = parser.parse_args(argv)

    settings = load_runtime_settings(settings_path=args.settings)
    input_dir = args.input_dir or settings.pdf_input_dir

    pages = extract_from_folder(input_dir)
    if not pages:
        print(
            f"No readable .pdf/.txt/.md documents found in '{input_dir}'. "
            "Add documents there (or pass --input-dir data/sample for the demo).",
            file=sys.stderr,
        )
        return 1

    chunks = build_chunks(
        pages,
        chunk_size_tokens=settings.chunk_size_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )
    print(f"Extracted {len(pages)} page(s); built {len(chunks)} chunk(s).")
    if args.dry_run:
        print("Dry run: index not written.")
        return 0

    write_chunks_jsonl(chunks, settings.chunks_output_path)
    embed_client = EmbeddingClient(settings)
    embeddings = embed_client.embed_texts([chunk.text for chunk in chunks])
    if args.reset:
        reset_collection(settings)
    indexed = index_chunks(settings, chunks, embeddings)
    print(
        f"Indexed {indexed} chunk(s) into collection "
        f"'{settings.chroma_collection_name}' at '{settings.chroma_persist_dir}' "
        f"(embedding provider: {settings.embedding_provider})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

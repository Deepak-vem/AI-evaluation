from datetime import datetime

import pytest

from app.core.ingest.chunk import build_chunks, write_chunks_jsonl
from app.core.ingest.extract import extract_from_folder
from app.core.schemas import DecisionResult, ExtractedPage, RunRecord
from app.core.storage.review_queue import save_review_item
from app.core.storage.runs import delete_run_record, save_run_record


def test_extract_and_chunk_plain_text(tmp_path):
    (tmp_path / "policy.md").write_text(
        "# Policy\n\nRefunds are allowed within 30 days.\n\nAppeals take 60 days.\n",
        encoding="utf-8",
    )
    pages = extract_from_folder(str(tmp_path))
    assert len(pages) == 1
    chunks = build_chunks(pages, chunk_size_tokens=700, overlap_tokens=100)
    assert chunks and "30 days" in chunks[0].text

    output = tmp_path / "chunks.jsonl"
    write_chunks_jsonl(chunks, str(output))
    assert output.read_text(encoding="utf-8").strip()


def test_build_chunks_splits_long_pages():
    page = ExtractedPage(
        doc_name="doc.txt",
        page_number=1,
        page_text="\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(10)),
    )
    chunks = build_chunks([page], chunk_size_tokens=100, overlap_tokens=10)
    assert len(chunks) > 1
    assert all(chunk.doc_name == "doc.txt" for chunk in chunks)


def _record():
    return RunRecord(
        timestamp=datetime(2026, 1, 1, 12, 0, 0),
        question="What is the refund window?",
        retrieved_chunks=[],
        answer_text="",
        eval_result=None,
        decision=DecisionResult(status="FAIL_RETRIEVAL", reason="none"),
        final_user_response="fallback",
    )


def test_save_and_delete_run_record(tmp_path):
    path = save_run_record(_record(), output_dir=str(tmp_path))
    assert path.exists()
    assert delete_run_record(path.name, results_dir=str(tmp_path)) is True
    assert delete_run_record(path.name, results_dir=str(tmp_path)) is False


def test_delete_run_record_rejects_path_traversal(tmp_path):
    with pytest.raises(ValueError):
        delete_run_record("../outside.json", results_dir=str(tmp_path))


def test_save_review_item(tmp_path):
    path = save_review_item(_record(), output_dir=str(tmp_path))
    assert path.exists()
    assert "FAIL_RETRIEVAL" in path.read_text(encoding="utf-8")

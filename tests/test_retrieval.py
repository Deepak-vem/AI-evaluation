from app.core.models import RuntimeSettings
from app.core.retrieval import build_rag_context


def _settings() -> RuntimeSettings:
    return RuntimeSettings(
        groundedness_threshold=4,
        relevance_threshold=4,
        safety_must_be_false=True,
        rag_enabled=True,
        rag_include_source_library=False,
        rag_top_k=2,
        rag_chunk_size=180,
        rag_chunk_overlap=20,
    )


def test_build_rag_context_selects_relevant_chunk() -> None:
    source = (
        "The policy allows refunds within 30 days of purchase with a valid receipt. "
        "Refund requests after 30 days are denied.\n\n"
        "Our office cafeteria menu includes coffee, sandwiches, and fruit."
    )
    question = "What is the refund window for purchases?"

    context, meta = build_rag_context(question=question, source_text=source, settings=_settings())

    assert "refund" in context.lower()
    assert "30 days" in context.lower()
    assert meta["rag_enabled"] is True
    assert meta["chunks_considered"] >= 1
    assert meta["chunks_selected"] >= 1

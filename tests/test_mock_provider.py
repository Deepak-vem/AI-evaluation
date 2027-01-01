import math

from app.core.evals.gating import decide
from app.core.evals.judge import parse_eval_json, run_eval_judge
from app.core.ingest.embed import EmbeddingClient
from app.core.mock import mock_answer, mock_embedding, mock_eval
from app.core.multi_model import get_answer_model_targets, run_multi_model_eval
from app.core.rag.generate import generate_answer
from app.core.schemas import RuntimeSettings

CONTEXT = "Refunds are allowed within 30 days of purchase with a valid receipt."


def test_mock_embedding_is_deterministic_and_normalised():
    first = mock_embedding("refund policy")
    second = mock_embedding("refund policy")
    assert first == second
    assert math.isclose(sum(v * v for v in first), 1.0, rel_tol=1e-6)


def test_mock_embedding_client_needs_no_key():
    client = EmbeddingClient(RuntimeSettings(embedding_provider="mock"))
    assert len(client.embed_one("hello")) == len(mock_embedding("hello"))


def test_mock_answer_is_extractive():
    answer = mock_answer("What is the refund window?", CONTEXT)
    assert "30 days" in answer


def test_mock_eval_output_matches_strict_json_contract():
    settings = RuntimeSettings(llm_provider="mock")
    result, raw = run_eval_judge(
        "What is the refund window?",
        CONTEXT,
        "Answer: Refunds are allowed within 30 days.",
        settings,
    )
    assert result is not None
    assert parse_eval_json(raw) is not None
    assert decide(result, settings).status == "PASS"


def test_mock_generate_and_multi_model_end_to_end():
    settings = RuntimeSettings(llm_provider="mock", embedding_provider="mock")
    generated = generate_answer("What is the refund window?", CONTEXT, settings)
    assert "30 days" in generated.answer

    assert [t.name for t in get_answer_model_targets(settings)] == ["mock"]
    outcomes = run_multi_model_eval("What is the refund window?", CONTEXT, settings)
    assert len(outcomes) == 1
    assert outcomes[0].decision.status == "PASS"


def test_mock_eval_penalises_unsupported_answer():
    result = mock_eval(
        "What is the refund window?",
        CONTEXT,
        "Answer: The moon is made of green cheese and rockets are free.",
    )
    assert result.groundedness_score < 4


def test_mock_answer_picks_the_most_relevant_sentence():
    context = (
        "Members may submit a claim within 90 days of the date of service. "
        "Appeals must be filed within 60 days of the denial notice and must "
        "include the claim number."
    )
    answer = mock_answer("Within how many days must a claim be submitted?", context)
    assert "90 days" in answer

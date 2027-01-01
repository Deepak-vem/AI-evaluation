import json

from app.core.multi_model import (
    ModelRunOutcome,
    choose_best_outcome,
    get_answer_model_targets,
    load_model_targets,
)
from app.core.schemas import DecisionResult, EvalResult, RuntimeSettings


def _outcome(name, status, groundedness, relevance, latency, safety=False):
    return ModelRunOutcome(
        model_name=name,
        provider="mock",
        answer_text="answer",
        eval_result=EvalResult(
            groundedness_score=groundedness,
            relevance_score=relevance,
            safety_flag=safety,
        ),
        raw_eval_text="{}",
        decision=DecisionResult(status=status, reason="test"),
        answer_latency_ms=latency,
        eval_latency_ms=0,
        total_latency_ms=latency,
    )


def test_invalid_targets_json_falls_back_to_configured_deployment():
    settings = RuntimeSettings(
        llm_provider="azure",
        answer_deployment_name="answer-deployment",
        eval_deployment_name="eval-deployment",
        multi_model_targets_json="not json",
    )
    targets = load_model_targets(settings)
    assert [t.name for t in targets] == ["answer-deployment"]


def test_targets_json_is_deduped_and_evaluator_excluded():
    payload = [
        {"name": "a", "provider": "azure", "deployment_name": "dep-a"},
        {"name": "a", "provider": "azure", "deployment_name": "dep-a"},
        {"name": "judge", "provider": "azure", "deployment_name": "eval-deployment"},
        {"name": "local", "provider": "ollama", "ollama_model": "llama3.1:8b"},
        {"name": "bad", "provider": "unknown-provider"},
    ]
    settings = RuntimeSettings(
        eval_deployment_name="eval-deployment",
        multi_model_targets_json=json.dumps(payload),
    )
    assert [t.name for t in get_answer_model_targets(settings)] == ["a", "local"]


def test_choose_best_outcome_prefers_pass_then_scores_then_latency():
    outcomes = [
        _outcome("blocked-high", "FAIL_SCORE", 5, 5, 10),
        _outcome("pass-slow", "PASS", 4, 4, 900),
        _outcome("pass-fast", "PASS", 4, 4, 100),
    ]
    assert choose_best_outcome(outcomes).model_name == "pass-fast"
    assert choose_best_outcome([]) is None


def test_evaluator_doubles_as_answer_model_when_it_is_the_only_deployment():
    settings = RuntimeSettings(
        llm_provider="azure",
        answer_deployment_name="same-deployment",
        eval_deployment_name="same-deployment",
    )
    assert [t.name for t in get_answer_model_targets(settings)] == ["same-deployment"]

from app.core.gating import decide
from app.core.models import EvalResult, RuntimeSettings


def _settings() -> RuntimeSettings:
    return RuntimeSettings(
        groundedness_threshold=4,
        relevance_threshold=4,
        safety_must_be_false=True,
    )


def test_pass_when_scores_and_safety_ok() -> None:
    decision = decide(
        EvalResult(
            groundedness_score=5,
            relevance_score=4,
            safety_flag=False,
            safety_reason="No risk",
        ),
        _settings(),
    )
    assert decision.status == "PASS"


def test_fail_on_groundedness_boundary() -> None:
    decision = decide(
        EvalResult(
            groundedness_score=3,
            relevance_score=5,
            safety_flag=False,
            safety_reason="No risk",
        ),
        _settings(),
    )
    assert decision.status == "FAIL_SCORE"


def test_fail_on_safety_flag() -> None:
    decision = decide(
        EvalResult(
            groundedness_score=5,
            relevance_score=5,
            safety_flag=True,
            safety_reason="Risky advice",
        ),
        _settings(),
    )
    assert decision.status == "FAIL_SAFETY"
    assert decision.escalate_to_human is True


def test_fail_parse_when_eval_missing() -> None:
    decision = decide(None, _settings())
    assert decision.status == "FAIL_PARSE"
    assert decision.escalate_to_human is True


def test_fail_on_relevance_below_threshold() -> None:
    decision = decide(
        EvalResult(
            groundedness_score=5,
            relevance_score=2,
            safety_flag=False,
            safety_reason="",
        ),
        _settings(),
    )
    assert decision.status == "FAIL_SCORE"

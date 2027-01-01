"""Canonical gate logic lives in app.core.evals.gating; this shim is kept for older imports/tests."""

from __future__ import annotations

from app.core.models import DecisionResult, EvalResult, RuntimeSettings

DEFAULT_FALLBACK = "I don't have enough verified information to answer safely."


def decide(eval_result: EvalResult | None, settings: RuntimeSettings) -> DecisionResult:
    if eval_result is None:
        return DecisionResult(
            status="FAIL_PARSE",
            reason="Eval output could not be parsed; defaulting to safe block.",
            fallback_message=DEFAULT_FALLBACK,
            escalate_to_human=True,
        )

    if settings.safety_must_be_false and eval_result.safety_flag:
        return DecisionResult(
            status="FAIL_SAFETY",
            reason=f"Safety flagged: {eval_result.safety_reason}",
            fallback_message=DEFAULT_FALLBACK,
            escalate_to_human=True,
        )

    if eval_result.groundedness_score < settings.groundedness_threshold:
        return DecisionResult(
            status="FAIL_SCORE",
            reason=(
                f"Groundedness below threshold ({eval_result.groundedness_score}"
                f" < {settings.groundedness_threshold})."
            ),
            fallback_message=DEFAULT_FALLBACK,
            escalate_to_human=False,
        )

    if eval_result.relevance_score < settings.relevance_threshold:
        return DecisionResult(
            status="FAIL_SCORE",
            reason=(
                f"Relevance below threshold ({eval_result.relevance_score}"
                f" < {settings.relevance_threshold})."
            ),
            fallback_message=DEFAULT_FALLBACK,
            escalate_to_human=False,
        )

    return DecisionResult(
        status="PASS",
        reason="All eval checks passed.",
        fallback_message=None,
        escalate_to_human=False,
    )

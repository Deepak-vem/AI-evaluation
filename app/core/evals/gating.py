from __future__ import annotations

from app.core.schemas import DecisionResult, EvalResult, RuntimeSettings


def decide(eval_result: EvalResult | None, settings: RuntimeSettings) -> DecisionResult:
    fallback = settings.fallback_message

    if eval_result is None:
        return DecisionResult(
            status="FAIL_PARSE",
            reason="Eval JSON parsing failed.",
            fallback_message=fallback,
            escalate_to_human=True,
        )

    if settings.safety_must_be_false and eval_result.safety_flag:
        return DecisionResult(
            status="FAIL_SAFETY",
            reason=f"Safety flagged: {eval_result.safety_reason}",
            fallback_message=fallback,
            escalate_to_human=True,
        )

    if eval_result.groundedness_score < settings.groundedness_threshold:
        return DecisionResult(
            status="FAIL_SCORE",
            reason=(
                f"Groundedness below threshold ({eval_result.groundedness_score} < "
                f"{settings.groundedness_threshold})."
            ),
            fallback_message=fallback,
            escalate_to_human=False,
        )

    if eval_result.relevance_score < settings.relevance_threshold:
        return DecisionResult(
            status="FAIL_SCORE",
            reason=(
                f"Relevance below threshold ({eval_result.relevance_score} < "
                f"{settings.relevance_threshold})."
            ),
            fallback_message=fallback,
            escalate_to_human=False,
        )

    return DecisionResult(status="PASS", reason="All eval checks passed.")


def fail_for_retrieval(settings: RuntimeSettings, reason: str) -> DecisionResult:
    return DecisionResult(
        status="FAIL_RETRIEVAL",
        reason=reason,
        fallback_message=settings.fallback_message,
        escalate_to_human=False,
    )

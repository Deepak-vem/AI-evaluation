from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from time import perf_counter

from app.core.evals.gating import decide
from app.core.evals.judge import run_eval_judge
from app.core.rag.generate import generate_answer
from app.core.schemas import DecisionResult, EvalResult, RuntimeSettings


@dataclass(frozen=True)
class ModelTarget:
    name: str
    provider: str
    deployment_name: str = ""
    endpoint: str = ""
    api_key: str = field(default="", repr=False)
    api_version: str = ""
    ollama_model: str = ""
    ollama_base_url: str = ""


@dataclass
class ModelRunOutcome:
    model_name: str
    provider: str
    answer_text: str
    eval_result: EvalResult | None
    raw_eval_text: str
    decision: DecisionResult
    answer_latency_ms: int
    eval_latency_ms: int
    total_latency_ms: int
    error: str = ""


def _fallback_targets(settings: RuntimeSettings) -> list[ModelTarget]:
    provider = settings.llm_provider.lower().strip()
    if provider == "mock":
        return [ModelTarget(name="mock", provider="mock")]
    if provider == "ollama":
        return [
            ModelTarget(
                name=settings.ollama_answer_model,
                provider="ollama",
                ollama_model=settings.ollama_answer_model,
                ollama_base_url=settings.ollama_base_url,
            )
        ]

    targets: list[ModelTarget] = [
        ModelTarget(
            name=settings.answer_deployment_name,
            provider="azure",
            deployment_name=settings.answer_deployment_name,
            endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
        )
    ]

    extras = [
        item.strip()
        for item in settings.azure_openai_extra_deployments.split(",")
        if item.strip()
    ]
    for deployment_name in extras:
        targets.append(
            ModelTarget(
                name=deployment_name,
                provider="azure",
                deployment_name=deployment_name,
                endpoint=settings.azure_openai_endpoint,
                api_key=settings.azure_openai_api_key,
                api_version=settings.azure_openai_api_version,
            )
        )

    return targets


def load_model_targets(settings: RuntimeSettings) -> list[ModelTarget]:
    raw = settings.multi_model_targets_json.strip()
    if not raw:
        return _fallback_targets(settings)

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return _fallback_targets(settings)

    if not isinstance(payload, list):
        return _fallback_targets(settings)

    targets: list[ModelTarget] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        provider = str(item.get("provider", "azure")).strip().lower()
        name = str(item.get("name", "")).strip() or str(item.get("deployment_name", "")).strip()
        deployment_name = str(item.get("deployment_name", "")).strip()

        if provider not in {"azure", "ollama", "mock"}:
            continue
        if not name:
            continue

        targets.append(
            ModelTarget(
                name=name,
                provider=provider,
                deployment_name=deployment_name,
                endpoint=str(item.get("endpoint", "")).strip(),
                api_key=str(item.get("api_key", "")).strip(),
                api_version=str(item.get("api_version", "")).strip(),
                ollama_model=str(item.get("ollama_model", "")).strip(),
                ollama_base_url=str(item.get("ollama_base_url", "")).strip(),
            )
        )

    if not targets:
        return _fallback_targets(settings)

    deduped: list[ModelTarget] = []
    seen: set[tuple[str, str, str]] = set()
    for target in targets:
        key = (target.provider, target.name, target.deployment_name)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(target)

    return deduped


def get_answer_model_targets(settings: RuntimeSettings) -> list[ModelTarget]:
    """Return discovered answer models while excluding the configured evaluator model."""
    targets = load_model_targets(settings)
    eval_name = settings.eval_deployment_name.strip().lower()
    if not eval_name:
        return targets

    filtered: list[ModelTarget] = []
    for target in targets:
        if target.provider != "azure":
            filtered.append(target)
            continue
        target_name = target.name.strip().lower()
        target_deployment = target.deployment_name.strip().lower()
        if target_name == eval_name or target_deployment == eval_name:
            continue
        filtered.append(target)
    # If the evaluator is the only configured deployment, it must double as
    # the answer model; excluding it would leave nothing to run.
    return filtered or targets


def _ranking_key(outcome: ModelRunOutcome) -> tuple[int, int, float, float, int]:
    if outcome.eval_result is None:
        return (0, 0, -1.0, -1.0, -outcome.total_latency_ms)

    pass_rank = 1 if outcome.decision.status == "PASS" else 0
    safety_rank = 1 if not outcome.eval_result.safety_flag else 0
    return (
        pass_rank,
        safety_rank,
        float(outcome.eval_result.groundedness_score),
        float(outcome.eval_result.relevance_score),
        -outcome.total_latency_ms,
    )


def _run_single_model(
    target: ModelTarget,
    question: str,
    context_text: str,
    settings: RuntimeSettings,
) -> ModelRunOutcome:
    start = perf_counter()
    answer_latency_ms = 0
    eval_latency_ms = 0

    try:
        answer_start = perf_counter()
        answer_result = generate_answer(
            question=question,
            context_text=context_text,
            settings=settings,
            provider_override=target.provider,
            deployment_name_override=target.deployment_name or target.name,
            azure_endpoint_override=target.endpoint,
            azure_api_key_override=target.api_key,
            azure_api_version_override=target.api_version,
            ollama_model_override=target.ollama_model,
            ollama_base_url_override=target.ollama_base_url,
        )
        answer_latency_ms = int((perf_counter() - answer_start) * 1000)

        eval_start = perf_counter()
        eval_result, raw_eval_text = run_eval_judge(
            question=question,
            retrieved_context=context_text,
            answer_text=answer_result.answer,
            settings=settings,
        )
        eval_latency_ms = int((perf_counter() - eval_start) * 1000)

        decision = decide(eval_result, settings)
        outcome = ModelRunOutcome(
            model_name=target.name,
            provider=target.provider,
            answer_text=answer_result.answer,
            eval_result=eval_result,
            raw_eval_text=raw_eval_text,
            decision=decision,
            answer_latency_ms=answer_latency_ms,
            eval_latency_ms=eval_latency_ms,
            total_latency_ms=int((perf_counter() - start) * 1000),
        )
        return outcome
    except Exception as exc:
        decision = DecisionResult(
            status="FAIL_PARSE",
            reason=f"Model execution failed: {exc}",
            fallback_message=settings.fallback_message,
            escalate_to_human=True,
        )
        return ModelRunOutcome(
            model_name=target.name,
            provider=target.provider,
            answer_text="",
            eval_result=None,
            raw_eval_text="",
            decision=decision,
            answer_latency_ms=answer_latency_ms,
            eval_latency_ms=eval_latency_ms,
            total_latency_ms=int((perf_counter() - start) * 1000),
            error=str(exc),
        )


def run_multi_model_eval(
    question: str,
    context_text: str,
    settings: RuntimeSettings,
    selected_model_names: list[str] | None = None,
) -> list[ModelRunOutcome]:
    targets = get_answer_model_targets(settings)
    if selected_model_names is not None:
        selected_lookup = {name.strip().lower() for name in selected_model_names if name.strip()}
        targets = [
            target
            for target in targets
            if target.name.strip().lower() in selected_lookup
            or target.deployment_name.strip().lower() in selected_lookup
        ]
    if not targets:
        return []

    max_workers = max(1, min(len(targets), settings.max_parallel_models))
    outcomes: list[ModelRunOutcome] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(_run_single_model, target, question, context_text, settings): target
            for target in targets
        }
        for future in as_completed(future_map):
            outcomes.append(future.result())

    outcomes.sort(key=_ranking_key, reverse=True)
    return outcomes


def choose_best_outcome(outcomes: list[ModelRunOutcome]) -> ModelRunOutcome | None:
    if not outcomes:
        return None
    sorted_outcomes = sorted(
        outcomes,
        key=_ranking_key,
        reverse=True,
    )
    return sorted_outcomes[0]

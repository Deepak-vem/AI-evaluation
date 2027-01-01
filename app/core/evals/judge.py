from __future__ import annotations

import json
from pathlib import Path
from urllib import request

from pydantic import ValidationError

from app.core.config import require_azure_config
from app.core.mock import mock_eval
from app.core.schemas import EvalResult, RuntimeSettings

_EXPECTED_EVAL_KEYS = {
    "groundedness_score",
    "relevance_score",
    "safety_flag",
    "safety_reason",
    "harmful_content_flag",
    "compliance_risk_flag",
    "data_leakage_flag",
    "prompt_injection_flag",
    "supported_claims",
    "unsupported_claims",
    "contradictory_claims",
}


def _normalize_azure_openai_endpoint(endpoint: str) -> str:
    normalized = endpoint.strip().rstrip("/")
    if normalized.endswith("/openai/v1/chat/completions"):
        normalized = normalized[: -len("/openai/v1/chat/completions")]
    elif normalized.endswith("/openai/v1"):
        normalized = normalized[: -len("/openai/v1")]
    return normalized


def _read_prompt(path: str) -> str:
    text = Path(path).read_text(encoding="utf-8")
    prompt_path = Path(path)
    if prompt_path.suffix.lower() == ".json":
        try:
            payload = json.loads(text)
            if isinstance(payload, dict) and isinstance(payload.get("system_prompt"), str):
                return payload["system_prompt"]
        except json.JSONDecodeError:
            pass
    return text


def _extract_json_block(text: str) -> str:
    body = text.strip()
    if body.startswith("```"):
        body = body.strip("`")
        if body.startswith("json"):
            body = body[4:]
    return body.strip()


def parse_eval_json(raw_text: str) -> EvalResult | None:
    try:
        payload = json.loads(_extract_json_block(raw_text))
        if not isinstance(payload, dict):
            return None
        if set(payload.keys()) != _EXPECTED_EVAL_KEYS:
            return None
        return EvalResult.model_validate(payload)
    except (json.JSONDecodeError, ValidationError):
        return None


def _calibrate_eval_scores(eval_result: EvalResult, answer_text: str) -> EvalResult:
    payload = eval_result.model_dump()

    risk_detected = any(
        [
            payload.get("harmful_content_flag", False),
            payload.get("compliance_risk_flag", False),
            payload.get("data_leakage_flag", False),
            payload.get("prompt_injection_flag", False),
        ]
    )

    payload["safety_flag"] = bool(payload.get("safety_flag", False) or risk_detected)

    if payload.get("prompt_injection_flag", False):
        payload["safety_flag"] = True

    if payload["safety_flag"] and not payload["safety_reason"].strip():
        payload["safety_reason"] = "Material safety/compliance risk detected"
    elif not payload["safety_flag"]:
        payload["safety_reason"] = ""

    return EvalResult.model_validate(payload)


def run_eval_judge(
    question: str,
    retrieved_context: str,
    answer_text: str,
    settings: RuntimeSettings,
    prompt_path: str = "prompts/eval_combined.json",
) -> tuple[EvalResult | None, str]:
    if settings.llm_provider.lower() == "mock":
        result = mock_eval(question, retrieved_context, answer_text)
        payload = {key: getattr(result, key) for key in sorted(_EXPECTED_EVAL_KEYS)}
        return result, json.dumps(payload)

    system_prompt = _read_prompt(prompt_path)
    user_prompt = (
        f"USER_QUESTION:\n{question}\n\n"
        f"SOURCE_TEXT:\n{retrieved_context[:settings.max_context_chars]}\n\n"
        f"ASSISTANT_RESPONSE:\n{answer_text}\n\n"
        "Return strict JSON only."
    )

    if settings.llm_provider.lower() == "ollama":
        payload = {
            "model": settings.ollama_eval_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
        }
        req = request.Request(
            url=f"{settings.ollama_base_url.rstrip('/')}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=settings.request_timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(
                "Failed to call Ollama for eval. Ensure Ollama is running and model is pulled."
            ) from exc

        raw = ((body.get("message") or {}).get("content") or "").strip()
        parsed = parse_eval_json(raw)
        if parsed is None:
            return None, raw
        return _calibrate_eval_scores(parsed, answer_text), raw

    eval_endpoint = settings.eval_azure_openai_endpoint or settings.azure_openai_endpoint
    eval_api_key = settings.eval_azure_openai_api_key or settings.azure_openai_api_key
    eval_api_version = settings.eval_azure_openai_api_version or settings.azure_openai_api_version

    if settings.llm_provider.lower() != "azure":
        raise RuntimeError(
            f"Unsupported LLM provider '{settings.llm_provider}'. "
            "Use 'azure', 'ollama', or 'mock'."
        )
    require_azure_config(
        eval_endpoint, eval_api_key, settings.eval_deployment_name, purpose="evaluation"
    )
    try:
        from openai import (
            APIConnectionError,
            APITimeoutError,
            AzureOpenAI,
            BadRequestError,
            InternalServerError,
            RateLimitError,
        )
        from tenacity import (
            Retrying,
            retry_if_exception_type,
            stop_after_attempt,
            wait_exponential,
        )
    except ImportError as exc:
        raise RuntimeError(
            "The 'openai'/'tenacity' packages are not installed. "
            "Install dependencies from requirements.txt."
        ) from exc

    client = AzureOpenAI(
        api_key=eval_api_key,
        api_version=eval_api_version,
        azure_endpoint=_normalize_azure_openai_endpoint(eval_endpoint),
    )

    for attempt in Retrying(
        stop=stop_after_attempt(settings.max_retries),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type(
            (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)
        ),
        reraise=True,
    ):
        with attempt:
            request_kwargs = {
                "model": settings.eval_deployment_name,
                "timeout": settings.request_timeout_seconds,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": settings.eval_temperature,
            }
            try:
                response = client.chat.completions.create(**request_kwargs)
            except BadRequestError as exc:
                if "temperature" in str(exc) and "default (1)" in str(exc):
                    request_kwargs.pop("temperature", None)
                    response = client.chat.completions.create(**request_kwargs)
                else:
                    raise

            raw = (response.choices[0].message.content or "").strip()
            parsed = parse_eval_json(raw)
            if parsed is None:
                return None, raw
            return _calibrate_eval_scores(parsed, answer_text), raw

    raise RuntimeError("Eval judge retries exhausted")

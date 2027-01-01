from __future__ import annotations

import json
from pathlib import Path
from socket import timeout as SocketTimeout
from urllib import request
from urllib.error import HTTPError, URLError

from app.core.config import require_azure_config
from app.core.mock import mock_answer
from app.core.schemas import AnswerResult, RuntimeSettings


def _read_prompt(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _normalize_azure_openai_endpoint(endpoint: str) -> str:
    normalized = endpoint.strip().rstrip("/")
    if normalized.endswith("/openai/v1/chat/completions"):
        normalized = normalized[: -len("/openai/v1/chat/completions")]
    elif normalized.endswith("/openai/v1"):
        normalized = normalized[: -len("/openai/v1")]
    return normalized


def _is_azure_ai_inference_endpoint(endpoint: str) -> bool:
    lowered = endpoint.lower()
    return "services.ai.azure.com" in lowered and "/models/chat/completions" in lowered


class _TransientAzureAIInferenceError(RuntimeError):
    pass


def _call_azure_ai_inference_chat(
    endpoint: str,
    api_key: str,
    deployment_name: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    timeout_seconds: int,
) -> str:
    from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

    payload = {
        "model": deployment_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
    }
    for attempt in Retrying(
        stop=stop_after_attempt(max(1, min(4, timeout_seconds // 15 + 1))),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type(_TransientAzureAIInferenceError),
        reraise=True,
    ):
        with attempt:
            req = request.Request(
                url=endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "api-key": api_key,
                    "x-ms-model-mesh-model-name": deployment_name,
                },
                method="POST",
            )
            try:
                with request.urlopen(req, timeout=timeout_seconds) as response:
                    body = json.loads(response.read().decode("utf-8"))
            except HTTPError as exc:
                # Drain the body but never surface it: provider error payloads
                # can echo request details and do not belong in UI/logs.
                try:
                    exc.read()
                except Exception:
                    pass

                if exc.code in {429, 500, 502, 503, 504}:
                    raise _TransientAzureAIInferenceError(
                        "Azure AI Inference transient failure "
                        f"(status={exc.code}, model='{deployment_name}')."
                    ) from exc

                raise RuntimeError(
                    "Azure AI Inference call failed "
                    f"(status={exc.code}, model='{deployment_name}'). "
                    "Check the deployment name and your Azure resource configuration."
                ) from exc
            except (SocketTimeout, TimeoutError, URLError) as exc:
                raise _TransientAzureAIInferenceError(
                    "Failed to call Azure AI Inference endpoint due to timeout/network issue. "
                    f"Model='{deployment_name}'. Error: {exc}"
                ) from exc
            except Exception as exc:
                raise RuntimeError(
                    "Failed to call Azure AI Inference endpoint. "
                    f"Model='{deployment_name}'. Error: {exc}"
                ) from exc

    raw = ((body.get("choices") or [{}])[0].get("message") or {}).get("content", "")
    if not raw:
        raw = body.get("output_text", "") if isinstance(body, dict) else ""
    return raw.strip()


def generate_answer(
    question: str,
    context_text: str,
    settings: RuntimeSettings,
    prompt_path: str = "prompts/answer_prompt.md",
    provider_override: str | None = None,
    deployment_name_override: str | None = None,
    azure_endpoint_override: str | None = None,
    azure_api_key_override: str | None = None,
    azure_api_version_override: str | None = None,
    ollama_model_override: str | None = None,
    ollama_base_url_override: str | None = None,
) -> AnswerResult:
    provider = (provider_override or settings.llm_provider).lower()
    if provider == "mock":
        raw = mock_answer(question, context_text)
        return AnswerResult(answer=raw, raw_text=raw)

    system_prompt = _read_prompt(prompt_path)
    user_prompt = (
        f"QUESTION:\n{question}\n\n"
        f"RETRIEVED_CONTEXT:\n{context_text}\n\n"
        "Return exactly two sections:\n"
        "Answer: <short answer>\n"
        "Citations: <doc/page list used from context>\n"
        "If evidence is not sufficient, say: I don't have enough verified information to answer safely."
    )

    if provider == "ollama":
        ollama_model = ollama_model_override or settings.ollama_answer_model
        ollama_base_url = ollama_base_url_override or settings.ollama_base_url
        payload = {
            "model": ollama_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
        }
        req = request.Request(
            url=f"{ollama_base_url.rstrip('/')}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=settings.request_timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(
                "Failed to call Ollama. Ensure Ollama is running and model is pulled."
            ) from exc

        raw = (body.get("message") or {}).get("content", "").strip()
        return AnswerResult(answer=raw, raw_text=raw)

    if provider != "azure":
        raise RuntimeError(
            f"Unsupported LLM provider '{provider}'. Use 'azure', 'ollama', or 'mock'."
        )
    endpoint = (azure_endpoint_override or settings.azure_openai_endpoint).strip()
    api_key = azure_api_key_override or settings.azure_openai_api_key
    deployment_name = deployment_name_override or settings.answer_deployment_name

    require_azure_config(endpoint, api_key, deployment_name, purpose="answer generation")
    if _is_azure_ai_inference_endpoint(endpoint):
        raw = _call_azure_ai_inference_chat(
            endpoint=endpoint,
            api_key=api_key,
            deployment_name=deployment_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=settings.answer_temperature,
            timeout_seconds=settings.request_timeout_seconds,
        )
        return AnswerResult(answer=raw, raw_text=raw)

    try:
        from openai import (
            APIConnectionError,
            APITimeoutError,
            AzureOpenAI,
            BadRequestError,
            InternalServerError,
            OpenAIError,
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
        api_key=api_key,
        api_version=azure_api_version_override or settings.azure_openai_api_version,
        azure_endpoint=_normalize_azure_openai_endpoint(endpoint),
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
                "model": deployment_name,
                "timeout": settings.request_timeout_seconds,
                "response_format": {"type": "text"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": settings.answer_temperature,
            }
            try:
                response = client.chat.completions.create(**request_kwargs)
            except BadRequestError as exc:
                if "temperature" in str(exc) and "default (1)" in str(exc):
                    request_kwargs.pop("temperature", None)
                    response = client.chat.completions.create(**request_kwargs)
                else:
                    raise
            except OpenAIError as exc:
                raise RuntimeError(
                    f"Azure OpenAI chat call failed (model='{deployment_name}'): {exc}"
                ) from exc

            raw = (response.choices[0].message.content or "").strip()
            return AnswerResult(answer=raw, raw_text=raw)

    raise RuntimeError("Answer generation retries exhausted")

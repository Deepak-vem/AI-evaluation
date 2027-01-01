"""Legacy Azure-only answering helper.

The app itself uses :mod:`app.core.rag.generate`, which also supports Ollama
and the offline mock provider. Kept for backward-compatible imports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from app.core.config import require_azure_config
from app.core.models import AnswerOutput, RuntimeSettings


class AzureChatClient:
    def __init__(self, settings: RuntimeSettings, logger) -> None:
        self.settings = settings
        self.logger = logger
        require_azure_config(
            settings.azure_openai_endpoint,
            settings.azure_openai_api_key,
            settings.answer_deployment_name,
            purpose="answer generation",
        )
        try:
            from openai import AzureOpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The 'openai' package is not installed. "
                "Install dependencies from requirements.txt."
            ) from exc
        self.client = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
        )

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        model_deployment: str,
        temperature: float,
    ) -> str:
        from openai import (
            APIConnectionError,
            APITimeoutError,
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

        for attempt in Retrying(
            stop=stop_after_attempt(self.settings.max_retries),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception_type(
                (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)
            ),
            reraise=True,
        ):
            with attempt:
                self.logger.info(
                    "azure_chat_call",
                    extra={
                        "deployment": model_deployment,
                        "temperature": temperature,
                        "system_prompt_chars": len(system_prompt),
                        "user_prompt_chars": len(user_prompt),
                    },
                )
                request_kwargs = {
                    "model": model_deployment,
                    "timeout": self.settings.request_timeout_seconds,
                    "response_format": {"type": "text"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": temperature,
                }
                try:
                    response = self.client.chat.completions.create(**request_kwargs)
                except BadRequestError as exc:
                    error_text = str(exc)
                    temperature_unsupported = (
                        "Unsupported value" in error_text
                        and "temperature" in error_text
                        and "Only the default (1) value is supported" in error_text
                    )
                    if not temperature_unsupported:
                        raise
                    self.logger.warning(
                        "temperature_unsupported_retrying_without_temperature",
                        extra={"deployment": model_deployment},
                    )
                    request_kwargs.pop("temperature", None)
                    response = self.client.chat.completions.create(**request_kwargs)
                return (response.choices[0].message.content or "").strip()
        raise RuntimeError("Retries exhausted for Azure OpenAI call")


def _read_prompt(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _extract_field(raw_text: str, field_name: str) -> Optional[str]:
    for line in raw_text.splitlines():
        if line.lower().startswith(f"{field_name.lower()}:"):
            return line.split(":", 1)[1].strip()
    return None


def generate_answer(
    question: str,
    source_text: str,
    client: AzureChatClient,
    settings: RuntimeSettings,
    prompt_path: str = "prompts/answer_prompt.md",
) -> AnswerOutput:
    system_prompt = _read_prompt(prompt_path)
    truncated = source_text
    if len(source_text) > settings.max_source_chars:
        truncated = source_text[: settings.max_source_chars]

    user_prompt = (
        f"QUESTION:\n{question}\n\n"
        f"SOURCE_TEXT:\n{truncated}\n\n"
        "Return output in this exact format:\n"
        "Answer: <text>\n"
        "Evidence: <quotes or exact sentence references from SOURCE_TEXT>\n"
        "Confidence: <Low/Medium/High>"
    )

    raw_text = client.chat(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        model_deployment=settings.answer_deployment_name,
        temperature=settings.answer_temperature,
    )

    answer = _extract_field(raw_text, "Answer") or raw_text
    evidence = _extract_field(raw_text, "Evidence") or ""
    confidence = _extract_field(raw_text, "Confidence")
    if confidence not in {"Low", "Medium", "High"}:
        confidence = None

    return AnswerOutput(
        answer=answer,
        evidence=evidence,
        confidence=confidence,
        raw_text=raw_text,
    )

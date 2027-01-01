"""Embedding client for the configured provider.

Providers: ``azure`` (Azure OpenAI embeddings), ``sentence_transformers``
(local model, requires the optional dependency in requirements-local.txt),
and ``mock`` (deterministic offline hashing embeddings for demos/tests).
Provider SDKs are imported lazily so importing this module never requires
them -- or any API key.
"""

from __future__ import annotations

from app.core.config import require_azure_config
from app.core.mock import mock_embedding
from app.core.schemas import RuntimeSettings


class EmbeddingClient:
    def __init__(self, settings: RuntimeSettings) -> None:
        self.settings = settings
        self.provider = settings.embedding_provider.lower()
        self.client = None
        self._st_model = None
        if self.provider == "mock":
            return
        if self.provider == "azure":
            require_azure_config(
                settings.azure_openai_endpoint,
                settings.azure_openai_api_key,
                settings.embedding_deployment_name,
                purpose="embeddings",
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
        elif self.provider == "sentence_transformers":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is not installed. Install it with "
                    "'pip install -r requirements-local.txt', or set "
                    "EMBEDDING_PROVIDER=mock / azure."
                ) from exc
            self._st_model = SentenceTransformer(settings.sentence_transformer_model)
        else:
            raise RuntimeError(
                "Unsupported embedding provider "
                f"'{settings.embedding_provider}'. "
                "Use 'azure', 'sentence_transformers', or 'mock'."
            )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(text) for text in texts]

    def embed_one(self, text: str) -> list[float]:
        if self.provider == "mock":
            return mock_embedding(text)
        if self.provider == "sentence_transformers":
            vector = self._st_model.encode(text, normalize_embeddings=True)
            return vector.tolist()

        from openai import (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            NotFoundError,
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
                try:
                    response = self.client.embeddings.create(
                        model=self.settings.embedding_deployment_name,
                        input=text,
                        timeout=self.settings.request_timeout_seconds,
                    )
                except NotFoundError as exc:
                    raise RuntimeError(
                        "Azure embedding deployment was not found. "
                        f"Configured deployment: '{self.settings.embedding_deployment_name}'. "
                        "Update AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME to an existing "
                        "embedding deployment in your Azure OpenAI resource."
                    ) from exc
                return response.data[0].embedding

        raise RuntimeError("Embedding retries exhausted")


# Backward-compatible name (the client now supports every provider).
AzureEmbedClient = EmbeddingClient

"""Load runtime settings from ``configs/settings.yaml`` plus environment.

Precedence (lowest to highest): code defaults < YAML < environment variables
(including a local ``.env`` file, if present). Blank environment values are
treated as unset, so copying ``.env.example`` and leaving a line empty does
not clobber the YAML value. See CONFIGURATION.md for the full mapping.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from app.core.schemas import RuntimeSettings


def _env(name: str, fallback: Any = "") -> Any:
    value = os.getenv(name)
    if value is None or not value.strip():
        return fallback
    return value.strip()


def _env_int(name: str, fallback: int) -> int:
    raw = _env(name, "")
    if raw == "":
        return fallback
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer.") from exc


def load_runtime_settings(
    settings_path: str = "configs/settings.yaml",
    env_path: str = ".env",
) -> RuntimeSettings:
    if Path(env_path).exists():
        load_dotenv(env_path)

    yaml_data: dict = {}
    config_file = Path(settings_path)
    if config_file.exists():
        yaml_data = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}

    azure_cfg = yaml_data.get("azure", {}) or {}
    app_cfg = yaml_data.get("app", {}) or {}
    thresholds_cfg = yaml_data.get("thresholds", {}) or {}
    storage_cfg = yaml_data.get("storage", {}) or {}

    return RuntimeSettings(
        llm_provider=_env("LLM_PROVIDER", app_cfg.get("llm_provider", "azure")),
        embedding_provider=_env(
            "EMBEDDING_PROVIDER", app_cfg.get("embedding_provider", "azure")
        ),
        azure_openai_endpoint=_env("AZURE_OPENAI_ENDPOINT", azure_cfg.get("endpoint", "")),
        azure_openai_api_key=_env("AZURE_OPENAI_API_KEY", ""),
        azure_openai_api_version=_env(
            "AZURE_OPENAI_API_VERSION", azure_cfg.get("api_version", "2024-02-15-preview")
        ),
        answer_deployment_name=_env(
            "AZURE_OPENAI_DEPLOYMENT_NAME", azure_cfg.get("answer_deployment_name", "")
        ),
        # Evaluator falls back to the answer deployment when not set separately.
        eval_deployment_name=_env(
            "AZURE_OPENAI_EVAL_DEPLOYMENT_NAME",
            azure_cfg.get("eval_deployment_name", "")
            or _env(
                "AZURE_OPENAI_DEPLOYMENT_NAME",
                azure_cfg.get("answer_deployment_name", ""),
            ),
        ),
        eval_azure_openai_endpoint=_env("AZURE_OPENAI_EVAL_ENDPOINT", ""),
        eval_azure_openai_api_key=_env("AZURE_OPENAI_EVAL_API_KEY", ""),
        eval_azure_openai_api_version=_env("AZURE_OPENAI_EVAL_API_VERSION", ""),
        embedding_deployment_name=_env(
            "AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME",
            azure_cfg.get("embedding_deployment_name", ""),
        ),
        ollama_base_url=_env(
            "OLLAMA_BASE_URL", app_cfg.get("ollama_base_url", "http://localhost:11434")
        ),
        ollama_answer_model=_env(
            "OLLAMA_ANSWER_MODEL", app_cfg.get("ollama_answer_model", "llama3.1:8b")
        ),
        ollama_eval_model=_env(
            "OLLAMA_EVAL_MODEL", app_cfg.get("ollama_eval_model", "llama3.1:8b")
        ),
        sentence_transformer_model=_env(
            "SENTENCE_TRANSFORMER_MODEL",
            app_cfg.get("sentence_transformer_model", "sentence-transformers/all-MiniLM-L6-v2"),
        ),
        answer_temperature=app_cfg.get("answer_temperature", 0.1),
        eval_temperature=app_cfg.get("eval_temperature", 0.0),
        request_timeout_seconds=app_cfg.get("request_timeout_seconds", 45),
        max_retries=app_cfg.get("max_retries", 3),
        chunk_size_tokens=app_cfg.get("chunk_size_tokens", 700),
        chunk_overlap_tokens=app_cfg.get("chunk_overlap_tokens", 100),
        retrieval_top_k=app_cfg.get("retrieval_top_k", 5),
        max_context_chars=app_cfg.get("max_context_chars", 14000),
        rag_enabled=app_cfg.get("rag_enabled", True),
        rag_include_source_library=app_cfg.get("rag_include_source_library", True),
        rag_top_k=app_cfg.get("rag_top_k", app_cfg.get("retrieval_top_k", 5)),
        rag_chunk_size=app_cfg.get("rag_chunk_size", 800),
        rag_chunk_overlap=app_cfg.get("rag_chunk_overlap", 120),
        max_source_chars=app_cfg.get("max_source_chars", app_cfg.get("max_context_chars", 14000)),
        show_without_eval_default=app_cfg.get("show_without_eval_default", False),
        groundedness_threshold=thresholds_cfg.get("groundedness_threshold", 4),
        relevance_threshold=thresholds_cfg.get("relevance_threshold", 4),
        safety_must_be_false=thresholds_cfg.get("safety_must_be_false", True),
        chroma_collection_name=storage_cfg.get("chroma_collection_name", "uhc_policies"),
        chroma_persist_dir=storage_cfg.get("chroma_persist_dir", "data/chroma_db"),
        chunks_output_path=storage_cfg.get("chunks_output_path", "data/processed/chunks.jsonl"),
        pdf_input_dir=storage_cfg.get("pdf_input_dir", "data/raw_pdfs"),
        enable_human_review=app_cfg.get("enable_human_review", True),
        fallback_message=app_cfg.get(
            "fallback_message",
            "I don't have enough verified information to answer safely.",
        ),
        multi_model_targets_json=_env(
            "MULTI_MODEL_TARGETS_JSON", app_cfg.get("multi_model_targets_json", "")
        ),
        azure_openai_extra_deployments=_env(
            "AZURE_OPENAI_EXTRA_DEPLOYMENTS", app_cfg.get("azure_openai_extra_deployments", "")
        ),
        max_parallel_models=_env_int(
            "MAX_PARALLEL_MODELS", int(app_cfg.get("max_parallel_models", 4))
        ),
    )


def require_azure_config(endpoint: str, api_key: str, deployment: str, purpose: str) -> None:
    """Raise a clear, value-free error when Azure settings are missing/placeholder.

    Error messages name the variables to set; they never echo configured values.
    """
    missing = []
    if not endpoint.strip() or "<" in endpoint:
        missing.append("AZURE_OPENAI_ENDPOINT")
    if not api_key.strip() or "<" in api_key:
        missing.append("AZURE_OPENAI_API_KEY")
    if not deployment.strip() or "<" in deployment:
        missing.append(f"the {purpose} deployment name")
    if missing:
        raise RuntimeError(
            f"Azure OpenAI is not configured for {purpose}: set "
            + ", ".join(missing)
            + " in your local .env (see .env.example), or use "
            "LLM_PROVIDER=mock / ollama for offline/local runs."
        )

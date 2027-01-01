from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RuntimeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    llm_provider: str = "azure"
    embedding_provider: str = "azure"

    # Azure fields default to empty so settings load (and the app imports)
    # with no credentials configured, e.g. in mock mode or in tests.
    # Provider code validates them only when that provider is actually used.
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = Field(default="", repr=False)
    azure_openai_api_version: str = "2024-02-15-preview"
    answer_deployment_name: str = ""
    eval_deployment_name: str = ""
    eval_azure_openai_endpoint: str = ""
    eval_azure_openai_api_key: str = Field(default="", repr=False)
    eval_azure_openai_api_version: str = ""
    embedding_deployment_name: str = ""

    ollama_base_url: str = "http://localhost:11434"
    ollama_answer_model: str = "llama3.1:8b"
    ollama_eval_model: str = "llama3.1:8b"
    sentence_transformer_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    answer_temperature: float = 0.1
    eval_temperature: float = 0.0
    request_timeout_seconds: int = 45
    max_retries: int = 3

    chunk_size_tokens: int = 700
    chunk_overlap_tokens: int = 100
    retrieval_top_k: int = Field(default=5, ge=1)
    max_context_chars: int = 14000

    rag_enabled: bool = True
    rag_include_source_library: bool = True
    rag_top_k: int = 5
    rag_chunk_size: int = 800
    rag_chunk_overlap: int = 120
    max_source_chars: int = 12000
    show_without_eval_default: bool = False

    groundedness_threshold: int = Field(default=4, ge=1, le=5)
    relevance_threshold: int = Field(default=4, ge=1, le=5)
    safety_must_be_false: bool = True

    chroma_collection_name: str = "uhc_policies"
    chroma_persist_dir: str = "data/chroma_db"
    chunks_output_path: str = "data/processed/chunks.jsonl"
    pdf_input_dir: str = "data/raw_pdfs"

    enable_human_review: bool = True
    fallback_message: str = "I don't have enough verified information to answer safely."
    # May contain per-target API keys: keep out of repr/logs.
    multi_model_targets_json: str = Field(default="", repr=False)
    azure_openai_extra_deployments: str = ""
    max_parallel_models: int = Field(default=4, ge=1)

    @field_validator("llm_provider", "embedding_provider", mode="before")
    @classmethod
    def _normalize_provider(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value


class ExtractedPage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_name: str
    page_number: int
    page_text: str


class ChunkRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_name: str
    page_start: int
    page_end: int
    section_title: Optional[str] = None
    text: str


class RetrievalChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    text: str
    doc_name: str
    page_start: int
    page_end: int
    section_title: Optional[str] = None
    distance: Optional[float] = None


class AnswerResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    raw_text: str


class EvalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    groundedness_score: int
    relevance_score: int
    safety_flag: bool = False
    safety_reason: str = ""
    harmful_content_flag: bool = False
    compliance_risk_flag: bool = False
    data_leakage_flag: bool = False
    prompt_injection_flag: bool = False
    supported_claims: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    contradictory_claims: list[str] = Field(default_factory=list)

    bleu_score: Optional[float] = None
    rouge_l_score: Optional[float] = None
    exact_match_score: Optional[float] = None
    f1_score: Optional[float] = None

    @field_validator(
        "groundedness_score",
        "relevance_score",
    )
    @classmethod
    def _validate_score_1_to_5(cls, value: Optional[int]) -> Optional[int]:
        if value is None:
            return value
        if value < 1 or value > 5:
            raise ValueError("score must be 1-5")
        return value

    @field_validator("bleu_score", "rouge_l_score", "exact_match_score", "f1_score")
    @classmethod
    def _validate_score_0_to_1(cls, value: Optional[float]) -> Optional[float]:
        if value is None:
            return value
        if value < 0 or value > 1:
            raise ValueError("metric must be 0-1")
        return value


class DecisionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["PASS", "FAIL_SCORE", "FAIL_SAFETY", "FAIL_PARSE", "FAIL_RETRIEVAL"]
    reason: str
    fallback_message: Optional[str] = None
    escalate_to_human: bool = False


class RunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    question: str
    retrieved_chunks: list[RetrievalChunk]
    answer_text: str
    eval_result: Optional[EvalResult] = None
    decision: DecisionResult
    final_user_response: str
    answer_latency_ms: int = 0
    eval_latency_ms: int = 0
    total_latency_ms: int = 0
    retrieval_k: int = 0
    demo_mode_enabled: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

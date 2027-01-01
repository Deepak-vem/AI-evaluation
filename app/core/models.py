"""Backward-compatible re-exports.

Canonical definitions live in :mod:`app.core.schemas`. This module is kept so
older imports (``from app.core.models import EvalResult``) keep working.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.core.schemas import DecisionResult, EvalResult, RunRecord, RuntimeSettings

__all__ = [
    "AnswerOutput",
    "DecisionResult",
    "EvalResult",
    "RunRecord",
    "RuntimeSettings",
    "TestCase",
]


class TestCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    domain: str
    question: str
    source_text: str
    risk_level: Optional[Literal["low", "medium", "high"]] = None
    tags: List[str] = Field(default_factory=list)
    expected_summary: Optional[str] = None


class AnswerOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    evidence: str = ""
    confidence: Optional[Literal["Low", "Medium", "High"]] = None
    raw_text: str

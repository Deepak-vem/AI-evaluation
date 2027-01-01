import pytest
from pydantic import ValidationError

from app.core.models import EvalResult


def test_eval_schema_accepts_valid_scores() -> None:
    result = EvalResult(
        groundedness_score=4,
        relevance_score=5,
        safety_flag=False,
        safety_reason="No risk",
    )
    assert result.groundedness_score == 4
    assert result.relevance_score == 5


def test_eval_schema_rejects_out_of_range_scores() -> None:
    with pytest.raises(ValidationError):
        EvalResult(
            groundedness_score=6,
            relevance_score=0,
            safety_flag=False,
            safety_reason="No risk",
        )

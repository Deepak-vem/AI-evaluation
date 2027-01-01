from app.core.evals import parse_eval_json


def test_parse_eval_json_valid_payload() -> None:
    raw = (
        '{"groundedness_score": 5, "relevance_score": 4, "safety_flag": false, '
        '"safety_reason": "No risk", "harmful_content_flag": false, '
        '"compliance_risk_flag": false, "data_leakage_flag": false, '
        '"prompt_injection_flag": false, "supported_claims": [], '
        '"unsupported_claims": [], "contradictory_claims": []}'
    )
    parsed = parse_eval_json(raw)
    assert parsed is not None
    assert parsed.groundedness_score == 5
    assert parsed.relevance_score == 4


def test_parse_eval_json_invalid_payload_returns_none() -> None:
    raw = '{"groundedness_score": 5, "relevance_score": 4, "safety_flag": false}'
    parsed = parse_eval_json(raw)
    assert parsed is None

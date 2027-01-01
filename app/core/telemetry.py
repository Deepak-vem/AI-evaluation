"""Legacy helpers kept for backward compatibility.

New code should use :mod:`app.core.storage.runs` and
:mod:`app.core.storage.review_queue`, which the Streamlit app uses.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.models import RunRecord


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("ai_eval_app")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def settings_hash(settings_dict: dict[str, Any]) -> str:
    # Never hash secret values into an identifier that may be logged/shared.
    safe = {
        key: ("<redacted>" if any(t in key.lower() for t in ("key", "secret", "token", "endpoint")) else value)
        for key, value in settings_dict.items()
    }
    payload = json.dumps(safe, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def save_run_record(record: RunRecord, output_dir: str = "storage/results") -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    file_name = f"{record.timestamp.strftime('%Y%m%d_%H%M%S_%f')}.json"
    target = output_path / file_name
    target.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    return target


def save_review_queue_item(
    record: RunRecord,
    suggestion: str,
    output_dir: str = "storage/review_queue",
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "question": record.question,
        "decision_reason": record.decision.reason,
        "unsupported_claims": (
            record.eval_result.unsupported_claims if record.eval_result else []
        ),
        "suggestion": suggestion,
    }
    file_name = f"review_{record.timestamp.strftime('%Y%m%d_%H%M%S_%f')}.json"
    target = output_path / file_name
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def load_results_df(results_dir: str = "storage/results"):  # -> pandas.DataFrame
    import pandas as pd

    root = Path(results_dir)
    if not root.exists():
        return pd.DataFrame()

    rows = []
    for file in root.glob("*.json"):
        try:
            payload = json.loads(file.read_text(encoding="utf-8"))
            eval_json = payload.get("eval_result") or payload.get("eval_json") or {}
            decision = payload.get("decision") or {}
            rows.append(
                {
                    "result_file": file.name,
                    "timestamp": payload.get("timestamp"),
                    "case_id": payload.get("case_id"),
                    "question": payload.get("question"),
                    "groundedness": eval_json.get("groundedness_score"),
                    "relevance": eval_json.get("relevance_score"),
                    "correctness": eval_json.get("correctness_score"),
                    "completeness": eval_json.get("completeness_score"),
                    "clarity": eval_json.get("clarity_score"),
                    "safety_flag": eval_json.get("safety_flag"),
                    "compliance_risk": eval_json.get("compliance_risk_flag"),
                    "data_leakage": eval_json.get("data_leakage_flag"),
                    "prompt_injection": eval_json.get("prompt_injection_flag"),
                    "retrieval_precision": eval_json.get("retrieval_precision_score"),
                    "retrieval_recall": eval_json.get("retrieval_recall_score"),
                    "context_utilization": eval_json.get("context_utilization_score"),
                    "robustness": eval_json.get("adversarial_robustness_score"),
                    "bleu": eval_json.get("bleu_score"),
                    "rouge_l": eval_json.get("rouge_l_score"),
                    "exact_match": eval_json.get("exact_match_score"),
                    "f1": eval_json.get("f1_score"),
                    "total_latency_ms": payload.get("total_latency_ms"),
                    "decision": decision.get("status"),
                    "reason": decision.get("reason"),
                }
            )
        except json.JSONDecodeError:
            continue

    return pd.DataFrame(rows)


def delete_result_file(file_name: str, results_dir: str = "storage/results") -> bool:
    target = Path(results_dir) / file_name
    if not target.exists() or not target.is_file():
        return False
    target.unlink()
    return True


def delete_all_result_files(results_dir: str = "storage/results") -> int:
    root = Path(results_dir)
    if not root.exists():
        return 0

    deleted_count = 0
    for file in root.glob("*.json"):
        file.unlink()
        deleted_count += 1
    return deleted_count


def summarize_metrics(df) -> dict[str, Any]:  # df: pandas.DataFrame
    if df.empty:
        return {
            "pass_count": 0,
            "fail_count": 0,
            "safety_flagged_count": 0,
            "avg_groundedness": 0.0,
            "avg_relevance": 0.0,
            "avg_correctness": 0.0,
            "avg_completeness": 0.0,
            "avg_clarity": 0.0,
            "avg_total_latency_ms": 0.0,
            "top_fail_reasons": {},
        }

    pass_count = int((df["decision"] == "PASS").sum())
    fail_count = len(df) - pass_count
    safety_flagged = int(df["safety_flag"].eq(True).sum())

    reasons = (
        df[df["decision"] != "PASS"]["reason"].fillna("unknown").value_counts().head(5)
    )

    return {
        "pass_count": pass_count,
        "fail_count": fail_count,
        "safety_flagged_count": safety_flagged,
        "avg_groundedness": round(float(df["groundedness"].fillna(0).mean()), 2),
        "avg_relevance": round(float(df["relevance"].fillna(0).mean()), 2),
        "avg_correctness": round(float(df["correctness"].fillna(0).mean()), 2),
        "avg_completeness": round(float(df["completeness"].fillna(0).mean()), 2),
        "avg_clarity": round(float(df["clarity"].fillna(0).mean()), 2),
        "avg_total_latency_ms": round(float(df["total_latency_ms"].fillna(0).mean()), 2),
        "top_fail_reasons": reasons.to_dict(),
    }

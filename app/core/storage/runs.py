from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.core.schemas import RunRecord


def save_run_record(record: RunRecord, output_dir: str = "storage/results") -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    file_name = f"{record.timestamp.strftime('%Y%m%d_%H%M%S_%f')}.json"
    target = output_path / file_name
    target.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    return target


def delete_run_record(result_file: str, results_dir: str = "storage/results") -> bool:
    root = Path(results_dir)
    target = root / result_file

    if target.suffix.lower() != ".json":
        raise ValueError("Only JSON result files can be deleted.")

    try:
        resolved_target = target.resolve()
        resolved_root = root.resolve()
    except FileNotFoundError:
        resolved_root = root
        resolved_target = target

    if resolved_root not in resolved_target.parents:
        raise ValueError("Invalid result file path.")

    if not target.exists():
        return False

    target.unlink()
    return True


def delete_run_records(result_files: list[str], results_dir: str = "storage/results") -> tuple[int, int]:
    deleted = 0
    missing = 0
    for file_name in result_files:
        if delete_run_record(file_name, results_dir=results_dir):
            deleted += 1
        else:
            missing += 1
    return deleted, missing


def load_runs_df(results_dir: str = "storage/results"):  # -> pandas.DataFrame
    import pandas as pd

    root = Path(results_dir)
    if not root.exists():
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for file in sorted(root.glob("*.json")):
        try:
            payload = json.loads(file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(payload, dict):
            continue

        eval_payload = payload.get("eval_result") or {}
        decision = payload.get("decision") or {}
        rows.append(
            {
                "result_file": file.name,
                "timestamp": payload.get("timestamp"),
                "question": payload.get("question"),
                "groundedness": eval_payload.get("groundedness_score"),
                "relevance": eval_payload.get("relevance_score"),
                "safety": eval_payload.get("safety_flag"),
                "decision": decision.get("status"),
                "reason": decision.get("reason"),
                "demo_mode_enabled": payload.get("demo_mode_enabled", False),
            }
        )

    return pd.DataFrame(rows)


def summarize_metrics(df) -> dict[str, Any]:  # df: pandas.DataFrame
    if df.empty:
        return {
            "total_runs": 0,
            "pass_rate": 0.0,
            "block_rate": 0.0,
            "blocked_count": 0,
            "safety_flagged_count": 0,
            "safety_flag_rate": 0.0,
            "hallucination_rate": 0.0,
            "avg_groundedness": 0.0,
            "avg_relevance": 0.0,
        }

    total = len(df)
    pass_count = int((df["decision"] == "PASS").sum())
    blocked_count = total - pass_count
    safety_flagged = int(df["safety"].eq(True).sum())
    # Hallucination = groundedness < 4
    hallucination_count = int((df["groundedness"].fillna(5) < 4).sum())

    return {
        "total_runs": total,
        "pass_rate": round((pass_count / total) * 100, 2),
        "block_rate": round((blocked_count / total) * 100, 2),
        "blocked_count": blocked_count,
        "safety_flagged_count": safety_flagged,
        "safety_flag_rate": round((safety_flagged / total) * 100, 2),
        "hallucination_rate": round((hallucination_count / total) * 100, 2),
        "avg_groundedness": round(float(df["groundedness"].fillna(0).mean()), 2),
        "avg_relevance": round(float(df["relevance"].fillna(0).mean()), 2),
    }

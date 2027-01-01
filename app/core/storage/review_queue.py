from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from app.core.schemas import RunRecord


def save_review_item(record: RunRecord, output_dir: str = "storage/review_queue") -> Path:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    payload = {
        "queued_at": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "question": record.question,
        "answer_text": record.answer_text,
        "decision": record.decision.model_dump(),
        "eval_result": record.eval_result.model_dump() if record.eval_result else None,
        "retrieved_chunks": [chunk.model_dump() for chunk in record.retrieved_chunks],
    }

    path = root / f"review_{record.timestamp.strftime('%Y%m%d_%H%M%S_%f')}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path

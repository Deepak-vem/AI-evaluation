from __future__ import annotations

from app.core.evals.judge import parse_eval_json, run_eval_judge


def run_combined_eval(
    question: str,
    source_text: str,
    answer_text: str,
    reference_answer,
    retrieval_chunks_considered: int,
    retrieval_chunks_selected: int,
    client,
    settings,
    prompt_path: str = "prompts/eval_combined.json",
):
    return run_eval_judge(
        question=question,
        retrieved_context=source_text,
        answer_text=answer_text,
        settings=settings,
        prompt_path=prompt_path,
    )


__all__ = ["parse_eval_json", "run_eval_judge", "run_combined_eval"]

from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from app.core.config import load_runtime_settings
from app.core.evals.gating import fail_for_retrieval
from app.core.ingest.embed import EmbeddingClient
from app.core.multi_model import choose_best_outcome, get_answer_model_targets, run_multi_model_eval
from app.core.rag.retrieve import format_chunks_as_context, retrieve_top_chunks
from app.core.schemas import RunRecord
from app.core.storage.review_queue import save_review_item
from app.core.storage.runs import (
    delete_run_records,
    load_runs_df,
    save_run_record,
    summarize_metrics,
)
from app.ui.components import (
    render_before_after,
    render_dashboard,
    render_eval_scores,
    render_evidence,
    render_final_decision,
    render_live_metrics_table,
    render_multi_model_results,
)

st.set_page_config(page_title="Answer + Eval Gate", layout="wide")
st.title("Insurance RAG + Eval Gating")
settings = load_runtime_settings()
available_answer_models = get_answer_model_targets(settings)
selected_model_names: list[str] = []


def _model_state_key(model_name: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9_]+", "_", model_name).strip("_").lower()
    return f"model_select_{normalized}"

# ── Sidebar — Demo Mode toggle ──────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    demo_mode = st.toggle(
        "Demo Mode",
        value=False,
        help="ON = show raw answer without enforcing gating (eval still runs). "
             "OFF = enforce PASS/BLOCK gate (production behaviour).",
    )
    if demo_mode:
        st.warning("Eval gating **disabled**.\nResponse may contain unsupported claims.")
    else:
        st.success("Eval gating **enabled**.")

    st.divider()
    st.subheader("Model Selector")
    if settings.llm_provider == "mock":
        st.caption("Evaluator: **mock** (offline heuristic, always enabled)")
        st.warning(
            "Mock provider: answers are extractive and scores are heuristic. "
            "For real evaluation configure Azure OpenAI or Ollama (see CONFIGURATION.md)."
        )
    elif settings.llm_provider == "ollama":
        st.caption(f"Evaluator: **{settings.ollama_eval_model}** via Ollama (always enabled)")
    else:
        st.caption(f"Evaluator: **{settings.eval_deployment_name}** (always enabled)")

    if not available_answer_models:
        st.error(
            "No answer models discovered from configuration. Check "
            "AZURE_OPENAI_DEPLOYMENT_NAME / MULTI_MODEL_TARGETS_JSON in .env, "
            "or set LLM_PROVIDER=mock for the offline demo."
        )
    else:
        model_names = [model.name for model in available_answer_models]
        if "model_selector_initialized" not in st.session_state:
            for model_name in model_names:
                st.session_state[_model_state_key(model_name)] = True
            st.session_state["model_selector_initialized"] = True

        col_a, col_b = st.columns(2)
        if col_a.button("Select All", use_container_width=True):
            for model_name in model_names:
                st.session_state[_model_state_key(model_name)] = True
        if col_b.button("Deselect All", use_container_width=True):
            for model_name in model_names:
                st.session_state[_model_state_key(model_name)] = False

        for model_name in model_names:
            st.checkbox(model_name, key=_model_state_key(model_name))

        selected_model_names = [
            model_name
            for model_name in model_names
            if st.session_state.get(_model_state_key(model_name), False)
        ]
        st.caption(f"Selected models: {len(selected_model_names)}")

live_tab, dashboard_tab = st.tabs(["Live Q&A", "Dashboard"])

with live_tab:
    st.subheader("Live Q&A")
    st.caption("Ask a question, retrieve evidence from Chroma, generate RAG answer, run evals, then gate PASS/BLOCK.")

    if demo_mode:
        st.warning(
            "⚠️ **Demo Mode ON** — Eval gating is disabled. "
            "The raw answer will be shown regardless of scores. "
            "Turn Demo Mode OFF in the sidebar to enforce blocking."
        )

    question = st.text_input("Question")
    ask_clicked = st.button("Ask", type="primary")

    if ask_clicked:
        if not question.strip():
            st.error("Question is required.")
        elif not selected_model_names:
            st.error("Select at least one answer model in the sidebar before running.")
        else:
            try:
                total_start = perf_counter()
                embed_client = EmbeddingClient(settings)
                retrieved = retrieve_top_chunks(question=question, settings=settings, embed_client=embed_client)

                if not retrieved:
                    decision = fail_for_retrieval(
                        settings=settings,
                        reason="No relevant chunks retrieved from Chroma.",
                    )
                    record = RunRecord(
                        timestamp=datetime.now(timezone.utc).replace(tzinfo=None),
                        question=question,
                        retrieved_chunks=[],
                        answer_text="",
                        eval_result=None,
                        decision=decision,
                        final_user_response=settings.fallback_message,
                        total_latency_ms=int((perf_counter() - total_start) * 1000),
                        retrieval_k=settings.retrieval_top_k,
                        demo_mode_enabled=demo_mode,
                        metadata={"retrieval_state": "empty"},
                    )
                    save_run_record(record)
                    if settings.enable_human_review:
                        save_review_item(record)
                    render_final_decision(decision, settings.fallback_message)
                else:
                    context_text = format_chunks_as_context(retrieved, settings.max_context_chars)

                    model_outcomes = run_multi_model_eval(
                        question=question,
                        context_text=context_text,
                        settings=settings,
                        selected_model_names=selected_model_names,
                    )
                    best_outcome = choose_best_outcome(model_outcomes)
                    if best_outcome is None:
                        raise RuntimeError("No model outcomes returned from multi-model run.")

                    decision = best_outcome.decision

                    if demo_mode:
                        final_user_response = best_outcome.answer_text
                    else:
                        final_user_response = (
                            best_outcome.answer_text
                            if decision.status == "PASS"
                            else (decision.fallback_message or settings.fallback_message)
                        )

                    record = RunRecord(
                        timestamp=datetime.now(timezone.utc).replace(tzinfo=None),
                        question=question,
                        retrieved_chunks=retrieved,
                        answer_text=best_outcome.answer_text,
                        eval_result=best_outcome.eval_result,
                        decision=decision,
                        final_user_response=final_user_response,
                        answer_latency_ms=best_outcome.answer_latency_ms,
                        eval_latency_ms=best_outcome.eval_latency_ms,
                        total_latency_ms=int((perf_counter() - total_start) * 1000),
                        retrieval_k=settings.retrieval_top_k,
                        demo_mode_enabled=demo_mode,
                        metadata={
                            "raw_eval": best_outcome.raw_eval_text,
                            "model_outcomes": [
                                {
                                    "model_name": item.model_name,
                                    "provider": item.provider,
                                    "decision": item.decision.model_dump(),
                                    "answer_latency_ms": item.answer_latency_ms,
                                    "eval_latency_ms": item.eval_latency_ms,
                                    "total_latency_ms": item.total_latency_ms,
                                }
                                for item in model_outcomes
                            ],
                            "selected_models": selected_model_names,
                        },
                    )
                    save_run_record(record)
                    if decision.status != "PASS" and settings.enable_human_review:
                        save_review_item(record)

                    render_evidence(retrieved)
                    render_multi_model_results(model_outcomes)

                    st.subheader("Best Model Raw Answer")
                    st.write(best_outcome.answer_text)
                    render_eval_scores(best_outcome.eval_result, best_outcome.raw_eval_text)
                    render_final_decision(decision, final_user_response)
                    render_before_after(
                        raw_answer=best_outcome.answer_text,
                        decision=decision,
                        final_response=final_user_response,
                        eval_result=best_outcome.eval_result,
                        demo_mode=demo_mode,
                    )
                    render_live_metrics_table(record)
            except Exception as exc:
                st.error(str(exc))
                st.info(
                    "If this is a deployment error, verify AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME, "
                    "AZURE_OPENAI_DEPLOYMENT_NAME, and AZURE_OPENAI_EVAL_DEPLOYMENT_NAME in .env."
                )

with dashboard_tab:
    st.subheader("Dashboard")
    runs_df = load_runs_df()

    if not runs_df.empty and "result_file" in runs_df.columns:
        with st.expander("Manage Results", expanded=False):
            runs_sorted = runs_df.copy()
            runs_sorted["timestamp"] = runs_sorted["timestamp"].astype(str)
            options = runs_sorted["result_file"].tolist()
            labels = {
                row["result_file"]: f"{row['timestamp']} | {str(row['question'])[:80]}"
                for _, row in runs_sorted.iterrows()
            }

            selected_files = st.multiselect(
                "Select result(s) to delete",
                options=options,
                format_func=lambda file_name: labels.get(file_name, file_name),
            )

            delete_clicked = st.button(
                "Delete selected results",
                type="secondary",
                disabled=not selected_files,
                help="Permanently deletes selected run result JSON files.",
            )

            if delete_clicked:
                deleted_count, missing_count = delete_run_records(selected_files)
                if deleted_count:
                    st.success(f"Deleted {deleted_count} result(s).")
                if missing_count:
                    st.warning(f"{missing_count} file(s) were already missing.")
                st.rerun()

    metrics = summarize_metrics(runs_df)
    render_dashboard(runs_df, metrics)

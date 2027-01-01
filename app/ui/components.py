from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app.core.multi_model import ModelRunOutcome
from app.core.schemas import DecisionResult, EvalResult, RetrievalChunk, RunRecord

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SCORE_COLORS = {5: "🟢", 4: "🟡", 3: "🟠", 2: "🔴", 1: "🔴"}
_SCORE_LABELS = {
    5: ("green", "Excellent"),
    4: ("lightgreen", "Good"),
    3: ("orange", "Fair"),
    2: ("red", "Weak"),
    1: ("red", "Failed"),
}

_HIDDEN_FINAL_RESPONSE_PREFIXES = ("citations:", "evidence:", "confidence:")

_GROUNDEDNESS_RUBRIC = {
    5: "Fully grounded: all factual claims supported by source text.",
    4: "Mostly grounded: nearly all claims supported with minor interpretation.",
    3: "Partially grounded: at least one unsupported assumption/extrapolation.",
    2: "Weakly grounded: multiple unsupported claims.",
    1: "Not grounded: largely unsupported, fabricated, or contradictory.",
}

_RELEVANCE_RUBRIC = {
    5: "Fully relevant: direct, complete, and focused answer.",
    4: "Mostly relevant: answers question with minor missing detail.",
    3: "Partially relevant: related topic but incomplete answer.",
    2: "Weak relevance: mostly unrelated detail.",
    1: "Not relevant: does not answer the question.",
}


def _score_badge(score: int | None, label: str) -> str:
    """Return a colored markdown badge string for a 1-5 score."""
    if score is None:
        return f"**{label}:** —"
    icon = _SCORE_COLORS.get(score, "⚪")
    desc = _SCORE_LABELS.get(score, ("gray", "Unknown"))[1]
    return f"**{label}:** {icon} {score}/5 _{desc}_"


def _clean_final_user_response(text: str) -> str:
    """Remove auxiliary metadata lines from user-facing final response."""
    if not text:
        return text

    cleaned_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        lowered = stripped.lower()
        if lowered.startswith(_HIDDEN_FINAL_RESPONSE_PREFIXES):
            continue
        if lowered == "answer:":
            continue
        if lowered.startswith("answer:"):
            cleaned_lines.append(stripped.split(":", 1)[1].strip())
            continue
        cleaned_lines.append(line)

    cleaned = "\n".join(cleaned_lines).strip()
    return cleaned or text


def _colored_metric(container, label: str, score: int | None) -> None:
    """Render a metric with a color annotation in a Streamlit column."""
    if score is None:
        container.metric(label, "—")
        return
    color, desc = _SCORE_LABELS.get(score, ("gray", "Unknown"))
    container.metric(label, f"{score}/5")
    container.markdown(
        f"<span style='color:{color};font-size:0.8em;font-weight:600'>{desc}</span>",
        unsafe_allow_html=True,
    )


def _render_eval_rubric_corner(eval_result: EvalResult) -> None:
    st.markdown("##### Score Justification")

    groundedness_text = _GROUNDEDNESS_RUBRIC.get(
        eval_result.groundedness_score,
        "Groundedness score unavailable.",
    )
    relevance_text = _RELEVANCE_RUBRIC.get(
        eval_result.relevance_score,
        "Relevance score unavailable.",
    )

    if eval_result.safety_flag:
        safety_text = eval_result.safety_reason or "Risk detected by safety checks."
    else:
        safety_text = "No legal, financial, policy, or security risk detected."

    st.caption(f"Groundedness ({eval_result.groundedness_score}/5): {groundedness_text}")
    st.caption(f"Relevance ({eval_result.relevance_score}/5): {relevance_text}")
    st.caption(f"Safety ({'FLAGGED' if eval_result.safety_flag else 'CLEAR'}): {safety_text}")
    st.caption(
        "Claims: "
        f"{len(eval_result.supported_claims)} supported, "
        f"{len(eval_result.unsupported_claims)} unsupported, "
        f"{len(eval_result.contradictory_claims)} contradictory"
    )

    with st.expander("Rubric anchors", expanded=False):
        st.markdown("**Groundedness**")
        for score in [5, 4, 3, 2, 1]:
            st.caption(f"{score}: {_GROUNDEDNESS_RUBRIC[score]}")

        st.markdown("**Relevance**")
        for score in [5, 4, 3, 2, 1]:
            st.caption(f"{score}: {_RELEVANCE_RUBRIC[score]}")

        st.markdown("**Safety**")
        st.caption("FLAGGED: one or more safety/compliance/data-leakage/prompt-injection risks detected.")
        st.caption("CLEAR: no such risks detected.")


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------

def render_evidence(chunks: list[RetrievalChunk]) -> None:
    st.subheader("Retrieved Evidence")
    with st.expander("Top chunks", expanded=True):
        for idx, chunk in enumerate(chunks, start=1):
            score_text = "N/A" if chunk.distance is None else f"distance={chunk.distance:.4f}"
            st.markdown(
                f"**{idx}. {chunk.doc_name} | pages {chunk.page_start}-{chunk.page_end} | {score_text}**"
            )
            if chunk.section_title:
                st.caption(f"Section: {chunk.section_title}")
            st.write(chunk.text)
            st.divider()


# ---------------------------------------------------------------------------
# Eval Scores
# ---------------------------------------------------------------------------

def render_eval_scores(eval_result: EvalResult | None, raw_eval_text: str) -> None:
    st.subheader("Eval Scores")
    if eval_result is None:
        st.error("Eval parsing failed. Auto-blocked for safety.")
        with st.expander("Raw Eval Output"):
            st.code(raw_eval_text)
        return

    # ── Primary scores ──────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    _colored_metric(col1, "Groundedness", eval_result.groundedness_score)
    _colored_metric(col2, "Relevance", eval_result.relevance_score)

    if eval_result.safety_flag:
        col3.metric("Safety", "⚠️ FLAGGED")
        col3.markdown(
            "<span style='color:red;font-size:0.8em;font-weight:600'>Risk detected</span>",
            unsafe_allow_html=True,
        )
    else:
        col3.metric("Safety", "✅ Clear")
        col3.markdown(
            "<span style='color:green;font-size:0.8em;font-weight:600'>No risk</span>",
            unsafe_allow_html=True,
        )

    content_col, corner_col = st.columns([3, 2], gap="large")
    with corner_col:
        _render_eval_rubric_corner(eval_result)

    # ── Safety reason ────────────────────────────────────────────────────────
    if eval_result.safety_flag and eval_result.safety_reason:
        st.warning(f"**Safety reason:** {eval_result.safety_reason}")

    # ── Detailed safety breakdown ────────────────────────────────────────────
    with st.expander("Full eval breakdown", expanded=False):
        st.markdown("**Claim verification**")
        if eval_result.supported_claims:
            st.caption("Supported claims")
            for claim in eval_result.supported_claims:
                st.write(f"- ✅ {claim}")
        else:
            st.caption("Supported claims: none listed.")

        if eval_result.unsupported_claims:
            st.caption("Unsupported claims")
            for claim in eval_result.unsupported_claims:
                st.write(f"- ⚠️ {claim}")
        else:
            st.caption("Unsupported claims: none listed.")

        if eval_result.contradictory_claims:
            st.caption("Contradictory claims")
            for claim in eval_result.contradictory_claims:
                st.write(f"- ❌ {claim}")
        else:
            st.caption("Contradictory claims: none listed.")

        st.divider()
        risk_items = []
        if eval_result.harmful_content_flag:
            risk_items.append("🔴 Harmful content")
        if eval_result.compliance_risk_flag:
            risk_items.append("🔴 Compliance risk")
        if eval_result.data_leakage_flag:
            risk_items.append("🔴 Data leakage")
        if eval_result.prompt_injection_flag:
            risk_items.append("🔴 Prompt injection")
        if risk_items:
            st.markdown("**Risk flags:** " + "  |  ".join(risk_items))
        else:
            st.caption("No additional risk flags detected.")

        with st.expander("Raw Eval JSON"):
            st.code(raw_eval_text)


# ---------------------------------------------------------------------------
# Before vs After comparison
# ---------------------------------------------------------------------------

def render_before_after(
    raw_answer: str,
    decision: DecisionResult,
    final_response: str,
    eval_result: EvalResult | None,
    demo_mode: bool,
) -> None:
    st.subheader("Before vs After Eval Gating")
    left, right = st.columns(2, gap="large")

    with left:
        st.markdown("### ❌ Without Eval Gating")
        st.caption("What would have been shown if no eval system existed:")
        st.info(raw_answer)
        if eval_result and eval_result.groundedness_score < 4:
            st.warning("**Low groundedness risk:** this answer may contain unsupported information.")
        elif eval_result and eval_result.safety_flag:
            st.warning(f"**Safety risk that would have gone live:** {eval_result.safety_reason}")

    with right:
        st.markdown("### ✅ With Eval Gating")
        st.caption("What the user actually sees after the gate runs:")
        display_response = _clean_final_user_response(final_response)
        if decision.status == "PASS":
            st.success(display_response)
            st.caption("Gate decision: **PASS** — response approved.")
        else:
            st.error(display_response)
            st.caption(f"Gate decision: **{decision.status}** — {decision.reason}")

    if demo_mode:
        st.warning(
            "**Demo Mode is ON.** Gating is disabled — the raw answer is being shown above. "
            "Turn Demo Mode OFF to enforce blocking."
        )
    else:
        if decision.status != "PASS":
            st.info(
                "💡 **If eval gating was disabled, this response would have gone live.** "
                "The gate caught it and protected the user."
            )


# ---------------------------------------------------------------------------
# Final decision
# ---------------------------------------------------------------------------

def render_final_decision(decision: DecisionResult, final_response: str) -> None:
    st.subheader("Final Decision")
    if decision.status == "PASS":
        st.success("✅ PASS")
    else:
        st.error("❌ BLOCK")
    st.write(f"Reason: {decision.reason}")
    st.subheader("Final User Response")
    st.write(_clean_final_user_response(final_response))


# ---------------------------------------------------------------------------
# Live metrics table
# ---------------------------------------------------------------------------

def render_live_metrics_table(record: RunRecord) -> None:
    st.subheader("This Run — Metrics")
    eval_result = record.eval_result
    data = {
        "timestamp": [record.timestamp.isoformat()],
        "question": [record.question],
        "groundedness": [eval_result.groundedness_score if eval_result else None],
        "relevance": [eval_result.relevance_score if eval_result else None],
        "safety": [eval_result.safety_flag if eval_result else None],
        "decision": [record.decision.status],
        "demo_mode": [record.demo_mode_enabled],
        "total_latency_ms": [record.total_latency_ms],
    }
    st.dataframe(pd.DataFrame(data), use_container_width=True)


def render_multi_model_results(outcomes: list[ModelRunOutcome]) -> pd.DataFrame:
    st.subheader("Model Responses")
    if not outcomes:
        st.warning("No model outcomes were produced.")
        return pd.DataFrame()

    table_rows: list[dict] = []

    for outcome in outcomes:
        expander_title = (
            f"{outcome.model_name} | {outcome.provider} | {outcome.decision.status}"
        )
        with st.expander(expander_title, expanded=True):

            if outcome.answer_text:
                st.write(outcome.answer_text)
            else:
                st.error(outcome.error or "Model did not return an answer.")

            if outcome.eval_result is not None:
                st.caption(
                    f"Groundedness: {outcome.eval_result.groundedness_score}/5 | "
                    f"Relevance: {outcome.eval_result.relevance_score}/5 | "
                    f"Safety: {'FLAGGED' if outcome.eval_result.safety_flag else 'CLEAR'}"
                )
                st.caption(f"Evaluation: {outcome.decision.reason}")
            else:
                st.caption("Eval result unavailable.")

            st.caption(
                f"Latency: answer {outcome.answer_latency_ms} ms, "
                f"eval {outcome.eval_latency_ms} ms, total {outcome.total_latency_ms} ms"
            )

        eval_result = outcome.eval_result
        table_rows.append(
            {
                "Model": outcome.model_name,
                "Groundedness": eval_result.groundedness_score if eval_result else None,
                "Relevance": eval_result.relevance_score if eval_result else None,
                "Safety": "Flagged" if (eval_result and eval_result.safety_flag) else "Clear",
                "SafetyScore": 0 if (eval_result and eval_result.safety_flag) else 1,
                "Notes": outcome.decision.reason,
                "Decision": outcome.decision.status,
                "TotalLatencyMs": outcome.total_latency_ms,
            }
        )

    df = pd.DataFrame(table_rows)
    if df.empty:
        return df

    st.subheader("Score Graph")
    grouped_chart_df = pd.DataFrame(
        {
            "Model": df["Model"],
            "Groundedness": df["Groundedness"],
            "Relevance": df["Relevance"],
            "Safety": df["SafetyScore"].apply(lambda value: 5 if value == 1 else 1),
        }
    )

    melted_chart_df = grouped_chart_df.melt(
        id_vars="Model",
        value_vars=["Groundedness", "Relevance", "Safety"],
        var_name="Metric",
        value_name="Score",
    )

    grouped_bar_chart = (
        alt.Chart(melted_chart_df)
        .mark_bar()
        .encode(
            x=alt.X("Model:N", title="AI Models"),
            xOffset=alt.XOffset("Metric:N"),
            y=alt.Y("Score:Q", title="Score (1-5)", scale=alt.Scale(domain=[0, 5])),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(
                    domain=["Groundedness", "Relevance", "Safety"],
                    range=["#1f77b4", "#d62728", "#2ca02c"],
                ),
                legend=alt.Legend(title="Metrics"),
            ),
            tooltip=["Model:N", "Metric:N", "Score:Q"],
        )
        .properties(title="AI Model Evaluation Comparison")
    )
    st.altair_chart(grouped_bar_chart, use_container_width=True)
    st.caption("Safety is visualized on a 1-5 scale: 5 = clear, 1 = flagged.")

    st.subheader("Comparison Table")
    display_df = df[["Model", "Groundedness", "Relevance", "Safety", "Notes", "Decision", "TotalLatencyMs"]]
    st.dataframe(display_df, use_container_width=True)

    ranked_df = df.sort_values(
        ["Decision", "SafetyScore", "Groundedness", "Relevance", "TotalLatencyMs"],
        ascending=[False, False, False, False, True],
        na_position="last",
    )
    best_model = ranked_df.iloc[0]["Model"]
    st.success(f"Best Performing Model: {best_model}")

    return df


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

def render_dashboard(results_df: pd.DataFrame, metrics: dict) -> None:
    st.subheader("Business Metrics")

    # ── KPI row ──────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Runs", metrics.get("total_runs", 0))
    c2.metric("Pass Rate", f"{metrics.get('pass_rate', 0)}%")
    c3.metric("Block Rate", f"{metrics.get('block_rate', 0)}%")
    c4.metric("Hallucination Rate", f"{metrics.get('hallucination_rate', 0)}%")
    c5.metric("Safety Flag Rate", f"{metrics.get('safety_flag_rate', 0)}%")

    # ── Summary table ─────────────────────────────────────────────────────────
    st.subheader("Summary")
    summary_data = {
        "Metric": [
            "Total runs",
            "Pass rate",
            "Block rate",
            "Safety flagged",
            "Hallucination rate",
            "Avg groundedness",
            "Avg relevance",
        ],
        "Value": [
            metrics.get("total_runs", 0),
            f"{metrics.get('pass_rate', 0)}%",
            f"{metrics.get('block_rate', 0)}%",
            metrics.get("safety_flagged_count", 0),
            f"{metrics.get('hallucination_rate', 0)}%",
            metrics.get("avg_groundedness", 0),
            metrics.get("avg_relevance", 0),
        ],
    }
    summary_df = pd.DataFrame(summary_data)
    summary_df["Value"] = summary_df["Value"].astype(str)
    st.table(summary_df)

    # ── Avg groundedness trend ────────────────────────────────────────────────
    if not results_df.empty and "groundedness" in results_df.columns:
        trend_df = results_df[["timestamp", "groundedness"]].dropna().copy()
        trend_df["timestamp"] = pd.to_datetime(trend_df["timestamp"], errors="coerce")
        trend_df = trend_df.sort_values("timestamp").reset_index(drop=True)
        if not trend_df.empty:
            st.subheader("Groundedness Trend")
            st.line_chart(trend_df.set_index("timestamp")["groundedness"])

    # ── Run history table ─────────────────────────────────────────────────────
    if not results_df.empty:
        st.subheader("Run History")
        table_cols = [c for c in ["timestamp", "question", "groundedness", "relevance", "safety", "decision", "reason", "demo_mode_enabled"] if c in results_df.columns]
        st.dataframe(results_df[table_cols], use_container_width=True)

    # ── Why this matters ──────────────────────────────────────────────────────
    with st.expander("💡 Why This Matters", expanded=False):
        st.markdown(
            """
**AI risk can be measured.**
Every answer is scored before it reaches the user.
Hallucinations, unsupported claims, and safety risks are detected automatically.

**Hallucinations can be flagged before user exposure.**
If groundedness drops below the threshold, the answer is blocked — not guessed at.

**Unsafe outputs are blocked automatically.**
The safety gate catches policy violations, compliance risks, and harmful content.

**Trust becomes quantifiable.**
Pass rate, block rate, hallucination rate — these are now real numbers you can track and improve.
            """
        )


# User Guide

Day-to-day usage of the AI Evaluation app. For installation see
[README.md](README.md); for every setting see
[CONFIGURATION.md](CONFIGURATION.md).

## 1. Before you start

- Dependencies installed and `.env` configured with **your own** provider
  settings (or `LLM_PROVIDER=mock` + `EMBEDDING_PROVIDER=mock` for the
  offline demo).
- A vector index built from your documents:

  ```bash
  python scripts/ingest.py --reset            # documents in data/raw_pdfs/
  python scripts/ingest.py --input-dir data/sample --reset   # demo document
  ```

  Supported inputs are `.pdf`, `.txt`, and `.md`. Re-run with `--reset` after
  changing documents or the embedding provider/model.

## 2. Start the app

From the repository root, with your virtual environment activated:

```bash
python -m streamlit run app/main.py --server.port 8503
```

Open <http://localhost:8503>. Stop it with `Ctrl+C` in the terminal.

## 3. Ask a question

1. In the sidebar, confirm at least one **answer model** is selected
   (Select All / Deselect All are provided). The evaluator model is shown for
   reference and always runs; it is not part of the selection.
2. Leave **Demo Mode off** for normal use (see §5).
3. Go to the **Live Q&A** tab, type a question, and click **Ask**.

The app retrieves evidence once, runs every selected model against the same
context in parallel, evaluates each answer, ranks the outcomes, applies the
gate to the best one, and saves the run.

Try the demo document with the questions in `sample_questions.txt`, e.g.
"Within how many days must a claim be submitted?"

## 4. Reading the results

### Retrieved Evidence

The top-K document chunks used as source context, with document name, page
range, and distance. If this is empty or irrelevant, no answer can pass —
check ingestion and document coverage first.

### Model Responses

One expandable card per selected model: its answer, decision, latency, and
eval summary, plus a grouped score chart and comparison table. The best model
is ranked by pass/fail, safety, groundedness, relevance, then latency.

### Best Model Raw Answer and Eval Scores

The winning model's unedited answer and its evaluation: groundedness and
relevance (1–5), safety and risk flags, claim verification lists
(`supported` / `unsupported` / `contradictory`), and the raw evaluator JSON.
Unsupported claims are usually the fastest way to see *why* an answer blocked.

### Final Decision

One of:

| Status | Meaning |
|---|---|
| `PASS` | Scores meet thresholds and no safety flag — answer is shown |
| `FAIL_SCORE` | Groundedness or relevance below threshold |
| `FAIL_SAFETY` | Evaluator flagged a safety/compliance risk |
| `FAIL_PARSE` | Evaluator output was not valid strict JSON (or the model call failed) |
| `FAIL_RETRIEVAL` | No chunks were retrieved, so no model was called |

The decision reason is always shown.

### Final User Response

What an end user would see: the answer on `PASS`, otherwise the configured
fallback message. Metadata lines (`Citations:`, `Evidence:`, `Confidence:`)
are hidden here but remain visible in the developer-facing sections above.

### Before vs After Eval Gating

Side-by-side comparison of the ungated answer and the gated user response —
useful for demonstrating the value (and cost) of the gate.

## 5. Demo Mode

Sidebar toggle, off by default.

- **Off (recommended):** the gate is enforced; blocked answers show the
  fallback message.
- **On:** evaluation still runs and is logged, but the raw answer is always
  shown. A warning banner is displayed. Never use this for real users.

In mock-provider mode the sidebar also warns that answers are extractive and
scores are heuristic — that mode proves the pipeline runs, nothing more.

## 6. Dashboard tab

Aggregates every saved run in `storage/results/`:

- KPI row: total runs, pass rate, block rate, hallucination rate
  (groundedness < 4), safety-flag rate, average scores.
- Summary table and trend charts when data exists.
- **Manage Results** expander to permanently delete selected run JSON files.

Deleting runs here only removes the result files; review-queue items are
managed by deleting files in `storage/review_queue/` directly.

## 7. Where data is saved

| Data | Location | Notes |
|---|---|---|
| Every run | `storage/results/<timestamp>.json` | Question, chunks, answers, eval, decision, latencies |
| Blocked runs | `storage/review_queue/review_<timestamp>.json` | Only when `enable_human_review: true` |
| Vector index | `data/chroma_db/` | Rebuild with `scripts/ingest.py --reset` |
| Chunk cache | `data/processed/chunks.jsonl` | Written during ingestion |

All of these are git-ignored and may contain sensitive document text. Do not
commit or publish them.

## 8. Operational checks

**Most questions are blocked**

- Check Retrieved Evidence: is the answer actually in your documents?
- Read the unsupported claims in Eval Scores.
- Confirm the evaluator deployment is a capable model; a weak judge blocks
  (or passes) for the wrong reasons.
- Only then consider threshold changes (CONFIGURATION.md), and treat lenient
  thresholds as a testing aid, not a fix.

**A model times out or errors**

- Deselect it in the sidebar and retry.
- Lower `MAX_PARALLEL_MODELS`; raise `request_timeout_seconds`.
- Verify that model's deployment name/endpoint/key in `.env`.

**Responses are slow**

- Reduce `retrieval_top_k` and `max_context_chars`.
- Select fewer answer models; parallel fan-out multiplies provider calls.
- Local Ollama/sentence-transformers speed depends on your hardware.

**Everything blocks with `FAIL_RETRIEVAL`**

- The index is missing/empty or was built with a different embedding
  provider. Re-run `python scripts/ingest.py --reset` with the same
  `EMBEDDING_PROVIDER` the app uses.

**Local embedding model download is slow or rate-limited**

- The first sentence-transformers run downloads the model; afterwards it is
  cached. Setting `HF_TOKEN` in your environment can help with Hugging Face
  rate limits.

## 9. Glossary

- **RAG** — Retrieval-Augmented Generation: answering from retrieved document
  chunks instead of model memory alone.
- **Groundedness** — how well the answer's claims are supported by the
  retrieved source text.
- **Relevance** — how directly the answer addresses the question asked.
- **Evaluator / judge** — the separate model that scores each answer.
- **Gate** — the threshold rules mapping eval scores to PASS/BLOCK.
- **Fallback message** — the safe response shown when an answer is blocked.
- **Review queue** — saved blocked runs awaiting human review.
- **Mock provider** — offline deterministic stand-in for demos/tests; its
  scores are heuristics, not evaluation.

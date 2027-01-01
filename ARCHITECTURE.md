# Architecture

How the implemented system fits together: a Streamlit UI over a small,
provider-agnostic core. The design goal is that generation, evaluation, and
gating are separate, testable steps — and that the whole pipeline can run
offline (mock provider) with no API keys.

## System overview

```mermaid
flowchart LR
    subgraph Offline["Offline ingestion"]
        SRC["data/raw_pdfs/<br/>.pdf / .txt / .md"] --> EXT["extract.py"]
        EXT --> CHK["chunk.py"]
        CHK --> EMB["embed.py<br/>azure | sentence_transformers | mock"]
        EMB --> IDX["index.py"]
        IDX --> CHROMA[("Chroma<br/>data/chroma_db/")]
    end

    subgraph Runtime["Runtime (app/main.py)"]
        Q["Question"] --> RET["rag/retrieve.py<br/>top-K chunks"]
        CHROMA --> RET
        RET --> MM["multi_model.py<br/>parallel fan-out"]
        MM --> GEN["rag/generate.py<br/>azure | ollama | mock"]
        GEN --> JUDGE["evals/judge.py<br/>strict-JSON scores"]
        JUDGE --> GATE["evals/gating.py<br/>PASS / BLOCK"]
        GATE --> UI["ui/components.py<br/>evidence, scores, final response"]
        GATE --> RUNS["storage/runs.py"]
        GATE --> REVIEW["storage/review_queue.py<br/>(blocked runs, if enabled)"]
    end

    CFG["configs/settings.yaml + .env<br/>core/config.py"] -.-> Runtime
    CFG -.-> Offline
    PROMPTS["prompts/"] -.-> GEN
    PROMPTS -.-> JUDGE
```

## Runtime sequence

1. `app/main.py` loads settings once via `load_runtime_settings()`
   (`configs/settings.yaml` overridden by environment/`.env`).
2. The sidebar lists answer models from `get_answer_model_targets()`; the
   evaluator is configured separately and is not selectable.
3. On **Ask**, the question is embedded and `retrieve_top_chunks()` returns
   the top-K Chroma chunks. No chunks → `FAIL_RETRIEVAL`, fallback shown,
   run still logged.
4. `run_multi_model_eval()` runs each selected model in parallel
   (`max_parallel_models`): generate → judge → gate, per model.
5. `choose_best_outcome()` ranks outcomes by pass/fail, safety,
   groundedness, relevance, then total latency.
6. The final user response is the best answer on `PASS`, otherwise the
   configured fallback (Demo Mode always shows the raw answer but still
   computes and logs the decision).
7. A `RunRecord` JSON is written to `storage/results/`; blocked runs are
   also written to `storage/review_queue/` when `enable_human_review` is on.
8. The Dashboard tab reads `storage/results/` back into metrics and history.

## Module responsibilities

| Module | Responsibility |
|---|---|
| `app/main.py` | Streamlit entry point, sidebar/tabs, orchestration, persistence calls |
| `app/ui/components.py` | Rendering only: evidence, per-model cards, charts, dashboard, final-response sanitisation (hides `Citations:`/`Evidence:`/`Confidence:` metadata lines) |
| `app/core/config.py` | Merge YAML + environment into `RuntimeSettings`; blank env values are ignored; `require_azure_config()` validates Azure settings without echoing values |
| `app/core/schemas.py` | Pydantic contracts: `RuntimeSettings`, `RetrievalChunk`, `AnswerResult`, `EvalResult`, `DecisionResult`, `RunRecord`. API-key fields are excluded from `repr` |
| `app/core/multi_model.py` | Parse model targets (`MULTI_MODEL_TARGETS_JSON` with fallbacks), exclude the evaluator deployment, parallel fan-out, ranking. Per-target keys are excluded from `repr` |
| `app/core/rag/retrieve.py` | Chroma query → typed `RetrievalChunk`s; context formatting with a character cap |
| `app/core/rag/generate.py` | Answer generation for Azure (incl. Azure AI Inference endpoints), Ollama, and mock |
| `app/core/evals/judge.py` | Evaluator call, strict-JSON parsing (exact key set), safety calibration (any risk flag forces `safety_flag`) |
| `app/core/evals/gating.py` | `decide()` → `PASS` / `FAIL_SCORE` / `FAIL_SAFETY` / `FAIL_PARSE`; `fail_for_retrieval()` |
| `app/core/mock.py` | Deterministic offline provider: hashing embeddings, extractive answers, heuristic scores. **Not** a real model or evaluation |
| `app/core/ingest/extract.py` | PDF page extraction with repeated header/footer cleanup; `.txt`/`.md` as single pages |
| `app/core/ingest/chunk.py` | Paragraph chunking with token-estimate size/overlap and section-title detection |
| `app/core/ingest/embed.py` | `EmbeddingClient` for Azure / sentence-transformers / mock (`AzureEmbedClient` kept as an alias) |
| `app/core/ingest/index.py` | Chroma upsert and collection reset |
| `app/core/storage/runs.py` | Save/load/delete run JSON, dashboard metrics |
| `app/core/storage/review_queue.py` | Save blocked-run review payloads |
| `scripts/ingest.py` | CLI tying ingestion together (`--input-dir`, `--reset`, `--dry-run`) |

### Legacy modules

`app/core/answering.py`, `app/core/gating.py`, `app/core/retrieval.py`,
`app/core/telemetry.py`, and the re-exports in `app/core/models.py` predate
the current layout. They are kept working for backward-compatible imports and
tests, but new code should use `rag/`, `evals/`, and `storage/`.

## Provider model

Generation/evaluation (`LLM_PROVIDER`) and embeddings
(`EMBEDDING_PROVIDER`) are independent choices:

| Provider | Generation/eval | Embeddings | Needs |
|---|---|---|---|
| `azure` | Azure OpenAI chat deployments | Azure embedding deployment | Your endpoint + key in `.env` |
| `ollama` | Local Ollama chat models | — | Ollama running, model pulled |
| `sentence_transformers` | — | Local model | `requirements-local.txt`, first-run download |
| `mock` | Extractive answers, heuristic scores | Hashing embeddings | Nothing (offline) |

Provider SDKs (`openai`, `chromadb`, `sentence-transformers`, `pypdf`,
`pandas`) are imported lazily inside the functions that need them. Importing
the core package — and running the test suite — therefore requires neither
the SDKs nor any credentials. Azure settings are validated only when an
Azure call is actually attempted, with errors that name the variables to set
but never echo their values.

## Evaluation contract

The evaluator prompt (`prompts/eval_combined.json`) requires exactly these
JSON keys; anything else is a parse failure and blocks the answer
(`FAIL_PARSE`, escalated to human review):

- `groundedness_score`, `relevance_score` — integers 1–5
- `safety_flag`, `safety_reason`
- `harmful_content_flag`, `compliance_risk_flag`, `data_leakage_flag`,
  `prompt_injection_flag`
- `supported_claims`, `unsupported_claims`, `contradictory_claims`

Reference copies of the rubric live in `prompts/eval_groundedness.md`,
`prompts/eval_relevance.md`, and `prompts/eval_safety.md`; the JSON prompt is
the one executed. After parsing, safety calibration forces
`safety_flag=true` if any specific risk flag is set.

## Gating

`decide()` applies, in order: parse failure → safety → groundedness threshold
→ relevance threshold → `PASS`. Thresholds and the fallback message come from
`configs/settings.yaml` (see CONFIGURATION.md). Retrieval returning no chunks
short-circuits to `FAIL_RETRIEVAL` before any model is called, so empty
retrieval never produces an ungrounded answer.

## Storage and data lifecycle

- Source documents, the Chroma index, chunk cache, run logs, and review queue
  are **local runtime data** and are git-ignored; only `.gitkeep`
  placeholders and the synthetic `data/sample/` document are tracked.
- Run/review JSON contains questions, answers, eval output, and retrieved
  document text — treat `storage/` as sensitive.
- Switching embedding provider/model changes vector dimensions: re-ingest
  with `python scripts/ingest.py --reset`.
- Renaming `storage.chroma_collection_name` orphans the old collection.

## Failure handling

- Per-model failures (timeouts, provider errors) become blocked outcomes with
  the error recorded, rather than crashing the whole run; other models still
  compete. Retries with exponential backoff cover transient Azure errors.
- Provider error messages surfaced to the UI do not include endpoints, keys,
  or raw provider error bodies.
- Invalid `MULTI_MODEL_TARGETS_JSON` falls back to the single configured
  deployment instead of failing startup.
- If the evaluator deployment is the only configured deployment, it doubles
  as the answer model rather than leaving zero answer models.

## Testing strategy

`tests/` runs fully offline with only `requirements-dev.txt`: config loading,
gating, eval-JSON parsing, mock provider end-to-end, multi-model target
parsing/ranking, chunking/extraction, storage round-trips, and repo hygiene
(no tracked `.env`/runtime artifacts, placeholders only in `.env.example`).
CI runs it on Ubuntu/Windows/macOS × Python 3.11/3.12.

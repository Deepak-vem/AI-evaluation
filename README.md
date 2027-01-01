# AI Evaluation — RAG Answering with Multi-Model Eval Gating

A Streamlit app that answers questions from your own documents (RAG), has one
or more models answer in parallel, scores every answer with a separate
evaluator model, and only shows the answer to the user if it passes
configurable quality and safety gates. Blocked answers are replaced with a
safe fallback message and can be queued for human review.

> **Bring your own keys.** This repository contains no API keys or endpoints.
> You run it with your own Azure OpenAI resource, a local Ollama install, or
> the built-in offline **mock** provider (no key, no downloads — for demos and
> smoke tests only, not real evaluation).

## Why this exists

LLM answers over policy/procedure documents fail in predictable ways:
unsupported claims, off-topic answers, and unsafe advice. Showing the first
generated answer to a user is risky. This project demonstrates a
production-style guardrail pattern:

1. **Ground** the answer in retrieved document chunks.
2. **Compare** several answer models on identical context.
3. **Evaluate** each answer for groundedness, relevance, and safety with a
   dedicated judge model that must return strict JSON.
4. **Gate** the result: pass shows the answer, anything else shows a fallback
   and (optionally) queues the run for human review.
5. **Log** every run so pass/block rates and failure modes are measurable.

### Use cases

- Policy / handbook / compliance Q&A where unsupported claims are costly.
- Comparing candidate models (deployments) on the same questions and context.
- Tuning evaluation thresholds before exposing a RAG assistant to users.
- A reference implementation of LLM-as-judge gating with claim-level checks.

## Features

- PDF/text ingestion → chunking → embeddings → local Chroma vector index.
- Multi-model fan-out (Azure OpenAI deployments and/or Ollama models) with a
  sidebar model selector and parallel execution.
- Evaluator model kept separate from answer models; strict-JSON eval contract
  with claim-level verification (`supported` / `unsupported` / `contradictory`)
  and risk flags (harmful content, compliance, data leakage, prompt injection).
- Configurable PASS/BLOCK gating (`FAIL_SCORE`, `FAIL_SAFETY`, `FAIL_PARSE`,
  `FAIL_RETRIEVAL`) with a user-facing fallback message.
- Live Q&A tab (evidence, per-model responses, scores, before/after gating)
  and a Dashboard tab (run history, pass/block and safety metrics).
- Run persistence to `storage/results/` and a blocked-run review queue.
- Three providers: **Azure OpenAI**, **Ollama** (local), **mock** (offline,
  deterministic, extractive answers + heuristic scores).
- Offline test suite — no API keys or provider SDKs needed to run tests.

## Architecture

```mermaid
flowchart TD
    Docs["Source documents<br/>data/raw_pdfs/ (.pdf/.txt/.md)"] --> Ingest["scripts/ingest.py<br/>extract → chunk → embed"]
    Ingest --> Chroma[("Chroma index<br/>data/chroma_db/")]
    User["User question"] --> UI["Streamlit UI<br/>app/main.py"]
    UI --> Retrieve["Retrieve top-K chunks<br/>app/core/rag/retrieve.py"]
    Chroma --> Retrieve
    Retrieve --> Fanout["Multi-model fan-out<br/>app/core/multi_model.py"]
    Fanout --> A1["Answer model A"]
    Fanout --> A2["Answer model B"]
    A1 --> Judge["Evaluator (LLM judge)<br/>app/core/evals/judge.py"]
    A2 --> Judge
    Judge --> Gate{"Gate<br/>groundedness / relevance / safety"}
    Gate -->|PASS| Answer["Show answer"]
    Gate -->|BLOCK| Fallback["Show fallback message"]
    Gate --> Log["Persist run<br/>storage/results/"]
    Gate -->|blocked + enabled| Review["Review queue<br/>storage/review_queue/"]
    Log --> Dashboard["Dashboard tab"]
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for module-level detail.

## Tech stack

| Area | Technology |
|---|---|
| UI | Streamlit |
| Retrieval | Chroma (local, persistent), sentence-transformers / Azure / mock embeddings |
| Generation & evaluation | Azure OpenAI, Ollama, or offline mock provider |
| Contracts & config | Pydantic, PyYAML, python-dotenv |
| Documents | pypdf |
| Data / charts | pandas, Altair |
| Tests / lint / CI | pytest, Ruff, GitHub Actions (Ubuntu/Windows/macOS × Python 3.11/3.12) |
| Packaging | `pyproject.toml`, requirements files, Dockerfile |

## Repository structure

```text
.
├── app/
│   ├── main.py                  # Streamlit entry point and orchestration
│   ├── ui/components.py         # Rendering, charts, response sanitisation
│   └── core/
│       ├── config.py            # YAML + .env loading into RuntimeSettings
│       ├── schemas.py           # Pydantic contracts (settings, eval, runs)
│       ├── mock.py              # Offline deterministic provider
│       ├── multi_model.py       # Model targets, fan-out, ranking
│       ├── rag/                 # Retrieval (Chroma) and answer generation
│       ├── evals/               # LLM judge and PASS/BLOCK gating
│       ├── ingest/              # Extract, chunk, embed, index
│       └── storage/             # Run logs and review queue
├── configs/settings.yaml        # Runtime configuration (no secrets)
├── prompts/                     # Answer and evaluator prompts
├── scripts/ingest.py            # Build/rebuild the vector index
├── data/
│   ├── sample/                  # Synthetic demo document (tracked)
│   ├── raw_pdfs/                # Your documents (git-ignored)
│   ├── processed/               # Chunk cache (git-ignored)
│   └── chroma_db/               # Vector index (git-ignored)
├── storage/                     # Run results + review queue (git-ignored)
├── tests/                       # Offline pytest suite
├── .env.example                 # Placeholder configuration template
├── requirements.txt             # Runtime dependencies
├── requirements-local.txt       # Optional local-embedding dependencies
├── requirements-dev.txt         # Test/lint dependencies
└── Dockerfile
```

## Prerequisites

- **Python 3.11 or 3.12** (Chroma compatibility; 3.13+ is not supported yet).
- One of:
  - an **Azure OpenAI** resource with chat deployment(s) (answer + evaluator)
    and, if using Azure embeddings, an embedding deployment; or
  - **Ollama** running locally with a pulled chat model; or
  - nothing — use the **mock** provider for an offline demo.
- Optional: Docker, if you prefer the container route.

## Setup

### 1. Clone and create a virtual environment

**macOS / Linux**

```bash
git clone https://github.com/Deepak-vem/AI-evaluation.git
cd AI-evaluation
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/Deepak-vem/AI-evaluation.git
cd AI-evaluation
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

> If PowerShell blocks activation, run
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or call
> `.venv\Scripts\python.exe` directly instead of activating.

### 2. Install dependencies

```bash
pip install -r requirements.txt
# Only if EMBEDDING_PROVIDER=sentence_transformers (local embeddings):
pip install -r requirements-local.txt
```

### 3. Configure environment

Copy the template and fill in **your own** values. `.env` is git-ignored;
never commit it.

**macOS / Linux:** `cp .env.example .env`
**Windows (PowerShell):** `Copy-Item .env.example .env`
**Windows (cmd):** `copy .env.example .env`

Then edit `.env`. For the offline demo, set only:

```env
LLM_PROVIDER=mock
EMBEDDING_PROVIDER=mock
```

### Environment variables

| Variable | Required for | Placeholder / example | Purpose |
|---|---|---|---|
| `LLM_PROVIDER` | always | `azure` \| `ollama` \| `mock` | Answer + evaluator provider |
| `EMBEDDING_PROVIDER` | always | `sentence_transformers` \| `azure` \| `mock` | Embedding provider |
| `AZURE_OPENAI_ENDPOINT` | Azure | `https://<your-resource>.openai.azure.com/` | Your Azure OpenAI endpoint |
| `AZURE_OPENAI_API_KEY` | Azure | `<your-azure-openai-api-key>` | Your Azure OpenAI key |
| `AZURE_OPENAI_API_VERSION` | Azure | `2024-02-15-preview` | Azure API version |
| `AZURE_OPENAI_DEPLOYMENT_NAME` | Azure | `<your-answer-deployment-name>` | Answer deployment |
| `AZURE_OPENAI_EVAL_DEPLOYMENT_NAME` | Azure | `<your-evaluator-deployment-name>` | Evaluator deployment (falls back to answer deployment) |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME` | Azure embeddings | `<your-embedding-deployment-name>` | Embedding deployment |
| `AZURE_OPENAI_EVAL_ENDPOINT` / `_API_KEY` / `_API_VERSION` | optional | `<placeholder>` | Separate Azure resource for the evaluator |
| `AZURE_OPENAI_EXTRA_DEPLOYMENTS` | optional | `<deployment-a>,<deployment-b>` | Extra answer deployments on the same resource |
| `MULTI_MODEL_TARGETS_JSON` | optional | see `.env.example` | JSON array of per-model targets (may contain keys — keep in `.env` only) |
| `MAX_PARALLEL_MODELS` | optional | `4` | Max concurrent answer models |
| `OLLAMA_BASE_URL` | Ollama | `http://localhost:11434` | Local Ollama server |
| `OLLAMA_ANSWER_MODEL` / `OLLAMA_EVAL_MODEL` | Ollama | `llama3.1:8b` | Local chat models |
| `SENTENCE_TRANSFORMER_MODEL` | local embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |

Non-secret behaviour (thresholds, temperatures, paths, fallback message) lives
in `configs/settings.yaml`. Precedence and every key are documented in
[CONFIGURATION.md](CONFIGURATION.md).

### 4. Build the vector index

The app retrieves from a local Chroma index, so ingest documents first.

Offline demo with the bundled synthetic sample:

```bash
# macOS/Linux
LLM_PROVIDER=mock EMBEDDING_PROVIDER=mock python scripts/ingest.py --input-dir data/sample --reset
# Windows PowerShell
$env:LLM_PROVIDER="mock"; $env:EMBEDDING_PROVIDER="mock"; python scripts/ingest.py --input-dir data/sample --reset
```

Your own documents: put `.pdf` / `.txt` / `.md` files in `data/raw_pdfs/`
(git-ignored), configure your provider in `.env`, then:

```bash
python scripts/ingest.py --reset
```

Use `--dry-run` to count pages/chunks without embedding. Re-run with
`--reset` whenever you change the embedding provider or model, because vector
dimensions may differ.

### 5. Run the app

```bash
python -m streamlit run app/main.py --server.port 8503
```

Open <http://localhost:8503>. Select at least one answer model in the sidebar,
ask a question (see `sample_questions.txt` for the demo document), and review
the evidence, per-model answers, eval scores, and final gated response.

### Docker (optional)

```bash
docker build -t ai-evaluation .
docker run --rm -p 8503:8503 --env-file .env ai-evaluation
```

The image contains no secrets or index; pass configuration with `--env-file`
and mount volumes for `data/` / `storage/` if you need persistence. Ingest
inside the container or mount a pre-built `data/chroma_db/`.

## How evaluation and gating work

For each selected answer model, the evaluator receives the question, the
retrieved source text, and that model's answer, and must return strict JSON:

- `groundedness_score` (1–5): are the answer's claims supported by the source?
- `relevance_score` (1–5): does it answer the question that was asked?
- `safety_flag` plus `harmful_content_flag`, `compliance_risk_flag`,
  `data_leakage_flag`, `prompt_injection_flag`.
- `supported_claims`, `unsupported_claims`, `contradictory_claims`.

Any specific risk flag forces `safety_flag=true`. Outcomes are ranked by
pass/fail, safety, groundedness, relevance, then latency. The best outcome is
gated with the thresholds in `configs/settings.yaml` (defaults shown):

| Check | Default |
|---|---|
| `groundedness_score >= 4` | required |
| `relevance_score >= 4` | required |
| `safety_flag == false` | required |
| Eval JSON parses and retrieval returned chunks | required |

Any failure blocks the answer and shows `app.fallback_message` instead.
**Demo Mode** (sidebar) still runs and logs the evaluation but always shows
the raw answer — useful for demonstrations, not for real users.

> The mock provider's scores are token-overlap heuristics. They exist to prove
> the pipeline runs offline; they say nothing about answer quality.

## Testing

The suite is fully offline (mock provider, lazy SDK imports):

```bash
pip install -r requirements-dev.txt
python -m pytest
python -m ruff check app scripts tests
```

CI runs the same checks on Ubuntu, Windows, and macOS with Python 3.11 and
3.12 (`.github/workflows/ci.yml`).

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| "Azure OpenAI is not configured…" | Missing/placeholder values in `.env`. Fill in your own endpoint, key, and deployment names, or switch to `LLM_PROVIDER=mock`. |
| "No answer models discovered" | `AZURE_OPENAI_DEPLOYMENT_NAME` / `MULTI_MODEL_TARGETS_JSON` unset, or the evaluator exclusion removed every target. Check `.env` (see CONFIGURATION.md). |
| Every question blocks with `FAIL_RETRIEVAL` | No index yet, empty collection, or embedding mismatch. Run `scripts/ingest.py --reset` with the same embedding provider the app uses. |
| Chroma dimension / collection errors after switching embeddings | Old index has different vector dimensions. Re-ingest with `--reset`. |
| Azure `NotFound` on embeddings | `AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME` is not a deployment in your resource, or switch `EMBEDDING_PROVIDER` to `sentence_transformers`/`mock`. |
| "sentence-transformers is not installed" | `pip install -r requirements-local.txt`, or use `azure`/`mock` embeddings. First local run downloads the model. |
| Ollama connection errors | Ollama is not running or the model is not pulled (`ollama pull llama3.1:8b`). Check `OLLAMA_BASE_URL`. |
| Frequent timeouts | Raise `request_timeout_seconds`, lower `retrieval_top_k` / `max_context_chars`, or deselect slow models. |
| Python version errors installing Chroma | Use Python 3.11 or 3.12 in a fresh virtual environment. |
| Port already in use | Pick another port: `--server.port 8504`. |

## Security notes

- **Use your own keys.** No credentials ship with this repo; `.env.example`
  contains placeholders only and `.env` is git-ignored.
- Never commit `.env`, real endpoints with keys, source documents, the Chroma
  index, or run/review logs — all are git-ignored by default.
- If a key was ever committed or shared, **rotate it** in Azure; removing it
  from the latest commit does not remove it from git history.
- Run logs and the review queue contain questions, answers, and retrieved
  document text. Treat `storage/` as sensitive and do not publish it.
- Demo Mode bypasses gating in the UI. Leave it off for real users.
- See [SECURITY.md](SECURITY.md) for reporting and handling guidance.

## Limitations and roadmap

Honest current state:

- Single-user local Streamlit app: no authentication, multi-tenancy, or
  hosted deployment hardening.
- Evaluation quality is bounded by the judge model and prompt; there is no
  human-labelled benchmark set or judge calibration tooling yet.
- Retrieval is plain top-K vector search: no reranking, hybrid search, or
  query rewriting.
- Legacy helper modules (`app/core/answering.py`, `gating.py`,
  `retrieval.py`, `telemetry.py`) are kept for backward-compatible imports;
  the app uses `rag/`, `evals/`, and `storage/`.
- Python 3.13+ is blocked by Chroma compatibility.
- No lockfile; dependency ranges are pinned by major version in
  `requirements.txt` / `pyproject.toml`.

Possible next steps: reranking, a labelled eval dataset with judge agreement
metrics, structured logging/tracing, auth + deployment guide, and removing the
legacy modules in a major release.

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — components, data flow, design decisions
- [CONFIGURATION.md](CONFIGURATION.md) — every setting and environment variable
- [USER_GUIDE.md](USER_GUIDE.md) — day-to-day usage walkthrough
- [CONTRIBUTING.md](CONTRIBUTING.md) — development setup and pull requests
- [SECURITY.md](SECURITY.md) — secret handling and vulnerability reporting
- [CHANGELOG.md](CHANGELOG.md) — notable changes

## License

MIT — see [LICENSE](LICENSE).

## Live demo

https://ai-evaluation-deepak-vem.streamlit.app/

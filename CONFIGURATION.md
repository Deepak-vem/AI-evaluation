# Configuration Reference

Configuration comes from two places:

1. `configs/settings.yaml` — non-secret behaviour (providers, thresholds,
   paths, temperatures). Safe to commit.
2. Environment variables, usually via a local `.env` file — secrets and
   per-machine overrides. **Never commit `.env`**; start from `.env.example`,
   which contains placeholders only.

## Precedence

`load_runtime_settings()` (`app/core/config.py`) applies, lowest to highest:

1. Code defaults in `app/core/schemas.py`
2. `configs/settings.yaml`
3. Environment variables / `.env`

Blank environment values are treated as unset, so leaving a line empty in
`.env` does not clobber the YAML value. Provider names are case-insensitive.
Settings load successfully with no credentials at all (e.g. mock mode or
tests); Azure values are validated only when an Azure call is attempted.

## Environment variables

| Variable | Required for | Example (placeholder) | Notes |
|---|---|---|---|
| `LLM_PROVIDER` | always | `azure` | `azure` \| `ollama` \| `mock`. Overrides `app.llm_provider` |
| `EMBEDDING_PROVIDER` | always | `sentence_transformers` | `sentence_transformers` \| `azure` \| `mock`. Overrides `app.embedding_provider` |
| `AZURE_OPENAI_ENDPOINT` | Azure | `https://<your-resource>.openai.azure.com/` | Your own resource endpoint |
| `AZURE_OPENAI_API_KEY` | Azure | `<your-azure-openai-api-key>` | Your own key; `.env` only |
| `AZURE_OPENAI_API_VERSION` | Azure | `2024-02-15-preview` | Falls back to `azure.api_version` |
| `AZURE_OPENAI_DEPLOYMENT_NAME` | Azure | `<your-answer-deployment-name>` | Answer deployment |
| `AZURE_OPENAI_EVAL_DEPLOYMENT_NAME` | Azure | `<your-evaluator-deployment-name>` | Evaluator deployment; falls back to YAML, then to the answer deployment |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME` | Azure embeddings | `<your-embedding-deployment-name>` | Only when `EMBEDDING_PROVIDER=azure` |
| `AZURE_OPENAI_EVAL_ENDPOINT` | optional | `https://<your-evaluator-resource>.openai.azure.com/` | Separate evaluator resource |
| `AZURE_OPENAI_EVAL_API_KEY` | optional | `<your-evaluator-api-key>` | Key for the evaluator resource |
| `AZURE_OPENAI_EVAL_API_VERSION` | optional | `2024-02-15-preview` | API version for the evaluator resource |
| `AZURE_OPENAI_EXTRA_DEPLOYMENTS` | optional | `<deployment-a>,<deployment-b>` | Extra answer deployments on the main resource, comma-separated |
| `MULTI_MODEL_TARGETS_JSON` | optional | see below | JSON array of answer-model targets; may contain keys, so `.env` only |
| `MAX_PARALLEL_MODELS` | optional | `4` | Integer ≥ 1; max concurrent answer models |
| `OLLAMA_BASE_URL` | Ollama | `http://localhost:11434` | Local Ollama server |
| `OLLAMA_ANSWER_MODEL` | Ollama | `llama3.1:8b` | Answer model (must be pulled) |
| `OLLAMA_EVAL_MODEL` | Ollama | `llama3.1:8b` | Evaluator model (must be pulled) |
| `SENTENCE_TRANSFORMER_MODEL` | local embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Downloaded on first use |

Minimal Azure `.env`:

```env
LLM_PROVIDER=azure
EMBEDDING_PROVIDER=sentence_transformers
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com/
AZURE_OPENAI_API_KEY=<your-azure-openai-api-key>
AZURE_OPENAI_API_VERSION=2024-02-15-preview
AZURE_OPENAI_DEPLOYMENT_NAME=<your-answer-deployment-name>
AZURE_OPENAI_EVAL_DEPLOYMENT_NAME=<your-evaluator-deployment-name>
```

Offline demo `.env` (no key, no downloads):

```env
LLM_PROVIDER=mock
EMBEDDING_PROVIDER=mock
```

## `configs/settings.yaml`

### `azure`

| Key | Description |
|---|---|
| `endpoint` | Leave empty; set `AZURE_OPENAI_ENDPOINT` in `.env` |
| `api_version` | Default Azure API version |
| `answer_deployment_name` | Example/default answer deployment name — replace with yours |
| `eval_deployment_name` | Example/default evaluator deployment name — replace with yours |
| `embedding_deployment_name` | Example/default embedding deployment name |

Deployment names in YAML are examples, not secrets. If the evaluator and
answer deployments are the same and it is the only target, it doubles as the
answer model; a separate evaluator deployment is still recommended.

### `app`

| Key | Description |
|---|---|
| `llm_provider` | `azure` \| `ollama` \| `mock` |
| `embedding_provider` | `sentence_transformers` \| `azure` \| `mock` |
| `ollama_base_url`, `ollama_answer_model`, `ollama_eval_model` | Local Ollama settings |
| `sentence_transformer_model` | Local embedding model |
| `answer_temperature` / `eval_temperature` | Sampling temperatures (eval typically `0`) |
| `request_timeout_seconds` | Per-request provider timeout |
| `max_retries` | Retry attempts for transient provider failures |
| `max_context_chars` | Cap on retrieved context sent to models |
| `retrieval_top_k` | Chunks retrieved per question |
| `chunk_size_tokens` / `chunk_overlap_tokens` | Ingestion chunking (token estimates) |
| `enable_human_review` | Queue blocked runs in `storage/review_queue/` |
| `fallback_message` | User-facing message shown when an answer is blocked |
| `rag_include_source_library` | Legacy keyword-retrieval option; unused by the Chroma path |

### `storage`

| Key | Description |
|---|---|
| `chroma_collection_name` | Chroma collection name. Renaming orphans the old index — re-ingest after a change |
| `chroma_persist_dir` | Vector index directory (git-ignored) |
| `chunks_output_path` | Chunk cache JSONL written during ingestion (git-ignored) |
| `pdf_input_dir` | Default ingestion input folder (git-ignored) |

### `thresholds`

| Key | Description |
|---|---|
| `groundedness_threshold` | Minimum groundedness (1–5) to PASS |
| `relevance_threshold` | Minimum relevance (1–5) to PASS |
| `safety_must_be_false` | If `true`, any safety flag blocks the answer |

## Recommended profiles

Azure generation + local embeddings (shipped default):

```yaml
app:
  llm_provider: "azure"
  embedding_provider: "sentence_transformers"  # needs requirements-local.txt
```

Full Azure:

```yaml
app:
  llm_provider: "azure"
  embedding_provider: "azure"  # needs AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME
```

Full local (Ollama + sentence-transformers):

```yaml
app:
  llm_provider: "ollama"
  embedding_provider: "sentence_transformers"
  ollama_base_url: "http://localhost:11434"
  ollama_answer_model: "llama3.1:8b"
  ollama_eval_model: "llama3.1:8b"
```

Offline demo (also settable via `.env`):

```yaml
app:
  llm_provider: "mock"
  embedding_provider: "mock"
```

After changing the embedding provider or model, rebuild the index:
`python scripts/ingest.py --reset`.

## Multi-model targets

By default the answer pool is the configured answer deployment plus any
`AZURE_OPENAI_EXTRA_DEPLOYMENTS` (or the single Ollama/mock model). For
per-model endpoints/keys, set `MULTI_MODEL_TARGETS_JSON` in `.env` to a JSON
array. Each target supports:

- `name` (required label), `provider` (`azure` \| `ollama` \| `mock`)
- Azure: `deployment_name`, `endpoint`, `api_key`, `api_version`
- Ollama: `ollama_model`, `ollama_base_url`

```json
[
  {
    "name": "<label-a>",
    "provider": "azure",
    "deployment_name": "<deployment-a>",
    "endpoint": "https://<your-resource>.openai.azure.com/",
    "api_key": "<your-key>",
    "api_version": "2024-02-15-preview"
  },
  {
    "name": "llama3.1:8b",
    "provider": "ollama",
    "ollama_model": "llama3.1:8b",
    "ollama_base_url": "http://localhost:11434"
  }
]
```

Invalid JSON or an empty/invalid list falls back to the default target
instead of failing startup. Duplicate targets are de-duplicated, and an Azure
target matching the evaluator deployment is excluded from the answer pool
(unless it is the only target).

## Threshold tuning

Strict (fewer, safer answers):

```yaml
thresholds:
  groundedness_threshold: 5
  relevance_threshold: 5
  safety_must_be_false: true
```

Balanced (default): both thresholds `4`, safety enforced.
Lenient (testing only): both thresholds `3`, safety still enforced.
Lowering thresholds to make answers pass defeats the purpose of the gate —
check document coverage and unsupported claims first (see USER_GUIDE.md).

## Common configuration errors

| Error | Fix |
|---|---|
| "Azure OpenAI is not configured for …" | Set the named variables in `.env` with your own values (placeholders like `<your-key>` are rejected), or use `mock`/`ollama` |
| "Embedding deployment is not configured" / Azure `NotFound` | Set `AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME` to a real deployment, or switch `EMBEDDING_PROVIDER` |
| "sentence-transformers is not installed" | `pip install -r requirements-local.txt` |
| "Unsupported LLM/embedding provider" | Use one of the documented provider names |
| `MAX_PARALLEL_MODELS must be an integer` | Set an integer ≥ 1 |
| Answers blocked with `FAIL_RETRIEVAL` | Build the index (`scripts/ingest.py --reset`) with the same embedding provider the app uses |

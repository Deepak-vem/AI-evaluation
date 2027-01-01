# Contributing

Thanks for your interest in improving AI Evaluation.

## Development setup

Use Python 3.11 or 3.12.

```bash
git clone <your-fork-url> AI-evaluation
cd AI-evaluation
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt   # tests + lint (offline, lightweight)
pip install -r requirements.txt       # only if you run the Streamlit app
```

No API keys are needed for development: the test suite and the mock provider
run fully offline.

```bash
python -m pytest
python -m ruff check app scripts tests
LLM_PROVIDER=mock EMBEDDING_PROVIDER=mock \
  python scripts/ingest.py --input-dir data/sample --reset
LLM_PROVIDER=mock EMBEDDING_PROVIDER=mock \
  python -m streamlit run app/main.py --server.port 8503
```

(On Windows PowerShell, set `$env:LLM_PROVIDER="mock"` etc. instead of the
inline `VAR=value` prefix.)

## Ground rules

- **Never commit secrets or runtime data.** `.env`, real endpoints/keys,
  source documents, the Chroma index, and `storage/` logs are git-ignored —
  keep it that way. `.env.example` must contain placeholders only; a test
  enforces this.
- **Keep the core importable offline.** Provider SDKs (`openai`, `chromadb`,
  `sentence-transformers`, `pypdf`, `pandas`, `streamlit`) are imported
  lazily; importing `app.core.*` must not require them or any credentials.
- **Add tests** for behaviour changes. Tests must not call real providers —
  use the mock provider or fakes.
- **Update docs** (README / ARCHITECTURE / CONFIGURATION / USER_GUIDE) and
  `CHANGELOG.md` when behaviour or configuration changes.
- Prefer the canonical modules (`app/core/rag`, `app/core/evals`,
  `app/core/storage`) over the legacy helpers kept for compatibility.

## Pull requests

1. Fork and create a topic branch.
2. Make the change with tests; run `pytest` and `ruff` locally.
3. Describe what changed, why, and how you verified it. Note any
   configuration or migration impact (e.g. re-ingestion required).
4. CI must pass on Ubuntu/Windows/macOS × Python 3.11/3.12.

## Reporting bugs

Include your OS, Python version, provider configuration (**names only, never
key/endpoint values**), the exact command, and the error message. Redact
document text, questions, and run logs unless they are synthetic.

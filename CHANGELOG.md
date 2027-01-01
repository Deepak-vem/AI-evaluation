# Changelog

All notable changes to this project are documented here. The format is based
on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Offline **mock provider** (`LLM_PROVIDER=mock`, `EMBEDDING_PROVIDER=mock`):
  deterministic hashing embeddings, extractive answers, heuristic eval scores.
  The app, ingestion, and tests now run end-to-end with no API keys.
- `scripts/ingest.py` CLI (`--input-dir`, `--reset`, `--dry-run`) supporting
  `.pdf`, `.txt`, and `.md` sources, plus a synthetic sample document in
  `data/sample/` and matching `sample_questions.txt`.
- GitHub Actions CI: pytest + Ruff + compile check on
  Ubuntu/Windows/macOS × Python 3.11/3.12.
- `pyproject.toml`, `requirements-dev.txt`, `requirements-local.txt`,
  `Dockerfile`, `.editorconfig`, `LICENSE` (MIT), `CONTRIBUTING.md`,
  `SECURITY.md`, and this changelog.
- Expanded offline test suite: configuration, mock provider, multi-model
  parsing/ranking, ingestion, storage, gating, and repo hygiene.

### Changed

- Provider SDKs are imported lazily; core modules import without
  `openai`/`chromadb`/`streamlit`/etc. and without credentials. Azure
  settings are validated only when used, with value-free error messages.
- Settings load with no credentials; blank environment values no longer
  override YAML; API keys are hidden from `repr`/logs.
- `sentence-transformers` moved to optional `requirements-local.txt`;
  dependency ranges replace exact pins in `requirements.txt`.
- README, ARCHITECTURE, CONFIGURATION, and USER_GUIDE rewritten for clarity
  and accuracy (setup for Windows/macOS/Linux, gating, troubleshooting).

### Fixed

- When the evaluator deployment was the only configured deployment, it was
  excluded from the answer pool, leaving zero answer models. It now doubles
  as the answer model in that case.
- Provider error messages no longer include endpoint values or raw provider
  error bodies.
- Legacy telemetry helper referenced removed record fields; timestamps no
  longer use deprecated `datetime.utcnow()`.

### Removed

- `.env` and tracked runtime artifacts (Chroma index, processed chunks,
  source PDF, run results, review queue) removed from the repository and
  covered by `.gitignore`. **Note:** removal from the latest commit does not
  purge git history — any previously committed keys must be rotated.

## [0.1.0]

- Initial multi-model RAG evaluation app: Streamlit UI, Chroma retrieval,
  Azure/Ollama generation, LLM-judge evaluation, PASS/BLOCK gating,
  dashboard, and run/review persistence.

# Security Policy

## Secrets: bring your own keys

This repository ships **no API keys, endpoints, or credentials**.
`.env.example` contains placeholders only. To run the app you supply your own
Azure OpenAI resource (or use local Ollama / the offline mock provider).

- Keep real values only in your local `.env` (git-ignored) or your platform's
  secret manager. Never commit `.env`, and never paste keys into issues,
  pull requests, logs, or screenshots.
- `MULTI_MODEL_TARGETS_JSON` can contain per-model keys; it belongs in `.env`
  only, never in `configs/settings.yaml` or documentation.
- If a key is ever committed or shared, **rotate/revoke it immediately** in
  Azure. Deleting it from the latest commit does not remove it from git
  history, forks, or clones.
- Run logs (`storage/results/`) and the review queue
  (`storage/review_queue/`) contain questions, answers, and retrieved
  document text. Treat them as sensitive; they are git-ignored by default.
- Source documents (`data/raw_pdfs/`) and the vector index
  (`data/chroma_db/`) are likewise git-ignored. The bundled
  `data/sample/` document is synthetic.
- Demo Mode bypasses answer gating in the UI. Do not enable it for real
  users or sensitive documents.

## Supported versions

This is a small, single-maintainer project. Security fixes are applied to the
latest `main` only; there are no maintained release branches.

## Reporting a vulnerability

Please do **not** open a public issue containing secrets, document contents,
or exploit details. Instead, contact the maintainer privately (for example
via GitHub's private vulnerability reporting on this repository, if enabled)
with:

- a description of the issue and its impact,
- steps to reproduce using synthetic data and placeholder configuration,
- any suggested fix.

You should receive an acknowledgement; please allow reasonable time for a fix
before public disclosure.

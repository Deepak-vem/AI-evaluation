"""Guard rails: secrets and runtime artifacts must never be committed."""

import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_gitignore_covers_env_files_but_not_example():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore
    assert ".env.*" in gitignore
    assert "!.env.example" in gitignore


def test_env_example_contains_only_placeholders():
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        if any(token in name for token in ("API_KEY", "ENDPOINT")):
            assert "<" in value, f"{name} in .env.example must be a placeholder"


def test_no_env_or_runtime_artifacts_are_tracked():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        return  # Exported source tree without git metadata.
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    forbidden = [
        path
        for path in tracked
        if path == ".env"
        or re.match(r"data/(chroma_db|processed|raw_pdfs)/.+\.(bin|sqlite3|jsonl|pdf)$", path)
        or re.match(r"storage/(results|review_queue)/.+\.json$", path)
    ]
    assert forbidden == []

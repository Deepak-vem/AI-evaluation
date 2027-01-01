from __future__ import annotations

from collections import Counter
from pathlib import Path

from app.core.schemas import ExtractedPage


def _normalize_line(line: str) -> str:
    return " ".join(line.strip().split()).lower()


def _strip_repeated_page_artifacts(page_lines: list[list[str]]) -> list[list[str]]:
    first_lines = Counter()
    last_lines = Counter()

    for lines in page_lines:
        cleaned = [line for line in lines if line.strip()]
        if not cleaned:
            continue
        first_lines[_normalize_line(cleaned[0])] += 1
        last_lines[_normalize_line(cleaned[-1])] += 1

    common_first = {line for line, count in first_lines.items() if count >= 3}
    common_last = {line for line, count in last_lines.items() if count >= 3}

    output: list[list[str]] = []
    for lines in page_lines:
        cleaned = [line for line in lines if line.strip()]
        if cleaned and _normalize_line(cleaned[0]) in common_first:
            cleaned = cleaned[1:]
        if cleaned and _normalize_line(cleaned[-1]) in common_last:
            cleaned = cleaned[:-1]
        output.append(cleaned)
    return output


def extract_pdf_pages(pdf_path: Path) -> list[ExtractedPage]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "pypdf is not installed. Install dependencies from requirements.txt."
        ) from exc
    reader = PdfReader(str(pdf_path))

    raw_lines_per_page: list[list[str]] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        raw_lines_per_page.append(text.splitlines())

    cleaned_pages = _strip_repeated_page_artifacts(raw_lines_per_page)

    rows: list[ExtractedPage] = []
    for idx, lines in enumerate(cleaned_pages, start=1):
        page_text = "\n".join(lines).strip()
        if not page_text:
            continue
        rows.append(
            ExtractedPage(
                doc_name=pdf_path.name,
                page_number=idx,
                page_text=page_text,
            )
        )
    return rows


def extract_from_folder(input_dir: str) -> list[ExtractedPage]:
    folder = Path(input_dir)
    if not folder.exists() or not folder.is_dir():
        return []

    pages: list[ExtractedPage] = []
    for file_path in sorted(folder.iterdir()):
        if file_path.is_file():
            pages.extend(extract_from_path(file_path))
    return pages


def extract_text_file(path: Path) -> list[ExtractedPage]:
    """Read a .txt/.md file as a single page (handy for samples and tests)."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    return [ExtractedPage(doc_name=path.name, page_number=1, page_text=text)]


def extract_from_path(path: Path) -> list[ExtractedPage]:
    if path.suffix.lower() == ".pdf":
        return extract_pdf_pages(path)
    if path.suffix.lower() in {".txt", ".md"}:
        return extract_text_file(path)
    return []

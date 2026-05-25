from __future__ import annotations

import re
from pathlib import Path
from typing import Any


SUPPORTED_TEXT_SUFFIXES = {".txt", ".md", ".csv", ".json"}
SUPPORTED_BINARY_SUFFIXES = {".pdf", ".docx"}
SUPPORTED_SUFFIXES = SUPPORTED_TEXT_SUFFIXES | SUPPORTED_BINARY_SUFFIXES


def safe_filename(filename: str) -> str:
    name = Path(filename).name.strip()
    stem = Path(name).stem or "document"
    suffix = Path(name).suffix.lower()
    clean_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._-") or "document"
    if suffix not in SUPPORTED_SUFFIXES:
        suffix = ".txt"
    return f"{clean_stem[:80]}{suffix}"


def save_uploaded_document(filename: str, content: bytes, documents_path: Path) -> dict[str, Any]:
    try:
        documents_path.mkdir(parents=True, exist_ok=True)
        stored_name = _dedupe_name(documents_path, safe_filename(filename))
        stored_path = documents_path / stored_name
        stored_path.write_bytes(content)

        extracted_text = extract_text(stored_path)
        index_path: Path | None = None
        if extracted_text and stored_path.suffix.lower() not in {".txt", ".md"}:
            index_path = documents_path / f"{stored_path.stem}.extracted.txt"
            index_path.write_text(extracted_text, encoding="utf-8")
            print(f"DEBUG: Extracted {len(extracted_text)} chars from {filename}")

        return {
            "filename": stored_path.name,
            "indexed_filename": index_path.name if index_path else stored_path.name,
            "path": str(stored_path),
            "indexed_path": str(index_path) if index_path else str(stored_path),
            "indexed": bool(extracted_text or stored_path.suffix.lower() in {".txt", ".md"}),
            "success": True
        }
    except Exception as e:
        print(f"Error saving document {filename}: {e}")
        return {
            "filename": filename,
            "error": str(e),
            "success": False
        }


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in SUPPORTED_TEXT_SUFFIXES:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        return _extract_pdf(path)
    if suffix == ".docx":
        return _extract_docx(path)
    return ""


def _extract_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        return ""

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(page for page in pages if page.strip())


def _extract_docx(path: Path) -> str:
    try:
        from docx import Document
    except ImportError:
        return ""

    document = Document(str(path))
    return "\n".join(paragraph.text for paragraph in document.paragraphs if paragraph.text.strip())


def _dedupe_name(directory: Path, filename: str) -> str:
    candidate = Path(filename)
    counter = 1
    while (directory / candidate.name).exists():
        candidate = Path(f"{Path(filename).stem}_{counter}{Path(filename).suffix}")
        counter += 1
    return candidate.name

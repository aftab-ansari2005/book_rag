"""PDF inspection and book registration (Milestone 1, Steps 4.1–4.2)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pymupdf

from src.config import settings
from src.db import CorpusDB


@dataclass
class InspectionResult:
    """Summary of a PDF file's text layer and metadata."""

    file_path: Path
    sha256: str
    n_pages: int
    is_scanned: bool
    sampled_pages: int
    low_text_pages: int


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def detect_is_scanned(
    pdf_path: Path, sample: int = 15, min_chars: int = 200
) -> InspectionResult:
    """Inspect a PDF and determine whether it is scanned (lacks a usable text layer)."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    sha256 = compute_sha256(path)
    with pymupdf.open(path) as doc:
        n_pages = len(doc)
        if n_pages == 0:
            raise ValueError(f"PDF has 0 pages: {path}")
        step = max(1, n_pages // sample)
        indices = list(range(0, n_pages, step))[:sample]
        low = sum(1 for i in indices if len(doc[i].get_text().strip()) < min_chars)
        is_scanned = (low / max(1, len(indices))) > 0.5

    return InspectionResult(
        file_path=path,
        sha256=sha256,
        n_pages=n_pages,
        is_scanned=is_scanned,
        sampled_pages=len(indices),
        low_text_pages=low,
    )


def register_book(
    book_id: str,
    pdf_path: Path,
    title: str,
    author: str = "",
    edition: str = "",
    db: Optional[CorpusDB] = None,
) -> InspectionResult:
    """Validate book_id against ALLOWED_BOOKS, inspect PDF, and save to SQLite."""
    if book_id not in settings.allowed_books:
        raise ValueError(
            f"book_id '{book_id}' is not in ALLOWED_BOOKS {sorted(settings.allowed_books)}"
        )

    info = detect_is_scanned(pdf_path)
    own_db = db is None
    target_db = db or CorpusDB()
    try:
        target_db.init_schema()
        target_db.upsert_book(
            book_id=book_id,
            title=title,
            author=author,
            edition=edition,
            file_path=str(info.file_path.resolve()),
            sha256=info.sha256,
            n_pages=info.n_pages,
            is_scanned=info.is_scanned,
        )
    finally:
        if own_db:
            target_db.close()

    return info

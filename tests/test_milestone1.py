"""Unit tests for Milestone 1 (corpus registration, extraction, segmentation, SQLite)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from src.db import CorpusDB
from src.ingest.extract_text import extract_book_pages
from src.ingest.inspect_pdf import detect_is_scanned, register_book
from src.ingest.sentences import build_book_sentences


def _make_sample_pdf(path: Path) -> Path:
    """Create a synthetic 4-page digital PDF covering headers, hyphenation, and page-break splits."""
    doc = pymupdf.open()

    pages_content = [
        {
            "header": "Operating Systems Principles",
            "footer": "101",
            "heading": "4.1 Deadlock",
            "body": (
                "A deadlock is a situation in which processes are blocked forever.\n"
                "Resource allocation graphs help visualize informa-\ntion about\n"
                "waiting states. Each resource type has a finite number of\n"
                "instances that may be"
            ),
        },
        {
            "header": "Operating Systems Principles",
            "footer": "102",
            "heading": None,
            "body": (
                "requested by competing threads at runtime.\n"
                "Mutual exclusion is the first necessary condition for deadlock\n"
                "to occur. At least one resource must be held in a non-shareable\n"
                "mode so that only one process at a time can use the resource."
            ),
        },
        {
            "header": "Operating Systems Principles",
            "footer": "103",
            "heading": "4.2 Prevention",
            "body": (
                "Deadlock prevention invalidates at least one of the four\n"
                "necessary conditions. By ensuring that at least one of these\n"
                "conditions cannot hold, the operating system guarantees that a\n"
                "circular wait cycle will never form among active processes."
            ),
        },
        {
            "header": "Operating Systems Principles",
            "footer": "104",
            "heading": None,
            "body": (
                "Hold and wait can be prevented by requesting all required\n"
                "resources upfront. Whenever a process requests a resource, it\n"
                "must not already be holding any other allocated resources, or\n"
                "it must release all currently held resources first."
            ),
        },
    ]

    for item in pages_content:
        page = doc.new_page(width=595, height=842)
        # Top running header (inside top 10% margin: y < 84)
        page.insert_text((72, 40), item["header"], fontsize=9)
        y = 130
        if item["heading"]:
            page.insert_text((72, y), item["heading"], fontsize=16)
            y += 35
        for idx, line in enumerate(item["body"].splitlines()):
            page.insert_text((72, y + idx * 16), line, fontsize=11)
        # Bottom printed page number (inside bottom 8% margin: y > 774)
        page.insert_text((290, 810), item["footer"], fontsize=9)

    doc.save(path)
    doc.close()
    return path


def test_disallowed_book_id_rejected(tmp_path: Path) -> None:
    pdf = _make_sample_pdf(tmp_path / "book.pdf")
    db = CorpusDB(tmp_path / "test.sqlite")
    with pytest.raises(ValueError, match="ALLOWED_BOOKS"):
        register_book("B9", pdf, title="Rogue Book", db=db)
    db.close()


def test_digital_pdf_ingestion_roundtrip(tmp_path: Path) -> None:
    pdf = _make_sample_pdf(tmp_path / "os_book.pdf")
    db = CorpusDB(tmp_path / "test.sqlite")

    info = register_book("B1", pdf, title="OS Book", author="Silberschatz", db=db)
    assert info.n_pages == 4
    assert info.is_scanned is False

    pages = extract_book_pages(pdf)
    assert len(pages) == 4
    assert pages[0].page_printed == "101"
    assert pages[1].page_printed == "102"
    # Running header should be stripped from extracted page text
    assert "Operating Systems Principles" not in pages[0].raw_text
    # Hyphenated word should be rejoined
    assert "information" in pages[0].raw_text

    page_rows, sent_rows = build_book_sentences("B1", pages)
    db.replace_book_pages_and_sentences("B1", page_rows, sent_rows)

    stored = db.fetch_sentences([r["sid"] for r in sent_rows])
    assert len(stored) == len(sent_rows)

    # Verify cross-page sentence merge happened on page 1 -> page 2
    spanning = [r for r in stored if r["spans_pages"] == 1]
    assert len(spanning) == 1
    assert "may be requested by competing threads" in spanning[0]["text_raw"]

    # Verify doubly-linked prev_sid / next_sid chain
    assert stored[0]["prev_sid"] is None
    assert stored[-1]["next_sid"] is None
    for idx in range(len(stored) - 1):
        assert stored[idx]["next_sid"] == stored[idx + 1]["sid"]
        assert stored[idx + 1]["prev_sid"] == stored[idx]["sid"]

    # Verify every non-spanning sentence is a literal substring of its stored page text
    for r in stored:
        if not r["spans_pages"]:
            page_txt = db.get_page_text("B1", r["page_phys"])
            assert r["text_raw"] in page_txt

    db.close()


def test_scanned_pdf_detection(tmp_path: Path) -> None:
    pdf = tmp_path / "blank_scan.pdf"
    doc = pymupdf.open()
    for _ in range(3):
        doc.new_page()
    doc.save(pdf)
    doc.close()

    info = detect_is_scanned(pdf)
    assert info.is_scanned is True

"""Automatic substring/verbatim verifier (Step 10.2)."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from loguru import logger

from src.config import settings
from src.db import CorpusDB


def squash(s: str) -> str:
    """Collapse whitespace runs for resilient exact-substring comparison."""
    return re.sub(r"\s+", " ", s).strip()


def verify_line(line_text: str, page_raw_text: str) -> bool:
    """Return True iff `line_text` is an exact substring of `page_raw_text`."""
    needle = squash(line_text)
    if not needle:
        return False
    return needle in squash(page_raw_text)


def verify_all(lines: List[Dict[str, Any]], db: CorpusDB) -> List[Dict[str, Any]]:
    """Re-verify every assembled line against original stored page text and book allow-list."""
    verified: List[Dict[str, Any]] = []
    for ln in lines:
        if ln.get("book_id") not in settings.allowed_books:
            logger.error("CLOSED CORPUS FAIL {}", ln.get("sid"))
            continue
        page = db.get_page_text(ln["book_id"], ln["page_physical"])
        nxt = db.get_page_text(ln["book_id"], ln["page_physical"] + 1)
        if verify_line(ln["text"], page) or verify_line(ln["text"], page + " " + nxt):
            verified.append(ln)
        else:
            logger.error("VERBATIM FAIL {}", ln.get("sid"))
    return verified

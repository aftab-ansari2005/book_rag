"""Verbatim answer assembly and plain-code rendering (Step 10.1)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from src.config import settings
from src.db import CorpusDB

NOT_FOUND_MESSAGE = "Not found in the designated books."


def assemble_lines(selected_sids: Sequence[str], db: CorpusDB) -> List[Dict[str, Any]]:
    """Look up selected sentence IDs in SQLite and copy exact stored verbatim text."""
    if not selected_sids:
        return []
    rows = db.fetch_sentences(selected_sids)
    lines: List[Dict[str, Any]] = []
    for r in rows:
        if r["book_id"] not in settings.allowed_books:
            continue
        lines.append(
            {
                "text": r["text_raw"],  # EXACT stored verbatim text
                "book": r["book_title"],
                "book_id": r["book_id"],
                "page_physical": r["page_phys"],
                "page_printed": r["page_printed"],
                "section": r["section"],
                "sid": r["sid"],
                "spans_pages": bool(r.get("spans_pages", 0)),
            }
        )
    return lines


def format_verbatim_markdown(
    question: str,
    lines: List[Dict[str, Any]],
    diagrams: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Render verbatim answer lines and citations using a fixed code template."""
    out: List[str] = [f"Q. {question}", ""]
    if not lines:
        out.append(NOT_FOUND_MESSAGE)
        return "\n".join(out)

    out.append("Answer (verbatim from the designated books):")
    for ln in lines:
        page_str = (
            f"p. {ln['page_printed']} (PDF p. {ln['page_physical']})"
            if ln.get("page_printed")
            else f"p. {ln['page_physical']}"
        )
        out.append(f' "{ln["text"]}"   — [{ln["book"]}, {page_str}] ({ln["sid"]})')

    if diagrams:
        out.append("")
        for d in diagrams:
            label = f" ({d['fig_label']})" if d.get("fig_label") else ""
            pstr = d.get("page_printed") or d.get("page_physical")
            out.append(f"Diagram: {d['book']}, p. {pstr}{label} -> {d.get('image_path', '')}")
    return "\n".join(out)

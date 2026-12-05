"""Sentence segmentation with stable IDs, offsets, and cross-page merging (Step 4.5)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pysbd

from src.ingest.extract_text import ExtractedPage, normalize_search_text

_SEGMENTER = pysbd.Segmenter(language="en", clean=False, char_span=True)
_TERMINAL_PUNCT = (".", "?", "!", ":")


def split_sentences(text: str) -> List[Tuple[str, int, int]]:
    """Split text into (sentence, start, end) tuples using pysbd."""
    if not text.strip():
        return []
    out: List[Tuple[str, int, int]] = []
    for span in _SEGMENTER.segment(text):
        raw = span.sent
        stripped = raw.strip()
        if not stripped:
            continue
        lead_ws = len(raw) - len(raw.lstrip())
        trail_ws = len(raw) - len(raw.rstrip())
        start = span.start + lead_ws
        end = span.end - trail_ws
        out.append((stripped, start, end))
    return out


def _starts_lowercase(text: str) -> bool:
    for ch in text:
        if ch.isalpha():
            return ch.islower()
    return False


def build_book_sentences(
    book_id: str, pages: List[ExtractedPage]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Convert extracted pages into SQLite-ready page and sentence records.

    Implements:
    - Stable IDs (`{book_id}:p{page_phys}:s{sent_no:02d}`)
    - Character offsets within page `raw_text`
    - Cross-page sentence merge (`spans_pages=1`) when page n doesn't end with
      terminal punctuation and page n+1 starts lowercase
    - Doubly-linked `prev_sid` / `next_sid` pointers across the book
    """
    page_rows: List[Dict[str, Any]] = []
    # Intermediate records before cross-page merge & prev/next linking
    per_page_units: List[List[Dict[str, Any]]] = []

    for page in pages:
        page_rows.append(
            {
                "book_id": book_id,
                "page_phys": page.page_phys,
                "page_printed": page.page_printed,
                "raw_text": page.raw_text,
                "norm_text": page.norm_text,
            }
        )

        units: List[Dict[str, Any]] = []
        cursor = 0
        for blk in page.blocks:
            blk_pos = page.raw_text.find(blk.text_raw, cursor)
            if blk_pos == -1:
                blk_pos = cursor

            # Tables and headings are kept as atomic units (not sentence-split)
            if blk.block_type in ("table", "heading"):
                units.append(
                    {
                        "book_id": book_id,
                        "page_phys": page.page_phys,
                        "page_printed": page.page_printed,
                        "text_raw": blk.text_raw,
                        "text_norm": blk.text_norm,
                        "section": blk.section,
                        "block_type": blk.block_type,
                        "char_start": blk_pos,
                        "char_end": blk_pos + len(blk.text_raw),
                        "spans_pages": 0,
                        "dehyphenated": int(blk.dehyphenated),
                    }
                )
            else:
                for sent_txt, s_start, s_end in split_sentences(blk.text_raw):
                    units.append(
                        {
                            "book_id": book_id,
                            "page_phys": page.page_phys,
                            "page_printed": page.page_printed,
                            "text_raw": sent_txt,
                            "text_norm": normalize_search_text(sent_txt),
                            "section": blk.section,
                            "block_type": blk.block_type,
                            "char_start": blk_pos + s_start,
                            "char_end": blk_pos + s_end,
                            "spans_pages": 0,
                            "dehyphenated": int(blk.dehyphenated),
                        }
                    )
            cursor = blk_pos + len(blk.text_raw) + 1

        per_page_units.append(units)

    # Merge sentences crossing page breaks (§4.5 edge case)
    for i in range(len(per_page_units) - 1):
        curr_units = per_page_units[i]
        next_units = per_page_units[i + 1]
        if not curr_units or not next_units:
            continue
        last_u = curr_units[-1]
        first_u = next_units[0]
        if (
            last_u["block_type"] == "body"
            and first_u["block_type"] == "body"
            and not last_u["text_raw"].rstrip().endswith(_TERMINAL_PUNCT)
            and _starts_lowercase(first_u["text_raw"])
        ):
            merged_raw = f"{last_u['text_raw'].rstrip()} {first_u['text_raw'].lstrip()}"
            last_u["text_raw"] = merged_raw
            last_u["text_norm"] = normalize_search_text(merged_raw)
            last_u["spans_pages"] = 1
            last_u["dehyphenated"] = int(bool(last_u["dehyphenated"] or first_u["dehyphenated"]))
            next_units.pop(0)

    # Assign final sent_no, sid, and prev_sid / next_sid links
    sentence_rows: List[Dict[str, Any]] = []
    for units in per_page_units:
        for sent_no, u in enumerate(units, start=1):
            u["sent_no"] = sent_no
            u["sid"] = f"{book_id}:p{u['page_phys']}:s{sent_no:02d}"
            u["prev_sid"] = None
            u["next_sid"] = None
            sentence_rows.append(u)

    for idx, row in enumerate(sentence_rows):
        if idx > 0:
            row["prev_sid"] = sentence_rows[idx - 1]["sid"]
        if idx < len(sentence_rows) - 1:
            row["next_sid"] = sentence_rows[idx + 1]["sid"]

    return page_rows, sentence_rows

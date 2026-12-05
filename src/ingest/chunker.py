"""Section-aware sliding-window passage chunking over stored sentences (Step 4.6)."""

from __future__ import annotations

import json
from typing import Any, Dict, List

DEFAULT_MAX_WORDS = 180
DEFAULT_MIN_SENTS = 3
DEFAULT_MAX_SENTS = 6
DEFAULT_STRIDE = 2


def chunk_book_sentences(
    book_id: str,
    sentences: List[Dict[str, Any]],
    min_sents: int = DEFAULT_MIN_SENTS,
    max_sents: int = DEFAULT_MAX_SENTS,
    max_words: int = DEFAULT_MAX_WORDS,
    stride: int = DEFAULT_STRIDE,
) -> List[Dict[str, Any]]:
    """Build overlapping passage chunks from consecutive sentences within the same section.

    Rules from implementation.md §4.6:
    - 3–6 consecutive sentences (~120–220 tokens), sliding window stride 2.
    - Never cross a chapter/heading boundary (split runs when `section` changes
      or a `heading` block is encountered).
    - Exclude `footnote` blocks from retrieval chunks.
    - Each chunk stores `sentence_ids` as a JSON list so retrieval maps back to exact SIDs.
    """
    # Group contiguous sentences by section (splitting on headings/footnotes)
    runs: List[List[Dict[str, Any]]] = []
    current_run: List[Dict[str, Any]] = []
    current_section: str | None = None

    for s in sentences:
        btype = s.get("block_type", "body")
        if btype == "footnote":
            continue
        if btype == "heading":
            if current_run:
                runs.append(current_run)
                current_run = []
            current_section = s.get("text_raw", "") or s.get("section", "")
            continue

        sec = s.get("section", "") or ""
        if current_section is not None and sec != current_section and current_run:
            runs.append(current_run)
            current_run = []
        current_section = sec
        current_run.append(s)

    if current_run:
        runs.append(current_run)

    chunks: List[Dict[str, Any]] = []
    chunk_counter = 0

    for run in runs:
        n = len(run)
        if n == 0:
            continue
        i = 0
        while i < n:
            window: List[Dict[str, Any]] = []
            word_count = 0
            j = i
            while j < n and len(window) < max_sents:
                sent = run[j]
                w = len((sent.get("text_norm") or "").split())
                if len(window) >= min_sents and (word_count + w) > max_words:
                    break
                window.append(sent)
                word_count += w
                j += 1

            if not window:
                break

            chunk_counter += 1
            sec = window[0].get("section", "") or ""
            body_text = " ".join(w["text_norm"] for w in window if w.get("text_norm"))
            chunk_text = f"{sec}. {body_text}".strip() if sec else body_text

            chunks.append(
                {
                    "cid": f"{book_id}:c{chunk_counter:05d}",
                    "book_id": book_id,
                    "page_start": window[0]["page_phys"],
                    "page_end": window[-1]["page_phys"],
                    "section": sec,
                    "text_norm": chunk_text,
                    "sentence_ids": json.dumps([w["sid"] for w in window]),
                }
            )

            if j >= n:
                break
            i += max(1, min(stride, len(window)))

    return chunks

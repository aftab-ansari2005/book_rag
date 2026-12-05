"""Layout-aware text extraction, cleaning, and page-label resolution (Steps 4.3–4.4)."""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import ftfy
import pymupdf

LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}

PAGE_NUM_RE = re.compile(r"^\s*(?:[-–—]\s*)?(\d{1,4})(?:\s*[-–—])?\s*$")
DEHYPHEN_RE = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")
MULTI_SPACE_RE = re.compile(r"[ \t]+")


@dataclass
class ExtractedBlock:
    """A single cleaned text unit extracted from a page."""

    page_phys: int
    page_printed: Optional[str]
    bbox: Tuple[float, float, float, float]
    block_type: str  # body | heading | list | table | footnote
    section: str
    text_raw: str
    text_norm: str
    dehyphenated: bool = False


@dataclass
class ExtractedPage:
    """All extracted blocks and raw/normalized full-page text for one physical page."""

    page_phys: int
    page_printed: Optional[str]
    raw_text: str
    norm_text: str
    blocks: List[ExtractedBlock] = field(default_factory=list)


def replace_ligatures(text: str) -> str:
    """Replace common typographic ligatures while preserving original wording."""
    for lig, rep in LIGATURES.items():
        text = text.replace(lig, rep)
    return text


def normalize_search_text(text: str) -> str:
    """Produce normalized text for search, matching, and embedding only."""
    fixed = ftfy.fix_text(replace_ligatures(text))
    fixed = unicodedata.normalize("NFKC", fixed)
    fixed = re.sub(r"\s+", " ", fixed).strip()
    return fixed


def clean_display_text(text: str) -> Tuple[str, bool]:
    """Clean line-wrap artifacts without altering the book's wording."""
    text = replace_ligatures(text)
    text, n_subs = DEHYPHEN_RE.subn(r"\1\2", text)
    # Collapse single line wraps inside a block into spaces, keep intentional paragraphs
    lines = [MULTI_SPACE_RE.sub(" ", ln).strip() for ln in text.splitlines()]
    joined = " ".join(ln for ln in lines if ln)
    return joined.strip(), n_subs > 0


def _margin_key(text: str) -> str:
    """Normalize margin text (strip digits) to detect running headers/footers."""
    s = normalize_search_text(text).lower()
    s = re.sub(r"\d+", "#", s)
    return s


def _sort_blocks_reading_order(
    blocks: List[Dict[str, Any]], page_width: float
) -> List[Dict[str, Any]]:
    """Sort blocks in reading order, handling single- and two-column layouts."""
    if not blocks:
        return []
    mid = page_width * 0.5
    narrow_left = sum(1 for b in blocks if b["bbox"][2] < mid + 15)
    narrow_right = sum(1 for b in blocks if b["bbox"][0] > mid - 15)
    two_col = narrow_left >= 2 and narrow_right >= 2
    if two_col:
        return sorted(blocks, key=lambda b: (0 if b["bbox"][0] < mid - 15 else 1, b["bbox"][1]))
    return sorted(blocks, key=lambda b: (round(b["bbox"][1], 1), b["bbox"][0]))


def _extract_raw_page_blocks(page: pymupdf.Page) -> List[Dict[str, Any]]:
    """Extract raw text blocks with font metadata from a single PyMuPDF page."""
    d = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
    raw_blocks: List[Dict[str, Any]] = []
    for b in d.get("blocks", []):
        if b.get("type") != 0:
            continue
        line_texts: List[str] = []
        sizes: List[float] = []
        bold_chars = 0
        total_chars = 0
        for line in b.get("lines", []):
            spans = line.get("spans", [])
            line_str = "".join(span.get("text", "") for span in spans)
            if line_str.strip():
                line_texts.append(line_str)
            for span in spans:
                txt = span.get("text", "").strip()
                if not txt:
                    continue
                n = len(txt)
                total_chars += n
                sizes.append(float(span.get("size", 10.0)))
                flags = int(span.get("flags", 0))
                font_name = str(span.get("font", "")).lower()
                if (flags & 16) or ("bold" in font_name):
                    bold_chars += n

        text = "\n".join(line_texts).strip()
        if not text:
            continue
        avg_size = statistics.mean(sizes) if sizes else 10.0
        is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.7
        raw_blocks.append(
            {
                "bbox": tuple(float(v) for v in b["bbox"]),
                "text": text,
                "font_size": avg_size,
                "is_bold": is_bold,
            }
        )
    return _sort_blocks_reading_order(raw_blocks, page.rect.width)


def _detect_printed_page_number(
    page: pymupdf.Page, blocks: List[Dict[str, Any]]
) -> Optional[str]:
    """Use PDF page label if present, else check top/bottom 8% margin blocks."""
    label = (page.get_label() or "").strip()
    if label:
        return label
    h = page.rect.height
    for b in blocks:
        y0, y1 = b["bbox"][1], b["bbox"][3]
        if y1 <= h * 0.08 or y0 >= h * 0.92:
            m = PAGE_NUM_RE.match(b["text"])
            if m:
                return m.group(1)
    return None


def _extract_tables(page: pymupdf.Page) -> Tuple[List[Tuple[float, float, float, float]], List[str]]:
    """Extract tables via PyMuPDF find_tables(), returning bounding boxes and row strings."""
    table_bboxes: List[Tuple[float, float, float, float]] = []
    row_texts: List[str] = []
    try:
        finder = page.find_tables()
    except Exception:
        return table_bboxes, row_texts

    for tab in getattr(finder, "tables", []):
        table_bboxes.append(tuple(float(v) for v in tab.bbox))
        for row in tab.extract():
            cells = [MULTI_SPACE_RE.sub(" ", (c or "")).strip() for c in row]
            line = " | ".join(c for c in cells if c)
            if line:
                row_texts.append(line)
    return table_bboxes, row_texts


def _boxes_overlap(
    a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]
) -> bool:
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def extract_book_pages(
    pdf_path: Path, detect_tables: bool = False
) -> List[ExtractedPage]:
    """Extract cleaned, layout-ordered pages and typed blocks from an entire PDF."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    with pymupdf.open(path) as doc:
        n_pages = len(doc)
        per_page_raw: List[Tuple[int, float, Optional[str], List[Dict[str, Any]]]] = []
        margin_counts: Counter[str] = Counter()
        all_font_sizes: List[float] = []

        # Pass 1: collect blocks, font sizes, and margin text frequencies across the book
        for page in doc:
            phys = page.number + 1
            h = page.rect.height
            blocks = _extract_raw_page_blocks(page)
            printed = _detect_printed_page_number(page, blocks)
            per_page_raw.append((phys, h, printed, blocks))

            seen_on_page = set()
            for b in blocks:
                all_font_sizes.append(b["font_size"])
                y0, y1 = b["bbox"][1], b["bbox"][3]
                if y1 <= h * 0.10 or y0 >= h * 0.90:
                    key = _margin_key(b["text"])
                    if key and key not in seen_on_page:
                        seen_on_page.add(key)
                        margin_counts[key] += 1

        body_median_size = statistics.median(all_font_sizes) if all_font_sizes else 10.0
        header_footer_threshold = max(3, int(n_pages * 0.30))
        repeating_margins = {
            k for k, cnt in margin_counts.items() if cnt >= header_footer_threshold
        }

        # Pass 2: classify blocks, track section path, extract tables, build ExtractedPage
        extracted_pages: List[ExtractedPage] = []
        current_section = ""

        for idx, (phys, h, printed, blocks) in enumerate(per_page_raw):
            page = doc[idx]
            table_bboxes, table_rows = _extract_tables(page) if detect_tables else ([], [])

            page_blocks: List[ExtractedBlock] = []
            for b in blocks:
                y0, y1 = b["bbox"][1], b["bbox"][3]
                in_margin = y1 <= h * 0.10 or y0 >= h * 0.90
                if in_margin:
                    if _margin_key(b["text"]) in repeating_margins:
                        continue
                    if PAGE_NUM_RE.match(b["text"]):
                        continue

                if any(_boxes_overlap(b["bbox"], tb) for tb in table_bboxes):
                    continue

                text_raw, dehyphenated = clean_display_text(b["text"])
                if not text_raw:
                    continue
                text_norm = normalize_search_text(text_raw)

                # Block classification using font size & formatting
                fsize = b["font_size"]
                if (fsize >= body_median_size * 1.15 or (b["is_bold"] and len(text_raw) < 120)) and len(text_raw.split()) <= 18:
                    block_type = "heading"
                    current_section = text_raw
                elif fsize <= body_median_size * 0.82 and y0 >= h * 0.65:
                    block_type = "footnote"
                elif re.match(r"^(?:[\u2022\-\*]|\(\w+\)|\d+[.)])\s+", text_raw):
                    block_type = "list"
                else:
                    block_type = "body"

                page_blocks.append(
                    ExtractedBlock(
                        page_phys=phys,
                        page_printed=printed,
                        bbox=b["bbox"],
                        block_type=block_type,
                        section=current_section,
                        text_raw=text_raw,
                        text_norm=text_norm,
                        dehyphenated=dehyphenated,
                    )
                )

            # Append table rows as separate units (not sentence-split later)
            for row_text in table_rows:
                clean_row, dehyph = clean_display_text(row_text)
                if clean_row:
                    page_blocks.append(
                        ExtractedBlock(
                            page_phys=phys,
                            page_printed=printed,
                            bbox=(0.0, 0.0, 0.0, 0.0),
                            block_type="table",
                            section=current_section,
                            text_raw=clean_row,
                            text_norm=normalize_search_text(clean_row),
                            dehyphenated=dehyph,
                        )
                    )

            raw_page_str = "\n".join(blk.text_raw for blk in page_blocks)
            norm_page_str = normalize_search_text(raw_page_str)
            extracted_pages.append(
                ExtractedPage(
                    page_phys=phys,
                    page_printed=printed,
                    raw_text=raw_page_str,
                    norm_text=norm_page_str,
                    blocks=page_blocks,
                )
            )

    return extracted_pages

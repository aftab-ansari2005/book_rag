"""PyMuPDF figure detection, caption anchoring, PNG cropping, and text-figure linking (Phase 1b)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf

from src.config import settings
from src.db import CorpusDB
from src.ingest.extract_text import clean_display_text

FIG_CAP_RE = re.compile(
    r"^\s*(Fig(?:ure)?\.?)\s*([0-9]+(?:[.\-][0-9]+)*[a-z]?)\s*[:.\-–—]?\s*(.*)",
    re.I,
)
FIG_REF_RE = re.compile(
    r"\bFig(?:ure)?\.?\s*([0-9]+(?:[.\-][0-9]+)*[a-z]?)\b",
    re.I,
)


@dataclass
class DetectedFigure:
    """Intermediate figure candidate detected on a PDF page."""

    bbox: Tuple[float, float, float, float]
    kind: str  # raster | vector | caption_region
    fig_label: Optional[str] = None
    caption: str = ""
    section: str = ""


def _norm_fig_num(num: str) -> str:
    return re.sub(r"[\s\-]+", ".", num.strip().lower())


def _rects_close(a: pymupdf.Rect, b: pymupdf.Rect, margin: float = 15.0) -> bool:
    expanded = pymupdf.Rect(a.x0 - margin, a.y0 - margin, a.x1 + margin, a.y1 + margin)
    return expanded.intersects(b)


def _merge_rects(rects: List[pymupdf.Rect], margin: float = 12.0) -> List[pymupdf.Rect]:
    """Iteratively merge overlapping or nearby rectangles."""
    clusters = [pymupdf.Rect(r) for r in rects]
    changed = True
    while changed:
        changed = False
        out: List[pymupdf.Rect] = []
        while clusters:
            cur = clusters.pop(0)
            rest: List[pymupdf.Rect] = []
            for other in clusters:
                if _rects_close(cur, other, margin=margin):
                    cur |= other
                    changed = True
                else:
                    rest.append(other)
            out.append(cur)
            clusters = rest
        clusters = out
    return clusters


def _detect_raster_rects(page: pymupdf.Page) -> List[pymupdf.Rect]:
    """Detect non-trivial embedded raster image bounding boxes."""
    page_area = max(1.0, page.rect.width * page.rect.height)
    has_text = len(page.get_text().strip()) >= 80
    out: List[pymupdf.Rect] = []
    for info in page.get_image_info(xrefs=False):
        bbox = info.get("bbox")
        if not bbox:
            continue
        r = pymupdf.Rect(bbox) & page.rect
        w_px = info.get("width", 0)
        h_px = info.get("height", 0)
        if w_px < 80 or h_px < 80:
            continue
        area_ratio = (r.width * r.height) / page_area
        if area_ratio < 0.01:
            continue
        # Skip full-page decorative backgrounds/watermarks on digital text pages
        if has_text and area_ratio > 0.85:
            continue
        # Skip thin full-width horizontal strips and full-height vertical sidebar ribbons
        if r.width > page.rect.width * 0.88 and r.height < page.rect.height * 0.12:
            continue
        if r.height > page.rect.height * 0.70 and r.width < page.rect.width * 0.14:
            continue
        out.append(r)
    return _merge_rects(out, margin=4.0)


def _detect_vector_rects(page: pymupdf.Page) -> List[pymupdf.Rect]:
    """Cluster nearby vector drawings into candidate diagram bounding boxes."""
    drawings = page.get_drawings()
    if not drawings:
        return []

    raw_items: List[Tuple[pymupdf.Rect, int]] = []
    total_paths = 0
    for d in drawings:
        r = d.get("rect")
        if not r:
            continue
        rect = pymupdf.Rect(r) & page.rect
        # Skip full-page decorative borders
        if rect.width > page.rect.width * 0.95 and rect.height > page.rect.height * 0.95:
            continue
        if rect.width < 1 and rect.height < 1:
            continue
        n_paths = max(1, len(d.get("items", [])))
        total_paths += n_paths
        raw_items.append((rect, n_paths))

    if total_paths < 8:
        return []

    # Cluster nearby drawings and count paths per cluster
    clusters: List[Tuple[pymupdf.Rect, int]] = []
    for r, n_paths in raw_items:
        merged = False
        for idx, (cr, cnt) in enumerate(clusters):
            if _rects_close(cr, r, margin=15.0):
                clusters[idx] = (cr | r, cnt + n_paths)
                merged = True
                break
        if not merged:
            clusters.append((r, n_paths))

    # Merge clusters that now overlap after growth
    final_rects: List[pymupdf.Rect] = []
    for cr, cnt in clusters:
        if cnt >= 8 and cr.width >= 100 and cr.height >= 60:
            final_rects.append(cr)
    return _merge_rects(final_rects, margin=10.0)


def _extract_caption_blocks(page: pymupdf.Page) -> List[Dict[str, Any]]:
    """Find text blocks matching figure caption patterns and track non-caption blocks."""
    d = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
    captions: List[Dict[str, Any]] = []
    other_blocks: List[pymupdf.Rect] = []

    for b in d.get("blocks", []):
        if b.get("type") != 0:
            continue
        raw = "\n".join(
            "".join(sp.get("text", "") for sp in ln.get("spans", []))
            for ln in b.get("lines", [])
        ).strip()
        if not raw:
            continue
        cleaned, _ = clean_display_text(raw)
        rect = pymupdf.Rect(b["bbox"])
        m = FIG_CAP_RE.match(cleaned)
        if m:
            label = f"{m.group(1).rstrip('.')} {m.group(2)}"
            captions.append(
                {
                    "rect": rect,
                    "fig_label": label,
                    "fig_num": _norm_fig_num(m.group(2)),
                    "caption": cleaned,
                }
            )
        else:
            other_blocks.append(rect)
    return captions


def save_figure_clip(
    page: pymupdf.Page,
    rect: Tuple[float, float, float, float],
    out_path: Path,
    dpi: int = 250,
    pad: int = 6,
) -> Path:
    """Render and save a clipped region of a PDF page as a PNG image."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    r = pymupdf.Rect(rect) + (-pad, -pad, pad, pad)
    r &= page.rect
    pix = page.get_pixmap(dpi=dpi, clip=r)
    pix.save(str(out_path))
    return out_path


def extract_book_figures(
    book_id: str,
    pdf_path: Path,
    db: CorpusDB,
    figures_dir: Optional[Path] = None,
    dpi: int = 200,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Detect figures, save PNG crops, and link them to sentences in SQLite."""
    out_root = Path(figures_dir or settings.figures_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Pre-load sentence lookup per page and explicit figure references
    book_sents = db.get_book_sentences(book_id)
    page_section: Dict[int, str] = {}
    sents_by_page: Dict[int, List[Dict[str, Any]]] = {}
    for s in book_sents:
        sents_by_page.setdefault(s["page_phys"], []).append(s)
        if s["page_phys"] not in page_section and s.get("section"):
            page_section[s["page_phys"]] = s["section"]

    # Map printed page numbers from existing pages table
    pages_meta = {
        r["page_phys"]: r["page_printed"]
        for r in db.conn.execute(
            "SELECT page_phys, page_printed FROM pages WHERE book_id = ?", (book_id,)
        ).fetchall()
    }

    figure_rows: List[Dict[str, Any]] = []
    fig_num_to_fids: Dict[str, List[str]] = {}
    fig_by_page: Dict[int, List[Dict[str, Any]]] = {}

    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            phys = page.number + 1
            printed = pages_meta.get(phys) or (page.get_label() or None)
            section = page_section.get(phys, "")

            rasters = _detect_raster_rects(page)
            vectors = _detect_vector_rects(page)
            captions = _extract_caption_blocks(page)

            # Merge raster and vector candidates, tracking kind
            candidates: List[Tuple[pymupdf.Rect, str]] = []
            for r in rasters:
                candidates.append((r, "raster"))
            for vr in vectors:
                if any(_rects_close(vr, rr, margin=8.0) for rr, _ in candidates):
                    # Union overlapping raster + vector into one composite box
                    for idx, (rr, k) in enumerate(candidates):
                        if _rects_close(vr, rr, margin=8.0):
                            candidates[idx] = (rr | vr, k)
                            break
                else:
                    candidates.append((vr, "vector"))

            # Anchor captions to nearest candidate box directly above (or below)
            used_cands = set()
            page_figs: List[DetectedFigure] = []

            for cap in captions:
                c_rect: pymupdf.Rect = cap["rect"]
                best_idx = None
                best_dist = float("inf")
                for idx, (cand_rect, _) in enumerate(candidates):
                    if idx in used_cands:
                        continue
                    # Distance vertically + horizontal alignment penalty for multi-column pages
                    if cand_rect.y1 <= c_rect.y0 + 30:
                        dist = abs(c_rect.y0 - cand_rect.y1)
                    elif cand_rect.y0 >= c_rect.y1 - 30:
                        dist = abs(cand_rect.y0 - c_rect.y1) + 40
                    else:
                        dist = 20.0 if cand_rect.intersects(c_rect) else 9999.0
                    h_gap = max(0.0, max(cand_rect.x0, c_rect.x0) - min(cand_rect.x1, c_rect.x1))
                    dist += h_gap * 1.5
                    if dist < 160 and dist < best_dist:
                        best_dist = dist
                        best_idx = idx

                if best_idx is not None:
                    used_cands.add(best_idx)
                    box, kind = candidates[best_idx]
                    page_figs.append(
                        DetectedFigure(
                            bbox=(box.x0, box.y0, box.x1, box.y1),
                            kind=kind,
                            fig_label=cap["fig_label"],
                            caption=cap["caption"],
                            section=section,
                        )
                    )

            # Include remaining uncaptioned substantial raster/vector figures
            for idx, (box, kind) in enumerate(candidates):
                if idx not in used_cands:
                    page_figs.append(
                        DetectedFigure(
                            bbox=(box.x0, box.y0, box.x1, box.y1),
                            kind=kind,
                            fig_label=None,
                            caption="",
                            section=section,
                        )
                    )

            # Save PNG clips and create figure DB records
            page_figs.sort(key=lambda f: (f.bbox[1], f.bbox[0]))
            for f_idx, fig in enumerate(page_figs, start=1):
                fid = f"{book_id}:p{phys}:f{f_idx}"
                img_name = f"{book_id}_p{phys}_f{f_idx}.png"
                img_path = out_root / img_name
                save_figure_clip(page, fig.bbox, img_path, dpi=dpi)

                row = {
                    "fid": fid,
                    "book_id": book_id,
                    "page_phys": phys,
                    "page_printed": printed,
                    "bbox": json.dumps([round(v, 2) for v in fig.bbox]),
                    "fig_label": fig.fig_label,
                    "caption": fig.caption,
                    "image_path": str(img_path),
                    "section": fig.section,
                    "kind": fig.kind,
                    "vlm_desc": None,
                }
                figure_rows.append(row)
                fig_by_page.setdefault(phys, []).append(row)
                if fig.fig_label:
                    m_num = FIG_CAP_RE.match(fig.fig_label)
                    if m_num:
                        key = _norm_fig_num(m_num.group(2))
                        fig_num_to_fids.setdefault(key, []).append(fid)

    # Build sentence <-> figure links (§5.4)
    links: List[Dict[str, str]] = []
    seen_links = set()

    for s in book_sents:
        sid = s["sid"]
        phys = s["page_phys"]
        sec = s.get("section", "") or ""
        text = s.get("text_raw", "")

        # 1. Explicit figure references
        for m in FIG_REF_RE.finditer(text):
            fnum = _norm_fig_num(m.group(1))
            for fid in fig_num_to_fids.get(fnum, []):
                key = (sid, fid, "explicit")
                if key not in seen_links:
                    seen_links.add(key)
                    links.append({"sid": sid, "fid": fid, "link_type": "explicit"})

        # 2. Same section / ±1 page proximity
        for p_offset in (-1, 0, 1):
            for fig in fig_by_page.get(phys + p_offset, []):
                if p_offset == 0 or (sec and fig["section"] == sec):
                    key = (sid, fig["fid"], "proximity")
                    if key not in seen_links:
                        seen_links.add(key)
                        links.append({"sid": sid, "fid": fig["fid"], "link_type": "proximity"})

    db.replace_book_figures(book_id, figure_rows, links)
    return figure_rows, links

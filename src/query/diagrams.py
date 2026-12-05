"""Diagram page finder and image fetcher (Phases 6 & 7)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pymupdf
from qdrant_client import QdrantClient, models

from src.config import settings
from src.db import CorpusDB
from src.index.embed import Embedder
from src.query.pyq_parser import parse_question


def _is_decorative_strip(fig: Dict[str, Any]) -> bool:
    """Reject thin vertical/horizontal page-margin strips even if unlabeled."""
    if fig.get("fig_label"):
        return False
    try:
        x0, y0, x1, y1 = json.loads(fig["bbox"])
        w = max(1.0, float(x1) - float(x0))
        h = max(1.0, float(y1) - float(y0))
        return w < 65 or h < 50 or max(w / h, h / w) > 5.5
    except Exception:
        return False


def find_diagrams(
    question: str,
    selected_sentences: List[Dict[str, Any]],
    db: CorpusDB,
    embedder: Optional[Embedder] = None,
    qc: Optional[QdrantClient] = None,
    max_diagrams: int = 3,
) -> List[Dict[str, Any]]:
    """Score and rank relevant figures for an answered question (§11).

    Signals:
    - Explicit link from selected sentence (`Fig X.Y`): weight 1.0
    - Caption/section semantic similarity in Qdrant `figures`: 0.7 * score
    - Same page as >=1 selected sentence: 0.5
    - Proximity link (±1 page, same section): 0.3
    - Boost * 1.3 if question explicitly asks for a diagram
    """
    scores: Dict[str, float] = {}
    parsed = parse_question(question)

    for s in selected_sentences:
        sid = s.get("sid")
        bid = s.get("book_id")
        phys = s.get("page_physical") or s.get("page_phys")
        if sid:
            for link in db.get_figure_links_for_sentence(sid):
                w = 1.0 if link["link_type"] == "explicit" else 0.3
                scores[link["fid"]] = max(scores.get(link["fid"], 0.0), w)
        if bid and phys is not None:
            for f in db.get_figures_on_page(bid, int(phys)):
                if _is_decorative_strip(f):
                    continue
                same_page_w = 0.55 if f.get("fig_label") else 0.25
                scores[f["fid"]] = max(scores.get(f["fid"], 0.0), same_page_w)

    # Semantic search on the Qdrant `figures` collection (if indexed)
    if embedder is not None and qc is not None and qc.collection_exists("figures"):
        try:
            if qc.count("figures", exact=True).count > 0:
                flt = models.Filter(
                    must=[
                        models.FieldCondition(
                            key="book_id",
                            match=models.MatchAny(any=sorted(settings.allowed_books)),
                        )
                    ]
                )
                qv = embedder.encode_query(parsed.text).tolist()
                resp = qc.query_points(
                    collection_name="figures",
                    query=qv,
                    query_filter=flt,
                    limit=5,
                    with_payload=True,
                )
                for pt in resp.points:
                    if pt.payload and pt.payload.get("book_id") in settings.allowed_books:
                        fid = pt.payload["fid"]
                        scores[fid] = max(scores.get(fid, 0.0), 0.7 * float(pt.score))
        except Exception:
            pass

    if parsed.needs_diagram:
        scores = {fid: sc * 1.3 for fid, sc in scores.items()}

    ranked = sorted(scores.items(), key=lambda x: -x[1])
    results: List[Dict[str, Any]] = []
    for fid, sc in ranked:
        if sc < settings.diag_min:
            continue
        fig = db.get_figure(fid)
        if not fig or fig["book_id"] not in settings.allowed_books:
            continue
        if _is_decorative_strip(fig):
            continue
        results.append(
            {
                "fid": fig["fid"],
                "book": fig["book_title"],
                "book_id": fig["book_id"],
                "page_physical": fig["page_phys"],
                "page_printed": fig["page_printed"],
                "fig_label": fig["fig_label"],
                "caption": fig["caption"],
                "confidence": round(min(1.0, sc), 3),
                "image_path": fig["image_path"],
            }
        )
        if len(results) >= max_diagrams:
            break

    return results


def render_page_png(
    pdf_path: Path,
    page_phys: int,
    out_path: Path,
    highlight_texts: Optional[List[str]] = None,
    dpi: int = 150,
) -> Path:
    """Render a full PDF page as PNG (fallback diagram view or highlighted citation view)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf_path) as doc:
        page = doc[page_phys - 1]
        if highlight_texts:
            for txt in highlight_texts:
                snippet = txt.strip()[:120]
                if not snippet:
                    continue
                for rect in page.search_for(snippet):
                    annot = page.add_highlight_annot(rect)
                    annot.update()
        pix = page.get_pixmap(dpi=dpi)
        pix.save(str(out_path))
    return out_path

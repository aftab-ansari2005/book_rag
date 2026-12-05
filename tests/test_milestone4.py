"""Unit tests for Milestone 4 (figure detection, PNG cropping, linking, and diagram finder)."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
from PIL import Image

from src.db import CorpusDB
from src.index.build_index import build_all_indexes
from src.ingest.extract_text import extract_book_pages
from src.ingest.figures import extract_book_figures
from src.ingest.inspect_pdf import register_book
from src.ingest.sentences import build_book_sentences
from src.query.diagrams import find_diagrams, render_page_png
from tests.test_milestone2 import _FakeEmbedder


def _make_pdf_with_figures(path: Path) -> Path:
    """Create a 2-page PDF containing both an embedded raster image and a vector diagram."""
    doc = pymupdf.open()

    # Page 1: embedded raster image + caption "Fig 4.7" + text citing Fig 4.7
    p1 = doc.new_page(width=595, height=842)
    img = Image.new("RGB", (240, 160), color=(40, 120, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    p1.insert_image(pymupdf.Rect(100, 120, 340, 280), stream=buf.getvalue())
    p1.insert_text((100, 300), "Fig 4.7: Brachial plexus schematic diagram.", fontsize=10)
    p1.insert_text(
        (72, 360),
        "The brachial plexus roots arise from C5 to T1 as shown in Fig 4.7.\n"
        "The trunks divide into anterior and posterior divisions.",
        fontsize=11,
    )

    # Page 2: vector graphic cluster (>= 8 drawing paths, >= 100x60 pt) + caption "Fig 4.8"
    p2 = doc.new_page(width=595, height=842)
    shape = p2.new_shape()
    for i in range(10):
        x = 120 + i * 20
        shape.draw_rect(pymupdf.Rect(x, 140, x + 15, 220))
    shape.finish(color=(0, 0, 0), fill=(0.8, 0.8, 0.9))
    shape.commit()
    p2.insert_text((120, 240), "Fig 4.8: Nerve root distribution.", fontsize=10)
    p2.insert_text((72, 300), "Each nerve root supplies a specific myotome.", fontsize=11)

    doc.save(path)
    doc.close()
    return path


def test_figure_extraction_and_diagram_finder(tmp_path: Path) -> None:
    pdf = _make_pdf_with_figures(tmp_path / "fig_book.pdf")
    db = CorpusDB(tmp_path / "corpus.sqlite")

    register_book("B1", pdf, title="Anatomy Diagrams", db=db)
    pages = extract_book_pages(pdf)
    page_rows, sent_rows = build_book_sentences("B1", pages)
    db.replace_book_pages_and_sentences("B1", page_rows, sent_rows)

    fig_dir = tmp_path / "figures"
    figs, links = extract_book_figures("B1", pdf, db=db, figures_dir=fig_dir, dpi=150)

    assert len(figs) == 2
    assert figs[0]["kind"] == "raster"
    assert figs[0]["fig_label"] == "Fig 4.7"
    assert Path(figs[0]["image_path"]).exists()

    assert figs[1]["kind"] == "vector"
    assert figs[1]["fig_label"] == "Fig 4.8"
    assert Path(figs[1]["image_path"]).exists()

    # Check explicit link from sentence mentioning Fig 4.7
    explicit_links = [lk for lk in links if lk["link_type"] == "explicit"]
    assert len(explicit_links) >= 1

    # Index figures into Qdrant and test find_diagrams()
    embedder = _FakeEmbedder(dim=768)
    summary = build_all_indexes(
        db=db,
        embedder=embedder,
        qdrant_path=tmp_path / "qdrant",
        bm25_dir=tmp_path / "bm25",
    )
    assert summary.qdrant_figure_count == 2

    from qdrant_client import QdrantClient

    qc = QdrantClient(path=str(tmp_path / "qdrant"))
    try:
        # Sentence from page 1 citing Fig 4.7
        s_row = [s for s in sent_rows if "Fig 4.7" in s["text_raw"]][0]
        selected = [
            {
                "sid": s_row["sid"],
                "book_id": "B1",
                "page_physical": 1,
            }
        ]
        diags = find_diagrams(
            "Explain brachial plexus with a neat diagram.",
            selected_sentences=selected,
            db=db,
            embedder=embedder,
            qc=qc,
        )
        assert len(diags) >= 1
        assert diags[0]["fig_label"] == "Fig 4.7"
        assert diags[0]["page_physical"] == 1
        assert Path(diags[0]["image_path"]).exists()
    finally:
        qc.close()

    # Verify fallback full-page PNG rendering with highlight
    page_png = render_page_png(
        pdf,
        page_phys=1,
        out_path=tmp_path / "page1.png",
        highlight_texts=["The brachial plexus roots"],
    )
    assert page_png.exists()
    db.close()

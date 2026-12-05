"""Export verbatim PYQ answers and extracted diagrams to Markdown or PDF (§13)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from fpdf import FPDF

from src.query.pipeline import AnswerResult


def _latin1_safe(text: str) -> str:
    """Replace characters unsupported by built-in PDF core fonts."""
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "--",
        "\u2022": "*",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def export_answers_markdown(results: Sequence[AnswerResult]) -> str:
    """Render one or more AnswerResults to a single Markdown document."""
    return "\n\n---\n\n".join(r.to_markdown() for r in results)


def export_answers_pdf(results: Sequence[AnswerResult], out_path: Path) -> Path:
    """Render one or more AnswerResults (verbatim text + extracted diagrams) to PDF."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    for res in results:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 12)
        pdf.multi_cell(0, 7, _latin1_safe(f"{res.qid}. {res.question}"))
        pdf.ln(3)

        if res.status == "not_found" or not res.lines:
            pdf.set_font("Helvetica", "I", 11)
            pdf.multi_cell(0, 6, _latin1_safe(res.message or "Not found in the designated books."))
            continue

        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, "Answer (verbatim from the designated books):", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

        for ln in res.lines:
            pstr = (
                f"p. {ln['page_printed']} (PDF p. {ln['page_physical']})"
                if ln.get("page_printed")
                else f"p. {ln['page_physical']}"
            )
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(
                0,
                5.5,
                _latin1_safe(f'"{ln["text"]}"  -- [{ln["book"]}, {pstr}] ({ln["sid"]})'),
            )
            pdf.ln(1.5)

        for d in res.diagrams:
            img_path = Path(d.get("image_path", ""))
            if not img_path.exists():
                continue
            pdf.ln(3)
            label = f" ({d['fig_label']})" if d.get("fig_label") else ""
            pstr = d.get("page_printed") or d.get("page_physical")
            pdf.set_font("Helvetica", "B", 9)
            pdf.multi_cell(
                0,
                5,
                _latin1_safe(f"Diagram: {d['book']}, p. {pstr}{label} - {d.get('caption') or ''}"),
            )
            pdf.image(str(img_path), w=120)

    pdf.output(str(out_path))
    return out_path

"""CLI entrypoint for offline ingestion and corpus inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from loguru import logger

from src.config import settings
from src.db import CorpusDB
from src.ingest.extract_text import extract_book_pages
from src.ingest.inspect_pdf import detect_is_scanned, register_book
from src.ingest.ocr import run_ocr
from src.ingest.sentences import build_book_sentences

app = typer.Typer(help="Book-Grounded PYQ RAG CLI")


@app.command()
def init() -> None:
    """Create data directories and initialize the SQLite corpus schema."""
    settings.ensure_directories()
    with CorpusDB() as db:
        db.init_schema()
    typer.echo(f"Initialized directories and SQLite database at: {settings.sqlite_path}")


@app.command("inspect-pdf")
def inspect_pdf_cmd(pdf_path: Path = typer.Argument(..., help="Path to a book PDF")) -> None:
    """Check page count, SHA-256, and whether a PDF appears scanned."""
    info = detect_is_scanned(pdf_path)
    typer.echo(
        f"File: {info.file_path}\n"
        f"Pages: {info.n_pages}\n"
        f"SHA-256: {info.sha256}\n"
        f"Sampled: {info.sampled_pages} pages (low text: {info.low_text_pages})\n"
        f"Is scanned: {info.is_scanned}"
    )


@app.command("ingest-book")
def ingest_book_cmd(
    book_id: str = typer.Option(..., "--book-id", "-b", help="Designated book ID (e.g. B1)"),
    pdf_path: Path = typer.Option(..., "--pdf", "-p", help="Path to the PDF file"),
    title: str = typer.Option(..., "--title", "-t", help="Book title"),
    author: str = typer.Option("", "--author", "-a", help="Book author"),
    edition: str = typer.Option("", "--edition", "-e", help="Book edition"),
    ocr_if_scanned: bool = typer.Option(
        False, "--ocr", help="Run OCRmyPDF automatically if the PDF is detected as scanned"
    ),
    detect_tables: bool = typer.Option(
        False, "--tables", help="Run PyMuPDF table detection (slower on illustration-heavy books)"
    ),
) -> None:
    """Register a book, extract layout-ordered text, segment sentences, and save to SQLite."""
    settings.ensure_directories()
    with CorpusDB() as db:
        info = register_book(
            book_id=book_id,
            pdf_path=pdf_path,
            title=title,
            author=author,
            edition=edition,
            db=db,
        )
        source_pdf = pdf_path
        if info.is_scanned:
            if ocr_if_scanned:
                source_pdf = run_ocr(pdf_path)
            else:
                logger.warning(
                    "{} appears to be scanned ({}/{} sampled pages had low text). "
                    "Re-run with --ocr once Tesseract/OCRmyPDF is installed.",
                    book_id,
                    info.low_text_pages,
                    info.sampled_pages,
                )

        pages = extract_book_pages(source_pdf, detect_tables=detect_tables)
        page_rows, sentence_rows = build_book_sentences(book_id, pages)
        db.replace_book_pages_and_sentences(book_id, page_rows, sentence_rows)

    typer.echo(
        f"Ingested {book_id} ({title}): {len(page_rows)} pages, {len(sentence_rows)} sentences."
    )


@app.command()
def stats() -> None:
    """Print summary statistics for all registered books."""
    with CorpusDB() as db:
        db.init_schema()
        rows = db.get_stats()
    if not rows:
        typer.echo("No books registered yet.")
        return
    for r in rows:
        typer.echo(
            f"[{r['book_id']}] {r['title']} | pages={r['indexed_pages']}/{r['n_pages']} "
            f"| sentences={r['n_sentences']} | chunks={r['n_chunks']} "
            f"| figures={r['n_figures']} | scanned={bool(r['is_scanned'])}"
        )


@app.command("extract-figures")
def extract_figures_cmd(
    book_id: Optional[str] = typer.Option(
        None, "--book-id", "-b", help="Specific book ID (omit to extract for all registered books)"
    ),
    dpi: int = typer.Option(200, "--dpi", help="PNG rendering DPI for figure clips"),
) -> None:
    """Detect figures, save PNG crops, and link sentences to figures (Milestone 4)."""
    from src.ingest.figures import extract_book_figures

    settings.ensure_directories()
    with CorpusDB() as db:
        books = db.list_books()
        if book_id:
            books = [b for b in books if b["book_id"] == book_id]
        if not books:
            typer.echo("No matching registered books found.")
            return
        for b in books:
            figs, links = extract_book_figures(
                book_id=b["book_id"],
                pdf_path=Path(b["file_path"]),
                db=db,
                dpi=dpi,
            )
            typer.echo(
                f"Extracted {len(figs)} figures and {len(links)} sentence-figure links for {b['book_id']}."
            )


@app.command("build-index")
def build_index_cmd(
    batch_size: int = typer.Option(32, "--batch-size", help="Embedding batch size"),
    chunks_only_dense: bool = typer.Option(
        False,
        "--chunks-only-dense",
        help="Skip dense embedding of individual sentences (faster on CPU; BM25 still indexes all sentences)",
    ),
) -> None:
    """Chunk all registered books and build Qdrant + BM25 indexes (Milestone 2)."""
    from src.index.build_index import build_all_indexes

    settings.ensure_directories()
    summary = build_all_indexes(
        batch_size=batch_size,
        include_sentence_dense=not chunks_only_dense,
    )
    typer.echo(
        f"Indexed {summary.n_books} books: {summary.n_chunks} chunks "
        f"(Qdrant={summary.qdrant_chunk_count}), {summary.n_sentences} sentences "
        f"(Qdrant={summary.qdrant_sentence_count}), figures Qdrant={summary.qdrant_figure_count}."
    )
    if summary.zero_sentence_pages:
        typer.echo(
            f"Zero-sentence pages ({len(summary.zero_sentence_pages)}): "
            + ", ".join(summary.zero_sentence_pages[:20])
        )


@app.command("retrieve")
def retrieve_cmd(
    question: str = typer.Argument(..., help="PYQ question text"),
    top_n: int = typer.Option(10, "--top", "-n", help="Number of candidate sentences to display"),
    expand: bool = typer.Option(False, "--expand", help="Use hosted LLM query expansion"),
) -> None:
    """Run Milestone 2 hybrid retrieval + cross-encoder reranking on a question."""
    from src.query.rerank import Reranker
    from src.query.retrieve import HybridRetriever

    with CorpusDB() as db, HybridRetriever(db=db) as retriever:
        chunks = retriever.retrieve_chunks(question, use_llm_expansion=expand)
        if not chunks:
            typer.echo("No chunks retrieved.")
            return
        reranker = Reranker()
        top_chunks = reranker.rerank_chunks(question, chunks)
        cands = reranker.expand_and_score_sentences(question, top_chunks, db=db)

    typer.echo(f"Retrieved {len(chunks)} chunks -> kept {len(top_chunks)} -> {len(cands)} candidate sentences:\n")
    for c in cands[:top_n]:
        typer.echo(
            f"[{c.score:+.3f}] {c.sid} ({c.book_id}, phys={c.page_phys}, "
            f"printed={c.page_printed}, sec='{c.section}'):\n  {c.text_raw}\n"
        )


@app.command("answer")
def answer_cmd(
    question: str = typer.Argument(..., help="PYQ question text"),
    marks: Optional[int] = typer.Option(None, "--marks", "-m", help="Question marks (optional)"),
    mode: Optional[str] = typer.Option(
        None, "--mode", help="Selector mode: 'extractive' (Mode A) or 'llm' (Mode B)"
    ),
    expand: bool = typer.Option(False, "--expand", help="Use hosted LLM query expansion"),
) -> None:
    """Answer a PYQ strictly verbatim from the designated books (Milestone 3)."""
    from src.query.pipeline import answer_question
    from src.query.rerank import Reranker
    from src.query.retrieve import HybridRetriever

    with CorpusDB() as db, HybridRetriever(db=db) as retriever:
        reranker = Reranker()
        res = answer_question(
            question=question,
            db=db,
            retriever=retriever,
            reranker=reranker,
            marks=marks,
            mode=mode,
            use_llm_expansion=expand,
        )
    typer.echo(res.to_markdown())


@app.command("spot-check")
def spot_check_cmd(
    book_id: str = typer.Option(..., "--book-id", "-b", help="Book ID (e.g. B1)"),
    limit: int = typer.Option(10, "--limit", "-n", help="Number of random sentences to print"),
) -> None:
    """Print random extracted sentences for manual spot-checking against the PDF."""
    with CorpusDB() as db:
        rows = db.get_sample_sentences(book_id, limit=limit)
    if not rows:
        typer.echo(f"No body sentences found for {book_id}.")
        return
    for r in rows:
        typer.echo(
            f"{r['sid']} (phys={r['page_phys']}, printed={r['page_printed']}, "
            f"section='{r['section']}'):\n  {r['text_raw']}\n"
        )


if __name__ == "__main__":
    app()

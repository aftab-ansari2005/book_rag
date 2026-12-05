"""FastAPI backend for Book-Grounded PYQ Answering RAG (§13)."""

from __future__ import annotations

import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.config import settings
from src.db import CorpusDB
from src.query.diagrams import render_page_png
from src.query.pipeline import AnswerResult, answer_question
from src.query.pyq_parser import parse_pyq_paper
from src.query.rerank import Reranker
from src.query.retrieve import HybridRetriever


class AnswerRequest(BaseModel):
    question: str
    marks: Optional[int] = None
    mode: Optional[Literal["extractive", "llm"]] = None
    expand: bool = False


class AnswerLineResponse(BaseModel):
    text: str
    book: str
    book_id: str
    page_physical: int
    page_printed: Optional[str] = None
    section: Optional[str] = None
    sid: str


class DiagramResponse(BaseModel):
    fid: str
    book: str
    book_id: str
    page_physical: int
    page_printed: Optional[str] = None
    fig_label: Optional[str] = None
    caption: Optional[str] = None
    confidence: float
    image_url: str


class AnswerResponse(BaseModel):
    qid: str
    question: str
    status: Literal["ok", "not_found"]
    lines: List[AnswerLineResponse]
    diagrams: List[DiagramResponse]
    verbatim_verified: bool
    message: str = ""


class _AppState:
    db: Optional[CorpusDB] = None
    retriever: Optional[HybridRetriever] = None
    reranker: Optional[Reranker] = None


state = _AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_directories()
    state.db = CorpusDB()
    state.db.init_schema()
    state.retriever = HybridRetriever(db=state.db)
    state.reranker = Reranker()
    try:
        yield
    finally:
        if state.retriever:
            state.retriever.close()
        if state.db:
            state.db.close()


app = FastAPI(title="Book-Grounded PYQ RAG API", version="0.1.0", lifespan=lifespan)


def _to_response(res: AnswerResult) -> AnswerResponse:
    return AnswerResponse(
        qid=res.qid,
        question=res.question,
        status=res.status,
        lines=[
            AnswerLineResponse(
                text=ln["text"],
                book=ln["book"],
                book_id=ln["book_id"],
                page_physical=ln["page_physical"],
                page_printed=ln.get("page_printed"),
                section=ln.get("section"),
                sid=ln["sid"],
            )
            for ln in res.lines
        ],
        diagrams=[
            DiagramResponse(
                fid=d["fid"],
                book=d["book"],
                book_id=d["book_id"],
                page_physical=d["page_physical"],
                page_printed=d.get("page_printed"),
                fig_label=d.get("fig_label"),
                caption=d.get("caption"),
                confidence=d["confidence"],
                image_url=f"/figure/{d['fid']}",
            )
            for d in res.diagrams
        ],
        verbatim_verified=res.verbatim_verified,
        message=res.message,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/books")
def list_books() -> list:
    assert state.db is not None
    return state.db.get_stats()


@app.post("/answer", response_model=AnswerResponse)
def answer_endpoint(req: AnswerRequest) -> AnswerResponse:
    assert state.db is not None and state.retriever is not None and state.reranker is not None
    res = answer_question(
        question=req.question,
        db=state.db,
        retriever=state.retriever,
        reranker=state.reranker,
        marks=req.marks,
        mode=req.mode,
        use_llm_expansion=req.expand,
    )
    return _to_response(res)


@app.post("/answer/paper", response_model=List[AnswerResponse])
async def answer_paper_endpoint(
    file: UploadFile = File(...),
    mode: Optional[Literal["extractive", "llm"]] = Query(None),
    expand: bool = Query(False),
) -> List[AnswerResponse]:
    assert state.db is not None and state.retriever is not None and state.reranker is not None
    suffix = Path(file.filename or "paper.pdf").suffix or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)

    try:
        questions = parse_pyq_paper(tmp_path)
        responses = []
        for q in questions:
            res = answer_question(
                question=q.text,
                db=state.db,
                retriever=state.retriever,
                reranker=state.reranker,
                qid=q.qid,
                marks=q.marks,
                mode=mode,
                use_llm_expansion=expand,
            )
            responses.append(_to_response(res))
        return responses
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/figure/{fid}")
def get_figure_endpoint(fid: str) -> FileResponse:
    assert state.db is not None
    fig = state.db.get_figure(fid)
    if not fig or fig["book_id"] not in settings.allowed_books:
        raise HTTPException(status_code=404, detail="Figure not found")
    img_path = Path(fig["image_path"])
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Figure PNG file missing on disk")
    return FileResponse(path=str(img_path), media_type="image/png")


@app.get("/page/{book_id}/{page_phys}")
def get_page_endpoint(
    book_id: str,
    page_phys: int,
    highlight: Optional[str] = Query(None, description="Optional sentence ID (sid) to highlight"),
) -> FileResponse:
    assert state.db is not None
    if book_id not in settings.allowed_books:
        raise HTTPException(status_code=403, detail="Book not in ALLOWED_BOOKS")
    book = state.db.get_book(book_id)
    if not book:
        raise HTTPException(status_code=404, detail="Book not found")
    if page_phys < 1 or page_phys > book["n_pages"]:
        raise HTTPException(status_code=400, detail="Invalid page number")

    highlight_texts: List[str] = []
    suffix = ""
    if highlight:
        rows = state.db.fetch_sentences([highlight])
        if rows and rows[0]["book_id"] == book_id:
            highlight_texts.append(rows[0]["text_raw"])
            suffix = f"_{highlight.replace(':', '_')}"

    out_png = settings.pages_dir / f"{book_id}_p{page_phys}{suffix}.png"
    render_page_png(
        pdf_path=Path(book["file_path"]),
        page_phys=page_phys,
        out_path=out_png,
        highlight_texts=highlight_texts or None,
    )
    return FileResponse(path=str(out_png), media_type="image/png")

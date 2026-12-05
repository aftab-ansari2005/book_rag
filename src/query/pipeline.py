"""End-to-end verbatim question answering pipeline (Milestones 2 & 3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from src.config import settings
from src.db import CorpusDB
from src.query.assemble import NOT_FOUND_MESSAGE, assemble_lines, format_verbatim_markdown
from src.query.diagrams import find_diagrams
from src.query.pyq_parser import ParsedQuestion, parse_question
from src.query.rerank import CandidateSentence, Reranker
from src.query.retrieve import HybridRetriever
from src.query.select import SelectionResult, select_sentences
from src.query.verify import verify_all


@dataclass
class AnswerResult:
    """Structured verbatim answer result returned by the pipeline."""

    qid: str
    question: str
    status: Literal["ok", "not_found"]
    lines: List[Dict[str, Any]] = field(default_factory=list)
    diagrams: List[Dict[str, Any]] = field(default_factory=list)
    verbatim_verified: bool = True
    message: str = ""
    parsed: Optional[ParsedQuestion] = None
    candidates: List[CandidateSentence] = field(default_factory=list)

    def to_markdown(self) -> str:
        return format_verbatim_markdown(self.question, self.lines, self.diagrams)


def answer_question(
    question: str,
    db: CorpusDB,
    retriever: HybridRetriever,
    reranker: Reranker,
    qid: str = "Q1",
    marks: Optional[int] = None,
    mode: Optional[str] = None,
    use_llm_expansion: bool = False,
    llm_caller=None,
) -> AnswerResult:
    """Run parse -> hybrid retrieve -> rerank -> select -> assemble -> verify."""
    parsed = parse_question(question, qid=qid, marks=marks)

    chunks = retriever.retrieve_chunks(
        parsed.text, use_llm_expansion=use_llm_expansion
    )
    if not chunks:
        return AnswerResult(
            qid=parsed.qid,
            question=parsed.text,
            status="not_found",
            verbatim_verified=True,
            message=NOT_FOUND_MESSAGE,
            parsed=parsed,
        )

    top_chunks = reranker.rerank_chunks(parsed.text, chunks)
    candidates = reranker.expand_and_score_sentences(parsed.text, top_chunks, db=db)

    selection: SelectionResult = select_sentences(
        question=parsed.text,
        candidates=candidates,
        db=db,
        line_budget=parsed.line_budget,
        marks=parsed.marks,
        mode=mode,
        llm_caller=llm_caller,
    )
    if selection.abstained or not selection.selected_sids:
        return AnswerResult(
            qid=parsed.qid,
            question=parsed.text,
            status="not_found",
            verbatim_verified=True,
            message=selection.reason or NOT_FOUND_MESSAGE,
            parsed=parsed,
            candidates=candidates,
        )

    assembled = assemble_lines(selection.selected_sids, db=db)
    verified = verify_all(assembled, db=db)
    all_passed = len(verified) == len(assembled) and len(verified) > 0

    if not verified:
        return AnswerResult(
            qid=parsed.qid,
            question=parsed.text,
            status="not_found",
            verbatim_verified=False,
            message=NOT_FOUND_MESSAGE,
            parsed=parsed,
            candidates=candidates,
        )

    diagrams = find_diagrams(
        question=parsed.text,
        selected_sentences=verified,
        db=db,
        embedder=retriever.embedder,
        qc=retriever.qc,
    )

    return AnswerResult(
        qid=parsed.qid,
        question=parsed.text,
        status="ok",
        lines=verified,
        diagrams=diagrams,
        verbatim_verified=all_passed,
        parsed=parsed,
        candidates=candidates,
    )

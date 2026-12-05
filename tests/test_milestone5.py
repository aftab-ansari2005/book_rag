"""Unit tests for Milestone 5 (paper parsing, FastAPI endpoints, PDF export, and evaluation)."""

from __future__ import annotations

from pathlib import Path

from src.api import AnswerRequest, answer_endpoint, app, health, state
from src.db import CorpusDB
from src.index.build_index import build_all_indexes
from src.query.export import export_answers_pdf
from src.query.pipeline import answer_question
from src.query.pyq_parser import split_pyq_questions
from src.query.rerank import Reranker
from src.query.retrieve import HybridRetriever
from tests.test_milestone2 import _FakeEmbedder
from tests.test_milestone3 import _SemanticFakeCrossEncoder, _seed_verbatim_corpus


def test_split_pyq_paper_questions() -> None:
    paper_txt = (
        "Q.1 Define brachial plexus. [2 marks]\n"
        "Q.2 Explain Erb's palsy with a neat diagram. [5 marks]\n"
    )
    qs = split_pyq_questions(paper_txt)
    assert len(qs) == 2
    assert qs[0].qid == "Q1" and qs[0].marks == 2
    assert qs[1].qid == "Q2" and qs[1].marks == 5 and qs[1].needs_diagram is True


def test_pdf_export_and_eval_and_api(tmp_path: Path) -> None:
    db = CorpusDB(tmp_path / "corpus.sqlite")
    _seed_verbatim_corpus(db)
    embedder = _FakeEmbedder(dim=768)
    build_all_indexes(
        db=db,
        embedder=embedder,
        qdrant_path=tmp_path / "qdrant",
        bm25_dir=tmp_path / "bm25",
    )

    retriever = HybridRetriever(
        db=db,
        embedder=embedder,
        qdrant_path=tmp_path / "qdrant",
        bm25_dir=tmp_path / "bm25",
    )
    reranker = Reranker()
    reranker._model = _SemanticFakeCrossEncoder()

    # 1. PDF Export
    res = answer_question(
        "Explain brachial plexus and Erb's palsy [5 marks]",
        db=db,
        retriever=retriever,
        reranker=reranker,
        mode="extractive",
    )
    pdf_path = export_answers_pdf([res], tmp_path / "out.pdf")
    assert pdf_path.exists() and pdf_path.stat().st_size > 500

    # 2. Evaluation harness
    from eval.run_eval import evaluate_gold_set

    metrics = evaluate_gold_set(
        [
            {
                "qid": "G1",
                "question": "Explain brachial plexus",
                "marks": 5,
                "answerable": True,
                "gold_sids": ["B1:p1:s01"],
                "gold_diagram_pages": [],
            },
            {
                "qid": "G2",
                "question": "What is the capital of Peru?",
                "marks": 2,
                "answerable": False,
                "gold_sids": [],
                "gold_diagram_pages": [],
            },
        ],
        db=db,
        retriever=retriever,
        reranker=reranker,
        mode="extractive",
    )
    assert metrics.closed_corpus_rate == 1.0
    assert metrics.verbatim_rate == 1.0
    assert metrics.abstention_accuracy == 1.0

    # 3. FastAPI endpoints & OpenAPI schema (direct route calls avoid sandbox socketpair block)
    schema = app.openapi()
    assert "/answer" in schema["paths"]
    assert "/answer/paper" in schema["paths"]
    assert "/figure/{fid}" in schema["paths"]
    assert "/page/{book_id}/{page_phys}" in schema["paths"]

    state.db = db
    state.retriever = retriever
    state.reranker = reranker

    assert health() == {"status": "ok"}

    body = answer_endpoint(AnswerRequest(question="Explain brachial plexus", mode="extractive"))
    assert body.status == "ok"
    assert body.verbatim_verified is True
    assert len(body.lines) >= 1

    miss = answer_endpoint(AnswerRequest(question="What is the capital of Peru?", mode="extractive"))
    assert miss.status == "not_found"

    retriever.close()
    db.close()

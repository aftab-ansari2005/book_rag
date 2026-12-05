"""CI and unit tests for Milestone 3 (verbatim invariant, no LLM leak, abstention, Mode A & B)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import settings
from src.db import CorpusDB
from src.index.build_index import build_all_indexes
from src.query.assemble import assemble_lines
from src.query.pipeline import answer_question
from src.query.pyq_parser import parse_question
from src.query.rerank import CandidateSentence, Reranker
from src.query.retrieve import HybridRetriever
from src.query.select import LLMSelectionSchema, select_extractive, select_with_llm
from src.query.verify import verify_all, verify_line
from tests.test_milestone2 import _FakeEmbedder


class _SemanticFakeCrossEncoder:
    """Scores pairs by normalized token overlap so irrelevant queries get ~0.0."""

    def predict(self, pairs, show_progress_bar: bool = False):
        scores = []
        for q, d in pairs:
            qt = {w for w in q.lower().split() if len(w) > 2}
            dt = {w for w in d.lower().split() if len(w) > 2}
            overlap = len(qt & dt)
            scores.append(overlap / max(1, min(len(qt), 4)))
        return np.array(scores, dtype=np.float32)


def _seed_verbatim_corpus(db: CorpusDB) -> None:
    db.init_schema()
    db.upsert_book("B1", "Anatomy Book 1", "Author A", "1st", "/tmp/b1.pdf", "h1", 2, False)
    db.upsert_book("B9", "Disallowed Book", "Rogue", "1st", "/tmp/b9.pdf", "h9", 1, False)

    p1_sents = [
        (
            "B1:p1:s01",
            1,
            "10",
            1,
            "The brachial plexus is formed by the anterior rami of C5 to T1.",
            "body",
            None,
            "B1:p1:s02",
        ),
        (
            "B1:p1:s02",
            1,
            "10",
            2,
            "This network supplies motor and sensory innervation to the upper limb.",
            "body",
            "B1:p1:s01",
            "B1:p1:s03",
        ),
        (
            "B1:p1:s03",
            1,
            "10",
            3,
            "Erb's palsy results from injury to the upper trunk of the brachial plexus.",
            "body",
            "B1:p1:s02",
            None,
        ),
    ]

    p1_raw = "\n".join(row[4] for row in p1_sents)
    db.replace_book_pages_and_sentences(
        "B1",
        [{"book_id": "B1", "page_phys": 1, "page_printed": "10", "raw_text": p1_raw, "norm_text": p1_raw}],
        [
            {
                "sid": sid,
                "book_id": "B1",
                "page_phys": p,
                "page_printed": pp,
                "sent_no": sno,
                "text_raw": txt,
                "text_norm": txt,
                "section": "Upper Limb > Brachial Plexus",
                "block_type": btype,
                "char_start": p1_raw.find(txt),
                "char_end": p1_raw.find(txt) + len(txt),
                "spans_pages": 0,
                "dehyphenated": 0,
                "prev_sid": prev_id,
                "next_sid": next_id,
            }
            for sid, p, pp, sno, txt, btype, prev_id, next_id in p1_sents
        ],
    )

    b9_txt = "The capital of Peru is Lima and brachial plexus is unrelated."
    db.replace_book_pages_and_sentences(
        "B9",
        [{"book_id": "B9", "page_phys": 1, "page_printed": "1", "raw_text": b9_txt, "norm_text": b9_txt}],
        [
            {
                "sid": "B9:p1:s01",
                "book_id": "B9",
                "page_phys": 1,
                "page_printed": "1",
                "sent_no": 1,
                "text_raw": b9_txt,
                "text_norm": b9_txt,
                "section": "Rogue",
                "block_type": "body",
                "char_start": 0,
                "char_end": len(b9_txt),
                "spans_pages": 0,
                "dehyphenated": 0,
                "prev_sid": None,
                "next_sid": None,
            }
        ],
    )


def test_parse_question_marks_and_types() -> None:
    p1 = parse_question("Define brachial plexus [2 marks]")
    assert p1.qtype == "define"
    assert p1.marks == 2
    assert p1.line_budget == settings.line_budget[2]

    p2 = parse_question("Explain Erb's palsy with a neat diagram. [5 marks]")
    assert p2.qtype == "explain"
    assert p2.needs_diagram is True
    assert p2.line_budget == settings.line_budget[5]


def test_verbatim_invariant_and_closed_corpus(tmp_path: Path) -> None:
    db = CorpusDB(tmp_path / "corpus.sqlite")
    _seed_verbatim_corpus(db)
    embedder = _FakeEmbedder(dim=768)
    build_all_indexes(
        db=db,
        embedder=embedder,
        qdrant_path=tmp_path / "qdrant",
        bm25_dir=tmp_path / "bm25",
    )

    with HybridRetriever(
        db=db,
        embedder=embedder,
        qdrant_path=tmp_path / "qdrant",
        bm25_dir=tmp_path / "bm25",
    ) as retriever:
        reranker = Reranker()
        reranker._model = _SemanticFakeCrossEncoder()

        res = answer_question(
            "Explain brachial plexus and Erb's palsy [5 marks]",
            db=db,
            retriever=retriever,
            reranker=reranker,
            mode="extractive",
        )
        assert res.status == "ok"
        assert res.verbatim_verified is True
        assert len(res.lines) >= 1
        assert all(ln["book_id"] in settings.allowed_books for ln in res.lines)
        for ln in res.lines:
            page_txt = db.get_page_text(ln["book_id"], ln["page_physical"])
            assert verify_line(ln["text"], page_txt)

    db.close()


def test_abstain_on_unrelated_query(tmp_path: Path) -> None:
    db = CorpusDB(tmp_path / "corpus.sqlite")
    _seed_verbatim_corpus(db)
    embedder = _FakeEmbedder(dim=768)
    build_all_indexes(
        db=db,
        embedder=embedder,
        qdrant_path=tmp_path / "qdrant",
        bm25_dir=tmp_path / "bm25",
    )

    with HybridRetriever(
        db=db,
        embedder=embedder,
        qdrant_path=tmp_path / "qdrant",
        bm25_dir=tmp_path / "bm25",
    ) as retriever:
        reranker = Reranker()
        reranker._model = _SemanticFakeCrossEncoder()

        res = answer_question(
            "What is the capital of Peru?",
            db=db,
            retriever=retriever,
            reranker=reranker,
            mode="extractive",
        )
        assert res.status == "not_found"
        assert res.lines == []

    db.close()


def test_no_llm_text_leak_and_invented_ids_dropped(tmp_path: Path) -> None:
    db = CorpusDB(tmp_path / "corpus.sqlite")
    _seed_verbatim_corpus(db)

    cands = [
        CandidateSentence(
            sid="B1:p1:s01",
            book_id="B1",
            book_title="Anatomy Book 1",
            page_phys=1,
            page_printed="10",
            sent_no=1,
            section="Upper Limb",
            block_type="body",
            text_raw="The brachial plexus is formed by the anterior rami of C5 to T1.",
            text_norm="The brachial plexus is formed by the anterior rami of C5 to T1.",
            score=0.9,
        ),
        CandidateSentence(
            sid="B9:p1:s01",
            book_id="B9",
            book_title="Disallowed Book",
            page_phys=1,
            page_printed="1",
            sent_no=1,
            section="Rogue",
            block_type="body",
            text_raw="The capital of Peru is Lima and brachial plexus is unrelated.",
            text_norm="The capital of Peru is Lima and brachial plexus is unrelated.",
            score=0.95,
        ),
    ]

    # Patch LLM to emit an invented ID, a disallowed book ID, and one valid ID
    def _rogue_llm(q, marks, pool):
        return LLMSelectionSchema(
            selected_ids=["INVENTED_PARAPHRASED_TEXT", "B9:p1:s01", "B1:p1:s01"],
            insufficient=False,
        )

    sel = select_with_llm(
        "Explain brachial plexus",
        candidates=cands,
        db=db,
        line_budget=5,
        llm_caller=_rogue_llm,
    )
    assert sel.abstained is False
    assert sel.selected_sids == ["B1:p1:s01"]

    lines = assemble_lines(sel.selected_sids, db=db)
    verified = verify_all(lines, db=db)
    assert len(verified) == 1
    assert verified[0]["text"] == "The brachial plexus is formed by the anterior rami of C5 to T1."

    # If LLM marks insufficient=true, must abstain even with high-scoring candidates
    def _insufficient_llm(q, marks, pool):
        return LLMSelectionSchema(selected_ids=["B1:p1:s01"], insufficient=True)

    sel2 = select_with_llm(
        "Explain brachial plexus",
        candidates=cands,
        db=db,
        line_budget=5,
        llm_caller=_insufficient_llm,
    )
    assert sel2.abstained is True
    assert sel2.selected_sids == []
    db.close()


def test_contiguity_repair_pulls_dependent_sentence(tmp_path: Path) -> None:
    db = CorpusDB(tmp_path / "corpus.sqlite")
    _seed_verbatim_corpus(db)

    # Select s01 and s03; s02 starts with "This network..." and sits between them
    cands = [
        CandidateSentence(
            sid="B1:p1:s01",
            book_id="B1",
            book_title="Anatomy Book 1",
            page_phys=1,
            page_printed="10",
            sent_no=1,
            section="Upper Limb",
            block_type="body",
            text_raw="The brachial plexus is formed by the anterior rami of C5 to T1.",
            text_norm="The brachial plexus is formed by the anterior rami of C5 to T1.",
            score=0.9,
            prev_sid=None,
            next_sid="B1:p1:s02",
        ),
        CandidateSentence(
            sid="B1:p1:s03",
            book_id="B1",
            book_title="Anatomy Book 1",
            page_phys=1,
            page_printed="10",
            sent_no=3,
            section="Upper Limb",
            block_type="body",
            text_raw="Erb's palsy results from injury to the upper trunk of the brachial plexus.",
            text_norm="Erb's palsy results from injury to the upper trunk of the brachial plexus.",
            score=0.85,
            prev_sid="B1:p1:s02",
            next_sid=None,
        ),
    ]
    sel = select_extractive(cands, db=db, line_budget=2)
    assert sel.abstained is False
    assert sel.selected_sids == ["B1:p1:s01", "B1:p1:s02", "B1:p1:s03"]
    db.close()

"""Unit tests for Milestone 2 (chunking, indexing, hybrid retrieval, reranking)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np

from src.db import CorpusDB
from src.index.build_index import build_all_indexes
from src.ingest.chunker import chunk_book_sentences
from src.query.query_builder import build_queries, clean_question_text
from src.query.rerank import Reranker
from src.query.retrieve import HybridRetriever, reciprocal_rank_fusion


class _FakeEmbedder:
    """Deterministic bag-of-trigrams unit embedder for fast offline tests."""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        low = text.lower()
        for word in low.split():
            h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
            v[h % self.dim] += 1.0
        norm = float(np.linalg.norm(v))
        if norm > 0:
            v /= norm
        return v

    def encode_documents(
        self, texts: Sequence[str], batch_size: int = 32, show_progress: bool = False
    ) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return self._vec(query)

    def close(self) -> None:
        pass


class _FakeCrossEncoder:
    """Lexical overlap scorer mimicking a CrossEncoder for fast unit tests."""

    def predict(self, pairs, show_progress_bar: bool = False):
        scores = []
        for q, d in pairs:
            qt = set(q.lower().split())
            dt = set(d.lower().split())
            overlap = len(qt & dt)
            scores.append(overlap / max(1, len(qt)))
        return np.array(scores, dtype=np.float32)


def _seed_corpus(db: CorpusDB) -> None:
    db.init_schema()
    books = [
        ("B1", "Anatomy Book 1", "Author A"),
        ("B2", "Anatomy Book 2", "Author B"),
        ("B9", "Disallowed External Book", "Author X"),
    ]
    for bid, title, author in books:
        db.upsert_book(
            book_id=bid,
            title=title,
            author=author,
            edition="1st",
            file_path=f"/tmp/{bid}.pdf",
            sha256=f"hash_{bid}",
            n_pages=2,
            is_scanned=False,
        )

    b1_sents = [
        {
            "book_id": "B1",
            "page_phys": 1,
            "page_printed": "10",
            "sent_no": 1,
            "sid": "B1:p1:s01",
            "text_raw": "The brachial plexus is formed by the anterior rami of C5 to T1.",
            "text_norm": "The brachial plexus is formed by the anterior rami of C5 to T1.",
            "section": "Upper Limb > Brachial Plexus",
            "block_type": "body",
            "char_start": 0,
            "char_end": 64,
            "spans_pages": 0,
            "dehyphenated": 0,
            "prev_sid": None,
            "next_sid": "B1:p1:s02",
        },
        {
            "book_id": "B1",
            "page_phys": 1,
            "page_printed": "10",
            "sent_no": 2,
            "sid": "B1:p1:s02",
            "text_raw": "Its roots unite to form superior, middle, and inferior trunks.",
            "text_norm": "Its roots unite to form superior, middle, and inferior trunks.",
            "section": "Upper Limb > Brachial Plexus",
            "block_type": "body",
            "char_start": 65,
            "char_end": 127,
            "spans_pages": 0,
            "dehyphenated": 0,
            "prev_sid": "B1:p1:s01",
            "next_sid": "B1:p1:s03",
        },
        {
            "book_id": "B1",
            "page_phys": 1,
            "page_printed": "10",
            "sent_no": 3,
            "sid": "B1:p1:s03",
            "text_raw": "Erb's palsy results from injury to the upper trunk (C5, C6).",
            "text_norm": "Erb's palsy results from injury to the upper trunk (C5, C6).",
            "section": "Upper Limb > Brachial Plexus",
            "block_type": "body",
            "char_start": 128,
            "char_end": 188,
            "spans_pages": 0,
            "dehyphenated": 0,
            "prev_sid": "B1:p1:s02",
            "next_sid": "B1:p2:s01",
        },
        {
            "book_id": "B1",
            "page_phys": 2,
            "page_printed": "11",
            "sent_no": 1,
            "sid": "B1:p2:s01",
            "text_raw": "The radial nerve arises from the posterior cord of the brachial plexus.",
            "text_norm": "The radial nerve arises from the posterior cord of the brachial plexus.",
            "section": "Upper Limb > Radial Nerve",
            "block_type": "body",
            "char_start": 0,
            "char_end": 71,
            "spans_pages": 0,
            "dehyphenated": 0,
            "prev_sid": "B1:p1:s03",
            "next_sid": None,
        },
    ]

    b2_sents = [
        {
            "book_id": "B2",
            "page_phys": 1,
            "page_printed": "20",
            "sent_no": 1,
            "sid": "B2:p1:s01",
            "text_raw": "The femoral triangle is bounded superiorly by the inguinal ligament.",
            "text_norm": "The femoral triangle is bounded superiorly by the inguinal ligament.",
            "section": "Lower Limb > Femoral Triangle",
            "block_type": "body",
            "char_start": 0,
            "char_end": 68,
            "spans_pages": 0,
            "dehyphenated": 0,
            "prev_sid": None,
            "next_sid": "B2:p1:s02",
        },
        {
            "book_id": "B2",
            "page_phys": 1,
            "page_printed": "20",
            "sent_no": 2,
            "sid": "B2:p1:s02",
            "text_raw": "The medial border of the femoral triangle is formed by adductor longus.",
            "text_norm": "The medial border of the femoral triangle is formed by adductor longus.",
            "section": "Lower Limb > Femoral Triangle",
            "block_type": "body",
            "char_start": 69,
            "char_end": 140,
            "spans_pages": 0,
            "dehyphenated": 0,
            "prev_sid": "B2:p1:s01",
            "next_sid": None,
        },
    ]

    # Disallowed book B9 containing exact match for brachial plexus to verify allow-list filter
    b9_sents = [
        {
            "book_id": "B9",
            "page_phys": 1,
            "page_printed": "1",
            "sent_no": 1,
            "sid": "B9:p1:s01",
            "text_raw": "Poisoned non-designated brachial plexus sentence that must never appear.",
            "text_norm": "Poisoned non-designated brachial plexus sentence that must never appear.",
            "section": "Rogue",
            "block_type": "body",
            "char_start": 0,
            "char_end": 71,
            "spans_pages": 0,
            "dehyphenated": 0,
            "prev_sid": None,
            "next_sid": None,
        }
    ]

    for bid, sents in [("B1", b1_sents), ("B2", b2_sents), ("B9", b9_sents)]:
        db.replace_book_pages_and_sentences(
            bid,
            [{"book_id": bid, "page_phys": 1, "page_printed": "1", "raw_text": "p", "norm_text": "p"}],
            sents,
        )


def test_chunker_respects_section_boundaries() -> None:
    sents = [
        {"sid": f"B1:p1:s0{i}", "page_phys": 1, "section": "Sec A", "block_type": "body", "text_norm": f"Sentence {i}."}
        for i in range(1, 5)
    ] + [
        {"sid": "B1:p1:s05", "page_phys": 1, "section": "Sec B", "block_type": "body", "text_norm": "Different section sentence."}
    ]
    chunks = chunk_book_sentences("B1", sents)
    assert len(chunks) >= 2
    for c in chunks:
        sids = c["sentence_ids"]
        # Ensure Sec A and Sec B sentences are never mixed in the same chunk
        assert not ("B1:p1:s01" in sids and "B1:p1:s05" in sids)


def test_query_builder_and_rrf() -> None:
    cleaned = clean_question_text("Q.3 Explain brachial plexus with a neat diagram. [5 marks]")
    assert "brachial plexus" in cleaned.lower()
    assert "marks" not in cleaned.lower()

    qb = build_queries("Q.3 Explain brachial plexus with a neat diagram. [5 marks]")
    assert "brachial" in [k.lower() for k in qb.keywords]
    assert len(qb.variants) >= 1

    fused = reciprocal_rank_fusion([["c1", "c2"], ["c2", "c3"]], k=60)
    assert fused["c2"] > fused["c1"]
    assert fused["c2"] > fused["c3"]


def test_build_retrieve_rerank_and_closed_corpus(tmp_path: Path) -> None:
    db = CorpusDB(tmp_path / "corpus.sqlite")
    _seed_corpus(db)

    qdrant_dir = tmp_path / "qdrant"
    bm25_dir = tmp_path / "bm25"
    embedder = _FakeEmbedder(dim=768)

    summary = build_all_indexes(
        db=db,
        embedder=embedder,
        qdrant_path=qdrant_dir,
        bm25_dir=bm25_dir,
    )
    # B9 must not be indexed because it is not in ALLOWED_BOOKS
    assert summary.n_books == 2
    assert summary.qdrant_chunk_count == summary.n_chunks
    assert summary.qdrant_sentence_count == summary.n_sentences

    with HybridRetriever(
        db=db,
        embedder=embedder,
        qdrant_path=qdrant_dir,
        bm25_dir=bm25_dir,
        allowed_books={"B1", "B2"},
    ) as retriever:
        chunks = retriever.retrieve_chunks("Explain brachial plexus and Erb's palsy [5 marks]")
        assert len(chunks) >= 1
        assert all(c.book_id in {"B1", "B2"} for c in chunks)
        assert any("B1:p1:s01" in c.sentence_ids for c in chunks)

        reranker = Reranker()
        reranker._model = _FakeCrossEncoder()
        top_chunks = reranker.rerank_chunks("brachial plexus", chunks, keep_k=2)
        candidates = reranker.expand_and_score_sentences(
            "brachial plexus", top_chunks, db=db, neighbour_window=1
        )
        assert len(candidates) >= 1
        assert all(c.book_id in {"B1", "B2"} for c in candidates)
        assert any(c.sid == "B1:p1:s01" for c in candidates)

    db.close()

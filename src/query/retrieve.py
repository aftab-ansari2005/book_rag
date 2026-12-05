"""Hybrid retrieval (Qdrant dense + bm25s sparse + RRF + per-book coverage) (Step 8.2)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import bm25s
import numpy as np
from qdrant_client import QdrantClient, models

from src.config import settings
from src.db import CorpusDB
from src.index.embed import Embedder
from src.query.query_builder import BuiltQueries, build_queries


@dataclass
class RetrievedChunk:
    """A retrieved passage chunk with fused RRF score and provenance."""

    cid: str
    book_id: str
    page_start: int
    page_end: int
    section: str
    sentence_ids: List[str]
    text_norm: str
    rrf_score: float
    sources: List[str] = field(default_factory=list)


def reciprocal_rank_fusion(
    ranked_lists: Iterable[List[str]],
    k: int = 60,
) -> Dict[str, float]:
    """Compute Reciprocal Rank Fusion scores: sum_i 1 / (k + rank_i(d))."""
    scores: Dict[str, float] = defaultdict(float)
    for rlist in ranked_lists:
        for rank, item_id in enumerate(rlist, start=1):
            scores[item_id] += 1.0 / (k + rank)
    return dict(scores)


class HybridRetriever:
    """Book-filtered dense (Qdrant) + sparse (bm25s) hybrid retriever with RRF."""

    def __init__(
        self,
        db: Optional[CorpusDB] = None,
        embedder: Optional[Embedder] = None,
        qdrant_path: Optional[Path] = None,
        bm25_dir: Optional[Path] = None,
        allowed_books: Optional[Set[str]] = None,
    ) -> None:
        self._own_db = db is None
        self._own_embedder = embedder is None
        self.db = db or CorpusDB()
        self.embedder = embedder or Embedder()
        self.qdrant_path = Path(qdrant_path or settings.qdrant_path)
        self.bm25_dir = Path(bm25_dir or settings.bm25_dir)
        self.allowed_books = set(allowed_books or settings.allowed_books)

        self.qc = QdrantClient(path=str(self.qdrant_path))
        self._bm25_chunks: Optional[bm25s.BM25] = None
        self._chunk_mask: Optional[np.ndarray] = None

    def close(self) -> None:
        self.qc.close()
        if self._own_db:
            self.db.close()
        if self._own_embedder:
            self.embedder.close()

    def __enter__(self) -> "HybridRetriever":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _load_bm25_chunks(self) -> bm25s.BM25:
        if self._bm25_chunks is None:
            chunks_dir = self.bm25_dir / "chunks"
            self._bm25_chunks = bm25s.BM25.load(
                str(chunks_dir), load_corpus=True, mmap=False, show_progress=False
            )
            corpus = self._bm25_chunks.corpus or []
            self._chunk_mask = np.array(
                [1.0 if doc.get("book_id") in self.allowed_books else 0.0 for doc in corpus],
                dtype=np.float32,
            )
        return self._bm25_chunks

    def _dense_search_chunks(
        self,
        query_text: str,
        limit: int,
        book_ids: Optional[Set[str]] = None,
    ) -> List[str]:
        target_books = sorted((book_ids or self.allowed_books) & self.allowed_books)
        if not target_books:
            return []
        flt = models.Filter(
            must=[
                models.FieldCondition(
                    key="book_id", match=models.MatchAny(any=target_books)
                )
            ]
        )
        qv = self.embedder.encode_query(query_text).tolist()
        resp = self.qc.query_points(
            collection_name="chunks",
            query=qv,
            query_filter=flt,
            limit=limit,
            with_payload=True,
        )
        return [
            pt.payload["cid"]
            for pt in resp.points
            if pt.payload and pt.payload.get("book_id") in self.allowed_books
        ]

    def _sparse_search_chunks(
        self,
        query_text: str,
        limit: int,
    ) -> List[str]:
        bm25 = self._load_bm25_chunks()
        num_docs = bm25.scores["num_docs"]
        if num_docs == 0:
            return []
        q_tokens = bm25s.tokenize([query_text], stopwords="en", show_progress=False)
        if not q_tokens.ids or len(q_tokens.ids[0]) == 0:
            return []
        k = min(limit, num_docs)
        docs, scores = bm25.retrieve(
            q_tokens,
            k=k,
            weight_mask=self._chunk_mask,
            show_progress=False,
        )
        cids: List[str] = []
        for doc, sc in zip(docs[0], scores[0]):
            if float(sc) <= 0.0:
                continue
            if doc.get("book_id") in self.allowed_books:
                cids.append(doc["cid"])
        return cids

    def retrieve_chunks(
        self,
        question: str,
        built: Optional[BuiltQueries] = None,
        top_k: Optional[int] = None,
        per_book_min: int = 2,
        use_llm_expansion: bool = False,
    ) -> List[RetrievedChunk]:
        """Run multi-variant hybrid retrieval with RRF and guaranteed per-book coverage."""
        top_k = top_k or settings.topk_after_rrf
        qb = built or build_queries(question, use_llm_expansion=use_llm_expansion)
        queries = qb.variants or [qb.cleaned_query]

        ranked_lists: List[List[str]] = []
        cid_sources: Dict[str, Set[str]] = defaultdict(set)

        for q_variant in queries:
            d_hits = self._dense_search_chunks(q_variant, limit=settings.topk_dense)
            s_hits = self._sparse_search_chunks(q_variant, limit=settings.topk_bm25)
            if d_hits:
                ranked_lists.append(d_hits)
                for cid in d_hits:
                    cid_sources[cid].add("dense")
            if s_hits:
                ranked_lists.append(s_hits)
                for cid in s_hits:
                    cid_sources[cid].add("bm25")

        # Per-book dense coverage so a single larger book never drowns out others (§8.2)
        if per_book_min > 0:
            for bid in sorted(self.allowed_books):
                b_hits = self._dense_search_chunks(
                    qb.cleaned_query, limit=per_book_min, book_ids={bid}
                )
                if b_hits:
                    ranked_lists.append(b_hits)
                    for cid in b_hits:
                        cid_sources[cid].add(f"book:{bid}")

        if not ranked_lists:
            return []

        fused_scores = reciprocal_rank_fusion(ranked_lists, k=60)
        ordered_cids = [
            cid for cid, _ in sorted(fused_scores.items(), key=lambda x: -x[1])
        ][:top_k]

        # Also ensure top per-book chunks are included even if global RRF cut them off
        chunk_rows = self.db.fetch_chunks(ordered_cids)
        by_cid = {r["cid"]: r for r in chunk_rows if r["book_id"] in self.allowed_books}

        if per_book_min > 0:
            counts_by_book: Dict[str, int] = defaultdict(int)
            for cid in ordered_cids:
                if cid in by_cid:
                    counts_by_book[by_cid[cid]["book_id"]] += 1

            extra_cids: List[str] = []
            for bid in sorted(self.allowed_books):
                if counts_by_book[bid] >= per_book_min:
                    continue
                b_hits = self._dense_search_chunks(
                    qb.cleaned_query, limit=per_book_min, book_ids={bid}
                )
                for cid in b_hits:
                    if cid not in by_cid and counts_by_book[bid] < per_book_min:
                        extra_cids.append(cid)
                        fused_scores.setdefault(cid, 1e-4)
                        cid_sources[cid].add(f"book:{bid}")
                        counts_by_book[bid] += 1

            if extra_cids:
                for r in self.db.fetch_chunks(extra_cids):
                    if r["book_id"] in self.allowed_books:
                        by_cid[r["cid"]] = r
                ordered_cids.extend(c for c in extra_cids if c in by_cid)

        results: List[RetrievedChunk] = []
        for cid in ordered_cids:
            row = by_cid.get(cid)
            if not row:
                continue
            results.append(
                RetrievedChunk(
                    cid=row["cid"],
                    book_id=row["book_id"],
                    page_start=row["page_start"],
                    page_end=row["page_end"],
                    section=row["section"],
                    sentence_ids=row["sentence_ids"],
                    text_norm=row["text_norm"],
                    rrf_score=fused_scores.get(cid, 0.0),
                    sources=sorted(cid_sources.get(cid, set())),
                )
            )
        return results

"""Build Qdrant dense indexes, BM25 sparse indexes, and SQLite chunks (Phase 2)."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import bm25s
from loguru import logger
from qdrant_client import QdrantClient, models

from src.config import settings
from src.db import CorpusDB
from src.index.embed import Embedder
from src.ingest.chunker import chunk_book_sentences

COLLECTION_NAMES = ("chunks", "sentences", "figures")


@dataclass
class IndexSummary:
    """Summary of built indexes and sanity checks."""

    n_books: int
    n_chunks: int
    n_sentences: int
    zero_sentence_pages: List[str] = field(default_factory=list)
    qdrant_chunk_count: int = 0
    qdrant_sentence_count: int = 0
    qdrant_figure_count: int = 0


def point_uuid(item_id: str) -> str:
    """Deterministic UUIDv5 from a string ID (cid/sid/fid) for Qdrant local mode."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, item_id))


def _recreate_collection(qc: QdrantClient, name: str, vector_size: int) -> None:
    if qc.collection_exists(name):
        qc.delete_collection(name)
    qc.create_collection(
        collection_name=name,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE,
        ),
    )
    qc.create_payload_index(
        collection_name=name,
        field_name="book_id",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )


def _upsert_batches(
    qc: QdrantClient,
    collection_name: str,
    ids: List[str],
    vectors: Any,
    payloads: List[Dict[str, Any]],
    batch_size: int = 256,
) -> None:
    total = len(ids)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        points = [
            models.PointStruct(
                id=point_uuid(ids[i]),
                vector=vectors[i].tolist(),
                payload=payloads[i],
            )
            for i in range(start, end)
        ]
        qc.upsert(collection_name=collection_name, points=points)


def _build_bm25_index(
    texts: List[str],
    corpus_meta: List[Dict[str, Any]],
    out_dir: Path,
) -> None:
    """Tokenize, index, and persist a bm25s index along with item metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenized = bm25s.tokenize(texts, stopwords="en", show_progress=False)
    retriever = bm25s.BM25(corpus=corpus_meta)
    retriever.index(tokenized, show_progress=False)
    retriever.save(str(out_dir), corpus=corpus_meta, show_progress=False)


def build_all_indexes(
    db: Optional[CorpusDB] = None,
    embedder: Optional[Embedder] = None,
    qdrant_path: Optional[Path] = None,
    bm25_dir: Optional[Path] = None,
    batch_size: int = 32,
    include_sentence_dense: bool = True,
) -> IndexSummary:
    """Chunk all allowed books, embed chunks & sentences, and build Qdrant + BM25 indexes."""
    own_db = db is None
    own_embedder = embedder is None
    target_db = db or CorpusDB()
    target_embedder = embedder or Embedder()
    q_path = Path(qdrant_path or settings.qdrant_path)
    b_dir = Path(bm25_dir or settings.bm25_dir)
    q_path.mkdir(parents=True, exist_ok=True)
    b_dir.mkdir(parents=True, exist_ok=True)

    try:
        target_db.init_schema()
        books = [
            b for b in target_db.list_books() if b["book_id"] in settings.allowed_books
        ]
        if not books:
            raise RuntimeError("No allowed books registered in SQLite. Run ingest-book first.")

        all_chunks: List[Dict[str, Any]] = []
        all_sentences: List[Dict[str, Any]] = []
        all_figures: List[Dict[str, Any]] = []
        zero_pages: List[str] = []

        for b in books:
            bid = b["book_id"]
            sents = target_db.get_book_sentences(bid)
            chunks = chunk_book_sentences(bid, sents)
            target_db.replace_book_chunks(bid, chunks)
            figs = target_db.list_book_figures(bid)
            all_chunks.extend(chunks)
            all_sentences.extend(sents)
            all_figures.extend(figs)
            zero_pages.extend(
                f"{bid}:p{p}" for p in target_db.get_zero_sentence_pages(bid)
            )
            logger.info(
                "Book {} -> {} sentences, {} chunks",
                bid,
                len(sents),
                len(chunks),
            )

        qc = QdrantClient(path=str(q_path))
        try:
            for cname in COLLECTION_NAMES:
                _recreate_collection(qc, cname, settings.embed_dim)

            if all_chunks:
                chunk_texts = [c["text_norm"] for c in all_chunks]
                chunk_vecs = target_embedder.encode_documents(
                    chunk_texts, batch_size=batch_size, show_progress=True
                )
                chunk_payloads = [
                    {
                        "cid": c["cid"],
                        "book_id": c["book_id"],
                        "page_start": c["page_start"],
                        "page_end": c["page_end"],
                        "section": c["section"],
                        "sentence_ids": json.loads(c["sentence_ids"]),
                    }
                    for c in all_chunks
                ]
                _upsert_batches(
                    qc,
                    "chunks",
                    [c["cid"] for c in all_chunks],
                    chunk_vecs,
                    chunk_payloads,
                )
                _build_bm25_index(
                    chunk_texts,
                    [
                        {
                            "cid": c["cid"],
                            "book_id": c["book_id"],
                            "page_start": c["page_start"],
                            "page_end": c["page_end"],
                            "section": c["section"],
                            "sentence_ids": json.loads(c["sentence_ids"]),
                        }
                        for c in all_chunks
                    ],
                    b_dir / "chunks",
                )

            if all_sentences:
                sent_texts = [s["text_norm"] or s["text_raw"] for s in all_sentences]
                if include_sentence_dense:
                    sent_vecs = target_embedder.encode_documents(
                        sent_texts, batch_size=batch_size, show_progress=True
                    )
                    sent_payloads = [
                        {
                            "sid": s["sid"],
                            "book_id": s["book_id"],
                            "page_phys": s["page_phys"],
                            "page_printed": s["page_printed"],
                            "section": s["section"],
                            "block_type": s["block_type"],
                        }
                        for s in all_sentences
                    ]
                    _upsert_batches(
                        qc,
                        "sentences",
                        [s["sid"] for s in all_sentences],
                        sent_vecs,
                        sent_payloads,
                    )
                _build_bm25_index(
                    sent_texts,
                    [
                        {
                            "sid": s["sid"],
                            "book_id": s["book_id"],
                            "page_phys": s["page_phys"],
                            "page_printed": s["page_printed"],
                            "section": s["section"],
                            "block_type": s["block_type"],
                        }
                        for s in all_sentences
                    ],
                    b_dir / "sentences",
                )

            if all_figures:
                fig_texts = [
                    " ".join(
                        part
                        for part in (
                            f.get("fig_label") or "",
                            f.get("caption") or "",
                            f.get("section") or "",
                            f.get("vlm_desc") or "",
                        )
                        if part
                    ).strip()
                    or f["fid"]
                    for f in all_figures
                ]
                fig_vecs = target_embedder.encode_documents(
                    fig_texts, batch_size=batch_size, show_progress=True
                )
                fig_payloads = [
                    {
                        "fid": f["fid"],
                        "book_id": f["book_id"],
                        "page_phys": f["page_phys"],
                        "page_printed": f["page_printed"],
                        "fig_label": f["fig_label"],
                        "section": f["section"],
                    }
                    for f in all_figures
                ]
                _upsert_batches(
                    qc,
                    "figures",
                    [f["fid"] for f in all_figures],
                    fig_vecs,
                    fig_payloads,
                )

            q_chunk_cnt = qc.count("chunks", exact=True).count
            q_sent_cnt = qc.count("sentences", exact=True).count
            q_fig_cnt = qc.count("figures", exact=True).count
        finally:
            qc.close()

        return IndexSummary(
            n_books=len(books),
            n_chunks=len(all_chunks),
            n_sentences=len(all_sentences),
            zero_sentence_pages=zero_pages,
            qdrant_chunk_count=q_chunk_cnt,
            qdrant_sentence_count=q_sent_cnt,
            qdrant_figure_count=q_fig_cnt,
        )
    finally:
        if own_db:
            target_db.close()
        if own_embedder:
            target_embedder.close()

"""Cross-encoder chunk reranking and sentence-level candidate scoring (Steps 8.3–8.4)."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Tuple

from loguru import logger
import torch
from sentence_transformers import CrossEncoder

from src.config import settings
from src.db import CorpusDB
from src.query.retrieve import RetrievedChunk


@dataclass
class CandidateSentence:
    """A candidate sentence scored by the cross-encoder for downstream selection."""

    sid: str
    book_id: str
    book_title: str
    page_phys: int
    page_printed: Optional[str]
    sent_no: int
    section: str
    block_type: str
    text_raw: str
    text_norm: str
    score: float
    prev_sid: Optional[str] = None
    next_sid: Optional[str] = None


_FRONTMATTER_TOC_RE = re.compile(
    r"(?:^\s*(?:Competency:\s*)?[A-Z]{2}\d+\.\d+\b|\s+\d+\s+\d+\s*$)",
    re.I,
)
_ROMAN_PAGE_RE = re.compile(r"^[ivxlcdm]+$", re.I)


def _is_non_answer_boilerplate(row: Dict) -> bool:
    """Filter out TOC / Competency syllabus rows and front-matter index lines."""
    txt = (row.get("text_raw") or "").strip()
    if not txt:
        return True
    if _FRONTMATTER_TOC_RE.match(txt):
        return True
    pp = (row.get("page_printed") or "").strip()
    if pp and _ROMAN_PAGE_RE.match(pp) and re.search(r"\d+\s*$", txt):
        return True
    return False


class Reranker:
    """Lazy-loading cross-encoder reranker for chunks and expanded sentences."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name or settings.rerank_model
        self.device = device or settings.device
        self._model: Optional[CrossEncoder] = None

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            logger.info("Loading cross-encoder '{}' on device='{}'", self.model_name, self.device)
            try:
                self._model = CrossEncoder(
                    self.model_name,
                    device=self.device,
                    local_files_only=True,
                    activation_fn=torch.nn.Sigmoid(),
                )
            except Exception:
                self._model = CrossEncoder(
                    self.model_name,
                    device=self.device,
                    activation_fn=torch.nn.Sigmoid(),
                )
        return self._model

    def rerank_chunks(
        self,
        question: str,
        chunks: List[RetrievedChunk],
        keep_k: Optional[int] = None,
    ) -> List[Tuple[RetrievedChunk, float]]:
        """Score and keep top-k passage chunks using the cross-encoder."""
        if not chunks:
            return []
        keep = keep_k or settings.topk_rerank_keep
        pairs = [(question, c.text_norm) for c in chunks]
        scores = self.model.predict(pairs, show_progress_bar=False)
        ranked = sorted(
            zip(chunks, [float(s) for s in scores]),
            key=lambda x: -x[1],
        )
        return ranked[:keep]

    def expand_and_score_sentences(
        self,
        question: str,
        top_chunks: List[Tuple[RetrievedChunk, float]],
        db: CorpusDB,
        neighbour_window: Optional[int] = None,
    ) -> List[CandidateSentence]:
        """Expand top chunks with ±neighbour_window sentences and score each sentence."""
        if not top_chunks:
            return []
        window = settings.neighbour_window if neighbour_window is None else neighbour_window

        seed_sids: List[str] = []
        seen_seed = set()
        for chunk, _ in top_chunks:
            for sid in chunk.sentence_ids:
                if sid not in seen_seed:
                    seen_seed.add(sid)
                    seed_sids.append(sid)

        expanded_rows = db.fetch_sentences_with_neighbours(seed_sids, window=window)
        # Filter to allowed books and exclude footnotes, headings, and TOC/competency lines
        filtered: List[Dict] = [
            r
            for r in expanded_rows
            if r["book_id"] in settings.allowed_books
            and r.get("block_type", "body") not in ("footnote", "heading")
            and not _is_non_answer_boilerplate(r)
        ]
        if not filtered:
            return []

        pairs = [(question, r["text_norm"] or r["text_raw"]) for r in filtered]
        scores = self.model.predict(pairs, show_progress_bar=False)

        candidates = [
            CandidateSentence(
                sid=r["sid"],
                book_id=r["book_id"],
                book_title=r["book_title"],
                page_phys=r["page_phys"],
                page_printed=r["page_printed"],
                sent_no=r["sent_no"],
                section=r["section"],
                block_type=r["block_type"],
                text_raw=r["text_raw"],
                text_norm=r["text_norm"],
                score=float(sc),
                prev_sid=r["prev_sid"],
                next_sid=r["next_sid"],
            )
            for r, sc in zip(filtered, scores)
        ]
        candidates.sort(key=lambda c: -c.score)
        return candidates

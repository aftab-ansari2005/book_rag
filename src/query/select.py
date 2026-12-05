"""Verbatim sentence selectors (Mode A extractive + Mode B ID-only LLM) and abstention gate."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from loguru import logger
from pydantic import BaseModel, Field

from src.config import settings
from src.db import CorpusDB
from src.query.rerank import CandidateSentence

_DEPENDENT_START_RE = re.compile(
    r"^(?:This|It|These|Those|They|However|Thus|Therefore|Hence|Moreover|Furthermore|Additionally|Such)\b"
)
_LIST_LEAD_RE = re.compile(r"(?::\s*$|\b(?:following\s+are|as\s+follows|consists?\s+of)\b)", re.I)

SELECTOR_SYSTEM_PROMPT = """You are a line selector. You receive a question and numbered sentences copied from textbooks.
Choose ONLY the sentences that directly answer the question.
Rules: output sentence IDs only. Never write, rewrite, summarise or add any text.
If none answer the question, set insufficient=true. Do not use outside knowledge."""


class LLMSelectionSchema(BaseModel):
    """Constrained JSON schema for Mode B ID-only sentence selection (§9)."""

    selected_ids: List[str] = Field(
        default_factory=list,
        description="IDs of sentences that directly answer the question, in reading order",
    )
    insufficient: bool = Field(
        default=False,
        description="true if the provided sentences do not answer the question",
    )


@dataclass
class SelectionResult:
    """Output of the abstention gate + sentence selector."""

    abstained: bool
    selected_sids: List[str]
    reason: str = ""


def should_abstain(candidates: List[CandidateSentence]) -> bool:
    """Abstention gate (§8.5): abstain if top score or top-3 average is too low."""
    if not candidates:
        return True
    sorted_scores = sorted((c.score for c in candidates), reverse=True)
    best = sorted_scores[0]
    top3_avg = sum(sorted_scores[:3]) / min(3, len(sorted_scores))
    return best < settings.min_score or top3_avg < settings.min_avg_top3


def _token_set(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard_sim(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _apply_mmr(
    pool: List[CandidateSentence],
    budget: int,
    lam: float,
) -> List[CandidateSentence]:
    """Maximal Marginal Relevance selection over pre-scored candidate sentences."""
    if not pool or budget <= 0:
        return []

    tokens_by_sid = {c.sid: _token_set(c.text_norm or c.text_raw) for c in pool}
    # Normalize relevance scores to [0, 1] inside the pool so lambda balances cleanly
    max_sc = max(c.score for c in pool)
    min_sc = min(c.score for c in pool)
    span = max(max_sc - min_sc, 1e-6)
    norm_rel = {c.sid: (c.score - min_sc) / span for c in pool}

    remaining = list(pool)
    selected: List[CandidateSentence] = []

    while remaining and len(selected) < budget:
        best_cand = None
        best_mmr = float("-inf")
        for cand in remaining:
            rel = norm_rel[cand.sid]
            if not selected:
                max_sim = 0.0
            else:
                c_toks = tokens_by_sid[cand.sid]
                max_sim = max(
                    _jaccard_sim(c_toks, tokens_by_sid[s.sid]) for s in selected
                )
            mmr = lam * rel - (1.0 - lam) * max_sim
            if mmr > best_mmr:
                best_mmr = mmr
                best_cand = cand

        if best_cand is None:
            break
        selected.append(best_cand)
        remaining.remove(best_cand)

    return selected


def _repair_contiguity(
    selected: List[CandidateSentence],
    db: CorpusDB,
    max_total: int,
) -> List[str]:
    """Apply contiguity repair (§9 Mode A step 5) and sort in reading order."""
    if not selected:
        return []

    by_sid: Dict[str, CandidateSentence] = {c.sid: c for c in selected}
    # Sort current selection in reading order
    ordered = sorted(
        by_sid.values(),
        key=lambda c: (c.book_id, c.page_phys, c.sent_no),
    )
    selected_ids: Set[str] = {c.sid for c in ordered}
    extra_ids: List[str] = []

    # 1. Bridge 1-sentence gaps where the middle sentence starts with a dependent reference
    for i in range(len(ordered) - 1):
        a, b = ordered[i], ordered[i + 1]
        if a.next_sid and b.prev_sid and a.next_sid == b.prev_sid and a.next_sid not in selected_ids:
            mid_rows = db.fetch_sentences([a.next_sid])
            if mid_rows and _DEPENDENT_START_RE.match(mid_rows[0]["text_raw"].strip()):
                extra_ids.append(a.next_sid)
                selected_ids.add(a.next_sid)

    # 2. Pull immediate list items if a selected sentence ends with a list lead-in
    for c in ordered:
        if len(selected_ids) >= max_total + 4:
            break
        if _LIST_LEAD_RE.search(c.text_raw.strip()):
            cur_next = c.next_sid
            hops = 0
            while cur_next and hops < 6:
                rows = db.fetch_sentences([cur_next])
                if not rows:
                    break
                nxt = rows[0]
                if nxt.get("block_type") != "list":
                    break
                if cur_next not in selected_ids:
                    extra_ids.append(cur_next)
                    selected_ids.add(cur_next)
                cur_next = nxt.get("next_sid")
                hops += 1

    all_rows = db.fetch_sentences(list(selected_ids))
    # Enforce allowed books and reading order
    valid_rows = [r for r in all_rows if r["book_id"] in settings.allowed_books]
    valid_rows.sort(key=lambda r: (r["book_id"], r["page_phys"], r["sent_no"]))
    return [r["sid"] for r in valid_rows]


def select_extractive(
    candidates: List[CandidateSentence],
    db: CorpusDB,
    line_budget: int,
) -> SelectionResult:
    """Mode A: Pure extractive selector (threshold + MMR + contiguity repair)."""
    if should_abstain(candidates):
        return SelectionResult(
            abstained=True,
            selected_sids=[],
            reason="Top candidate scores below abstention threshold.",
        )

    above = [c for c in candidates if c.score >= settings.sent_threshold]
    if not above:
        return SelectionResult(
            abstained=True,
            selected_sids=[],
            reason="No candidate sentences met SENT_THRESHOLD.",
        )

    picked = _apply_mmr(above, budget=line_budget, lam=settings.mmr_lambda)
    repaired_sids = _repair_contiguity(picked, db=db, max_total=line_budget)
    if not repaired_sids:
        return SelectionResult(abstained=True, selected_sids=[], reason="Empty selection.")
    return SelectionResult(abstained=False, selected_sids=repaired_sids)


def _call_hosted_selector_llm(
    question: str,
    marks: Optional[int],
    candidates: List[CandidateSentence],
) -> LLMSelectionSchema:
    """Call hosted OpenAI-compatible API with strict JSON schema output (IDs only)."""
    if not settings.llm_api_key:
        raise RuntimeError("LLM_API_KEY is not configured for Mode B selector.")

    from openai import OpenAI

    client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
    user_msg = (
        f"Question: {question}\n"
        f"Marks: {marks if marks is not None else 'unspecified'}\n"
        "Sentences:\n"
        + "\n".join(f"[{c.sid}] {c.text_raw}" for c in candidates)
    )

    try:
        resp = client.beta.chat.completions.parse(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            seed=42,
            messages=[
                {"role": "system", "content": SELECTOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            response_format=LLMSelectionSchema,
        )
        parsed = resp.choices[0].message.parsed
        if parsed is not None:
            return parsed
    except Exception:
        # Fallback for OpenAI-compatible providers that support json_object but not beta.parse
        pass

    resp = client.chat.completions.create(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        seed=42,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    SELECTOR_SYSTEM_PROMPT
                    + '\nRespond ONLY with JSON matching: {"selected_ids": ["..."], "insufficient": false}'
                ),
            },
            {"role": "user", "content": user_msg},
        ],
    )
    content = resp.choices[0].message.content or "{}"
    return LLMSelectionSchema.model_validate_json(content)


def select_with_llm(
    question: str,
    candidates: List[CandidateSentence],
    db: CorpusDB,
    line_budget: int,
    marks: Optional[int] = None,
    llm_caller=None,
) -> SelectionResult:
    """Mode B: LLM acts strictly as an ID-only selector with hard code guards."""
    if should_abstain(candidates):
        return SelectionResult(
            abstained=True,
            selected_sids=[],
            reason="Top candidate scores below abstention threshold.",
        )

    pool = candidates[:40]
    pool_by_sid: Dict[str, CandidateSentence] = {c.sid: c for c in pool}
    caller = llm_caller or _call_hosted_selector_llm

    try:
        sel: LLMSelectionSchema = caller(question, marks, pool)
    except Exception as exc:
        logger.warning("Mode B LLM selector failed ({}); falling back to Mode A extractive.", exc)
        return select_extractive(candidates, db=db, line_budget=line_budget)

    if sel.insufficient:
        return SelectionResult(
            abstained=True,
            selected_sids=[],
            reason="Selector marked candidate sentences insufficient.",
        )

    # Hard guards (§9): drop unknown/invented IDs and cross-check lower score bound
    lower_bound = settings.sent_threshold - 0.15
    valid_sids: List[str] = []
    seen = set()
    for sid in sel.selected_ids:
        if sid in seen:
            continue
        cand = pool_by_sid.get(sid)
        if cand is None:
            logger.warning("Dropped unknown/invented sid from LLM selector: {}", sid)
            continue
        if cand.book_id not in settings.allowed_books:
            continue
        if cand.score < lower_bound:
            logger.warning("Dropped low-score sid {} (score={:.3f})", sid, cand.score)
            continue
        seen.add(sid)
        valid_sids.append(sid)

    if not valid_sids:
        return SelectionResult(
            abstained=True,
            selected_sids=[],
            reason="No valid candidate IDs survived selector hard guards.",
        )

    valid_sids = valid_sids[:line_budget]
    rows = db.fetch_sentences(valid_sids)
    rows.sort(key=lambda r: (r["book_id"], r["page_phys"], r["sent_no"]))
    return SelectionResult(abstained=False, selected_sids=[r["sid"] for r in rows])


def select_sentences(
    question: str,
    candidates: List[CandidateSentence],
    db: CorpusDB,
    line_budget: int,
    marks: Optional[int] = None,
    mode: Optional[str] = None,
    llm_caller=None,
) -> SelectionResult:
    """Dispatch to Mode A ('extractive') or Mode B ('llm') sentence selector."""
    active_mode = (mode or settings.selector_mode).lower()
    if active_mode == "llm":
        return select_with_llm(
            question=question,
            candidates=candidates,
            db=db,
            line_budget=line_budget,
            marks=marks,
            llm_caller=llm_caller,
        )
    return select_extractive(candidates=candidates, db=db, line_budget=line_budget)

"""Gold-set evaluation harness measuring all success criteria (§14.1–14.2)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import typer

from src.config import settings
from src.db import CorpusDB
from src.query.pipeline import answer_question
from src.query.rerank import Reranker
from src.query.retrieve import HybridRetriever
from src.query.verify import verify_line

app = typer.Typer(help="Evaluate Book-Grounded PYQ RAG against a gold JSONL set")


@dataclass
class EvalMetrics:
    total_questions: int
    closed_corpus_rate: float
    verbatim_rate: float
    abstention_accuracy: float
    sentence_precision: float
    sentence_recall: float
    sentence_f1: float
    diagram_page_precision: float
    diagram_page_recall: float
    avg_latency_sec: float


def load_gold_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def evaluate_gold_set(
    gold_items: List[Dict[str, Any]],
    db: CorpusDB,
    retriever: HybridRetriever,
    reranker: Reranker,
    mode: Optional[str] = None,
) -> EvalMetrics:
    """Run pipeline across gold PYQs and compute §14.2 metrics."""
    total = len(gold_items)
    if total == 0:
        raise ValueError("Gold set is empty.")

    total_lines = 0
    allowed_lines = 0
    verbatim_lines = 0

    abstain_total = 0
    abstain_correct = 0

    tp_sent = 0
    fp_sent = 0
    fn_sent = 0

    tp_diag_pages = 0
    fp_diag_pages = 0
    fn_diag_pages = 0

    latencies: List[float] = []

    for item in gold_items:
        t0 = time.perf_counter()
        res = answer_question(
            question=item["question"],
            db=db,
            retriever=retriever,
            reranker=reranker,
            qid=item.get("qid", "Q1"),
            marks=item.get("marks"),
            mode=mode,
        )
        latencies.append(time.perf_counter() - t0)

        for ln in res.lines:
            total_lines += 1
            if ln["book_id"] in settings.allowed_books:
                allowed_lines += 1
            page_txt = db.get_page_text(ln["book_id"], ln["page_physical"])
            nxt_txt = db.get_page_text(ln["book_id"], ln["page_physical"] + 1)
            if verify_line(ln["text"], page_txt) or verify_line(ln["text"], page_txt + " " + nxt_txt):
                verbatim_lines += 1

        answerable = bool(item.get("answerable", True))
        if not answerable:
            abstain_total += 1
            if res.status == "not_found":
                abstain_correct += 1
        else:
            gold_sids = set(item.get("gold_sids", []))
            pred_sids = {ln["sid"] for ln in res.lines}
            if gold_sids:
                tp_sent += len(pred_sids & gold_sids)
                fp_sent += len(pred_sids - gold_sids)
                fn_sent += len(gold_sids - pred_sids)

            gold_diag = {(d["book_id"], int(d["page_physical"])) for d in item.get("gold_diagram_pages", [])}
            pred_diag = {(d["book_id"], int(d["page_physical"])) for d in res.diagrams}
            if gold_diag or pred_diag:
                tp_diag_pages += len(pred_diag & gold_diag)
                fp_diag_pages += len(pred_diag - gold_diag)
                fn_diag_pages += len(gold_diag - pred_diag)

    prec = tp_sent / max(1, tp_sent + fp_sent)
    rec = tp_sent / max(1, tp_sent + fn_sent)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    d_prec = tp_diag_pages / max(1, tp_diag_pages + fp_diag_pages)
    d_rec = tp_diag_pages / max(1, tp_diag_pages + fn_diag_pages)

    return EvalMetrics(
        total_questions=total,
        closed_corpus_rate=(allowed_lines / total_lines) if total_lines else 1.0,
        verbatim_rate=(verbatim_lines / total_lines) if total_lines else 1.0,
        abstention_accuracy=(abstain_correct / abstain_total) if abstain_total else 1.0,
        sentence_precision=prec,
        sentence_recall=rec,
        sentence_f1=f1,
        diagram_page_precision=d_prec,
        diagram_page_recall=d_rec,
        avg_latency_sec=sum(latencies) / len(latencies),
    )


@app.command()
def main(
    gold_path: Path = typer.Option(Path("eval/gold_pyqs.jsonl"), "--gold", "-g"),
    mode: Optional[str] = typer.Option(None, "--mode"),
) -> None:
    """Run evaluation on a gold JSONL file and print all §14.2 metrics."""
    items = load_gold_jsonl(gold_path)
    with CorpusDB() as db, HybridRetriever(db=db) as retriever:
        reranker = Reranker()
        m = evaluate_gold_set(items, db=db, retriever=retriever, reranker=reranker, mode=mode)
    typer.echo(json.dumps(m.__dict__, indent=2))


if __name__ == "__main__":
    app()

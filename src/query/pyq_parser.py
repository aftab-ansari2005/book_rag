"""PYQ parsing, question type classification, and marks-to-line-budget mapping (Phase 3)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pymupdf

from src.config import settings

_MARKS_RE = re.compile(
    r"(?:\[\s*(\d{1,2})\s*(?:marks?|m)?\s*\]|\(\s*(\d{1,2})\s*(?:marks?|m)\s*\))",
    re.I,
)
_QID_PREFIX_RE = re.compile(r"^\s*(?:Q\.?\s*(\d+|[IVX]+)[.)]?|(\d+|[IVX]+)[.)])\s*", re.I)

_DIAGRAM_RE = re.compile(
    r"\b(?:diagram|draw|sketch|illustrate|label(?:led|ed)?|neat\s+figure|figure)\b",
    re.I,
)
_DEFINE_RE = re.compile(r"^\s*(?:define|what\s+is|what\s+are|state)\b", re.I)
_DIFF_RE = re.compile(r"\b(?:differentiate|compare|distinguish|contrast)\b", re.I)
_DERIVE_RE = re.compile(r"\b(?:derive|prove|show\s+that)\b", re.I)
_LIST_RE = re.compile(r"\b(?:list|enumerate|name\s+the\s+(?:types|parts|branches|muscles|nerves))\b", re.I)
_NUMERICAL_RE = re.compile(r"\b(?:calculate|compute|find\s+the\s+value|solve)\b", re.I)
_MCQ_RE = re.compile(r"\(\s*[A-D]\s*\).*\(\s*[A-D]\s*\)", re.S)


@dataclass
class ParsedQuestion:
    """Structured metadata parsed from a single PYQ string."""

    qid: str
    text: str
    marks: Optional[int]
    qtype: str
    needs_diagram: bool
    line_budget: int


def extract_marks(text: str) -> Optional[int]:
    """Extract numeric marks if present in the question text."""
    m = _MARKS_RE.search(text)
    if not m:
        return None
    val = m.group(1) or m.group(2)
    return int(val) if val else None


def classify_question(text: str) -> tuple[str, bool]:
    """Rule-based question classifier matching implementation.md §7.3."""
    needs_diagram = bool(_DIAGRAM_RE.search(text))
    if _MCQ_RE.search(text):
        return "mcq", needs_diagram
    if _DIFF_RE.search(text):
        return "differentiate", needs_diagram
    if _DERIVE_RE.search(text):
        return "derive", needs_diagram
    if _NUMERICAL_RE.search(text):
        return "numerical", needs_diagram
    if _DEFINE_RE.search(text):
        return "define", needs_diagram
    if _LIST_RE.search(text):
        return "list", needs_diagram
    return "explain", needs_diagram


def compute_line_budget(marks: Optional[int], qtype: str) -> int:
    """Determine maximum sentence count from marks table (§15) and question type (§7.3)."""
    if marks is not None:
        if marks in settings.line_budget:
            return settings.line_budget[marks]
        # Nearest configured marks key
        nearest = min(settings.line_budget.keys(), key=lambda k: abs(k - marks))
        return settings.line_budget[nearest]

    defaults_by_type = {
        "mcq": 2,
        "define": 2,
        "list": 8,
        "differentiate": 10,
        "derive": 10,
        "numerical": 8,
        "explain": 8,
    }
    return defaults_by_type.get(qtype, 8)


def parse_question(raw_text: str, qid: str = "Q1", marks: Optional[int] = None) -> ParsedQuestion:
    """Parse question text, marks, type, diagram requirement, and sentence budget."""
    cleaned = raw_text.strip()
    m = _QID_PREFIX_RE.match(cleaned)
    resolved_qid = qid
    if m and qid == "Q1":
        q_num = m.group(1) or m.group(2)
        if q_num:
            resolved_qid = f"Q{q_num}"

    resolved_marks = marks if marks is not None else extract_marks(cleaned)
    qtype, needs_diagram = classify_question(cleaned)
    budget = compute_line_budget(resolved_marks, qtype)

    return ParsedQuestion(
        qid=resolved_qid,
        text=cleaned,
        marks=resolved_marks,
        qtype=qtype,
        needs_diagram=needs_diagram,
        line_budget=budget,
    )


_PAPER_SPLIT_RE = re.compile(
    r"(?:^|\n)\s*(?:Q\.?\s*(\d+|[IVX]+)[.)]?|\((\d+)\)|(\d+)[.)])\s+",
    re.M,
)


def split_pyq_questions(raw_text: str) -> List[ParsedQuestion]:
    """Split a multi-question PYQ paper string into ParsedQuestion items (§7.2)."""
    matches = list(_PAPER_SPLIT_RE.finditer(raw_text))
    if not matches:
        stripped = raw_text.strip()
        return [parse_question(stripped, qid="Q1")] if stripped else []

    questions: List[ParsedQuestion] = []
    for idx, m in enumerate(matches):
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
        chunk = raw_text[start:end].strip()
        if not chunk:
            continue
        qnum = m.group(1) or m.group(2) or m.group(3) or str(idx + 1)
        questions.append(parse_question(chunk, qid=f"Q{qnum}"))
    return questions


def parse_pyq_paper(pdf_path: Path) -> List[ParsedQuestion]:
    """Extract text from a digital PYQ paper PDF and split into ParsedQuestion items."""
    with pymupdf.open(pdf_path) as doc:
        full_text = "\n".join(page.get_text("text") for page in doc)
    return split_pyq_questions(full_text)

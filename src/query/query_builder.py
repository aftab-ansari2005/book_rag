"""PYQ query cleaning, key-term extraction, and optional LLM query expansion (Step 8.1)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from loguru import logger

from src.config import settings

_BOILERPLATE_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"q\.?\s*\d+[.)]?\s*|"
    r"(?:define|explain|describe|discuss|elaborate\s+on|write\s+(?:a\s+)?short\s+notes?\s+on|"
    r"what\s+(?:is|are)\s+(?:meant\s+by)?|differentiate\s+between|distinguish\s+between|"
    r"compare\s+and\s+contrast|compare|enumerate|list(?:\s+out)?|name|state|derive|prove|"
    r"show\s+that|illustrate|draw\s+(?:a\s+)?(?:neat\s+)?(?:labeled\s+)?diagram\s+(?:of|for)?|"
    r"with\s+(?:a\s+)?neat\s+diagram\s*,?\s*explain)\s+"
    r")+",
    re.I,
)
_MARKS_SUFFIX_RE = re.compile(
    r"(?:\[\s*\d+\s*(?:marks?|m)?\s*\]|\(\s*\d+\s*(?:marks?|m)?\s*\))\s*$",
    re.I,
)
_DIAGRAM_TAIL_RE = re.compile(
    r"\bwith\s+(?:a\s+)?(?:neat\s+)?(?:labelled|labeled)?\s*(?:diagram|figure|sketch)s?\b",
    re.I,
)
_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for", "with",
    "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "between", "about", "into", "through", "during", "before", "after", "above",
    "below", "what", "which", "who", "whom", "whose", "how", "why", "when", "where",
    "explain", "define", "describe", "discuss", "write", "short", "note", "notes",
    "neat", "diagram", "figure", "draw", "sketch", "give", "example", "examples",
    "detail", "details", "briefly", "suitable",
}


@dataclass
class BuiltQueries:
    """Retrieval query variants derived from a single PYQ."""

    raw_question: str
    cleaned_query: str
    keywords: List[str]
    variants: List[str] = field(default_factory=list)


def clean_question_text(question: str) -> str:
    """Strip marks annotations and instructional boilerplate for search."""
    q = _MARKS_SUFFIX_RE.sub("", question.strip()).strip()
    q = _BOILERPLATE_PREFIX_RE.sub("", q).strip()
    q = _DIAGRAM_TAIL_RE.sub("", q).strip(" ,.;:?-")
    return re.sub(r"\s+", " ", q).strip() or question.strip()


def extract_key_terms(question: str) -> List[str]:
    """Extract content terms / noun-like tokens for sparse BM25 boosting."""
    cleaned = clean_question_text(question)
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9'\-]{1,}", cleaned)
    seen = set()
    terms: List[str] = []
    for tok in tokens:
        low = tok.lower().strip("'-")
        if len(low) < 2 or low in _STOPWORDS or low in seen:
            continue
        seen.add(low)
        terms.append(tok)
    return terms


def load_glossary(glossary_path: Optional[str] = None) -> Dict[str, str]:
    """Load optional domain glossary JSON for retrieval-side abbreviation expansion."""
    path = settings.data_dir / "glossary.json" if glossary_path is None else settings.root_dir / glossary_path
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {str(k).lower(): str(v) for k, v in data.items()}
    except Exception as exc:
        logger.warning("Failed to load glossary {}: {}", path, exc)
        return {}


def _llm_expand_queries(question: str, n_variants: int = 2) -> List[str]:
    """Generate retrieval-only search paraphrases via hosted OpenAI-compatible API."""
    if not settings.llm_api_key:
        return []
    try:
        from openai import OpenAI

        client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
        resp = client.chat.completions.create(
            model=settings.llm_model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Generate concise textbook search queries (synonyms / anatomical or "
                        "technical terms) for finding passages that answer the question. "
                        'Return JSON: {"queries": ["..."]}. Never answer the question.'
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {question}\nGenerate up to {n_variants} search queries.",
                },
            ],
        )
        raw = resp.choices[0].message.content or "{}"
        parsed = json.loads(raw)
        queries = parsed.get("queries", [])
        return [str(q).strip() for q in queries if str(q).strip()][:n_variants]
    except Exception as exc:
        logger.warning("LLM query expansion skipped due to error: {}", exc)
        return []


def build_queries(
    question: str,
    use_llm_expansion: bool = False,
    glossary: Optional[Dict[str, str]] = None,
) -> BuiltQueries:
    """Build cleaned query, extracted keywords, and expansion variants for retrieval."""
    cleaned = clean_question_text(question)
    keywords = extract_key_terms(question)

    variants: List[str] = []
    seen = set()

    def _add(q: str) -> None:
        norm = re.sub(r"\s+", " ", q).strip()
        if norm and norm.lower() not in seen:
            seen.add(norm.lower())
            variants.append(norm)

    _add(cleaned)
    if keywords:
        _add(" ".join(keywords))

    gloss = glossary if glossary is not None else load_glossary()
    if gloss:
        expanded_tokens = [gloss.get(tok.lower(), tok) for tok in cleaned.split()]
        _add(" ".join(expanded_tokens))

    if use_llm_expansion:
        for v in _llm_expand_queries(cleaned):
            _add(v)

    return BuiltQueries(
        raw_question=question.strip(),
        cleaned_query=cleaned,
        keywords=keywords,
        variants=variants,
    )

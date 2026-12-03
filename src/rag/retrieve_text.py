"""Query-text helpers shared by retrieval and reranking."""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "can",
        "could",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "of",
        "on",
        "or",
        "shall",
        "should",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "those",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)


def fts_query(text: str) -> str | None:
    """Turn free text into a safe FTS5 query: quoted terms joined by OR.

    Only letters and digits survive, so user input can never inject FTS operators
    (AND, NEAR, quotes, parentheses, column filters). Stop words are dropped.
    """
    seen: dict[str, None] = {}
    for t in _WORD.findall(text.lower()):
        if t in STOPWORDS or (len(t) < 2 and not t.isdigit()):
            continue
        seen.setdefault(t)
    if not seen:
        return None
    return " OR ".join(f'"{t}"' for t in seen)

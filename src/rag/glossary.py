"""Acronyms: expand them in questions, and mine them from the documents themselves.

Documents define their own abbreviations ("Harbour Review Board (HRB)"). Mining those definitions
means the glossary is rebuilt from whatever documents are loaded, so swapping the knowledge base
needs no hand-written, topic-specific rules. Manual entries can add or override.
"""

from __future__ import annotations

import re
from collections import Counter

_MINOR = frozenset({"of", "and", "for", "the", "in", "on", "to", "a", "an", "&", "de", "la"})
_TOKEN = re.compile(r"[A-Za-z0-9]+(?:['\u2019-][A-Za-z0-9]+)*")
# "Full Name (ACR)"  and  "ACR (Full Name)"
_FULL_THEN_ACR = re.compile(r"([^()]{4,160}?)\s*\(\s*([A-Z][A-Za-z0-9&-]{1,10})s?\s*\)")
_ACR_THEN_FULL = re.compile(r"\b([A-Z][A-Z0-9&-]{1,9})\s*\(\s*([^()]{5,120}?)\s*\)")
_ENTRY_KEY = re.compile(r"^[A-Za-z][A-Za-z0-9&-]{1,15}$")
MAX_ENTRIES = 500


def _initials_match(acronym: str, phrase: str) -> bool:
    words = _TOKEN.findall(phrase)
    if len(words) < 2:
        return False
    acr = re.sub(r"[^A-Z0-9]", "", acronym.upper())
    significant = "".join(w[0].upper() for w in words if w.lower() not in _MINOR)
    everything = "".join(w[0].upper() for w in words)
    return acr in (significant, everything)


def _clean_phrase(words: list[str]) -> str:
    while words and words[0].lower() in _MINOR:
        words = words[1:]
    return " ".join(words)


def mine_acronyms(texts: list[str]) -> dict[str, str]:
    """Find definitions of the form "Full Name (ABC)" or "ABC (Full Name)".

    A candidate is accepted only if the acronym's letters are the initials of the phrase, which
    rules out almost every parenthetical that is not a definition. If an acronym is defined more
    than once, the most frequent definition wins.
    """
    found: dict[str, Counter[str]] = {}

    def record(acr: str, phrase: str) -> None:
        found.setdefault(acr, Counter())[phrase] += 1

    for text in texts:
        flat = re.sub(r"\s+", " ", text)
        for m in _FULL_THEN_ACR.finditer(flat):
            acr = m.group(2)
            words = _TOKEN.findall(m.group(1))
            for n in range(2, min(len(words), 9) + 1):  # shortest suffix of words that fits
                phrase = _clean_phrase(words[-n:])
                if phrase and _initials_match(acr, phrase) and len(phrase) >= len(acr) + 3:
                    record(acr, phrase)
                    break
        for m in _ACR_THEN_FULL.finditer(flat):
            acr, phrase = m.group(1), _clean_phrase(_TOKEN.findall(m.group(2)))
            if phrase and _initials_match(acr, phrase):
                record(acr, phrase)
    return {acr: c.most_common(1)[0][0] for acr, c in found.items()}


def validate_entries(entries: dict[str, str]) -> dict[str, str]:
    """Check manual glossary entries; returns a cleaned copy or raises ValueError."""
    if len(entries) > MAX_ENTRIES:
        raise ValueError(f"A glossary can hold at most {MAX_ENTRIES} entries.")
    clean: dict[str, str] = {}
    for k, v in entries.items():
        k, v = k.strip(), " ".join(str(v).split())
        if not _ENTRY_KEY.match(k):
            raise ValueError(f"Invalid abbreviation: {k!r}.")
        if not 3 <= len(v) <= 200 or any(ord(ch) < 32 for ch in v):
            raise ValueError(f"The meaning of {k} must be 3 to 200 characters.")
        clean[k] = v
    return clean


def _acronym_pattern(acr: str) -> re.Pattern[str]:
    flags = re.IGNORECASE if len(acr) >= 3 else 0  # "IT" must not match the word "it"
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(acr)}(?![A-Za-z0-9])", flags)


def expand_query(query: str, glossary: dict[str, str]) -> tuple[str, list[dict[str, str]]]:
    """Add the other form of any known abbreviation: BRSR -> its full name, and the reverse.

    The original wording is kept in front, so nothing the user typed is lost.
    """
    low = query.casefold()
    extras: list[str] = []
    applied: list[dict[str, str]] = []
    for acr, phrase in glossary.items():
        if _acronym_pattern(acr).search(query):
            if phrase.casefold() not in low:
                extras.append(phrase)
                applied.append({"matched": acr, "added": phrase})
        elif phrase.casefold() in low:
            extras.append(acr)
            applied.append({"matched": phrase, "added": acr})
    return (f"{query} {' '.join(extras)}" if extras else query), applied

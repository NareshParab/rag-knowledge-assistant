"""Check every claim the model made against the evidence it was given. No model involved.

A claim is kept only if all of these hold:

1. it cites at least one evidence label that exists;
2. its quote (if required, and when given) appears verbatim in a cited passage;
3. every number in the claim appears in the cited passages;
4. enough of the claim's content words appear in the cited passages. With a verified quote the
   bar is low (the quote already anchors the claim; this only catches a claim unrelated to it);
   without a quote it is high.

Everything else is removed and counted. This is what turns "the model says so" into "the source
says so", and it is why a made-up quote or a wrong number cannot reach the user.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field

from rag.retrieve_text import STOPWORDS

MAX_CLAIM_CHARS = 700
MIN_QUOTE_SEGMENT = 8
MAX_ANCHORED_WORDS = 8
MIN_QUOTE_TERMS = 2

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}  # fmt: skip
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_LABEL_NUMBER = re.compile(r"\b[A-Z](\d{1,2})\b")  # "P4", "S2", "Q3": a label that holds a number
_LABELLED = re.compile(
    r"\b(scope|principle|category|categories|section|part|annex|schedule|article|step|phase|tier"
    r"|level|class|type|group|chapter|clause|table|figure|iso|gri)\s+(\d{1,3})\b"
)
_URL = re.compile(r"(?:https?://|ftp://|www\.)[^\s<>\"')\]]+", re.I)
_MARKUP = re.compile(r"!\[|\]\(|</?[a-z!][^>]*>", re.I)
_WORD = re.compile(r"[a-z0-9]+")
_QUOTE_SPLIT = re.compile(r"…|\.\.\.")


def normalize(text: str) -> str:
    """Make quote matching tolerant of typography, not of wording."""
    t = (
        text.replace("\u2018", "'").replace("\u2019", "'")
        .replace("\u201c", '"').replace("\u201d", '"')
        .replace("\u2013", "-").replace("\u2014", "-").replace("\u00ad", "")
        .replace("\u00a0", " ").replace("\u202f", " ").replace("\u2009", " ").replace("\u2011", "-")
    )  # fmt: skip
    return re.sub(r"\s+", " ", t).strip().casefold()


def numbers_in(text: str) -> set[str]:
    out = {m.group(0).replace(",", "").rstrip(".") for m in _NUMBER.finditer(text)}
    out |= {m.group(1) for m in _LABEL_NUMBER.finditer(text)}
    for w in _WORD.findall(text.lower()):
        if w in _NUMBER_WORDS:
            out.add(str(_NUMBER_WORDS[w]))
    return out


_TECHNICAL = re.compile(r"\b(?:[A-Z]{2,6}[a-z]?|[A-Za-z]+\d[A-Za-z0-9]*)\b")


def _stems(text: str) -> set[str]:
    """Comparable words. Acronyms and codes (GWP, CH4, SBTi) count: in this domain they carry most
    of the meaning, and they are shorter than the cut-off for ordinary words."""
    out = {
        w[:5]
        for w in _WORD.findall(text.lower())
        if len(w) >= 4 and w not in STOPWORDS and not w.isdigit()
    }
    out |= {m.group(0).lower() for m in _TECHNICAL.finditer(text)}
    return out


@dataclass
class RawClaim:
    text: str
    evidence: list[str]
    quote: str | None = None


@dataclass
class VerifiedClaim:
    text: str
    labels: list[str]
    quote: str | None


@dataclass
class Verification:
    kept: list[VerifiedClaim] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)  # reasons only: never claim text
    removed_debug: list[tuple[str, str, str]] = field(default_factory=list)  # reason, claim, quote


def _quote_ok(quote: str, haystacks: list[str]) -> bool:
    segments = [s.strip(" .\"'") for s in _QUOTE_SPLIT.split(normalize(quote))]
    segments = [s for s in segments if s]
    if not segments or max(len(s) for s in segments) < MIN_QUOTE_SEGMENT:
        return False
    return all(any(s in h for h in haystacks) for s in segments if len(s) >= MIN_QUOTE_SEGMENT)


def _drop(result: Verification, reason: str, claim: RawClaim) -> None:
    result.removed.append(reason)
    result.removed_debug.append((reason, claim.text, claim.quote or ""))


def verify_claims(
    claims: list[RawClaim],
    evidence: dict[str, str],
    *,
    require_quote: bool = True,
    min_overlap: float = 0.6,
    min_overlap_quoted: float = 0.35,
    question: str = "",
) -> Verification:
    result = Verification()
    asked = {m.groups() for m in _LABELLED.finditer(normalize(question))}
    for claim in claims:
        text = " ".join(claim.text.split())
        if not text:
            _drop(result, "empty_claim", claim)
            continue
        if len(text) > MAX_CLAIM_CHARS:
            _drop(result, "claim_too_long", claim)
            continue
        labels = [lab for lab in dict.fromkeys(claim.evidence) if lab in evidence]
        if not labels:
            _drop(result, "no_valid_citation" if claim.evidence else "no_citation", claim)
            continue
        cited = [evidence[lab] for lab in labels]
        cited_norm = [normalize(c) for c in cited]

        # the prompt shows the model escaped text ("S&amp;P"), so models sometimes copy it that way
        quote = " ".join(html.unescape(claim.quote).split()) if claim.quote else None
        if quote:
            if not _quote_ok(quote, cited_norm):
                _drop(result, "quote_not_found", claim)
                continue
        elif require_quote:
            _drop(result, "quote_missing", claim)
            continue

        # "Scope 3" in the question and in the claim is a name the user supplied, not a new fact
        own = [m for m in _LABELLED.finditer(normalize(text)) if m.groups() in asked]
        stripped = normalize(text)
        for m in reversed(own):
            stripped = stripped[: m.start(2)] + stripped[m.end(2) :]
        # Links and markup are a way to smuggle data out through a rendered answer, so a claim
        # may only carry a link that its own source contains, and never markup.
        if _MARKUP.search(text):
            _drop(result, "markup_in_claim", claim)
            continue
        urls = [u.rstrip(".,;:").casefold() for u in _URL.findall(text)]
        if urls and not all(any(u in c for c in cited_norm) for u in urls):
            _drop(result, "url_not_supported", claim)
            continue

        claim_numbers = {n for n in _NUMBER.findall(stripped)}
        if claim_numbers:
            supported = numbers_in(" ".join(cited))
            if any(n.replace(",", "").rstrip(".") not in supported for n in claim_numbers):
                _drop(result, "number_not_supported", claim)
                continue

        claim_stems = _stems(text)
        # A short claim built around checked numbers and a verified quote ("1 kWh equals 3.6 MJ" for
        # the quote "1 kWh = 3.6 MJ") has little vocabulary to compare, and the numbers anchor it.
        anchored = bool(quote and claim_numbers and len(text.split()) <= MAX_ANCHORED_WORDS)
        # Or: the verified quote itself carries every number in the claim and at least two of its
        # key terms ("GWP of methane in AR5 is approximately 28" for "GWP (AR5): CH4 = 28"). The
        # words around such a claim cannot add a fact: numbers and key terms are all in the quote.
        if quote and claim_numbers and not anchored:
            quote_stems = _stems(quote)
            in_quote = numbers_in(quote)
            anchored = (
                all(n.replace(",", "").rstrip(".") in in_quote for n in claim_numbers)
                and len(claim_stems & quote_stems) >= MIN_QUOTE_TERMS
            )
        if claim_stems and not anchored:
            evidence_stems = _stems(" ".join(cited))
            needed = min_overlap_quoted if quote else min_overlap
            if len(claim_stems & evidence_stems) / len(claim_stems) < needed:
                _drop(result, "low_overlap", claim)
                continue

        result.kept.append(VerifiedClaim(text, labels, quote))
    return result

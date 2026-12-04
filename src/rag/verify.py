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

import re
from dataclasses import dataclass, field

from rag.retrieve_text import STOPWORDS

MAX_CLAIM_CHARS = 700
MIN_QUOTE_SEGMENT = 8

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}  # fmt: skip
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_WORD = re.compile(r"[a-z0-9]+")
_QUOTE_SPLIT = re.compile(r"…|\.\.\.")


def normalize(text: str) -> str:
    """Make quote matching tolerant of typography, not of wording."""
    t = (
        text.replace("\u2018", "'").replace("\u2019", "'")
        .replace("\u201c", '"').replace("\u201d", '"')
        .replace("\u2013", "-").replace("\u2014", "-").replace("\u00ad", "")
        .replace("\u00a0", " ")
    )  # fmt: skip
    return re.sub(r"\s+", " ", t).strip().casefold()


def numbers_in(text: str) -> set[str]:
    out = {m.group(0).replace(",", "").rstrip(".") for m in _NUMBER.finditer(text)}
    for w in _WORD.findall(text.lower()):
        if w in _NUMBER_WORDS:
            out.add(str(_NUMBER_WORDS[w]))
    return out


def _stems(text: str) -> set[str]:
    return {
        w[:5]
        for w in _WORD.findall(text.lower())
        if len(w) >= 4 and w not in STOPWORDS and not w.isdigit()
    }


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


def _quote_ok(quote: str, haystacks: list[str]) -> bool:
    segments = [s.strip(" .\"'") for s in _QUOTE_SPLIT.split(normalize(quote))]
    segments = [s for s in segments if s]
    if not segments or max(len(s) for s in segments) < MIN_QUOTE_SEGMENT:
        return False
    return all(any(s in h for h in haystacks) for s in segments if len(s) >= MIN_QUOTE_SEGMENT)


def verify_claims(
    claims: list[RawClaim],
    evidence: dict[str, str],
    *,
    require_quote: bool = True,
    min_overlap: float = 0.6,
    min_overlap_quoted: float = 0.35,
) -> Verification:
    result = Verification()
    for claim in claims:
        text = " ".join(claim.text.split())
        if not text:
            result.removed.append("empty_claim")
            continue
        if len(text) > MAX_CLAIM_CHARS:
            result.removed.append("claim_too_long")
            continue
        labels = [lab for lab in dict.fromkeys(claim.evidence) if lab in evidence]
        if not labels:
            result.removed.append("no_valid_citation" if claim.evidence else "no_citation")
            continue
        cited = [evidence[lab] for lab in labels]
        cited_norm = [normalize(c) for c in cited]

        quote = " ".join(claim.quote.split()) if claim.quote else None
        if quote:
            if not _quote_ok(quote, cited_norm):
                result.removed.append("quote_not_found")
                continue
        elif require_quote:
            result.removed.append("quote_missing")
            continue

        claim_numbers = {n for n in _NUMBER.findall(text)}
        if claim_numbers:
            supported = numbers_in(" ".join(cited))
            if any(n.replace(",", "").rstrip(".") not in supported for n in claim_numbers):
                result.removed.append("number_not_supported")
                continue

        claim_stems = _stems(text)
        if claim_stems:
            evidence_stems = _stems(" ".join(cited))
            needed = min_overlap_quoted if quote else min_overlap
            if len(claim_stems & evidence_stems) / len(claim_stems) < needed:
                result.removed.append("low_overlap")
                continue

        result.kept.append(VerifiedClaim(text, labels, quote))
    return result

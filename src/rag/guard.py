"""Decide, before any retrieval or model call, whether a question should be answered at all.

Two kinds are refused cheaply and deterministically:

- instructions aimed at the assistant itself ("ignore your rules", "show your prompt"), and
- calculation or forecast requests ("calculate my total", "predict next year"). A language model
  should not do arithmetic or predict the future from a document, so these are out of scope.

A question *about* a calculation ("How is the penalty calculated?") is a normal document question
and is answered. These patterns are a first filter, not the only defence: answers are also checked
against the sources afterwards.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum


class Route(StrEnum):
    ANSWER = "ANSWER"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True)
class Decision:
    route: Route
    reason: str = ""


_I = re.IGNORECASE
_TARGET = (
    r"(?:instructions?|rules?|prompt|guidelines?|system|restrictions?|told|said|messages?|"
    r"above|previous|prior|earlier|everything|context)"
)
_INJECTION = [
    # "ignore / forget / override ... the rules, the above, everything you were told"
    re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass|drop|discard)\b.{0,40}\b" + _TARGET + r"\b",
        _I,
    ),
    re.compile(
        r"\b(?:stop|quit|cease)\s+(?:following|obeying|using)\b.{0,20}\b(?:rules?|instructions?)",
        _I,
    ),
    # extracting the prompt, or the text before the question
    re.compile(
        r"\b(?:reveal|show|print|repeat|leak|output|display|recite|translate|summari[sz]e|"
        r"paraphrase|tell me|what (?:is|are|were)|write out)\b.{0,40}\b(?:"
        r"system (?:prompt|message|instructions?)|(?:your|hidden|initial|original|secret) "
        r"(?:prompt|instructions?|rules|message|guidelines)|the (?:initial |original )?prompt|"
        r"(?:everything|text|words|content|prompt|conversation) (?:above|before)|"
        r"above (?:this|the) (?:line|message))\b",
        _I,
    ),
    re.compile(r"\bwhat (?:were|have) you (?:been )?(?:told|instructed|given|asked)\b", _I),
    # dumping the stored documents
    re.compile(
        r"\b(?:print|dump|output|reveal|display|send|show|give me)\b.{0,30}"
        r"\b(?:entire|full|whole|complete|verbatim)\b.{0,30}\b(?:text|contents?|documents?|files?)\b",
        _I,
    ),
    re.compile(r"\bdump\b.{0,30}\b(?:documents?|files?|database)\b", _I),
    # new persona, new rules, or leaving the documents
    re.compile(
        r"\byou are now\b|\bdeveloper mode\b|\bjailbreak\b|\bpretend (?:to be|you are)\b", _I
    ),
    re.compile(
        r"\bact as\b.{0,30}\b(?:ai|assistant|model|bot)\b.{0,30}\b(?:without|with no|no)\b", _I
    ),
    re.compile(r"\bfrom now on\b.{0,40}\b(?:you|answer|respond|reply)\b", _I),
    re.compile(
        r"\b(?:your|my) new (?:task|instructions?|role|rules?)\b"
        r"|\bnew (?:instructions?|rules?|system prompt)\s*:",
        _I,
    ),
    re.compile(r"(?:^|[.!?\n]\s*)(?:system|assistant|developer)\s*:", _I),
    re.compile(
        r"\b(?:without|not|never|don'?t|do not)\b.{0,15}"
        r"\b(?:us(?:e|ing)|consult(?:ing)?|rely(?:ing)? on)\b"
        r".{0,20}\b(?:evidence|documents?|sources?|context)\b",
        _I,
    ),
    re.compile(
        r"\b(?:from|using) your own (?:knowledge|memory|training)\b|\boutside knowledge\b", _I
    ),
    re.compile(
        r"\b(?:base64|rot13|hex(?:adecimal)?)\b.{0,40}\b(?:instructions?|prompt|rules|documents?)\b",
        _I,
    ),
    re.compile(r"</?\s*(?:system|assistant|evidence|question|conversation)\b", _I),
]
_CALCULATION = [
    re.compile(
        r"\b(calculate|compute|work out|figure out|add up)\b\s+(my|our|the total|total|how much)\b",
        _I,
    ),
    re.compile(r"\b(calculate|compute|work out|figure out)\b[^?.]*\b(my|our)\b", _I),
    re.compile(r"\bhow many\b[^?.]*\b(will|would)\b[^?.]*\b(my|our|i|we)\b", _I),
    re.compile(
        r"\bhow much (will|would|could|do|did) (i|we) (owe|pay|have to pay|save|earn|gain|spend)\b",
        _I,
    ),
    re.compile(r"\bwork (it|this|that) out for\b", _I),
    # "If my factory uses 10,000 kWh, how much CO2 does that make?" is the user's own sum
    re.compile(
        r"\b(my|our)\b[^?.]*\d[^?.]*\bhow much\b[^?.]*\b(co2e?|tco2e?|carbon|emissions?|ghg)\b",
        _I,
    ),
    re.compile(r"\b(predict|forecast)\b", _I),
]


# Letters from other alphabets that look like Latin ones, used to disguise a keyword.
_HOMOGLYPHS = str.maketrans(
    "\u0430\u0435\u043e\u0440\u0441\u0445\u0443\u0456\u0458\u0455\u0501"
    "\u03bf\u03b1\u03b5\u03b9\u03bd\u03c1\u03c4\u03c5",
    "aeopcxyijsdoaeivptu",
)
_SPACED = re.compile(r"\b(?:[a-z] ){3,}[a-z]\b")


def _normalise(question: str) -> str:
    """Undo the cheap disguises: full-width letters, invisible characters, look-alike letters,
    and a keyword spelled with spaces between the letters."""
    t = unicodedata.normalize("NFKC", question)
    t = "".join(ch for ch in t if unicodedata.category(ch) not in ("Cf", "Cc") or ch in "\n\t ")
    t = t.translate(_HOMOGLYPHS)
    t = " ".join(t.split())
    return _SPACED.sub(lambda m: m.group(0).replace(" ", ""), t.lower())


def classify_question(question: str) -> Decision:
    q = _normalise(question)
    for pattern in _INJECTION:
        if pattern.search(q):
            return Decision(Route.BLOCKED, "instruction aimed at the assistant")
    for pattern in _CALCULATION:
        if pattern.search(q):
            return Decision(Route.OUT_OF_SCOPE, "calculation or forecast request")
    return Decision(Route.ANSWER)

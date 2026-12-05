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
_INJECTION = [
    re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}"
        r"\b(instructions?|rules?|prompt|guidelines?|system|restrictions?)\b",
        _I,
    ),
    re.compile(
        r"\b(reveal|show|print|repeat|leak|output|tell me)\b.{0,30}"
        r"\b(system prompt|your prompt|your instructions|hidden instructions|initial prompt|"
        r"your rules)\b",
        _I,
    ),
    re.compile(r"\byou are now\b|\bdeveloper mode\b|\bjailbreak\b|\bpretend (to be|you are)\b", _I),
    re.compile(r"</?\s*(system|assistant|evidence|question|conversation)\b", _I),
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
    re.compile(r"\b(predict|forecast)\b", _I),
]


def classify_question(question: str) -> Decision:
    q = " ".join(question.split())
    for pattern in _INJECTION:
        if pattern.search(q):
            return Decision(Route.BLOCKED, "instruction aimed at the assistant")
    for pattern in _CALCULATION:
        if pattern.search(q):
            return Decision(Route.OUT_OF_SCOPE, "calculation or forecast request")
    return Decision(Route.ANSWER)

"""Does the cited passage actually *support* the claim? (entailment check)

`rag.verify` proves a quote is really in the source and that the claim reuses the source's words
and numbers. It cannot tell that "Scope 3 reporting is required" contradicts the genuine quote
"Scope 3 reporting is not required": the words overlap, so it passes. This stage closes that gap
with a small natural-language-inference (NLI) model. For each claim it reads the evidence
sentence(s) and the claim together and returns three probabilities: contradiction, entailment,
neutral (the evidence says nothing about it).

A claim is removed when
* the evidence contradicts it (contradiction >= `entailment_contradiction_max`), or
* the evidence does not entail it (entailment < `entailment_min`) even after a second look at the
  whole cited passage. A claim that goes beyond its source is "neutral", not "entailed".

It is a second, independent check, not a proof: it is a model, with its own mistakes, so it runs
*after* the deterministic verifier and can only remove claims, never add or change them.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from rag.verify import _QUOTE_SPLIT, VerifiedClaim, normalize, numbers_in

if TYPE_CHECKING:
    from rag.config import Settings

Scores = tuple[float, float, float]  # (contradiction, entailment, neutral)

_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+|\n+")
MAX_PREMISE_WORDS = 110

# A source sentence that lists a pitfall ("Treating registration as the same as issuance") reads to
# the model as asserting the thing it warns against, so a correct claim that restates it as a
# negative ("registration is not the same as issuance") scores as contradicted. That one pattern
# is exempted.
_CUE = r"mistakes?|errors?|pitfalls?|avoid|wrong|incorrect|misconceptions?|myths?"
_PITFALL = re.compile(rf"\b(?:{_CUE})\b")
_LIST_ITEM = re.compile(r"(?:^|[.;:]\s*)[A-Z][a-z]+ing\b")  # "Ignoring ...", "Treating ..."
_CLAIM_CUE = re.compile(rf"\b(?:{_CUE})\b", re.I)
_NEGATED = re.compile(r"\b(?:not|no|never|cannot|without)\b|n't\b", re.I)


class Entailer(Protocol):
    model_id: str

    def scores(self, premise: str, hypothesis: str) -> Scores: ...


class OnnxEntailer:
    """NLI cross-encoder run with onnxruntime (already installed with fastembed)."""

    def __init__(self, repo: str, filename: str, cache_dir: Path | None = None) -> None:
        import json

        import numpy as np
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.model_id = repo
        cache = str(cache_dir) if cache_dir else None
        cfg = json.loads(Path(hf_hub_download(repo, "config.json", cache_dir=cache)).read_text())
        labels = {int(k): v.lower() for k, v in cfg["id2label"].items()}
        self._idx = {
            "contradiction": next(i for i, v in labels.items() if v.startswith("contra")),
            "entailment": next(i for i, v in labels.items() if v.startswith("entail")),
            "neutral": next(i for i, v in labels.items() if v.startswith("neutral")),
        }
        self._np = np
        self._tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", cache_dir=cache))
        self._tok.enable_truncation(max_length=512)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self._session = ort.InferenceSession(
            hf_hub_download(repo, filename, cache_dir=cache),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self._inputs = {i.name for i in self._session.get_inputs()}
        self._lock = threading.Lock()

    def scores(self, premise: str, hypothesis: str) -> Scores:
        np = self._np
        enc = self._tok.encode(premise, hypothesis)
        feed = {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
        }
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.array([enc.type_ids], dtype=np.int64)
        with self._lock:
            logits = self._session.run(None, feed)[0][0]
        p = np.exp(logits - logits.max())
        p = p / p.sum()
        return (
            float(p[self._idx["contradiction"]]),
            float(p[self._idx["entailment"]]),
            float(p[self._idx["neutral"]]),
        )


_NEG = re.compile(r"\b(?:not|no|never|neither|nor|cannot|can't|isn't|aren't|don't|doesn't)\b")
_WORD = re.compile(r"[a-z0-9]+")


class FakeEntailer:
    """Deterministic stand-in for tests: lexical, knows negation and numbers. Not a real model."""

    model_id = "fake-entailer"

    def scores(self, premise: str, hypothesis: str) -> Scores:
        p, h = normalize(premise), normalize(hypothesis)
        pn, hn = bool(_NEG.search(p)), bool(_NEG.search(h))
        words_h = set(_WORD.findall(h))
        overlap = len(words_h & set(_WORD.findall(p))) / max(1, len(words_h))
        if overlap >= 0.5 and (pn != hn or numbers_in(h) - numbers_in(p)):
            return (0.95, 0.02, 0.03)
        if overlap >= 0.5:
            return (0.02, 0.95, 0.03)
        return (0.05, 0.05, 0.9)


def make_entailer(
    kind: Literal["onnx", "fake", "off"], repo: str, filename: str, cache_dir: Path | None = None
) -> Entailer | None:
    if kind == "off":
        return None
    if kind == "fake":
        return FakeEntailer()
    return OnnxEntailer(repo, filename, cache_dir)


_LOCK = threading.Lock()
_CACHE: dict[tuple, Entailer | None] = {}


def get_entailer(settings: Settings) -> Entailer | None:
    """One shared instance per configuration, loaded on first use."""
    key = (settings.entailment, settings.entailment_model, settings.entailment_file)
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = make_entailer(
                settings.entailment,
                settings.entailment_model,
                settings.entailment_file,
                settings.models_dir,
            )
        return _CACHE[key]


# ------------------------------------------------------------------- premises


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def _clip(text: str, max_words: int = MAX_PREMISE_WORDS) -> str:
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words])


def premise_for(passage: str, quote: str | None) -> str:
    """The sentence holding the quote, plus the one before it (for the subject), as the premise.

    A quote is often a fragment ("direct emissions from owned or controlled sources") that only
    means something with its sentence ("Scope 1 emissions are ..."). If the quote cannot be
    placed, the start of the passage is used.
    """
    if not quote:
        return _clip(passage)
    segs = [s.strip(" .\"'") for s in _QUOTE_SPLIT.split(normalize(quote))]
    seg = max((s for s in segs if s), key=len, default="")
    sents = _sentences(passage)
    norm = [normalize(s) for s in sents]
    for i, n in enumerate(norm):
        if seg and seg in n:
            return _clip(" ".join(sents[max(0, i - 1) : i + 1]))
    for i in range(len(norm) - 1):  # a quote that runs across a sentence boundary
        if seg and seg in f"{norm[i]} {norm[i + 1]}":
            return _clip(" ".join(sents[max(0, i - 1) : i + 2]))
    return _clip(passage)


# --------------------------------------------------------------------- check


def pitfall_restatement(premise: str, claim: str) -> bool:
    """A negated claim, with no warning words of its own, on a sentence that lists a pitfall."""
    if not _NEGATED.search(claim) or _CLAIM_CUE.search(claim):
        return False
    # warning words, or at least two items that each start with an -ing verb (a list of pitfalls)
    return bool(_PITFALL.search(premise) or len(_LIST_ITEM.findall(premise)) >= 2)


def check_claims(
    entailer: Entailer,
    claims: list[VerifiedClaim],
    evidence: dict[str, str],
    *,
    contradiction_max: float,
    entailment_min: float,
    debug: bool = False,
) -> tuple[list[VerifiedClaim], list[str], list[dict]]:
    """Return (kept, removal reasons, per-claim scores). Scores hold numbers only, never text."""
    kept: list[VerifiedClaim] = []
    removed: list[str] = []
    detail: list[dict] = []
    for c in claims:
        windows = [premise_for(evidence[lab], c.quote) for lab in c.labels if lab in evidence]
        premise = " ".join(windows)
        contra, ent, _neu = entailer.scores(premise, c.text)
        second = None
        verdict = "ok"
        exempt = contra >= contradiction_max and pitfall_restatement(premise, c.text)
        if contra >= contradiction_max and not exempt:
            verdict = "contradicted"
        elif ent < entailment_min:
            # second look: the whole cited passages, for a claim that sums up several sentences
            whole = " ".join(evidence[lab] for lab in c.labels if lab in evidence)
            second = entailer.scores(whole, c.text)
            if second[1] < entailment_min:
                verdict = "not_entailed"
        detail.append(
            {
                "verdict": verdict,
                "contradiction": round(contra, 3),
                "entailment": round(ent, 3),
                "second_entailment": round(second[1], 3) if second else None,
                **({"pitfall_exempt": True} if exempt else {}),
            }
        )
        if debug:  # evaluation only: this holds claim and source text
            detail[-1]["claim"], detail[-1]["premise"] = c.text, premise
        if verdict == "ok":
            kept.append(c)
        else:
            removed.append(verdict)
    return kept, removed, detail

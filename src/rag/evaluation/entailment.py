"""Measure what the entailment check adds on top of the word-level verifier. No language model.

Take real evidence sentences from the question sets. Build *wrong* claims from them by
meaning-flipping edits that keep the words and numbers the verifier looks at:

* negation  - "is required" becomes "is not required" (or the reverse)
* swap      - two numbers in the sentence trade places (both are in the source)
* antonym   - "increase" becomes "decrease", "mandatory" becomes "voluntary", ...

Each wrong claim cites the true sentence as its quote, exactly as a misleading model answer would.
Then count how many are removed by (a) the verifier alone and (b) the verifier plus entailment.
As a control, a *true* claim (the sentence's first clause) is checked too: it must not be removed.

    uv run python -m rag.evaluation.entailment --save eval/entailment-mutation.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from rag.config import Settings
from rag.entail import Entailer, check_claims, make_entailer
from rag.verify import RawClaim, VerifiedClaim, verify_claims

_AUX = re.compile(r"\b(is|are|must|shall|should|can|may|does|do|has|have|will)\b", re.I)
_AUX_NOT = re.compile(r"\b(is|are|must|shall|should|can|may|does|do|has|have|will) not\b", re.I)
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_PAIRS = [
    ("increase", "decrease"), ("higher", "lower"), ("before", "after"), ("direct", "indirect"),
    ("mandatory", "voluntary"), ("required", "optional"), ("included", "excluded"),
    ("upstream", "downstream"), ("gross", "net"), ("more", "less"), ("all", "none"),
    ("same", "different"), ("allowed", "prohibited"), ("annual", "monthly"),
]  # fmt: skip


def negate(s: str) -> str | None:
    if _AUX_NOT.search(s):
        return _AUX_NOT.sub(lambda m: m.group(1), s, count=1)
    m = _AUX.search(s)
    return f"{s[: m.end()]} not{s[m.end() :]}" if m else None


def swap_numbers(s: str) -> str | None:
    found = list(_NUM.finditer(s))
    vals = []
    for m in found:
        if m.group(0) not in vals:
            vals.append(m.group(0))
    if len(vals) < 2:
        return None
    a, b = vals[0], vals[1]
    return re.sub(rf"(?<![\d.]){re.escape(a)}(?![\d.])|(?<![\d.]){re.escape(b)}(?![\d.])",
                  lambda m: b if m.group(0) == a else a, s)  # fmt: skip


def antonym(s: str) -> str | None:
    for a, b in _PAIRS:
        for x, y in ((a, b), (b, a)):
            if re.search(rf"\b{x}\b", s, re.I):
                return re.sub(rf"\b{x}\b", y, s, count=1, flags=re.I)
    return None


def first_clause(s: str) -> str | None:
    """A true, shorter claim: the sentence up to its first comma, colon or bracket."""
    cut = re.split(r"[,(;:]", s, maxsplit=1)[0].strip()
    return cut if len(cut.split()) >= 4 and cut != s else None


MUTATIONS = {"negation": negate, "number_swap": swap_numbers, "antonym": antonym}


def evidence_sentences(batches: list[Path]) -> list[str]:
    out: list[str] = []
    for path in batches:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out += [e.strip() for e in json.loads(line).get("expected", [])]
    seen = dict.fromkeys(s for s in out if 5 <= len(s.split()) <= 60)
    return list(seen)


def _verifier_keeps(claim: str, source: str) -> VerifiedClaim | None:
    v = verify_claims([RawClaim(claim, ["E1"], source)], {"E1": source}, min_overlap_quoted=0.35)
    return v.kept[0] if v.kept else None


def run(sentences: list[str], entailer: Entailer, settings: Settings) -> dict:
    rows: dict[str, dict] = {}
    for name, fn in [*MUTATIONS.items(), ("true_clause", first_clause)]:
        total = passed_verifier = removed_by_entail = 0
        for s in sentences:
            claim = fn(s)
            if not claim or claim == s:
                continue
            total += 1
            kept = _verifier_keeps(claim, s)
            if kept is None:
                continue
            passed_verifier += 1
            k, _, _ = check_claims(
                entailer, [kept], {"E1": s},
                contradiction_max=settings.entailment_contradiction_max,
                entailment_min=settings.entailment_min,
            )  # fmt: skip
            removed_by_entail += 0 if k else 1
        rows[name] = {
            "claims": total, "verifier_passed": passed_verifier,
            "entailment_removed": removed_by_entail,
            "final_pass": passed_verifier - removed_by_entail,
        }  # fmt: skip
    return rows


def markdown(rows: dict, model: str) -> str:
    lines = [
        f"Entailment model: `{model}`", "",
        "| Kind of claim | Claims | Pass verifier alone | Pass verifier + entailment |",
        "|---|---:|---:|---:|",
    ]  # fmt: skip
    for name, r in rows.items():
        n = r["claims"] or 1
        lines.append(
            f"| {name} | {r['claims']} | {r['verifier_passed'] / n:.0%} "
            f"| {r['final_pass'] / n:.0%} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--batches", type=Path, default=Path("eval/batches"))
    ap.add_argument("--save", type=Path, help="write the result to this JSON file")
    args = ap.parse_args()
    settings = Settings()
    entailer = make_entailer(
        "onnx", settings.entailment_model, settings.entailment_file, settings.models_dir
    )
    assert entailer is not None  # noqa: S101
    sentences = evidence_sentences(sorted(args.batches.glob("*.jsonl")))
    rows = run(sentences, entailer, settings)
    print(f"{len(sentences)} evidence sentences\n")
    print(markdown(rows, entailer.model_id))
    if args.save:
        out = args.save
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {"kind": "entailment-mutation", "model": entailer.model_id}
        out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1), encoding="utf-8")
        print(f"\nsaved {out}")


if __name__ == "__main__":
    main()

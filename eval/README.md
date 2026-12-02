# Evaluation data

`sample_corpus/` and `sample_golden.jsonl` are a **synthetic smoke test**: three short invented
documents ("Harbour Emissions Reporting Rules") and 18 questions about them. They exist to prove
that the evaluation tool and the retrieval pipeline work end to end, and to catch regressions in CI.

They are **not** a benchmark. The documents are tiny, every section is one chunk, and the
questions were written alongside the text, so scores here will be optimistic. Real accuracy
numbers will come from a golden set written for the real demo documents.

Golden set format (JSON Lines): `{"id": "Q01", "question": "...", "expected": ["text that must appear in a retrieved chunk"]}`.
A retrieved chunk counts as correct if its text contains any of the `expected` strings
(case-insensitive, whitespace-normalised). Matching on text, not on chunk ids, keeps the golden set
valid when chunking changes.

# RAG Knowledge Assistant

A free-tier, citation-first web application that answers **only** from the documents you give it,
shows exactly which passages support each statement, and says "not found" when the documents do not
contain the answer. Replace the documents and it answers from the new ones, with no model training.

**Status:** under construction. Days 1 to 3 of an 8-day build are done: ingestion, versioned
knowledge bases, hybrid search, reranking, abbreviation handling and an evaluation tool.

## What works today

- **Upload and validate** PDF, DOCX, Markdown and TXT. File type is decided from the content, not the
  name. Encrypted files, oversized files, decompression bombs and unsafe paths are rejected with a
  clear reason.
- **Structure-aware parsing.** PDF headings are inferred from font size, boldness and legal-style
  numbering ("Article 3: Definitions"); repeated page headers and footers are removed.
- **Chunking that keeps context.** Chunks never cross a heading, keep their section path and page
  range, and are verbatim extracted text (never generated), so quotes can be verified later.
- **Two indexes in one SQLite file.** FTS5 keyword search (BM25, stemming) and `sqlite-vec` vectors.
- **Versioned knowledge bases.** Build a new version beside the live one, switch atomically, keep the
  previous version for rollback, hard-delete documents from every index.
- **Hybrid search.** Keyword (BM25) and vector search, merged with Reciprocal Rank Fusion. Every hit
  carries its per-stage ranks and scores. User input is reduced to safe terms, so search syntax
  cannot be injected. A version still being built is never searched.
- **Reranking.** A small cross-encoder (about 120 MB, CPU) re-scores the best candidates by reading
  the question and each passage together. Hits keep their first-stage rank, so the effect is visible.
- **Abbreviations.** The glossary is *mined from the documents themselves* ("Harbour Review Board
  (HRB)") and rebuilt whenever the data changes; manual entries can add or override. Questions are
  expanded in both directions (HRB to its full name, and back).
- **Follow-up questions.** With a language model configured, "and who checks them?" is rewritten
  into a standalone question before searching. Without one, the question is searched as typed.
- **A retrieval evaluation tool** that runs vector-only, keyword-only and hybrid side by side:
  `uv run python -m rag.evaluation.retrieval --corpus eval/sample_corpus --golden eval/sample_golden.jsonl`
- **A small API** for knowledge bases, versions, documents and search (`/api/docs` when running).

Reranking, answering, citations and the web interface come next; see the plan below.

### Measured so far (synthetic smoke sets: read the caveats)

`eval/` holds two small, **invented** evaluation sets over a fictional rulebook (four short
documents; the noise-reporting rules deliberately mirror the emissions rules, so search must tell
near-identical passages apart). Numbers below are from the real models (`bge-small-en-v1.5` and the
`ms-marco-MiniLM-L-12` reranker) on the 30-question hard set:

| Variant | Right passage ranked 1st | In top 3 | MRR |
|---|---:|---:|---:|
| vector only | 0.77 | 0.93 | 0.850 |
| keyword only | 0.67 | 0.90 | 0.775 |
| hybrid (keyword + vector) | 0.73 | 0.93 | 0.833 |
| hybrid + glossary | 0.73 | 0.93 | 0.833 |
| hybrid + rerank | 0.87 | 0.97 | 0.917 |
| hybrid + glossary + rerank | 0.90 | 0.97 | 0.933 |

What this does and does not show:

- **The reranker is the clear win** here: it moves the right passage to first place far more often.
- **Plain hybrid search was not better than vector-only** on this set. Fusion helps most when the
  two methods fail on different questions; here they mostly fail on the same ones.
- **The glossary's gain is within noise** (one question at rank 1). It should matter more on real
  documents that define an abbreviation once and then use only the full name, or the reverse.
- **These are tiny sets** (30 and 18 questions): one question is about 3 points, and the sets were
  written alongside the text, so scores are optimistic. They show the pipeline works and what each
  technique does, not real-world accuracy. Real results need a golden set for real documents.

Reproduce: `uv run python -m rag.evaluation.retrieval --corpus eval/sample_corpus --golden eval/sample_golden_hard.jsonl`

## Run it

```bash
uv sync
uv run uvicorn rag.api.app:create_app --factory --reload
```

Open <http://127.0.0.1:8000/api/docs>. Data lives in `./data` (git-ignored). Copy `.env.example`
to `.env` to configure. The embedding model (about 70 MB) downloads on first use.

## Develop

```bash
uv run pytest               # fast tests, no downloads
uv run pytest -m slow       # tests that load the real embedding model
uv run ruff check . && uv run ruff format --check .
```

## Plan

| Day | Focus |
|---|---|
| 1 | Ingestion, chunking, data model, versioning, CI (done) |
| 2 | Hybrid retrieval and fusion, evaluation tool (done; real baseline needs real documents) |
| 3 | Reranker, abbreviation glossary, question rewriting (done) |
| 4 | Grounded generation, quote verification, abstention, streaming |
| 5 | Evaluation-driven tuning, security hardening |
| 6-7 | Web interface: chat, citations, pipeline inspector, evaluation dashboard |
| 8 | Documentation, results, demo |

Accuracy targets and the evaluation method are described in the project blueprint
([docs/blueprint.pdf](docs/blueprint.pdf)). Targets are goals, not results; results will be
published here once they are measured.

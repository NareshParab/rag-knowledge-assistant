# RAG Knowledge Assistant

A free-tier, citation-first web application that answers **only** from the documents you give it,
shows exactly which passages support each statement, and says "not found" when the documents do not
contain the answer. Replace the documents and it answers from the new ones, with no model training.

**Status:** under construction. Days 1 and 2 of an 8-day build are done: ingestion, versioned
knowledge bases, and hybrid search with an evaluation tool.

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
- **A retrieval evaluation tool** that runs vector-only, keyword-only and hybrid side by side:
  `uv run python -m rag.evaluation.retrieval --corpus eval/sample_corpus --golden eval/sample_golden.jsonl`
- **A small API** for knowledge bases, versions, documents and search (`/api/docs` when running).

Reranking, answering, citations and the web interface come next; see the plan below.

### About the numbers

The bundled evaluation set (`eval/`) is a **synthetic smoke test**: three tiny invented documents and
18 questions. On it, all three search modes find the right passage in the top 5, and hybrid and
keyword search put it first more often than vector-only (Recall@1 0.94 against 0.83 with the
bge-small model). That shows the pipeline works. It is **not** evidence of real-world accuracy: the
set is too small and too easy to separate the methods. Real results will come from a golden set
written for real documents.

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
| 3 | Reranker, query rewriting, retrieval tuning |
| 4 | Grounded generation, quote verification, abstention, streaming |
| 5 | Evaluation-driven tuning, security hardening |
| 6-7 | Web interface: chat, citations, pipeline inspector, evaluation dashboard |
| 8 | Documentation, results, demo |

Accuracy targets and the evaluation method are described in the project blueprint
([docs/blueprint.pdf](docs/blueprint.pdf)). Targets are goals, not results; results will be
published here once they are measured.

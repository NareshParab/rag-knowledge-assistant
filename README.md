# RAG Knowledge Assistant

A free-tier, citation-first web application that answers **only** from the documents you give it,
shows exactly which passages support each statement, and says "not found" when the documents do not
contain the answer. Replace the documents and it answers from the new ones, with no model training.

**Status:** under construction. Day 1 of an 8-day build is done: ingestion and the data model.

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
- **A small API** for knowledge bases, versions and documents (`/api/docs` when running).

Search, answering, citations and the web interface come next; see the plan below.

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
| 2 | Hybrid retrieval (keyword + vector) and fusion, first measured baseline |
| 3 | Reranker, query rewriting, retrieval tuning |
| 4 | Grounded generation, quote verification, abstention, streaming |
| 5 | Evaluation-driven tuning, security hardening |
| 6-7 | Web interface: chat, citations, pipeline inspector, evaluation dashboard |
| 8 | Documentation, results, demo |

Accuracy targets and the evaluation method are described in the project blueprint
([docs/blueprint.pdf](docs/blueprint.pdf)). Targets are goals, not results; results will be
published here once they are measured.

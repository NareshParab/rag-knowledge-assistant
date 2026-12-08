# Resume text

Every number below comes from the saved evaluation runs in `eval/results`. Update them if you re-run.

## Full entry

**RAG Knowledge Assistant: Verified, Cited Question-Answering over Private Documents**
*Python, FastAPI, SQLite (FTS5 + sqlite-vec), React, TypeScript, GitHub Actions* | github.com/NareshParab/rag-knowledge-assistant

Built a full-stack retrieval-augmented generation (RAG) system that answers questions only from uploaded
PDF, Word and Markdown files. Every claim comes with a quote that is checked word for word against the
source, and the system refuses rather than guesses. It runs on a free-tier model with no paid services.

- **Hybrid retrieval pipeline:** combined BM25 keyword search (SQLite FTS5) with vector search
  (sqlite-vec, BGE embeddings), fused by reciprocal rank and re-ranked with a cross-encoder, plus a
  glossary mined from the documents and chat-aware query rewriting.
- **Anti-hallucination by design:** a deterministic verifier removes any claim whose quote is not
  verbatim in the cited source, whose numbers are not in the source, or that carries links or markup.
  An evidence gate refuses weak-evidence questions before any model call.
- **Measured, not assumed:** wrote a 209-question evaluation set from a 22-page domain document (GHG
  accounting, ESG, carbon credits, energy audit, BRSR) and ran it on a real LLM in daily batches. About
  96% correct outcomes on questions it was not tuned on, at most 2% of answerable questions wrongly
  refused, 100% citation precision on the latest held-out run. Each fix traces to a failure the
  evaluation, or hands-on testing, exposed.
- **Security-first:** a prompt-injection guard that undoes disguises (look-alike letters, zero-width
  characters); defences against hostile uploads (decompression bombs, zip-slip, forged file types);
  bearer-token auth, read-only demo mode, request-size limits, hardening headers and no content in logs.
  Documented in a 17-threat model mapped to the OWASP LLM Top 10, each defence tied to an automated test.
- **Pipeline inspector and evaluation dashboard:** React 19 + TypeScript interface with streaming
  answers (SSE), clickable citations that highlight the exact source quote, a stage-by-stage view of how
  each question was handled, and a dashboard of saved evaluation results.
- **Engineering quality:** 376 Python tests and 27 interface tests; CI with lint, tests, dependency
  audit, secret scanning and a check that the committed frontend build is current; versioned knowledge
  bases with safe document replacement; answer cache and rate limiter that keep it within free-tier limits.

**Stack:** Python 3.13, FastAPI, Pydantic, SQLite (FTS5, sqlite-vec), fastembed (BAAI/bge-small-en-v1.5,
MS-MARCO cross-encoder), Groq (gpt-oss-120b via OpenAI-compatible API), React 19, TypeScript, Vite,
pytest, vitest, Ruff, GitHub Actions, gitleaks, pip-audit.

## Short version

**RAG Knowledge Assistant** | Python, FastAPI, SQLite, React, TypeScript
- Built a document Q&A system with hybrid search (BM25 + vectors + cross-encoder re-ranking) that refuses
  rather than guesses; a deterministic verifier checks every claim's quote against the source.
- Evaluated on 209 real questions: about 96% correct outcomes on unseen questions. Added prompt-injection
  and malicious-upload defences backed by a written threat model and 400+ tests.
- Shipped a React/TypeScript UI with streaming, source highlighting, a pipeline inspector and an
  evaluation dashboard; CI with security scanning.

## One line

Built a RAG system that cites and verifies every claim, refuses when unsure, and proves its accuracy
with a 209-question evaluation.

## Interview answers

- **Why not a framework?** I built each stage (search, fusion, re-ranking, verifier) so I could measure
  each one and explain every decision.
- **How do you stop hallucination?** Three layers: the evidence gate refuses weak evidence, the prompt
  forces a quote, and the deterministic verifier removes anything not verbatim in the source.
- **What went wrong?** The re-ranker only read the start of long passages and buried a definition table.
  I found it by using the app myself. Later I found my own test document contained its answer key, which
  the search ranked above the real explanations: test questions must live outside the knowledge base.
- **What are the limits?** One document and one model so far. Near-miss questions can get a related
  answer. The verifier is strict and sometimes drops a correct paraphrase. All written in the README.

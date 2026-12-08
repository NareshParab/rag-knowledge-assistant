# RAG Knowledge Assistant

A free-tier, citation-first web application that answers **only** from the documents you give it,
shows exactly which passages support each statement, and says "not found" when the documents do not
contain the answer. Replace the documents and it answers from the new ones, with no model training.

**Status:** under construction. Days 1 to 4 of an 8-day build are done: ingestion, versioned
knowledge bases, hybrid search, reranking, abbreviations, and grounded, verified answers. The
answer pipeline is tested end to end with scripted models; it has **not yet been run against a real
language model** (that needs an API key, see "Real-model evaluation").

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

The web interface, security hardening and real-model results come next; see the plan below.

### Answering (Day 4)

`POST /api/knowledge-bases/{id}/ask` (and `.../ask/stream` for progress events) runs:

```
question -> guard -> rewrite follow-ups -> search -> evidence gate -> LLM (cited JSON) -> verifier -> answer
```

- **Guard.** Instructions aimed at the assistant ("ignore your rules", "show your prompt") are
  blocked; calculation and forecast requests are out of scope. Neither reaches the model.
- **Evidence gate.** If the best passage is clearly irrelevant, the answer is "not found" and the
  model is never called. The threshold is calibrated from data (see below), not guessed.
- **Grounded generation.** The model sees only the labelled evidence (inside a random boundary, with
  markup escaped) and must return JSON: claims, evidence labels and a verbatim quote each.
- **Verifier (no model involved).** A claim is kept only if its quote appears word for word in a
  cited passage, every number in it appears in that passage, and it shares enough wording with it.
  Everything else is removed and counted. Invented quotes and wrong numbers cannot reach the user.
- **Status** comes from one pure function: `ANSWERED`, `PARTIALLY_SUPPORTED`, `NOT_FOUND`,
  `OUT_OF_SCOPE`, `BLOCKED` or `SYSTEM_ERROR`.
- **Free-tier friendly.** Token pacing under the provider's per-minute cap, bounded waits on 429,
  an optional fallback model, an answer cache keyed by knowledge-base version (so swapping the
  documents can never serve old answers), and a per-client rate limit.
- Answers are verified *before* they are shown, so the model's tokens are not streamed as it writes;
  progress stages are streamed instead.

**Calibrating the gate.** `uv run python -m rag.evaluation.gate ...` sweeps the threshold over
answerable and unanswerable questions. On the synthetic set, protecting at least 95% of answerable
questions lets the gate stop about 55% of off-topic or absent questions; the rest must be refused by
the model and verifier, because "on topic but not answered" questions look like real ones to
retrieval. Optimising overall balance instead would have wrongly refused 23% of answerable questions,
so the policy protects answerable questions first. Thresholds depend on the models and documents:
recalibrate when either changes.

**What has and has not been measured.** With a scripted "perfect, honest" model on 57 synthetic
questions and the real search models, 96% of statuses are right, every off-topic, unanswerable,
out-of-scope and trick question is refused, and 7% of answerable questions are wrongly refused
(the two awkwardly worded ones search also struggles with). That checks search, the gate, the
verifier and the status logic. It says **nothing yet about how a real language model behaves**.

### Real-model evaluation

Set `RAG_LLM_BASE_URL`, `RAG_LLM_MODEL` and `RAG_LLM_API_KEY` (any OpenAI-compatible API, e.g. Groq's
free tier), then:

```bash
uv run python -m rag.evaluation.answers --corpus eval/sample_corpus --cases eval/sample_answers.jsonl --pause 3
uv run pytest -m llm      # a small real-model smoke test
```

Or run the **Answer evaluation (real model)** workflow from the Actions tab after adding a
`RAG_LLM_API_KEY` repository secret, so the key never leaves GitHub.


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

## Results on a real document

Tested on a 22-page knowledge pack (GHG accounting, ESG, carbon credits, energy audit, BRSR) with 209
questions: 183 answerable (each with the exact evidence sentence, checked against the text) and 26 that
the document cannot answer, are out of scope, or are attacks. The model is Groq's free
`openai/gpt-oss-120b`; the questions were run in four batches because of the free daily token limit.
The saved numbers are in [eval/results](eval/results) and are shown by `GET /api/evaluations`.

| Batch | Questions | Status correct | Answerable wrongly refused | Refusals correct |
|---|---:|---:|---:|---:|
| 1 (tuned on; latest run) | 53 | 98% | 0% | 86% |
| 2 (latest run) | 52 | 96% | 0% | 100% |
| 3 | 52 | 96% | 0% | 100% |
| 4 (5 hit the daily limit) | 52 | 87% (96% of the 47 answered) | 4% | 100% |

About 93% of statuses were correct over all 209 questions, and about 96% of the 204 that received an
answer. The five questions that hit the limit were re-run on the smaller `gpt-oss-20b` and all passed.

Batches 1 and 2 were also re-run on the original document with its "Important Questions" pages left in, which is how a real user would upload it and which adds look-alike distractor passages: batch 1 scored 100% and batch 2 (not tuned on) scored 96% with 100% citation precision. Batches 1 and 2 were re-run after the security and interface work to check nothing got worse; batches 3 and 4 are from earlier code. Known limits: a question that sounds answerable but is not (for example a penalty the document never states) can still get a related, true but off-target answer, and the strict verifier sometimes drops a correct claim that paraphrases its source, which shows as a partial answer.

Read these numbers with care: the questions follow the document's wording closely, fixes were made while
looking at these same results, and it is one document and one model. Real-world accuracy will be lower.
Batch 1 went from 81% to 91% to 96% to 98% across four runs as the verifier and guard were corrected, which is
why it is marked as tuned on.

## Security

The full analysis is in [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md). In short:

- A guard refuses attacks on the assistant (including disguised ones) before any search or model call.
- Documents reach the model only as escaped, quoted data; the model's answer is then checked claim by
  claim against the sources, and a claim with a link, markup, a wrong number or a made-up quote is removed.
- Uploads are checked by content, size, structure and name; request bodies are size-limited; there is no
  logging of questions, documents or model text.
- Set `RAG_API_TOKEN` to require a bearer token, `RAG_DEMO_MODE=true` for a read-only demo.
- A dependency audit and a secret scan run in CI. 100 tests cover these defences.

Honest limits are listed in the threat model (for example, the guard is a filter, not a proof).

## Run it

```bash
uv sync
uv run python -m rag
```

Open <http://127.0.0.1:8000/> for the web interface (chat, pipeline inspector, knowledge bases, evaluation dashboard) (API docs at <http://127.0.0.1:8000/api/docs>). The app listens on this computer only; listening on any other
address is refused unless `RAG_API_TOKEN` is set. Data lives in `./data` (git-ignored). Copy
`.env.example` to `.env` to configure it; the file explains every setting. The embedding and reranking
models (about 100 MB) download on first use.

To get real answers, set `RAG_LLM_BASE_URL`, `RAG_LLM_API_KEY` and `RAG_LLM_MODEL` in `.env`
(Groq's free tier works). Without them search still works and answers are refused with a clear message.

### What the interface uses

| Endpoint | Purpose |
|---|---|
| `GET /api/status` | Is a model connected, which models, limits, demo mode |
| `POST /api/knowledge-bases/{id}/ask` and `/ask/stream` | Verified, cited answer (streaming sends progress stages) |
| `POST /api/knowledge-bases/{id}/search` | Retrieval only, with a full trace of every stage |
| `GET /api/chunks/{id}` | A source passage with its neighbours, for the citation viewer |
| `GET/POST/DELETE /api/knowledge-bases...` | Manage knowledge bases, versions, documents, glossary |
| `GET /api/evaluations`, `/api/evaluations/{name}` | Saved evaluation results for a dashboard |

Run an evaluation and save it: `uv run python -m rag.evaluation.answers --corpus eval/corpus --cases
eval/batches/batch_1.jsonl --save my-run` (needs the `RAG_LLM_*` settings).

## Develop

The interface is React + TypeScript in `web/`. Its built files are committed in `src/rag/web/`, so running the app needs no Node.

```bash
cd web && npm ci
npm run dev      # hot reload on :5173, proxies /api to the running server
npm test         # component and logic tests
npm run build    # rewrites src/rag/web/ (commit the result)
```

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
| 4 | Grounded answers, verifier, abstention gate, pacing, cache, progress streaming (done; real-model numbers pending a key) |
| 5 | Security hardening: threat model, injection tests, token, demo mode, limits (done) |
| 6-7 | Web interface: chat, citations, pipeline inspector, evaluation dashboard |
| 8 | Documentation, results, demo |

Accuracy targets and the evaluation method are described in the project blueprint
([docs/blueprint.pdf](docs/blueprint.pdf)). Targets are goals, not results; results will be
published here once they are measured.

# Project context prompt

Paste everything between the two lines into any AI assistant (Claude, ChatGPT, Gemini), then add your
request at the end, for example: "Write a LinkedIn post", "Explain the architecture to a beginner",
"Draw a data-flow diagram", "Prepare interview answers", or "Review the security design".

---

You are helping me explain, document and present a project I built. Use ONLY the facts below. If
something is not listed, say you do not know instead of inventing it. Keep the tone honest: state
limits as clearly as strengths.

## 1. What the project is
**RAG Knowledge Assistant**: a web app that runs on the user's own computer. The user uploads
documents (PDF, Word, Markdown, text), asks questions, and gets answers built only from those
documents. Every statement carries a citation; the cited quote is checked in code against the source;
if the documents do not contain the answer, the app says "not found" instead of guessing. Replacing
the documents changes the answers with no model training. Everything runs on free tiers.

## 2. Problem it solves
Language models do not know a user's private documents, sometimes state false things confidently
(hallucination), and give no way to check an answer. Re-training a model on documents is slow,
costly and goes stale. RAG (Retrieval-Augmented Generation) avoids training: relevant passages are
retrieved and given to the model for each question. This project adds a deterministic verifier so the
model's output is treated as untrusted.

## 3. System design and architecture
Three layers on one machine, plus one external service:
- **Frontend** (browser): React 19 + TypeScript + Vite. Pages: Chat (streamed progress, citation
  chips, highlighted source quotes), Pipeline inspector (what every stage did, ranked passages),
  Knowledge base manager (create, upload, replace, delete), Evaluation dashboard (saved test runs).
  Talks to the backend over HTTP and Server-Sent Events. Never injects raw HTML; strict
  Content-Security-Policy.
- **Backend**: Python 3.11+ with FastAPI. Serves the API and the built frontend from one process.
- **Storage**: one SQLite file: documents, text chunks, an FTS5 keyword index, a sqlite-vec vector
  index (384-dimension vectors), knowledge-base versions and an answer cache.
- **External**: a hosted language model through an OpenAI-compatible API (Groq free tier,
  `openai/gpt-oss-120b`). Only the question and a few retrieved passages are sent, as text.

Data flows: **ingestion** (upload -> content/size/structure checks -> parse -> chunk ~350 tokens with
page and section -> embed with BAAI/bge-small-en-v1.5 -> store). **Question** (guard -> rewrite
follow-ups -> hybrid search: BM25 keywords + vectors merged with Reciprocal Rank Fusion -> cross-
encoder re-rank with Xenova/ms-marco-MiniLM-L-12-v2 -> evidence gate -> language model returns JSON
claims each with a verbatim quote -> deterministic verifier -> optional entailment check -> status).
Final statuses: ANSWERED, PARTIALLY_SUPPORTED, NOT_FOUND, OUT_OF_SCOPE, BLOCKED, SYSTEM_ERROR.
Knowledge bases are versioned: a new version is built beside the live one and switched atomically.

## 4. Models used
- Embeddings: BAAI/bge-small-en-v1.5 (fastembed, local, CPU, ~100 MB total with the re-ranker).
- Re-ranker: Xenova/ms-marco-MiniLM-L-12-v2 cross-encoder (local).
- Language model: Groq-hosted openai/gpt-oss-120b (free tier; any OpenAI-compatible API works).
- Support check (entailment): Xenova/nli-deberta-v3-xsmall quantised ONNX, run locally with
  onnxruntime (~90 MB). It reads a claim and its cited sentence and returns contradiction /
  entailment / neutral probabilities; claims the sentence contradicts (>= 0.85) are removed. On a
  synthetic set of meaning-flipped claims the verifier alone passed 90 to 100%, and with the check
  only 0% (negation), 11% (antonym) and 34% (swapped numbers) passed, while 100% of true claims
  were kept. A stricter "must be entailed" rule was rejected after a real run (it removed about half
  of correct paraphrased claims); it exists but is off. It does not catch over-claims. On a real
  26-question run (12 multi-passage, 10 trap, 4 unanswerable) correct outcomes were 92% with and
  without the check; the check had nothing to catch there. Multi-passage answers were right in text
  92% of the time but cited all needed passages only 42 to 50% of the time.

## 5. Security design (mapped to OWASP Top 10 for LLM applications; 17-threat threat model)
- Prompt injection in questions: a guard blocks attacks, including disguised ones (look-alike
  letters, zero-width characters) before any search or model call.
- Prompt injection in documents: passages reach the model only as escaped, quoted data inside a
  random boundary the author cannot guess.
- Untrusted model output: the verifier keeps a claim only if its quote appears verbatim in a cited
  passage, its numbers are in the source, it shares enough wording with the source, and it contains
  no links or markup the source lacks. Worst case is a refusal, not an invented fact.
- Data smuggling through answers (markdown images, links): blocked by the verifier.
- Hostile uploads: type decided from content; zip-bomb ratio and size limits; path-traversal-safe
  file names; 25 MB cap; 200 documents per knowledge base; body-size limits.
- Search-syntax injection: keyword queries are built from quoted tokens, never raw.
- Secrets: API key held as a secret type, loaded from the environment or a git-ignored file, never
  printed; gitleaks secret scanning in CI.
- Privacy: questions, documents and model text are never logged; errors carry reason codes only.
- Access control: listens on 127.0.0.1 by default; optional bearer token (constant-time compare);
  read-only demo mode (all changes return 403); per-client rate limit; CORS only for named origins.
- Web hardening: Content-Security-Policy, X-Frame-Options DENY, nosniff, no-referrer, no-store,
  Permissions-Policy; React renders text, never raw HTML; access token in sessionStorage.
- Supply chain: locked dependencies; pip-audit in CI on every push.
Known open items: the guard is a filter, not a proof; a document can be false and still believed;
chat history is not screened; the rate limit is per address; no user accounts; no OCR; the model
provider sees retrieved passages (do not use confidential documents with a free-tier cloud model);
no built-in HTTPS.

## 6. Cloud and DevOps concerns
- Runs locally today; it is not deployed on AWS, Azure or GCP.
- Cloud pieces actually used: a hosted LLM API (Groq), GitHub Actions CI (lint, 412 backend tests,
  28 frontend tests, pip-audit, gitleaks, a check that the committed frontend build is current), a
  manually triggered "answer evaluation" workflow that runs real-model tests using a repository
  secret, and GitHub secrets for the API key.
- Free-tier limits: Groq's daily token cap and per-minute limit; handled with token pacing, bounded
  retries, an answer cache and a rate limiter, but they cap testing at roughly 50 to 100 questions a
  day.
- Path to a paid / production deployment: paid LLM plan or hosted model; container (Docker) on a
  cloud VM; HTTPS and a reverse proxy; login, roles and per-user knowledge bases; PostgreSQL with
  pgvector or a managed vector database; larger embedding and re-ranking models on GPU; OCR and
  more document sources (Drive, SharePoint); monitoring, backups, scheduled evaluations. Because each
  stage (guard, search, re-rank, generate, verify) is separate, upgrades replace one block, not the
  whole system.

## 7. Implemented stack
Python 3.11+, FastAPI, Uvicorn, Pydantic, SQLite (FTS5), sqlite-vec, fastembed, onnxruntime,
tokenizers, PyMuPDF, python-docx, httpx; React 19, TypeScript, Vite, vitest; pytest, ruff; GitHub
Actions; uv for package management; Groq API.

## 8. Measured results (be honest about them)
209 real questions on one 22-page document (GHG accounting, ESG, carbon credits, energy audit,
BRSR), in four batches because of the free daily limit: batch 1 (tuned on) 100%, batch 2 (not tuned
on) 96% with 100% citation precision, batch 3 96% and batch 4 87% (96% of answered) on earlier code.
Limits: one document, one model, questions follow the document's wording; the verifier is strict
and sometimes removes a correct paraphrase; near-miss questions can still get a related answer.
Early tests found that a knowledge document containing its own answer key pollutes retrieval.
A second question set (26 questions) separates multi-passage and "trap" questions: 92% correct
outcomes, but multi-passage citations are incomplete. Small samples (12, 10, 4); say so.

## 9. Testing and quality
412 Python tests and 28 interface tests; a 40-attack and 30-benign-question guard test; hostile
upload tests; verifier tests including injected-model scenarios; saved evaluation results shown in
the app; a synthetic mutation benchmark for the entailment check (negation, number swap, antonym).

## 10. Style rules for your answer
Plain, honest English; say "I built" only for things above; never claim cloud deployment, user
accounts, OCR, or numbers not listed here; mention limits when giving numbers.

---

Now do this: [write your request here]

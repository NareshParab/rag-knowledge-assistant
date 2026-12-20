# RAG Knowledge Assistant

**Ask questions about your own documents and get answers that prove themselves.** Every statement comes
with a quote that is checked, word for word, against the source passage. When the documents do not
contain the answer, the assistant says so instead of guessing. Swap the documents and it answers from
the new ones, with no model training.

It runs on your own computer, uses only free-tier services, and ships with the things most demos skip:
a measured evaluation, a security model, and a page that shows what the pipeline did to every question.

| | |
|---|---|
| **Answers** | Cited, quote-verified, or an honest "not found" |
| **Search** | BM25 keywords + vector meaning, fused, then re-ranked by a cross-encoder |
| **Documents** | PDF, Word, Markdown, text; versioned, replaceable, hard-deletable |
| **Interface** | Chat with highlighted source quotes, pipeline inspector, knowledge-base manager, evaluation dashboard |
| **Measured** | 209 real questions on a 22-page document: about 96% correct outcomes on questions it was not tuned on |
| **Secured** | Prompt-injection guard, verified output, hostile-upload defences, written threat model |
| **Tested** | 412 Python tests, 28 interface tests, CI with dependency audit and secret scanning |

## Screenshots

Real screenshots from a laptop run with Groq's free `openai/gpt-oss-120b`, not mock-ups.

![A three-part answer, each claim verified against the document](docs/img/chat-answer.png)

*A multi-part answer. Each sentence carries a citation number, and the badges show it was answered from
the documents with 3 claims verified.*

![An answer next to its source passage with the quoted text highlighted](docs/img/chat-citation.png)

*Click a citation and the Sources panel shows the original passage with the exact quote highlighted.*

## How it works

```mermaid
flowchart LR
    Q([Question]) --> G{Guard}
    G -- "attack or calculation" --> X1([Refused])
    G --> W[Rewrite follow-ups]
    W --> S["Hybrid search<br/>BM25 + vectors, fused"]
    S --> R[Cross-encoder<br/>re-rank]
    R --> E{Evidence<br/>gate}
    E -- "weak evidence" --> X2([Not found])
    E --> L["Language model<br/>cited JSON, one quote per claim"]
    L --> V{Verifier<br/>no model involved}
    V --> N{Support check<br/>drops contradicted claims}
    N --> A([Answer with<br/>checked citations])
    subgraph Store ["One SQLite file"]
        D[("FTS5 index<br/>sqlite-vec vectors<br/>versions")]
    end
    S -.- D
```

1. **Guard.** Instructions aimed at the assistant ("ignore your rules", "show your prompt"), including
   disguised ones (look-alike letters, zero-width characters), and requests to calculate or forecast are
   refused before any search or model call.
2. **Search.** Keyword search (SQLite FTS5, BM25) and vector search (`sqlite-vec`, BGE embeddings) are
   merged with Reciprocal Rank Fusion. A glossary mined from the documents expands abbreviations.
   A cross-encoder then re-reads the question and each candidate together.
3. **Evidence gate.** If the best passage is clearly irrelevant, the answer is "not found" and the model
   is never called. The threshold is calibrated from data, not guessed.
4. **Grounded generation.** The model sees only labelled evidence, inside a random boundary with markup
   escaped, and must return JSON: claims, evidence labels and a verbatim quote for each.
5. **Verifier (deterministic, no model).** A claim is kept only if its quote appears word for word in a
   cited passage, every number in it appears in the source, it carries no links or markup the source
   lacks, and it shares enough wording with the source. Everything else is removed and counted.
6. **Support check.** A genuine quote can still sit under a claim that twists it ("is not required"
   becomes "is required"): the words overlap, so the verifier passes it. A small local language-inference
   model (`nli-deberta-v3-xsmall`, about 90 MB) reads each claim next to its cited sentence and removes
   any the sentence **contradicts**. It runs only on claims the verifier kept, and it can only remove.
7. **Status.** One pure function decides `ANSWERED`, `PARTIALLY_SUPPORTED`, `NOT_FOUND`,
   `OUT_OF_SCOPE`, `BLOCKED` or `SYSTEM_ERROR`.

The model is treated as untrusted. Even if it obeys an injection hidden in a document, the verifier
removes any claim that is not in the sources, so the worst case is a refusal, not a wrong answer.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Git. Node is not needed: the built interface is committed.

```bash
git clone https://github.com/NareshParab/rag-knowledge-assistant.git
cd rag-knowledge-assistant
uv sync
cp .env.example .env        # Windows: copy .env.example .env
```

Open `.env` and set your model (any OpenAI-compatible API; Groq's free tier is the tested option):

```
RAG_LLM_BASE_URL=https://api.groq.com/openai/v1
RAG_LLM_API_KEY=your-key-here
RAG_LLM_MODEL=openai/gpt-oss-120b
```

The support check downloads a second small model on first use. To skip it, add `RAG_ENTAILMENT=off`.

```bash
uv run python -m rag
```

Open <http://127.0.0.1:8000/>. Create a knowledge base, upload a document, ask a question. The first
upload downloads about 100 MB of search models. Without a model key, search and uploads still work and
answers are refused with a clear message.

The app listens on this computer only; listening on any other address is refused unless
`RAG_API_TOKEN` is set. Data lives in `./data` (git-ignored).

> **Tip: keep test questions out of the knowledge base.** A document that contains its own question
> list and answer key fills the index with quiz fragments that look like answers, and retrieval ranks
> them above the real explanations. Upload the knowledge, keep the questions separate (that is what the
> evaluation set is for).

## Results

Tested on a 22-page knowledge pack (GHG accounting, ESG, carbon credits, energy audit, BRSR) with
209 questions: 183 answerable (each with the exact evidence sentence, checked against the text) and 26
that the document cannot answer, are out of scope, or are attacks. Model: Groq's free
`openai/gpt-oss-120b`. The questions ran in four batches because of the free daily token limit.
Saved runs are in [eval/results](eval/results) and shown on the Evaluation page.

| Batch | Questions | Correct outcome | Answerable wrongly refused | Refusals correct |
|---|---:|---:|---:|---:|
| 1 (tuned on) | 53 | 100% | 0% | 100% |
| 2 (not tuned on) | 52 | 96% | 2% | 100% |
| 2 again (merged code, support check on) | 52 | 92% | 2% | 100% |
| 2 again (with the pitfall exemption) | 52 | 98% | 2% | 100% |
| 3 (earlier code) | 52 | 96% | 0% | 100% |
| 4 (earlier code; 5 hit the daily limit) | 52 | 87% (96% of the 47 answered) | 4% | 100% |

Batch 2 is the fairest number: the fixes were made while looking at batch 1. Across the four batches
about 96% of the questions that received an answer had the correct outcome. Citation precision on the
latest batch 2 run was 100%.

**Read these numbers with care.** The questions follow the document's wording closely, fixes were made
while looking at these results, and it is one document and one model. Real-world accuracy will be lower.
Batch 1 went from 81% to 100% across five runs as the verifier, guard and retrieval were corrected, which
is why it is marked as tuned on.

**Multi-passage and trap questions** (26 more questions, written after a reviewer pointed out that the
first 209 were mostly single-passage): 12 *multi* questions need two sentences from different places,
10 *trap* questions have a "no" or a qualified answer (a flipped quote would be wrong), 4 ask for facts
that are not in the document. Same free model, two runs of the same questions:

| Support check | Correct outcome | Multi: right answer text | Multi: all needed evidence cited | Trap: right answer text |
|---|---:|---:|---:|---:|
| off (verifier only) | 92% | 92% | 42% | 90% |
| on (contradictions) | 92% | 92% | 50% | 90% |

What this does and does not show. Answers were right 92% of the time, but for multi-passage questions
the model cited **all** the needed passages only about half the time: the answer text is correct yet its
citations are incomplete, a real weakness. The two checks scored the same, because this model produced
no contradicted claims on these questions, so the support check did not get a chance to catch anything
here; the gap between the 42% and 50% rows is run-to-run model variation, not an effect. The numbers
come from small groups (12, 10 and 4 questions).

**An attempted fix that did not work.** Multi-part questions now retrieve more passages (12 candidates,
6 sent, a larger token budget) and the prompt asks for a separate claim for each source. Three further
real-model runs of the same 26 questions gave "all needed evidence cited" of **50%, 67% and 50%** for the
12 multi-passage questions, so there is no reliable improvement; the 67% is within the swing between
identical runs. A local check on four of the misses (M03, M04, M05, M08) showed why: in one the second
passage was never retrieved (a retrieval gap), in two the model was given both passages and cited only
one (a model behaviour the prompt did not change), and in one it cited a different passage that states
the same fact in other words, which the scoring counts as a miss. I did not check the other two misses.
Work on this stopped here. Per-run numbers are in
[eval/results/batch5-multi-citations-runs.md](eval/results/batch5-multi-citations-runs.md).

**A false-removal bug in the support check, fixed.** At a removal threshold of 0.7 the check wrongly
removed two correct claims that restated a negative. The cause was the threshold, not the model's
verdict on flips, so it is now 0.85. On the next real run no claim was removed as contradicted; one of
the two affected questions then hit a rate-limit error, so it was not re-confirmed.

Where the support check *is* measured is a synthetic test: take real evidence sentences, flip their
meaning (negation, swapped numbers, antonyms) while keeping the words and numbers the verifier looks at,
and cite the true sentence as the quote. The verifier alone passed **90 to 100%** of those wrong claims.
With the support check on, **0% of negations, 11% of antonyms and 34% of swapped numbers** still got
through, and all of the true claims were kept (`uv run python -m rag.evaluation.entailment`, results in
`eval/entailment-mutation.json`). The removal threshold is 0.85: on real answers, correct claims that
restated a negative ("not sufficient to report only...") scored 0.75 to 0.77 and were wrongly removed at 0.7,
while genuine flips score 0.97 or higher. A stricter "must be entailed" rule was tried on real answers and
rejected: a small model rated correct paraphrases as unsupported and wrongly removed about half of the
correct claims, taking correct outcomes from 92% to 46 to 54%. It stays off (`RAG_ENTAILMENT_MIN`).

**What each technique contributed** (on a separate synthetic 30-question set, real models):

| Variant | Right passage ranked 1st | In top 3 |
|---|---:|---:|
| vector only | 0.77 | 0.93 |
| keyword only | 0.67 | 0.90 |
| hybrid (keyword + vector) | 0.73 | 0.93 |
| hybrid + glossary + rerank | 0.90 | 0.97 |

The re-ranker is the clear win. Plain hybrid search was not better than vector-only on that set;
fusion helps most when the two methods fail on different questions.

## Design decisions

- **Verify, do not trust.** The language model proposes; a deterministic verifier disposes. This is why
  refusals are the failure mode, not invented facts.
- **Chunks are verbatim extracted text**, never generated, so a quote can always be checked.
- **One SQLite file** holds keyword index, vector index and versions: nothing to run or pay for.
- **Versioned knowledge bases.** A new version is built beside the live one and switched atomically, so
  replacing documents never serves a half-built index or a stale cached answer.
- **Measure first.** Every change was judged against a real evaluation, and a bug found by hand (for
  example, a re-ranker that only reads the start of long passages) became a test.
- **Free-tier honesty.** Token pacing, bounded retries, an answer cache and a per-client rate limit keep
  it inside provider limits; failures say plainly what happened.

## Security

The full analysis, mapped to the OWASP Top 10 for LLM applications, is in
[docs/THREAT_MODEL.md](docs/THREAT_MODEL.md). Seventeen threats, each tied to a defence and a test:

- A guard refuses attacks on the assistant, including disguised ones, before any model call.
- Documents reach the model only as escaped, quoted data; the answer is then checked claim by claim.
  A claim with a link, markup, a wrong number or a made-up quote is removed, and so is one its own
  source contradicts.
- Uploads are checked by content, size, structure and name; request bodies are size-limited; questions,
  documents and model text are never logged.
- The interface never injects raw HTML and is served under a strict content-security policy.
- Optional bearer token (`RAG_API_TOKEN`), read-only demo mode (`RAG_DEMO_MODE=true`), CORS only for
  named origins. A dependency audit and a secret scan run in CI.

## Known limits

- **One document and one model so far.** A second, independent document would show whether the settings
  generalise.
- **The verifier is strict by design.** It sometimes removes a correct claim that rephrases its source
  (for example, spelling out "kWh" as "kilowatt-hours"); the answer then shows as partial.
- **Near-miss questions.** A question that sounds answerable but is not (a penalty the document never
  states) can still get a related, true but off-target answer.
- **Wording sensitivity.** The model sometimes declines to "explain in simple words" what the document
  states plainly. Refusing is the safe direction.
- **The guard is a filter, not a proof.** The protection that does not depend on wording is the
  verifier and the support check.
- **The support check catches contradictions, not over-claims.** A claim that goes beyond its quote
  without contradicting it passes. It is also a small model: it caught 66 to 100% of flipped claims on a
  synthetic test and can miss a subtle one.
- **Multi-passage citations are incomplete, and an attempted fix did not help.** The answer is usually
  right (92%), but only about half of multi-passage answers cite every passage they needed (50%, 67%
  and 50% across three runs of 12 questions). Some misses are retrieval gaps, some are the model citing
  one source of two, and some are scoring strictness. It is documented, not solved.
- **Fixed: stale cached answers.** Answers were cached per knowledge-base version only, so a "not found"
  cached before a document was uploaded was served afterwards, and a cached answer could still quote a
  document after it was deleted. Uploading or deleting a document now clears that version's cache.
- **The support check has removed correct claims on real answers, and has caught no real contradiction
  yet.** On real runs it wrongly removed correct claims three times (M08, T05 and D116, the last at a
  contradiction score of 0.967). The pattern: a source sentence that lists a pitfall ("Treating
  registration as the same thing as issuance") is read as asserting it, so a correct claim restating it
  as a negative ("registration is not the same as issuance") scores as contradicted. A narrow exemption
  now keeps a negated claim, with no warning words of its own, on a sentence that has warning words
  ("mistake", "error", "avoid"...) or a list of two or more "-ing" items. It did not change the
  synthetic flip results. On a real batch 2 re-run D116 was answered, but that run also scored 98% against
  92% the time before, partly because two verifier removals did not recur, so the run-to-run swing is
  as large as the effect. A different phrasing can still be removed.
  The check's measured value rests on the synthetic flip test, not on real answers.
- **The scores are noisy.** With 12, 10 and 4 questions per group, the same model on the same questions
  moves by 10 to 15 points between runs, so single-run differences should not be read as progress.
- **Free-tier limits distort testing.** Runs hit the daily and per-minute token limits; affected
  questions are retried, but some runs ended with rate-limit errors instead of answers.
- **The verifier can remove a correct claim.** One trap question (T03) is answered correctly but shown
  as partial, because the claim restates a negative statement in different words.
- **No user accounts, no OCR for scanned PDFs.** See the threat model for the rest.

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/status` | Is a model connected, which models, limits, demo mode |
| `POST /api/knowledge-bases/{id}/ask` and `/ask/stream` | Verified, cited answer (streaming sends progress stages) |
| `POST /api/knowledge-bases/{id}/search` | Retrieval only, with a full trace of every stage |
| `GET /api/chunks/{id}` | A source passage with its neighbours, for the citation viewer |
| `GET/POST/DELETE /api/knowledge-bases...` | Manage knowledge bases, versions, documents, glossary |
| `GET /api/evaluations`, `/api/evaluations/{name}` | Saved evaluation results |

Interactive docs at <http://127.0.0.1:8000/api/docs> while it runs.

## Evaluate it yourself

```bash
uv run python -m rag.evaluation.answers --corpus eval/corpus --cases eval/batches/batch_1.jsonl --save my-run
```

Needs the `RAG_LLM_*` settings. The **Answer evaluation (real model)** GitHub workflow does the same
with the key kept as a repository secret. Retrieval-only evaluation (no model needed):
`uv run python -m rag.evaluation.retrieval --corpus eval/sample_corpus --golden eval/sample_golden_hard.jsonl`

## Develop

```bash
uv run pytest               # fast tests, no downloads
uv run pytest -m slow       # tests that load the real embedding model
uv run ruff check . && uv run ruff format --check .
```

The interface is React + TypeScript in `web/`; built files are committed in `src/rag/web/`.

```bash
cd web && npm ci
npm run dev      # hot reload on :5173, proxies /api to the running server
npm test         # component and logic tests
npm run build    # rewrites src/rag/web/ (commit the result; CI checks it is current)
```

```
src/rag/            backend: ingest/, retrieve.py, rerank.py, answer.py, verify.py, guard.py, api/
web/                React + TypeScript interface
eval/               corpus, question sets, saved results
docs/               threat model, demo script, project status
tests/              412 tests
```

## Documents

[Project guide (PDF, beginner-friendly)](docs/RAG_Project_Guide.pdf) · [Threat model](docs/THREAT_MODEL.md) · [Demo script](docs/DEMO_SCRIPT.md) · [Resume text](docs/RESUME.md)

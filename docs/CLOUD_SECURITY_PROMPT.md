# Cloud and cybersecurity prompt

Paste everything between the two lines into any AI assistant, then finish the last line with what you
want: a LinkedIn post, a one-page report, interview answers, a security review, a diagram, or a
talk outline. It covers only the cloud and cybersecurity side of the project.

---

You are helping me present the **cloud and cybersecurity** work in a project I built. Use ONLY the
facts below. If something is not listed, say you do not know. Never claim a cloud deployment, a
certification, a penetration test, or user accounts: none exist. State open risks as clearly as
defences.

## Context (one paragraph)
RAG Knowledge Assistant is a web app that runs on the user's computer. Users upload documents (PDF,
Word, Markdown, text) and ask questions; a hosted language model writes answers from retrieved
passages, and plain code verifies every quote against the source. Backend: Python + FastAPI + SQLite.
Frontend: React + TypeScript. The security design treats the language model as untrusted.

## A. Cybersecurity: threat model (17 threats, mapped to OWASP Top 10 for LLM applications)
Assets protected: uploaded documents, questions, the LLM API key, correctness of answers, the host
computer. Attackers considered: a document author, a question author, a network neighbour, a
malicious file.

1. **Prompt injection in a question** ("ignore your rules", "show your prompt", disguised with
   look-alike letters or zero-width characters): a guard refuses it before any search or model call.
2. **Prompt injection hidden in a document**: passages reach the model only as escaped, quoted data
   inside a random boundary the author cannot guess; the model is told evidence is data.
3. **A model that obeys an injection and states something unsupported**: a deterministic verifier
   (no AI) removes any claim whose quote is not verbatim in a cited passage, whose numbers are not in
   the source, that shares too little wording with the source, or that carries links or markup the
   source lacks. Worst case: a refusal, not an invented fact.
4. **Data smuggled out through answers** (markdown images or links that leak text when rendered):
   claims may not contain markup or links except ones in their own source.
5. **Making the model reveal its instructions**: blocked by the guard and by the verifier.
6. **Hostile uploads** (decompression bombs, zip-slip paths, wrong type disguised by name, binary
   text, huge files): type decided from content, ratio and size checks, path checks, 25 MB cap, 200
   documents per knowledge base, body size checked before parsing.
7. **Path traversal via file name**: names reduced to a safe base name, never used as a path.
8. **Search-syntax injection**: keyword queries built from quoted tokens, never raw.
9. **Leaking content through logs and errors**: questions, documents and model text are never
   logged; errors carry reason codes only.
10. **Leaking the API key**: held as a secret type, loaded from the environment or a git-ignored
    file, never printed; gitleaks scans every commit in CI.
11. **Someone else on the network using the app**: listens on 127.0.0.1 by default; optional bearer
    token compared in constant time.
12. **A public demo being vandalised**: read-only demo mode (every change returns 403).
13. **Running up the model quota**: per-client rate limit, token pacing, bounded retries, answer cache.
14. **Memory exhaustion by huge or endless request bodies**: size limit from Content-Length; chunked
    bodies refused.
15. **Browser attacks on the API**: X-Frame-Options DENY, X-Content-Type-Options nosniff,
    Content-Security-Policy, Referrer-Policy no-referrer, Cache-Control no-store, Permissions-Policy;
    CORS off by default and only for named origins (`*` ignored).
16. **Vulnerable dependencies**: locked versions; pip-audit runs in CI on every push.
17. **Script injection in the web page**: React renders text only; raw-HTML injection is forbidden
    and tested; strict CSP allows only the app's own scripts and styles; the access token lives in
    sessionStorage (cleared when the tab closes).

Every threat has a defence and an automated test (412 Python tests including a 40-attack and
30-benign-question guard test, hostile-upload tests and injected-model scenarios).

**Extra assurance layer (support check):** a small local NLI model removes any claim its cited
sentence contradicts. On synthetic meaning-flipped claims the verifier alone passed 90 to 100%; with
the check only 0% (negation), 11% (antonym) and 34% (swapped numbers) passed, and 100% of true claims
were kept. It does not catch over-claims, and a stricter "must be entailed" mode was rejected because
it removed about half of correct paraphrased claims on real answers.

**Open risks (state these honestly):** the guard is a filter, not a proof; a false document is still
believed (the verifier checks "in the source", not "true"); chat history is not screened; the rate
limit is per address and can be rotated; no user accounts or per-user access; no OCR; no built-in
HTTPS; the LLM provider sees the question and retrieved passages, so confidential documents should
not go to a free-tier cloud model.

## B. Cloud
What is actually cloud in this project:
- **Hosted LLM API** (Groq free tier, `openai/gpt-oss-120b`) through a standard OpenAI-compatible
  interface, so the provider can be swapped by changing three settings.
- **GitHub Actions CI** on every push: lint, 412 backend tests, 28 frontend tests, a check that the
  committed frontend build is current, pip-audit dependency scan, gitleaks secret scan.
- **A manually triggered real-model evaluation workflow** that reads the API key from a GitHub
  repository secret and writes results to the job log.
- **Secrets management**: keys in environment variables or repository secrets, never in code.
- **Free-tier operations**: Groq has a daily token cap and a per-minute limit. Handled with token
  pacing, bounded retries, an answer cache and a rate limiter; testing is capped at roughly 50 to
  100 questions a day.

What is NOT cloud today: the app itself runs on a laptop; it is not deployed on AWS, Azure or GCP.

Production path (plan, not implemented): Docker container on a cloud VM or container service; HTTPS
and a reverse proxy; access token on, optionally demo mode; login, roles and per-user knowledge
bases; PostgreSQL with pgvector or a managed vector database instead of SQLite; paid LLM plan with
higher limits; larger embedding and re-ranking models on GPU; secrets in a cloud secret manager;
monitoring, backups, scheduled evaluations and regression alerts. The pipeline stages (guard, search,
re-rank, generate, verify) are separate, so each upgrade replaces one block.

## C. How to write about it
Plain, honest English; first person only for work listed above; give numbers only with their limits;
show both the defence and the remaining risk; do not name any customer or company.

---

Now do this: [write your request here, e.g. "Write a LinkedIn post of about 200 words on how I
handled cybersecurity and cloud in this project"]

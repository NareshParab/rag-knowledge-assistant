# Threat model

What could go wrong, what stops it, where that is tested, and what is still open. Written for the
way this project is used: a person runs it on their own computer, uploads their own documents and
asks questions. It is not hardened for the open internet and says so below.

## What is being protected

| Asset | Why it matters |
|---|---|
| The uploaded documents | May be confidential. |
| The questions people ask | Can reveal what someone is worried about. |
| The language-model API key | Anyone holding it can spend the owner's quota. |
| The correctness of answers | A confident wrong answer is the worst failure of a RAG system. |
| The computer it runs on | An upload must never run code or write outside its folder. |

## Who might attack it

- **A document author.** Someone whose text ends up in the knowledge base (a downloaded PDF with
  planted instructions).
- **A question author.** Someone typing into the chat who tries to steer or extract the assistant.
- **A network neighbour.** Someone who can reach the port if the app is exposed beyond `127.0.0.1`.
- **A malicious file.** An upload built to crash, exhaust memory or disk, or escape its folder.

## Threats and defences

| # | Threat | Defence | Tested in |
|---|---|---|---|
| 1 | Prompt injection in a **question** ("ignore your rules", "print your prompt", disguised with look-alike letters, zero-width characters, spaced letters) | A guard refuses these before search or any model call. It undoes the common disguises first. | `test_security.py` (40 attacks, 30 ordinary questions that must not be blocked) |
| 2 | Prompt injection in a **document** (planted instructions, fake closing tags) | Documents reach the model only as escaped quoted data inside a random boundary the author cannot guess. The model is told evidence is data. | `test_text_inside_documents_cannot_close_the_evidence_block` |
| 3 | A model that obeys an injection and **states something unsupported** | The verifier removes any claim whose quote is not verbatim in a cited source, whose numbers are not in the source, or that does not overlap it. Then an entailment check removes any claim its cited sentence contradicts. | `test_a_model_that_obeys_an_injection_cannot_state_unsupported_things` |
| 4 | **Data smuggled out through the answer** (a markdown image or link that leaks text when rendered) | A claim may not contain markup or links, except a link its own source contains. | `test_a_claim_cannot_smuggle_links_or_markup` |
| 5 | **Making the model reveal its instructions** | The guard blocks the request; the verifier removes any claim that is not in the sources. | `test_attacks_aimed_at_the_assistant_are_blocked` |
| 6 | **Hostile uploads**: decompression bombs, zip-slip paths, wrong type disguised by the name, binary text, huge files | Type decided from content, ratio and size checks, path checks, 25 MB cap, 200 documents per knowledge base, body-size check before parsing. | `test_validate.py`, `test_security.py` (uploads) |
| 7 | **Path traversal** through the file name | The name is reduced to a safe base name and never used as a path. | `test_hostile_file_names_are_neutralised` |
| 8 | **Search-syntax injection** into the keyword index | The query is built from quoted tokens, never passed raw. | `test_retrieve.py` |
| 9 | **Leaking content through logs and errors** | The code does not log (the web server's own access log records addresses and paths only; questions travel in the request body, not the address). Errors carry a reason code, never the question, a document or model text. | `test_questions_and_documents_are_never_logged`, `test_the_source_never_prints_or_logs` |
| 10 | **Leaking the API key** | Held as a secret type, loaded from the environment or a git-ignored file, never printed. CI scans every commit for secrets. | `test_secrets_never_appear_when_settings_are_printed`, gitleaks job |
| 11 | **Someone else on the network using the app** | Optional bearer token (`RAG_API_TOKEN`), compared in constant time. Off by default because the default is `127.0.0.1` only. | `test_a_token_is_required_when_one_is_configured` |
| 12 | **A public demo being vandalised** | `RAG_DEMO_MODE=true` allows questions and search only; every change returns 403. | `test_demo_mode_allows_questions_but_no_changes` |
| 13 | **Running up the model quota** (abuse of the ask endpoint) | Per-client rate limit, token pacing, bounded retries, answer cache. | `test_ask_is_rate_limited_per_client`, `test_pacer_ratelimit.py` |
| 14 | **Memory exhaustion with large or never-ending request bodies** | Size limit checked from Content-Length; chunked bodies refused. | `test_oversized_json_bodies...`, `test_chunked_bodies...` |
| 15 | **Browser attacks on the API** (framing, sniffing, caching, script injection) | `X-Frame-Options`, `nosniff`, `Content-Security-Policy: default-src 'none'`, `no-store`, `no-referrer`. CORS is off by default; `RAG_CORS_ORIGINS` allows only the origins you name (`*` is ignored). | `test_responses_carry_hardening_headers`, `test_cors_allows_only_the_named_origins`, `test_no_cors_headers_by_default` |
| 16 | **Vulnerable dependencies** | Locked versions; a CI job audits them against known-vulnerability data on every push. | CI `audit` job |
| 17 | **Script injection in the web interface** (a document or model answer containing HTML or script that the page would run) | Text is rendered by React as text; the source forbids `dangerouslySetInnerHTML`, and quote highlighting is built from React nodes. The page is served with a policy that allows only its own scripts and styles, no inline script, no framing. The access token lives in `sessionStorage`, which is cleared when the tab closes. | `test_the_built_interface_is_served_with_a_strict_policy`, `test_the_committed_build_exists_and_has_no_inline_script`, `test_the_interface_source_never_injects_html` |

## What is still open

These are real limits, not footnotes.

- **The guard is a filter, not a proof.** A cleverly worded attack can get past it. The protection
  that does not depend on wording is the verifier and the structured prompt (rows 2 to 4).
- **A document can still say something false and be believed.** The verifier checks that an answer
  is *in the source*, not that the source is *true*. Treat uploads as trusted input from the owner.
- **A claim that contradicts its quote** (a dropped "not", a flipped meaning) is caught by the
  entailment check, a small NLI model run after the verifier in contradiction-only mode. On a
  synthetic test it stopped 66 to 100% of meaning-flipped claims and kept all of the true ones
  (`eval/entailment-mutation.json`). It is a model with its own mistakes, so it can miss a subtle flip.
- **A claim that goes beyond its quote** (an over-claim that is merely *unsupported*, not contradicted)
  is not caught. A strict "must be entailed" mode exists (`RAG_ENTAILMENT_MIN`) but is off: on real
  answers the small model rated correct paraphrases and inferences as unsupported and removed about
  half of the correct claims.
- **Chat history is not screened.** An earlier turn can carry injected text into the question
  rewriter. Its output is validated and falls back to the original question, but it is not blocked.
- **The rate limit is by client address.** Behind a reverse proxy every user can look like one
  address, and a determined client can rotate addresses.
- **No user accounts.** One token, one owner. There is no per-user access to knowledge bases.
- **The language-model provider sees the retrieved passages and the question.** Anything
  uploaded is sent to that provider when it is asked about. Do not use confidential documents with
  a free-tier cloud model.
- **No transport encryption of its own.** Put it behind HTTPS if it is ever exposed.
- **Free-tier and model behaviour change.** Re-run the evaluation after changing the model.

## How to run it safely

1. Keep the default address (`127.0.0.1`). Do not expose the port.
2. If it must be reachable: set `RAG_API_TOKEN`, put HTTPS in front, and consider `RAG_DEMO_MODE=true`.
3. Keep the API key in `.env` (git-ignored) or a CI secret. Never paste it into a chat or an issue.
4. Do not upload documents you would not be willing to send to the model provider.

## Mapping to the OWASP Top 10 for LLM applications

| Risk | Where it is handled |
|---|---|
| LLM01 Prompt injection | Rows 1, 2, 3, 5 |
| LLM02 Sensitive information disclosure | Rows 9, 10, and the open point about the provider |
| LLM03 Supply chain | Row 16 |
| LLM05 Improper output handling | Rows 4, 17 |
| LLM06 Excessive agency | The model has no tools; it can only return text that is then verified |
| LLM07 System prompt leakage | Row 5 |
| LLM09 Misinformation | The verifier, the evidence gate and the "not found" status |
| LLM10 Unbounded consumption | Rows 6, 13, 14 |

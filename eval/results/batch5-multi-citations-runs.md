# Batch 5 (26 reasoning questions): the multi-passage citation fix, real model

Model: Groq `openai/gpt-oss-120b`. Corpus: `eval/corpus`. Questions: `eval/batches/batch_5_reasoning.jsonl`
(12 multi-passage, 10 trap, 4 single-passage). Branch `multi-citations`. Numbers read from the GitHub
Actions logs; the raw result files could not be downloaded from the build environment.

| Run | Support-check threshold | Status accuracy | Multi: all evidence cited | Multi: answer text right | Trap: status | Citation precision |
|---|---:|---:|---:|---:|---:|---:|
| Before the fix (earlier two runs, check off / on) | 0.7 | 92% | 42% / 50% | 92% | 90% | n/a |
| Run 1 after the fix | 0.7 | 96% | 50% | 92% | 90% | 84% |
| Run 2 after the fix (added per-case miss logging) | 0.7 | 88% | 67% | 83% | 80% | 79% |
| Run 3 after the fix | 0.85 | 92% | 50% | 92% | 80% | 78% |

Conclusion: no reliable improvement. Differences between runs are within the run-to-run swing of the
same model on the same questions (12-question groups).

## What the misses were (local check, no model, four cases only)

| Case | Evidence reached the model | Cause |
|---|---|---|
| M03 | 1 of 2 passages | retrieval gap: the second passage is never returned by search |
| M04 | both | model cited two passages but not the one with the frameworks list |
| M05 | both | model cited a different passage that states the same fact in other words; scoring counts a miss |
| M08 | both | model cited two passages but not the Energy Conservation Act one |

M06 and M09 (missed only in run 3) were not examined.

## Support-check false removals

At threshold 0.7 two correct claims were removed as "contradicted" (scores 0.767 and 0.754) in run 2.
Genuine meaning flips on the synthetic benchmark score 0.97 or higher. Threshold now 0.85. In run 3 no
claim was removed as contradicted. One of the two affected questions ended in a rate-limit error, so it
was not re-confirmed on a real answer.
Synthetic flip benchmark at 0.85: negation 0% pass, antonym 11%, swapped numbers 34%, true claims 100% kept.

# Batch 2 re-run on the merged code (main, 98ed7e3), real model, support check on

Corpus `eval/corpus`, 52 questions, `openai/gpt-oss-120b`. Numbers read from the GitHub Actions log.

| Status accuracy | Wrongly refused | Refusals correct | Citation precision | Latency p50 / p95 |
|---:|---:|---:|---:|---:|
| 92% (4 wrong) | 2% | 100% | 88% | 3.0 s / 21.9 s |

Earlier clean-corpus runs of batch 2 (before the support check existed): 94% and 96%.

The four wrong cases: D116 (the support check removed a correct claim, contradiction score 0.967, a
negated restatement of a pitfall sentence); D047 and D144 (verifier: quote not found word for word);
D071 (verifier: low word overlap). A narrow "pitfall restatement" exemption was added afterwards; it is
not yet confirmed on a real run.

## Batch 2 again, with the pitfall exemption (branch claude/fervent-edison-2c8vps, 04bd158)

98% status accuracy (1 wrong of 52), wrongly refused 2%, refusals correct 100%, citation precision 87%,
latency p50 / p95 3.6 s / 22.0 s. D116 was answered. The only wrong case was D071 (verifier, low word
overlap). D047 and D144 (verifier quote-not-found) did not recur, so part of the gain from 92% is
run-to-run variation in the model's quotes, not the exemption. One run each; treat 92% vs 98% as noise-level.

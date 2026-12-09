# Contract QA: fine-tune a small model, or prompt a big one?

**Question:** for pulling key clauses out of commercial contracts (governing law, renewal term,
cap on liability…), is it worth fine-tuning a small model, or should you just prompt a hosted
long-context model?

**Data:** [CUAD v1](https://www.atticusprojectai.org/cuad) (CC BY 4.0), 510 real contracts
annotated by legal experts. This project uses 10 business-critical clause types, and every split
is by contract, so the test contracts are never seen during training or tuning.

## Systems

| System | Training | Runs on |
|---|---|---|
| Keyword rules | none | anywhere |
| RoBERTa-base SQuAD 2.0 (zero-shot) | none on contracts | GTX 1660 / CPU |
| RoBERTa-base fine-tuned on 367 contracts | est. ~30 min on a GTX 1660 (not yet run) | GTX 1660 / CPU / SageMaker |
| Amazon Nova Micro / Lite / Pro, prompted | none | Bedrock |

## Results

Test set: 102 contracts, 1,020 questions; 55% of questions have a clause.

| System | Span F1 | Presence F1 | Token F1 | Latency/question | $/1k questions | Quotes grounded |
|---|---|---|---|---|---|---|
| **Fine-tuned RoBERTa (125M, 10 min on one GPU)** | **0.819** (0.797–0.842) | **0.897** | **0.874** | 106 ms (GPU) | ~0 (local) | 100% |
| Amazon Nova Pro, prompted | 0.623 (0.595–0.652) | 0.844 | 0.691 | 553 ms | $0.99 | 98% |
| Amazon Nova Lite, prompted | 0.607 (0.571–0.640) | 0.849 | 0.629 | 364 ms | $0.07 | 97% |
| Amazon Nova Micro, prompted | 0.572 (0.535–0.607) | 0.838 | 0.583 | 198 ms | $0.04 | 95% |
| Keyword rules | 0.277 (0.241–0.312) | 0.755 | 0.298 | <1 ms | 0 | 100% |
| Same RoBERTa, no contract training (SQuAD 2.0 only) | 0.041 (0.028–0.055) | 0.718 | 0.102 | 97 ms | ~0 | 100% |

Ranges are 90% bootstrap intervals over contracts. Nova latency is per contract (all ten questions in one call)
divided by ten. All three Nova runs on the full test set cost $1.13 together (2026-12-08).

1. **Fine-tuning wins clearly.** The fine-tuned model beats the best Nova model by 0.20 span F1 (paired bootstrap
   90% range 0.16–0.23; better in 100% of resamples), at a fifth of the latency and no per-question cost.
2. **But only after training on contracts.** The same model trained only on general Q&A (SQuAD) scores 0.04: it
   rarely dares to answer. Ten minutes on CUAD's training contracts is the whole difference.
3. **Bigger Nova helps a little.** Pro is 14x the price of Lite for +0.016 span F1, a gap the data can't separate
   from zero (paired range -0.01 to +0.05).
4. **Much of Nova's gap is where it starts and stops quoting.** The annotators mark just the date ("August 24,
   1995"); Nova quotes the whole opening sentence around it. On Agreement Date, 64 of Nova Pro's 72 answers contain
   the right date but only 9 pass the strict overlap test (score 0.11 vs the fine-tune's 0.90). Counting a quote
   that *contains* the gold text as a hit (`scripts/boundary_check.py`), span F1 becomes fine-tuned 0.836, Pro 0.787,
   Lite 0.735, Micro 0.692: the fine-tune still wins, but by 0.05 (paired 0.02–0.08), not 0.20. That relaxed rule
   forgives any over-long quote, so it flatters the prompted models; the truth is between the two numbers. Nova also
   skips blank template dates ("[ ] day of [ ], 2020") that the annotators marked: 21 of its misses on Agreement Date.
5. **Prompted quotes are mostly real.** 95–98% of Nova's quotes are found in the contract (fuzzy match ≥ 90);
   3–7 of 102 replies per model did not parse as JSON.

## Run

See [CLAUDE.md](CLAUDE.md). Short version:
`python -m cqa fetch && python -m cqa prepare && python -m cqa keyword`.

## Metrics

A predicted span counts as correct when its word overlap with a gold span is at least 50% (CUAD's
Jaccard rule). Span precision is the share of predictions that are correct; span recall is the
share of present clauses that were found. Presence F1 asks only whether the system correctly said
the clause exists. For generative models, *grounding* checks that every quote really appears in
the contract.

Prior work and how this differs: [PRIOR_ART.md](PRIOR_ART.md).

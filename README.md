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
| Keyword rules | 0.277 | 0.755 | 0.298 | <1 ms | 0 | 100% |
| *fine-tuned, zero-shot and Nova runs pending* | | | | | | |

The keyword baseline usually knows *whether* a clause is present, but rarely quotes the right
sentence.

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

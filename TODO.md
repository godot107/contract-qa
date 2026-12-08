# TODO

Parked 2026-10-13 (Trello #86 moved to Queued). Blockers: reboot for the GPU driver mismatch, then `aws login` + Nova model access.

## Housekeeping
- [ ] Push to GitHub as a **private** repo (godot107/contract-qa)

## Phase 1: local (now)
- [x] CUAD fetch/prepare, contract-level split, metrics, keyword baseline (test span F1 0.28)
- [x] GPU works (RTX 5060 Ti 16 GB since 2026-12-03)
- [x] Zero-shot SQuAD2 model on val/test (2026-12-08): test span F1 0.041 [0.028, 0.055], presence F1 0.718
- [x] Fine-tune roberta-cuad10 (3 epochs, fp16, 10 min on the 5060 Ti), threshold on val (11.7): test span F1
      **0.819 [0.797, 0.842]** (P 0.774 R 0.869), presence F1 0.897, token F1 0.874, 106 ms/question. Log: logs/gpu-20261208.log
- [ ] Per-category table plus a PR curve from margins; error analysis on 20 misses

## Phase 2: Bedrock
- [ ] `aws login`; enable Nova access; verify prices and set `prices.verified: true`
- [ ] Smoke: `eval-bedrock --model nova-micro --limit 3`; check parse failures and grounding
- [ ] Full test on nova-micro, nova-lite, nova-pro (est. ~$1.50 total)
- [ ] Paired bootstrap on span F1: fine-tuned vs best Nova; cost and latency table

## Phase 3: SageMaker (MLOps depth, #86)
- [ ] CloudFormation: budget stack, execution role, S3 bucket; CloudBurn scan + CI
- [ ] SageMaker training job (HF PyTorch container, spot) reproducing the local run
- [ ] Model registry + serverless endpoint (CPU); API Gateway in front; latency and $/1k
- [ ] Teardown script; same-session teardown verified
- [ ] Close #63, #1, #24 on Trello when done

## Write-up
- [ ] README results table, "when is fine-tuning worth it" section, blog
- [ ] Textbook-kb review of the design (transformers / NLP / MLOps books)

# TODO

Parked 2026-10-13 (Trello #86 moved to Queued). Blockers: reboot for the GPU driver mismatch, then `aws login` + Nova model access.

## Housekeeping
- [ ] Push to GitHub as a **private** repo (godot107/contract-qa)

## Phase 1: local (now)
- [x] CUAD fetch/prepare, contract-level split, metrics, keyword baseline (test span F1 0.28)
- [ ] Reboot (NVIDIA driver/library mismatch), then confirm `torch.cuda.is_available()`
- [ ] Zero-shot SQuAD2 model on val/test (GPU)
- [ ] Fine-tune roberta-cuad10 (3 epochs, fp16), tune the threshold on val, score test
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

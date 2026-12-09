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
- [x] `aws login`; Nova access works; prices verified against the AWS Pricing API 2026-12-08 (`botocore[crt]` added for aws login creds)
- [x] Smoke: 3 contracts, 0 parse failures, $0.0001
- [x] Full test 2026-12-08: span F1 micro 0.572, lite 0.607, pro 0.623; $1.13 total; grounded 95-98%, parse failures 7/3/4
- [x] Paired bootstrap: fine-tuned - Nova Pro = +0.196 [0.161, 0.227]; Pro - Lite = +0.016 [-0.013, 0.047]. README table
- [x] Error analysis (12-09, scripts/boundary_check.py): boundary convention confirmed. Nova quotes the sentence, gold is the
      date (Agreement Date: 64/72 answers contain gold, 9 strict). Containment-relaxed span F1: FT 0.836, Pro 0.787,
      Lite 0.735, Micro 0.692; FT - Pro = +0.048 [0.017, 0.080]. Nova also skips blank template dates (21 misses).
- [ ] Prompt v2: "quote the shortest exact span; for dates quote only the date, including blanks like [ ]" + 2 examples;
      rerun Pro + Lite (~$1.10) to see how much of the 0.20 strict gap a prompt fix closes

## Phase 3: SageMaker (MLOps depth, #86)
- [ ] CloudFormation: budget stack, execution role, S3 bucket; CloudBurn scan + CI
- [ ] SageMaker training job (HF PyTorch container, spot) reproducing the local run
- [ ] Model registry + serverless endpoint (CPU); API Gateway in front; latency and $/1k
- [ ] Teardown script; same-session teardown verified
- [ ] Close #63, #1, #24 on Trello when done

## Write-up
- [ ] README results table, "when is fine-tuning worth it" section, blog
- [ ] Textbook-kb review of the design (transformers / NLP / MLOps books)

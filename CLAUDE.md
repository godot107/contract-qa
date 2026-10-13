# contract-qa

Trello #86 (folds in #63 Fine Tuning Transformer). **Question: when is fine-tuning a small model
worth it compared with prompting a hosted long-context model?** "Not here" is a valid answer.

Task: clause extraction from commercial contracts. CUAD v1 (CC BY 4.0) is framed as extractive QA;
we use 10 of its 41 clause types. Every system is scored on the same contract-level test split:
- span P/R/F1, where a match is Jaccard ≥ 0.5 (the CUAD rule);
- presence F1;
- token F1;
- latency;
- $/1k questions;
- for generative models, the *grounding rate* (is each quoted span really in the contract?).

| System | What it is |
|---|---|
| `keyword` | One regex per clause type, first matching sentence (the classic baseline) |
| `zeroshot-roberta-squad2` | `deepset/roberta-base-squad2` with no contract training |
| `roberta-cuad10` | The same checkpoint fine-tuned on 367 training contracts (GTX 1660, fp16) |
| `bedrock-nova-{micro,lite,pro}` | Amazon Nova via the Converse API, one call per contract, JSON quotes |

## Run

```bash
source .venv/bin/activate        # own venv: torch cu130 + requirements.txt, pip install -e .
pytest -q                        # 11 tests, no AWS, ~6 s
python -m cqa fetch && python -m cqa prepare
python -m cqa keyword
python -m cqa zeroshot [--limit N]          # --limit = N shortest contracts, for CPU smoke tests
python -m cqa train                         # GPU: needs a working driver (see below)
python -m cqa eval-local --name roberta-cuad10
aws login && python -m cqa eval-bedrock --model nova-lite --limit 5   # small paid smoke first
python -m cqa report                        # markdown table for the README
```

## Key decisions

- **No leakage:** a contract is in exactly one of train/val/test. CUAD's own split is by contract;
  val is 10% of the training contracts. The no-answer threshold is tuned on val, never on test.
- **Long contracts:** sliding 384-token windows with a stride of 128, and negative windows
  downsampled 1:1 (CUAD paper). Prediction takes the best span across windows against the best
  "no answer" score.
- **Fairness:** every system gets the same questions, using CUAD's own clause definitions (the
  "Details:" text). Nova reads the whole contract (up to ~85k tokens) in one call for all 10
  clause types; the per-question latency and cost are amortised.
- **Cost guard:** `bedrock.preflight` refuses runs estimated above `bedrock.max_usd` (config.yaml).
  Prices are unverified list prices until `prices.verified: true`. The full test set on Nova Lite
  is about $0.10; on Nova Pro about $1.20.
- **No pickle:** fine-tuned weights are saved as safetensors (`save_pretrained(safe_serialization=True)`),
  and loading uses `use_safetensors=True`.
- **Models:** the EDU account can't use Bedrock Marketplace models (Claude included), so only
  AWS-served Nova. Enable Nova model access in the Bedrock console first.

## Environment notes

- **GPU:** GTX 1660 (6 GB, Turing, fp16). On 2026-10-13 `nvidia-smi` reported "Driver/library version
  mismatch", which means the driver was updated without a reboot. **Reboot before training.**
  `local_qa.device()` falls back to CPU: fine for `--limit` smoke tests (2 short contracts take about 35 s),
  far too slow for full runs (long contracts have hundreds of windows).
- Later phase (#86 MLOps depth): a SageMaker training job (HF container, spot), a model registry, a
  serverless endpoint behind API Gateway, and Model Monitor. That needs CloudFormation, a budget
  stack and a CloudBurn scan, and endpoints are torn down in the same session.

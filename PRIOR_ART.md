# Prior art

## The dataset and its baseline
**CUAD v1** (Hendrycks, Burns, Chen & Ball, "CUAD: An Expert-Annotated NLP Dataset for Legal
Contract Review", NeurIPS 2021 Datasets track; CC BY 4.0).
- **Contents:** 510 commercial contracts from SEC EDGAR, with 13,000+ labels across 41 clause types
  annotated by law students and reviewed by lawyers. It's framed as SQuAD 2.0-style extractive QA.
- **Their method:** fine-tune BERT/RoBERTa/DeBERTa on sliding windows, downsampling the windows
  that have no answer, and match spans with Jaccard ≥ 0.5.
- **Their metrics:** AUPR and precision at 80% / 90% recall, because a lawyer wants high recall.
- **Headline finding (as I recall the paper; check the exact numbers before quoting):** model size
  and in-domain pretraining help, but performance is far from solved, roughly in the 40s AUPR for
  RoBERTa-large and DeBERTa-xlarge. Many clause types are rare.

**What we adopt:** the contract-level split, windowing with negative downsampling, and the
Jaccard ≥ 0.5 match rule.

**What we change:**
- 10 of the 41 clause types, so it trains on 6 GB of VRAM.
- Span P/R/F1 at a threshold tuned on validation data, instead of AUPR. A prompted LLM gives no
  confidence score, so a threshold-free curve can't be compared fairly. Fine-tuned models also
  report margins, so a PR curve can be added later.

## Community models (Hugging Face Hub, 2026-10-13)
| Model | Downloads | Note |
|---|---|---|
| `Rakib/roberta-base-on-cuad` | 5.4k | RoBERTa-base on CUAD. **Check which split it trained on** before using it as a reference: if it saw CUAD's test contracts, scoring it on our test set is leakage. |
| `akdeniz27/roberta-base-cuad`, `akdeniz27/deberta-v2-xlarge-cuad` | 1.9k / 0.1k | Same caveat. |
| `Ihteshamstar/qwen3-4b-cuad-extractor` | 0.5k | A generative 4B model fine-tuned for CUAD extraction, which is the "middle path" between our two systems. |

## Our differentiated angle
Most CUAD work compares encoder models with each other. This project asks the practical question
the card poses: **is fine-tuning a small model worth it compared with prompting a hosted
long-context model**, on the same contracts and metrics, including cost, latency and *quote
grounding*?

Grounding means checking whether the hosted model's quoted text really appears in the contract.
An extractive model can't invent text; a generative one can.

The honest outcome may be "the hosted model wins on accuracy and loses on cost and control".

## Still to do
- Read the CUAD paper's tables and the code of the top Hub model (including its split) before
  quoting any numbers against them.

"""Fine-tuned extractive QA over long contracts (sliding windows), Hugging Face transformers.

Contracts run to ~85k tokens, so each (question, contract) becomes many 384-token windows with a
128-token overlap. Training labels a window with the answer's token span if the whole answer
fits, else the [CLS] position ("no answer here"). Most windows are negatives; like the CUAD paper
we downsample them (`neg_ratio`) so the model doesn't learn to always abstain.

Prediction takes the best span across all windows and compares it with the best "no answer"
score; `threshold` (tuned on val) trades recall for precision.
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch

from . import config


def device():
    if torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda")
            return torch.device("cuda")
        except RuntimeError as e:          # e.g. driver/library mismatch until a reboot
            print(f"CUDA unusable ({e}); falling back to CPU")
    return torch.device("cpu")


def windows(tokenizer, question, context, max_length, stride):
    return tokenizer(question, context, truncation="only_second", max_length=max_length, stride=stride,
                     return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length")


def training_features(tokenizer, records, contracts, max_length, stride, neg_ratio, seed=42):
    """Window features with start/end labels; negatives downsampled to neg_ratio x positives."""
    pos, neg = [], []
    for r in records:
        enc = windows(tokenizer, r["question"], contracts[r["contract"]], max_length, stride)
        spans = [(a["start"], a["start"] + len(a["text"])) for a in r["answers"]]
        for w in range(len(enc["input_ids"])):
            seq = enc.sequence_ids(w)
            offsets = enc["offset_mapping"][w]
            ctx_idx = [i for i, s in enumerate(seq) if s == 1]
            c0, c1 = offsets[ctx_idx[0]][0], offsets[ctx_idx[-1]][1]
            feat = {"input_ids": enc["input_ids"][w], "attention_mask": enc["attention_mask"][w]}
            inside = [(s, e) for s, e in spans if s >= c0 and e <= c1]
            if not inside:
                neg.append({**feat, "start_positions": 0, "end_positions": 0})
                continue
            for s, e in inside:            # one feature per answer that fits in this window
                st = next(i for i in ctx_idx if offsets[i][1] > s)
                en = next(i for i in reversed(ctx_idx) if offsets[i][0] < e)
                pos.append({**feat, "start_positions": st, "end_positions": en})
    rng = random.Random(seed)
    keep = min(len(neg), int(neg_ratio * len(pos)))
    feats = pos + rng.sample(neg, keep)
    rng.shuffle(feats)
    return feats, {"positive_windows": len(pos), "negative_windows": len(neg), "negatives_kept": keep}


def train(records, contracts, out_dir: Path, base_model=None):
    from datasets import Dataset
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer, Trainer, TrainingArguments, default_data_collator

    c = config.load()["local"]
    base_model = base_model or c["base_model"]
    tok = AutoTokenizer.from_pretrained(base_model)
    feats, stats = training_features(tok, records, contracts, c["max_length"], c["stride"], c["neg_ratio"])
    print("training windows:", stats)
    ds = Dataset.from_list(feats)
    model = AutoModelForQuestionAnswering.from_pretrained(base_model)
    dev = device()
    args = TrainingArguments(
        output_dir=str(out_dir / "_checkpoints"), num_train_epochs=c["epochs"], learning_rate=c["lr"],
        per_device_train_batch_size=c["batch_size"], gradient_accumulation_steps=c["grad_accum"],
        warmup_steps=0.1, weight_decay=0.01,          # transformers 5: a float is a ratio fp16=bool(c["fp16"]) and dev.type == "cuda",
        use_cpu=dev.type == "cpu", logging_steps=50, save_strategy="no", report_to=[], seed=42)
    Trainer(model=model, args=args, train_dataset=ds, data_collator=default_data_collator).train()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)       # safetensors, not pickle
    tok.save_pretrained(out_dir)
    return stats


class Extractor:
    """Load a QA model once; predict the best span (and its margin over 'no answer')."""

    def __init__(self, model_dir_or_name, batch_size=32):
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        c = config.load()["local"]
        self.c, self.batch_size = c, batch_size
        self.dev = device()
        self.tok = AutoTokenizer.from_pretrained(model_dir_or_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_dir_or_name, use_safetensors=True)
        self.model.to(self.dev).eval()

    @torch.no_grad()
    def predict(self, question, context):
        c = self.c
        enc = windows(self.tok, question, context, c["max_length"], c["stride"])
        ids = torch.tensor(enc["input_ids"])
        mask = torch.tensor(enc["attention_mask"])
        starts, ends = [], []
        for i in range(0, len(ids), self.batch_size):
            with torch.autocast(self.dev.type, enabled=self.dev.type == "cuda"):
                out = self.model(input_ids=ids[i:i + self.batch_size].to(self.dev),
                                 attention_mask=mask[i:i + self.batch_size].to(self.dev))
            starts.append(out.start_logits.float().cpu())
            ends.append(out.end_logits.float().cpu())
        S, E = torch.cat(starts).numpy(), torch.cat(ends).numpy()
        null = float(np.min(S[:, 0] + E[:, 0]))            # most confident "no answer" anywhere
        best, best_score = None, -np.inf
        for w in range(len(S)):
            seq = enc.sequence_ids(w)
            off = enc["offset_mapping"][w]
            ctx = np.array([s == 1 for s in seq])
            s_idx = np.argsort(S[w])[::-1][: c["n_best"]]
            e_idx = np.argsort(E[w])[::-1][: c["n_best"]]
            for si in s_idx:
                if not ctx[si]:
                    continue
                for ei in e_idx:
                    if not ctx[ei] or ei < si or ei - si + 1 > c["max_answer_tokens"]:
                        continue
                    score = S[w, si] + E[w, ei]
                    if score > best_score:
                        best_score, best = score, (off[si][0], off[ei][1])
        if best is None:
            return "", -np.inf
        return context[best[0]:best[1]], float(best_score - null)


def run(extractor, records, contracts):
    """Raw predictions with margins and per-question latency (seconds)."""
    out = []
    for r in records:
        t0 = time.perf_counter()
        text, margin = extractor.predict(r["question"], contracts[r["contract"]])
        out.append({"contract": r["contract"], "category": r["category"], "text": text, "margin": margin,
                    "latency_s": time.perf_counter() - t0})
    return out


def apply_threshold(raw, threshold):
    return {(p["contract"], p["category"]): ([p["text"]] if p["margin"] > threshold and p["text"] else []) for p in raw}


def tune_threshold(raw, records, thr_jaccard=0.5):
    """Pick the margin threshold that maximises span F1 on the validation split."""
    from .metrics import evaluate
    grid = np.unique(np.quantile([p["margin"] for p in raw if np.isfinite(p["margin"])], np.linspace(0, 1, 41)))
    best = max(grid, key=lambda t: evaluate(records, apply_threshold(raw, t), thr_jaccard)[0]["overall"]["span_f1"])
    return float(best)

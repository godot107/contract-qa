"""Scoring for clause extraction, shared by every system.

Each item is one (contract, category) with gold spans (possibly none) and predicted spans
(possibly none). Following CUAD (Hendrycks et al., 2021), a predicted span *matches* a gold span
when their word-level Jaccard similarity is at least 0.5.

Reported:
  presence_*  : did the system correctly say whether the clause exists? (precision/recall/F1)
  span_*      : CUAD-style. Recall = share of items with a clause where some prediction matches a
                gold span. Precision = share of items with a prediction where it matches.
  token_f1    : SQuAD token F1 (best over gold spans), averaged over items that have a clause.
"""
from __future__ import annotations

import re
import string
from collections import Counter, defaultdict

import numpy as np

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize(s: str) -> str:
    s = s.lower().translate(_PUNCT)
    return " ".join(_ARTICLES.sub(" ", s).split())


def tokens(s: str) -> list[str]:
    return normalize(s).split()


def jaccard(a: str, b: str) -> float:
    x, y = set(tokens(a)), set(tokens(b))
    return len(x & y) / len(x | y) if x | y else 1.0


def token_f1(pred: str, gold: str) -> float:
    p, g = tokens(pred), tokens(gold)
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def score_item(preds: list[str], golds: list[str], thr: float = 0.5) -> dict:
    preds = [p for p in preds if p and p.strip()]
    matched = any(jaccard(p, g) >= thr for p in preds for g in golds)
    best_f1 = max((token_f1(p, g) for p in preds for g in golds), default=0.0)
    return {"gold": bool(golds), "pred": bool(preds), "matched": matched, "token_f1": best_f1}


def _prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def aggregate(scored: list[dict]) -> dict:
    g = np.array([s["gold"] for s in scored])
    p = np.array([s["pred"] for s in scored])
    m = np.array([s["matched"] for s in scored])
    f1 = np.array([s["token_f1"] for s in scored])
    pp, pr, pf = _prf(int((g & p).sum()), int(p.sum()), int(g.sum()))
    sp, sr, sf = _prf(int((m & p).sum()), int(p.sum()), int(g.sum()))
    return {"n": len(scored), "presence_precision": pp, "presence_recall": pr, "presence_f1": pf,
            "span_precision": sp, "span_recall": sr, "span_f1": sf,
            "token_f1": float(f1[g].mean()) if g.any() else 0.0,
            "no_clause_accuracy": float((~p[~g]).mean()) if (~g).any() else 1.0}


def evaluate(items: list[dict], preds: dict[tuple, list[str]], thr: float = 0.5, n_boot: int = 0, seed: int = 42):
    """items: records with contract/category/answers. preds: (contract, category) -> spans."""
    scored = []
    for r in items:
        s = score_item(preds.get((r["contract"], r["category"]), []), [a["text"] for a in r["answers"]], thr)
        scored.append({**s, "contract": r["contract"], "category": r["category"]})
    out = {"overall": aggregate(scored)}
    by_cat = defaultdict(list)
    for s in scored:
        by_cat[s["category"]].append(s)
    out["by_category"] = {c: aggregate(v) for c, v in sorted(by_cat.items())}
    if n_boot:
        out["span_f1_ci90"] = bootstrap(scored, n_boot, seed)
    return out, scored


def _by_contract(scored):
    groups = defaultdict(list)
    for s in scored:
        groups[s["contract"]].append(s)
    return list(groups.values())


def bootstrap(scored, n_boot=1000, seed=42, key="span_f1"):
    """Resample contracts (the unit of independence), not questions."""
    groups = _by_contract(scored)
    rng = np.random.default_rng(seed)
    vals = [aggregate([s for i in rng.integers(len(groups), size=len(groups)) for s in groups[i]])[key]
            for _ in range(n_boot)]
    return [float(np.quantile(vals, 0.05)), float(np.quantile(vals, 0.95))]


def paired_bootstrap(scored_a, scored_b, n_boot=1000, seed=42, key="span_f1"):
    """CI for metric(A) - metric(B) on the same resampled contracts."""
    ka = {(s["contract"], s["category"]): s for s in scored_a}
    kb = {(s["contract"], s["category"]): s for s in scored_b}
    keys = sorted(ka.keys() & kb.keys())
    contracts = sorted({k[0] for k in keys})
    by_c = defaultdict(list)
    for k in keys:
        by_c[k[0]].append(k)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = [k for i in rng.integers(len(contracts), size=len(contracts)) for k in by_c[contracts[i]]]
        diffs.append(aggregate([ka[k] for k in pick])[key] - aggregate([kb[k] for k in pick])[key])
    lo, hi = np.quantile(diffs, [0.05, 0.95])
    return {"mean": float(np.mean(diffs)), "ci90": [float(lo), float(hi)], "p_a_better": float(np.mean(np.array(diffs) > 0))}

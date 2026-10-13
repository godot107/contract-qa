"""Run a system on a split, score it, write results/<split>-<system>.json."""
from __future__ import annotations

import json

import numpy as np

from . import config, data, metrics


def _write(name, payload):
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1, default=float))
    return path


def _latency(xs):
    xs = np.asarray(xs) * 1000
    return {"p50_ms": float(np.percentile(xs, 50)), "p95_ms": float(np.percentile(xs, 95))} if len(xs) else {}


def score_and_save(system, split, records, preds, extra=None):
    c = config.load()["eval"]
    res, scored = metrics.evaluate(records, preds, c["jaccard"], c["n_boot"])
    payload = {"system": system, "split": split, **res, **(extra or {}),
               "predictions": [{"contract": k[0], "category": k[1], "spans": v} for k, v in sorted(preds.items())],
               "scored": scored}
    path = _write(f"{split}-{system}", payload)
    o = res["overall"]
    print(f"{system:24s} span F1 {o['span_f1']:.3f} (P {o['span_precision']:.3f} R {o['span_recall']:.3f})  "
          f"presence F1 {o['presence_f1']:.3f}  token F1 {o['token_f1']:.3f}  -> {path.name}")
    return payload


def keyword(split):
    from .baselines import keyword_predict
    recs, ctx = data.load_split(split), data.load_contracts()
    preds = {(r["contract"], r["category"]): keyword_predict(ctx[r["contract"]], r["category"]) for r in recs}
    return score_and_save("keyword", split, recs, preds, {"cost_per_1k_usd": 0.0})


def local(split, model_dir_or_name, system, limit=None, threshold=None):
    """Score a QA model. The threshold is tuned on val (never on test) unless given."""
    from . import local_qa
    ctx = data.load_contracts()
    ex = local_qa.Extractor(model_dir_or_name)
    if threshold is None:
        val = _limit(data.load_split("val"), limit, ctx)
        threshold = local_qa.tune_threshold(local_qa.run(ex, val, ctx), val)
        print(f"{system}: threshold tuned on val = {threshold:.3f}")
    recs = _limit(data.load_split(split), limit, ctx)
    raw = local_qa.run(ex, recs, ctx)
    preds = local_qa.apply_threshold(raw, threshold)
    return score_and_save(system, split, recs, preds, {
        "threshold": threshold, "device": ex.dev.type, "latency_per_question": _latency([p["latency_s"] for p in raw]),
        "cost_per_1k_usd": 0.0, "margins": [{k: p[k] for k in ("contract", "category", "margin")} for p in raw]})


def bedrock(split, model, limit=None, max_usd=None):
    from . import bedrock as br
    recs, ctx = data.load_split(split), data.load_contracts()
    preds, calls = br.run(recs, ctx, model, limit, max_usd)
    titles = {c["contract"] for c in calls}
    recs = [r for r in recs if r["contract"] in titles]
    n_q = len(recs)
    usd = br.cost_usd(calls, model)
    spans = sum(c["spans"] for c in calls)
    return score_and_save(f"bedrock-{model}", split, recs, preds, {
        "cost_usd": usd, "cost_per_1k_usd": usd / n_q * 1000 if n_q else 0.0,
        "latency_per_contract": _latency([c["latency_s"] for c in calls]),
        "latency_per_question_amortised_ms": float(np.mean([c["latency_s"] for c in calls]) * 1000 / len(config.load()["data"]["categories"])),
        "grounding_rate": sum(c["grounded"] for c in calls) / spans if spans else 1.0,
        "parse_failures": sum(not c["parsed"] for c in calls), "calls": calls})


def _limit(recs, limit, contracts=None):
    """Smoke-test subset: the N *shortest* contracts (deterministic), so CPU runs stay quick."""
    if not limit:
        return recs
    contracts = contracts or data.load_contracts()
    keep = set(sorted({r["contract"] for r in recs}, key=lambda t: (len(contracts[t]), t))[:limit])
    return [r for r in recs if r["contract"] in keep]


def report(split="test"):
    rows = []
    for path in sorted(config.RESULTS.glob(f"{split}-*.json")):
        r = json.loads(path.read_text())
        o = r["overall"]
        lat = r.get("latency_per_question") or {}
        rows.append(f"| {r['system']} | {o['span_f1']:.3f} | {r.get('span_f1_ci90', ['', ''])[0]:.3f}–{r.get('span_f1_ci90', ['', ''])[1]:.3f} "
                    f"| {o['presence_f1']:.3f} | {o['token_f1']:.3f} | {lat.get('p50_ms', r.get('latency_per_question_amortised_ms', float('nan'))):.0f} "
                    f"| {r.get('cost_per_1k_usd', 0):.2f} | {r.get('grounding_rate', 1.0):.0%} |")
    head = ("| System | Span F1 | 90% CI | Presence F1 | Token F1 | Latency/question (ms) | $/1k questions | Quotes grounded |\n"
            "|---|---|---|---|---|---|---|---|")
    table = head + "\n" + "\n".join(rows)
    print(table)
    return table

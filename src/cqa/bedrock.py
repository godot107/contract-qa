"""Prompted extraction with an Amazon Nova model on Bedrock (Converse API).

One call per contract asks for all ten clause types at once, returning JSON with verbatim
quotes. That is how you'd use a long-context model in practice, and it's ~10x cheaper than one
call per question. Every quote is checked against the contract text: a span that isn't really in
the contract is a *hallucinated quote* and is reported separately (grounding rate).
"""
from __future__ import annotations

import json
import re
import time

from rapidfuzz import fuzz

from . import config

SYSTEM = ("You are a careful contract analyst. You extract clauses from contracts by copying text "
          "verbatim. You never paraphrase and never invent text.")

PROMPT = """Read the contract below. For each clause type, copy the exact sentence(s) from the contract that
establish it. If the contract has no such clause, use an empty list.

Clause types and what they mean:
{definitions}

Answer with JSON only, exactly this shape:
{{{keys}}}

<contract>
{contract}
</contract>"""


def definitions(records):
    """Category -> CUAD's own 'Details:' description, taken from the questions."""
    out = {}
    for r in records:
        if r["category"] not in out:
            out[r["category"]] = r["question"].split("Details:", 1)[-1].strip()
    return out


def build_prompt(contract_text, defs):
    lines = "\n".join(f'- "{c}": {d}' for c, d in defs.items())
    keys = ", ".join(f'"{c}": [...]' for c in defs)
    return PROMPT.format(definitions=lines, keys=keys, contract=contract_text)


def parse_json(text: str) -> dict:
    """First JSON object in the reply; tolerant of code fences and prose around it."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    return {k: [s for s in v if isinstance(s, str)] if isinstance(v, list) else [] for k, v in obj.items()}


def grounded(span: str, contract: str, min_ratio: float = 90.0) -> bool:
    """Is the quoted span really in the contract (allowing whitespace/OCR-level differences)?"""
    if span in contract:
        return True
    return fuzz.partial_ratio(" ".join(span.split()), " ".join(contract.split())) >= min_ratio


def estimate_usd(contracts: dict, titles, model: str, out_tokens_per_call=600) -> float:
    p = config.load()["prices"][model]
    in_tok = sum(len(contracts[t]) / 4 + 700 for t in titles)        # ~4 chars/token + prompt
    out_tok = out_tokens_per_call * len(titles)
    return in_tok / 1e6 * p["in"] + out_tok / 1e6 * p["out"]


def preflight(contracts, titles, model, max_usd=None):
    c = config.load()
    max_usd = c["bedrock"]["max_usd"] if max_usd is None else max_usd
    est = estimate_usd(contracts, titles, model)
    if not c["prices"].get("verified"):
        print("warning: prices in config.yaml are unverified list prices")
    if est > max_usd:
        raise SystemExit(f"estimated ${est:.2f} > max_usd ${max_usd:.2f}; raise it deliberately or use fewer contracts")
    return est


def client():
    import boto3
    from botocore.config import Config
    return boto3.client("bedrock-runtime", region_name=config.load()["bedrock"]["region"],
                        config=Config(retries={"max_attempts": 8, "mode": "adaptive"}, read_timeout=300))


def run(records, contracts, model: str, limit=None, max_usd=None):
    c = config.load()["bedrock"]
    model_id = c["models"][model]
    defs = definitions(records)
    titles = sorted({r["contract"] for r in records}, key=lambda t: (len(contracts[t]), t))[:limit]   # shortest first
    est = preflight(contracts, titles, model, max_usd)
    print(f"{model}: {len(titles)} contracts, estimated ${est:.2f}")
    br = client()
    preds, calls = {}, []
    for t in titles:
        t0 = time.perf_counter()
        resp = br.converse(modelId=model_id, system=[{"text": SYSTEM}],
                           messages=[{"role": "user", "content": [{"text": build_prompt(contracts[t], defs)}]}],
                           inferenceConfig={"temperature": 0.0, "maxTokens": c["max_output_tokens"]})
        latency = time.perf_counter() - t0
        text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"])
        parsed = parse_json(text)
        spans = {cat: parsed.get(cat, []) for cat in defs}
        n_spans = sum(len(v) for v in spans.values())
        n_grounded = sum(grounded(s, contracts[t]) for v in spans.values() for s in v)
        for cat, v in spans.items():
            preds[(t, cat)] = v
        u = resp.get("usage", {})
        calls.append({"contract": t, "latency_s": latency, "input_tokens": u.get("inputTokens", 0),
                      "output_tokens": u.get("outputTokens", 0), "parsed": bool(parsed),
                      "spans": n_spans, "grounded": n_grounded, "stop": resp.get("stopReason")})
    return preds, calls


def cost_usd(calls, model):
    p = config.load()["prices"][model]
    return sum(c["input_tokens"] / 1e6 * p["in"] + c["output_tokens"] / 1e6 * p["out"] for c in calls)

"""How much of the prompted models' gap is quote boundaries? Rescore every test run with a relaxed rule.

Strict (the headline metric): a prediction matches if word-overlap Jaccard with a gold span >= 0.5.
Relaxed: also matches if a predicted quote CONTAINS a gold span (whitespace/case normalised). This forgives
"quoted the whole sentence around the date"; it also forgives over-long quotes in general, so it flatters
verbose systems and is a diagnostic, not a replacement metric.

    .venv/bin/python scripts/boundary_check.py   # -> results/boundary_check.json
"""
import json
import re
from collections import defaultdict
from pathlib import Path

from cqa.metrics import aggregate, paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = ["roberta-cuad10", "bedrock-nova-pro", "bedrock-nova-lite", "bedrock-nova-micro"]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def main():
    gold = {(r["contract"], r["category"]): [a["text"] for a in r["answers"]]
            for r in map(json.loads, open(ROOT / "data/processed/test.jsonl"))}
    out, relaxed = {}, {}
    for m in SYSTEMS:
        d = json.loads((ROOT / f"results/test-{m}.json").read_text())
        preds = {(p["contract"], p["category"]): [x if isinstance(x, str) else x.get("text", "") for x in p["spans"]]
                 for p in d["predictions"]}
        sc, per_cat = [], defaultdict(lambda: {"answered": 0, "strict": 0, "contains_gold": 0, "no_answer": 0})
        for s in d["scored"]:
            s = dict(s)
            k = (s["contract"], s["category"])
            g, p = gold[k], [x for x in preds.get(k, []) if x.strip()]
            contains = bool(g and p and any(norm(gg) in norm(pp) for gg in g for pp in p))
            if g:
                c = per_cat[k[1]]
                if p:
                    c["answered"] += 1
                    c["strict"] += s["matched"]
                    c["contains_gold"] += contains
                else:
                    c["no_answer"] += 1
            s["matched"] = s["matched"] or contains
            sc.append(s)
        relaxed[m] = sc
        out[m] = {"strict_span_f1": round(d["overall"]["span_f1"], 3),
                  "relaxed_span_f1": round(aggregate(sc)["span_f1"], 3), "positives_by_category": per_cat}
        print(f"{m:<22} strict {out[m]['strict_span_f1']:.3f}  relaxed {out[m]['relaxed_span_f1']:.3f}")
    pb = paired_bootstrap(relaxed["roberta-cuad10"], relaxed["bedrock-nova-pro"])
    out["relaxed_ft_minus_nova_pro"] = pb
    print("relaxed fine-tuned - nova-pro:", round(pb["mean"], 3), [round(x, 3) for x in pb["ci90"]])
    (ROOT / "results/boundary_check.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

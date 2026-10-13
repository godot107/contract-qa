"""CLI: python -m cqa <command>."""
from __future__ import annotations

import argparse

from . import config, data, evaluate


def main(argv=None):
    p = argparse.ArgumentParser(prog="cqa")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download CUAD v1")
    sub.add_parser("prepare", help="10-category subset, contract-level train/val/test")
    s = sub.add_parser("keyword", help="regex baseline")
    s.add_argument("--split", default="test")
    s = sub.add_parser("zeroshot", help="SQuAD 2.0 model with no contract training")
    s.add_argument("--split", default="test")
    s.add_argument("--limit", type=int, help="N shortest contracts (smoke test)")
    s = sub.add_parser("train", help="fine-tune the base model on the training contracts")
    s.add_argument("--name", default="roberta-cuad10")
    s.add_argument("--limit", type=int)
    s = sub.add_parser("eval-local", help="score a fine-tuned model")
    s.add_argument("--name", default="roberta-cuad10")
    s.add_argument("--split", default="test")
    s.add_argument("--limit", type=int)
    s = sub.add_parser("eval-bedrock", help="score a prompted Nova model (costs money)")
    s.add_argument("--model", default="nova-lite", choices=list(config.load()["bedrock"]["models"]))
    s.add_argument("--split", default="test")
    s.add_argument("--limit", type=int)
    s.add_argument("--max-usd", type=float)
    s = sub.add_parser("report", help="markdown table of every scored system")
    s.add_argument("--split", default="test")
    a = p.parse_args(argv)

    if a.cmd == "fetch":
        data.fetch()
    elif a.cmd == "prepare":
        data.prepare()
    elif a.cmd == "keyword":
        evaluate.keyword(a.split)
    elif a.cmd == "zeroshot":
        evaluate.local(a.split, config.load()["local"]["base_model"], "zeroshot-roberta-squad2", a.limit)
    elif a.cmd == "train":
        from . import local_qa
        recs = data.load_split("train")
        if a.limit:
            recs = evaluate._limit(recs, a.limit)
        local_qa.train(recs, data.load_contracts(), config.models_dir() / a.name)
    elif a.cmd == "eval-local":
        evaluate.local(a.split, str(config.models_dir() / a.name), a.name, a.limit)
    elif a.cmd == "eval-bedrock":
        evaluate.bedrock(a.split, a.model, a.limit, a.max_usd)
    elif a.cmd == "report":
        evaluate.report(a.split)


if __name__ == "__main__":
    main()

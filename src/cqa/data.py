"""CUAD download, parsing and a contract-level split.

CUAD frames clause extraction as SQuAD 2.0-style QA: one question per (contract, clause category),
"Highlight the parts (if any) of this contract related to "<Category>" ...", with zero or more gold
spans. Records here are one per (contract, category):

    {"contract": title, "category": str, "question": str, "answers": [{"text", "start"}]}

Contract texts are stored once in contracts.json, keyed by title.

Leakage rule: a contract appears in exactly one of train / val / test. CUAD's own train/test split
is already by contract; val is carved from train contracts.
"""
from __future__ import annotations

import json
import random
import re
import urllib.request
import zipfile
from collections import defaultdict

from . import config

FILES = {"train": "train_separate_questions.json", "test": "test.json"}
_CAT = re.compile(r'related to "([^"]+)"')


def fetch():
    """Download CUAD v1 and extract only the two JSON files we use (no zip-slip: named members)."""
    config.RAW.mkdir(parents=True, exist_ok=True)
    zpath = config.RAW / "data.zip"
    if not zpath.exists():
        req = urllib.request.Request(config.load()["data"]["url"], headers={"User-Agent": "contract-qa/0.1"})
        with urllib.request.urlopen(req, timeout=300) as r, open(zpath, "wb") as f:
            f.write(r.read())
    out = config.RAW / "cuad"
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        names = set(z.namelist())
        for member in FILES.values():
            if member not in names:
                raise SystemExit(f"{member} missing from {zpath}; CUAD layout changed?")
            (out / member).write_bytes(z.read(member))
    print(f"CUAD extracted to {out}")


def category_of(question: str) -> str:
    m = _CAT.search(question)
    if not m:
        raise ValueError(f"no category in question: {question[:80]!r}")
    return m.group(1)


def parse(path, categories=None):
    """CUAD JSON -> (records, contracts). Merges duplicate (contract, category) questions,
    which the 'separate_questions' training file uses for multi-span answers."""
    raw = json.loads(path.read_text())["data"]
    contracts, merged = {}, defaultdict(lambda: {"answers": []})
    for doc in raw:
        title = doc["title"]
        for para in doc["paragraphs"]:
            contracts[title] = para["context"]
            for qa in para["qas"]:
                cat = category_of(qa["question"])
                if categories and cat not in categories:
                    continue
                rec = merged[(title, cat)]
                rec.update(contract=title, category=cat, question=qa["question"])
                for a in qa["answers"]:
                    span = {"text": a["text"], "start": a["answer_start"]}
                    if span not in rec["answers"]:
                        rec["answers"].append(span)
    records = sorted(merged.values(), key=lambda r: (r["contract"], r["category"]))
    used = {r["contract"] for r in records}
    return records, {t: c for t, c in contracts.items() if t in used}


def contract_split(titles, val_frac, seed):
    titles = sorted(titles)
    random.Random(seed).shuffle(titles)
    n_val = max(1, round(val_frac * len(titles)))
    return set(titles[n_val:]), set(titles[:n_val])


def prepare():
    c = config.load()["data"]
    cats = set(c["categories"])
    src = config.RAW / "cuad"
    if not (src / FILES["train"]).exists():
        raise SystemExit("run `python -m cqa fetch` first")
    train_all, contracts = parse(src / FILES["train"], cats)
    test, test_contracts = parse(src / FILES["test"], cats)
    tr_titles, va_titles = contract_split({r["contract"] for r in train_all}, c["val_frac"], c["seed"])
    splits = {"train": [r for r in train_all if r["contract"] in tr_titles],
              "val": [r for r in train_all if r["contract"] in va_titles], "test": test}
    assert not (tr_titles & va_titles) and not (set(contracts) & set(test_contracts))
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    (config.PROCESSED / "contracts.json").write_text(json.dumps({**contracts, **test_contracts}))
    for name, recs in splits.items():
        (config.PROCESSED / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        n_c = len({r["contract"] for r in recs})
        n_pos = sum(bool(r["answers"]) for r in recs)
        print(f"{name:5s} contracts {n_c:4d}  questions {len(recs):5d}  with a clause {n_pos:5d} ({n_pos / len(recs):.0%})")


def load_split(name):
    path = config.PROCESSED / f"{name}.jsonl"
    if not path.exists():
        raise SystemExit("run `python -m cqa prepare` first")
    return [json.loads(line) for line in path.read_text().splitlines()]


def load_contracts():
    return json.loads((config.PROCESSED / "contracts.json").read_text())

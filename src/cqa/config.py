"""Paths and config.yaml, loaded once."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"


@lru_cache
def load() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def models_dir() -> Path:
    return ROOT / load()["local"]["models_dir"]

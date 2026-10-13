"""Keyword baseline: the first sentence matching a hand-written pattern per clause type.

The "classic" baseline that every model has to beat. It costs nothing, needs no training, and
is fully explainable. If a transformer can't clearly beat it, the transformer isn't earning its keep.
"""
from __future__ import annotations

import re

PATTERNS = {
    "Agreement Date": r"\bdated as of\b|\bentered into (?:as of|on|this)\b|\bthis \w+ day of\b",
    "Effective Date": r"\beffective date\b|\beffective as of\b",
    "Expiration Date": r"\binitial term\b|\bshall (?:continue|remain) in (?:full )?(?:force|effect)\b|\bexpire",
    "Renewal Term": r"\bautomatically renew|\brenewal term\b|\bsuccessive\b.{0,40}\bterms?\b",
    "Governing Law": r"\bgoverned by\b|\bgoverning law\b|\bconstrued in accordance with\b",
    "Termination For Convenience": r"\bterminate\b.{0,80}\b(?:for convenience|without cause|for any reason|at any time)\b",
    "Anti-Assignment": r"\b(?:may|shall) not (?:be )?assign|\bnot be assigned\b|\bassign\w*\b.{0,60}\bprior written consent\b",
    "Cap On Liability": r"\bin no event shall\b.{0,120}\bliab|\baggregate liability\b|\bliability\b.{0,80}\bshall not exceed\b",
    "Non-Compete": r"\bshall not\b.{0,80}\bcompet|\bnon-?compet",
    "Audit Rights": r"\baudit\b|\binspect\b.{0,40}\b(?:books|records)\b",
}
_SENT = re.compile(r"(?<=[.;:])\s+|\n{2,}")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]


def keyword_predict(context: str, category: str) -> list[str]:
    pat = re.compile(PATTERNS[category], re.IGNORECASE | re.DOTALL)
    for s in sentences(context):
        if pat.search(s):
            return [s]
    return []

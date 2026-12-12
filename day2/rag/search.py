"""Keyword search (BM25) and hybrid fusion (RRF). Plain Python, no extra library.

BM25 = the classic search-engine score (Elasticsearch / Lucene / Solr use it).
A chunk scores high when it contains the RARE words of your question many times.
It is great for exact codes (UPI-U30, MRB/CIR/2026/041, CARD-07) where vector
search is weak, and weak for different words with the same meaning.
"""
from __future__ import annotations

import math
import re

STOP = set("a an the is are was be been can could of for to in on with and or how many much what which when "
           "does do did after before this that it its any at by from as i my me we our you your should would will "
           "if there they into about per need get".split())


def tokens(text: str) -> list[str]:
    # keep codes like upi-u30 and mrb/cir/2026/041 as one token
    words = re.findall(r"[a-z0-9]+(?:[-/][a-z0-9]+)*", text.lower())
    out = []
    for w in words:
        if w in STOP:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokens(t) for t in texts]
        self.N = len(self.docs)
        self.avg = sum(len(d) for d in self.docs) / max(1, self.N)
        self.df = {}
        for d in self.docs:
            for w in set(d):
                self.df[w] = self.df.get(w, 0) + 1

    def scores(self, query: str, ids=None) -> dict[int, float]:
        ids = range(self.N) if ids is None else ids
        q = set(tokens(query))
        out = {}
        for i in ids:
            d = self.docs[i]
            s = 0.0
            for w in q:
                tf = d.count(w)
                if tf:
                    idf = math.log(1 + (self.N - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    s += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out[i] = s
        return out


def rrf(*rankings: list[int], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: each list votes 1/(k + rank). Items high in BOTH lists win.
    It only uses positions, so the two scores never need to be on the same scale."""
    fused = {}
    for ranking in rankings:
        for r, i in enumerate(ranking):
            fused[i] = fused.get(i, 0.0) + 1.0 / (k + r + 1)
    return fused

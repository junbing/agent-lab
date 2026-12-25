"""Reciprocal Rank Fusion (RRF) 与精简 BM25 实现。

RRF 公式：score(d) = Σ_r 1 / (k + rank_r(d))
k 默认 60，仅依赖排名、无需分数归一化，天然适合融合「向量检索 + 关键词检索」两路异构结果。
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Iterable


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """rankings: [ [doc_id 按相关性降序], ... ] -> [(doc_id, rrf_score)] 降序"""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def rrf_fuse_with_details(rankings: dict[str, list[str]], k: int = 60) -> list[tuple[str, float, dict[str, int]]]:
    """返回每个 doc 在每路检索中的 rank，便于调试与报告展示。"""
    scores: dict[str, float] = {}
    details: dict[str, dict[str, int]] = {}
    for route, ranking in rankings.items():
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            details.setdefault(doc_id, {})[route] = rank
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [(doc_id, s, details.get(doc_id, {})) for doc_id, s in ordered]


class BM25:
    """Okapi BM25，对中文按字符 bigram + 英文单词切分，适合无分词器环境。"""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.n = len(corpus)
        self.avgdl = sum(len(d) for d in corpus) / max(1, self.n)
        self.doc_freqs = [Counter(d) for d in corpus]
        self.idf: dict[str, float] = {}
        df: Counter = Counter()
        for d in self.doc_freqs:
            for t in d:
                df[t] += 1
        for t, f in df.items():
            # 标准 BM25 idf，加 0.5 平滑并取 log(1 + x) 避免负值
            self.idf[t] = math.log(1 + (self.n - f + 0.5) / (f + 0.5))

    @staticmethod
    def tokenize(text: str) -> list[str]:
        text = text.lower()
        tokens = [c for c in text if not c.isspace()]
        tokens += [text[i:i + 2] for i in range(len(text) - 1) if " " not in text[i:i + 2]]
        import re
        tokens += re.findall(r"[a-z0-9_]+", text)
        return tokens

    def score(self, query_tokens: list[str], doc_idx: int) -> float:
        freqs = self.doc_freqs[doc_idx]
        dl = len(self.corpus[doc_idx])
        s = 0.0
        for t in query_tokens:
            if t not in freqs:
                continue
            tf = freqs[t]
            s += self.idf.get(t, 0.0) * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        q = self.tokenize(query)
        scored = [(i, self.score(q, i)) for i in range(self.n)]
        scored = [x for x in scored if x[1] > 0]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]

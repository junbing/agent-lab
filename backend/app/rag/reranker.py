"""Cross-encoder Rerank。

首选 BAAI/bge-reranker-base（sentence-transformers CrossEncoder），
加载失败时降级为 LexicalReranker（无依赖的字符 n-gram 重叠打分），
保证 Rerank 阶段在任何环境都可运行、评测可复现。
"""
from __future__ import annotations

import math
from typing import Protocol

import numpy as np


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, docs: list[str]) -> list[tuple[int, float]]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        from sentence_transformers import CrossEncoder  # lazy

        self.name = model_name
        self.model = CrossEncoder(model_name, max_length=512)

    def rerank(self, query: str, docs: list[str]) -> list[tuple[int, float]]:
        if not docs:
            return []
        pairs = [[query, d] for d in docs]
        scores = self.model.predict(pairs)
        idx = np.argsort(-scores)
        return [(int(i), float(scores[i])) for i in idx]


class LexicalReranker:
    """Fallback 精排：查询/文档字符 bigram 的 IDF 加权覆盖率 + 连续片段匹配，模拟 cross-encoder。"""

    name = "lexical-idf-overlap (fallback)"

    @staticmethod
    def _grams(text: str) -> set[str]:
        import re

        text = text.lower()
        chars = [c for c in text if not c.isspace()]
        grams = set(chars)
        grams |= {"".join(chars[i:i + 2]) for i in range(len(chars) - 1)}
        grams |= set(re.findall(r"[a-z0-9_]+", text))
        return grams

    def rerank(self, query: str, docs: list[str]) -> list[tuple[int, float]]:
        qg = self._grams(query)
        if not qg:
            return [(i, 0.0) for i in range(len(docs))]
        doc_grams = [self._grams(d) for d in docs]
        # IDF：在候选文档集合中出现越少越有区分度
        n = len(docs)
        idf = {}
        for g in qg:
            df = sum(1 for dg in doc_grams if g in dg)
            idf[g] = math.log(1 + (n - df + 0.5) / (df + 0.5))
        total = sum(idf.values()) or 1.0
        # 连续二元/三元子串匹配奖励（longest common substring 的近似）
        q = query.lower()
        scores = []
        for i, d in enumerate(docs):
            dg = doc_grams[i]
            s = sum(idf[g] for g in qg if g in dg) / total
            # 片段命中：查询中长度 >= 4 的子串（去空格）出现在文档中，按长度加权
            dt = "".join(d.split()).lower()
            for L in (8, 6, 4):
                hit = 0
                span = max(1, len("".join(q.split())) - L + 1)
                for j in range(span):
                    seg = "".join(q.split())[j:j + L]
                    if len(seg) == L and seg in dt:
                        hit += 1
                s += 0.05 * min(1.0, hit / 3)
            scores.append((i, float(s)))
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores


_cache: dict[str, Reranker] = {}


def get_reranker(model_name: str = "BAAI/bge-reranker-base") -> Reranker:
    if model_name in _cache:
        return _cache[model_name]
    try:
        rr: Reranker = CrossEncoderReranker(model_name)
    except Exception as exc:  # 模型不可用则降级
        print(f"[reranker] load {model_name} failed ({exc!r}), fallback to LexicalReranker")
        rr = LexicalReranker()
    _cache[model_name] = rr
    return rr

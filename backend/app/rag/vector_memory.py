"""纯内存向量索引（零依赖）：Chroma 不可用、SQLite 也不可用时的最终回退。"""
from __future__ import annotations

import numpy as np


class MemoryVectorIndex:
    def __init__(self) -> None:
        self._docs: list[dict] = []
        self._embs: np.ndarray | None = None

    def reset(self) -> None:
        self._docs = []
        self._embs = None

    def upsert(self, chunks: list[dict], embeddings: list[list[float]]) -> None:
        index = {d["id"]: i for i, d in enumerate(self._docs)}
        new_embs = []
        for c, e in zip(chunks, embeddings):
            if c["id"] in index:
                self._docs[index[c["id"]]] = c
                if self._embs is not None:
                    self._embs[index[c["id"]]] = np.asarray(e, dtype=np.float32)
            else:
                index[c["id"]] = len(self._docs)
                self._docs.append(c)
                new_embs.append(e)
        if new_embs:
            mat = np.asarray(new_embs, dtype=np.float32)
            self._embs = mat if self._embs is None else np.vstack([self._embs, mat])

    def count(self) -> int:
        return len(self._docs)

    def all_docs(self) -> list[dict]:
        return [{"id": d["id"], "source": d["source"], "title": d["title"], "text": d["text"]} for d in self._docs]

    def query(self, embedding: list[float], top_k: int = 20) -> list[dict]:
        if self._embs is None or not self._docs:
            return []
        q = np.asarray(embedding, dtype=np.float32)
        qn = np.linalg.norm(q) or 1.0
        norms = np.linalg.norm(self._embs, axis=1)
        norms[norms == 0] = 1.0
        scores = (self._embs @ q) / (norms * qn)
        order = np.argsort(-scores)[:top_k]
        return [{**self.all_docs()[i], "score": float(scores[i])} for i in order]

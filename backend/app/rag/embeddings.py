"""Embedding providers.

- sentence_transformers: 本地 BGE 中文小模型（默认 BAAI/bge-small-zh-v1.5），
  首次使用会自动下载到 HF 缓存，之后完全离线。
- hash: 轻量离线回退（字符 n-gram hashing），用于无网络/无模型环境或单测。
"""
from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class HashEmbedder:
    """Deterministic char n-gram + word hashing embedder (zero dependencies)."""

    def __init__(self, dim: int = 512):
        self.name = "hash-ngram"
        self.dim = dim

    @staticmethod
    def _tokens(text: str) -> list[str]:
        text = text.lower()
        chars = [c for c in text if not c.isspace()]
        grams = chars[:]  # unigram
        grams += ["".join(chars[i:i + 2]) for i in range(len(chars) - 1)]
        grams += re.findall(r"[a-z0-9_]+", text)
        return grams

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in self._tokens(text):
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if (h >> 8) & 1 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class BGEEmbedder:
    """BAAI/bge-*-zh via sentence-transformers. bge query 需要加指令前缀。"""

    QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        from sentence_transformers import SentenceTransformer  # lazy import

        self.name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embs = self.model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        return [e.tolist() for e in embs]

    def embed_query(self, text: str) -> list[float]:
        emb = self.model.encode([self.QUERY_INSTRUCTION + text], normalize_embeddings=True, show_progress_bar=False)
        return emb[0].tolist()


_cache: dict[str, Embedder] = {}


def get_embedder(backend: str = "sentence_transformers", model_name: str = "BAAI/bge-small-zh-v1.5") -> Embedder:
    key = f"{backend}:{model_name}"
    if key in _cache:
        return _cache[key]
    if backend == "hash":
        emb: Embedder = HashEmbedder()
    else:
        try:
            emb = BGEEmbedder(model_name)
        except Exception as exc:  # 模型下载失败/无网络时优雅降级
            print(f"[embeddings] load {model_name} failed ({exc!r}), fallback to HashEmbedder")
            emb = HashEmbedder()
    _cache[key] = emb
    return emb

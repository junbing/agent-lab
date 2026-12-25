"""RAG 检索管线：切片 → Embedding → Chroma → 混合检索（BM25 + 向量，RRF 融合）→ Rerank。"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable

from app.config import CHROMA_DIR, KB_DIR, settings
from app.rag.chunking import chunk_directory
from app.rag.embeddings import Embedder, get_embedder
from app.rag.reranker import Reranker, get_reranker
from app.rag.rrf import BM25, rrf_fuse_with_details
from app.rag.store import create_store

log = logging.getLogger(__name__)


@dataclass
class RetrievedDoc:
    id: str
    text: str
    source: str
    title: str
    score: float
    route_hits: dict[str, int] = field(default_factory=dict)
    rerank_score: float | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "source": self.source,
            "title": self.title,
            "score": self.score,
            "route_hits": self.route_hits,
            "rerank_score": self.rerank_score,
        }


class RAGPipeline:
    def __init__(
        self,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        persist_dir: str | None = None,
        kb_dir: str | None = None,
    ):
        self.embedder = embedder or get_embedder(settings.embedding_backend, settings.embedding_model)
        self.reranker = reranker  # lazy，只在 rerank=True 时加载
        self.store = create_store(persist_dir or CHROMA_DIR)
        self.kb_dir = kb_dir or KB_DIR
        self.chunk_size = settings.chunk_size
        self.chunk_overlap = settings.chunk_overlap
        self._bm25: BM25 | None = None
        self._bm25_docs: list[dict] = []
        self._load_bm25()

    # ---------- 索引 ----------
    def build_index(self, rebuild: bool = True, chunk_size: int | None = None, overlap: int | None = None) -> int:
        chunks = chunk_directory(
            self.kb_dir,
            chunk_size or getattr(self, "chunk_size", settings.chunk_size),
            overlap if overlap is not None else getattr(self, "chunk_overlap", settings.chunk_overlap),
        )
        chunk_dicts = [c.to_dict() for c in chunks]
        if rebuild:
            self.store.reset()
        embs = self.embedder.embed_documents([c["text"] for c in chunk_dicts])
        self.store.upsert(chunk_dicts, embs)
        self._load_bm25()
        log.info("indexed %d chunks (%s)", len(chunk_dicts), self.embedder.name)
        return len(chunk_dicts)

    def _load_bm25(self) -> None:
        # 以 Chroma 中存的实际 chunk 为 BM25 语料，保证两路检索文档对齐
        docs = self.store.all_docs()
        self._bm25_docs = docs
        self._bm25 = BM25([BM25.tokenize(d["text"]) for d in docs]) if docs else None

    # ---------- 检索 ----------
    def _vector_search(self, query: str, top_n: int) -> list[dict]:
        if self.store.count() == 0:
            return []
        q_emb = self.embedder.embed_query(query)
        return self.store.query(q_emb, top_k=top_n)

    def _bm25_search(self, query: str, top_n: int) -> list[dict]:
        if not self._bm25:
            return []
        hits = self._bm25.search(query, top_k=top_n)
        return [{**self._bm25_docs[i], "score": s} for i, s in hits]

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int | None = None,
        use_rerank: bool | None = None,
    ) -> list[RetrievedDoc]:
        """mode: vector | bm25 | hybrid；use_rerank 默认取配置，hybrid 时生效。"""
        top_k = top_k or settings.retrieve_top_k
        if use_rerank is None:
            use_rerank = settings.rerank_enabled
        pool = max(20, top_k * 4)

        candidates: dict[str, RetrievedDoc] = {}
        route_details: dict[str, dict[str, int]] = {}

        if mode in ("vector", "hybrid"):
            vec = self._vector_search(query, pool)
            for d in vec:
                candidates[d["id"]] = RetrievedDoc(
                    id=d["id"], text=d["text"], source=d["source"], title=d["title"], score=d["score"]
                )
            ranking = [d["id"] for d in vec]
            if mode == "vector":
                ordered = [candidates[i] for i in ranking]
                return ordered[:top_k]

        if mode == "bm25":
            bm = self._bm25_search(query, pool)
            return [
                RetrievedDoc(id=d["id"], text=d["text"], source=d["source"], title=d["title"], score=d["score"])
                for d in bm[:top_k]
            ]

        # hybrid: BM25 + vector -> RRF
        bm_docs = self._bm25_search(query, pool)
        for d in bm_docs:
            if d["id"] not in candidates:
                candidates[d["id"]] = RetrievedDoc(
                    id=d["id"], text=d["text"], source=d["source"], title=d["title"], score=0.0
                )
        routes = {"vector": [d["id"] for d in vec], "bm25": [d["id"] for d in bm_docs]}
        fused = rrf_fuse_with_details(routes, k=settings.rrf_k)
        ordered: list[RetrievedDoc] = []
        for doc_id, rrf_score, detail in fused:
            doc = candidates[doc_id]
            doc.score = rrf_score
            doc.route_hits = detail
            ordered.append(doc)

        if use_rerank and len(ordered) > 1:
            # 召回池（RRF top~20）交给 rerank 精排，再截断到 top_k
            ordered = self._rerank(query, ordered[: pool])
        return ordered[:top_k]

    def _rerank(self, query: str, docs: list[RetrievedDoc]) -> list[RetrievedDoc]:
        if self.reranker is None:
            # Rerank 语义固定：优先 CrossEncoder；不可用时降级为词法精排
            self.reranker = get_reranker(settings.rerank_model)
        rr = self.reranker
        scored = rr.rerank(query, [d.text for d in docs])
        # scored: [(index_in_docs, score)] 降序
        out = []
        for idx, s in scored:
            d = docs[idx]
            d.rerank_score = float(s)
            d.score = float(s)
            out.append(d)
        return out

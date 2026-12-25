"""Chroma 向量库封装。"""
from __future__ import annotations

from pathlib import Path

try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
except Exception:  # pragma: no cover - 未安装/加载失败时降级
    chromadb = None
    ChromaSettings = None

COLLECTION = "auto_diag_kb"


class SqliteStore:
    """Chroma 不可用时的向量存储回退（接口与 ChromaStore 一致）。"""

    def __init__(self, path: str | Path | None = None):
        from app.storage.sqlite_store import SqliteVectorIndex

        self._idx = SqliteVectorIndex(path)
        self.collection = self  # 兼容属性访问

    def reset(self) -> None:
        self._idx.clear()

    def upsert(self, chunks: list[dict], embeddings: list[list[float]]) -> None:
        self._idx.upsert(chunks, embeddings)

    def count(self) -> int:
        return self._idx.count()

    def query(self, embedding: list[float], top_k: int = 20) -> list[dict]:
        return self._idx.query(embedding, top_k)

    def all_docs(self) -> list[dict]:
        return self._idx.all_docs()


def create_store(persist_dir: str | Path, collection: str = COLLECTION):
    """优先 Chroma，失败自动降级到 SQLite 向量索引，再失败用内存索引。"""
    import logging

    log = logging.getLogger(__name__)
    try:
        return ChromaStore(persist_dir, collection)
    except Exception as exc:  # noqa: BLE001
        log.warning("Chroma unavailable (%r); fallback to SqliteStore", exc)
    try:
        return SqliteStore()
    except Exception as exc:  # noqa: BLE001
        log.warning("SqliteStore unavailable (%r); fallback to MemoryVectorIndex", exc)
        from app.rag.vector_memory import MemoryVectorIndex

        class _MemStore(MemoryVectorIndex):
            pass

        return _MemStore()


class ChromaStore:
    def __init__(self, persist_dir: str | Path, collection: str = COLLECTION):
        if chromadb is None:
            raise RuntimeError("chromadb is not installed")
        self.persist_dir = str(persist_dir)
        self.collection_name = collection
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        self.collection = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, chunks: list[dict], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self.collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[{"source": c["source"], "title": c["title"]} for c in chunks],
            embeddings=embeddings,
        )

    def count(self) -> int:
        return self.collection.count()

    def query(self, embedding: list[float], top_k: int = 20) -> list[dict]:
        res = self.collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, max(1, self.count())),
            include=["documents", "metadatas", "distances"],
        )
        out = []
        for i, cid in enumerate(res["ids"][0]):
            out.append(
                {
                    "id": cid,
                    "text": res["documents"][0][i],
                    "source": res["metadatas"][0][i].get("source", ""),
                    "title": res["metadatas"][0][i].get("title", ""),
                    "score": 1.0 - float(res["distances"][0][i]),  # cosine similarity
                }
            )
        return out

    def all_docs(self) -> list[dict]:
        res = self.collection.get(include=["documents", "metadatas"])
        out = []
        for i, cid in enumerate(res["ids"]):
            out.append(
                {
                    "id": cid,
                    "text": res["documents"][i],
                    "source": res["metadatas"][i].get("source", ""),
                    "title": res["metadatas"][i].get("title", ""),
                }
            )
        return out

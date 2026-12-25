"""轻量 SQLite 存储：Chroma 不可用时的向量检索回退 + 会话/评测持久化。

表结构：
- chunks(id TEXT PK, source, title, text, dim INTEGER, embedding BLOB)
- sessions(session_id TEXT PK, data TEXT, updated_at TEXT)
- evals(id INTEGER PK AUTOINCREMENT, created_at TEXT, payload TEXT)
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from app.config import DATA_DIR

DB_PATH = DATA_DIR / "agentlab.db"


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    p = Path(path or DB_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY,
            source TEXT, title TEXT, text TEXT,
            dim INTEGER, embedding BLOB
        );
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            data TEXT, updated_at TEXT
        );
        CREATE TABLE IF NOT EXISTS evals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT, payload TEXT
        );
        """
    )
    conn.commit()


def encode_vec(vec: list[float]) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def decode_vec(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


class SqliteVectorIndex:
    """暴力余弦检索（数据量 < 10 万条时足够快），带 embedding 持久化。"""

    def __init__(self, path: str | Path | None = None):
        self.conn = connect(path)
        init_db(self.conn)

    def clear(self) -> None:
        self.conn.execute("DELETE FROM chunks")
        self.conn.commit()

    def upsert(self, chunks: list[dict], embeddings: list[list[float]]) -> None:
        rows = [
            (c["id"], c["source"], c["title"], c["text"], len(e), encode_vec(e))
            for c, e in zip(chunks, embeddings)
        ]
        self.conn.executemany(
            "INSERT INTO chunks(id, source, title, text, dim, embedding) VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET source=excluded.source, title=excluded.title, text=excluded.text, dim=excluded.dim, embedding=excluded.embedding",
            rows,
        )
        self.conn.commit()

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def all_docs(self) -> list[dict]:
        cur = self.conn.execute("SELECT id, source, title, text FROM chunks ORDER BY rowid")
        return [{"id": r[0], "source": r[1], "title": r[2], "text": r[3]} for r in cur.fetchall()]

    def query(self, embedding: list[float], top_k: int = 20) -> list[dict]:
        q = np.asarray(embedding, dtype=np.float32)
        qn = np.linalg.norm(q) or 1.0
        cur = self.conn.execute("SELECT id, source, title, text, embedding FROM chunks")
        scored = []
        for cid, source, title, text, blob in cur.fetchall():
            v = decode_vec(blob)
            vn = np.linalg.norm(v) or 1.0
            score = float(np.dot(q, v) / (qn * vn))
            scored.append((score, cid, source, title, text))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [
            {"id": cid, "source": source, "title": title, "text": text, "score": score}
            for score, cid, source, title, text in scored[:top_k]
        ]


# ---------------------------------------------------------------------------
# Sessions / evals
# ---------------------------------------------------------------------------
def save_session(session_id: str, data: dict, path: str | Path | None = None) -> None:
    conn = connect(path)
    init_db(conn)
    conn.execute(
        "INSERT INTO sessions(session_id, data, updated_at) VALUES (?,?,?) "
        "ON CONFLICT(session_id) DO UPDATE SET data=excluded.data, updated_at=excluded.updated_at",
        (session_id, json.dumps(data, ensure_ascii=False), time.strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()


def list_sessions(path: str | Path | None = None) -> list[dict]:
    conn = connect(path)
    init_db(conn)
    cur = conn.execute("SELECT session_id, data, updated_at FROM sessions ORDER BY updated_at DESC")
    out = [{"session_id": r[0], "data": json.loads(r[1]), "updated_at": r[2]} for r in cur.fetchall()]
    conn.close()
    return out


def save_eval(payload: dict, path: str | Path | None = None) -> None:
    conn = connect(path)
    init_db(conn)
    conn.execute("INSERT INTO evals(created_at, payload) VALUES (?,?)", (time.strftime("%Y-%m-%d %H:%M:%S"), json.dumps(payload, ensure_ascii=False)))
    conn.commit()
    conn.close()

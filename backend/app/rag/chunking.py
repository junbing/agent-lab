"""Markdown-aware chunking.

策略：
1. 先按 Markdown 标题（#/##/###）把文档切成「章节」；
2. 超长章节再按段落合并 + 窗口滑动切分（带 overlap）；
3. 每个 chunk 保留 `source`（文件名）、`title`（章节标题）元数据，
   检索结果可回溯原文，评测也能按 source 计算命中。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")


@dataclass
class Chunk:
    id: str
    source: str
    title: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Return [(section_title, section_body), ...]"""
    lines = markdown.splitlines()
    sections: list[tuple[str, list[str]]] = []
    title = "概述"
    buf: list[str] = []
    in_code = False
    for line in lines:
        if line.strip().startswith("```"):
            in_code = not in_code
        m = HEADING_RE.match(line)
        if m and not in_code:
            if any(x.strip() for x in buf):
                sections.append((title, buf))
            title = m.group(2).strip()
            buf = []
        else:
            buf.append(line)
    if any(x.strip() for x in buf):
        sections.append((title, buf))
    return [(t, "\n".join(b).strip()) for t, b in sections]


def _sliding_window(text: str, chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text.strip()] if extra_strip(text) else []
    step = max(1, chunk_size - overlap)
    out = []
    for start in range(0, len(text), step):
        seg = text[start:start + chunk_size]
        if not seg.strip():
            break
        out.append(seg.strip())
    return out


def extra_strip(text: str) -> bool:
    return bool(re.sub(r"\s+", "", text))


def chunk_markdown(source: str, markdown: str, chunk_size: int = 420, overlap: int = 60) -> list[Chunk]:
    chunks: list[Chunk] = []
    for title, body in split_sections(markdown):
        # 太短的章节（如仅 1-2 行）并入同一个 chunk，避免噪声碎片
        if len(body) <= chunk_size:
            parts = [body]
        else:
            parts = _sliding_window(body, chunk_size, overlap)
        for i, part in enumerate(parts):
            if not extra_strip(part):
                continue
            # 给 chunk 加上章节标题前缀，提升 embedding 语义质量
            text = f"{title}\n{part}" if title and title not in part[:len(title) + 3] else part
            cid = f"{source}::{title}::{i}"
            chunks.append(Chunk(id=cid, source=source, title=title, text=text))
    return chunks


def chunk_directory(kb_dir, chunk_size: int = 420, overlap: int = 60) -> list[Chunk]:
    from pathlib import Path

    kb_dir = Path(kb_dir)
    all_chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        md = path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_markdown(path.name, md, chunk_size=chunk_size, overlap=overlap))
    return all_chunks

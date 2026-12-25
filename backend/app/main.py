"""FastAPI 应用入口。

启动：
    uvicorn app.main:app --reload --port 8000
可选环境变量（backend/.env）：
    LLM_API_KEY=sk-xxx        # DeepSeek / OpenAI key；不填则自动使用离线 mock 模型
    LLM_BASE_URL=...          # 默认 DeepSeek
    LLM_MODEL=deepseek-chat
    EMBEDDING_BACKEND=sentence_transformers
    RERANK_ENABLED=true
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import get_rag, router, svc
from app.config import settings
from app.mcp.client import client as mcp_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("agent-lab")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1) 初始化 RAG 索引（已存在则跳过重建）
    rag = get_rag()
    if rag.store.count() == 0:
        log.info("building RAG index ...")
        rag.build_index()
    log.info("RAG ready: %d chunks, embedder=%s", rag.store.count(), rag.embedder.name)

    # 2) 尝试连接 MCP Server（失败自动降级为进程内工具）
    await mcp_client.start()
    log.info("MCP mode: %s", mcp_client.mode)

    # 3) 预热 Agent 工具列表
    from app.api.routes import get_agent

    await get_agent()._tools()
    yield
    await mcp_client.aclose()
    svc.agent = None


app = FastAPI(title="AutoDiag Agent Lab", version="1.0.0", lifespan=lifespan)

origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root() -> dict:
    return {"name": "AutoDiag Agent Lab", "docs": "/docs", "health": "/api/health"}


app.include_router(router, prefix="/api")

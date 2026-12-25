"""FastAPI 路由：对话（流式/非流式）、确认恢复、检索调试、评测、健康检查。"""
from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.eval.runner import run_eval
from app.agent.graph import DiagAgent
from app.mcp.client import client as mcp_client
from app.rag.pipeline import RAGPipeline

router = APIRouter()


# ---------------------------------------------------------------------------
# 单例（lazy）
# ---------------------------------------------------------------------------
class Services:
    rag: RAGPipeline | None = None
    agent: DiagAgent | None = None


svc = Services()


def get_rag() -> RAGPipeline:
    if svc.rag is None:
        svc.rag = RAGPipeline()
    return svc.rag


def get_agent() -> DiagAgent:
    if svc.agent is None:
        svc.agent = DiagAgent(rag=get_rag(), mcp_client=mcp_client)
    return svc.agent


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    route: str | None = None


class ConfirmRequest(BaseModel):
    session_id: str
    approved: bool = False


class RetrieveRequest(BaseModel):
    query: str
    mode: str = "hybrid"  # vector | bm25 | hybrid
    top_k: int = 5
    use_rerank: bool | None = None


class EvalRequest(BaseModel):
    top_k: int = 3
    modes: list[str] | None = None
    rerank: bool = True


# ---------------------------------------------------------------------------
# Health / Meta
# ---------------------------------------------------------------------------
@router.get("/health")
async def health() -> dict:
    rag = get_rag()
    return {
        "status": "ok",
        "llm_provider": "mock" if settings.use_mock_llm else settings.llm_provider,
        "llm_model": settings.llm_model if not settings.use_mock_llm else "mock",
        "embedding": rag.embedder.name,
        "rerank_enabled": settings.rerank_enabled,
        "chunks": rag.store.count(),
        "mcp_mode": mcp_client.mode if mcp_client.mode != "uninitialized" else "pending",
    }


@router.get("/rag/stats")
async def rag_stats() -> dict:
    rag = get_rag()
    return {
        "chunks": rag.store.count(),
        "embedding": rag.embedder.name,
        "rerank_model": settings.rerank_model if settings.rerank_enabled else None,
        "sources": sorted({d["source"] for d in rag.store.all_docs()}),
    }


@router.post("/rag/retrieve")
async def rag_retrieve(req: RetrieveRequest) -> dict:
    rag = get_rag()
    docs = rag.search(req.query, mode=req.mode, top_k=req.top_k, use_rerank=req.use_rerank)
    return {"query": req.query, "mode": req.mode, "results": [d.to_dict() for d in docs]}


# ---------------------------------------------------------------------------
# Chat (non-streaming)
# ---------------------------------------------------------------------------
@router.post("/agent/chat")
async def agent_chat(req: ChatRequest) -> dict:
    agent = get_agent()
    session_id = req.session_id or uuid.uuid4().hex[:12]
    return await agent.run(req.message, session_id=session_id, route=req.route)


@router.post("/agent/confirm")
async def agent_confirm(req: ConfirmRequest) -> dict:
    """interrupt/resume：confirm 节点挂起后，由该接口恢复执行。"""
    agent = get_agent()
    return await agent.resume(req.session_id, approved=req.approved)


@router.get("/agent/state/{session_id}")
async def agent_state(session_id: str) -> dict:
    snap = await get_agent().get_state(session_id)
    vals = snap["values"]
    return {"next": snap["next"], "trace": vals.get("trace", []), "route": vals.get("route", "")}


# ---------------------------------------------------------------------------
# Chat (SSE streaming)
# ---------------------------------------------------------------------------
_SENTINEL = object()


@router.post("/agent/stream")
async def agent_stream(req: ChatRequest):
    agent = get_agent()
    session_id = req.session_id or uuid.uuid4().hex[:12]

    async def event_gen():
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def emit(ev: dict) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, ev)

        async def worker():
            try:
                # 1) 先跑检索阶段，实时推送 trace 与 sources
                emit({"type": "trace", "node": "route", "route": req.route or "auto"})
                try:
                    docs = agent.rag.search(req.message, mode="hybrid", use_rerank=settings.rerank_enabled)
                except Exception as exc:  # noqa: BLE001
                    docs = []
                    emit({"type": "trace", "node": "retrieve", "error": str(exc)})
                emit({"type": "sources", "sources": [d.to_dict() for d in docs]})
                emit({"type": "trace", "node": "retrieve", "hits": len(docs)})

                # 2) 运行 Agent 图（含 tool calling / interrupt）
                result = await agent.run(req.message, session_id=session_id, route=req.route)

                # 3) 推送工具调用与回答（伪流式：按片段逐步推送，前端体验为流式输出）
                for tr in result.get("trace", []):
                    if tr.get("node") == "agent" and tr.get("tool_calls"):
                        for c in tr["tool_calls"]:
                            emit({"type": "tool_call", "name": c["name"], "arguments": c.get("arguments", {})})
                    if tr.get("node") == "tools":
                        emit({"type": "tool_result", "executed": tr.get("executed", [])})

                answer = result.get("answer", "")
                for i in range(0, len(answer), 6):
                    emit({"type": "token", "content": answer[i:i + 6]})
                    await asyncio.sleep(0.012)

                if result.get("awaiting_confirm"):
                    emit({"type": "confirm", "prompt": result["confirm_prompt"], "pending_tool_calls": result.get("pending_tool_calls", [])})
                emit({"type": "done", "session_id": session_id, "answer": answer, "route": result.get("route", ""), "awaiting_confirm": result.get("awaiting_confirm", False)})
            except Exception as exc:  # noqa: BLE001
                emit({"type": "error", "message": str(exc)})
            finally:
                emit(_SENTINEL)

        task = asyncio.create_task(worker())
        try:
            while True:
                ev = await queue.get()
                if ev is _SENTINEL:
                    break
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------
@router.post("/eval/run")
async def eval_run(req: EvalRequest) -> dict:
    return await run_eval(top_k=req.top_k, modes=req.modes, rerank=req.rerank)


@router.get("/eval/questions")
async def eval_questions() -> dict:
    from app.eval.runner import load_eval_set

    return {"questions": load_eval_set()}

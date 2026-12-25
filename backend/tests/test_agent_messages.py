"""回归测试：工具调用后写入历史的消息序列必须满足 OpenAI 兼容接口的约束。

真实 DeepSeek / OpenAI 会校验「role=tool 消息必须紧跟带 tool_calls 的 assistant 消息」，
离线 MockLLM 不会校验，所以这里用一个会校验序列的 FakeLLM 把它锁死。
"""
from __future__ import annotations

import asyncio
import json

import pytest

from app.agent.graph import DiagAgent
from app.providers.llm import BaseLLM, LLMResponse, ToolCall


def _validate_openai_sequence(messages: list[dict]) -> None:
    """模拟 OpenAI 的角色序列校验。"""
    pending_tool_call_ids: list[str] = []
    for i, m in enumerate(messages):
        role = m.get("role")
        if role == "tool":
            assert pending_tool_call_ids, f"message[{i}] role=tool 缺少前置 assistant(tool_calls)"
            assert m.get("tool_call_id") in pending_tool_call_ids, f"message[{i}] tool_call_id 未匹配"
        elif role == "assistant" and m.get("tool_calls"):
            pending_tool_call_ids = [c["id"] for c in m["tool_calls"]]
        else:
            pending_tool_call_ids = []


class SequenceCheckingLLM(BaseLLM):
    """第一轮返回一个工具调用，第二轮基于工具结果作答；每次都校验消息序列。"""

    def __init__(self):
        self.calls: list[list[dict]] = []

    async def chat(self, messages, tools=None) -> LLMResponse:
        _validate_openai_sequence(messages)
        self.calls.append(messages)
        if tools and not any(m.get("role") == "tool" for m in messages):
            return LLMResponse(tool_calls=[ToolCall(id="call_1", name="lookup_dtc", arguments={"code": "P0171"})])
        return LLMResponse(content="P0171 系统过稀。")

    async def stream(self, messages, tools=None):
        resp = await self.chat(messages, tools)
        if resp.tool_calls:
            yield {"type": "tool_calls", "tool_calls": resp.tool_calls, "content": ""}
        else:
            yield {"type": "token", "content": resp.content}
            yield {"type": "done", "content": resp.content}


class FakeMCP:
    def __init__(self):
        self.called: list[tuple[str, dict]] = []

    async def list_openai_tools(self):
        return [
            {"type": "function", "function": {"name": "lookup_dtc", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "clear_dtc", "parameters": {"type": "object", "properties": {}}}},
        ]

    async def call_tool(self, name, args):
        self.called.append((name, args))
        return json.dumps({"name": name, "args": args}, ensure_ascii=False)


class DummyRAG:
    def search(self, *a, **kw):
        return []


def _run(coro):
    return asyncio.run(coro)


def test_tool_messages_follow_openai_sequence():
    llm = SequenceCheckingLLM()
    mcp = FakeMCP()
    agent = DiagAgent(rag=DummyRAG(), llm=llm, mcp_client=mcp)
    res = _run(agent.run("P0171 是什么故障？", session_id="seq-test"))
    assert not res["error"], res["error"]
    assert res["answer"] == "P0171 系统过稀。"
    assert mcp.called and mcp.called[0][0] == "lookup_dtc"
    # 含故障码的问题会走规则兜底直接调用工具，因此 LLM 至少被调用一次（一次兜底 + 一次作答或仅一次作答）
    assert len(llm.calls) >= 1


def test_clear_dtc_goes_through_confirm_and_receives_confirm_true():
    llm = SequenceCheckingLLM()
    mcp = FakeMCP()
    agent = DiagAgent(rag=DummyRAG(), llm=llm, mcp_client=mcp)
    res = _run(agent.run("帮我清除故障码", session_id="confirm-test"))
    assert res["awaiting_confirm"] is True
    assert [c["name"] for c in res["pending_tool_calls"]] == ["clear_dtc"]

    res2 = _run(agent.resume("confirm-test", approved=True))
    assert not res2["error"], res2["error"]
    assert mcp.called[-1] == ("clear_dtc", {"confirm": True})

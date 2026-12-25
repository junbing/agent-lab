"""LLM provider abstraction.

支持：
- deepseek / openai（OpenAI 兼容 Chat Completions，支持 tool calling + 流式）
- mock：无 key 时基于检索上下文生成确定性回答，保证离线可运行与可评测。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from app.config import settings


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class BaseLLM:
    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        raise NotImplementedError

    async def stream(self, messages: list[dict], tools: list[dict] | None = None) -> AsyncIterator[dict]:
        """yield {"type": "token"|"tool_calls"|"done", ...}"""
        raise NotImplementedError


class OpenAICompatibleLLM(BaseLLM):
    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.1, timeout: float = 30.0):
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model
        self.temperature = temperature

    def _kwargs(self, messages, tools):
        kw: dict[str, Any] = dict(model=self.model, messages=messages, temperature=self.temperature)
        if tools:
            kw["tools"] = tools
            kw["tool_choice"] = "auto"
        return kw

    async def chat(self, messages, tools=None) -> LLMResponse:
        resp = await self.client.chat.completions.create(**self._kwargs(messages, tools))
        msg = resp.choices[0].message
        calls = []
        for tc in (msg.tool_calls or []):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
        return LLMResponse(content=msg.content or "", tool_calls=calls)

    async def stream(self, messages, tools=None) -> AsyncIterator[dict]:
        stream = await self.client.chat.completions.create(stream=True, **self._kwargs(messages, tools))
        pending: dict[int, dict] = {}
        content_acc = ""
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                content_acc += delta.content
                yield {"type": "token", "content": delta.content}
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    slot = pending.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function and tc.function.name:
                        slot["name"] = tc.function.name
                    if tc.function and tc.function.arguments:
                        slot["arguments"] += tc.function.arguments
        if pending:
            calls = []
            for i in sorted(pending):
                slot = pending[i]
                try:
                    args = json.loads(slot["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                calls.append(ToolCall(id=slot["id"] or f"call_{i}", name=slot["name"], arguments=args))
            yield {"type": "tool_calls", "tool_calls": calls, "content": content_acc}
        else:
            yield {"type": "done", "content": content_acc}


class MockLLM(BaseLLM):
    """Deterministic offline model.

    - 若 messages 中包含 RAG 上下文，则抽取上下文条目生成带引用的回答；
    - 若用户问题包含「指令/清码/读取故障码/数据流」关键词且存在工具，则发起对应 tool call。
    """

    TOOL_HINTS = [
        ("clear_dtc", ["清除故障码", "清码", "清除故障"]),
        ("read_dtc", ["读取故障码", "读码", "故障码有哪些", "有没有故障码"]),
        ("read_data_stream", ["数据流", "怠速转速", "水温读数", "燃油修正"]),
        ("lookup_dtc", ["解释", "什么意思", "含义", "故障码说明"]),
    ]

    async def chat(self, messages, tools=None) -> LLMResponse:
        resp = None
        async for ev in self.stream(messages, tools):
            if ev["type"] == "tool_calls":
                return LLMResponse(content=ev.get("content", ""), tool_calls=ev["tool_calls"])
            if ev["type"] == "done":
                resp = LLMResponse(content=ev["content"])
        return resp or LLMResponse()

    async def stream(self, messages, tools=None) -> AsyncIterator[dict]:
        # 若上一条是 tool 结果，直接总结，不再调用工具
        last = messages[-1] if messages else {}
        user_msg = next((m for m in reversed(messages) if m.get("role") == "user"), {})
        user_text = user_msg.get("content", "") if isinstance(user_msg.get("content"), str) else ""

        # 若上下文中已有本轮工具结果，直接总结（真实模型由 LLM 综合，mock 直接转述）
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        if tool_msgs:
            # 只取「最后一条 user 之前」的工具消息：正常为本轮结果；若来自上一轮（已清理失败），取最后一条兜底
            last_user_idx = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
            chosen = [m for m in messages[:last_user_idx] if m.get("role") == "tool"] if last_user_idx >= 0 else []
            chosen = (chosen or tool_msgs)[-2:]
            parts = []
            for tm in chosen:
                parts.append(self._summarize_tool(user_text, tm.get("content", "")))
            summary = "\n".join(parts)
            for piece in _split_chunks(summary):
                yield {"type": "token", "content": piece}
            yield {"type": "done", "content": summary}
            return

        if tools:
            call = self._maybe_tool_call(user_msg, tools)
            if call:
                yield {"type": "tool_calls", "tool_calls": [call], "content": ""}
                return

        context = _extract_context(messages)
        answer = self._answer_from_context(user_text, context)
        for piece in _split_chunks(answer):
            yield {"type": "token", "content": piece}
        yield {"type": "done", "content": answer}

    def _maybe_tool_call(self, user_msg: dict, tools: list[dict]) -> ToolCall | None:
        text = user_msg.get("content", "") or ""
        names = {t["function"]["name"] for t in tools}
        for name, kws in self.TOOL_HINTS:
            if name in names and any(k in text for k in kws):
                args: dict[str, Any] = {}
                if name == "lookup_dtc":
                    m = re.search(r"[PCBU][0-9A-F]{4}", text.upper())
                    if m:
                        args["code"] = m.group(0)
                    else:
                        return None
                if name == "read_data_stream":
                    m = re.search(r"[A-Za-z_]+", text)
                    args["parameter"] = "engine_rpm"
                return ToolCall(id=f"mock_{name}", name=name, arguments=args)
        return None

    @staticmethod
    def _summarize_tool(question: str, tool_content: str) -> str:
        try:
            data = json.loads(tool_content)
        except Exception:
            return f"工具返回结果：{tool_content}"
        if isinstance(data, dict) and "summary" in data:
            text = f"已完成操作：{data['summary']}。{data.get('note', '')}".strip()
            if data.get("detail"):
                text += "\n" + data["detail"][:600]
            return text
        return f"工具返回：{json.dumps(data, ensure_ascii=False)[:600]}"

    @staticmethod
    def _answer_from_context(question: str, context: str) -> str:
        if not context.strip():
            return "（离线模拟回复）未检索到相关资料，请提供故障码或更具体的故障现象，例如「P0171 怠速抖动」。"
        lines = [l.strip() for l in context.splitlines() if l.strip()]
        bullets = []
        for l in lines:
            if l.startswith("[") or l.startswith("-"):
                bullets.append(l)
            if len(bullets) >= 5:
                break
        body = "\n".join(bullets) if bullets else "\n".join(lines[:5])
        return (
            f"（离线模拟回复）针对「{question[:40]}」的检索结果如下：\n{body}\n\n"
            "结论：建议按上述要点逐步排查，优先做最小成本的验证（读数据流/对调部件/烟雾测试）。"
        )


def _extract_context(messages: list[dict]) -> str:
    for m in messages:
        if m.get("role") == "system" and "【检索资料】" in (m.get("content") or ""):
            c = m["content"]
            return c.split("【检索资料】", 1)[1].split("【检索资料结束】", 1)[0]
    return ""


def _split_chunks(text: str, size: int = 12) -> list[str]:
    return [text[i:i + size] for i in range(0, len(text), size)]


def get_llm() -> BaseLLM:
    if settings.use_mock_llm:
        return MockLLM()
    return OpenAICompatibleLLM(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout,
    )

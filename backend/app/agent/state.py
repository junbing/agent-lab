"""LangGraph Agent 状态定义（State / Reducer）。

Graph 结构：

    START → route → retrieve（RAG，条件边：没检索到资料也可继续）→ agent
    agent ──(有 tool_calls)──> tools → agent   （循环，最多 max_agent_steps）
    agent ──(有 interrupt，如 clear_dtc)──> confirm（interrupt）→ tools / END
    agent ──(无 tool_calls)──> END
"""
from __future__ import annotations

from operator import add
from typing import Annotated, Any, TypedDict


def merge_tool_calls(left: list[dict], right: list[dict]) -> list[dict]:
    return (left or []) + (right or [])


def merge_messages(left: list[dict], right: list[dict]) -> list[dict]:
    """消息列表合并：None 表示清空（新的一轮开始时保留仅 user/assistant 历史）。"""
    if right is None:
        return [m for m in (left or []) if m.get("role") in ("user", "assistant")]
    return (left or []) + (right or [])


def merge_dict(left: dict, right: dict) -> dict:
    return {**(left or {}), **(right or {})}


class AgentState(TypedDict, total=False):
    # 对话输入
    messages: Annotated[list[dict], merge_messages]  # OpenAI 格式 message 列表
    question: str  # 本轮用户问题（用于检索与评测）
    session_id: str

    # 检索上下文
    context: list[dict]  # 检索到的 chunks
    route: str  # 意图路由：rag / tool / hybrid

    # ReAct 控制
    steps: int
    pending_tool_calls: list[dict]  # 本轮需要执行/确认的工具调用（覆盖式，非累加）
    tool_results: list[dict]  # 本轮工具结果
    final_answer: str
    need_confirm: bool
    confirm_prompt: str
    error: str
    finalize_answer: bool
    tools_executed: bool
    suppress_tools: bool  # 本轮已执行过工具：不再提供工具，强制模型基于结果作答
    round_id: str

    # 评测/调试
    trace: Annotated[list[dict], add]
    meta: Annotated[dict, merge_dict]


class GraphInput(TypedDict, total=False):
    question: str
    session_id: str
    history: list[dict]
    route: str
    meta: dict[str, Any]

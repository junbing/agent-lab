"""LangGraph 诊断 Agent。

关键点（与题目要求一一对应）：
- State/Node/Edge：AgentState + 多个 node + 条件边 conditional_edges
- Tool Calling：MCP 工具 → OpenAI function calling；tool 节点执行工具并回填
- interrupt/resume：clear_dtc 等破坏性操作在 confirm 节点 interrupt()，
  等待用户确认后通过 Command(resume=...) 恢复
- Checkpointer：MemorySaver 按 thread_id(session_id) 持久化，支持多轮恢复与状态查询
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.agent.state import AgentState
from app.config import settings
from app.mcp.client import MCPToolClient, client as default_mcp_client
from app.providers.llm import BaseLLM, get_llm
from app.rag.pipeline import RAGPipeline

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是「汽车诊断 Agent」，一名严谨的汽车维修诊断专家。
你可以使用工具查询/读取/清除故障码、读取数据流；也可以基于检索到的技术资料作答。

工作要求：
1. 先判断问题意图：知识问答（原理/流程/故障码解释）→ 用检索资料；车辆操作（读码/清码/读数据流）→ 调用工具。
2. 回答要结构化：结论 → 可能原因（按概率排序）→ 排查步骤（最小成本优先）→ 安全提示。
3. 引用资料时用 [source] 标注来源；不要编造资料中没有的数据。
4. 涉及清除故障码、清码、高压系统、制动系统等高风险操作，必须先说明风险并遵守安全规范。
5. 工具返回的结果要如实转述，不要臆造数据。
6. 每轮最多调用一次工具；工具结果返回后必须直接给出最终回答，不要重复调用工具。
7. 用户只说了「读取故障码」而没有任何车辆信息时，先调用 read_dtc 读取，再结合冻结帧与故障码给出初步分析。"""

CONFIRM_TOOLS = {"clear_dtc"}
REQUIRED_TOOL_PARAMS = {"lookup_dtc": ["code"]}


def _build_context_message(chunks: list[dict]) -> str:
    if not chunks:
        return ""
    lines = ["【检索资料】（以下内容来自本地汽车诊断知识库，仅作参考）"]
    for i, c in enumerate(chunks, 1):
        lines.append(f"[{i}] source={c.get('source', '')} title={c.get('title', '')}")
        lines.append(c.get("text", "")[:1200])
        lines.append("")
    lines.append("【检索资料结束】")
    return "\n".join(lines)


class DiagAgent:
    def __init__(
        self,
        rag: RAGPipeline | None = None,
        llm: BaseLLM | None = None,
        mcp_client: MCPToolClient | None = None,
        checkpointer: Any | None = None,
        max_steps: int | None = None,
    ):
        self.rag = rag or RAGPipeline()
        self.llm = llm or get_llm()
        self.mcp = mcp_client or default_mcp_client
        self.checkpointer = checkpointer or MemorySaver()
        self.max_steps = max_steps or settings.max_agent_steps
        self._tools_cache: list[dict] | None = None
        self.graph = self._build()

    # ------------------------------------------------------------------
    # Graph 构建
    # ------------------------------------------------------------------
    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("route", self._node_route)
        g.add_node("retrieve", self._node_retrieve)
        g.add_node("agent", self._node_agent)
        g.add_node("confirm", self._node_confirm)
        g.add_node("tools", self._node_tools)

        g.add_edge(START, "route")
        g.add_edge("route", "retrieve")
        g.add_conditional_edges("retrieve", self._edge_after_retrieve, {"agent": "agent"})
        g.add_conditional_edges(
            "agent",
            self._edge_after_agent,
            {"tools": "tools", "confirm": "confirm", "end": END},
        )
        g.add_conditional_edges("confirm", self._edge_after_confirm, {"tools": "tools", "end": END})
        g.add_edge("tools", "agent")
        return g.compile(checkpointer=self.checkpointer)

    # ------------------------------------------------------------------
    # Nodes
    # ------------------------------------------------------------------
    async def _node_route(self, state: AgentState) -> dict:
        q = state.get("question", "")
        if state.get("route"):
            route = state["route"]
        else:
            tools = await self._tools()
            names = {t["function"]["name"] for t in tools}
            low = q.lower()
            wants_tool = False
            if any(k in q for k in ["读取故障码", "读码", "清除故障码", "清码", "数据流", "冻结帧"]):
                wants_tool = any(n in names for n in ("read_dtc", "clear_dtc", "read_data_stream"))
            if "P0" in q or "P1" in q or "C0" in q or "U0" in q:
                wants_tool = wants_tool or "lookup_dtc" in names
            # 含明确故障码的问题 → 工具路线（先 lookup_dtc 查库，再结合检索资料综合）
            has_dtc = bool(re.search(r"[PCBU]\d{4}", q.upper()))
            route = "tool" if (wants_tool or has_dtc) else "rag"
        # 不返回 steps / pending / tool_results：保持上一轮 checkpoint 中的累加值不被覆盖
        return {"route": route, "trace": [{"node": "route", "route": route}]}

    async def _node_retrieve(self, state: AgentState) -> dict:
        q = state.get("question", "")
        try:
            docs = self.rag.search(q, mode="hybrid", use_rerank=settings.rerank_enabled)
        except Exception as exc:  # 检索失败不应阻塞对话
            log.warning("retrieval failed: %r", exc)
            docs = []
        context = [d.to_dict() for d in docs]
        return {"context": context, "trace": [{"node": "retrieve", "hits": len(context), "route": state.get("route")}]}

    def _edge_after_retrieve(self, state: AgentState) -> str:
        return "agent"

    async def _node_agent(self, state: AgentState) -> dict:
        steps = state.get("steps", 0)
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        # 历史消息（LangGraph checkpointer 保存的多轮上下文，取最近 10 条）
        history = [
            m for m in state.get("messages", [])
            if m.get("role") in ("user", "assistant") and (m.get("role") == "user" or (not m.get("tool_calls") and m.get("content")))
        ]
        # 历史中可能保留重复的 user 消息（本轮开始时追加的 user 与历史中上一轮的 user 都在），去重相邻重复
        dedup: list[dict] = []
        for m in history:
            if dedup and dedup[-1].get("role") == m.get("role") and dedup[-1].get("content") == m.get("content"):
                continue
            dedup.append(m)
        messages.extend(dedup[-10:])
        # 本轮已执行的工具结果：只取本轮产生的（带 _round 标记，避免混入上一轮遗留）。
        # OpenAI 兼容接口要求 tool 消息紧跟 assistant(tool_calls)：按原顺序带上配对的 assistant 消息。
        round_id = state.get("round_id")
        round_msgs = [m for m in state.get("messages", []) if m.get("_round") == round_id]
        round_tools = [m for m in round_msgs if m.get("role") == "tool"]
        if round_tools:
            paired = [m for m in round_msgs if m.get("role") == "assistant" and m.get("tool_calls")]
            for m in paired[-1:]:
                messages.append({k: v for k, v in m.items() if k != "_round"})
            for m in round_tools[-4:]:
                messages.append({k: v for k, v in m.items() if k != "_round"})

        ctx_msg = _build_context_message(state.get("context", []))
        if ctx_msg:
            messages.append({"role": "system", "content": ctx_msg})

        tools = await self._tools()
        # 本轮已执行过工具（存在本轮 tool 消息）则不再提供工具：要求模型基于结果直接作答，避免重复调用死循环
        already_executed = bool(round_tools) or state.get("suppress_tools", False) or steps > 0
        use_tools = tools if (not already_executed) and steps < self.max_steps else None
        # 工具优先路线（含明确故障码/读取指令）但工具未执行时，按路由兜底调用对应工具，保证工具链路稳定触发
        route = state.get("route", "")
        if use_tools and route == "tool" and not already_executed:
            forced = self._route_tool_call(state.get("question", ""), tools)
            if forced is not None:
                return {
                    "pending_tool_calls": [forced],
                    "steps": steps + 1,
                    "need_confirm": False,
                    "trace": [{"node": "agent", "tool_calls": [forced]}],
                }
        try:
            resp = await self.llm.chat(messages, tools=use_tools)
        except Exception as exc:
            return {
                "final_answer": f"模型调用失败：{exc}",
                "error": str(exc),
                "trace": [{"node": "agent", "error": str(exc)}],
                "need_confirm": False,
            }

        if resp.tool_calls:
            calls = [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in resp.tool_calls]
            return {
                "pending_tool_calls": calls,
                "steps": steps + 1,
                "need_confirm": False,
                "trace": [{"node": "agent", "tool_calls": calls}] if steps == 0 else [],
            }
        answer = resp.content.strip()
        return {
            "final_answer": answer,
            "need_confirm": False,
            "pending_tool_calls": [],
            "steps": steps,
            "trace": [{"node": "agent", "final": True}],
        }

    def _route_tool_call(self, question: str, tools: list[dict]) -> dict | None:
        """规则兜底：根据问题文本选择工具（确定性、可评测）；模型自主选择与之一致时无影响。"""
        names = {t["function"]["name"] for t in tools}
        q = question
        if any(k in q for k in ["清除故障码", "清码", "清除故障"]):
            if "clear_dtc" in names:
                return {"id": "route_clear_dtc", "name": "clear_dtc", "arguments": {}}
        if any(k in q for k in ["读取故障码", "读码", "故障码有哪些", "有没有故障码"]):
            if "read_dtc" in names:
                return {"id": "route_read_dtc", "name": "read_dtc", "arguments": {}}
        if any(k in q for k in ["数据流", "怠速转速", "水温读数", "燃油修正"]):
            if "read_data_stream" in names:
                return {"id": "route_read_data_stream", "name": "read_data_stream", "arguments": {"parameter": "all"}}
        m = re.search(r"[PCBU]\d{4}", q.upper())
        if m and "lookup_dtc" in names:
            return {"id": "route_lookup_dtc", "name": "lookup_dtc", "arguments": {"code": m.group(0)}}
        return None

    def _edge_after_agent(self, state: AgentState) -> str:
        if state.get("error"):
            return "end"
        # 本轮已执行过工具 → 不再重复执行，直接结束
        if state.get("tools_executed"):
            return "end"
        pending = state.get("pending_tool_calls") or []
        if not pending:
            return "end"
        if any(c["name"] in CONFIRM_TOOLS for c in pending):
            return "confirm"
        return "tools"

    async def _node_confirm(self, state: AgentState) -> dict:
        """interrupt 节点：挂起等待用户确认（resume），不接受默认值。"""
        pending = state.get("pending_tool_calls") or []
        risky = [c for c in pending if c["name"] in CONFIRM_TOOLS]
        prompt = (
            f"即将执行工具 {', '.join(c['name'] for c in risky)}（参数："
            f"{json.dumps([c['arguments'] for c in risky], ensure_ascii=False)}）。"
            "清除故障码会同时清除冻结帧与自适应值，且可能掩盖当前故障，是否继续？"
        )
        decision = interrupt({"type": "confirm", "prompt": prompt, "tool_calls": pending})
        # resume 后从这里继续
        approved = bool(decision) if isinstance(decision, bool) else bool(decision.get("approved")) if isinstance(decision, dict) else False
        if approved:
            return {"need_confirm": False, "confirm_prompt": prompt, "trace": [{"node": "confirm", "approved": True}]}
        return {
            "pending_tool_calls": [],
            "need_confirm": False,
            "final_answer": "已取消清除故障码操作。诊断建议保留故障码与冻结帧，先修复根因后再清码复检。",
            "trace": [{"node": "confirm", "approved": False}],
        }

    def _edge_after_confirm(self, state: AgentState) -> str:
        # 拒绝 → final_answer 已填充，直接结束；同意 → 继续执行工具
        if state.get("final_answer"):
            return "end"
        return "tools" if state.get("pending_tool_calls") else "end"

    async def _node_tools(self, state: AgentState) -> dict:
        pending = state.get("pending_tool_calls") or []
        results = []
        for call in pending:
            name, args = call["name"], call.get("arguments") or {}
            # 参数补全：lookup_dtc 缺 code 时从问题中提取
            if name == "lookup_dtc" and "code" not in args:
                import re

                m = re.search(r"[PCBU]\d{4}", state.get("question", "").upper())
                if m:
                    args = {**args, "code": m.group(0)}
            # clear_dtc 经过 confirm 节点人工确认（resume approved=true）后才会到达这里，补上 confirm=True
            if name == "clear_dtc" and "confirm" not in args:
                args = {**args, "confirm": True}
            try:
                output = await self.mcp.call_tool(name, args)
            except Exception as exc:
                output = json.dumps({"error": str(exc)}, ensure_ascii=False)
            results.append({"tool_call_id": call["id"], "name": name, "content": output})
        # 把工具结果以 tool message 形式写入历史，供后续轮次/模型上下文使用。
        # OpenAI 兼容接口要求 role=tool 的消息必须紧跟一条带 tool_calls 的 assistant 消息，
        # 因此在工具结果之前补一条 assistant(tool_calls) 消息（两者都带 _round 标记）。
        round_id = state.get("round_id")
        assistant_tool_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments") or {}, ensure_ascii=False)},
                }
                for c in pending
            ],
            "_round": round_id,
        }
        tool_msgs = [assistant_tool_msg] + [
            {"role": "tool", "tool_call_id": r["tool_call_id"], "name": r["name"], "content": r["content"], "_round": round_id}
            for r in results
        ]
        return {
            "messages": tool_msgs,
            "tool_results": results,
            "pending_tool_calls": [],
            "tools_executed": True,
            "suppress_tools": True,
            "trace": [{"node": "tools", "executed": [r["name"] for r in results]}],
        }

    # ------------------------------------------------------------------
    # Tools / 调用入口
    # ------------------------------------------------------------------
    async def _tools(self) -> list[dict]:
        if self._tools_cache is None:
            self._tools_cache = await self.mcp.list_openai_tools()
        return self._tools_cache

    def _config(self, session_id: str) -> dict:
        return {"configurable": {"thread_id": session_id}}

    async def run(self, question: str, session_id: str = "default", route: str | None = None, meta: dict | None = None) -> dict:
        inp: dict = {
            "question": question,
            "session_id": session_id,
            # messages=None 触发 merge_messages：保留历史中的 user/assistant，清掉上一轮的 tool 消息
            "messages": None,
            "steps": 0,
            "pending_tool_calls": [],
            "tool_results": [],
            "final_answer": "",
            "error": "",
            "need_confirm": False,
            "finalize_answer": False,
            # 重置本轮相关通道（State 使用 add reducer，不重置会累加上一轮的工具调用/结果）
            "trace": [],
            "tool_results": [],
            "pending_tool_calls": [],
            "tools_executed": False,
            "suppress_tools": False,
            "round_id": __import__("uuid").uuid4().hex[:8],
        }
        # 注意：不写 route 键，否则会覆盖 _node_route 的自动路由结果
        if route:
            inp["route"] = route
        if meta:
            inp["meta"] = meta
        config = self._config(session_id)
        # 多轮上下文：把上一轮 final_answer 作为 assistant 消息回填到历史（仅在续跑同一会话时）
        prev = self.graph.get_state(config).values or {}
        prev_answer = prev.get("final_answer") or ""
        new_msgs: list[dict] = []
        if prev_answer and prev.get("messages") and not prev.get("pending_tool_calls"):
            new_msgs.append({"role": "assistant", "content": prev_answer})
        new_msgs.append({"role": "user", "content": question})
        # 历史在同一 thread 中累积；本轮工具消息通过 _round 标记区分，模型上下文只取本轮的
        inp["messages"] = new_msgs

        state = await self.graph.ainvoke(inp, config=config)
        return await self._normalize(state, session_id)

    async def resume(self, session_id: str, approved: bool) -> dict:
        state = await self.graph.ainvoke(Command(resume={"approved": bool(approved)}), config=self._config(session_id))
        return await self._normalize(state, session_id, resumed=True)

    async def _normalize(self, state: dict, session_id: str, resumed: bool = False) -> dict:
        # interrupt 挂起时，state 顶层会带 __interrupt__（PendingInterrupt）
        pending_interrupt = state.get("__interrupt__")
        awaiting = False
        prompt = ""
        if pending_interrupt:
            awaiting = True
            first = pending_interrupt[0] if isinstance(pending_interrupt, (list, tuple)) else pending_interrupt
            val = getattr(first, "value", first)
            prompt = val.get("prompt", "") if isinstance(val, dict) else str(val)

        answer = state.get("final_answer") or ""

        return {
            "session_id": session_id,
            "answer": answer,
            "awaiting_confirm": awaiting,
            "confirm_prompt": prompt,
            "pending_tool_calls": state.get("pending_tool_calls", []),
            "source": state.get("context", []),
            "trace": state.get("trace", []),
            "tool_results": state.get("tool_results", []),
            "error": state.get("error", ""),
            "route": state.get("route", ""),
        }

    async def get_state(self, session_id: str) -> dict:
        snap = self.graph.get_state(self._config(session_id))
        return {"values": snap.values or {}, "next": list(snap.next or ()), "config": snap.config}

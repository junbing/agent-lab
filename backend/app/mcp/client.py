"""MCP Client：连接 MCP Server，发现工具并把 MCP tool 适配为 OpenAI function-calling 格式。

- 优先 streamable-http（默认连接本机 `app.mcp.server` 启动的服务）
- 连接失败时自动降级为进程内工具（in-process），保证 Agent 始终可用
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path

from app.config import settings
from app.tools import diagnostics as diag

log = logging.getLogger(__name__)
BACKEND_DIR = Path(__file__).resolve().parent.parent.parent


def _mcp_to_openai(tool) -> dict:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.inputSchema,
        },
    }


class MCPToolClient:
    def __init__(self, server_url: str | None = None):
        self.server_url = server_url or f"http://{settings.mcp_host}:{settings.mcp_port}/mcp"
        self.mode = "uninitialized"
        self._stack = None
        self._session = None
        self._names: list[str] = []

    async def start(self) -> None:
        """尝试连接 MCP Server；失败则降级到进程内工具（带超时保护）。"""
        if self._session is not None or self.mode == "in-process":
            return
        host_port = self.server_url.split("://", 1)[-1].split("/", 1)[0]
        host, _, port = host_port.partition(":")
        # 先做一次快速 TCP 探测，避免 MCP 客户端在服务未启动时长时间挂起
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_connection(host, int(port or 80)), timeout=1.5)
            writer.close()
            await writer.wait_closed()
        except Exception as exc:
            log.warning("MCP server %s not reachable (%r); fallback to in-process tools", self.server_url, exc)
            self.mode = "in-process"
            self._names = list(diag.TOOLS.keys())
            return
        try:
            from contextlib import AsyncExitStack

            from mcp import ClientSession
            from mcp.client.streamable_http import streamablehttp_client

            # 注意：流式 HTTP 客户端需在独立 task 中运行其上下文（anyio cancel scope 要求），
            # 这里用一次性 task 建立连接并把 session 交给调用方。
            # （同一事件循环内长期持有见 _connect_task）
            stack = AsyncExitStack()
            read, write, _ = await asyncio.wait_for(stack.enter_async_context(streamablehttp_client(self.server_url)), timeout=5)
            try:
                session = await asyncio.wait_for(stack.enter_async_context(ClientSession(read, write)), timeout=5)
                await asyncio.wait_for(session.initialize(), timeout=10)
                tools = await asyncio.wait_for(session.list_tools(), timeout=10)
            except Exception:
                await stack.aclose()
                raise
            self._stack = stack
            self._session = session
            self._names = [t.name for t in tools.tools]
            self.mode = "mcp-http"
            log.info("connected to MCP server %s, tools=%s", self.server_url, self._names)
        except Exception as exc:
            log.warning("MCP server unavailable (%r); fallback to in-process tools", exc)
            self.mode = "in-process"
            self._names = list(diag.TOOLS.keys())

    async def aclose(self) -> None:
        if self._stack is not None:
            try:
                await self._stack.aclose()
            except Exception:
                pass
        self._stack = None
        self._session = None

    async def list_openai_tools(self) -> list[dict]:
        await self.start()
        if self.mode == "mcp-http" and self._session is not None:
            res = await self._session.list_tools()
            return [_mcp_to_openai(t) for t in res.tools]
        return diag.OPENAI_TOOLS

    async def call_tool(self, name: str, arguments: dict) -> str:
        await self.start()
        if self.mode == "mcp-http" and self._session is not None:
            res = await self._session.call_tool(name, arguments or {})
            parts = []
            for c in res.content:
                if getattr(c, "type", "") == "text":
                    parts.append(c.text)
            return "\n".join(parts) if parts else json.dumps({"ok": True})
        return diag.run_tool(name, arguments or {})


class StdioMCPClient(MCPToolClient):
    """以子进程方式启动 MCP Server（stdio 传输），用于测试/演示。"""

    async def start(self) -> None:
        if self._session is not None:
            return
        from contextlib import AsyncExitStack

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        stack = AsyncExitStack()
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "app.mcp.server", "--stdio"],
            cwd=str(BACKEND_DIR),
        )
        read, write = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        tools = await session.list_tools()
        self._stack = stack
        self._session = session
        self._names = [t.name for t in tools.tools]
        self.mode = "mcp-stdio"


client = MCPToolClient()


async def main() -> None:  # pragma: no cover - 手动验证用
    await client.start()
    print("mode:", client.mode)
    print("tools:", [t["function"]["name"] for t in await client.list_openai_tools()])
    print(await client.call_tool("lookup_dtc", {"code": "P0171"}))


if __name__ == "__main__":
    asyncio.run(main())

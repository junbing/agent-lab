"""MCP Server：把汽车诊断指令封装为标准 MCP 工具。

启动方式（独立进程）：
    python -m app.mcp.server            # streamable-http，默认 127.0.0.1:8765/mcp
    python -m app.mcp.server --stdio    # stdio，供 Claude Desktop 等客户端使用

Agent 侧通过 MCP Client（streamable-http 或 stdio）动态发现并调用这些工具。
"""
from __future__ import annotations

import json
import sys

from mcp.server.fastmcp import FastMCP

from app.config import settings
from app.tools import diagnostics as diag

mcp = FastMCP(
    "auto-diag-tools",
    instructions="汽车诊断工具集：故障码查询/读取/清除、数据流读取。",
    host=settings.mcp_host,
    port=settings.mcp_port,
)


@mcp.tool()
def lookup_dtc(code: str) -> str:
    """查询 OBD 故障码含义、常见原因与诊断步骤，例如 P0171。"""
    return json.dumps(diag.lookup_dtc(code), ensure_ascii=False)


@mcp.tool()
def read_dtc(system: str = "all") -> str:
    """读取 ECU 当前故障码（当前/待定/历史）。system 可选 all/engine/abs/bcm。"""
    return json.dumps(diag.read_dtc(system), ensure_ascii=False)


@mcp.tool()
def clear_dtc(confirm: bool = False) -> str:
    """清除故障码、冻结帧与自适应值。执行前需用户确认 confirm=true。"""
    return json.dumps(diag.clear_dtc(confirm), ensure_ascii=False)


@mcp.tool()
def read_data_stream(parameter: str = "all") -> str:
    """读取 OBD 数据流参数：engine_rpm/coolant_temp/maf/stft/ltft/o2_s1/fuel_pressure/battery_voltage 或 all。"""
    return json.dumps(diag.read_data_stream(parameter), ensure_ascii=False)


if __name__ == "__main__":
    if "--stdio" in sys.argv:
        mcp.run(transport="stdio")
    else:
        mcp.run(transport="streamable-http")

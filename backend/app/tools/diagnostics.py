"""汽车诊断工具实现（纯同步函数，MCP Server 与内置工具共用）。

所有工具返回 JSON 可序列化的 dict，字段 `summary` 用于人类可读摘要。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

KB_DIR = Path(__file__).resolve().parent.parent / "data" / "kb"


def _dtc_db() -> dict[str, dict]:
    """从知识库 markdown 解析故障码条目：{code: {title, section}}"""
    db: dict[str, dict] = {}
    text = (KB_DIR / "dtc_codes.md").read_text(encoding="utf-8")
    current = None
    for line in text.splitlines():
        m = re.match(r"^##\s+([PCBU]\d{4}[A-Z0-9/ ]*)\s+(.*)$", line)
        if m:
            codes = re.findall(r"[PCBU]\d{4}", m.group(1))
            current = {"title": m.group(2).strip(), "codes": codes, "body": [f"## {m.group(1)} {m.group(2).strip()}"]}
            for c in codes:
                db[c] = current
        elif line.startswith("## "):
            current = None
        elif current is not None:
            current["body"].append(line)
    return db


def lookup_dtc(code: str) -> dict:
    code = code.upper().strip()
    db = _dtc_db()
    entry = db.get(code)
    if not entry:
        return {"code": code, "found": False, "summary": f"未在本地故障码库中找到 {code}", "detail": ""}
    return {
        "code": code,
        "found": True,
        "title": entry["title"],
        "summary": f"{code}：{entry['title']}",
        "detail": "\n".join(entry["body"]).strip(),
    }


def read_dtc(system: str = "all") -> dict:
    return {
        "summary": "已读取全车故障码（模拟 ECU 返回）",
        "system": system,
        "dtcs": [
            {"code": "P0171", "status": "current", "description": "系统过稀（第 1 列）"},
            {"code": "P0300", "status": "pending", "description": "随机/多缸失火"},
            {"code": "P0304", "status": "pending", "description": "4 缸失火"},
            {"code": "P0420", "status": "history", "description": "三元催化器效率低于阈值（第 1 列）"},
        ],
        "note": "演示数据：由 mock ECU 返回，真实环境需接入车辆 OBD 接口。",
    }


def clear_dtc(confirm: bool = False) -> dict:
    return {
        "summary": "已清除故障码（模拟）" if True else "",
        "confirmed": confirm,
        "cleared": ["P0171", "P0300", "P0304", "P0420"],
        "note": "清码不会修复根因；建议先保存冻结帧与数据流，修复后再清码复检。",
    }


def read_data_stream(parameter: str = "all") -> dict:
    params = {
        "engine_rpm": {"name": "发动机转速", "value": 760, "unit": "rpm", "range": "650-850"},
        "coolant_temp": {"name": "冷却液温度", "value": 92, "unit": "℃", "range": "85-100"},
        "maf": {"name": "空气流量", "value": 2.4, "unit": "g/s", "range": "2-5"},
        "stft": {"name": "短期燃油修正", "value": 6.3, "unit": "%", "range": "-10~+10"},
        "ltft": {"name": "长期燃油修正", "value": 18.8, "unit": "%", "range": "-10~+10"},
        "o2_s1": {"name": "前氧传感器", "value": 0.45, "unit": "V", "range": "0.1-0.9 快速切换"},
        "fuel_pressure": {"name": "燃油压力", "value": 3.4, "unit": "bar", "range": "3.0-4.0"},
        "battery_voltage": {"name": "蓄电池电压", "value": 12.6, "unit": "V", "range": ">=12.4"},
    }
    key = parameter.lower().strip()
    if key in ("", "all"):
        selected = params
    elif key in params:
        selected = {key: params[key]}
    else:
        return {"summary": f"未知数据流参数 {parameter}", "parameter": parameter, "items": {}, "note": ""}
    flagged = [k for k, v in selected.items() if k in ("ltft", "stft") and abs(v["value"]) > 10]
    return {
        "summary": f"已读取 {len(selected)} 项数据流" + (f"，异常项：{', '.join(flagged)}" if flagged else ""),
        "parameter": key,
        "items": selected,
        "abnormal": flagged,
        "note": "演示数据：由 mock ECU 返回。",
    }


TOOL_SPECS = [
    {
        "name": "lookup_dtc",
        "description": "查询某个 OBD 故障码（如 P0171）的含义、常见原因与诊断步骤。",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "故障码，如 P0171、C0035"}},
            "required": ["code"],
        },
        "func": lookup_dtc,
    },
    {
        "name": "read_dtc",
        "description": "读取车辆 ECU 当前故障码（当前/待定/历史）及冻结帧概览。",
        "parameters": {
            "type": "object",
            "properties": {"system": {"type": "string", "description": "系统：all/engine/abs/bcm", "default": "all"}},
            "required": [],
        },
        "func": read_dtc,
    },
    {
        "name": "clear_dtc",
        "description": "清除车辆故障码（会同时清除冻结帧与自适应值，需要用户确认）。",
        "parameters": {
            "type": "object",
            "properties": {"confirm": {"type": "boolean", "description": "是否确认清除"}},
            "required": [],
        },
        "func": clear_dtc,
    },
    {
        "name": "read_data_stream",
        "description": "读取 OBD 数据流参数，如 engine_rpm/coolant_temp/maf/stft/ltft/o2_s1/fuel_pressure/battery_voltage。",
        "parameters": {
            "type": "object",
            "properties": {"parameter": {"type": "string", "description": "参数名或 all", "default": "all"}},
            "required": [],
        },
        "func": read_data_stream,
    },
]

TOOLS = {s["name"]: s["func"] for s in TOOL_SPECS}
OPENAI_TOOLS = [
    {"type": "function", "function": {"name": s["name"], "description": s["description"], "parameters": s["parameters"]}}
    for s in TOOL_SPECS
]


def run_tool(name: str, arguments: str | dict) -> str:
    if name not in TOOLS:
        return json.dumps({"error": f"unknown tool: {name}"}, ensure_ascii=False)
    args = json.loads(arguments) if isinstance(arguments, str) else (arguments or {})
    try:
        return json.dumps(TOOLS[name](**args), ensure_ascii=False)
    except TypeError as exc:
        return json.dumps({"error": f"bad arguments for {name}: {exc}"}, ensure_ascii=False)

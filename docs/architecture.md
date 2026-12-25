# 架构设计

## 总体架构

```mermaid
flowchart TB
    subgraph FE["Vue 3 前端 (frontend/)"]
        UI["聊天界面<br/>流式消息 / 引用来源 / 工具轨迹 / 清码确认卡片"]
        SSE["api.js<br/>fetch + ReadableStream SSE 消费"]
    end

    subgraph BE["FastAPI 服务端 (backend/app)"]
        API["API 层 /api<br/>/agent/stream /agent/chat /agent/confirm<br/>/rag/retrieve /rag/stats /eval/run /health"]
        AGENT["LangGraph Agent<br/>StateGraph"]
        RAG["RAG Pipeline"]
        MCPC["MCP Client"]
        EVAL["Eval Runner"]
    end

    subgraph GRAPH["LangGraph StateGraph"]
        START((START)) --> ROUTE["route<br/>规则路由 tool / rag"]
        ROUTE --> RETRIEVE["retrieve<br/>混合检索 + Rerank"]
        RETRIEVE --> AGENTN["agent<br/>LLM 决策 / Tool Calling"]
        AGENTN -->|"pending tool_calls 非危险"| TOOLS["tools<br/>执行工具"]
        AGENTN -->|"含 clear_dtc"| CONFIRM["confirm<br/>interrupt() 挂起等待人工确认"]
        TOOLS --> AGENTN
        CONFIRM -->|"resume(approved=true)"| TOOLS
        CONFIRM -->|"resume(approved=false)"| END1((END))
        AGENTN -->|"final answer / 已达步数上限"| END1
    end

    subgraph RAGPIPE["RAG 流水线 (app/rag)"]
        CHUNK["章节感知切片<br/>Markdown → 102 chunks"]
        EMB["Embedding<br/>BGE-small-zh / hash 降级"]
        STORE["向量库<br/>Chroma / SQLite 余弦回退"]
        BM25["BM25 检索"]
        RRF["RRF 融合 k=60"]
        RERANK["Rerank<br/>BGE-reranker / 词法 IDF 回退"]
    end

    subgraph MCP["MCP Server (app/mcp/server.py, FastMCP)"]
        T1["lookup_dtc"]
        T2["read_dtc"]
        T3["clear_dtc (需确认)"]
        T4["read_data_stream"]
    end

    subgraph LLM["LLM Provider (app/providers/llm.py)"]
        DS["DeepSeek / OpenAI 兼容"]
        MOCK["MockLLM 离线确定性"]
    end

    UI --> SSE --> API
    API --> AGENT
    API --> EVAL
    AGENT --> ROUTE
    AGENT --> RAG
    AGENT --> MCPC
    MCPC -->|"Streamable HTTP 127.0.0.1:8765/mcp<br/>失败自动降级 in-process"| MCP
    RAG --> CHUNK --> EMB --> STORE
    RAG --> BM25
    STORE --> RRF
    BM25 --> RRF --> RERANK
    AGENT --> LLM
    EVAL --> RAG
```

## LangGraph 状态机

- `AgentState`（`app/agent/state.py`）：`messages` 使用自定义 reducer 合并历史（跨轮持久化），`route` / `context` / `pending_tool_calls` / `tool_results` / `trace` 为覆盖式字段。
- 条件边函数 `_edge_after_agent`：`error → END`；`tools_executed → END`；无 `pending_tool_calls → END`；命中 `CONFIRM_TOOLS`（`clear_dtc`）→ `confirm`；否则 → `tools`。节点映射为 `{"tools": "tools", "confirm": "confirm", "end": END}`。
- `confirm` 节点调用 `interrupt({"type": "confirm", "prompt": ..., "tool_calls": [...]})` 挂起；恢复时通过 `Command(resume={"approved": bool})` 继续到 `tools` 或在 state 中写入取消文案后结束。
- Checkpointer：`MemorySaver`，按 `thread_id = session_id` 隔离多轮会话，`GET /api/agent/state/{session_id}` 可观测挂起节点与 trace。

> 实现要点：`pending_tool_calls` 不能使用累加 reducer（否则清空后条件边仍看到旧值导致无限循环），因此设计为覆盖式字段；每轮由 `round_id` 标记本轮消息，模型上下文仅保留本轮的 tool 消息。

## RAG 流水线

1. **切片**：`app/rag/chunking.py` 按 Markdown 标题章节感知切分，`chunk_size=420`、`overlap=60`。
2. **Embedding**：`BAAI/bge-small-zh-v1.5`（sentence-transformers，带 query 指令前缀）；不可用时降级 `hash-ngram`（512 维）。
3. **向量库**：`chromadb.PersistentClient`（cosine）；不可用时降级 SQLite 余弦暴力检索，再降级内存索引。
4. **混合检索**：BM25（中文 bigram + 英文词）+ 向量检索各自取候选池（≥20），RRF（k=60）融合。
5. **Rerank**：`BAAI/bge-reranker-base` CrossEncoder 对 RRF 召回池精排；不可用时降级 `LexicalReranker`（IDF 加权 bigram 覆盖 + 片段匹配）。

## MCP 工具

| 工具 | 作用 | 是否需确认 |
| --- | --- | --- |
| `lookup_dtc(code)` | 查询故障码含义与常见原因 | 否 |
| `read_dtc()` | 读取当前故障码列表（模拟 OBD） | 否 |
| `clear_dtc()` | 清除故障码（危险操作） | **是（interrupt/resume）** |
| `read_data_stream(items)` | 读取数据流（转速/水温/长期燃油修正等） | 否 |

传输：`streamable-http`（默认 `127.0.0.1:8765/mcp`），也支持 `--stdio`。客户端启动时先做 TCP 探测并带超时，MCP Server 未启动时自动降级为进程内直接调用同一组函数，保证单进程也能跑通。

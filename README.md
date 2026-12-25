# agent-lab · 可评测的汽车诊断 Agent

> Python/FastAPI + RAG + LangGraph + MCP + Vue3
>
> 围绕汽车诊断场景构建的**可评测、可复用、可工具调用**的 Agent 实验项目：把「诊断 AI 助手」升级为具备检索增强、工具调用、人工确认（interrupt/resume）与评测闭环的 Agent 应用。

## 功能一览

- **RAG 检索管线**：Markdown 章节感知切片 → Embedding → 向量库 → 混合检索（BM25 + 向量，RRF 融合）→ Rerank；30 条评测集与四组对照实验（含切片粒度消融）
- **LangGraph Agent**：State / Node / Edge、条件路由、Tool Calling、`interrupt()` / `Command(resume=...)` 人工确认、Checkpointer 多轮会话
- **MCP Server**：将诊断指令封装为标准 MCP 工具（`lookup_dtc` / `read_dtc` / `clear_dtc` / `read_data_stream`），支持 Streamable HTTP 与 stdio
- **Vue3 流式前端**：SSE 流式输出，展示检索 trace、引用来源、工具调用轨迹、清码确认卡片、在线评测报告

## 真实模型配置（DeepSeek，OpenAI 兼容）

默认走 `backend/.env`（已在本地配置真实 DeepSeek key，**该文件被 `.gitignore` 忽略、不会入库**）：

```ini
LLM_PROVIDER=deepseek
LLM_API_KEY=sk-xxxxxxxx
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
LLM_TEMPERATURE=0.1
```

- 任何 OpenAI 兼容服务都可用：改 `LLM_BASE_URL` / `LLM_MODEL` 即可（如 OpenAI、Moonshot、通义等）。
- 未设置 `LLM_API_KEY` 时自动降级为离线 MockLLM（`GET /api/health` 会显示 `llm_provider: mock`）。
- 当前环境 `sentence-transformers` / `chromadb` 装不上（Python 3.13 无 scipy wheel），故 `.env` 里 `EMBEDDING_BACKEND=hash`：LLM 用真实 DeepSeek、RAG 走向量回退，两者独立降级互不影响。

## 快速开始（离线可跑）

> 项目所有外部依赖均有降级：未配置 LLM Key 时用离线 MockLLM；`sentence-transformers` / `chromadb` 不可用时自动降级为 hash embedding + SQLite 余弦检索 + 词法 Rerank。**零外部依赖即可完整演示。**

```bash
# 1) 后端
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # 网络受限时可见下方"依赖说明"
cp .env.example .env                   # 可选：填 LLM_API_KEY 使用真实大模型
uvicorn app.main:app --port 8000

# 2) （可选）独立启动 MCP Server，Agent 会自动通过 Streamable HTTP 连接
python -m app.mcp.server               # 监听 127.0.0.1:8765/mcp

# 3) 前端
cd ../frontend
npm install
npm run dev                            # http://localhost:5173（代理 /api → 127.0.0.1:8000）
```

### 依赖说明

- `chromadb`、`sentence-transformers` 为可选重依赖。若安装失败（例如 Python 3.13 下 `scipy` 无可用 wheel），系统会自动降级，不影响启动与演示。
- 接入真实 BGE 模型：`EMBEDDING_BACKEND=sentence_transformers`，`RERANK_ENABLED=true`，首次运行会下载 `BAAI/bge-small-zh-v1.5` 与 `BAAI/bge-reranker-base`。
- 接入真实 LLM：在 `backend/.env` 设置 `LLM_API_KEY`（默认 DeepSeek，OpenAI 兼容）。

## 架构

```mermaid
flowchart LR
    UI["Vue3 前端<br/>SSE 流式"] --> API["FastAPI"]
    API --> LG["LangGraph Agent"]
    LG --> RAG["RAG<br/>切片→Embed→检索→RRF→Rerank"]
    LG --> MCPC["MCP Client"] --> MCPS["MCP Server<br/>lookup_dtc/read_dtc/<br/>clear_dtc/read_data_stream"]
    LG --> LLM["LLM Provider<br/>DeepSeek / Mock"]
    API --> EVAL["Eval Runner<br/>30 条评测集"]
```

```mermaid
stateDiagram-v2
    [*] --> route
    route --> retrieve
    retrieve --> agent
    agent --> tools: 普通工具调用
    agent --> confirm: clear_dtc 需确认
    tools --> agent
    confirm --> tools: resume(approved=true)
    confirm --> [*]: resume(approved=false)
    agent --> [*]: 最终回答 / 步数上限
```

详细设计见 [`docs/architecture.md`](docs/architecture.md)。

## RAG 评测（eval/report.md）

30 条问题评测集（`backend/app/eval/eval_set.json`），覆盖故障码 / 诊断流程 / 传感器 / 数据流 / 安全 / 排放 / 点火 / 变速箱 / 综合案例。指标：Recall@K、Hit@1、MRR@K、KeywordCover、Latency。

```bash
cd backend
EMBEDDING_BACKEND=hash python -m app.eval.runner     # 离线降级模式
python -m app.eval.runner                            # BGE 模型模式（需安装依赖）
# 或 POST /api/eval/run，前端可在线运行并展示
```

最近一次离线降级模式结果（完整报告见 [`backend/eval/report.md`](backend/eval/report.md)）：

| 策略 | Recall@3 | Hit@1 | MRR@3 | KeywordCover | 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 基线 | 100.0% | 90.0% | 0.950 | 97.8% | 0.4 ms |
| 向量检索基线 | 86.7% | 76.7% | 0.817 | 88.7% | 0.4 ms |
| 混合检索 (BM25 + Vector + RRF) | 96.7% | 76.7% | 0.856 | 94.5% | 0.8 ms |
| **混合检索 + Rerank** | **100.0%** | **96.7%** | **0.983** | **96.8%** | 2.0 ms |

> 说明：离线模式下 Embedding 为 hash-ngram（无语义能力），向量基线偏低属预期；Rerank 在 RRF 召回池上精排后 Hit@1 从 76.7% → 96.7%。安装 `sentence-transformers` 后重跑可得 BGE 真实模型结果。报告包含切片粒度消融（320 / 420 / 600）与逐题明细。

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 服务状态、embedder、MCP 模式 |
| GET | `/api/rag/stats` | 切片数、来源文档 |
| POST | `/api/rag/retrieve` | 检索调试（mode: vector / bm25 / hybrid，use_rerank） |
| POST | `/api/agent/chat` | 对话（非流式） |
| POST | `/api/agent/stream` | 对话（SSE：trace / sources / tool_call / tool_result / token / confirm / done） |
| POST | `/api/agent/confirm` | interrupt 挂起后恢复（approved: true/false） |
| GET | `/api/agent/state/{session_id}` | 会话状态（next、trace） |
| POST | `/api/eval/run` | 在线运行评测 |
| GET | `/api/eval/questions` | 评测问题列表 |

## 项目结构

```
agent-lab/
├── backend/
│   ├── app/
│   │   ├── api/routes.py        # FastAPI 路由
│   │   ├── agent/               # LangGraph StateGraph / State
│   │   ├── rag/                 # chunking / embeddings / store / rrf / reranker / pipeline
│   │   ├── mcp/                 # FastMCP Server + MCP Client（带降级）
│   │   ├── providers/llm.py     # OpenAI 兼容 + MockLLM
│   │   ├── tools/diagnostics.py # 诊断工具实现与 OpenAI Tool Schema
│   │   ├── eval/                # 30 条评测集 + 评测 Runner
│   │   ├── storage/sqlite_store.py
│   │   └── data/kb/*.md         # 20 篇汽车诊断知识库
│   └── eval/report.md           # 自动生成的评测报告
├── frontend/                    # Vue3 + Vite 流式前端
├── docs/architecture.md         # 架构与状态机设计
└── README.md
```

## 演示

![demo](docs/demo.gif)

> 录屏素材由 Playwright 驱动真实界面自动生成（`docs/demo.gif`），完整分镜与旁白提纲见 [`docs/demo-script.md`](docs/demo-script.md)。

### 演示脚本（录屏提纲）

1. 打开前端，侧边栏显示服务状态（embedder、MCP 模式、切片数）。
2. 提问「P0171 是什么故障，常见原因有哪些？」→ 观察流式输出的 **trace（route → retrieve → agent）**、**引用来源** 与工具调用 `lookup_dtc` 的结果。
3. 提问「读取当前故障码」→ 展示 `read_dtc` 工具调用轨迹与结果。
4. 提问「帮我清除故障码」→ 界面弹出 **确认卡片**（interrupt 挂起）→ 先点「拒绝」展示不执行；再发一次点「同意」→ 恢复执行 `clear_dtc` 并输出结果（resume）。
5. 同一会话追问「刚才清除的是哪些码？」→ 展示 Checkpointer 多轮上下文。
6. 点击「运行评测」→ 弹出四组策略对照表与最优结论，对应 `backend/eval/report.md`。

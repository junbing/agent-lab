# 演示脚本（录屏 / 视频分镜）

> `docs/demo.gif` 是按本脚本用 Playwright 驱动真实界面自动录制的。若录制带旁白的视频，可直接照此分镜讲。

## 开场（10s）

- 画面：`frontend` 首页，侧边栏「系统状态」显示 LLM / Embedding / 切片数 / Rerank / MCP。
- 旁白：这是一个可评测的汽车诊断 Agent，后端 FastAPI，RAG 混合检索 + Rerank，LangGraph 做状态机与人工确认，工具通过 MCP Server 暴露，前端 Vue3 流式展示。

## 场景 1：RAG + 工具路由（20s）

- 输入：`P0171 是什么故障，常见原因有哪些？`
- 看点：
  - 气泡内 `trace` 依次出现 `route → tool`、`retrieve 命中 N 条`、`tool_call → lookup_dtc`、`tool_result ← lookup_dtc`。
  - 折叠的「引用来源」列出命中的知识库片段（`dtc_codes.md` 等）。
  - 回答给出故障含义、常见原因与诊断步骤。
- 旁白：问题里带故障码时路由到工具，`lookup_dtc` 通过 MCP 执行；同时 RAG 混合检索（BM25 + 向量 RRF 融合 + Rerank）给出知识库依据。

## 场景 2：破坏性操作 interrupt / resume（25s）

- 输入：`帮我清除故障码`
- 看点：
  - 气泡出现确认卡片「⚠️ 需要确认（LangGraph interrupt）」，按钮「确认执行 / 取消」。
  - 点「取消」→ trace 显示「用户已取消 ✕」，不执行清码。
- 再次输入：`清除故障码` → 点「确认执行」→ trace 显示「用户已确认 ✓」并继续执行 `clear_dtc`，返回清除结果。
- 旁白：`clear_dtc` 被列入 CONFIRM_TOOLS，agent 节点把状态交给 `confirm` 节点调用 `interrupt()` 挂起，前端通过 `/api/agent/confirm` 带 `Command(resume={"approved": ...})` 恢复执行；Checkpointer 按 session 保存挂起现场。

## 场景 3：多轮上下文（10s）

- 输入：`读取当前数据流`
- 看点：`read_data_stream` 工具返回转速、水温、长期燃油修正等；同一会话历史保留（Checkpointer `thread_id=session_id`）。
- 旁白：每轮对话都会把历史 user/assistant 消息带入，但只把本轮 tool 消息放进模型上下文，避免上一轮工具结果污染。

## 场景 4：在线评测（25s）

- 点击侧边栏「▶ 运行 RAG 评测（30 题）」。
- 看点：
  - modal 展示四组策略对照表（BM25 基线 / 向量基线 / 混合+RRF / 混合+Rerank）与切片粒度消融表。
  - 对应离线报告 `backend/eval/report.md` 的数值：混合+Rerank 在 Recall@3=100%，Hit@1=96.7%。
- 旁白：评测集 30 条问题覆盖故障码、流程、传感器、数据流、安全、排放、点火、变速箱、综合案例；指标 Recall@K / Hit@1 / MRR / KeywordCover / Latency；并做切片粒度 320/420/600 消融。

## 收尾（5s）

- 旁白：整体链路是「切片→Embedding→向量库→混合检索→RRF→Rerank」的 RAG 管线，叠加 LangGraph 状态机与 MCP 工具；所有重依赖都有离线降级，保证随时可以本地跑通。

## 录制命令参考

```bash
# 1) 后端（离线模式）
cd backend && EMBEDDING_BACKEND=hash uvicorn app.main:app --port 8000
# 2) 前端
cd frontend && npm run dev   # 或 npm run build && npx vite preview --port 4173
# 3) 若需重新自动录制（本机 Chrome + playwright-core）
#    见 /tmp/agent-lab-record/record.mjs 思路：打开 4173，依次发送脚本中的问题并截帧
```

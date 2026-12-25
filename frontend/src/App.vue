<template>
  <div class="app-shell">
    <!-- ================= Sidebar ================= -->
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-logo">🚗</div>
        <div>
          <h1>AutoDiag Agent Lab</h1>
          <p>可评测的汽车诊断 Agent</p>
        </div>
      </div>

      <div class="side-block">
        <h3>系统状态</h3>
        <div class="status-row"><span>服务</span><span class="pill ok"><i class="dot"></i>在线</span></div>
        <div class="status-row"><span>LLM</span><span class="status-val">{{ status.llm_model || '…' }}</span></div>
        <div class="status-row"><span>Embedding</span><span class="status-val">{{ status.embedding || '…' }}</span></div>
        <div class="status-row"><span>切片数</span><span class="status-val">{{ status.chunks ?? '…' }}</span></div>
        <div class="status-row"><span>Rerank</span><span class="status-val">{{ status.rerank_enabled ? '已启用' : '关闭' }}</span></div>
        <div class="status-row"><span>MCP</span><span class="status-val">{{ status.mcp_mode || '…' }}</span></div>
      </div>

      <div class="side-block">
        <h3>快捷问题</h3>
        <div class="sample-list">
          <button v-for="s in samples" :key="s" class="sample-btn" @click="send(s)" :disabled="busy">{{ s }}</button>
        </div>
      </div>

      <div class="side-block">
        <h3>检索策略</h3>
        <div class="mode-switch">
          <button v-for="m in modes" :key="m.value" :class="{ active: mode === m.value }" @click="mode = m.value">{{ m.label }}</button>
        </div>
      </div>

      <div class="side-block">
        <h3>实验</h3>
        <button class="btn" style="width:100%" @click="openEval" :disabled="evalBusy">▶ 运行 RAG 评测（30 题）</button>
      </div>
    </aside>

    <!-- ================= Main ================= -->
    <main class="main-col">
      <div class="topbar">
        <div class="title">
          <span>诊断对话</span>
          <span class="pill" :class="status.use_mock ? 'warn' : 'ok'">
            <i class="dot"></i>{{ status.use_mock ? '离线 Mock 模式' : 'LLM 在线' }}
          </span>
        </div>
        <div style="display:flex;align-items:center;gap:10px">
          <span class="sub">session: {{ sessionId }}</span>
          <button class="icon-btn" @click="resetChat">＋ 新会话</button>
        </div>
      </div>

      <div class="chat-scroll" ref="scrollEl">
        <div class="chat-inner">
          <div v-if="!messages.length" class="welcome">
            <h2>把汽车诊断 AI 助手升级为 Agent</h2>
            <p>RAG（切片→Embedding→Chroma→混合检索/RRF/Rerank）· LangGraph（State/Node/Edge、Tool Calling、interrupt/resume、Checkpointer）· MCP 工具</p>
            <div class="chips">
              <button class="chip" v-for="c in samples.slice(0, 4)" :key="c" @click="send(c)">{{ c }}</button>
            </div>
          </div>

          <div v-for="(m, i) in messages" :key="i" class="msg" :class="m.role">
            <div class="avatar">{{ m.role === 'user' ? '🧑' : '🚗' }}</div>
            <div class="bubble">
              <!-- 工具调用 / 检索轨迹 -->
              <div v-if="m.role === 'bot' && m.trace?.length" class="trace">
                <div class="trace-item" v-for="(t, j) in m.trace" :key="j">
                  <span class="tag">trace</span>
                  <span v-if="t.node === 'route'">route → <b>{{ t.route }}</b></span>
                  <span v-else-if="t.node === 'retrieve'"><b>retrieve</b> 命中 {{ t.hits ?? 0 }} 条</span>
                  <span v-else-if="t.tool_calls?.length" class="tool-call">tool_call → {{ t.tool_calls.map(c => c.name).join(', ') }}</span>
                  <span v-else-if="t.executed?.length" class="tool-ok">tool_result ← {{ t.executed.join(', ') }}</span>
                  <span v-else-if="t.node === 'confirm'">{{ t.approved ? '用户已确认 ✓' : '用户已取消 ✕' }}</span>
                  <span v-else-if="t.node === 'agent'">agent 生成回答</span>
                </div>
              </div>

              <!-- 正文 -->
              <div v-if="m.role === 'user'" style="white-space:pre-wrap">{{ m.content }}</div>
              <div v-else v-html="renderMarkdown(m.content)" :class="['md', { 'streaming-cursor': m.streaming }]"></div>

              <!-- 确认卡片（interrupt） -->
              <div v-if="m.confirm" class="confirm-card">
                <div class="head">⚠️ 需要确认（LangGraph interrupt）</div>
                <p>{{ m.confirm.prompt }}</p>
                <div class="confirm-actions">
                  <button class="btn approve" :disabled="!!m.confirm.decided" @click="decide(m, true)">确认执行</button>
                  <button class="btn reject" :disabled="!!m.confirm.decided" @click="decide(m, false)">取消</button>
                  <span v-if="m.confirm.decided" class="sub" style="align-self:center">{{ m.confirm.decided === 'ok' ? '已处理' : '已取消' }}</span>
                </div>
              </div>

              <!-- 检索来源 -->
              <div v-if="m.role === 'bot' && m.sources?.length" class="sources">
                <div class="sources-title">🔎 检索来源（{{ m.sources.length }}）· 混合检索 + RRF{{ status.rerank_enabled ? ' + Rerank' : '' }}</div>
                <div class="source-list">
                  <details v-for="(s, j) in m.sources" :key="j" class="source-card">
                    <summary>
                      <span class="idx">[{{ j + 1 }}]</span>
                      <span>{{ s.title || s.source }}</span>
                      <span class="file">{{ s.source }} · {{ fmtScore(s.score) }}</span>
                    </summary>
                    <div class="snippet">{{ s.text }}</div>
                  </details>
                </div>
              </div>
            </div>
          </div>

          <div v-if="busy && !streamingMsg" class="msg bot">
            <div class="avatar">🚗</div>
            <div class="bubble"><span class="loading-dots">正在检索与推理</span></div>
          </div>
        </div>
      </div>

      <div class="composer-wrap">
        <div class="composer">
          <textarea
            ref="inputEl"
            v-model="draft"
            rows="1"
            placeholder="输入故障码或问题，例如：P0171 怠速抖动、油耗升高怎么排查？"
            @keydown.enter.exact.prevent="send()"
            @input="autoResize"
            :disabled="busy"
          ></textarea>
          <button class="send-btn" @click="send()" :disabled="busy || !draft.trim()">➤</button>
        </div>
        <div class="composer-hint">Enter 发送 · Shift+Enter 换行 · 工具调用会经过 MCP Server · 清码等破坏性操作会先 interrupt 请求确认</div>
      </div>
    </main>

    <!-- ================= Eval Modal ================= -->
    <div v-if="evalOpen" class="modal-mask" @click.self="evalOpen = false">
      <div class="modal">
        <h2>RAG 检索评测 · 30 题对照实验</h2>
        <div class="note">评测集：30 条问题（故障码/流程/传感器/数据流/安全/排放/点火/变速箱/综合案例）· 指标：Recall@3 / Hit@1 / MRR / KeywordCover</div>
        <div v-if="evalBusy" class="note loading-dots">评测运行中（会重建索引，约数秒）</div>
        <table v-if="evalResult" class="eval-table">
          <thead>
            <tr><th>策略</th><th>Recall@3</th><th>Hit@1</th><th>MRR</th><th>KeywordCover</th><th>耗时 ms</th></tr>
          </thead>
          <tbody>
            <tr v-for="v in evalResult.variants" :key="v.name">
              <td>{{ v.name }}<span v-if="v.name.endsWith('Rerank') && !v.rerank_active" class="sub">（已关闭）</span></td>
              <td class="num">{{ pct(v.avg_recall) }}</td>
              <td class="num">{{ pct(v.avg_hit_at_1) }}</td>
              <td class="num">{{ v.avg_mrr.toFixed(3) }}</td>
              <td class="num">{{ pct(v.avg_keyword_coverage) }}</td>
              <td class="num">{{ v.avg_latency_ms.toFixed(1) }}</td>
            </tr>
          </tbody>
        </table>
        <div v-if="evalResult?.ablation?.length">
          <div class="note" style="margin-bottom:6px">切片粒度消融（hybrid + rerank）</div>
          <table class="eval-table">
            <thead><tr><th>chunk_size</th><th>overlap</th><th>Recall@3</th><th>Hit@1</th><th>MRR</th></tr></thead>
            <tbody>
              <tr v-for="a in evalResult.ablation" :key="a.chunk_size">
                <td class="num">{{ a.chunk_size }}</td>
                <td class="num">{{ a.overlap }}</td>
                <td class="num">{{ pct(a.recall) }}</td>
                <td class="num">{{ pct(a.hit_at_1) }}</td>
                <td class="num">{{ a.mrr.toFixed(3) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div v-if="evalError" class="note" style="color: var(--red)">{{ evalError }}</div>
        <div class="eval-close"><button class="btn" @click="evalOpen = false">关闭</button></div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, nextTick, onMounted, reactive, ref } from 'vue'
import { marked } from 'marked'
import { confirm as apiConfirm, health, runEval, streamChat } from './api.js'

const status = reactive({ llm_model: '', embedding: '', chunks: null, rerank_enabled: false, mcp_mode: '', use_mock: false })
const messages = ref([])
const draft = ref('')
const busy = ref(false)
const streamingMsg = ref(null)
const sessionId = ref(randomId())
const scrollEl = ref(null)
const inputEl = ref(null)
const mode = ref('hybrid')

const modes = [
  { value: 'hybrid', label: 'hybrid' },
  { value: 'vector', label: 'vector' },
  { value: 'bm25', label: 'bm25' },
]

const samples = [
  'P0171 故障码是什么意思？怎么排查？',
  'P0300 随机失火的常见原因和排查步骤',
  '案例：P0171 + P0300 + P0304 怠速抖动油耗高，如何一步步定位？',
  '帮我读取故障码',
  '读一下数据流',
  '清除故障码',
]

const evalOpen = ref(false)
const evalBusy = ref(false)
const evalResult = ref(null)
const evalError = ref('')

function randomId() {
  return Math.random().toString(36).slice(2, 10)
}

function renderMarkdown(text) {
  try {
    return marked.parse(text || '', { breaks: true, gfm: true })
  } catch {
    return (text || '').replace(/\n/g, '<br/>')
  }
}

function pct(x) {
  return `${(x * 100).toFixed(1)}%`
}

function fmtScore(x) {
  if (x == null) return ''
  return Number(x).toFixed(3)
}

async function scrollToBottom() {
  await nextTick()
  if (scrollEl.value) scrollEl.value.scrollTop = scrollEl.value.scrollHeight
}

function autoResize() {
  const el = inputEl.value
  if (!el) return
  el.style.height = 'auto'
  el.style.height = Math.min(el.scrollHeight, 140) + 'px'
}

function pushMessage(role, content) {
  const m = reactive({ role, content, streaming: false, trace: [], sources: [], confirm: null })
  messages.value.push(m)
  scrollToBottom()
  return m
}

async function send(preset) {
  const text = (preset ?? draft.value).trim()
  if (!text || busy.value) return
  draft.value = ''
  autoResize()
  pushMessage('user', text)
  busy.value = true
  const bot = pushMessage('bot', '')
  bot.streaming = true
  streamingMsg.value = bot

  let finalAnswer = ''
  try {
    await streamChat(text, sessionId.value, {
      onEvent(ev) {
        if (ev.type === 'trace') {
          bot.trace.push({ node: ev.node, route: ev.route, hits: ev.hits })
        } else if (ev.type === 'sources') {
          bot.sources = ev.sources || []
        } else if (ev.type === 'tool_call') {
          bot.trace.push({ tool_calls: [{ name: ev.name, arguments: ev.arguments }] })
        } else if (ev.type === 'tool_result') {
          bot.trace.push({ executed: ev.executed })
        } else if (ev.type === 'token') {
          bot.content += ev.content
          scrollToBottom()
        } else if (ev.type === 'confirm') {
          bot.confirm = { prompt: ev.prompt, pending: ev.pending_tool_calls, decided: null }
        } else if (ev.type === 'done') {
          finalAnswer = ev.answer || bot.content
          if (finalAnswer && !bot.content) bot.content = finalAnswer
        } else if (ev.type === 'error') {
          bot.content += `\n\n> ⚠️ ${ev.message}`
        }
        scrollToBottom()
      },
    })
  } catch (e) {
    bot.content += `\n\n> ⚠️ 流式连接失败：${e.message}`
  } finally {
    bot.streaming = false
    streamingMsg.value = null
    busy.value = false
    scrollToBottom()
  }
}

async function decide(msg, approved) {
  if (!msg.confirm || msg.confirm.decided) return
  msg.confirm.decided = approved ? 'ok' : 'no'
  busy.value = true
  const bot = pushMessage('bot', '')
  bot.streaming = true
  try {
    const res = await apiConfirm(sessionId.value, approved)
    bot.trace.push({ node: 'confirm', approved })
    for (const t of res.trace || []) {
      if (t.node === 'tools') bot.trace.push({ executed: t.executed })
    }
    bot.sources = res.source || []
    bot.content = res.answer || (res.awaiting_confirm ? '（仍需确认）' : '')
    if (res.awaiting_confirm) {
      bot.confirm = { prompt: res.confirm_prompt, pending: res.pending_tool_calls, decided: null }
    }
  } catch (e) {
    bot.content = `确认失败：${e.message}`
  } finally {
    bot.streaming = false
    busy.value = false
    scrollToBottom()
  }
}

function resetChat() {
  messages.value = []
  sessionId.value = randomId()
  draft.value = ''
}

async function openEval() {
  evalOpen.value = true
  evalBusy.value = true
  evalError.value = ''
  evalResult.value = null
  try {
    evalResult.value = await runEval()
    await loadHealth()
  } catch (e) {
    evalError.value = `评测失败：${e.message}（请确认后端已启动）`
  } finally {
    evalBusy.value = false
  }
}

async function loadHealth() {
  try {
    const h = await health()
    Object.assign(status, h, { use_mock: h.llm_provider === 'mock' })
  } catch {
    // ignore
  }
}

onMounted(async () => {
  await loadHealth()
  inputEl.value?.focus()
})
</script>

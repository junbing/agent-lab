// API 客户端：封装流式对话（SSE）、确认恢复、健康检查、评测
export const API_BASE = import.meta.env.VITE_API_BASE || '/api'

export async function health() {
  const r = await fetch(`${API_BASE}/health`)
  if (!r.ok) throw new Error('health failed')
  return r.json()
}

export async function chat(message, sessionId, route) {
  const r = await fetch(`${API_BASE}/agent/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, session_id: sessionId, route: route || null }),
  })
  if (!r.ok) throw new Error('chat failed')
  return r.json()
}

export async function confirm(sessionId, approved) {
  const r = await fetch(`${API_BASE}/agent/confirm`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId, approved }),
  })
  if (!r.ok) throw new Error('confirm failed')
  return r.json()
}

export async function runEval() {
  const r = await fetch(`${API_BASE}/eval/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ top_k: 3 }),
  })
  if (!r.ok) throw new Error('eval failed')
  return r.json()
}

/**
 * 流式对话：POST /api/agent/stream (SSE)
 * 通过 fetch + ReadableStream 读取 `data: {...}\n\n` 事件
 */
export async function streamChat(message, sessionId, handlers, route) {
  const resp = await fetch(`${API_BASE}/agent/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify({ message, session_id: sessionId, route: route || null }),
  })
  if (!resp.ok || !resp.body) throw new Error(`stream failed: ${resp.status}`)
  const reader = resp.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''
  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const parts = buffer.split('\n\n')
      buffer = parts.pop() || ''
      for (const part of parts) {
        const line = part.trim()
        if (!line.startsWith('data:')) continue
        const payload = line.slice(5).trim()
        if (!payload) continue
        try {
          const ev = JSON.parse(payload)
          handlers.onEvent?.(ev)
        } catch (e) {
          // ignore malformed chunk
        }
      }
    }
  } finally {
    reader.releaseLock?.()
  }
}

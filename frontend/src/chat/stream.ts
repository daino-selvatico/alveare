// Risposta in streaming di /v1/chat/completions: testo, ragionamento ed errori, qualunque engine risponda.
export interface Piece { text?: string; thinking?: string; tps?: number }

export class StreamError extends Error {}

export async function* readStream(body: ReadableStream<Uint8Array>): AsyncGenerator<Piece> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    for (;;) {
      const { done, value } = await reader.read()
      buffer += done ? decoder.decode() + '\n' : decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop() ?? ''
      for (const line of lines) {
        const data = line.trim().replace(/^data:\s*/, '')
        if (!line.trim().startsWith('data:') || !data) continue
        if (data === '[DONE]') return
        let msg
        try { msg = JSON.parse(data) } catch { continue }
        if (msg.error) throw new StreamError(msg.error.message ?? String(msg.error))
        const delta = msg.choices?.[0]?.delta
        const tps = msg.timings?.predicted_per_second
        if (delta?.content || delta?.reasoning_content || tps) yield { text: delta?.content || undefined, thinking: delta?.reasoning_content || undefined, tps }
      }
      if (done) return
    }
  } finally { reader.cancel().catch(() => {}) }
}

const THOUGHT = [
  /(?:<\|channel\|?>thought\n?|<channel>thought\n?)([\s\S]*?)(?:<channel\|?>|<\|channel\|?>text\n?|<channel>text\n?|$)/i,
  /<(?:thought|thinking|think)>([\s\S]*?)(?:<\/(?:thought|thinking|think)>|$)/i,
  /^(?:Thinking Process|Pensiero):\n([\s\S]*?)(?:\n\n(?:Response|Risposta):\n|$)/i,
]

/** Separa il ragionamento che alcuni modelli scrivono dentro la risposta. */
export function splitThinking(content: string): { thinking: string; text: string } {
  for (const re of THOUGHT) {
    const m = content.match(re)
    if (m) return { thinking: m[1]!.replace(/^(?:\s*<?\|?(?:channel)?\|?>?\s*thought\n)+/i, '').trim(), text: content.replace(re, '').replace(/^(?:<\|channel\|?>text\n?|<channel>text\n?)/i, '').trim() }
  }
  return { thinking: '', text: content }
}

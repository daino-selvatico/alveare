// Conversazioni e generazione in corso. Vive fuori dai componenti: cambiare vista non interrompe la risposta.
import { useSyncExternalStore } from 'react'
import { apiBase, getToken } from '../api/client'
import * as storage from '../utils/chatStorage.js'
import { readStream } from './stream'
import type { Attachment, Conversation, Message, Settings } from './types'

const db = storage as unknown as {
  DEFAULT_SETTINGS: Settings
  getGlobalSettings: () => Settings
  saveGlobalSettings: (s: Settings) => void
  getConversations: () => Conversation[]
  saveConversation: (c: Conversation) => void
  createConversation: (title: string, messages: Message[], prompt: string | null, settings: Settings) => Conversation
  deleteConversation: (id: string) => void
  renameConversation: (id: string, title: string) => void
  clearAllConversations: () => void
  getActiveConversationId: () => string | null
  setActiveConversationId: (id: string | null) => void
  generateTitleFromMessage: (text: string) => string
  validateConversationsJson: (data: unknown) => { valid: boolean; conversations?: Conversation[] }
  importAndMergeConversations: (c: Conversation[]) => Conversation[]
  exportConversationsToFile: (c?: Conversation) => void
}

/** A chi si parla: il modello di conversazione o l'operaio. */
export type Target = 'llm' | 'operaio'

export interface ChatState { list: Conversation[]; activeId: string | null; busyId: string | null }

const initial = db.getConversations()
let state: ChatState = { list: initial, busyId: null, activeId: initial.find((c) => c.id === db.getActiveConversationId())?.id ?? initial[0]?.id ?? null }
let abort: AbortController | null = null
const listeners = new Set<() => void>()

function set(patch: Partial<ChatState>) {
  state = { ...state, ...patch }
  listeners.forEach((fn) => fn())
}

export function useChat(): ChatState {
  return useSyncExternalStore((fn) => { listeners.add(fn); return () => listeners.delete(fn) }, () => state)
}

export const getChat = (): ChatState => state
export const find = (id: string | null): Conversation | undefined => state.list.find((c) => c.id === id)
export const globalSettings = (): Settings => db.getGlobalSettings()
export const factorySettings: Settings = db.DEFAULT_SETTINGS
export const saveAsDefault = (s: Settings): void => db.saveGlobalSettings(s)
export const exportChats = (c?: Conversation): void => db.exportConversationsToFile(c)

/** Aggiorna in memoria; con `save` anche nel browser. */
function put(id: string, change: (c: Conversation) => Conversation, save = true) {
  const old = find(id)
  if (!old) return
  const next = change(old)
  set({ list: state.list.map((c) => (c.id === id ? next : c)) })
  if (save) db.saveConversation(next)
}

export function open(id: string | null): void {
  db.setActiveConversationId(id)
  set({ activeId: id })
}

export function remove(id: string): void {
  if (state.busyId === id) stop()
  db.deleteConversation(id)
  const list = state.list.filter((c) => c.id !== id)
  set({ list })
  if (state.activeId === id) open(list[0]?.id ?? null)
}

export function clearAll(): void {
  stop()
  db.clearAllConversations()
  set({ list: [], activeId: null })
}

export function rename(id: string, title: string): void {
  if (!title.trim()) return
  put(id, (c) => ({ ...c, title: title.trim() }))
}

export function configure(id: string, settings: Settings): void {
  put(id, (c) => ({ ...c, settings, systemPrompt: settings.systemPrompt }))
}

export function importChats(text: string): boolean {
  let data
  try { data = JSON.parse(text) } catch { return false }
  const res = db.validateConversationsJson(data)
  if (!res.valid || !res.conversations) return false
  set({ list: db.importAndMergeConversations(res.conversations) })
  if (!state.activeId) open(state.list[0]?.id ?? null)
  return true
}

const fenced = (a: Attachment) => `\n\n--- [Allegato: ${a.name}] ---\n${a.textData}\n--- [Fine ${a.name}] ---`

export function toPayload(messages: Message[], settings: Settings): unknown[] {
  const out: unknown[] = []
  if (settings.systemPrompt?.trim()) out.push({ role: 'system', content: settings.systemPrompt.trim() })
  for (const m of messages) {
    if (m.role === 'assistant' && !m.content) continue  // risposte fallite o interrotte subito
    if (m.role !== 'user' || !m.attachments?.length) { out.push({ role: m.role, content: m.content }); continue }
    const parts: unknown[] = []
    for (const a of m.attachments) {
      if (a.category === 'image' && a.url) parts.push({ type: 'image_url', image_url: { url: a.url } })
      else if (a.category === 'audio' && a.url) parts.push({ type: 'input_audio', input_audio: { data: a.url, format: 'wav' } })
    }
    if (m.displayText) parts.push({ type: 'text', text: m.displayText })
    else if (m.attachments.some((a) => a.category === 'audio')) parts.push({ type: 'text', text: 'Ascolta e trascrivi o rispondi a questo audio.' })
    for (const a of m.attachments) if (a.textData) parts.push({ type: 'text', text: fenced(a) })
    out.push({ role: 'user', content: parts.length > 0 ? parts : m.content })
  }
  return out
}

export function stop(): void {
  abort?.abort()
}

export async function send(text: string, attachments: Attachment[], target: Target, model: string): Promise<void> {
  if (state.busyId || (!text.trim() && attachments.length === 0)) return
  const shown = text.trim()
  const user: Message = {
    role: 'user', content: (shown + attachments.filter((a) => a.textData).map(fenced).join('')).trim(), displayText: shown || undefined,
    attachments: attachments.length > 0 ? attachments : undefined, timestamp: Date.now(),
  }
  let conv = find(state.activeId)
  if (!conv) {
    const settings = globalSettings()
    conv = db.createConversation(db.generateTitleFromMessage(shown || attachments[0]!.name), [], settings.systemPrompt, settings)
    set({ list: [conv, ...state.list], activeId: conv.id })
  }
  const first = conv.messages.every((m) => m.role !== 'user')
  const title = first ? db.generateTitleFromMessage(shown || attachments[0]!.name) : conv.title
  const history = [...conv.messages, user]
  put(conv.id, (c) => ({ ...c, title, messages: history }))
  await generate(conv.id, target, model)
}

/** Rifà l'ultima risposta. */
export async function retry(target: Target, model: string): Promise<void> {
  const conv = find(state.activeId)
  if (!conv || state.busyId) return
  const last = conv.messages.findLastIndex((m) => m.role === 'user')
  if (last < 0) return
  put(conv.id, (c) => ({ ...c, messages: c.messages.slice(0, last + 1) }))
  await generate(conv.id, target, model)
}

async function generate(id: string, target: Target, model: string): Promise<void> {
  const conv = find(id)
  if (!conv) return
  const { settings } = conv
  const history = conv.messages
  const at = history.length
  let reply: Message = { role: 'assistant', content: '', timestamp: Date.now() }
  const show = (save = false) => put(id, (c) => ({ ...c, messages: [...c.messages.slice(0, at), reply] }), save)
  const ctl = new AbortController()
  abort = ctl
  set({ busyId: id })
  show()
  let timer: ReturnType<typeof setTimeout> | undefined
  const soon = () => { timer ??= setTimeout(() => { timer = undefined; show() }, 50) }  // al massimo 20 ridisegni al secondo
  const saveNow = () => show(true)
  window.addEventListener('pagehide', saveNow)
  try {
    const token = getToken()
    const res = await fetch(`${apiBase}/v1/chat/completions`, {
      method: 'POST', signal: ctl.signal,
      headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}) },
      body: JSON.stringify({
        model: target === 'operaio' ? 'operaio' : model, messages: toPayload(history, settings), stream: true,
        temperature: settings.temperature, top_p: settings.topP, top_k: settings.topK, enable_thinking: settings.enableThinking,
        // l'operaio ragiona prima di rispondere: col limite pensato per i modelli piccoli si fermerebbe a metà
        max_tokens: target === 'operaio' ? Math.max(settings.maxTokens, 4096) : settings.maxTokens,
        ...(target === 'llm' ? { max_context_length: settings.maxContextLength } : {}),
      }),
    })
    if (!res.ok || !res.body) {
      const data = await res.json().catch(() => null)
      throw new Error(typeof data?.detail === 'string' ? data.detail : `HTTP ${res.status}`)
    }
    for await (const p of readStream(res.body)) {
      reply = { ...reply, content: reply.content + (p.text ?? ''), thinking: p.thinking ? (reply.thinking ?? '') + p.thinking : reply.thinking, tps: p.tps ?? reply.tps }
      soon()
    }
  } catch (e) {
    if (!ctl.signal.aborted) reply = { ...reply, error: e instanceof TypeError ? 'network' : e instanceof Error ? e.message : String(e) }
  } finally {
    clearTimeout(timer)
    window.removeEventListener('pagehide', saveNow)
    show(true)
    abort = null
    set({ busyId: null })
  }
}

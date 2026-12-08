// Una conversazione a voce su /ws/live: connessione, microfono e riproduzione. Protocollo in docs/protocols/voice.md.
import { wsUrl } from '../api/client'
import type { LiveServerMessage } from '../api/types'
import { openMic, toPcm16, type Mic } from '../audio/pcm'
import * as queueModule from '../utils/audioQueue.js'

interface Queue {
  enqueue: (c: { audioB64: string; turnId: number; sampleRate: number; format: string }) => Promise<void>
  markTurnComplete: (turnId: number) => void
  interrupt: () => void
  isSpeaking: () => boolean
  speakClientText: (text: string, turnId: number) => boolean
}
const PlaybackQueue = queueModule.AudioPlaybackQueue as unknown as new (o: { getAudioContext: () => AudioContext | null; onTurnEnd: () => void }) => Queue

/** `tap`: si tocca, si fa una domanda, il microfono si chiude. `open`: conversazione continua. */
export type LiveMode = 'tap' | 'open'
export type Phase = 'off' | 'connecting' | 'ready' | 'listening' | 'thinking' | 'speaking'
export interface LiveLine { id: number; role: 'user' | 'assistant' | 'tool'; text: string; tool?: string; status?: 'running' | 'ok' | 'error'; turn: number }
export type LiveMetrics = Extract<LiveServerMessage, { event: 'turn_complete' }>['metrics']
export interface LiveSettings {
  maxContextTurns: number; maxTokens: number; temperature: number; speed: number; voice: string; ttsMode: 'server' | 'client'
  minSilenceDuration: number; enableThinking: boolean; systemPromptPreset: string; customSystemPrompt: string
}
export interface LiveState { phase: Phase; mode: LiveMode; muted: boolean; lines: LiveLine[]; draft: string; level: number; metrics: LiveMetrics | null }

export const PROMPTS: Record<string, string> = {
  concise: 'Sei Alveare Live, assistente vocale ultra-rapido. Rispondi SEMPRE in modo brevissimo, diretto e conciso (massimo 1-2 frasi brevi, senza preamboli, senza elenchi). Parla in italiano naturale.',
  conversational: 'Sei Alveare Live, assistente amichevole e colloquiale. Rispondi in italiano in modo chiaro e naturale in 2-3 frasi, adatto a una conversazione vocale fluida.',
  technical: 'Sei Alveare, assistente AI esperto in tecnologia e programmazione. Rispondi in italiano in modo accurato, tecnico e sintetico.',
}

const NO_SPEECH_MS = 2500  // dopo aver finito di parlare, entro quanto il server conferma di aver sentito qualcosa
const NO_WORDS_MS = 30000  // …ed entro quanto la trascrive (i rumori li scarta in silenzio)
const NO_ANSWER_MS = 180000  // un modello grande può metterci minuti a leggere le istruzioni

export class LiveSession {
  state: LiveState = { phase: 'off', mode: 'tap', muted: false, lines: [], draft: '', level: 0, metrics: null }
  /** Avvisi per l'utente: chiave di traduzione (`live.…`, `mic.…`, `errors.…`) oppure testo del server. */
  onNotice: ((key: string | null, text?: string) => void) | null = null
  private listeners = new Set<() => void>()
  private ws: WebSocket | null = null
  private mic: Mic | null = null
  private ctx: AudioContext | null = null
  private queue: Queue
  private run = 0  // cambia a ogni avvio o stop: ciò che torna da prima non vale più
  private minTurn = 0
  private ids = 0
  private watchdog: ReturnType<typeof setTimeout> | undefined
  private settings: () => LiveSettings

  constructor(settings: () => LiveSettings) {
    this.settings = settings
    this.queue = new PlaybackQueue({ getAudioContext: () => this.ctx, onTurnEnd: () => this.rest() })
  }

  subscribe = (fn: () => void): (() => void) => { this.listeners.add(fn); return () => this.listeners.delete(fn) }
  get = (): LiveState => this.state
  private set(patch: Partial<LiveState>) { this.state = { ...this.state, ...patch }; this.listeners.forEach((fn) => fn()) }

  setMode(mode: LiveMode): void {
    if (mode === this.state.mode) return
    this.stop()
    this.set({ mode })
  }

  /** Il pulsante grande. Da chiamare in risposta a un tocco (i browser bloccano l'audio altrimenti). */
  async press(): Promise<void> {
    const { phase, mode } = this.state
    if (phase === 'connecting') return this.stop()
    if (mode === 'open') return phase === 'off' ? this.start() : this.stop()
    if (phase === 'off') return this.start()
    if (phase === 'ready') return this.listen()
    if (phase === 'listening') return this.finish()
    this.interrupt()
  }

  private async start(): Promise<void> {
    const run = ++this.run
    this.set({ phase: 'connecting' })
    this.ctx ??= new AudioContext()
    if (this.ctx.state === 'suspended') void this.ctx.resume()
    try { await this.connect(run) } catch { if (run === this.run) { this.stop(); this.onNotice?.('errors.network') } return }
    if (run === this.run) await this.listen()
  }

  private connect(run: number): Promise<void> {
    return new Promise((ok, no) => {
      const ws = new WebSocket(wsUrl('/ws/live', { tts_mode: this.settings().ttsMode }))
      this.ws = ws
      ws.onmessage = (e) => {
        if (run !== this.run) return
        let msg: LiveServerMessage
        try { msg = JSON.parse(e.data) } catch { return }
        if (msg.event === 'live_connected') { this.sendSettings(); ok() } else this.handle(msg)
      }
      ws.onerror = () => no(new Error('ws'))
      ws.onclose = (e) => {
        no(new Error('closed'))
        if (run !== this.run) return
        const connected = this.state.phase !== 'connecting'
        this.stop()
        if (connected) this.onNotice?.(e.code === 4401 || e.code === 4403 ? 'errors.forbidden' : 'live.lost')
      }
    })
  }

  private async listen(): Promise<void> {
    const run = this.run
    this.queue.interrupt()
    try {
      const mic = await openMic((samples) => {
        if (run !== this.run || this.state.muted || this.ws?.readyState !== WebSocket.OPEN) return
        this.ws.send(toPcm16(samples).buffer as ArrayBuffer)
        let sum = 0
        for (let i = 0; i < samples.length; i++) sum += samples[i]! * samples[i]!
        this.set({ level: Math.min(1, Math.sqrt(sum / samples.length) * 6) })
      })
      if (run !== this.run) { await mic.stop(); return }
      this.mic = mic
      this.set({ phase: 'listening' })
    } catch (e) {
      if (run !== this.run) return
      this.stop()
      const kind = (e as { kind?: string }).kind
      this.onNotice?.(kind ? `mic.${kind}` : 'mic.other')
    }
  }

  /** Fine della domanda in modalità tocco. */
  private finish(): void {
    this.closeMic()
    this.say({ type: 'end_of_speech' })
    this.set({ phase: 'thinking' })
    this.arm(NO_SPEECH_MS)
  }

  interrupt(): void {
    this.queue.interrupt()
    this.say({ type: 'interrupt' })
    this.set({ draft: '' })
    this.rest()
  }

  clear(): void {
    this.queue.interrupt()
    this.set({ lines: [], draft: '', metrics: null })
    this.say({ type: 'clear_memory' })
    if (this.state.phase !== 'off' && this.state.phase !== 'connecting') this.rest()
  }

  toggleMute(): void { this.set({ muted: !this.state.muted, level: 0 }) }

  stop(): void {
    this.run++
    clearTimeout(this.watchdog)
    this.queue.interrupt()
    this.closeMic()
    const ws = this.ws
    this.ws = null
    ws?.close(1000)
    if (this.ctx && this.ctx.state !== 'closed') void this.ctx.close()
    this.ctx = null
    this.minTurn = 0
    this.set({ phase: 'off', draft: '', level: 0 })
  }

  sendSettings(): void {
    const s = this.settings()
    this.say({
      type: 'config',
      settings: {
        max_context_turns: s.maxContextTurns, max_tokens: s.maxTokens, temperature: s.temperature, tts_mode: s.ttsMode, speed: s.speed,
        min_silence_duration_s: s.minSilenceDuration, enable_thinking: s.enableThinking, ...(s.voice ? { voice: s.voice } : {}),
        system_prompt: s.systemPromptPreset === 'custom' ? s.customSystemPrompt : PROMPTS[s.systemPromptPreset] ?? PROMPTS.concise,
      },
    })
  }

  private say(msg: object) { if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(msg)) }
  private closeMic() { const m = this.mic; this.mic = null; void m?.stop(); this.set({ level: 0 }) }

  /** Turno finito: si torna ad ascoltare (continua) o in attesa del tocco. */
  private rest() {
    clearTimeout(this.watchdog)
    if (this.state.phase === 'off' || this.state.phase === 'connecting') return
    this.set({ phase: this.state.mode === 'open' ? 'listening' : 'ready' })
  }

  private arm(ms: number, notice = 'live.nothing') {
    clearTimeout(this.watchdog)
    const run = this.run
    this.watchdog = setTimeout(() => {
      if (run !== this.run || this.state.phase !== 'thinking') return
      this.rest()
      this.onNotice?.(notice)
    }, ms)
  }

  private line(l: Omit<LiveLine, 'id'>) { this.set({ lines: [...this.state.lines, { ...l, id: ++this.ids }] }) }

  private handle(msg: LiveServerMessage) {
    switch (msg.event) {
      case 'vad_speech_start':
        this.queue.interrupt()  // solo in locale: il server sa già di essere stato interrotto
        this.set({ draft: '' })
        if (this.state.mode === 'open') this.rest()
        break
      case 'vad_speech_end':
        this.minTurn = Math.max(this.minTurn, msg.turn_id)
        if (this.state.mode === 'tap') this.closeMic()
        this.set({ phase: 'thinking' })
        this.arm(NO_WORDS_MS)
        break
      case 'interrupted':
        this.minTurn = Math.max(this.minTurn, msg.turn_id)
        this.queue.interrupt()
        this.set({ draft: '' })
        if (this.state.phase !== 'listening') this.rest()
        break
      case 'user_transcript':
        this.line({ role: 'user', text: msg.text, turn: msg.turn_id })
        this.set({ draft: '' })
        this.arm(NO_ANSWER_MS, 'live.slow')
        break
      case 'tool_call_start':
        this.line({ role: 'tool', tool: msg.tool_name, text: msg.query || msg.command, status: 'running', turn: msg.turn_id })
        this.arm(NO_ANSWER_MS, 'live.slow')
        break
      case 'tool_call_done': {
        const at = this.state.lines.findLastIndex((l) => l.role === 'tool' && l.tool === msg.tool_name && l.turn === msg.turn_id && l.status === 'running')
        if (at >= 0) this.set({ lines: this.state.lines.map((l, i) => (i === at ? { ...l, status: msg.status, text: [l.text, msg.summary].filter(Boolean).join('\n') } : l)) })
        break
      }
      case 'llm_chunk':
        if (msg.turn_id < this.minTurn) break
        this.arm(NO_ANSWER_MS, 'live.slow')
        this.set({ draft: this.state.draft && !/\s$/.test(this.state.draft) ? `${this.state.draft} ${msg.text}` : this.state.draft + msg.text })
        if (this.settings().ttsMode === 'client' && this.queue.speakClientText(msg.text, msg.turn_id)) this.set({ phase: 'speaking' })
        break
      case 'audio_chunk':
        if (msg.turn_id < this.minTurn || !msg.audio_b64 || this.settings().ttsMode === 'client') break
        clearTimeout(this.watchdog)
        this.set({ phase: 'speaking' })
        void this.queue.enqueue({ audioB64: msg.audio_b64, turnId: msg.turn_id, sampleRate: msg.sample_rate, format: msg.format })
        break
      case 'turn_complete':
        if (msg.turn_id < this.minTurn) break
        clearTimeout(this.watchdog)
        if (msg.full_text || this.state.draft) this.line({ role: 'assistant', text: msg.full_text || this.state.draft, turn: msg.turn_id })
        this.set({ draft: '', metrics: msg.metrics })
        this.queue.markTurnComplete(msg.turn_id)  // quando finisce anche l'audio chiama onTurnEnd
        break
      case 'tts_error':  // un pezzo di voce mancato: la risposta scritta continua
        this.onNotice?.('live.voiceMissing')
        break
      case 'error':
        this.onNotice?.(null, msg.error)
        this.rest()
        break
      case 'memory_cleared':
        this.onNotice?.('live.cleared')
        break
    }
  }
}

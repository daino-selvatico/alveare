import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import * as pcm from '../audio/pcm'
import { LiveSession, type LiveSettings } from './session'

class FakeWS {
  static OPEN = 1
  static all: FakeWS[] = []
  static get last() { return FakeWS.all.at(-1)! }
  readyState = 1
  sent: ({ type: string; settings?: Record<string, unknown> } | ArrayBuffer)[] = []
  onmessage: ((e: { data: string }) => void) | null = null
  onclose: ((e: { code: number }) => void) | null = null
  onerror: (() => void) | null = null
  url: string
  constructor(url: string) { this.url = url; FakeWS.all.push(this) }
  send(x: string | ArrayBuffer) { this.sent.push(typeof x === 'string' ? JSON.parse(x) : x) }
  close(code = 1000) { this.readyState = 3; this.onclose?.({ code }) }
  say(event: string, rest: object = {}) { this.onmessage?.({ data: JSON.stringify({ event, ...rest }) }) }
  types() { return this.sent.map((x) => (x instanceof ArrayBuffer ? 'pcm' : x.type)) }
}

const settings: LiveSettings = { maxContextTurns: 4, maxTokens: 120, temperature: 0.5, speed: 1, voice: 'v', ttsMode: 'server', minSilenceDuration: 0.35, enableThinking: false, systemPromptPreset: 'concise', customSystemPrompt: '' }
let hear: (s: Float32Array) => void
let stopMic: ReturnType<typeof vi.fn<() => Promise<void>>>
let sources: { onended: (() => void) | null; stop: ReturnType<typeof vi.fn> }[]
let notices: (string | null)[]
const metrics = { stt_latency_ms: 1, ttft_ms: 2, ttfa_ms: 3, tts_total_ms: 4, e2e_latency_ms: 5 }

beforeEach(() => {
  vi.useFakeTimers()
  FakeWS.all = []
  sources = []
  notices = []
  stopMic = vi.fn(async () => {})
  vi.spyOn(pcm, 'openMic').mockImplementation(async (cb) => { hear = cb; return { rate: 16000, stop: stopMic } })
  vi.stubGlobal('WebSocket', FakeWS)
  vi.stubGlobal('AudioContext', class {
    state = 'running'; destination = {}
    async close() { this.state = 'closed' }
    async decodeAudioData() { return { duration: 1 } }
    createBufferSource() { const s = { connect() {}, disconnect() {}, start() {}, stop: vi.fn(), onended: null, buffer: null }; sources.push(s); return s }
  })
})
afterEach(() => { vi.useRealTimers(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

async function begin(mode: 'tap' | 'open' = 'tap') {
  const s = new LiveSession(() => settings)
  s.onNotice = (k) => notices.push(k)
  s.setMode(mode)
  const p = s.press()
  FakeWS.last.say('live_connected')
  await p
  return s
}
const audio = (s: FakeWS, turn: number) => { s.say('audio_chunk', { chunk_idx: 1, audio_b64: 'AAAA', format: 'wav', sample_rate: 24000, text: 'x', turn_id: turn, duration_sec: 1, ttfa_ms: 1, chunk_latency_ms: 1 }); return vi.advanceTimersByTimeAsync(0) }

describe('LiveSession', () => {
  it('non tocca il microfono finché non si preme, e manda le impostazioni solo a connessione avvenuta', async () => {
    const s = new LiveSession(() => settings)
    expect(pcm.openMic).not.toHaveBeenCalled()
    const p = s.press()
    expect(FakeWS.last.sent).toEqual([])
    FakeWS.last.say('live_connected')
    await p
    expect(FakeWS.last.types()).toEqual(['config'])
    expect(s.state.phase).toBe('listening')
  })

  it('tocco: domanda, risposta a voce, poi pronto; il microfono si chiude appena finita la domanda', async () => {
    const s = await begin()
    hear(new Float32Array([0.1]))
    expect(FakeWS.last.types()).toContain('pcm')
    await s.press()
    expect(stopMic).toHaveBeenCalled()
    expect(FakeWS.last.types().at(-1)).toBe('end_of_speech')
    const ws = FakeWS.last
    ws.say('vad_speech_end', { turn_id: 1 })
    ws.say('user_transcript', { text: 'Che ore sono?', turn_id: 1, stt_latency_ms: 1 })
    ws.say('llm_chunk', { chunk_idx: 1, text: 'Sono le tre.', turn_id: 1 })
    await audio(ws, 1)
    expect(s.state.phase).toBe('speaking')
    ws.say('turn_complete', { turn_id: 1, full_text: 'Sono le tre.', metrics })
    expect(s.state.phase).toBe('speaking')  // il testo è finito, la voce no
    sources[0]!.onended!()
    expect(s.state.phase).toBe('ready')
    expect(s.state.lines.map((l) => l.text)).toEqual(['Che ore sono?', 'Sono le tre.'])  // niente doppioni
    expect(s.state.draft).toBe('')
    expect(FakeWS.all).toHaveLength(1)
  })

  it('se non ha sentito niente torna pronto e lo dice', async () => {
    const s = await begin()
    await s.press()
    vi.advanceTimersByTime(3000)
    expect(s.state.phase).toBe('ready')
    expect(notices).toEqual(['live.nothing'])
  })

  it('capita la domanda, aspetta con pazienza un modello lento', async () => {
    const s = await begin()
    await s.press()
    FakeWS.last.say('vad_speech_end', { turn_id: 1 })
    FakeWS.last.say('user_transcript', { text: 'a', turn_id: 1, stt_latency_ms: 1 })
    vi.advanceTimersByTime(120000)
    expect(s.state.phase).toBe('thinking')
    vi.advanceTimersByTime(60001)
    expect(notices).toEqual(['live.slow'])
    expect(s.state.phase).toBe('ready')
  })

  it('continua: parlarci sopra ferma la voce senza rimandare interruzioni al server', async () => {
    const s = await begin('open')
    const ws = FakeWS.last
    ws.say('vad_speech_end', { turn_id: 1 })
    await audio(ws, 1)
    ws.say('vad_speech_start', { timestamp: 1 })
    ws.say('interrupted', { turn_id: 2 })
    expect(sources[0]!.stop).toHaveBeenCalled()
    expect(ws.types()).not.toContain('interrupt')
    expect(s.state.phase).toBe('listening')
    expect(stopMic).not.toHaveBeenCalled()
    await audio(ws, 1)  // audio in ritardo del turno interrotto
    expect(s.state.phase).toBe('listening')
    expect(sources).toHaveLength(1)
  })

  it('premere mentre parla la interrompe', async () => {
    const s = await begin()
    await s.press()
    FakeWS.last.say('vad_speech_end', { turn_id: 1 })
    await audio(FakeWS.last, 1)
    await s.press()
    expect(FakeWS.last.types().at(-1)).toBe('interrupt')
    expect(s.state.phase).toBe('ready')
  })

  it('un pezzo di voce mancato non blocca la risposta, un errore sì', async () => {
    const s = await begin()
    await s.press()
    FakeWS.last.say('vad_speech_end', { turn_id: 1 })
    FakeWS.last.say('tts_error', { chunk_idx: 1, turn_id: 1, error: 'x' })
    expect(s.state.phase).toBe('thinking')
    FakeWS.last.say('error', { error: 'modello spento' })
    expect(s.state.phase).toBe('ready')
    expect(notices).toEqual(['live.voiceMissing', null])
  })

  it('mostra gli strumenti una volta sola, con il risultato', async () => {
    const s = await begin()
    const ws = FakeWS.last
    ws.say('tool_call_start', { tool: 'web_search', tool_name: 'web_search', query: 'meteo', command: '', tool_args: {}, turn_id: 1 })
    ws.say('tool_call', { tool_name: 'web_search', tool_args: {}, turn_id: 1, status: 'running' })
    ws.say('tool_call_done', { tool: 'web_search', tool_name: 'web_search', status: 'ok', summary: 'sole', turn_id: 1 })
    ws.say('tool_call_end', { tool_name: 'web_search', status: 'success', turn_id: 1 })
    expect(s.state.lines).toHaveLength(1)
    expect(s.state.lines[0]).toMatchObject({ role: 'tool', status: 'ok', text: 'meteo\nsole' })
  })

  it('muto non manda audio', async () => {
    const s = await begin('open')
    s.toggleMute()
    const n = FakeWS.last.sent.length
    hear(new Float32Array([0.5]))
    expect(FakeWS.last.sent).toHaveLength(n)
  })

  it('fermare chiude tutto, anche se il microfono si stava ancora aprendo', async () => {
    let give!: (m: pcm.Mic) => void
    vi.mocked(pcm.openMic).mockImplementation(() => new Promise((ok) => { give = ok }))
    const s = new LiveSession(() => settings)
    const p = s.press()
    FakeWS.last.say('live_connected')
    await vi.advanceTimersByTimeAsync(0)
    s.stop()
    give({ rate: 16000, stop: stopMic })
    await p
    expect(stopMic).toHaveBeenCalled()
    expect(s.state.phase).toBe('off')
    expect(FakeWS.last.readyState).toBe(3)
  })

  it('microfono negato e connessione caduta vengono spiegati', async () => {
    vi.mocked(pcm.openMic).mockRejectedValueOnce(new pcm.MicError('denied'))
    const a = await begin()
    expect(a.state.phase).toBe('off')
    const b = await begin()
    FakeWS.last.close(1006)
    expect(b.state.phase).toBe('off')
    expect(notices).toEqual(['mic.denied', 'live.lost'])
  })

  it('azzera la memoria', async () => {
    const s = await begin()
    FakeWS.last.say('user_transcript', { text: 'a', turn_id: 1, stt_latency_ms: 1 })
    s.clear()
    FakeWS.last.say('memory_cleared', { turn_id: 2, message: '', timestamp: 1 })
    expect(s.state.lines).toEqual([])
    expect(FakeWS.last.types().at(-1)).toBe('clear_memory')
    expect(notices).toEqual(['live.cleared'])
  })
})

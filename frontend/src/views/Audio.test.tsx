import { act, cleanup, fireEvent, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import * as pcm from '../audio/pcm'
import { hive } from '../state/hive'
import { reloadModels } from '../state/models'
import type { Slot } from '../api/types'
import { mockApi, model, show, slot } from '../testing'
import Audio from './Audio'

class FakeWS {
  static OPEN = 1
  static last: FakeWS
  readyState = 1
  sent: unknown[] = []
  binaryType = ''
  onopen: (() => void) | null = null
  onmessage: ((e: { data: unknown }) => void) | null = null
  onclose: ((e: { code: number }) => void) | null = null
  onerror: (() => void) | null = null
  private extra: ((e: { data: unknown }) => void)[] = []
  url: string
  constructor(url: string) { this.url = url; FakeWS.last = this; setTimeout(() => this.onopen?.()) }
  send(x: unknown) { this.sent.push(typeof x === 'string' ? JSON.parse(x) : x) }
  addEventListener(_: string, fn: (e: { data: unknown }) => void) { this.extra.push(fn) }
  close(code = 1000) { this.readyState = 3; this.onclose?.({ code }) }
  say(x: unknown) { const e = { data: x instanceof ArrayBuffer ? x : JSON.stringify(x) }; this.onmessage?.(e); this.extra.forEach((f) => f(e)) }
}

let slots: Slot[]
let stopMic: ReturnType<typeof vi.fn<() => Promise<void>>>
beforeEach(async () => {
  localStorage.clear()
  slots = [slot({ id: 'stt', status: 'running' }), slot({ id: 'tts', status: 'running', model: 'voce', model_ref: 'org/voce' })]
  const snap = { link: 'online' as const, seq: 1, devices: [], slots, jobs: [] }
  vi.spyOn(hive, 'get').mockImplementation(() => snap)
  stopMic = vi.fn(async () => {})
  vi.spyOn(pcm, 'openMic').mockImplementation(async (cb) => { cb(new Float32Array([0.5])); return { rate: 16000, stop: stopMic } })
  vi.stubGlobal('WebSocket', FakeWS)
  URL.createObjectURL = vi.fn(() => 'blob:x')
  URL.revokeObjectURL = vi.fn()
  mockApi({ 'GET /api/v1/models': [model({ id: 'voce', extra: { voices: [{ id: 'a', name: 'Anna', language: 'it' }, { id: 'b', name: 'Bruno', language: 'it' }], cloning: false } })], 'POST /v1/audio/transcriptions': { text: 'dal file' } })
  await reloadModels()
})
afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

const start = async () => { await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Comincia a trascrivere' })); await new Promise((r) => setTimeout(r, 5)) }) }

describe('Audio: trascrivi', () => {
  it('trascrive dal microfono e aspetta l’ultima frase prima di chiudere', async () => {
    show(<Audio />)
    await start()
    expect(FakeWS.last.sent[0]).toEqual({ action: 'set_language', language: 'auto' })
    expect(FakeWS.last.sent[1]).toBeInstanceOf(ArrayBuffer)
    act(() => FakeWS.last.say({ type: 'partial', text: 'ciao a', language: 'it', latency_ms: 1, is_final: false }))
    expect(screen.getByText('ciao a')).toBeTruthy()
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Ferma la trascrizione' })) })
    expect(stopMic).toHaveBeenCalled()
    expect(FakeWS.last.sent.at(-1)).toEqual({ action: 'stop' })
    expect(FakeWS.last.readyState).toBe(1)
    await act(async () => FakeWS.last.say({ type: 'final', text: 'ciao a tutti', language: 'it', latency_ms: 1, is_final: true }))
    await waitFor(() => expect(FakeWS.last.readyState).toBe(3))
    expect(screen.getByText('ciao a tutti')).toBeTruthy()
    expect(localStorage.getItem('alveare_stt_history')).toContain('ciao a tutti')
  })

  it('uscendo dalla vista spegne microfono e connessione', async () => {
    show(<Audio />)
    await start()
    cleanup()
    expect(stopMic).toHaveBeenCalled()
    expect(FakeWS.last.readyState).toBe(3)
  })

  it('microfono negato: lo spiega e torna a riposo', async () => {
    vi.mocked(pcm.openMic).mockRejectedValue(new pcm.MicError('denied'))
    show(<Audio />)
    await start()
    expect(screen.getByRole('button', { name: 'Comincia a trascrivere' })).toBeTruthy()
    expect(FakeWS.last.readyState).toBe(3)
  })

  it('trascrive un file', async () => {
    show(<Audio />)
    await act(async () => { fireEvent.change(screen.getByLabelText('Trascrivi un file'), { target: { files: [new File(['x'], 'a.mp3', { type: 'audio/mpeg' })] } }) })
    expect(await screen.findByText('dal file')).toBeTruthy()
  })

  it('con l’ascolto spento non si può cominciare', () => {
    slots[0] = slot({ id: 'stt', status: 'stopped' })
    show(<Audio />)
    expect((screen.getByRole('button', { name: 'Comincia a trascrivere' }) as HTMLButtonElement).disabled).toBe(true)
    expect(screen.getByText(/Ascolto: spento/)).toBeTruthy()
  })
})

describe('Audio: parla', () => {
  beforeEach(() => {
    vi.stubGlobal('AudioContext', class {
      state = 'running'; currentTime = 0; destination = {}
      async close() {}
      createBuffer(_c: number, n: number, r: number) { return { duration: n / r, copyToChannel() {} } }
      createBufferSource() { const n = { connect() {}, disconnect() {}, start() { setTimeout(() => n.onended?.()) }, stop() {}, buffer: null, onended: null as (() => void) | null }; return n }
    })
  })
  async function say() {
    show(<Audio />)
    fireEvent.click(screen.getByRole('button', { name: 'Parla' }))
    fireEvent.change(screen.getByLabelText('Testo da leggere'), { target: { value: 'Buongiorno' } })
    fireEvent.change(screen.getByLabelText('Voce'), { target: { value: 'b' } })
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Leggi ad alta voce' })); await new Promise((r) => setTimeout(r, 5)) })
  }
  it('legge con la voce scelta e tiene l’audio da riascoltare', async () => {
    await say()
    expect(FakeWS.last.sent[0]).toMatchObject({ action: 'start', model: 'org/voce', voice: 'b' })
    await act(async () => {
      FakeWS.last.say({ event: 'ready', protocol: 1, session_id: 's', sample_rate: 24000, channels: 1, format: 'pcm16', frame_duration_ms: 80, prebuffer_chunks: 2 })
      FakeWS.last.say({ event: 'chunk_meta', text: 'Buongiorno' })
      FakeWS.last.say(new Int16Array(100).buffer)
      FakeWS.last.say({ event: 'completed' })
    })
    expect(FakeWS.last.sent[1]).toEqual({ action: 'text_chunk', text: 'Buongiorno', is_final: true })
    await waitFor(() => expect(screen.getByRole('link', { name: 'Scarica' })).toBeTruthy())
    expect(screen.getByRole('button', { name: 'Leggi ad alta voce' })).toBeTruthy()
  })
  it('si può interrompere', async () => {
    await say()
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Interrompi' })) })
    expect(FakeWS.last.sent.at(-1)).toEqual({ action: 'interrupt' })
    expect(screen.getByRole('button', { name: 'Leggi ad alta voce' })).toBeTruthy()
  })
  it('un errore del server libera i comandi', async () => {
    await say()
    await act(async () => FakeWS.last.say({ event: 'error', message: 'voce assente' }))
    expect(screen.getByRole('button', { name: 'Leggi ad alta voce' })).toBeTruthy()
  })
})

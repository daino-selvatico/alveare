import type { Page } from '@playwright/test'
import type { BenchmarkResult, Delegation, Device, InstalledModel, Job, Slot, WorkerStatus } from '../src/api/types'

const dev = (id: string, kind: Device['kind'], name: string, over: Partial<Device> = {}): Device => ({
  id, kind, name, status: 'ok', status_detail: '', backends: [], memory_total_mb: 51200, memory_used_mb: 20480, memory_free_mb: 30720,
  memory_kind: 'system', utilization_percent: 42, measured: {}, extra: {}, ...over,
})
const slot = (id: string, over: Partial<Slot>): Slot => ({
  id, label: id, task: 'text-generation', status: 'running', model: null, model_ref: null, engine: null, device: null, progress: 100, step: '',
  error: '', tok_per_sec: null, endpoint: null, busy: false, job: null, engines: ['alveare'], extra: {}, ...over,
})
const model = (id: string, name: string, task: InstalledModel['task'], engine: string, extra = {}): InstalledModel => ({
  id, name, task, arch: engine, engine, path: `/pesi/una/cartella/molto/lunga/${id}`, size_mb: 12000, description: '', hf_model_id: null, source: 'alveare-weights', extra,
})
const devices = [
  dev('npu0', 'npu', 'Strix/Krackan/Strix Halo Neural Processing Unit', { memory_total_mb: null, memory_used_mb: null, memory_free_mb: null }),
  dev('igpu0', 'igpu', 'Strix [Radeon 880M / 890M]'),
  dev('cuda0', 'cuda', 'AD104 [GeForce RTX 4070 Ti]', { status: 'driver_error', status_detail: 'driver aggiornato ma modulo del kernel vecchio: riavvia per caricarlo', utilization_percent: null }),
  dev('cpu', 'cpu', 'AMD Ryzen AI 9 HX 470 w/ Radeon 890M'),
]
const models = [
  model('gemma', 'Gemma 4 12B', 'text-generation', 'alveare'), model('orecchio', 'Whisper Large V3 Turbo STT', 'speech-to-text', 'whisper'),
  model('voce', 'Kokoro 82M TTS', 'text-to-speech', 'kokoro', { voices: [{ id: 'a', name: 'Sara', language: 'it' }], cloning: false }),
  model('grande', 'Qwen4-35B-A3B-Q4_K_M-con-un-nome-lunghissimo', 'text-generation', 'llama.cpp'),
]
const slots = [
  slot('llm', { model: 'gemma', model_ref: 'gemma', device: 'igpu0', tok_per_sec: 8.2 }),
  slot('stt', { model: 'orecchio', device: 'cpu', engines: ['whisper'], status: 'starting', progress: 40, step: 'Carico i pesi' }),
  slot('tts', { model: 'voce', model_ref: 'voce', device: 'cpu', engines: ['kokoro'] }),
  slot('operaio', { model: 'grande', device: 'cuda0', engines: ['llama.cpp'], status: 'error', error: 'memoria insufficiente' }),
]
const jobs: Job[] = [{ id: 'j', kind: 'model.install', target: 'x', title: 'Installo un modello', status: 'running', active: true, progress: 30, step: 'Scarico', error: '', created: 1, finished: 0, cancellable: false, private: false, detail: {} }]
const worker: WorkerStatus = { status: 'stopped', profile: null, profiles: { fast: {}, long: {} }, model: 'qwen.gguf', model_path: '/m', endpoint: '', busy: false, requests_served: 0, idle_s: null, idle_unload_s: 900, last_timings: {}, last_error: '', ram_available_gb: 20, memory_pressure_avg10: 0 }
const delegation: Delegation = { id: 'd', task: 'Sistema il test che fallisce quando la rete è lenta', repo: '/home/utente/progetto', status: 'done', branch: 'alveare/delegate-d', worktree: '', turns: 3, tool_calls: 4, summary: 'Fatto.', diffstat: '', diff: '+x', commit: '', error: '', created: 1, finished: 2, elapsed_s: 60, transcript: [] }
const bench: BenchmarkResult = { id: 'b', model: 'qwen36-35b-q4', tag: 'base', started: '2026-12-02', tools: '12/12', code: '6/6', contexts: [{ ctx: 16384, prefill_tps: 467.4, decode_tps: 31.8, needles: '4/4' }] }

const replies: Record<string, unknown> = {
  '/api/v1/models': models, '/api/v1/catalog': [], '/api/v1/tokens': [{ id: 't', name: 'Telefono', role: 'user', created: 1, last_used: 1 }],
  '/api/v1/whoami': { role: 'admin', via: 'loopback', token_id: null }, '/api/version': { version: '1.0.0' }, '/api/config': { host: '127.0.0.1', port: 8000 },
  '/api/v1/benchmarks': [bench], '/api/worker/status': worker, '/api/delegate': [delegation], '/api/logs': { logs: ['[10:00] una riga di log piuttosto lunga che deve andare a capo'.repeat(3)] },
}

export async function fakeServer(page: Page): Promise<void> {
  await page.route(/\/(api|v1)\//, async (route) => {
    const { pathname } = new URL(route.request().url())
    if (pathname.startsWith('/src/') || pathname.startsWith('/assets/')) return route.continue()
    if (pathname.endsWith('/placements')) {
      const id = decodeURIComponent(pathname.split('/').at(-2)!)
      return route.fulfill({ json: { model: id, engine: 'x', placements: devices.map((d) => ({ device: d.id, kind: d.kind, possible: d.id !== 'cuda0', reasons: d.id === 'cuda0' ? ['driver da riavviare'] : [], backend: 'x', memory_needed_mb: 9000, memory_free_mb: 30000, default: d.id === 'igpu0' })) } })
    }
    if (pathname === '/v1/chat/completions') {
      return route.fulfill({ contentType: 'text/event-stream', body: ['Ciao! ', 'Ecco una tabella:\n\n| a | b |\n|---|---|\n| 1 | 2 |'].map((c) => `data: ${JSON.stringify({ choices: [{ delta: { content: c } }] })}\n\n`).join('') + 'data: [DONE]\n\n' })
    }
    return pathname in replies ? route.fulfill({ json: replies[pathname] }) : route.fulfill({ status: 404, json: { detail: `finto: manca ${pathname}` } })
  })
  await page.routeWebSocket(/\/ws\/state/, (ws) => ws.send(JSON.stringify({ type: 'snapshot', seq: 1, ts: 0, protocol: 1, data: { devices, slots, jobs } })))
}

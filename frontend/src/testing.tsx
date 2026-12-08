// Aiuti condivisi dai test delle viste.
import { render } from '@testing-library/react'
import type { ReactNode } from 'react'
import { vi } from 'vitest'
import type { Device, InstalledModel, Slot } from './api/types'
import { I18nProvider } from './i18n/I18nContext.jsx'

export const device = (over: Partial<Device> = {}): Device => ({
  id: 'cpu', kind: 'cpu', name: 'Processore', status: 'ok', status_detail: '', backends: [], memory_total_mb: 1024 * 40,
  memory_used_mb: 1024 * 10, memory_free_mb: 1024 * 30, memory_kind: 'system', utilization_percent: 12, measured: {}, extra: {}, ...over,
})
export const slot = (over: Partial<Slot> = {}): Slot => ({
  id: 'llm', label: 'Modello linguistico', task: 'text-generation', status: 'stopped', model: 'alfa', model_ref: 'alfa', engine: 'alveare',
  device: 'cpu', progress: 0, step: '', error: '', tok_per_sec: null, endpoint: null, busy: false, job: null, engines: ['alveare'], extra: {}, ...over,
})
export const model = (over: Partial<InstalledModel> = {}): InstalledModel => ({
  id: 'alfa', name: 'Alfa', task: 'text-generation', arch: 'x', engine: 'alveare', path: '/pesi/alfa', size_mb: 2048, description: '',
  hf_model_id: null, source: 'alveare-weights', extra: {}, ...over,
})

export function show(ui: ReactNode) {
  localStorage.setItem('alveare_language', 'it')
  return render(<I18nProvider>{ui}</I18nProvider>)
}

export interface Call { method: string; path: string; body: unknown }

/** Sostituisce fetch: `routes` associa "METODO /percorso" a una risposta, o a [stato, risposta]. */
export function mockApi(routes: Record<string, unknown>): Call[] {
  const calls: Call[] = []
  vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit = {}) => {
    const path = new URL(url, window.location.origin).pathname
    const method = init.method ?? 'GET'
    calls.push({ method, path, body: typeof init.body === 'string' ? JSON.parse(init.body) : init.body })
    const hit = routes[`${method} ${path}`]
    const [status, data] = Array.isArray(hit) && typeof hit[0] === 'number' ? (hit as [number, unknown]) : [hit === undefined ? 404 : 200, hit ?? { detail: `manca ${path}` }]
    return new Response(JSON.stringify(data), { status })
  }))
  return calls
}

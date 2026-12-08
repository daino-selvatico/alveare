import { act, cleanup, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import { parseRoute } from './state/route'
import { mockApi, show } from './testing'

let calls: ReturnType<typeof mockApi>
beforeEach(() => {
  window.location.hash = ''
  HTMLCanvasElement.prototype.getContext = vi.fn(() => null)
  vi.stubGlobal('WebSocket', class { close() { /* finto */ } })
  calls = mockApi({ 'GET /api/v1/models': [], 'GET /api/status': { slots: {} }, 'GET /api/models': [], 'GET /api/version': { version: '1' }, 'GET /api/logs': { logs: [] } })
})
afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.useRealTimers() })

const go = (hash: string) => act(async () => { window.location.hash = hash; window.dispatchEvent(new HashChangeEvent('hashchange')) })

describe('App', () => {
  it('apre l’arnia e segue l’indirizzo', async () => {
    show(<App />)
    expect(screen.getByRole('heading', { name: 'Arnia' })).toBeTruthy()
    await go('#/models')
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Modelli' })).toBeTruthy())
    expect(screen.getByRole('link', { name: 'Modelli' }).getAttribute('aria-current')).toBe('page')
    expect(screen.queryByRole('heading', { name: 'Arnia' })).toBeNull()  // la vista precedente è smontata
  })

  it('interroga /api/status solo nelle viste che ne hanno ancora bisogno', async () => {
    show(<App />)
    await go('#/models')
    expect(calls.some((c) => c.path === '/api/status')).toBe(false)
    await go('#/live')
    await waitFor(() => expect(calls.some((c) => c.path === '/api/status')).toBe(true))
  })

  it('riconosce gli indirizzi della UI precedente', () => {
    expect(parseRoute('#chat')).toBe('chat')
    expect(parseRoute('#control')).toBe('hive')
    expect(parseRoute('#/settings?code=x')).toBe('settings')
    expect(parseRoute('#inesistente')).toBe('hive')
  })
})

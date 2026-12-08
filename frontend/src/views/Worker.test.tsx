import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { mockApi, show } from '../testing'
import Worker from './Worker'

afterEach(() => { cleanup(); vi.unstubAllGlobals() })
const status = { status: 'stopped', profile: null, profiles: { fast: {}, long: {} }, model: 'm.gguf', model_path: '/m', endpoint: '', busy: false, requests_served: 0, idle_s: null, idle_unload_s: 900, last_timings: { predicted_per_second: 51.4 }, last_error: '', ram_available_gb: 1, memory_pressure_avg10: 0 }
const job = { id: 'a', task: 'Sistema il test', repo: '/r', status: 'done', branch: 'alveare/delegate-a', worktree: '', turns: 1, tool_calls: 1, summary: 'Fatto tutto', diffstat: ' 1 file changed', diff: '+riga', commit: 'c', error: '', created: 1, finished: 2, elapsed_s: 61 }

describe('Worker', () => {
  it('mostra i lavori con riepilogo e modifiche', async () => {
    mockApi({ 'GET /api/worker/status': status, 'GET /api/delegate': [job] })
    show(<Worker />)
    fireEvent.click(await screen.findByRole('button', { name: /Sistema il test/ }))
    expect(screen.getByText('Fatto tutto')).toBeTruthy()
    expect(screen.getByText('alveare/delegate-a')).toBeTruthy()
    expect(screen.getByText('+riga')).toBeTruthy()
    expect(screen.getByText(/51 tok\/s/)).toBeTruthy()
  })

  it('delega un lavoro e accende col profilo scelto', async () => {
    const calls = mockApi({ 'GET /api/worker/status': status, 'GET /api/delegate': [], 'POST /api/delegate': job, 'POST /api/worker/start': status })
    show(<Worker />)
    fireEvent.change(await screen.findByLabelText('Profilo'), { target: { value: 'long' } })
    fireEvent.click(screen.getByRole('button', { name: 'Accendi' }))
    await waitFor(() => expect(calls.find((c) => c.path === '/api/worker/start')?.body).toEqual({ profile: 'long' }))
    fireEvent.click(screen.getByRole('button', { name: 'Delega un lavoro' }))
    fireEvent.change(screen.getByLabelText('Cosa deve fare'), { target: { value: 'x' } })
    fireEvent.change(screen.getByLabelText('Repository'), { target: { value: '/r' } })
    fireEvent.click(screen.getByRole('button', { name: 'Delega' }))
    await waitFor(() => expect(calls.find((c) => c.method === 'POST' && c.path === '/api/delegate')?.body).toEqual({ task: 'x', repo: '/r' }))
  })

  it('senza permessi non offre comandi', async () => {
    mockApi({ 'GET /api/worker/status': status, 'GET /api/delegate': [403, { detail: 'no' }] })
    show(<Worker />)
    expect(await screen.findByText(/non ha il permesso/)).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Delega un lavoro' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Accendi' })).toBeNull()
  })
})

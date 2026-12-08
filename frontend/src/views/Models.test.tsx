import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { reloadModels } from '../state/models'
import { mockApi, model, show } from '../testing'
import Models from './Models'

const entry = { id: 'nuovo', name: 'Nuovo', arch: 'x', default_url: 'https://esempio/nuovo.gguf', repo_id: 'r', filename: 'nuovo.gguf', size_approx: '~1 GB', description: '', engine: 'alveare', task: 'text-generation', device_kinds: [], installed: false }
const routes: Record<string, unknown> = {
  'GET /api/v1/models': [model(), model({ id: 'g', name: 'Gguf', engine: 'llama.cpp', source: 'gguf' })],
  'GET /api/v1/models/alfa/placements': { model: 'alfa', engine: 'alveare', placements: [] },
  'GET /api/v1/models/g/placements': { model: 'g', engine: 'llama.cpp', placements: [] },
  'GET /api/v1/catalog': [entry, { ...entry, id: 'gia', name: 'Presente', installed: true }],
  'POST /api/v1/models': [202, { job: {} }],
  'DELETE /api/v1/models/alfa': { status: 'ok', message: '', deleted: [] },
  'POST /api/control/build-kernels': {},
}
let calls: ReturnType<typeof mockApi>
beforeEach(async () => { calls = mockApi(routes); await reloadModels() })
afterEach(() => { cleanup(); vi.unstubAllGlobals() })

describe('Models', () => {
  it('chiede conferma prima di eliminare', async () => {
    show(<Models />)
    fireEvent.click(screen.getByRole('button', { name: /Alfa/ }))
    fireEvent.click(screen.getByRole('button', { name: 'Elimina' }))
    expect(calls.some((c) => c.method === 'DELETE')).toBe(false)
    fireEvent.click(screen.getAllByRole('button', { name: 'Elimina' }).at(-1)!)
    await waitFor(() => expect(calls.some((c) => c.method === 'DELETE' && c.path === '/api/v1/models/alfa')).toBe(true))
  })

  it('un GGUF dell’utente non si può eliminare né compilare da qui', () => {
    show(<Models />)
    fireEvent.click(screen.getByRole('button', { name: /Gguf/ }))
    expect(screen.queryByRole('button', { name: 'Elimina' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Compila i kernel' })).toBeNull()
  })

  it('compila i kernel per il processore scelto, e la finestra si chiude con la X', async () => {
    show(<Models />)
    fireEvent.click(screen.getByRole('button', { name: /Alfa/ }))
    fireEvent.click(screen.getByRole('button', { name: 'Compila i kernel' }))
    fireEvent.click(screen.getByRole('button', { name: 'Chiudi' }))
    expect(screen.queryByRole('dialog')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Compila i kernel' }))
    fireEvent.click(screen.getByRole('button', { name: 'NPU' }))
    await waitFor(() => expect(calls.at(-1)).toMatchObject({ path: '/api/control/build-kernels', body: { model: 'alfa', device: 'npu' } }))
  })

  it('installa dal catalogo', async () => {
    show(<Models />)
    fireEvent.click(screen.getByRole('button', { name: 'Aggiungi modello' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Installa Nuovo' }))
    expect(screen.queryByRole('button', { name: 'Installa Presente' })).toBeNull()
    await waitFor(() => expect(calls.find((c) => c.method === 'POST')).toMatchObject({ path: '/api/v1/models', body: { alias: 'nuovo', source_type: 'auto', url_or_repo: entry.default_url } }))
  })

  it('installa da un file locale', async () => {
    show(<Models />)
    fireEvent.click(screen.getByRole('button', { name: 'Aggiungi modello' }))
    fireEvent.click(await screen.findByRole('button', { name: /file GGUF/ }))
    fireEvent.change(screen.getByLabelText('Percorso del file GGUF'), { target: { value: '/m/a.gguf' } })
    fireEvent.change(screen.getByLabelText(/Nome breve/), { target: { value: 'mio' } })
    fireEvent.click(screen.getByRole('button', { name: 'Installa' }))
    await waitFor(() => expect(calls.find((c) => c.method === 'POST')?.body).toMatchObject({ alias: 'mio', source_type: 'local', local_gguf_path: '/m/a.gguf' }))
  })
})

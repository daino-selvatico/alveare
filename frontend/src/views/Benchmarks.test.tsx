import { cleanup, fireEvent, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { mockApi, show } from '../testing'
import Benchmarks from './Benchmarks'

afterEach(() => { cleanup(); vi.unstubAllGlobals() })
const row = (id: string, model: string) => ({ id, model, tag: 'base', started: '2026', tools: '12/12', code: null, contexts: [{ ctx: 16384, prefill_tps: 467.44, decode_tps: 31.8, needles: '4/4' }] })

describe('Benchmarks', () => {
  it('mostra i risultati e filtra per modello', async () => {
    mockApi({ 'GET /api/v1/benchmarks': [row('1', 'alfa'), row('2', 'beta')] })
    show(<Benchmarks />)
    expect(await screen.findByRole('heading', { name: /alfa/ })).toBeTruthy()
    expect(screen.getAllByText('467,4')).toHaveLength(2)
    fireEvent.change(screen.getByRole('combobox'), { target: { value: 'beta' } })
    expect(screen.queryByRole('heading', { name: /alfa/ })).toBeNull()
  })
  it('spiega quando non ci sono risultati o il server non risponde', async () => {
    mockApi({ 'GET /api/v1/benchmarks': [] })
    show(<Benchmarks />)
    expect(await screen.findByText(/benchmarks.dir/)).toBeTruthy()
    cleanup()
    mockApi({})
    show(<Benchmarks />)
    expect(await screen.findByText(/non risponde/)).toBeTruthy()
  })
})

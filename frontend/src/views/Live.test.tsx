import { act, cleanup, fireEvent, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { hive } from '../state/hive'
import type { Slot } from '../api/types'
import { mockApi, show, slot } from '../testing'
import Live from './Live'

let slots: Slot[]
beforeEach(() => {
  localStorage.clear()
  slots = ['llm', 'stt', 'tts'].map((id) => slot({ id, status: 'running' }))
  const snap = { link: 'online' as const, seq: 1, devices: [], slots, jobs: [] }
  vi.spyOn(hive, 'get').mockImplementation(() => snap)
})
afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

describe('Live', () => {
  it('con tutto acceso si può parlare', () => {
    show(<Live />)
    expect((screen.getByRole('button', { name: 'Parla' }) as HTMLButtonElement).disabled).toBe(false)
  })
  it('dice cosa manca e lo accende', async () => {
    slots[2] = slot({ id: 'tts', status: 'stopped', model: 'voce', device: 'cpu' })
    const calls = mockApi({ 'POST /api/v1/slots/tts/load': {} })
    show(<Live />)
    expect((screen.getByRole('button', { name: 'Parla' }) as HTMLButtonElement).disabled).toBe(true)
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Accendi' })) })
    expect(calls).toEqual([{ method: 'POST', path: '/api/v1/slots/tts/load', body: { model: 'voce', device: 'cpu' } }])
  })
  it('ricorda le impostazioni', () => {
    show(<Live />)
    fireEvent.click(screen.getByRole('button', { name: 'Impostazioni di Live' }))
    fireEvent.change(screen.getByLabelText('Stile delle risposte'), { target: { value: 'technical' } })
    expect(JSON.parse(localStorage.getItem('alveare_live_settings')!)).toMatchObject({ systemPromptPreset: 'technical', maxTokens: 120 })
  })
})

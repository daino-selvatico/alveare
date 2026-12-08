import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { device, mockApi, model, show, slot } from '../testing'
import { Toasts } from '../ui/toast'
import { DeviceBox, SlotRow } from './Hive'

afterEach(() => { cleanup(); vi.unstubAllGlobals() })

const devices = [device(), device({ id: 'npu0', kind: 'npu', name: 'Neurale' })]
const place = (over: object) => ({ device: 'cpu', kind: 'cpu', possible: true, reasons: [], backend: 'x', memory_needed_mb: 1, memory_free_mb: 2, default: false, ...over })
const places = (...placements: object[]) => ({ model: 'alfa', engine: 'alveare', placements })

describe('DeviceBox', () => {
  it('mostra memoria e modelli ospitati', () => {
    show(<ul><DeviceBox device={device()} slots={[slot({ status: 'running' }), slot({ id: 'x', status: 'stopped', model_ref: 'altro' })]} models={[model()]} /></ul>)
    expect(screen.getByRole('meter').getAttribute('aria-valuenow')).toBe('25')
    expect(screen.getByText('10 GB occupati su 40 GB')).toBeTruthy()
    expect(screen.getByText('Alfa')).toBeTruthy()
    expect(screen.queryByText('altro')).toBeNull()
  })

  it('spiega il problema invece di inventare misure', () => {
    show(<ul><DeviceBox device={device({ status: 'driver_error', status_detail: 'riavvia il computer', utilization_percent: null })} slots={[]} models={[]} /></ul>)
    expect(screen.getByText('riavvia il computer')).toBeTruthy()
    expect(screen.queryByRole('meter')).toBeNull()
  })
})

describe('SlotRow', () => {
  it('propone solo i modelli adatti e i dispositivi possibili, poi accende', async () => {
    const calls = mockApi({
      'GET /api/v1/models/alfa/placements': places(place({}), place({ device: 'npu0', kind: 'npu', default: true })),
      'POST /api/v1/slots/llm/load': { slot: {}, job: null },
    })
    show(<ul><SlotRow slot={slot({ device: null })} devices={devices} models={[model(), model({ id: 'b', name: 'Voce', engine: 'kokoro' })]} /></ul>)
    await waitFor(() => expect((screen.getByLabelText('Dove') as HTMLSelectElement).value).toBe('npu0'))  // il consigliato
    expect(screen.queryByRole('option', { name: 'Voce' })).toBeNull()
    fireEvent.change(screen.getByLabelText('Dove'), { target: { value: 'cpu' } })
    fireEvent.click(screen.getByRole('button', { name: 'Accendi' }))
    await waitFor(() => expect(calls.at(-1)).toEqual({ method: 'POST', path: '/api/v1/slots/llm/load', body: { model: 'alfa', device: 'cpu' } }))
  })

  it('non permette di accendere dove non si può, e dice perché', async () => {
    mockApi({ 'GET /api/v1/models/alfa/placements': places(place({ possible: false, reasons: ['memoria insufficiente'] })) })
    show(<ul><SlotRow slot={slot()} devices={devices} models={[model()]} /></ul>)
    await screen.findByText(/memoria insufficiente/)
    expect((screen.getByRole('button', { name: 'Accendi' }) as HTMLButtonElement).disabled).toBe(true)
  })

  it('acceso: si spegne, e se il server rifiuta ne mostra i motivi', async () => {
    mockApi({
      'GET /api/v1/models/alfa/placements': places(place({ default: true })),
      'POST /api/v1/slots/llm/unload': [409, { detail: 'slot occupato', reasons: ['sta rispondendo'] }],
    })
    show(<><ul><SlotRow slot={slot({ status: 'running' })} devices={devices} models={[model()]} /></ul><Toasts /></>)
    expect(screen.getByText(/Acceso su CPU/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Spegni' }))
    expect(await screen.findByText('slot occupato')).toBeTruthy()
    expect(screen.getByText('sta rispondendo')).toBeTruthy()
  })
})

import { act, cleanup, fireEvent, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { mockApi, show } from '../testing'
import Logs from './Logs'

class FakeWS {
  static last: FakeWS
  onmessage: ((e: { data: string }) => void) | null = null
  onclose: (() => void) | null = null
  closed = false
  url: string
  constructor(url: string) { this.url = url; FakeWS.last = this }
  close() { this.closed = true }
  say(msg: object) { this.onmessage?.({ data: JSON.stringify(msg) }) }
}
beforeEach(() => { vi.stubGlobal('WebSocket', FakeWS); mockApi({ 'GET /api/logs': { logs: ['prima riga', 'doppia'] } }) })
afterEach(() => { cleanup(); vi.unstubAllGlobals() })
const log = (line: string) => ({ type: 'log', seq: 2, ts: 0, data: { line } })
const text = () => document.querySelector('pre')!.textContent

async function start() {
  show(<Logs />)
  await act(async () => { FakeWS.last.say({ type: 'snapshot', seq: 1, ts: 0, protocol: 1, data: { devices: [], slots: [], jobs: [] } }); FakeWS.last.say(log('doppia')) })
  await waitFor(() => expect(text()).toContain('prima riga'))
}

describe('Logs', () => {
  it('unisce registro e righe in diretta senza ripetizioni', async () => {
    await start()
    act(() => FakeWS.last.say(log('nuova')))
    expect(text()).toBe('prima riga\ndoppia\nnuova')
    expect(FakeWS.last.url).toContain('logs=1')
  })

  it('filtra', async () => {
    await start()
    fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'PRIMA' } })
    expect(text()).toBe('prima riga')
  })

  it('chi scorre verso l’alto smette di seguire, e la posizione resta', async () => {
    await start()
    const pre = document.querySelector('pre')!
    Object.defineProperties(pre, { scrollHeight: { value: 1000 }, clientHeight: { value: 100 } })
    pre.scrollTop = 200
    fireEvent.scroll(pre)
    expect((screen.getByRole('checkbox') as HTMLInputElement).checked).toBe(false)
    act(() => FakeWS.last.say(log('altra')))
    expect(pre.scrollTop).toBe(200)
    fireEvent.click(screen.getByRole('checkbox'))
    expect(pre.scrollTop).toBe(1000)
  })

  it('chiude la connessione uscendo', async () => {
    await start()
    cleanup()
    expect(FakeWS.last.closed).toBe(true)
  })
})

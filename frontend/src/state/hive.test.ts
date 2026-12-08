import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Device, Slot, StateServerMessage } from '../api/types'
import { emptyHive, HiveStore, reduce } from './hive'

const device = (id: string, over: Partial<Device> = {}): Device => ({
  id, kind: 'cpu', name: id, status: 'ok', status_detail: '', backends: [], memory_total_mb: 100, memory_used_mb: 10,
  memory_free_mb: 90, memory_kind: 'system', utilization_percent: 1, measured: {}, extra: {}, ...over,
})
const slot = (id: string, over: Partial<Slot> = {}): Slot => ({
  engines: [],
  id, label: id, task: 'text-generation', status: 'stopped', model: null, model_ref: null, engine: null, device: null,
  progress: 0, step: '', error: '', tok_per_sec: null, endpoint: null, busy: false, job: null, extra: {}, ...over,
})
const snapshot = (seq: number): StateServerMessage => ({
  type: 'snapshot', seq, ts: 0, protocol: 1, data: { devices: [device('cpu')], slots: [slot('llm')], jobs: [] },
})

describe('reduce', () => {
  it('lo snapshot sostituisce tutto e gli eventi sostituiscono l’elemento con lo stesso id', () => {
    let s = reduce(emptyHive, snapshot(5))
    expect(s.link).toBe('online')
    s = reduce(s, { type: 'slot.changed', seq: 6, ts: 0, data: slot('llm', { status: 'running' }) })
    expect(s.slots).toHaveLength(1)
    expect(s.slots[0]?.status).toBe('running')
    s = reduce(s, { type: 'device.updated', seq: 7, ts: 0, data: device('npu0') })
    expect(s.devices.map((d) => d.id)).toEqual(['cpu', 'npu0'])
  })

  it('ignora gli eventi già compresi nello snapshot e i tipi sconosciuti', () => {
    const s = reduce(emptyHive, snapshot(5))
    expect(reduce(s, { type: 'slot.changed', seq: 5, ts: 0, data: slot('llm', { status: 'error' }) })).toBe(s)
    const future = { type: 'futuro', seq: 6, ts: 0, data: {} } as unknown as StateServerMessage
    expect(reduce(s, future).slots).toBe(s.slots)
  })

  it('riparte dallo snapshot anche se il server è ripartito con seq più basso', () => {
    const s = reduce(reduce(emptyHive, snapshot(500)), snapshot(1))
    expect(s.seq).toBe(1)
  })
})

describe('HiveStore', () => {
  class FakeWS {
    static all: FakeWS[] = []
    onmessage: ((e: { data: string }) => void) | null = null
    onclose: ((e: { code: number }) => void) | null = null
    url: string
    constructor(url: string) { this.url = url; FakeWS.all.push(this) }
    close() { this.onclose?.({ code: 1000 }) }
  }
  beforeEach(() => { vi.useFakeTimers(); FakeWS.all = []; vi.stubGlobal('WebSocket', FakeWS) })
  afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals() })

  it('si riconnette quando cade la connessione, e subito dopo un resync', () => {
    const store = new HiveStore()
    store.start()
    FakeWS.all[0]!.onmessage!({ data: JSON.stringify(snapshot(1)) })
    expect(store.get().link).toBe('online')
    FakeWS.all[0]!.onclose!({ code: 1006 })
    expect(store.get().link).toBe('offline')
    expect(store.get().slots).toHaveLength(1)  // i dati vecchi restano visibili
    vi.advanceTimersByTime(1000)
    expect(FakeWS.all).toHaveLength(2)
    FakeWS.all[1]!.onclose!({ code: 1013 })
    vi.advanceTimersByTime(0)
    expect(FakeWS.all).toHaveLength(3)
    store.stop()
  })

  it('non insiste se il server nega l’accesso', () => {
    const store = new HiveStore()
    store.start()
    FakeWS.all[0]!.onclose!({ code: 4401 })
    vi.advanceTimersByTime(60000)
    expect(store.get().link).toBe('denied')
    expect(FakeWS.all).toHaveLength(1)
  })
})

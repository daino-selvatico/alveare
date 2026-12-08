// Stato dell'alveare (dispositivi, slot, job) tenuto aggiornato da /ws/state: protocollo in docs/protocols/state.md.
import { useSyncExternalStore } from 'react'
import { wsUrl } from '../api/client'
import type { Device, Job, Slot, StateServerMessage } from '../api/types'

export type Link = 'connecting' | 'online' | 'offline' | 'denied'

export interface HiveState {
  link: Link
  seq: number
  devices: Device[]
  slots: Slot[]
  jobs: Job[]
}

export const emptyHive: HiveState = { link: 'connecting', seq: 0, devices: [], slots: [], jobs: [] }

function upsert<T extends { id: string }>(rows: T[], row: T): T[] {
  return rows.some((r) => r.id === row.id) ? rows.map((r) => (r.id === row.id ? row : r)) : [...rows, row]
}

export function reduce(state: HiveState, msg: StateServerMessage): HiveState {
  if (msg.type === 'snapshot') {
    return { link: 'online', seq: msg.seq, devices: msg.data.devices, slots: msg.data.slots, jobs: msg.data.jobs }
  }
  if (msg.seq <= state.seq) return state  // già compreso nello snapshot
  const next = { ...state, seq: msg.seq }
  switch (msg.type) {
    case 'device.updated': return { ...next, devices: upsert(state.devices, msg.data) }
    case 'slot.changed': return { ...next, slots: upsert(state.slots, msg.data) }
    case 'job.changed': return { ...next, jobs: upsert(state.jobs, msg.data) }
    case 'job.removed': return { ...next, jobs: state.jobs.filter((j) => j.id !== msg.data.id) }
    default: return next  // log, resync e messaggi futuri non toccano lo stato
  }
}

export class HiveStore {
  private state = emptyHive
  private listeners = new Set<() => void>()
  private ws: WebSocket | null = null
  private timer: ReturnType<typeof setTimeout> | undefined
  private attempt = 0
  private running = false

  get = (): HiveState => this.state

  subscribe = (fn: () => void): (() => void) => {
    this.listeners.add(fn)
    return () => this.listeners.delete(fn)
  }

  private set(next: HiveState) {
    if (next === this.state) return
    this.state = next
    this.listeners.forEach((fn) => fn())
  }

  start(): void {
    if (this.running) return
    this.running = true
    this.open()
  }

  stop(): void {
    this.running = false
    clearTimeout(this.timer)
    const ws = this.ws
    this.ws = null
    ws?.close()
  }

  /** Riconnette subito (es. dopo l'abbinamento o dal pulsante «Riprova»). */
  reconnect = (): void => {
    this.stop()
    this.attempt = 0
    this.start()
  }

  private open() {
    if (typeof WebSocket === 'undefined') return
    const ws = new WebSocket(wsUrl('/ws/state'))
    this.ws = ws
    ws.onmessage = (e) => {
      if (this.ws !== ws) return
      let msg: StateServerMessage
      try { msg = JSON.parse(e.data) } catch { return }
      if (msg.type === 'snapshot') this.attempt = 0
      this.set(reduce(this.state, msg))
    }
    ws.onclose = (e) => {
      if (this.ws !== ws) return
      this.ws = null
      const denied = e.code === 4401 || e.code === 4403
      this.set({ ...this.state, link: denied ? 'denied' : 'offline' })
      if (!this.running || denied) return
      // 1013 = resync: il server chiede di ripartire subito dallo snapshot
      const delay = e.code === 1013 ? 0 : Math.min(1000 * 2 ** this.attempt++, 15000)
      this.timer = setTimeout(() => this.open(), delay)
    }
  }
}

export const hive = new HiveStore()

export function useHive(): HiveState {
  return useSyncExternalStore(hive.subscribe, hive.get)
}

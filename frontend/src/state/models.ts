// Modelli installati: si rileggono all'apertura e quando finisce un'installazione (job su /ws/state).
import { useSyncExternalStore } from 'react'
import { api } from '../api/client'
import type { InstalledModel } from '../api/types'
import { hive } from './hive'

interface ModelsState { models: InstalledModel[]; loading: boolean; failed: boolean }
let state: ModelsState = { models: [], loading: true, failed: false }
const listeners = new Set<() => void>()
const set = (next: ModelsState) => { state = next; listeners.forEach((fn) => fn()) }

export async function reloadModels(): Promise<void> {
  try {
    const models = await api<InstalledModel[]>('/api/v1/models')
    set({ models, loading: false, failed: false })
  } catch { set({ ...state, loading: false, failed: true }) }
}

let started = false
export function startModels(): void {
  if (started) return
  started = true
  let link = hive.get().link
  let done = new Set<string>()
  hive.subscribe(() => {
    const s = hive.get()
    const finished = new Set(s.jobs.filter((j) => (j.kind === 'model.install' || j.kind === 'kernels.build') && !j.active).map((j) => j.id))
    const news = [...finished].some((id) => !done.has(id))
    if ((s.link === 'online' && link !== 'online') || news) void reloadModels()
    link = s.link
    done = finished
  })
  void reloadModels()
}

export function useModels(): ModelsState {
  return useSyncExternalStore((fn) => { listeners.add(fn); return () => listeners.delete(fn) }, () => state)
}

// Navigazione con l'hash dell'URL: funziona anche servendo file statici, dentro la WebView e da link salvati.
import { useSyncExternalStore } from 'react'

export const ROUTES = ['hive', 'chat', 'live', 'audio', 'models', 'worker', 'logs', 'benchmarks', 'settings'] as const
export type Route = (typeof ROUTES)[number]
const ALIASES: Record<string, Route> = { control: 'hive' }  // link della UI precedente

export function parseRoute(hash: string): Route {
  const name = hash.replace(/^#\/?/, '').split(/[/?]/)[0]?.toLowerCase() ?? ''
  if ((ROUTES as readonly string[]).includes(name)) return name as Route
  return ALIASES[name] ?? 'hive'
}

export function navigate(route: Route): void {
  window.location.hash = `#/${route}`
}

const subscribe = (fn: () => void) => {
  window.addEventListener('hashchange', fn)
  return () => window.removeEventListener('hashchange', fn)
}

export function useRoute(): Route {
  return useSyncExternalStore(subscribe, () => parseRoute(window.location.hash))
}

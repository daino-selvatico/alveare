import { useSyncExternalStore } from 'react'

export type ThemeChoice = 'system' | 'light' | 'dark'
const KEY = 'alveare_theme'
const listeners = new Set<() => void>()
const media = typeof window.matchMedia === 'function' ? window.matchMedia('(prefers-color-scheme: light)') : null

function read(): ThemeChoice {
  try {
    const v = localStorage.getItem(KEY)
    return v === 'light' || v === 'dark' ? v : 'system'
  } catch { return 'system' }
}

let choice = read()

export function applyTheme(): void {
  const light = choice === 'system' ? Boolean(media?.matches) : choice === 'light'
  document.documentElement.setAttribute('data-theme', light ? 'light' : 'dark')
}

media?.addEventListener?.('change', applyTheme)

export function setTheme(next: ThemeChoice): void {
  choice = next
  try { localStorage.setItem(KEY, next) } catch { /* vale solo per questa visita */ }
  applyTheme()
  listeners.forEach((fn) => fn())
}

export function useTheme(): ThemeChoice {
  return useSyncExternalStore((fn) => { listeners.add(fn); return () => listeners.delete(fn) }, () => choice)
}

// Client delle API di alveare: un solo punto per URL, token ed errori.
import { nativeToken } from '../native'

const TOKEN_KEY = 'alveare_token'

export const apiBase: string = import.meta.env.DEV && import.meta.env.VITE_API_BASE
  ? import.meta.env.VITE_API_BASE
  : window.location.origin

export function getToken(): string | null {
  const fromApp = nativeToken()
  if (fromApp) return fromApp
  try { return localStorage.getItem(TOKEN_KEY) } catch { return null }
}

export function setToken(token: string | null): void {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token)
    else localStorage.removeItem(TOKEN_KEY)
  } catch { /* archivio del browser non disponibile: il token vale solo se salvato */ }
}

export class ApiFailure extends Error {
  status: number
  reasons: string[]
  constructor(status: number, message: string, reasons: string[] = []) {
    super(message)
    this.name = 'ApiFailure'
    this.status = status
    this.reasons = reasons
  }
}

function errorText(detail: unknown, fallback: string): string {
  if (typeof detail === 'string' && detail) return detail
  if (Array.isArray(detail)) return detail.map((d) => d?.msg ?? String(d)).join('; ')  // errori di validazione
  return fallback
}

export async function api<T>(path: string, init: { method?: string; body?: unknown; signal?: AbortSignal } = {}): Promise<T> {
  const headers: Record<string, string> = {}
  const token = getToken()
  if (token) headers.Authorization = `Bearer ${token}`
  if (init.body !== undefined) headers['Content-Type'] = 'application/json'
  let res: Response
  try {
    res = await fetch(`${apiBase}${path}`, {
      method: init.method ?? 'GET', headers, signal: init.signal,
      body: init.body === undefined ? undefined : JSON.stringify(init.body),
    })
  } catch (e) {
    if (e instanceof DOMException && e.name === 'AbortError') throw e
    throw new ApiFailure(0, 'network')
  }
  const data = await res.json().catch(() => null)
  if (!res.ok) throw new ApiFailure(res.status, errorText(data?.detail, `HTTP ${res.status}`), data?.reasons ?? [])
  return data as T
}

export function wsUrl(path: string, params: Record<string, string> = {}): string {
  const url = new URL(path, apiBase)
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
  for (const [k, v] of Object.entries(params)) url.searchParams.set(k, v)
  const token = getToken()
  if (token) url.searchParams.set('token', token)  // i browser non permettono header sui WebSocket
  return url.toString()
}

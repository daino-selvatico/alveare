import { useSyncExternalStore } from 'react'
import { ApiFailure } from '../api/client'
import { useT } from '../i18n'

interface Toast { id: number; kind: 'ok' | 'error'; text: string; reasons: string[] }
let toasts: Toast[] = []
let nextId = 1
const listeners = new Set<() => void>()
const emit = (next: Toast[]) => { toasts = next; listeners.forEach((fn) => fn()) }

export function dismiss(id: number): void { emit(toasts.filter((x) => x.id !== id)) }

export function notify(kind: Toast['kind'], text: string, reasons: string[] = []): void {
  const id = nextId++
  emit([...toasts.slice(-2), { id, kind, text, reasons }])
  setTimeout(() => dismiss(id), kind === 'ok' ? 4000 : 10000)
}

/** Errore di una chiamata, con i motivi che dà il server. */
export function notifyError(e: unknown, t: (k: string) => string): void {
  if (e instanceof ApiFailure) {
    if (e.status === 0) notify('error', t('errors.network'))
    else if (e.status === 401 || e.status === 403) notify('error', t('errors.forbidden'))
    else notify('error', e.message, e.reasons)
  } else notify('error', e instanceof Error ? e.message : String(e))
}

export function Toasts() {
  const t = useT().t
  const list = useSyncExternalStore((fn) => { listeners.add(fn); return () => listeners.delete(fn) }, () => toasts)
  return (
    <div className="toasts" role="status" aria-live="polite">
      {list.map((x) => (
        <div key={x.id} className={`toast toast-${x.kind}`}>
          <div>
            <p>{x.text}</p>
            {x.reasons.length > 0 && <ul>{x.reasons.map((r) => <li key={r}>{r}</li>)}</ul>}
          </div>
          <button type="button" className="icon-btn" aria-label={t('common.dismiss')} onClick={() => dismiss(x.id)}>×</button>
        </div>
      ))}
    </div>
  )
}

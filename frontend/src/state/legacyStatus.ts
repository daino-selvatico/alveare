// Stato nel formato vecchio (/api/status, /api/models): serve solo alle viste non ancora rifatte. Sparisce con loro.
import { useCallback, useEffect, useState } from 'react'
import { api } from '../api/client'

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Loose = any

export function useLegacyStatus(active: boolean) {
  const [status, setStatus] = useState<Loose>(null)
  const [models, setModels] = useState<Loose[]>([])
  const [modelsLoading, setModelsLoading] = useState(true)
  const refresh = useCallback(() => {
    api<Loose>('/api/status').then(setStatus).catch(() => {})
    api<Loose[]>('/api/models').then((m) => setModels(m ?? [])).catch(() => {}).finally(() => setModelsLoading(false))
  }, [])
  useEffect(() => {
    if (!active) return
    refresh()
    const poll = () => { if (document.visibilityState !== 'hidden') api<Loose>('/api/status').then(setStatus).catch(() => {}) }
    const timer = setInterval(poll, 3000)
    document.addEventListener('visibilitychange', poll)
    return () => { clearInterval(timer); document.removeEventListener('visibilitychange', poll) }
  }, [active, refresh])
  return { status, models, modelsLoading, refresh }
}

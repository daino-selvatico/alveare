// Log del server in diretta: prima il registro già scritto, poi le righe nuove da /ws/state?logs=1.
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { api, wsUrl } from '../api/client'
import type { StateServerMessage } from '../api/types'
import { useT } from '../i18n'

const MAX = 2000

export default function Logs() {
  const { t } = useT()
  const [lines, setLines] = useState<string[]>([])
  const [follow, setFollow] = useState(true)
  const [filter, setFilter] = useState('')
  const [online, setOnline] = useState(true)
  const box = useRef<HTMLPreElement>(null)

  useEffect(() => {
    let ws: WebSocket | null = null
    let timer: ReturnType<typeof setTimeout>
    let over = false
    function open() {
      let pending: string[] | null = []  // righe arrivate mentre si legge il registro
      ws = new WebSocket(wsUrl('/ws/state', { logs: '1' }))
      ws.onmessage = (e) => {
        const msg = JSON.parse(e.data) as StateServerMessage
        if (msg.type === 'snapshot') {
          setOnline(true)
          api<{ logs: string[] }>('/api/logs').then(({ logs }) => {
            if (over) return
            const recent = new Set(logs.slice(-200))
            setLines([...logs, ...(pending ?? []).filter((l) => !recent.has(l))].slice(-MAX))
            pending = null
          }).catch(() => setOnline(false))
        } else if (msg.type === 'log') {
          const line = msg.data.line
          if (pending) pending.push(line)
          else setLines((old) => [...old, line].slice(-MAX))
        }
      }
      ws.onclose = () => {
        if (over) return
        setOnline(false)
        timer = setTimeout(open, 3000)
      }
    }
    open()
    return () => { over = true; clearTimeout(timer); ws?.close() }
  }, [])

  const shown = filter ? lines.filter((l) => l.toLowerCase().includes(filter.toLowerCase())) : lines
  useLayoutEffect(() => {
    if (follow && box.current) box.current.scrollTop = box.current.scrollHeight
  }, [shown.length, lines, follow])

  return (
    <div className="page page-fill">
      <header className="page-head"><h1>{t('route.logs')}</h1>
        <div className="row tight">
          <label className="check"><input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} />{t('logs.follow')}</label>
          <button type="button" className="btn" onClick={() => void navigator.clipboard?.writeText(shown.join('\n'))}>{t('logs.copy')}</button>
        </div>
      </header>
      <input type="search" aria-label={t('logs.filter')} placeholder={t('logs.filter')} value={filter} onChange={(e) => setFilter(e.target.value)} />
      {!online && <p className="problem">{t('shell.offline')}</p>}
      {/* chi scorre verso l'alto vuole leggere: si smette di seguire finché non torna in fondo */}
      <pre ref={box} className="log" tabIndex={0} aria-label={t('route.logs')}
        onScroll={(e) => { const el = e.currentTarget; const bottom = el.scrollHeight - el.scrollTop - el.clientHeight < 40; if (bottom !== follow) setFollow(bottom) }}>
        {shown.length > 0 ? shown.join('\n') : t('logs.empty')}
      </pre>
    </div>
  )
}

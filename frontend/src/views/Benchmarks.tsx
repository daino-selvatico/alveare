import { useEffect, useState } from 'react'
import { api } from '../api/client'
import type { BenchmarkResult } from '../api/types'
import { useT } from '../i18n'

export default function Benchmarks() {
  const { t, language } = useT()
  const [rows, setRows] = useState<BenchmarkResult[] | 'failed' | null>(null)
  const [model, setModel] = useState('')
  useEffect(() => { api<BenchmarkResult[]>('/api/v1/benchmarks').then(setRows).catch(() => setRows('failed')) }, [])
  const num = (n: number | null | undefined) => (n == null ? '' : n.toLocaleString(language, { maximumFractionDigits: 1 }))
  const list = Array.isArray(rows) ? rows : []
  const models = [...new Set(list.map((r) => r.model))].sort()
  const shown = list.filter((r) => !model || r.model === model)
  return (
    <div className="page">
      <header className="page-head"><h1>{t('route.benchmarks')}</h1>
        {models.length > 1 && <select className="auto" aria-label={t('hive.model')} value={model} onChange={(e) => setModel(e.target.value)}><option value="">{t('bench.all')}</option>{models.map((m) => <option key={m}>{m}</option>)}</select>}
      </header>
      {rows === null && <p className="hint">{t('common.loading')}</p>}
      {rows === 'failed' && <p className="problem">{t('errors.network')}</p>}
      {Array.isArray(rows) && rows.length === 0 && <p className="hint">{t('bench.none')}</p>}
      {shown.map((r) => (
        <section key={r.id} className="bench">
          <h2>{r.model} <span className="hint">{r.tag}</span></h2>
          <p className="hint">{r.started}{r.tools ? `. ${t('bench.tools', { score: r.tools })}` : ''}{r.code ? `. ${t('bench.code', { score: r.code })}` : ''}</p>
          {r.contexts.length > 0 && (
            <div className="scroll"><table>
              <thead><tr><th scope="col">{t('bench.ctx')}</th><th scope="col">{t('bench.prefill')}</th><th scope="col">{t('bench.decode')}</th><th scope="col">{t('bench.needles')}</th></tr></thead>
              <tbody>{r.contexts.map((c, i) => <tr key={i}><th scope="row">{Math.round(c.ctx / 1024)}k</th><td>{num(c.prefill_tps)}</td><td>{num(c.decode_tps)}</td><td>{c.needles}</td></tr>)}</tbody>
            </table></div>
          )}
        </section>
      ))}
    </div>
  )
}

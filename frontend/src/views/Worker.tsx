// Operaio: il modello locale a cui si delegano lavori di programmazione, e i lavori delegati.
import { useCallback, useEffect, useState, type FormEvent } from 'react'
import { api, ApiFailure } from '../api/client'
import type { Delegation, WorkerStatus } from '../api/types'
import { useT } from '../i18n'
import { useHive } from '../state/hive'
import { Dialog } from '../ui/Dialog'
import { notify, notifyError } from '../ui/toast'

function Job({ job }: { job: Delegation }) {
  const { t, language } = useT()
  const [open, setOpen] = useState(false)
  return (
    <li className="model">
      <button type="button" className="model-head" aria-expanded={open} onClick={() => setOpen(!open)}>
        <span className="model-name clamp">{job.task}</span>
        <span className="tag">{t(`worker.state.${job.status}`)}</span>
      </button>
      {open && (
        <div className="model-body">
          <p className="prewrap">{job.task}</p>
          <dl className="facts">
            <dt>{t('worker.repo')}</dt><dd>{job.repo}</dd>
            {job.branch && <><dt>{t('worker.branch')}</dt><dd>{job.branch}</dd></>}
            <dt>{t('worker.started')}</dt><dd>{new Date(job.created * 1000).toLocaleString(language)}</dd>
            <dt>{t('worker.duration')}</dt><dd>{t('worker.seconds', { n: Math.round(job.elapsed_s) })}</dd>
          </dl>
          {job.error && <p className="problem prewrap">{job.error}</p>}
          {job.summary && <p className="prewrap">{job.summary}</p>}
          {job.diff && <details><summary>{t('worker.changes')} <span className="hint">{job.diffstat.trim().split('\n').at(-1)}</span></summary><pre className="log">{job.diff}</pre></details>}
        </div>
      )}
    </li>
  )
}

export default function Worker() {
  const { t, language } = useT()
  const hive = useHive()
  const [status, setStatus] = useState<WorkerStatus | null>(null)
  const [jobs, setJobs] = useState<Delegation[] | 'denied' | null>(null)
  const [adding, setAdding] = useState(false)
  const [profile, setProfile] = useState('')

  // si rilegge quando lo stato in diretta dice che qualcosa è cambiato
  const slot = hive.slots.find((s) => s.id === 'operaio')
  const beat = [slot?.status, slot?.busy, slot?.model, ...hive.jobs.filter((j) => j.kind === 'delegation').map((j) => j.id + j.status)].join()
  const load = useCallback(() => {
    api<WorkerStatus>('/api/worker/status').then(setStatus).catch(() => {})
    api<Delegation[]>('/api/delegate').then((l) => setJobs([...l].sort((a, b) => b.created - a.created)))
      .catch((e) => { if (e instanceof ApiFailure && (e.status === 403 || e.status === 401)) setJobs('denied') })
  }, [])
  useEffect(load, [load, beat])

  const state = slot?.status ?? status?.status
  const active = state === 'running' || state === 'starting'
  async function act(path: string, body?: unknown) {
    try { await api(path, { method: 'POST', body }); load() } catch (e) { notifyError(e, t) }
  }
  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    const f = new FormData(e.currentTarget)
    try {
      await api('/api/delegate', { method: 'POST', body: { task: String(f.get('task')).trim(), repo: String(f.get('repo')).trim() } })
      setAdding(false)
      notify('ok', t('worker.sent'))
      load()
    } catch (err) { notifyError(err, t) }
  }
  const speed = status?.last_timings?.predicted_per_second
  const profiles = Object.keys(status?.profiles ?? {})
  return (
    <div className="page">
      <header className="page-head"><h1>{t('route.worker')}</h1>
        {jobs !== 'denied' && <button type="button" className="btn btn-main" onClick={() => setAdding(true)}>{t('worker.delegate')}</button>}
      </header>
      <p className="lead">{t('worker.intro')}</p>
      {status && state && (
        <section className={`worker ${active ? 'worker-on' : ''}`}>
          <div>
            <p><strong>{t(`status.${state}`)}</strong>{status.busy ? `, ${t('worker.busy')}` : ''}</p>
            <p className="hint">{status.model}{typeof speed === 'number' ? `, ${speed.toLocaleString(language, { maximumFractionDigits: 0 })} tok/s` : ''}</p>
            {state === 'starting' && <><progress aria-label={t('status.starting')} /><p className="hint">{t('worker.slow')}</p></>}
            {status.last_error && <p className="problem">{status.last_error}</p>}
          </div>
          {jobs !== 'denied' && (
            <div className="row tight">
              {!active && profiles.length > 1 && <label>{t('worker.profile')}<select value={profile || profiles[0]} onChange={(e) => setProfile(e.target.value)}>{profiles.map((p) => <option key={p}>{p}</option>)}</select></label>}
              {active
                ? <button type="button" className="btn" disabled={status.busy} onClick={() => act('/api/worker/stop')}>{t('hive.unload')}</button>
                : <button type="button" className="btn" onClick={() => act('/api/worker/start', { profile: profile || profiles[0] })}>{t('hive.load_action')}</button>}
            </div>
          )}
        </section>
      )}
      <h2>{t('worker.jobs')}</h2>
      {jobs === 'denied' ? <p className="hint">{t('errors.forbidden')}</p>
        : jobs === null ? <p className="hint">{t('common.loading')}</p>
          : jobs.length === 0 ? <p className="hint">{t('worker.none')}</p>
            : <ul className="models">{jobs.map((j) => <Job key={j.id} job={j} />)}</ul>}
      {adding && (
        <Dialog title={t('worker.delegate')} onClose={() => setAdding(false)}>
          <form className="form wide" onSubmit={submit}>
            <p className="hint">{t('worker.delegateText')}</p>
            <label>{t('worker.task')}<textarea name="task" rows={6} required /></label>
            <label>{t('worker.repo')}<input name="repo" required placeholder="/home/…/progetto" /></label>
            <button className="btn btn-main">{t('worker.send')}</button>
          </form>
        </Dialog>
      )}
    </div>
  )
}

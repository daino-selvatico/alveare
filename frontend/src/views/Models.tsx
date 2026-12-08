import { useEffect, useState, type FormEvent } from 'react'
import { api } from '../api/client'
import type { CatalogEntry, InstalledModel, ModelPlacements } from '../api/types'
import { useT } from '../i18n'
import { useHive } from '../state/hive'
import { reloadModels, useModels } from '../state/models'
import { Dialog } from '../ui/Dialog'
import { gb } from '../ui/format'
import { notify, notifyError } from '../ui/toast'

const TASKS = ['text-generation', 'speech-to-text', 'text-to-speech'] as const

function Places({ model }: { model: InstalledModel }) {
  const { t, language } = useT()
  const [places, setPlaces] = useState<ModelPlacements | null>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    api<ModelPlacements>(`/api/v1/models/${encodeURIComponent(model.id)}/placements`).then(setPlaces).catch(() => setFailed(true))
  }, [model.id])
  if (failed) return <p className="problem">{t('errors.network')}</p>
  if (!places) return <p className="hint">{t('common.loading')}</p>
  return (
    <ul className="places">
      {places.placements.map((p) => (
        <li key={p.device} className={`kind-${p.kind} ${p.possible ? '' : 'off'}`}>
          <strong>{t(`kind.${p.kind}`)}</strong>{' '}
          {p.possible ? (p.memory_needed_mb ? t('models.needs', { size: gb(p.memory_needed_mb, language) }) : t('models.ok')) : ''}
          {p.reasons.length > 0 && <span className="hint"> {p.reasons.join('; ')}</span>}
        </li>
      ))}
    </ul>
  )
}

function ModelRow({ model }: { model: InstalledModel }) {
  const { t, language } = useT()
  const { slots } = useHive()
  const [open, setOpen] = useState(false)
  const [ask, setAsk] = useState<'delete' | 'kernels' | null>(null)
  const used = slots.find((s) => s.model === model.id && (s.status === 'running' || s.status === 'starting'))

  async function remove() {
    setAsk(null)
    try {
      await api(`/api/v1/models/${encodeURIComponent(model.id)}`, { method: 'DELETE' })
      notify('ok', t('models.deleted', { name: model.name }))
    } catch (e) { notifyError(e, t) }
    void reloadModels()
  }
  async function build(device: string) {
    setAsk(null)
    try {
      await api('/api/control/build-kernels', { method: 'POST', body: { model: model.id, device } })
      notify('ok', t('models.building', { name: model.name }))
    } catch (e) { notifyError(e, t) }
  }
  return (
    <li className="model">
      <button type="button" className="model-head" aria-expanded={open} onClick={() => setOpen(!open)}>
        <span className="model-name">{model.name}</span>
        {used && <span className="tag">{t('models.inUse')}</span>}
        <span className="model-size">{model.size_mb > 0 ? gb(model.size_mb, language) : t('models.sizeUnknown')}</span>
      </button>
      {open && (
        <div className="model-body">
          {model.description && <p>{model.description}</p>}
          <Places model={model} />
          <p className="path">{model.path}</p>
          <div className="row">
            {model.source === 'alveare-weights' && model.engine === 'alveare' && <button type="button" className="btn" onClick={() => setAsk('kernels')}>{t('models.buildKernels')}</button>}
            {model.source === 'alveare-weights' && <button type="button" className="btn btn-danger-quiet" disabled={Boolean(used)} onClick={() => setAsk('delete')}>{t('models.delete')}</button>}
          </div>
        </div>
      )}
      {ask === 'delete' && (
        <Dialog title={t('models.deleteTitle', { name: model.name })} onClose={() => setAsk(null)}>
          <p>{t('models.deleteText')}</p>
          <p className="path">{model.path}</p>
          <div className="row"><button type="button" className="btn" onClick={() => setAsk(null)}>{t('common.cancel')}</button><button type="button" className="btn btn-danger" onClick={remove}>{t('models.delete')}</button></div>
        </Dialog>
      )}
      {ask === 'kernels' && (
        <Dialog title={t('models.buildKernels')} onClose={() => setAsk(null)}>
          <p>{t('models.buildText')}</p>
          <div className="row">
            {/* nomi del costruttore di kernel, non dispositivi: npu = xclbin, gpu = shader Vulkan */}
            <button type="button" className="btn btn-main" onClick={() => build('npu')}>{t('kind.npu')}</button>
            <button type="button" className="btn" onClick={() => build('gpu')}>{t('kind.igpu')}</button>
          </div>
        </Dialog>
      )}
    </li>
  )
}

function InstallForm({ onDone }: { onDone: () => void }) {
  const { t } = useT()
  const [catalog, setCatalog] = useState<CatalogEntry[] | null>(null)
  const [manual, setManual] = useState(false)
  const [sending, setSending] = useState(false)
  useEffect(() => { api<CatalogEntry[]>('/api/v1/catalog').then(setCatalog).catch((e) => { notifyError(e, t); setCatalog([]) }) }, [t])

  async function install(body: Record<string, unknown>) {
    setSending(true)
    try {
      await api('/api/v1/models', { method: 'POST', body })
      onDone()
    } catch (e) { notifyError(e, t) } finally { setSending(false) }
  }
  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    const f = new FormData(e.currentTarget)
    const v = (k: string) => String(f.get(k) ?? '').trim()
    void install({ alias: v('alias'), arch: v('arch'), source_type: 'local', local_gguf_path: v('path'), custom_script: v('script') || null })
  }
  const archs = [...new Set((catalog ?? []).map((c) => c.arch))]
  if (!catalog) return <p className="hint">{t('common.loading')}</p>
  if (manual) return (
    <form className="form" onSubmit={submit}>
      <label>{t('models.ggufPath')}<input name="path" required pattern=".*\.gguf" placeholder="/percorso/modello.gguf" /></label>
      <label>{t('models.alias')}<input name="alias" required pattern="[a-zA-Z0-9_\-]+" /></label>
      <label>{t('models.arch')}<select name="arch">{[...archs, 'custom'].map((a) => <option key={a}>{a}</option>)}</select></label>
      <label>{t('models.script')}<input name="script" /></label>
      <div className="row"><button type="button" className="btn" onClick={() => setManual(false)}>{t('common.back')}</button><button className="btn btn-main" disabled={sending}>{t('models.install')}</button></div>
    </form>
  )
  return <>
    <ul className="catalog">
      {catalog.map((c) => (
        <li key={c.id}>
          <div><strong>{c.name}</strong> <span className="hint">{c.size_approx}</span><p>{c.description}</p></div>
          {c.installed
            ? <span className="tag">{t('models.installed')}</span>
            : <button type="button" className="btn btn-main" disabled={sending} aria-label={`${t('models.install')} ${c.name}`}
                onClick={() => install({ alias: c.id, arch: c.arch, source_type: 'auto', url_or_repo: c.default_url, filename: c.filename || null })}>{t('models.install')}</button>}
        </li>
      ))}
    </ul>
    <button type="button" className="link" onClick={() => setManual(true)}>{t('models.fromFile')}</button>
  </>
}

export default function Models() {
  const { t } = useT()
  const { models, loading, failed } = useModels()
  const [adding, setAdding] = useState(false)
  return (
    <div className="page">
      <header className="page-head"><h1>{t('route.models')}</h1><button type="button" className="btn btn-main" onClick={() => setAdding(true)}>{t('models.add')}</button></header>
      {failed && <p className="problem">{t('errors.network')} <button type="button" className="link" onClick={() => void reloadModels()}>{t('common.retry')}</button></p>}
      {loading && <p className="hint">{t('common.loading')}</p>}
      {!loading && !failed && models.length === 0 && <p className="hint">{t('models.none')}</p>}
      {TASKS.map((task) => {
        const rows = models.filter((m) => m.task === task)
        return rows.length > 0 && <section key={task}><h2>{t(`task.${task}`)}</h2><ul className="models">{rows.map((m) => <ModelRow key={m.id} model={m} />)}</ul></section>
      })}
      {adding && <Dialog title={t('models.add')} onClose={() => setAdding(false)}><InstallForm onDone={() => setAdding(false)} /></Dialog>}
    </div>
  )
}

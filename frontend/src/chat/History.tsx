import { useState, type ChangeEvent } from 'react'
import { useT } from '../i18n'
import { Dialog } from '../ui/Dialog'
import { notify } from '../ui/toast'
import { clearAll, exportChats, find, importChats, open, remove, rename, useChat } from './store'

export function History({ onPick }: { onPick: () => void }) {
  const { t } = useT()
  const { list, activeId, busyId } = useChat()
  const [query, setQuery] = useState('')
  const [menu, setMenu] = useState<string | null>(null)
  const [wipe, setWipe] = useState(false)
  const q = query.toLowerCase()
  const shown = q ? list.filter((c) => c.title.toLowerCase().includes(q) || c.messages.some((m) => m.content.toLowerCase().includes(q))) : list
  const target = find(menu)

  async function load(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    if (importChats(await file.text())) notify('ok', t('talk.imported'))
    else notify('error', t('talk.importBad'))
  }
  return (
    <div className="history">
      <button type="button" className="btn btn-main" onClick={() => { open(null); onPick() }}>{t('talk.new')}</button>
      <input type="search" aria-label={t('talk.search')} placeholder={t('talk.search')} value={query} onChange={(e) => setQuery(e.target.value)} />
      <ul>
        {shown.map((c) => (
          <li key={c.id} className={c.id === activeId ? 'on' : ''}>
            <button type="button" className="title" aria-current={c.id === activeId || undefined} onClick={() => { open(c.id); onPick() }}>{c.title}{c.id === busyId ? ' …' : ''}</button>
            <button type="button" className="icon-btn" aria-label={t('talk.manage', { title: c.title })} onClick={() => setMenu(c.id)}>⋯</button>
          </li>
        ))}
        {shown.length === 0 && <li className="hint">{t(q ? 'talk.notFound' : 'talk.noChats')}</li>}
      </ul>
      <div className="history-foot">
        <button type="button" className="quiet" onClick={() => exportChats()} disabled={list.length === 0}>{t('talk.export')}</button>
        <label className="quiet">{t('talk.import')}<input type="file" accept="application/json,.json" className="sr" onChange={load} /></label>
        <button type="button" className="quiet" onClick={() => setWipe(true)} disabled={list.length === 0}>{t('talk.clear')}</button>
      </div>
      {target && (
        <Dialog title={target.title} onClose={() => setMenu(null)}>
          <form className="form wide" onSubmit={(e) => { e.preventDefault(); rename(target.id, String(new FormData(e.currentTarget).get('title'))); setMenu(null) }}>
            <label>{t('talk.title')}<input name="title" defaultValue={target.title} required /></label>
            <div className="row">
              <button className="btn btn-main">{t('talk.rename')}</button>
              <button type="button" className="btn" onClick={() => { exportChats(target); setMenu(null) }}>{t('talk.export')}</button>
              <button type="button" className="btn btn-danger-quiet" onClick={() => { remove(target.id); setMenu(null) }}>{t('talk.delete')}</button>
            </div>
          </form>
        </Dialog>
      )}
      {wipe && (
        <Dialog title={t('talk.clearTitle')} onClose={() => setWipe(false)}>
          <p>{t('talk.clearText')}</p>
          <div className="row"><button type="button" className="btn" onClick={() => setWipe(false)}>{t('common.cancel')}</button><button type="button" className="btn btn-danger" onClick={() => { clearAll(); setWipe(false) }}>{t('talk.delete')}</button></div>
        </Dialog>
      )}
    </div>
  )
}

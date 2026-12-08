import { useEffect, useLayoutEffect, useRef, useState, type DragEvent } from 'react'
import { History as HistoryIcon, Mic, Paperclip, Send, SlidersHorizontal, Square } from 'lucide-react'
import { apiBase, getToken } from '../api/client'
import { MicError, record, type Recorder } from '../audio/pcm'
import { ChatSettings } from '../chat/ChatSettings'
import { pdfText, readFile } from '../chat/files'
import { History } from '../chat/History'
import { CopyButton, Markdown } from '../chat/Markdown'
import { configure, find, globalSettings, retry, saveAsDefault, send, stop, useChat, type Target } from '../chat/store'
import { splitThinking } from '../chat/stream'
import type { Attachment, Message } from '../chat/types'
import { useT } from '../i18n'
import { useHive } from '../state/hive'
import { useModels } from '../state/models'
import { navigate } from '../state/route'
import { Dialog } from '../ui/Dialog'
import { notify, notifyError } from '../ui/toast'

function Bubble({ msg, live, onRetry }: { msg: Message; live: boolean; onRetry?: () => void }) {
  const { t, language } = useT()
  const parts = msg.role === 'assistant' && !msg.thinking ? splitThinking(msg.content) : { thinking: msg.thinking ?? '', text: msg.content }
  if (msg.role === 'user') {
    return (
      <li className="msg msg-user">
        {msg.attachments?.map((a) => a.category === 'image' && a.url ? <img key={a.id} src={a.url} alt={a.name} /> : a.category === 'audio' && a.url ? <audio key={a.id} controls src={a.url} /> : <span key={a.id} className="tag">{a.name}</span>)}
        {(msg.displayText ?? (msg.attachments?.length ? '' : msg.content)) && <p className="prewrap">{msg.displayText ?? msg.content}</p>}
      </li>
    )
  }
  return (
    <li className="msg msg-ai">
      {parts.thinking && <details className="thinking" open={live && !parts.text}><summary>{t(live && !parts.text ? 'talk.thinking' : 'talk.thought')}</summary><p className="prewrap">{parts.thinking}</p></details>}
      {parts.text && <Markdown text={parts.text} />}
      {live && !parts.text && !parts.thinking && <p className="hint" role="status">{t('talk.waiting')}</p>}
      {msg.error && <p className="problem">{msg.error === 'network' ? t('errors.network') : msg.error}</p>}
      {!live && (
        <div className="msg-foot">
          {parts.text && <CopyButton text={() => parts.text} />}
          {onRetry && <button type="button" className="quiet" onClick={onRetry}>{t('talk.retry')}</button>}
          {msg.tps ? <span className="hint">{msg.tps.toLocaleString(language, { maximumFractionDigits: 1 })} tok/s</span> : null}
        </div>
      )}
    </li>
  )
}

function PdfPages({ file, onDone }: { file: Attachment; onDone: (a?: Attachment) => void }) {
  const { t } = useT()
  return (
    <Dialog title={file.name} onClose={() => onDone()}>
      <form className="form wide" onSubmit={async (e) => {
        e.preventDefault()
        const pages = String(new FormData(e.currentTarget).get('pages')).trim()
        onDone({ ...file, pages, textData: await pdfText(file.pdfData!, pages) })
      }}>
        <label>{t('talk.pages', { n: file.pdfData!.numPages })}<input name="pages" defaultValue={file.pages} placeholder="1-3, 5" /></label>
        <details><summary>{t('talk.preview')}</summary><pre className="log">{file.textData}</pre></details>
        <button className="btn btn-main">{t('talk.usePages')}</button>
      </form>
    </Dialog>
  )
}

export default function Chat() {
  const { t } = useT()
  const { slots, link } = useHive()
  const { models } = useModels()
  const { activeId, busyId } = useChat()
  const conv = find(activeId)
  const [text, setText] = useState('')
  const [files, setFiles] = useState<Attachment[]>([])
  const [reading, setReading] = useState(0)
  const [drag, setDrag] = useState(false)
  const [panel, setPanel] = useState<'settings' | 'history' | null>(null)
  const [pdf, setPdf] = useState<Attachment | null>(null)
  const [rec, setRec] = useState<'off' | 'on' | 'busy'>('off')
  const [choice, setChoice] = useState<Target>('llm')
  const recorder = useRef<Recorder | null>(null)
  const box = useRef<HTMLDivElement>(null)
  const follow = useRef(true)
  const input = useRef<HTMLTextAreaElement>(null)

  const llm = slots.find((s) => s.id === 'llm')
  const worker = slots.find((s) => s.id === 'operaio')
  const target: Target = choice === 'operaio' && worker ? 'operaio' : 'llm'
  // l'operaio si accende da solo alla prima domanda, il modello di conversazione no
  const ready = link === 'online' && (target === 'operaio' || llm?.status === 'running')
  const model = llm?.model ?? llm?.model_ref ?? ''
  const name = (id: string | null | undefined) => models.find((m) => m.id === id)?.name ?? id ?? ''
  const messages = conv?.messages ?? []
  const last = messages.at(-1)
  const busy = busyId !== null

  useLayoutEffect(() => {
    if (follow.current && box.current) box.current.scrollTop = box.current.scrollHeight
  }, [messages, last?.content, last?.thinking])
  useEffect(() => { input.current?.focus({ preventScroll: true }) }, [activeId])
  useLayoutEffect(() => { follow.current = true; if (box.current) box.current.scrollTop = box.current.scrollHeight }, [activeId])
  useLayoutEffect(() => {
    const el = input.current
    if (el) { el.style.height = 'auto'; el.style.height = `${Math.min(el.scrollHeight, 220)}px` }
  }, [text])
  useEffect(() => () => { void recorder.current?.cancel() }, [])
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && busy && !document.querySelector('dialog[open]')) stop()
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [busy])

  async function add(list: FileList | null) {
    for (const file of Array.from(list ?? [])) {
      setReading((n) => n + 1)
      try { const a = await readFile(file); setFiles((old) => [...old, a]) }
      catch { notify('error', t('talk.badFile', { name: file.name })) }
      finally { setReading((n) => n - 1) }
    }
  }
  function submit() {
    if (!ready || busy || reading > 0 || (!text.trim() && files.length === 0)) return
    follow.current = true
    void send(text, files, target, model)
    setText('')
    setFiles([])
  }
  async function toggleMic() {
    if (rec === 'busy') return
    try {
      if (rec === 'off') { recorder.current = await record(); setRec('on'); return }
      setRec('busy')
      const wav = await recorder.current!.finish()
      recorder.current = null
      const form = new FormData()
      form.append('file', wav, 'voce.wav')
      const token = getToken()
      const res = await fetch(`${apiBase}/v1/audio/transcriptions`, { method: 'POST', body: form, headers: token ? { Authorization: `Bearer ${token}` } : {} })
      const data = await res.json().catch(() => null)
      if (!res.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : `HTTP ${res.status}`)
      if (data?.text?.trim()) setText((old) => (old ? `${old} ` : '') + data.text.trim())
    } catch (e) {
      if (e instanceof MicError) notify('error', t(`mic.${e.kind}`))
      else notifyError(e, t)
    }
    setRec('off')
    input.current?.focus()
  }
  const drop = (e: DragEvent) => { e.preventDefault(); setDrag(false); void add(e.dataTransfer.files) }

  return (
    <div className="chat" onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDrag(false) }} onDrop={drop} data-drag={drag || undefined}>
      <aside className="chat-side" aria-label={t('talk.history')}><History onPick={() => input.current?.focus()} /></aside>
      <section className="chat-main" aria-label={t('route.chat')}>
        <header className="chat-head">
          <button type="button" className="icon-btn only-small" aria-label={t('talk.history')} onClick={() => setPanel('history')}><HistoryIcon size={20} aria-hidden="true" /></button>
          <select aria-label={t('talk.with')} value={target} onChange={(e) => setChoice(e.target.value as Target)} disabled={busy}>
            <option value="llm">{model ? name(model) : t('slot.llm')}</option>
            {worker && <option value="operaio">{t('slot.operaio')}: {name(worker.model ?? worker.model_ref)}</option>}
          </select>
          <button type="button" className="icon-btn" aria-label={t('talk.settings')} onClick={() => setPanel('settings')}><SlidersHorizontal size={20} aria-hidden="true" /></button>
        </header>
        <div className="chat-scroll" ref={box} onScroll={(e) => { const el = e.currentTarget; follow.current = el.scrollHeight - el.scrollTop - el.clientHeight < 60 }}>
          {messages.length === 0
            ? <p className="chat-empty">{t('talk.start')}</p>
            : <ul className="msgs">{messages.map((m, i) => <Bubble key={i} msg={m} live={busyId === activeId && i === messages.length - 1} onRetry={!busy && ready && i === messages.length - 1 && m.role === 'assistant' ? () => void retry(target, model) : undefined} />)}</ul>}
        </div>
        <form className="composer" onSubmit={(e) => { e.preventDefault(); submit() }}>
          {link === 'online' && !ready && (
            <p className="composer-note">{llm?.status === 'starting' ? t('talk.llmStarting') : t('talk.llmOff')} <button type="button" className="link" onClick={() => navigate('hive')}>{t('talk.goHive')}</button></p>
          )}
          {target === 'operaio' && worker?.status === 'stopped' && <p className="composer-note">{t('talk.workerCold')}</p>}
          {(files.length > 0 || reading > 0) && (
            <ul className="chips">
              {files.map((a) => (
                <li key={a.id} className="chip">
                  {a.pdfData ? <button type="button" className="quiet" onClick={() => setPdf(a)}>{a.name}{a.pages ? ` (${a.pages})` : ''}</button> : <span>{a.name}</span>}
                  <button type="button" className="quiet" aria-label={t('talk.removeFile', { name: a.name })} onClick={() => setFiles((old) => old.filter((x) => x.id !== a.id))}>×</button>
                </li>
              ))}
              {reading > 0 && <li className="hint" role="status">{t('talk.reading')}</li>}
            </ul>
          )}
          <div className="composer-row">
            <label className="icon-btn" title={t('talk.attach')}><Paperclip size={20} aria-hidden="true" /><input type="file" multiple className="sr" aria-label={t('talk.attach')} onChange={(e) => { void add(e.target.files); e.target.value = '' }} /></label>
            <button type="button" className={`icon-btn ${rec === 'on' ? 'rec' : ''}`} aria-pressed={rec === 'on'} disabled={rec === 'busy'} aria-label={t(rec === 'on' ? 'talk.micStop' : rec === 'busy' ? 'talk.micBusy' : 'talk.mic')} onClick={toggleMic}><Mic size={20} aria-hidden="true" /></button>
            <textarea ref={input} rows={1} aria-label={t('talk.message')} placeholder={t('talk.placeholder')} value={text} onChange={(e) => setText(e.target.value)}
              onPaste={(e) => { if (e.clipboardData.files.length > 0) { e.preventDefault(); void add(e.clipboardData.files) } }}
              onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing && window.matchMedia?.('(pointer: coarse)').matches !== true) { e.preventDefault(); submit() } }} />
            {busy
              ? <button type="button" className="btn btn-main send" aria-label={t('talk.stop')} onClick={stop}><Square size={18} aria-hidden="true" /></button>
              : <button className="btn btn-main send" aria-label={t('talk.send')} disabled={!ready || reading > 0 || (!text.trim() && files.length === 0)}><Send size={18} aria-hidden="true" /></button>}
          </div>
        </form>
      </section>
      {panel === 'settings' && <ChatSettings value={conv?.settings ?? globalSettings()} onChange={(s) => (conv ? configure(conv.id, s) : saveAsDefault(s))} onClose={() => setPanel(null)} />}
      {panel === 'history' && <Dialog title={t('talk.history')} onClose={() => setPanel(null)}><History onPick={() => setPanel(null)} /></Dialog>}
      {pdf && <PdfPages file={pdf} onDone={(a) => { if (a) setFiles((old) => old.map((x) => (x.id === a.id ? a : x))); setPdf(null) }} />}
    </div>
  )
}

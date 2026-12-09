import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Mic, Square } from 'lucide-react'
import { apiBase, getToken, wsUrl } from '../api/client'
import type { Slot, SttServerMessage, TtsServerMessage } from '../api/types'
import { encodeWav, MicError, openMic, toPcm16, type Mic as MicHandle } from '../audio/pcm'
import { PcmPlayer } from '../audio/player'
import { CopyButton } from '../chat/Markdown'
import { useT } from '../i18n'
import { useHive } from '../state/hive'
import { useModels } from '../state/models'
import { navigate } from '../state/route'
import { inApp, saveBlob } from '../native'
import { notify, notifyError } from '../ui/toast'

const LANGS = ['auto', 'it', 'en', 'de', 'es', 'fr', 'ja', 'ko', 'ru', 'ar', 'nl', 'pl', 'tr', 'zh']
const HISTORY = 'alveare_stt_history'
interface Line { id: number | string; text: string }

function loadLines(): Line[] {
  try {
    const v = JSON.parse(localStorage.getItem(HISTORY) ?? '[]')
    return Array.isArray(v) ? v.filter((x) => typeof x?.text === 'string') : []
  } catch { return [] }
}

function SlotNote({ slot }: { slot: Slot | undefined }) {
  const { t } = useT()
  if (!slot || slot.status === 'running') return null
  return <p className="note">{t(slot.status === 'starting' ? 'audio.starting' : 'audio.off', { slot: t(`slot.${slot.id}`) })} <button type="button" className="link" onClick={() => navigate('hive')}>{t('talk.goHive')}</button></p>
}

function Listen({ slot }: { slot: Slot | undefined }) {
  const { t, language } = useT()
  const [state, setState] = useState<'off' | 'opening' | 'on' | 'closing'>('off')
  const [lines, setLines] = useState<Line[]>(loadLines)
  const [partial, setPartial] = useState('')
  const [lang, setLang] = useState('auto')
  const [level, setLevel] = useState(0)
  const [file, setFile] = useState('')
  const ws = useRef<WebSocket | null>(null)
  const mic = useRef<MicHandle | null>(null)
  const gone = useRef(false)
  const ready = slot?.status === 'running'

  useEffect(() => { try { localStorage.setItem(HISTORY, JSON.stringify(lines.slice(-200))) } catch { /* resta in memoria */ } }, [lines])
  useEffect(() => { gone.current = false; return () => { gone.current = true; void mic.current?.stop(); ws.current?.close() } }, [])
  const add = (text: string) => { if (text.trim()) setLines((old) => [...old, { id: `${Date.now()}-${Math.random()}`, text: text.trim() }]) }

  async function start() {
    setState('opening')
    const sock = new WebSocket(wsUrl('/ws/stt'))
    ws.current = sock
    sock.onmessage = (e) => {
      const msg = JSON.parse(e.data) as SttServerMessage
      if (msg.type === 'partial') setPartial(msg.text)
      else if (msg.type === 'final') { add(msg.text); setPartial('') }
    }
    sock.onclose = (e) => {
      if (ws.current !== sock) return
      ws.current = null
      void mic.current?.stop()
      mic.current = null
      setState('off'); setPartial(''); setLevel(0)
      if (e.code !== 1000 && e.code !== 1005 && !gone.current) notify('error', t(e.code === 4401 || e.code === 4403 ? 'errors.forbidden' : 'errors.network'))
    }
    try {
      await new Promise<void>((ok, no) => { sock.onopen = () => ok(); sock.onerror = () => no(new Error('ws')) })
      sock.send(JSON.stringify({ action: 'set_language', language: lang }))
      const handle = await openMic((s) => {
        if (sock.readyState !== WebSocket.OPEN) return
        sock.send(toPcm16(s).buffer as ArrayBuffer)
        let sum = 0
        for (let i = 0; i < s.length; i++) sum += s[i]! * s[i]!
        setLevel(Math.min(1, Math.sqrt(sum / s.length) * 6))
      })
      if (gone.current || ws.current !== sock) { await handle.stop(); return }
      mic.current = handle
      setState('on')
    } catch (e) {
      if (e instanceof MicError) notify('error', t(`mic.${e.kind}`))
      sock.close(1000)
      setState('off')
    }
  }
  async function stop() {
    setState('closing')
    await mic.current?.stop()
    mic.current = null
    const sock = ws.current
    if (!sock) return
    // l'ultima frase arriva dopo lo stop: si aspetta, ma non per sempre
    const done = new Promise<void>((ok) => {
      const timer = setTimeout(ok, 8000)
      sock.addEventListener('message', (e) => { if (JSON.parse(e.data).type === 'final') { clearTimeout(timer); ok() } })
    })
    if (sock.readyState === WebSocket.OPEN) sock.send(JSON.stringify({ action: 'stop' }))
    await done
    sock.close(1000)
  }
  async function transcribe(f: File | undefined) {
    if (!f) return
    setFile(f.name)
    try {
      const form = new FormData()
      form.append('file', f)
      if (lang !== 'auto') form.append('language', lang)
      const token = getToken()
      const res = await fetch(`${apiBase}/v1/audio/transcriptions`, { method: 'POST', body: form, headers: token ? { Authorization: `Bearer ${token}` } : {} })
      const data = await res.json().catch(() => null)
      if (!res.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : `HTTP ${res.status}`)
      if (data?.text?.trim()) add(data.text)
      else notify('error', t('audio.nothing'))
    } catch (e) { notifyError(e, t) } finally { setFile('') }
  }
  const all = lines.map((l) => l.text).join('\n')
  function save() {
    saveBlob(new Blob([all], { type: 'text/plain' }), `${t('audio.fileName')}.txt`).catch((e) => notifyError(e, t))
  }
  const names = new Intl.DisplayNames([language], { type: 'language' })
  return (
    <section aria-label={t('audio.listen')} onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); if (ready) void transcribe(e.dataTransfer.files[0]) }}>
      <SlotNote slot={slot} />
      <div className="listen">
        <button type="button" className={`mic-big ${state === 'on' ? 'rec' : ''}`} style={{ boxShadow: state === 'on' ? `0 0 0 ${Math.round(level * 18)}px color-mix(in srgb, var(--paint-cpu) 30%, transparent)` : undefined }}
          disabled={!ready && state === 'off' || state === 'opening' || state === 'closing'} aria-label={t(state === 'on' ? 'audio.stop' : 'audio.start')} onClick={() => void (state === 'on' ? stop() : start())}>
          {state === 'on' ? <Square size={26} aria-hidden="true" /> : <Mic size={30} aria-hidden="true" />}
        </button>
        <div className="listen-side">
          <p role="status">{t(`audio.state.${state}`)}</p>
          <div className="row tight">
            <label>{t('audio.language')}<select value={lang} onChange={(e) => { setLang(e.target.value); if (ws.current?.readyState === WebSocket.OPEN) ws.current.send(JSON.stringify({ action: 'set_language', language: e.target.value })) }}>
              {LANGS.map((l) => <option key={l} value={l}>{l === 'auto' ? t('audio.auto') : names.of(l)}</option>)}</select></label>
            <label className={`btn file-btn ${!ready || file ? 'off' : ''}`}>{file ? t('audio.reading', { name: file }) : t('audio.file')}<input type="file" accept="audio/*,video/*" className="sr" disabled={!ready || Boolean(file)} onChange={(e) => { void transcribe(e.target.files?.[0]); e.target.value = '' }} /></label>
          </div>
        </div>
      </div>
      <div className="transcript" aria-live="polite">
        {lines.map((l) => <p key={l.id}>{l.text}</p>)}
        {partial && <p className="hint">{partial}</p>}
        {lines.length === 0 && !partial && <p className="hint">{t('audio.empty')}</p>}
      </div>
      {lines.length > 0 && <div className="row tight"><CopyButton text={() => all} /><button type="button" className="quiet" onClick={save}>{t('audio.save')}</button><button type="button" className="quiet" onClick={() => setLines([])}>{t('audio.clear')}</button></div>}
    </section>
  )
}

interface Voice { id: string; name: string; language: string }
interface Clip { id: number; text: string; url: string }

function Speak({ slot }: { slot: Slot | undefined }) {
  const { t } = useT()
  const { models } = useModels()
  const [text, setText] = useState('')
  const [voice, setVoice] = useState('')
  const [speed, setSpeed] = useState(1)
  const [prebuffer, setPrebuffer] = useState(2)
  const [temperature, setTemperature] = useState(0.8)
  const [sample, setSample] = useState<File | null>(null)
  const [sampleText, setSampleText] = useState('')
  const [busy, setBusy] = useState(false)
  const [now, setNow] = useState('')
  const [clips, setClips] = useState<Clip[]>([])
  const stopRef = useRef<(() => void) | null>(null)
  const urls = useRef<string[]>([])
  useEffect(() => () => { stopRef.current?.(); urls.current.forEach((u) => URL.revokeObjectURL(u)) }, [])

  const ready = slot?.status === 'running'
  const model = models.find((m) => m.id === slot?.model)
  const voices = (model?.extra.voices ?? []) as Voice[]
  const cloning = Boolean(model?.extra.cloning)
  const chosen = voices.some((v) => v.id === voice) ? voice : voices[0]?.id

  const keep = (blob: Blob, said: string) => {
    const url = URL.createObjectURL(blob)
    urls.current.push(url)
    setClips((old) => [{ id: Date.now(), text: said, url }, ...old].slice(0, 10))
  }

  /** Con una registrazione da imitare si genera tutto insieme: il flusso in diretta non la accetta come file. */
  async function imitate(said: string) {
    const form = new FormData()
    form.append('text', said)
    form.append('speed', String(speed))
    form.append('temperature', String(temperature))
    form.append('reference_audio', sample!)
    if (sampleText.trim()) form.append('reference_text', sampleText.trim())
    const token = getToken()
    const auth = token ? { Authorization: `Bearer ${token}` } : undefined
    const res = await fetch(`${apiBase}/api/tts/generate`, { method: 'POST', body: form, headers: auth })
    const data = await res.json().catch(() => null)
    if (!res.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : `HTTP ${res.status}`)
    const audio = await fetch(`${apiBase}${data.audio_url}`, { headers: auth })
    if (!audio.ok) throw new Error(`HTTP ${audio.status}`)
    const blob = await audio.blob()
    keep(blob, said)
    const el = new window.Audio(urls.current.at(-1))
    stopRef.current = () => el.pause()
    await el.play().catch(() => {})
  }

  function stream(said: string): Promise<void> {
    return new Promise((ok, no) => {
      const sock = new WebSocket(wsUrl('/ws/tts'))
      sock.binaryType = 'arraybuffer'
      const parts: Int16Array[] = []
      let player: PcmPlayer | null = null
      let caption = ''
      let rate = 24000
      let over = false
      const end = (error?: Error) => {
        if (over) return
        over = true
        sock.close(1000)
        player?.stop()
        setNow('')
        if (parts.length > 0) {
          const all = new Float32Array(parts.reduce((n, p) => n + p.length, 0))
          let at = 0
          for (const p of parts) { for (let i = 0; i < p.length; i++) all[at + i] = p[i]! / 32768; at += p.length }
          keep(encodeWav(all, rate), said)
        }
        if (error) no(error); else ok()
      }
      stopRef.current = () => { if (sock.readyState === WebSocket.OPEN) sock.send(JSON.stringify({ action: 'interrupt' })); end() }
      sock.onopen = () => {
        sock.send(JSON.stringify({ action: 'start', model: slot?.model_ref ?? undefined, voice: chosen, speed, temperature, prebuffer_chunks: prebuffer }))
      }
      sock.onmessage = (e) => {
        if (e.data instanceof ArrayBuffer) {
          const pcm = new Int16Array(e.data)
          parts.push(pcm)
          player?.push(pcm, caption)
          return
        }
        const msg = JSON.parse(e.data) as TtsServerMessage
        if (msg.event === 'ready') {
          rate = msg.sample_rate
          player = new PcmPlayer(rate, prebuffer)
          player.onChunk = setNow
          player.onEnded = () => end()
          player.unlock()
          sock.send(JSON.stringify({ action: 'text_chunk', text: said, is_final: true }))
        } else if (msg.event === 'chunk_meta') caption = msg.text
        else if (msg.event === 'completed') player?.finish()
        else if (msg.event === 'error') end(new Error(msg.message))
      }
      sock.onclose = (e) => { if (e.code !== 1000) end(new Error(t(e.code === 4401 || e.code === 4403 ? 'errors.forbidden' : 'errors.network'))) }
    })
  }

  async function submit(e: FormEvent) {
    e.preventDefault()
    const said = text.trim()
    if (!said || busy) return
    setBusy(true)
    try { await (sample && cloning ? imitate(said) : stream(said)) } catch (err) { notifyError(err, t) }
    stopRef.current = null
    setBusy(false)
  }
  return (
    <section aria-label={t('audio.speak')}>
      <SlotNote slot={slot} />
      <form className="form wide" onSubmit={submit}>
        <label>{t('audio.text')}<textarea rows={5} value={text} onChange={(e) => setText(e.target.value)} /></label>
        <div className="grid2">
          {voices.length > 0 && <label>{t('audio.voice')}<select value={chosen} disabled={Boolean(sample)} onChange={(e) => setVoice(e.target.value)}>{voices.map((v) => <option key={v.id} value={v.id}>{v.name} ({v.language})</option>)}</select></label>}
          <label>{t('audio.speed', { n: speed })}<input type="range" min={0.5} max={2} step={0.05} value={speed} onChange={(e) => setSpeed(Number(e.target.value))} /></label>
        </div>
        <details>
          <summary>{t('settings.advanced')}</summary>
          <div className="grid2">
            <label>{t('audio.prebuffer')}<input type="number" min={1} max={5} value={prebuffer} onChange={(e) => setPrebuffer(Math.min(5, Math.max(1, Number(e.target.value) || 1)))} /></label>
            <label>{t('audio.temperature')}<input type="number" min={0.1} max={1.5} step={0.05} value={temperature} onChange={(e) => setTemperature(Number(e.target.value) || 0.8)} /></label>
            {cloning && <label>{t('audio.sample')}<input type="file" accept="audio/*" onChange={(e) => setSample(e.target.files?.[0] ?? null)} /></label>}
            {cloning && sample && <label>{t('audio.sampleText')}<input value={sampleText} onChange={(e) => setSampleText(e.target.value)} /></label>}
          </div>
        </details>
        <div className="row tight">
          {busy
            ? <button type="button" className="btn" onClick={() => stopRef.current?.()}>{t('audio.stopVoice')}</button>
            : <button className="btn btn-main" disabled={!ready || !text.trim()}>{t('audio.say')}</button>}
          <p className="hint" role="status">{busy ? now || t('audio.preparing') : ''}</p>
        </div>
      </form>
      {clips.length > 0 && <ul className="clips">{clips.map((c) => <li key={c.id}><p className="clamp">{c.text}</p><audio controls src={c.url} /><a className="quiet" href={c.url} download={`${t('audio.clipName')}.wav`} onClick={(e) => { if (!inApp()) return; e.preventDefault(); void fetch(c.url).then((r) => r.blob()).then((b) => saveBlob(b, `${t('audio.clipName')}.wav`)).catch((err) => notifyError(err, t)) }}>{t('audio.download')}</a></li>)}</ul>}
    </section>
  )
}

export default function Audio() {
  const { t } = useT()
  const { slots } = useHive()
  const [tab, setTab] = useState<'listen' | 'speak'>('listen')
  return (
    <div className="page page-narrow">
      <header className="page-head"><h1>{t('route.audio')}</h1></header>
      <div className="switch" role="group" aria-label={t('route.audio')}>
        {(['listen', 'speak'] as const).map((x) => <button key={x} type="button" aria-pressed={tab === x} onClick={() => setTab(x)}>{t(`audio.${x}`)}</button>)}
      </div>
      {tab === 'listen' ? <Listen slot={slots.find((s) => s.id === 'stt')} /> : <Speak slot={slots.find((s) => s.id === 'tts')} />}
    </div>
  )
}

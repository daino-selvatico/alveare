import { useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { Mic, MicOff, SlidersHorizontal, Square, Trash2 } from 'lucide-react'
import { api } from '../api/client'
import { useT } from '../i18n'
import { LiveSession, type LiveLine, type LiveSettings } from '../live/session'
import { canSpeak, loadSettings, saveSettings } from '../live/settings'
import { useHive } from '../state/hive'
import { useModels } from '../state/models'
import { Dialog } from '../ui/Dialog'
import { notify, notifyError } from '../ui/toast'

function SettingsDialog({ value, voices, onChange, onClose }: { value: LiveSettings; voices: { id: string; name: string }[]; onChange: (s: LiveSettings) => void; onClose: () => void }) {
  const { t } = useT()
  const edit = (patch: Partial<LiveSettings>) => onChange({ ...value, ...patch })
  const number = (key: 'maxContextTurns' | 'maxTokens' | 'temperature' | 'speed' | 'minSilenceDuration', min: number, max: number, step: number) => (
    <label>{t(`live.set.${key}`)}<input type="number" min={min} max={max} step={step} value={value[key]}
      onChange={(e) => { const n = e.target.valueAsNumber; if (Number.isFinite(n)) edit({ [key]: Math.min(max, Math.max(min, n)) }) }} /></label>
  )
  return (
    <Dialog title={t('live.settings')} onClose={onClose}>
      <div className="form wide">
        <label>{t('live.set.style')}<select value={value.systemPromptPreset} onChange={(e) => edit({ systemPromptPreset: e.target.value })}>{['concise', 'conversational', 'technical', 'custom'].map((p) => <option key={p} value={p}>{t(`live.style.${p}`)}</option>)}</select></label>
        {value.systemPromptPreset === 'custom' && <label>{t('talk.set.systemPrompt')}<textarea rows={3} value={value.customSystemPrompt} onChange={(e) => edit({ customSystemPrompt: e.target.value })} /></label>}
        <div className="grid2">
          <label>{t('live.set.ttsMode')}<select value={value.ttsMode} onChange={(e) => edit({ ttsMode: e.target.value as LiveSettings['ttsMode'] })}><option value="server">{t('live.tts.server')}</option>{canSpeak && <option value="client">{t('live.tts.client')}</option>}</select></label>
          {value.ttsMode === 'server' && voices.length > 0 && <label>{t('audio.voice')}<select value={voices.some((v) => v.id === value.voice) ? value.voice : voices[0]!.id} onChange={(e) => edit({ voice: e.target.value })}>{voices.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}</select></label>}
          {number('speed', 0.5, 2, 0.05)}
          {number('minSilenceDuration', 0.15, 2, 0.05)}
          {number('maxTokens', 20, 2048, 10)}
          {number('maxContextTurns', 1, 50, 1)}
          {number('temperature', 0, 2, 0.05)}
        </div>
        <label className="check"><input type="checkbox" checked={value.enableThinking} onChange={(e) => edit({ enableThinking: e.target.checked })} />{t('talk.set.thinking')}</label>
      </div>
    </Dialog>
  )
}

function Line({ line }: { line: LiveLine }) {
  const { t } = useT()
  if (line.role === 'tool') return <li className="msg"><details className="thinking"><summary>{t('live.tool', { name: line.tool })}: {t(`live.toolState.${line.status}`)}</summary><p className="prewrap">{line.text}</p></details></li>
  return <li className={`msg ${line.role === 'user' ? 'msg-user' : 'msg-ai'}`}><p className="prewrap">{line.text}</p></li>
}

export default function Live() {
  const { t, language } = useT()
  const { slots, link } = useHive()
  const { models } = useModels()
  const [settings, setSettings] = useState(loadSettings)
  const [panel, setPanel] = useState(false)
  const latest = useRef(settings)
  latest.current = settings
  const [session] = useState(() => new LiveSession(() => latest.current))
  const s = useSyncExternalStore(session.subscribe, session.get)
  const end = useRef<HTMLDivElement>(null)

  useEffect(() => {
    session.onNotice = (key, text) => notify(key === 'live.cleared' ? 'ok' : 'error', key ? t(key) : text ?? '')
  }, [session, t])
  useEffect(() => () => session.stop(), [session])  // uscendo si chiudono microfono e connessione
  useEffect(() => { end.current?.scrollIntoView?.({ block: 'end' }) }, [s.lines, s.draft])
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape' && (s.phase === 'speaking' || s.phase === 'thinking')) session.interrupt() }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [session, s.phase])

  function change(next: LiveSettings) {
    latest.current = next
    setSettings(next)
    saveSettings(next)
    session.sendSettings()
  }
  const needed = slots.filter((x) => x.id === 'llm' || x.id === 'stt' || (x.id === 'tts' && settings.ttsMode === 'server'))
  const off = needed.filter((x) => x.status === 'stopped' || x.status === 'error')
  const starting = needed.filter((x) => x.status === 'starting')
  const ready = link === 'online' && off.length === 0 && starting.length === 0 && needed.length > 0
  async function turnOn() {
    for (const x of off) {
      try { if (x.model) await api(`/api/v1/slots/${x.id}/load`, { method: 'POST', body: { model: x.model, device: x.device } }) }
      catch (e) { notifyError(e, t) }
    }
  }
  const names = (list: typeof slots) => new Intl.ListFormat(language).format(list.map((x) => t(`slot.${x.id}`)))
  const voices = (models.find((m) => m.id === slots.find((x) => x.id === 'tts')?.model)?.extra.voices ?? []) as { id: string; name: string }[]
  const stopIcon = s.mode === 'open' ? s.phase !== 'off' : s.phase === 'listening' || s.phase === 'thinking' || s.phase === 'speaking'
  const action = s.phase === 'off' || s.phase === 'ready' ? 'start' : s.mode === 'open' || s.phase === 'connecting' ? 'stop' : s.phase === 'listening' ? 'done' : 'interrupt'
  return (
    <div className="live">
      <header className="chat-head">
        <div className="switch live-switch" role="group" aria-label={t('live.mode')}>{(['tap', 'open'] as const).map((m) => <button key={m} type="button" aria-pressed={s.mode === m} onClick={() => session.setMode(m)}>{t(`live.modes.${m}`)}</button>)}</div>
        <button type="button" className="icon-btn" aria-label={t('live.clear')} onClick={() => session.clear()}><Trash2 size={20} aria-hidden="true" /></button>
        <button type="button" className="icon-btn" aria-label={t('live.settings')} onClick={() => setPanel(true)}><SlidersHorizontal size={20} aria-hidden="true" /></button>
      </header>
      <div className="chat-scroll">
        {s.lines.length === 0 && !s.draft
          ? <p className="chat-empty">{t(`live.intro.${s.mode}`)}</p>
          : <ul className="msgs">{s.lines.map((l) => <Line key={l.id} line={l} />)}{s.draft && <li className="msg msg-ai"><p className="prewrap">{s.draft}</p></li>}</ul>}
        <div ref={end} />
      </div>
      <footer className="live-foot">
        {!ready && s.phase === 'off' && link === 'online' && (
          <p className="composer-note">{starting.length > 0 ? t('live.startingSlots', { slots: names(starting) }) : t('live.offSlots', { slots: names(off) })}{' '}
            {off.length > 0 && <button type="button" className="link" onClick={turnOn}>{t('live.turnOn')}</button>}</p>
        )}
        <div className="live-controls">
          <button type="button" className={`mic-big ${s.phase === 'listening' ? 'rec' : s.phase === 'speaking' ? 'speaking' : ''}`} disabled={!ready && s.phase === 'off'} aria-label={t(`live.action.${action}`)}
            style={{ boxShadow: s.phase === 'listening' ? `0 0 0 ${Math.round(s.level * 18)}px color-mix(in srgb, var(--paint-cpu) 30%, transparent)` : undefined }} onClick={() => void session.press()}>
            {stopIcon ? <Square size={26} aria-hidden="true" /> : <Mic size={30} aria-hidden="true" />}
          </button>
          <p role="status">{t(s.muted && s.phase === 'listening' ? 'live.muted' : `live.phase.${s.phase}`)}</p>
          {s.mode === 'open' && s.phase !== 'off' && <button type="button" className="btn" aria-pressed={s.muted} onClick={() => session.toggleMute()}>{s.muted ? <MicOff size={18} aria-hidden="true" /> : <Mic size={18} aria-hidden="true" />} {t(s.muted ? 'live.unmute' : 'live.mute')}</button>}
        </div>
        {s.metrics && <details className="hint live-metrics"><summary>{t('live.metrics')}</summary><ul>{(['stt_latency_ms', 'ttft_ms', 'ttfa_ms', 'e2e_latency_ms'] as const).map((k) => <li key={k}>{t(`live.metric.${k}`)}: {t('live.ms', { n: Math.round(s.metrics![k]) })}</li>)}</ul></details>}
      </footer>
      {panel && <SettingsDialog value={settings} voices={voices} onChange={change} onClose={() => setPanel(false)} />}
    </div>
  )
}

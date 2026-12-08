import { useState } from 'react'
import { useT } from '../i18n'
import { Dialog } from '../ui/Dialog'
import { notify } from '../ui/toast'
import { factorySettings, saveAsDefault } from './store'
import type { Settings } from './types'

const PRESETS = ['General', 'SeniorDev', 'Concise', 'Reviewer'] as const

export function ChatSettings({ value, onChange, onClose }: { value: Settings; onChange: (s: Settings) => void; onClose: () => void }) {
  const { t } = useT()
  const [s, setS] = useState(value)
  const edit = (patch: Partial<Settings>) => { const next = { ...s, ...patch }; setS(next); onChange(next) }
  const number = (key: 'temperature' | 'topP' | 'topK' | 'maxTokens' | 'maxContextLength', min: number, max: number, step: number) => (
    <label>{t(`talk.set.${key}`)}
      <input type="number" min={min} max={max} step={step} value={s[key]}
        onChange={(e) => { const n = e.target.valueAsNumber; if (Number.isFinite(n)) edit({ [key]: Math.min(max, Math.max(min, n)) }) }} />
    </label>
  )
  return (
    <Dialog title={t('talk.settings')} onClose={onClose}>
      <div className="form wide">
        <label>{t('talk.set.systemPrompt')}<textarea rows={4} value={s.systemPrompt} onChange={(e) => edit({ systemPrompt: e.target.value })} /></label>
        <div className="chips">{PRESETS.map((p) => <button key={p} type="button" className="chip" onClick={() => edit({ systemPrompt: t(`talk.preset.${p}Prompt`) })}>{t(`talk.preset.${p}`)}</button>)}</div>
        <label className="check"><input type="checkbox" checked={s.enableThinking} onChange={(e) => edit({ enableThinking: e.target.checked })} />{t('talk.set.thinking')}</label>
        <div className="grid2">
          {number('temperature', 0, 2, 0.05)}
          {number('maxTokens', 16, 32768, 16)}
          {number('maxContextLength', 512, 131072, 512)}
          {number('topP', 0, 1, 0.05)}
          {number('topK', 0, 200, 1)}
        </div>
        <div className="row">
          <button type="button" className="btn" onClick={() => edit(factorySettings)}>{t('talk.reset')}</button>
          <button type="button" className="btn" onClick={() => { saveAsDefault(s); notify('ok', t('talk.defaultSaved')) }}>{t('talk.saveDefault')}</button>
        </div>
      </div>
    </Dialog>
  )
}

// Arnia: cosa c'è sulla macchina (dispositivi) e quale modello gira dove (slot).
import { useEffect, useState } from 'react'
import { api } from '../api/client'
import type { Device, InstalledModel, ModelPlacements, Slot } from '../api/types'
import { useT } from '../i18n'
import { useHive } from '../state/hive'
import { useModels } from '../state/models'
import { navigate } from '../state/route'
import { gb } from '../ui/format'
import { Meter } from '../ui/Meter'
import { notifyError } from '../ui/toast'

export function DeviceBox({ device, slots, models }: { device: Device; slots: Slot[]; models: InstalledModel[] }) {
  const { t, language } = useT()
  const { memory_total_mb: total, memory_used_mb: used } = device
  const guests = slots.filter((s) => s.device === device.id && (s.status === 'running' || s.status === 'starting'))
  return (
    <li className={`device kind-${device.kind} ${device.status === 'ok' ? '' : 'device-off'}`}>
      <div className="device-face">
        <h3>{t(`kind.${device.kind}`)}</h3>
        <p>{device.name}</p>
      </div>
      <div className="device-body">
        {device.status !== 'ok'
          ? <p className="device-problem">{device.status_detail || t(`hive.device.${device.status}`)}</p>
          : total && used != null
            ? <>
                <Meter value={used / total} label={t('hive.memoryOf', { device: device.name })} />
                <p className="device-mem">{t('hive.memoryUsed', { used: gb(used, language), total: gb(total, language) })}</p>
              </>
            : <p className="device-mem">{t('hive.sharedMemory')}</p>}
        {device.status === 'ok' && device.utilization_percent != null &&
          <p className="device-load" title={device.measured.utilization_percent}>{t('hive.load', { n: Math.round(device.utilization_percent) })}</p>}
      </div>
      <ul className="device-guests" aria-label={t('hive.guests')}>
        {guests.map((s) => <li key={s.id}>{models.find((m) => m.id === s.model)?.name ?? s.model_ref}</li>)}
        {guests.length === 0 && device.status === 'ok' && <li className="empty">{t('hive.free')}</li>}
      </ul>
    </li>
  )
}

export function SlotRow({ slot, devices, models }: { slot: Slot; devices: Device[]; models: InstalledModel[] }) {
  const { t, language } = useT()
  const [pickedModel, setPickedModel] = useState<string | null>(null)
  const [pickedDevice, setPickedDevice] = useState<string | null>(null)
  const [places, setPlaces] = useState<ModelPlacements | null>(null)
  const [sending, setSending] = useState(false)

  const choices = models.filter((m) => slot.engines.includes(m.engine))
  const model = pickedModel ?? slot.model ?? choices[0]?.id ?? ''
  const active = slot.status === 'running' || slot.status === 'starting'

  useEffect(() => {
    if (!model) return
    const ctl = new AbortController()
    setPlaces(null)
    api<ModelPlacements>(`/api/v1/models/${encodeURIComponent(model)}/placements`, { signal: ctl.signal })
      .then(setPlaces).catch(() => { /* senza elenco sceglie il server */ })
    return () => ctl.abort()
  }, [model])

  const spots = places?.model === model ? places.placements : []
  const usable = spots.filter((p) => p.possible)
  const wanted = pickedDevice ?? (model === slot.model ? slot.device : null)
  const device = usable.find((p) => p.device === wanted)?.device ?? usable.find((p) => p.default)?.device ?? usable[0]?.device ?? ''
  const changed = model !== slot.model || (device !== '' && device !== slot.device)
  const blocked = spots.length > 0 && usable.length === 0
  const kind = devices.find((d) => d.id === (active ? slot.device : device))?.kind

  async function call(path: string, body?: unknown) {
    setSending(true)
    try {
      await api(`/api/v1/slots/${slot.id}/${path}`, { method: 'POST', body })
      setPickedModel(null)
      setPickedDevice(null)
    } catch (e) { notifyError(e, t) } finally { setSending(false) }
  }

  const busy = sending || slot.busy || slot.status === 'starting'
  const name = (id: string) => { const d = devices.find((x) => x.id === id); return d ? t(`kind.${d.kind}`) : id }
  return (
    <li className={`slot slot-${slot.status} ${kind ? `kind-${kind}` : ''}`}>
      <div className="slot-head">
        <h3>{t(`slot.${slot.id}`) === `slot.${slot.id}` ? slot.label : t(`slot.${slot.id}`)}</h3>
        <p className="slot-status">
          {t(`status.${slot.status}`)}
          {slot.status === 'running' && slot.device ? ` ${t('hive.on', { device: name(slot.device) })}` : ''}
          {slot.status === 'running' && slot.tok_per_sec ? `, ${slot.tok_per_sec.toLocaleString(language, { maximumFractionDigits: 1 })} tok/s` : ''}
        </p>
        {slot.status === 'starting' && <progress max={100} value={slot.progress || undefined} aria-label={slot.step || t('status.starting')} />}
        {slot.status === 'starting' && slot.step && <p className="hint">{slot.step}</p>}
        {slot.status === 'error' && <p className="problem">{slot.error}</p>}
      </div>
      {choices.length === 0
        ? <p className="hint">{t('hive.noModelForSlot')} <button type="button" className="link" onClick={() => navigate('models')}>{t('hive.goToModels')}</button></p>
        : <div className="slot-form">
            <label>{t('hive.model')}
              <select value={model} disabled={busy} onChange={(e) => { setPickedModel(e.target.value); setPickedDevice(null) }}>
                {!choices.some((m) => m.id === model) && <option value={model}>{model}</option>}
                {choices.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
              </select>
            </label>
            <label>{t('hive.runsOn')}
              <select value={device} disabled={busy || usable.length === 0} onChange={(e) => setPickedDevice(e.target.value)}>
                {usable.map((p) => <option key={p.device} value={p.device}>{name(p.device)}</option>)}
                {usable.length === 0 && <option value="">{blocked ? t('hive.nowhere') : ''}</option>}
              </select>
            </label>
            <div className="slot-actions">
              {(!active || changed) && <button type="button" className="btn btn-main" disabled={busy || blocked} onClick={() => call('load', { model, device: device || null })}>{t(active ? 'hive.switch' : 'hive.load_action')}</button>}
              {active && <button type="button" className="btn" disabled={sending} onClick={() => call('unload')}>{t('hive.unload')}</button>}
            </div>
          </div>}
      {spots.some((p) => !p.possible || p.reasons.length > 0) && !busy && (
        <details className="hint">
          <summary>{t('hive.whyNot')}</summary>
          <ul>{spots.filter((p) => p.reasons.length > 0).map((p) => <li key={p.device}><strong>{name(p.device)}</strong>: {p.reasons.join('; ')}</li>)}</ul>
        </details>
      )}
    </li>
  )
}

export default function Hive() {
  const { t } = useT()
  const { devices, slots, link } = useHive()
  const { models } = useModels()
  return (
    <div className="page">
      <header className="page-head"><h1>{t('route.hive')}</h1></header>
      {devices.length === 0
        ? <p className="hint" aria-busy={link === 'connecting'}>{t(link === 'connecting' ? 'common.loading' : 'shell.offline')}</p>
        : <ul className="hive">{devices.map((d) => <DeviceBox key={d.id} device={d} slots={slots} models={models} />)}</ul>}
      {slots.length > 0 && <>
        <h2>{t('hive.slots')}</h2>
        <ul className="slots">{slots.map((s) => <SlotRow key={s.id} slot={s} devices={devices} models={models} />)}</ul>
      </>}
    </div>
  )
}

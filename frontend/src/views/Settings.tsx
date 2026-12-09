import { useCallback, useEffect, useState, type FormEvent } from 'react'
import qrcode from 'qrcode-generator'
import { api, getToken, setToken } from '../api/client'
import type { components } from '../api/schema.gen'
import type { TokenInfo } from '../api/types'
import { useT } from '../i18n'
import { native } from '../native'
import { hive } from '../state/hive'
import { setTheme, useTheme, type ThemeChoice } from '../state/theme'
import { Dialog } from '../ui/Dialog'
import { notify, notifyError } from '../ui/toast'

type Pairing = components['schemas']['Pairing']
type Claim = components['schemas']['PairingClaim']
type WhoAmI = components['schemas']['WhoAmI']
interface Config { host?: string; port?: number; offline?: boolean; legacy?: boolean }

/** Contenuto del QR: un indirizzo, così funziona sia dall'app sia dalla fotocamera. Codice e impronta stanno dopo `#`,
 *  quindi non vengono mai inviati al server con la richiesta della pagina. */
export function pairingUrl(p: Pairing): string {
  const q = new URLSearchParams({ code: p.code })
  if (p.cert_sha256) q.set('fp', p.cert_sha256)
  return `${p.urls[0] ?? window.location.origin}/#/settings?${q}`
}

export function codeFromHash(hash: string): string {
  return new URLSearchParams(hash.split('?')[1] ?? '').get('code') ?? ''
}

function Qr({ text }: { text: string }) {
  const { t } = useT()
  const qr = qrcode(0, 'M')
  qr.addData(text)
  qr.make()
  const n = qr.getModuleCount()
  let d = ''
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (qr.isDark(y, x)) d += `M${x} ${y}h1v1h-1z`
  return <svg className="qr" viewBox={`-3 -3 ${n + 6} ${n + 6}`} role="img" aria-label={t('settings.qrLabel')}><rect x="-3" y="-3" width={n + 6} height={n + 6} fill="#fff" /><path d={d} fill="#000" /></svg>
}

function Pair({ pairing, onClose }: { pairing: Pairing; onClose: () => void }) {
  const { t } = useT()
  return (
    <Dialog title={t('settings.pairTitle')} onClose={onClose}>
      <Qr text={pairingUrl(pairing)} />
      <p>{t('settings.pairText', { minutes: Math.round(pairing.expires_in_s / 60) })}</p>
      <p className="code">{pairing.code}</p>
      <ul className="hint">{pairing.urls.map((u) => <li key={u}>{u}</li>)}</ul>
    </Dialog>
  )
}

function AdminDevices() {
  const { t, language } = useT()
  const [tokens, setTokens] = useState<TokenInfo[]>([])
  const [role, setRole] = useState<'user' | 'admin'>('user')
  const [pairing, setPairing] = useState<Pairing | null>(null)
  const load = useCallback(() => api<TokenInfo[]>('/api/v1/tokens').then(setTokens).catch((e) => notifyError(e, t)), [t])
  useEffect(() => { void load() }, [load])

  const pair = () => api<Pairing>('/api/v1/pairing', { method: 'POST', body: { role } }).then(setPairing).catch((e) => notifyError(e, t))
  const revoke = async (tok: TokenInfo) => {
    try {
      await api(`/api/v1/tokens/${tok.id}`, { method: 'DELETE' })
      notify('ok', t('settings.revoked', { name: tok.name || tok.id }))
    } catch (e) { notifyError(e, t) }
    void load()
  }
  return <>
    <ul className="tokens">
      {tokens.map((x) => (
        <li key={x.id}>
          <div><strong>{x.name || x.id}</strong><p className="hint">{t(`settings.role.${x.role}`)}{x.last_used ? `, ${t('settings.lastUsed', { date: new Date(x.last_used * 1000).toLocaleDateString(language) })}` : ''}</p></div>
          <button type="button" className="btn btn-danger-quiet" onClick={() => revoke(x)}>{t('settings.revoke')}</button>
        </li>
      ))}
      {tokens.length === 0 && <li className="hint">{t('settings.noDevices')}</li>}
    </ul>
    <div className="row">
      <label>{t('settings.roleLabel')}<select value={role} onChange={(e) => setRole(e.target.value as 'user' | 'admin')}><option value="user">{t('settings.role.user')}</option><option value="admin">{t('settings.role.admin')}</option></select></label>
      <button type="button" className="btn btn-main" onClick={pair}>{t('settings.pair')}</button>
    </div>
    {pairing && <Pair pairing={pairing} onClose={() => { setPairing(null); void load() }} />}
  </>
}

export function ClaimForm({ onDone }: { onDone: () => void }) {
  const { t } = useT()
  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    const f = new FormData(e.currentTarget)
    try {
      const c = await api<Claim>('/api/v1/pairing/claim', { method: 'POST', body: { code: String(f.get('code')).trim(), device_name: String(f.get('name')).trim() } })
      setToken(c.token)
      hive.reconnect()
      notify('ok', t('settings.paired'))
      onDone()
    } catch (err) { notifyError(err, t) }
  }
  return (
    <form className="form" onSubmit={submit}>
      <p className="hint">{t('settings.claimText')}</p>
      <label>{t('settings.code')}<input name="code" required defaultValue={codeFromHash(window.location.hash)} autoComplete="off" autoCapitalize="characters" /></label>
      <label>{t('settings.deviceName')}<input name="name" required /></label>
      <button className="btn btn-main">{t('settings.claim')}</button>
    </form>
  )
}

function Advanced() {
  const { t } = useT()
  const [cfg, setCfg] = useState<Config | null>(null)
  useEffect(() => { api<Config>('/api/config').then(setCfg).catch(() => { /* sezione nascosta se non leggibile */ }) }, [])
  if (!cfg) return null
  const save = async (e: FormEvent) => {
    e.preventDefault()
    try {
      await api('/api/config', { method: 'POST', body: { host: cfg.host, port: cfg.port, offline: cfg.offline, legacy: cfg.legacy } })
      notify('ok', t('settings.saved'))
    } catch (err) { notifyError(err, t) }
  }
  return (
    <details className="advanced">
      <summary>{t('settings.advanced')}</summary>
      <form className="form" onSubmit={save}>
        <p className="hint">{t('settings.advancedText')}</p>
        <label>{t('settings.host')}<input value={cfg.host ?? ''} onChange={(e) => setCfg({ ...cfg, host: e.target.value })} /></label>
        <label>{t('settings.port')}<input type="number" min={1} max={65535} value={cfg.port ?? ''} onChange={(e) => setCfg({ ...cfg, port: Number(e.target.value) })} /></label>
        <label className="check"><input type="checkbox" checked={Boolean(cfg.offline)} onChange={(e) => setCfg({ ...cfg, offline: e.target.checked })} />{t('settings.offline')}</label>
        <label className="check"><input type="checkbox" checked={Boolean(cfg.legacy)} onChange={(e) => setCfg({ ...cfg, legacy: e.target.checked })} />{t('settings.legacy')}</label>
        <button className="btn">{t('settings.save')}</button>
      </form>
    </details>
  )
}

export default function Settings() {
  const { t, language, setLanguage } = useT()
  const theme = useTheme()
  const [who, setWho] = useState<WhoAmI | null>(null)
  const [version, setVersion] = useState('')
  const load = useCallback(() => {
    api<WhoAmI>('/api/v1/whoami').then(setWho).catch(() => setWho(null))
    api<{ version: string }>('/api/version').then((v) => setVersion(v.version)).catch(() => {})
  }, [])
  useEffect(load, [load])
  const admin = who?.role === 'admin'
  const app = native()
  return (
    <div className="page page-narrow">
      <header className="page-head"><h1>{t('route.settings')}</h1></header>
      <section>
        <h2>{t('settings.look')}</h2>
        <div className="form">
          <label>{t('settings.theme')}<select value={theme} onChange={(e) => setTheme(e.target.value as ThemeChoice)}>{(['system', 'light', 'dark'] as const).map((x) => <option key={x} value={x}>{t(`settings.themes.${x}`)}</option>)}</select></label>
          <label>{t('settings.language')}<select value={language} onChange={(e) => setLanguage(e.target.value as 'it' | 'en')}><option value="it">Italiano</option><option value="en">English</option></select></label>
        </div>
      </section>
      {app && (
        <section>
          <h2>{t('settings.phone')}</h2>
          <p className="hint">{t('settings.phoneHint')}</p>
          <div className="row tight">
            <button type="button" className="btn" onClick={() => app.openVoice()}>{t('settings.voice')}</button>
            <button type="button" className="quiet" onClick={() => { if (window.confirm(t('settings.unpairConfirm'))) app.forget() }}>{t('settings.unpair')}</button>
          </div>
        </section>
      )}
      <section>
        <h2>{t('settings.devices')}</h2>
        {admin ? <AdminDevices /> : !app && <ClaimForm onDone={load} />}
        {!app && getToken() && <button type="button" className="link" onClick={() => { setToken(null); hive.reconnect(); load() }}>{t('settings.forget')}</button>}
        {app && !admin && <p className="hint">{t('settings.phoneRole')}</p>}
      </section>
      {admin && <Advanced />}
      {version && <p className="hint">Alveare {version}</p>}
    </div>
  )
}

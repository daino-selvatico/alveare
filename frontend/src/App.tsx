import { lazy, Suspense, useEffect, useState, type ComponentType } from 'react'
import { BarChart2, Boxes, HardHat, Hexagon, Menu, MessageSquare, Radio, Settings as Cog, Terminal, Volume2 } from 'lucide-react'
import { apiBase } from './api/client'
import ErrorBoundaryJsx from './components/ErrorBoundary.jsx'
import KeyboardShortcutsJsx from './components/KeyboardShortcutsModal.jsx'
import { useT } from './i18n'
import { hive, useHive } from './state/hive'
import { useLegacyStatus } from './state/legacyStatus'
import { startModels } from './state/models'
import { navigate, useRoute, type Route } from './state/route'
import { Toasts } from './ui/toast'
import Hive from './views/Hive'

// le viste non ancora rifatte sono JSX senza tipi
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Loose = ComponentType<any>
const legacy = (load: () => Promise<{ default: unknown }>) => lazy(load as () => Promise<{ default: Loose }>)
const Models = lazy(() => import('./views/Models'))
const Benchmarks = lazy(() => import('./views/Benchmarks'))
const Logs = lazy(() => import('./views/Logs'))
const Worker = lazy(() => import('./views/Worker'))
const Settings = lazy(() => import('./views/Settings'))
const Chat = legacy(() => import('./components/ChatPlayground.jsx'))
const Audio = legacy(() => import('./components/AudioPlayground.jsx'))
const Live = legacy(() => import('./components/LiveStudio.jsx'))
const ErrorBoundary = ErrorBoundaryJsx as unknown as Loose
const Shortcuts = KeyboardShortcutsJsx as unknown as Loose

const NAV: { route: Route; Icon: typeof Cog; main: boolean }[] = [
  { route: 'hive', Icon: Hexagon, main: true },
  { route: 'chat', Icon: MessageSquare, main: true },
  { route: 'live', Icon: Radio, main: true },
  { route: 'audio', Icon: Volume2, main: true },
  { route: 'models', Icon: Boxes, main: false },
  { route: 'worker', Icon: HardHat, main: false },
  { route: 'benchmarks', Icon: BarChart2, main: false },
  { route: 'logs', Icon: Terminal, main: false },
  { route: 'settings', Icon: Cog, main: false },
]
const NEEDS_LEGACY: Route[] = ['chat', 'live', 'audio']

function Jobs({ route }: { route: Route }) {
  const { t } = useT()
  const running = useHive().jobs.filter((j) => j.active && !(route === 'hive' && j.kind === 'slot.load'))  // nell'arnia lo dice già lo slot
  if (running.length === 0) return null
  return (
    <ul className="jobs" aria-label={t('shell.jobs')}>
      {running.map((j) => (
        <li key={j.id}><span>{j.title}</span><span className="hint">{j.step}</span>
          <progress max={100} value={j.progress ?? undefined} aria-label={j.title} /></li>
      ))}
    </ul>
  )
}

export default function App() {
  const { t } = useT()
  const route = useRoute()
  const { link } = useHive()
  const [more, setMore] = useState(false)
  const [help, setHelp] = useState(false)
  const [chatOpened, setChatOpened] = useState(route === 'chat')
  const old = useLegacyStatus(NEEDS_LEGACY.includes(route))

  useEffect(() => {
    hive.start()
    startModels()
    return () => hive.stop()
  }, [])
  useEffect(() => {
    if (route === 'chat') setChatOpened(true)  // resta montata: cambiare vista non deve troncare una risposta in corso
    setMore(false)
    document.title = `${t(`route.${route}`)} | Alveare`
  }, [route, t])

  const slots = old.status?.slots
  const common = { apiBase, status: old.status, models: old.models, modelsLoading: old.modelsLoading, onNavigateToControl: () => navigate('hive') }
  return (
    <div className="shell">
      <a className="skip" href="#main" onClick={(e) => { e.preventDefault(); document.getElementById('main')?.focus() }}>{t('shell.skip')}</a>
      <nav className={`nav ${more ? 'nav-open' : ''}`} aria-label={t('shell.nav')}>
        <p className="brand">Alveare</p>
        {NAV.map(({ route: r, Icon, main }) => (
          <a key={r} href={`#/${r}`} className={main ? 'nav-main' : 'nav-more'} aria-current={r === route ? 'page' : undefined} onClick={() => setMore(false)}>
            <Icon size={20} aria-hidden="true" /><span>{t(`route.${r}`)}</span>
          </a>
        ))}
        <button type="button" className="nav-toggle" aria-expanded={more} onClick={() => setMore(!more)}><Menu size={20} aria-hidden="true" /><span>{t('shell.more')}</span></button>
      </nav>
      <div className="content">
        {(link === 'offline' || link === 'denied') && (
          <div className="banner" role="alert">
            <span>{t(link === 'denied' ? 'shell.denied' : 'shell.offline')}</span>
            {link === 'denied'
              ? <button type="button" className="btn" onClick={() => navigate('settings')}>{t('shell.pair')}</button>
              : <button type="button" className="btn" onClick={hive.reconnect}>{t('common.retry')}</button>}
          </div>
        )}
        <Jobs route={route} />
        <main id="main" tabIndex={-1}>
          <ErrorBoundary key={route} onReset={hive.reconnect}>
            <Suspense fallback={<p className="page hint">{t('common.loading')}</p>}>
              {route === 'hive' && <Hive />}
              {route === 'models' && <Models />}
              {route === 'settings' && <Settings />}
              {route === 'live' && <div className="fill"><Live {...common} /></div>}
              {route === 'audio' && <div className="fill"><Audio {...common} activeModel={slots?.stt?.model || ''} isServerRunning={slots?.stt?.status === 'running' || slots?.tts?.status === 'running'} /></div>}
              {route === 'logs' && <Logs />}
              {route === 'worker' && <Worker />}
              {route === 'benchmarks' && <Benchmarks />}
            </Suspense>
          </ErrorBoundary>
          {chatOpened && (
            <div className="fill" hidden={route !== 'chat'}>
              <ErrorBoundary>
                <Suspense fallback={<p className="page hint">{t('common.loading')}</p>}>
                  <Chat {...common} activeModel={slots?.llm?.model || old.status?.model || ''} isServerRunning={slots?.llm?.status === 'running' || Boolean(old.status?.is_running)}
                    onNavigateToChat={() => navigate('chat')} onOpenShortcutsHelp={() => setHelp(true)} />
                </Suspense>
              </ErrorBoundary>
            </div>
          )}
        </main>
      </div>
      <Toasts />
      <Shortcuts isOpen={help} onClose={() => setHelp(false)} />
    </div>
  )
}

import { useEffect, useRef, type ReactNode } from 'react'
import { useT } from '../i18n'

/** Finestra modale nativa: focus, Esc e sfondo li gestisce il browser. */
export function Dialog({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null)
  const { t } = useT()
  useEffect(() => {
    const el = ref.current
    if (el && !el.open) { if (el.showModal) el.showModal(); else el.setAttribute('open', '') }
  }, [])
  return (
    <dialog ref={ref} className="dialog" aria-label={title} onCancel={(e) => { e.preventDefault(); onClose() }}>
      <header><h2>{title}</h2><button type="button" className="icon-btn" aria-label={t('common.close')} onClick={onClose}>×</button></header>
      {children}
    </dialog>
  )
}

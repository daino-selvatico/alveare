import { memo, useState, type ReactNode } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { useT } from '../i18n'

export function CopyButton({ text }: { text: () => string }) {
  const { t } = useT()
  const [done, setDone] = useState(false)
  return (
    <button type="button" className="quiet" onClick={async () => {
      try { await navigator.clipboard.writeText(text()); setDone(true); setTimeout(() => setDone(false), 1500) } catch { /* appunti non disponibili fuori da HTTPS */ }
    }}>{t(done ? 'talk.copied' : 'talk.copy')}</button>
  )
}

const textOf = (n: ReactNode): string => Array.isArray(n) ? n.map(textOf).join('') : typeof n === 'string' || typeof n === 'number' ? String(n)
  : n && typeof n === 'object' && 'props' in n ? textOf((n.props as { children?: ReactNode }).children) : ''

const components = {
  pre: ({ children }: { children?: ReactNode }) => <div className="code-block"><CopyButton text={() => textOf(children)} /><pre>{children}</pre></div>,
  a: ({ href, children }: { href?: string; children?: ReactNode }) => <a href={href} target="_blank" rel="noreferrer noopener">{children}</a>,
  table: ({ children }: { children?: ReactNode }) => <div className="scroll"><table>{children}</table></div>,
}

export const Markdown = memo(function Markdown({ text }: { text: string }) {
  return <div className="md"><ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>{text}</ReactMarkdown></div>
})

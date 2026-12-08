import { fileToWav } from '../audio/pcm'
import type { Attachment, PdfPages } from './types'

const dataUrl = (blob: Blob) => new Promise<string>((ok, no) => {
  const r = new FileReader()
  r.onload = () => ok(String(r.result))
  r.onerror = () => no(r.error)
  r.readAsDataURL(blob)
})

export function categoryOf(file: File): Attachment['category'] {
  if (file.type.startsWith('image/') || /\.(png|jpe?g|webp|gif|bmp|svg)$/i.test(file.name)) return 'image'
  if (file.type.startsWith('audio/') || /\.(mp3|wav|ogg|flac|m4a|aac|webm)$/i.test(file.name)) return 'audio'
  return 'document'
}

// i lettori di PDF e Word pesano quasi 1 MB: si scaricano solo quando servono
const parser = () => import('../utils/documentParser.js') as unknown as Promise<{
  extractPdfPages: (f: Blob) => Promise<PdfPages>
  formatPdfDocumentText: (p: PdfPages['pages'], o: { pageSelection: 'all' | 'custom'; customRange?: string; cleanText: boolean }) => string
  extractDocumentText: (f: File, o: { cleanText: boolean }) => Promise<string>
}>

export async function pdfText(pdf: PdfPages, pages: string): Promise<string> {
  const { formatPdfDocumentText } = await parser()
  return formatPdfDocumentText(pdf.pages, { pageSelection: pages.trim() ? 'custom' : 'all', customRange: pages, cleanText: true })
}

export async function readFile(file: File): Promise<Attachment> {
  const base = { id: crypto.randomUUID?.() ?? `att_${Date.now()}_${Math.random()}`, name: file.name }
  const category = categoryOf(file)
  if (category === 'image') return { ...base, category, url: await dataUrl(file) }
  if (category === 'audio') return { ...base, category, url: await dataUrl(await fileToWav(file).catch(() => file)) }
  const p = await parser()
  if (/\.pdf$/i.test(file.name) || file.type === 'application/pdf') {
    const pdf = await p.extractPdfPages(file)
    if (pdf.error) throw new Error(pdf.error)
    return { ...base, category, pdfData: pdf, pages: '', textData: await pdfText(pdf, '') }
  }
  return { ...base, category, textData: await p.extractDocumentText(file, { cleanText: true }) }
}

export function gb(mb: number | null | undefined, language: string): string {
  if (mb == null) return ''
  const n = mb / 1024
  return `${n.toLocaleString(language, { maximumFractionDigits: n < 10 ? 1 : 0 })} GB`
}

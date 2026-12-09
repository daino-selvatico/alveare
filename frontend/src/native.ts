// Ponte con l'app Android (fase 4): la web UI gira dentro una WebView che espone `window.AlveareNative`.
// Nel browser non esiste e tutto ripiega sul comportamento normale.
interface AlveareNative {
  version(): string
  token(): string | null
  openVoice(): void
  forget(): void
  saveFile(name: string, mime: string, base64: string): boolean
}

declare global { interface Window { AlveareNative?: AlveareNative } }

export function native(): AlveareNative | undefined {
  return typeof window === 'undefined' ? undefined : window.AlveareNative
}

export const inApp = (): boolean => Boolean(native())

/** Token ottenuto dall'app con l'abbinamento via QR (ha la precedenza su quello salvato nel browser). */
export function nativeToken(): string | null {
  try { return native()?.token() || null } catch { return null }
}

/** Salva un file: nel browser con un link di download, nell'app in Download (i link `blob:` lì non funzionano). */
export async function saveBlob(blob: Blob, name: string): Promise<void> {
  const app = native()
  if (app) {
    const bytes = new Uint8Array(await blob.arrayBuffer())
    let bin = ''
    for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
    if (!app.saveFile(name, blob.type, btoa(bin))) throw new Error('save failed')
    return
  }
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = name
  document.body.appendChild(a)
  a.click()
  document.body.removeChild(a)
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}

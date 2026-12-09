import { afterEach, describe, expect, it, vi } from 'vitest'
import { getToken } from './api/client'
import { inApp, saveBlob } from './native'

afterEach(() => { delete window.AlveareNative; localStorage.clear() })

const fake = (over: Partial<NonNullable<Window['AlveareNative']>> = {}) => {
  window.AlveareNative = { version: () => '1.0.0', token: () => 'tok-app', openVoice: vi.fn(), forget: vi.fn(), saveFile: vi.fn(() => true), ...over }
  return window.AlveareNative
}

describe('ponte con l\'app Android', () => {
  it('nel browser non c\'è e il token viene dal browser', () => {
    localStorage.setItem('alveare_token', 'tok-browser')
    expect(inApp()).toBe(false)
    expect(getToken()).toBe('tok-browser')
  })

  it('nell\'app il token dell\'abbinamento ha la precedenza', () => {
    localStorage.setItem('alveare_token', 'tok-browser')
    fake()
    expect(getToken()).toBe('tok-app')
  })

  it('se l\'app non dà un token si usa quello del browser', () => {
    localStorage.setItem('alveare_token', 'tok-browser')
    fake({ token: () => null })
    expect(getToken()).toBe('tok-browser')
  })

  it('nell\'app i file passano dal ponte in base64', async () => {
    const app = fake()
    await saveBlob(new Blob(['ciao'], { type: 'text/plain' }), 'nota.txt')
    expect(app.saveFile).toHaveBeenCalledWith('nota.txt', 'text/plain', btoa('ciao'))
  })

  it('un salvataggio rifiutato dall\'app è un errore', async () => {
    fake({ saveFile: () => false })
    await expect(saveBlob(new Blob(['x']), 'x.txt')).rejects.toThrow()
  })
})

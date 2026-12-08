import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { getToken, setToken } from '../api/client'
import { mockApi, show } from '../testing'
import Settings, { codeFromHash, pairingUrl } from './Settings'

afterEach(() => { cleanup(); vi.unstubAllGlobals(); setToken(null); window.location.hash = '' })

const pairing = { code: 'ABCD-EFGH', role: 'user' as const, expires_in_s: 300, urls: ['https://10.0.0.2:8443'], cert_sha256: 'ff00' }
const base = { 'GET /api/version': { version: '1.0.0' }, 'GET /api/config': { host: '127.0.0.1', port: 8000 }, 'GET /api/v1/tokens': [{ id: 't1', name: 'Telefono', role: 'user', created: 1, last_used: 0 }] }

describe('Settings', () => {
  it('il codice del QR sta nel frammento, che il browser non invia al server', () => {
    const url = new URL(pairingUrl(pairing))
    expect(url.search).toBe('')
    expect(codeFromHash(url.hash)).toBe('ABCD-EFGH')
    expect(url.hash).toContain('fp=ff00')
  })

  it('un amministratore abbina e scollega dispositivi', async () => {
    const calls = mockApi({ ...base, 'GET /api/v1/whoami': { role: 'admin', via: 'loopback', token_id: null }, 'POST /api/v1/pairing': pairing, 'DELETE /api/v1/tokens/t1': { revoked: 't1' } })
    show(<Settings />)
    fireEvent.click(await screen.findByRole('button', { name: 'Abbina un dispositivo' }))
    expect(await screen.findByText('ABCD-EFGH')).toBeTruthy()
    expect(screen.getByRole('img', { name: /QR/ })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Chiudi' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Scollega' }))
    await waitFor(() => expect(calls.some((c) => c.method === 'DELETE' && c.path === '/api/v1/tokens/t1')).toBe(true))
  })

  it('chi arriva dal QR trova il codice già scritto, e il token viene salvato', async () => {
    window.location.hash = '#/settings?code=ABCD-EFGH'
    const calls = mockApi({ ...base, 'GET /api/v1/whoami': { role: 'user', via: 'lan', token_id: null }, 'POST /api/v1/pairing/claim': { token: 'segreto', id: 't', role: 'admin', name: 'tel', urls: [], cert_sha256: null } })
    show(<Settings />)
    expect((await screen.findByLabelText('Codice') as HTMLInputElement).value).toBe('ABCD-EFGH')
    fireEvent.change(screen.getByLabelText('Nome di questo dispositivo'), { target: { value: 'tel' } })
    fireEvent.click(screen.getByRole('button', { name: 'Abbina' }))
    await waitFor(() => expect(getToken()).toBe('segreto'))
    expect(calls.find((c) => c.method === 'POST')?.body).toEqual({ code: 'ABCD-EFGH', device_name: 'tel' })
  })
})

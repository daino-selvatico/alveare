import { act, cleanup, fireEvent, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { clearAll, getChat, importChats, toPayload } from '../chat/store'
import { hive } from '../state/hive'
import type { Slot } from '../api/types'
import { show, slot } from '../testing'
import Chat from './Chat'

let llm: Slot[]
let bodies: Record<string, unknown>[]
let push: (text: string) => void
let end: () => void
let reply: () => Response | Promise<Response>

function streaming() {
  return new Response(new ReadableStream({
    start(c) {
      push = (text) => c.enqueue(new TextEncoder().encode(`data: ${JSON.stringify({ choices: [{ delta: { content: text } }] })}\n\n`))
      end = () => c.close()
    },
  }))
}

beforeEach(() => {
  localStorage.clear()
  clearAll()
  llm = [slot({ status: 'running' }), slot({ id: 'operaio', model: 'grande' })]
  const snap = { link: 'online' as const, seq: 1, devices: [], slots: llm, jobs: [] }
  vi.spyOn(hive, 'get').mockImplementation(() => snap)
  bodies = []
  reply = streaming
  vi.stubGlobal('fetch', vi.fn((_url: string, init: RequestInit) => {
    if (typeof init.body === 'string') bodies.push(JSON.parse(init.body))
    return new Promise<Response>((ok, no) => {
      init.signal?.addEventListener('abort', () => { try { end?.() } catch { /* già chiuso */ } no(new DOMException('x', 'AbortError')) })
      ok(reply())
    })
  }))
})
afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

const write = (text: string) => fireEvent.change(screen.getByLabelText('Messaggio'), { target: { value: text } })
const sendIt = () => act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Invia' })) })

describe('Chat', () => {
  it('invia, mostra la risposta mentre arriva e la salva', async () => {
    show(<Chat />)
    write('Ciao')
    await sendIt()
    await act(async () => { push('Buon'); push('giorno') })
    expect(await screen.findByText('Buongiorno')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Ferma la risposta' })).toBeTruthy()
    await act(async () => end())
    await waitFor(() => expect(getChat().busyId).toBeNull())
    expect(bodies[0]).toMatchObject({ model: 'alfa', stream: true, max_tokens: 512 })
    expect(JSON.parse(localStorage.getItem('alveare_chat_conversations_v1')!)[0]).toMatchObject({ title: 'Ciao', messages: [{ role: 'user' }, { role: 'assistant', content: 'Buongiorno' }] })
  })

  it('uscire dalla chat non interrompe la risposta', async () => {
    show(<Chat />)
    write('Ciao')
    await sendIt()
    cleanup()
    await act(async () => { push('ci sono'); end() })
    await waitFor(() => expect(getChat().list[0]?.messages[1]?.content).toBe('ci sono'))
  })

  it('fermare tiene il testo già arrivato, e non è un errore', async () => {
    show(<Chat />)
    write('Ciao')
    await sendIt()
    await act(async () => push('metà'))
    await screen.findByText('metà')
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Ferma la risposta' })) })
    await waitFor(() => expect(getChat().busyId).toBeNull())
    expect(getChat().list[0]?.messages[1]).toMatchObject({ content: 'metà' })
    expect(getChat().list[0]?.messages[1]?.error).toBeUndefined()
  })

  it('mostra l’errore del server e permette di riprovare senza ripetere la domanda', async () => {
    reply = () => new Response(JSON.stringify({ detail: 'modello spento' }), { status: 503 })
    show(<Chat />)
    write('Ciao')
    await sendIt()
    expect(await screen.findByText('modello spento')).toBeTruthy()
    reply = streaming
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Rifai la risposta' })) })
    await act(async () => { push('ok'); end() })
    await waitFor(() => expect(getChat().busyId).toBeNull())
    expect(getChat().list[0]?.messages.map((m) => m.content)).toEqual(['Ciao', 'ok'])
    expect(bodies[1]).toMatchObject({ messages: [{ role: 'system' }, { role: 'user', content: 'Ciao' }] })
  })

  it('con il modello spento non invia, ma con l’operaio sì', async () => {
    llm[0] = slot({ status: 'stopped' })
    show(<Chat />)
    write('Ciao')
    expect((screen.getByRole('button', { name: 'Invia' }) as HTMLButtonElement).disabled).toBe(true)
    expect(screen.getByText(/modello di conversazione è spento/)).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Con chi parli'), { target: { value: 'operaio' } })
    await sendIt()
    expect(bodies[0]).toMatchObject({ model: 'operaio', max_tokens: 4096 })
    await act(async () => end())
  })

  it('allega immagini e documenti trascinandoli', async () => {
    show(<Chat />)
    await act(async () => { fireEvent.drop(screen.getByRole('region', { name: 'Chat' }), { dataTransfer: { files: [new File(['x'], 'foto.png', { type: 'image/png' }), new File(['contenuto'], 'note.txt', { type: 'text/plain' })] } }) })
    await screen.findByText('note.txt', {}, { timeout: 15000 })  // il lettore di documenti si scarica al primo uso
    expect(screen.getByText('foto.png')).toBeTruthy()
    write('Guarda')
    await sendIt()
    const content = (bodies[0]!.messages as { content: { type: string; text?: string }[] }[]).at(-1)!.content
    expect(content.map((p) => p.type)).toEqual(['image_url', 'text', 'text'])
    expect(content[2]!.text).toContain('contenuto')
    await act(async () => end())
  }, 20000)

  it('importa conversazioni e rifiuta i file estranei', () => {
    expect(importChats('non è json')).toBe(false)
    expect(importChats('{"a":1}')).toBe(false)
    expect(importChats(JSON.stringify([{ id: 'x', title: 'Vecchia', messages: [{ role: 'user', content: 'a' }] }]))).toBe(true)
    show(<Chat />)
    expect(screen.getByRole('button', { name: 'Vecchia' })).toBeTruthy()
  })

  it('non rimanda al modello le risposte vuote', () => {
    const s = getChat().list[0]?.settings ?? { systemPrompt: '' }
    expect(toPayload([{ role: 'user', content: 'a' }, { role: 'assistant', content: '', error: 'x' }, { role: 'user', content: 'b' }], s as never)).toHaveLength(2)
  })
})

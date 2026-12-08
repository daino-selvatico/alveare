import { describe, expect, it } from 'vitest'
import { readStream, splitThinking, type Piece } from './stream'

const body = (...chunks: string[]) => new ReadableStream<Uint8Array>({ start(c) { chunks.forEach((x) => c.enqueue(new TextEncoder().encode(x))); c.close() } })
async function all(b: ReadableStream<Uint8Array>) { const out: Piece[] = []; for await (const p of readStream(b)) out.push(p); return out }

describe('readStream', () => {
  it('ricompone i pezzi spezzati a metà riga e ignora il resto', async () => {
    const out = await all(body('data: {"choices":[{"delta":{"con', 'tent":"Ciao"}}]}\n: ping\n\n', 'data: {rotto\ndata: {"choices":[{"delta":{"content":" a te"}}]}\n\ndata: [DONE]\n', 'data: {"choices":[{"delta":{"content":"dopo"}}]}\n'))
    expect(out.map((p) => p.text)).toEqual(['Ciao', ' a te'])
  })
  it('separa il ragionamento e legge la velocità', async () => {
    const out = await all(body('data: {"choices":[{"delta":{"reasoning_content":"mmh"}}]}\n', 'data: {"choices":[{"delta":{}}],"timings":{"predicted_per_second":51.5}}'))
    expect(out).toEqual([{ text: undefined, thinking: 'mmh', tps: undefined }, { text: undefined, thinking: undefined, tps: 51.5 }])
  })
  it('un errore nel flusso diventa un’eccezione', async () => {
    await expect(all(body('data: {"error":{"message":"memoria finita"}}\n'))).rejects.toThrow('memoria finita')
  })
})

describe('splitThinking', () => {
  it.each([
    ['<think>a</think>b', 'a', 'b'],
    ['<thought>a</thought>b', 'a', 'b'],
    ['<|channel>thought\na<channel|>b', 'a', 'b'],
    ['<|channel>thought\n<|channel>thought\n<channel|>risposta', '', 'risposta'],
    ['<|channel>thought\nthought\nragiono<channel|>risposta', 'ragiono', 'risposta'],
    ['<think>ancora in corso', 'ancora in corso', ''],
    ['solo testo', '', 'solo testo'],
  ])('%s', (input, thinking, text) => expect(splitThinking(input)).toEqual({ thinking, text }))
})

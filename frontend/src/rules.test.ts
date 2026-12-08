// Regole della roadmap verificate sul sorgente.
import { describe, expect, it } from 'vitest'
import en from './i18n/en.json'
import it_ from './i18n/it.json'

const sources = import.meta.glob(['./App.tsx', './{views,state,ui,api,chat,audio,live}/**/*.{ts,tsx}', '!./**/*.test.*', '!./api/schema.gen.ts'], { query: '?raw', import: 'default', eager: true }) as Record<string, string>

const keys = (o: object, p = ''): string[] => Object.entries(o).flatMap(([k, v]) => (typeof v === 'object' ? keys(v, `${p}${k}.`) : [p + k]))

describe('regole', () => {
  it('nessun nome di modello o di hardware nel codice delle viste nuove', () => {
    const bad = /gemma|qwen|kokoro|whisper|audio8|llama|radeon|ryzen|rtx|xdna/i
    expect(Object.keys(sources).length).toBeGreaterThan(5)
    expect(Object.entries(sources).filter(([, s]) => bad.test(s)).map(([f]) => f)).toEqual([])
  })

  it('italiano e inglese hanno le stesse chiavi', () => {
    expect(keys(it_).sort()).toEqual(keys(en).sort())
  })

  it('ogni chiave usata dalle viste nuove esiste', () => {
    const known = new Set(keys(it_))
    const used = Object.values(sources).flatMap((s) => [...s.matchAll(/\bt\('([\w.-]+)'/g)].map((m) => m[1]!))
    expect(used.filter((k) => !known.has(k))).toEqual([])
  })
})

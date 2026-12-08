import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { PcmPlayer } from './player'

let starts: number[]
let nodes: { onended: (() => void) | null; stop: () => void }[]
beforeEach(() => {
  starts = []
  nodes = []
  vi.stubGlobal('AudioContext', class {
    state = 'running'
    currentTime = 0
    destination = {}
    close = vi.fn(async () => {})
    createBuffer(_c: number, n: number, rate: number) { return { duration: n / rate, copyToChannel() {} } }
    createBufferSource() {
      const n = { buffer: null, connect() {}, disconnect() {}, start: (t: number) => starts.push(t), stop: vi.fn(), onended: null }
      nodes.push(n)
      return n
    }
  })
})
afterEach(() => vi.unstubAllGlobals())
const chunk = () => new Int16Array(1000)

describe('PcmPlayer', () => {
  it('aspetta due pezzi prima di cominciare, poi li accoda senza stacchi', () => {
    const p = new PcmPlayer(1000)
    p.push(chunk())
    expect(starts).toEqual([])
    expect(p.pending).toBe(1)
    p.push(chunk())
    p.push(chunk())
    expect(starts.map((s) => Math.round(s * 1000))).toEqual([15, 1015, 2015])
  })
  it('se il testo è corto suona anche con meno pezzi', () => {
    const p = new PcmPlayer(1000, 3)
    p.push(chunk())
    p.finish()
    expect(starts).toHaveLength(1)
  })
  it('con attesa 1 comincia subito', () => {
    const p = new PcmPlayer(1000, 1)
    p.push(chunk())
    expect(starts).toHaveLength(1)
  })
  it('avvisa alla fine solo quando è finito tutto', () => {
    const p = new PcmPlayer(1000, 1)
    const end = vi.fn()
    p.onEnded = end
    p.push(chunk())
    nodes[0]!.onended!()
    expect(end).not.toHaveBeenCalled()  // può ancora arrivare altro
    p.push(chunk())
    p.finish()
    expect(end).not.toHaveBeenCalled()
    nodes[1]!.onended!()
    expect(end).toHaveBeenCalledOnce()
  })
  it('fermare svuota tutto e non avvisa', () => {
    const p = new PcmPlayer(1000)
    const end = vi.fn()
    p.onEnded = end
    p.push(chunk()); p.push(chunk())
    p.stop()
    expect(nodes.every((n) => vi.mocked(n.stop).mock.calls.length === 1)).toBe(true)
    expect(p.pending).toBe(0)
    expect(p.playing).toBe(false)
    expect(end).not.toHaveBeenCalled()
  })
})

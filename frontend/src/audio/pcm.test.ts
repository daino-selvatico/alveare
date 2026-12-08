import { describe, expect, it } from 'vitest'
import { encodeWav, resample, toPcm16 } from './pcm'

describe('pcm', () => {
  it('non tocca l’audio già a 16 kHz e riduce 48 e 44,1 kHz', () => {
    const a = new Float32Array([0.1, 0.2])
    expect(resample(a, 16000)).toBe(a)
    expect(resample(new Float32Array(4800), 48000)).toHaveLength(1600)
    expect(resample(new Float32Array(4410).fill(0.5), 44100)).toHaveLength(1600)
    expect(resample(new Float32Array(4410).fill(0.5), 44100)[800]).toBeCloseTo(0.5)
  })
  it('satura nei limiti di Int16', () => {
    expect([...toPcm16(new Float32Array([2, -2, 0]))]).toEqual([32767, -32768, 0])
  })
  it('scrive un WAV mono a 16 bit', async () => {
    const blob = encodeWav(new Float32Array([0, 1]))
    const v = new DataView(await blob.arrayBuffer())
    expect(v.byteLength).toBe(48)
    expect(v.getUint32(0)).toBe(0x52494646)
    expect(v.getUint32(24, true)).toBe(16000)
    expect(v.getUint32(40, true)).toBe(4)
    expect(v.getInt16(46, true)).toBe(32767)
  })
})

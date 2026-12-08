// Audio condiviso da chat, Audio e Live: campioni float [-1, 1] mono, il server vuole 16 kHz.
export const RATE = 16000

export function resample(input: Float32Array, from: number, to: number = RATE): Float32Array {
  if (from === to || input.length === 0) return input
  const out = new Float32Array(Math.floor(input.length * (to / from)))
  const ratio = from / to
  for (let i = 0; i < out.length; i++) {
    const pos = i * ratio
    const a = Math.floor(pos)
    const b = Math.min(a + 1, input.length - 1)
    out[i] = input[a]! * (1 - (pos - a)) + input[b]! * (pos - a)
  }
  return out
}

export function toPcm16(input: Float32Array): Int16Array {
  const out = new Int16Array(input.length)
  for (let i = 0; i < input.length; i++) {
    const s = Math.max(-1, Math.min(1, input[i]!))
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff
  }
  return out
}

export function encodeWav(input: Float32Array, rate: number = RATE): Blob {
  const pcm = toPcm16(input)
  const head = new DataView(new ArrayBuffer(44))
  const text = (at: number, s: string) => { for (let i = 0; i < s.length; i++) head.setUint8(at + i, s.charCodeAt(i)) }
  text(0, 'RIFF'); head.setUint32(4, 36 + pcm.byteLength, true); text(8, 'WAVEfmt ')
  head.setUint32(16, 16, true); head.setUint16(20, 1, true); head.setUint16(22, 1, true)
  head.setUint32(24, rate, true); head.setUint32(28, rate * 2, true); head.setUint16(32, 2, true); head.setUint16(34, 16, true)
  text(36, 'data'); head.setUint32(40, pcm.byteLength, true)
  return new Blob([head.buffer, pcm.buffer as ArrayBuffer], { type: 'audio/wav' })
}

/** Converte un file audio qualsiasi (decodificato dal browser) in WAV mono 16 kHz. */
export async function fileToWav(file: Blob): Promise<Blob> {
  const ctx = new AudioContext()
  try {
    const audio = await ctx.decodeAudioData(await file.arrayBuffer())
    const mono = new Float32Array(audio.length)
    for (let c = 0; c < audio.numberOfChannels; c++) {
      const ch = audio.getChannelData(c)
      for (let i = 0; i < mono.length; i++) mono[i]! += ch[i]! / audio.numberOfChannels
    }
    return encodeWav(resample(mono, audio.sampleRate))
  } finally { await ctx.close() }
}

export class MicError extends Error {
  kind: 'insecure' | 'denied' | 'missing' | 'other'
  constructor(kind: MicError['kind'], message = '') { super(message); this.name = 'MicError'; this.kind = kind }
}

export interface Mic { rate: number; stop: () => Promise<void> }

// il processore gira nel thread audio; si carica da un Blob così non serve un file a parte
const WORKLET = `registerProcessor('alveare-mic', class extends AudioWorkletProcessor {
  constructor() { super(); this.buf = []; this.n = 0 }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0]
    if (ch) { this.buf.push(ch.slice()); this.n += ch.length
      if (this.n >= 2048) { const out = new Float32Array(this.n); let o = 0; for (const b of this.buf) { out.set(b, o); o += b.length }
        this.port.postMessage(out, [out.buffer]); this.buf = []; this.n = 0 } }
    return true
  }
})`

/** Apre il microfono e consegna blocchi di campioni già a 16 kHz. Lancia MicError con il motivo. */
export async function openMic(onSamples: (samples: Float32Array) => void): Promise<Mic> {
  if (!navigator.mediaDevices?.getUserMedia) throw new MicError(window.isSecureContext ? 'missing' : 'insecure')
  let stream: MediaStream
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } })
  } catch (e) {
    const name = e instanceof Error ? e.name : ''
    throw new MicError(name === 'NotAllowedError' ? 'denied' : name === 'NotFoundError' ? 'missing' : 'other', e instanceof Error ? e.message : '')
  }
  const ctx = new AudioContext()
  const release = async () => {
    stream.getTracks().forEach((track) => track.stop())
    if (ctx.state !== 'closed') await ctx.close()
  }
  try {
    if (ctx.state === 'suspended') await ctx.resume()
    const url = URL.createObjectURL(new Blob([WORKLET], { type: 'text/javascript' }))
    try { await ctx.audioWorklet.addModule(url) } finally { URL.revokeObjectURL(url) }
    const node = new AudioWorkletNode(ctx, 'alveare-mic', { numberOfOutputs: 0 })
    node.port.onmessage = (e: MessageEvent<Float32Array>) => onSamples(resample(e.data, ctx.sampleRate))
    ctx.createMediaStreamSource(stream).connect(node)
    return { rate: RATE, stop: async () => { node.port.onmessage = null; node.disconnect(); await release() } }
  } catch (e) {
    await release()
    throw new MicError('other', e instanceof Error ? e.message : String(e))
  }
}

export interface Recorder { finish: () => Promise<Blob>; cancel: () => Promise<void> }

export async function record(): Promise<Recorder> {
  const parts: Float32Array[] = []
  const mic = await openMic((s) => parts.push(s))
  return {
    cancel: mic.stop,
    finish: async () => {
      await mic.stop()
      const all = new Float32Array(parts.reduce((n, p) => n + p.length, 0))
      let at = 0
      for (const p of parts) { all.set(p, at); at += p.length }
      return encodeWav(all)
    },
  }
}

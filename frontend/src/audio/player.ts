// Riproduce pezzi di audio PCM16 uno dopo l'altro, senza stacchi.
export class PcmPlayer {
  onChunk: ((text: string) => void) | null = null
  onEnded: (() => void) | null = null
  private ctx: AudioContext | null = null
  private next = 0
  private nodes: AudioBufferSourceNode[] = []
  private timers: ReturnType<typeof setTimeout>[] = []
  private waiting: { pcm: Int16Array; text: string }[] = []
  private started = false
  private complete = false
  readonly rate: number
  readonly prebuffer: number

  /** `prebuffer`: pezzi da attendere prima di cominciare, perché la voce non si interrompa a metà. */
  constructor(rate: number, prebuffer = 2) {
    this.rate = rate
    this.prebuffer = Math.max(1, Math.min(5, prebuffer))
  }

  get pending(): number { return this.waiting.length }
  get playing(): boolean { return this.nodes.length > 0 }

  /** Da chiamare in risposta a un tocco: i browser non avviano l'audio da soli. */
  unlock(): void {
    this.ctx ??= new AudioContext({ sampleRate: this.rate })
    if (this.ctx.state === 'suspended') void this.ctx.resume()
  }

  push(pcm: Int16Array, text = ''): void {
    if (this.started) { this.schedule(pcm, text); return }
    this.waiting.push({ pcm, text })
    if (this.waiting.length >= this.prebuffer) this.flush()
  }

  /** Non arriverà altro: si suona subito anche quello che aspettava. */
  finish(): void {
    this.complete = true
    this.flush()
    if (!this.playing) this.onEnded?.()
  }

  stop(): void {
    this.waiting = []
    this.timers.forEach(clearTimeout)
    this.timers = []
    for (const n of this.nodes) { n.onended = null; try { n.stop() } catch { /* già finito */ } n.disconnect() }
    this.nodes = []
    this.started = false
    if (this.ctx && this.ctx.state !== 'closed') void this.ctx.close()
    this.ctx = null
  }

  private flush() {
    const items = this.waiting
    this.waiting = []
    this.started = this.started || items.length > 0
    for (const i of items) this.schedule(i.pcm, i.text)
  }

  private schedule(pcm: Int16Array, text: string) {
    if (pcm.length === 0) return
    this.unlock()
    const ctx = this.ctx!
    const data = new Float32Array(pcm.length)
    for (let i = 0; i < pcm.length; i++) data[i] = pcm[i]! / 32768
    const buffer = ctx.createBuffer(1, data.length, this.rate)
    buffer.copyToChannel(data, 0)
    const node = ctx.createBufferSource()
    node.buffer = buffer
    node.connect(ctx.destination)
    const at = Math.max(ctx.currentTime + 0.015, this.next)
    node.start(at)
    this.next = at + buffer.duration
    this.nodes.push(node)
    this.timers.push(setTimeout(() => this.onChunk?.(text), Math.max(0, (at - ctx.currentTime) * 1000)))
    node.onended = () => {
      this.nodes = this.nodes.filter((n) => n !== node)
      if (this.nodes.length === 0 && this.complete) this.onEnded?.()
    }
  }
}

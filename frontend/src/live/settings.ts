import type { LiveSettings } from './session'

const KEY = 'alveare_live_settings'
const DEFAULTS: LiveSettings = {
  maxContextTurns: 4, maxTokens: 120, temperature: 0.5, speed: 1, voice: '', ttsMode: 'server', minSilenceDuration: 0.35,
  enableThinking: false, systemPromptPreset: 'concise', customSystemPrompt: '',
}
export const canSpeak = typeof window !== 'undefined' && 'speechSynthesis' in window

export function loadSettings(): LiveSettings {
  try {
    const s = { ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY) ?? '{}') }
    return canSpeak ? s : { ...s, ttsMode: 'server' }
  } catch { return DEFAULTS }
}

export function saveSettings(s: LiveSettings): void {
  try { localStorage.setItem(KEY, JSON.stringify(s)) } catch { /* vale per questa visita */ }
}

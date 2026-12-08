# Protocolli vocali: `/ws/stt`, `/ws/tts`, `/ws/live` (versione 1)

La forma esatta di ogni messaggio è in `docs/contracts/ws.schema.json` (generato da `runtime/py/contracts.py`):
`SttClientMessage`/`SttServerMessage`, `TtsClientMessage`/`TtsServerMessage`, `LiveClientMessage`/`LiveServerMessage`.
Autenticazione come le altre API (`docs/security.md`).

**Versione.** Il server la dichiara nel campo `protocol`: in `ready` per `/ws/tts`, in `live_connected` per
`/ws/live`. Su `/ws/stt` il server non parla per primo: chi vuole conoscerla invia `{"action": "hello"}` e riceve
`{"type": "ready", "protocol": 1, ...}`. Se il campo manca, il server è precedente ai contratti (trattarlo come 1).
Dentro la stessa versione si aggiungono solo campi o messaggi, e i client ignorano quelli che non conoscono.

| canale | discriminante dal server | discriminante dal client | audio |
|---|---|---|---|
| `/ws/stt` (= `/api/stt/stream`) | `type` | `action` | client → server: frame binari PCM16 mono 16 kHz |
| `/ws/tts` (= `/api/tts/stream`) | `event` | `action` | server → client: frame binario PCM16 dopo ogni `chunk_meta` |
| `/ws/live` | `event` | `type` | client → server: PCM16 16 kHz binario (o `audio` in base64); server → client: `audio_chunk` con WAV in base64 |

Su `/ws/live` un `tts_error` riguarda un solo pezzo di voce: il turno **continua** e non va trattato come `error`.
Gli eventi `tool_call` e `tool_call_end` sono doppioni storici di `tool_call_start` e `tool_call_done`: i client nuovi
usano solo questi ultimi.

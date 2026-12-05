# Protocollo `WS /ws/state` (versione 1)

Stato in tempo reale per la web UI e l'app Android: sostituisce il polling di `/api/status`, `/api/logs` e dello
stato di setup e build.

## Connessione

`wss://<host>:8443/ws/state` (oppure `?logs=1` per ricevere anche le righe di log). Autenticazione come le altre
API (`docs/security.md`): token in `?token=` o in header. Senza permesso la connessione viene chiusa con `4401`
(token mancante) o `4403` (ruolo insufficiente).

## Messaggi dal server

Tutti hanno `type`, `seq` (intero crescente), `ts` (secondi epoch) e `data`.

| type | data | quando |
|---|---|---|
| `snapshot` | `{devices: [...], slots: [...], jobs: [...]}` e `protocol: 1` | primo messaggio |
| `device.updated` | un dispositivo (`GET /api/v1/devices`) | cambia un valore, al massimo ogni ~3 s |
| `slot.changed` | uno slot (`GET /api/v1/slots`) | cambia stato, modello, progresso... |
| `job.changed` | un job (`GET /api/v1/jobs`) | nuovo job o job aggiornato |
| `job.removed` | `{id}` | job uscito dalla cronologia |
| `log` | `{line}` | solo con `?logs=1` |
| `resync` | `{reason}` | il client è rimasto indietro: la connessione viene chiusa (codice 1013) |

Regole per il client:
- applicare gli eventi in ordine di `seq`; quelli con `seq` minore o uguale a quello dello snapshot sono già inclusi;
- su `resync` o su chiusura, riconnettersi e ripartire dallo snapshot (mai continuare con uno store parziale);
- gli elementi arrivano interi (non sono patch): si sostituisce l'elemento con lo stesso `id`.

I job privati (le deleghe all'operaio) arrivano solo ai client admin.

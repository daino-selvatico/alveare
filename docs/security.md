# Sicurezza: accesso, abbinamento, token

Alveare ascolta su tutta la rete locale (`0.0.0.0`) perché telefoni, app Android e altri PC devono raggiungerlo.
Per questo le richieste che **non** arrivano da questo PC passano da un controllo di accesso
(`runtime/py/auth.py`). Non è pensato per essere esposto su Internet: per l'accesso da fuori casa si usa la propria
VPN.

## Chi può fare cosa

| Provenienza | Ruolo |
|---|---|
| Questo PC (`127.0.0.1`/`::1`): browser locale, CLI, MCP | **admin**, sempre, senza token |
| Dispositivo della LAN **con token** | il ruolo del token: `user` o `admin` |
| Dispositivo della LAN **senza token** | dipende dalla modalità (sotto) |

**Riservato agli admin**:
- installare e cancellare modelli (`POST /api/models/setup`, `DELETE /api/models/*`);
- build dei kernel (`POST /api/control/build-kernels`);
- esecuzione degli strumenti (`POST /v1/tools/execute`);
- delega all'operaio (`/api/delegate*`) e il suo avvio/arresto (`/api/worker/start|stop`);
- creazione dei codici di abbinamento e gestione dei token.

**Ruolo `user`**: tutto il resto delle API: chat, voce (`/ws/live`, `/ws/stt`, `/ws/tts`), stato, slot, log,
configurazione di generazione.

**Sempre pubblici**: l'interfaccia web statica, `GET /api/version`, `GET /api/v1/whoami` e
`POST /api/v1/pairing/claim`.

## Modalità

- **`admin-only`** (default fino alla 1.0): dalla LAN senza token si accede come `user`. L'app Android attuale e
  il browser del telefono continuano a funzionare; le azioni pericolose rispondono `403`.
- **`strict`**: dalla LAN senza token si accede solo alle risorse pubbliche, il resto risponde `401` e i
  WebSocket vengono chiusi con codice `4401`. Diventerà il default alla 1.0, quando web UI e app Android sapranno
  abbinarsi da sole.

Si sceglie in `.alveare_config.json`:

```json
{"auth": {"mode": "strict", "cors_origins": []}}
```

oppure con la variabile `ALVEARE_AUTH_MODE` (ha la precedenza). Un valore sconosciuto vale `strict`.

## Abbinare un dispositivo

1. Sul PC di alveare: `./alveare pair` (ruolo `user`) oppure `./alveare pair --admin`. Stampa un codice
   `XXXX-XXXX` valido 10 minuti e monouso, gli indirizzi del server e l'**impronta SHA-256 del certificato**.
2. Sul dispositivo: `POST /api/v1/pairing/claim` con `{"code": "XXXX-XXXX", "device_name": "telefono"}`.
   La risposta contiene il token (`alv_…`), mostrato **una sola volta**.
3. Il dispositivo manda il token come `Authorization: Bearer alv_…`, oppure `X-Alveare-Token`, oppure
   `?token=alv_…` sui WebSocket.

Dopo 5 codici sbagliati in un minuto da uno stesso IP, quell'IP viene bloccato per il resto del minuto.

Gestione: `./alveare tokens` elenca i dispositivi (nome, ruolo, ultimo uso), `./alveare tokens revoke <id>` ne
revoca uno. Gli stessi comandi sono disponibili via API (`/api/v1/tokens`, solo admin).

I token sono salvati solo come hash SHA-256 in `~/.config/alveare/tokens.json` (permessi `0600`). Il segreto non
viene mai scritto su disco.

## Certificato HTTPS

`./alveare certs` (o il primo avvio con `--ssl`) genera un certificato self-signed valido 10 anni, con SAN per
`localhost`, `127.0.0.1`, l'hostname, `<hostname>.local` e gli IP della macchina al momento della generazione.
Validità lunga perché i client fissano l'impronta (pinning) invece di fidarsi di qualunque certificato: ogni
rinnovo richiederebbe di ri-abbinarli. Se cambia l'IP della macchina, rigenera il certificato e ri-abbina i
dispositivi.

## CORS

La web UI è servita dallo stesso server, quindi non serve CORS. Le richieste cross-origin sono ammesse solo da
`localhost`/`127.0.0.1` (sviluppo con Vite) e dalle origini elencate in `auth.cors_origins`. Nessuna credenziale
via cookie: i token viaggiano negli header.

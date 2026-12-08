# Alveare 1.0: piano di rifacimento

> Stato: **approvato** il 2026-12-05 (decisioni nella sezione 9). Scritto il 2026-12-04 a partire da tre inventari del codice (backend,
> web UI, app Android) su `rc-3.0` @ `4b276ff`. I riferimenti `file:riga` valgono per quel commit.

## 0. In una frase

Alveare 1.0 è un **server che conosce e descrive l'hardware e i modelli** (NPU, iGPU, eGPU CUDA, CPU), li
assegna su richiesta con regole verificate lato server, e una **sola interfaccia** (web responsive, installabile, e la
stessa dentro l'app Android) da cui si usa tutto: chat, audio, Live, modelli, dispositivi, operaio e deleghe.

## 1. Principi

1. **Il server decide e descrive, i client mostrano.** Nessun client conosce nomi di modelli, liste di dispositivi
   o regole di compatibilità. Oggi queste conoscenze sono duplicate in 3–5 punti (sezione 3).
2. **Una sola UI per tutti gli strumenti.** Il web è l'unica implementazione delle funzioni. Android aggiunge in
   codice nativo solo ciò che il browser non può fare: wake word, microfono in background, notifiche, TTS di sistema.
3. **Ogni dispositivo ha un nome preciso.** Basta "gpu" con quattro significati diversi: `npu0`, `igpu0` (Vulkan),
   `cuda0` (eGPU), `cpu`.
4. **Le scelte si basano su misure.** Le stime di memoria e le prestazioni si leggono dai file e dai benchmark,
   non si deducono dal nome del modello (vedi `/mnt/ProgettiNas/llm-bench`).
5. **Sicurezza di base prima delle funzioni.** Oggi chiunque sulla LAN può cancellare modelli o eseguire codice.
6. **Si procede per incrementi rilasciabili.** Ogni fase lascia `rc-3.0`/`main` funzionante, con test verdi e
   un livello di compatibilità finché tutti i client non sono migrati.

## 2. Punto di partenza (numeri)

| Area | Stato |
|---|---|
| Backend | `control_server.py` 3031 righe; 3 slot fissi (llm/stt/tts) + operaio separato; 15 proprietà "legacy" che puntano allo slot llm; ~45 endpoint HTTP/WS |
| Web UI | React 19 + Vite, ~17,8k righe; 4 componenti da 1.300–2.300 righe; ~960 stili inline; nessun router, store o client API; 116 test vitest verdi |
| Android | Kotlin, ~4,4k righe; satellite vocale (wake word Vosk, servizio microfono, Live WS) + pannello di controllo nativo; 52 test JVM; nessuna WebView; release non firmata |
| Sicurezza | nessuna autenticazione; CORS `*` con credenziali; bind su 0.0.0.0; certificato self-signed con IP LAN fisso; l'app Android accetta qualunque certificato (codice duplicato in 3 punti) |
| Versioni | tag `v2.2.1` (ultima release), `v3.0.0-alpha.2`; frontend `3.0.0-alpha.1`; Android `0.2.0-rc3.0` / versionCode 5; 0 fork |

## 3. Problemi da risolvere (dagli inventari)

### 3.1 Conoscenza duplicata nei client
- Liste di dispositivi scritte fisse in `gpu/npu/cpu`: web `ServerControl.jsx`, Android `ControlPanelActivity.kt:39`.
- Regola "Qwen non su NPU" in 3 punti nel backend (`control_server.py:614`, `:882`, CLI `alveare:455`) più 2 in Android.
- Riconoscimento di Kokoro/Audio8 dal nome in 5 punti del web e in `tts_factory.py`/`live_orchestrator.py`; voce e
  frequenza di campionamento predefinite ripetute in ~6 punti.
- Tabelle di alias dei modelli nel web (`CANONICAL_MODEL_MAP`) e in Android; risoluzione degli alias nel backend in 3
  posti con logiche diverse.
- Nomi dell'hardware scritti fissi ("Radeon 890M", "XDNA2", "Zen 5"): `control_server.py:342`, `ServerControl.jsx:435…`.

### 3.2 Bug concreti (da correggere in fase 1, ognuno con test)
1. **`/api/models/setup` rifiuta Whisper, Kokoro e Audio8.** La whitelist ammette solo gemma4, gemma4-e4b, llama,
   qwen e custom (`control_server.py:1442`), ma la UI invia l'`arch` del catalogo, quindi risponde 400.
2. **La CLI serve i pesi sbagliati.** `resolve_weights_dir` (`alveare:228`) manda qwen2.5-coder-14b, qwen3.5-9b e
   qwen3.6-27b sulla cartella `quantized_weights_qwen`.
3. **Il TTS usa il dispositivo dello slot LLM** (`state.device`) invece del proprio (`control_server.py:1624`, `1741`, `1983`).
4. **Il modello STT viene sostituito senza aggiornare lo slot.** `WhisperSTT.get_instance` chiamato coi default da
   `/api/stt`, `/ws/stt` e dagli upload può riportare su CPU uno slot STT su NPU (`whisper_stt.py:83`), e lo stato
   dello slot non lo riflette.
5. **La percentuale d'uso della NPU è inventata** (92,4 fissi, oppure 75 + tps×1,5: `control_server.py:412-423`).
   La NVIDIA non è rilevata affatto.
6. **Stima della memoria dal nome**: per un ordine sbagliato dei controlli qwen3.5-9b risulta 13 GB
   (`control_server.py:864`). STT e TTS non hanno nessun controllo di memoria.
7. **Il build dei kernel riusa `state.process`**, cioè il processo dello slot LLM (`control_server.py:2704`).
8. **Chiamate bloccanti dentro handler async**: `stop_slot` fino a ~8,5 s, `discover_models` che scansiona il
   disco a ogni chiamata, `/ws/chat` con urllib sincrono.
9. **Web**: i 6 pannelli restano montati anche quando sono nascosti, con WebSocket e microfono attivi; ci sono 5
   polling diversi dello stato; errori mostrati con `alert()`; quasi nessun controllo di `res.ok`.
10. **Android**: `onError` azzera la macchina a stati anche per un `tts_error`; "cancella memoria" non attende la
    conferma del server; il permesso WAKE_LOCK è dichiarato ma inutilizzato; manca la firma della release.

### 3.3 Sicurezza
Senza autenticazione possono essere chiamati da tutta la LAN: `/v1/tools/execute`, setup con `custom_script` o
`local_gguf_path`, `DELETE /api/models/{id}` (rmtree), build dei kernel. `/api/delegate` e start/stop dell'operaio
sono già limitati a localhost (commit `4b276ff`) come misura temporanea.

## 4. Architettura di arrivo

### 4.1 Modello dei dati (lato server)

```
Device    id (npu0|igpu0|cuda0|cpu), kind, nome reale rilevato, memoria totale/libera, utilizzo misurato,
          stato (ok|assente|driver rotto), backend disponibili
Engine    come si esegue un modello: alveare-native (npu|vulkan|cpu), llama.cpp (cuda|vulkan|cpu),
          whisper-worker, kokoro (torch cpu|cuda), audio8; dichiara i dispositivi che sa usare e come avviarsi
Model     manifest per modello installato: id, nome, task (chat|stt|tts|embedding), architettura, file,
          dimensione reale, engine compatibili, memoria richiesta per dispositivo (misurata o calcolata dai file),
          profili (es. operaio fast/long), voci (TTS), lingue (STT)
Slot      un'assegnazione attiva: id, task, modello, engine, dispositivo, profilo, stato, progresso, errore,
          metriche (tok/s, prefill, VRAM/RAM usate), proprietario (ui|live|operaio|api)
Job       lavori lunghi con progresso: installazione modello, build dei kernel, delega, benchmark
```

- **Un solo gestore degli slot** (`SlotManager`) sostituisce `ModelSlot`/`ServerState`, le proprietà legacy e il
  ciclo di vita separato dell'operaio. Tutti, compreso l'operaio, diventano slot con un engine.
- **Validazione centrale.** `assign(task, model, device, profile)` verifica la compatibilità engine↔dispositivo,
  la memoria disponibile e i conflitti (VRAM condivisa, banda RAM), poi risponde con un errore azionabile o con
  le alternative possibili.
- **Probe reali dei dispositivi**: XRT per la NPU (presenza e contesti attivi, niente percentuali inventate),
  Vulkan e sysfs per la iGPU, NVML per la NVIDIA (rilevando anche il "driver mismatch"), /proc per CPU e RAM e PSI
  per la pressione di memoria.
- **Lock** sullo stato, operazioni lunghe in thread o job, nessuna chiamata bloccante negli handler async.

### 4.2 API v1 (`/api/v1/...`)

| Risorsa | Endpoint |
|---|---|
| Dispositivi | `GET /devices` |
| Catalogo | `GET /models` (installati), `GET /catalog` (installabili), `POST /models` (installa → job), `DELETE /models/{id}` |
| Slot | `GET /slots`, `POST /slots` (assign), `DELETE /slots/{id}`, `POST /slots/{id}/restart` |
| Compatibilità | `GET /models/{id}/placements`: dispositivi e profili possibili, con memoria stimata e motivazione dei no |
| Job | `GET /jobs`, `GET /jobs/{id}`, `DELETE /jobs/{id}` (annulla) |
| Operaio e deleghe | `GET/POST /delegations`, `GET /delegations/{id}` (riusa `delegate.py`) |
| Stato in tempo reale | `WS /ws/state`: snapshot iniziale + eventi (device.updated, slot.changed, job.progress, log) |
| Inferenza | invariata e compatibile OpenAI: `/v1/chat/completions`, `/v1/audio/*`, `/v1/models` |
| Voce | `/ws/live`, `/ws/stt`, `/ws/tts` con **versione di protocollo** nel primo messaggio |

- Lo schema OpenAPI viene generato da FastAPI; i **tipi TypeScript** del client web sono generati dallo schema, e i
  messaggi WebSocket hanno uno schema documentato (`docs/protocols/*.md` + JSON Schema).
- I vecchi endpoint (`/api/status`, `/api/control/*`, `/api/control/slot/*`) restano come **livello di
  compatibilità** sopra il `SlotManager` finché non escono la web UI nuova e l'app Android aggiornata, poi vengono
  rimossi prima della 1.0.

### 4.3 Sicurezza
- **Abbinamento dei dispositivi**: la UI desktop mostra un QR con URL, impronta del certificato e token monouso.
  L'app Android e i browser della LAN lo scansionano o lo inseriscono e ricevono un **token per dispositivo**,
  revocabile dalla UI.
- Le richieste da localhost restano senza token, per CLI, MCP e il browser locale.
- **Il certificato self-signed viene fissato (pinning)** tramite l'impronta del QR, eliminando il "trust-all" di
  Android. Il SAN viene generato dagli IP e hostname reali, non da un IP scritto fisso.
- CORS limitato alle origini note; le azioni pericolose (setup con script, delete, tool execute, delega)
  richiedono il ruolo admin.

### 4.4 Web UI (una sola, anche per il telefono)
- **Struttura**: router con URL condivisibili; store unico alimentato da `/ws/state` (al posto di 5 polling); un
  client API tipizzato; gestione errori con toast e stati vuoti (niente `alert()`); viste montate solo quando
  servono.
- **Design system**: token CSS già presenti in `index.css`, componenti base (Button, Card, Select, Slider, Badge,
  Sheet, Toast), niente stili inline, mobile-first con 2–3 breakpoint, `prefers-color-scheme`, target touch di
  almeno 44px.
- **Viste**:
  - **Home/Risorse**: card per dispositivo (memoria, carico, chi lo usa); slot attivi con "sposta su…".
  - **Modelli**: installati e catalogo, installazione con job e progresso, compatibilità per dispositivo.
  - **Chat**: unifica Chat e il modello "operaio", con allegati e impostazioni di generazione.
  - **Audio**: STT e TTS.
  - **Live**: voce a voce.
  - **Operaio**: profili, stato, deleghe con diff e branch, avvio di una delega dalla UI.
  - **Benchmark**: integra il benchmark del NAS.
  - **Log**.
  - **Impostazioni**: dispositivi abbinati, sicurezza, lingua, tema.
- **Componenti giganti spezzati per responsabilità**: trasporto (hook per WS e audio), dominio, presentazione. Le
  utilità condivise vengono unificate: un player PCM, una cattura microfono con downsampling, un solo costruttore
  di URL WS.
- **PWA**: manifest, icone, service worker solo per la shell (niente cache delle API), installabile da Chrome su
  Android e desktop.
- **i18n**: tutte le stringhe passano per `it.json`/`en.json` (oggi ci sono ~30 stringhe italiane fisse nel codice).

### 4.5 Android ibrido
- **Nativo** (resta e si pulisce): servizio in foreground per il microfono, cattura con AEC/NS/AGC, wake word Vosk,
  pre-roll, riproduzione, TTS di sistema, notifiche, schermo sempre acceso, permessi.
- **WebView** a schermo intero con la web UI per tutto il resto. Il `ControlPanelActivity` e l'AlertDialog delle
  impostazioni vengono eliminati, e anche chat e trascrizione passano alla web UI.
- **Bridge JS↔nativo** (`window.AlveareNative`), stretto e versionato: stato del satellite, avvio e stop del
  servizio, mute, wake word sì/no, modalità Assistant/Live, scaricamento del modello Vosk. La web UI mostra questi
  controlli solo se il bridge è presente, quindi nel browser semplicemente non compaiono.
- Abbinamento via QR (sezione 4.3) con pinning del certificato; un solo client di rete al posto delle 3 copie
  del trust-all.
- Release firmata, `versionName 1.0.0` e `versionCode` che continua a crescere (6, 7, …).

## 5. Fasi

Taglie relative: **S** = qualche giorno, **M** = una-due settimane, **L** = più settimane, per una persona con
agenti. Ogni fase si chiude con test verdi, documentazione aggiornata e un tag `v1.0.0-alpha.N`.

### Fase 0: Sicurezza e igiene (S)
> **Stato (2026-12-05)**: fatta nella PR `v1/fase0`: token, abbinamento, ruoli, modalità admin-only/strict, CORS, SAN, bug 1–4 e 7 con test, pulizia, porte nei documenti. Restano per le fasi successive: abbinamento via QR nella UI (fase 3) e in Android con pinning (fase 4), e il passaggio a `strict` come default (1.0).
- Token, abbinamento minimo (anche senza QR all'inizio), ruoli admin e lettura; CORS ristretto; SAN dinamico.
- Correzione dei bug 1–4 e 7 della sezione 3.2, ognuno con test di regressione.
- Rimozione del codice morto (`App.css`, `_isSttActive`, template Vite); README e documentazione allineati
  (porte, versioni).
- **Fatto quando**: dalla LAN senza token le azioni pericolose rispondono 401/403 (test); 5 bug coperti da test.

### Fase 1: Backend v1, il server che descrive (L)
> **Stato**: divisa in 1a (dispositivi e catalogo in sola lettura, `docs/api-v1.md`), 1b (SlotManager ed engine, operaio compreso, compatibilità), 1c (job e `/ws/state`). 1a (#36), 1b (#37) e 1c (#38) unite. 1d divisa in due: **1d-1** (#39) porta nel catalogo le regole modello↔dispositivo rimaste nel control server (ripiego NPU→iGPU, controllo memoria, numero di layer letto da `config.json`: `Catalog.plan_legacy_start`) e aggiunge i test di contratto di `/ws/stt` e `/ws/tts` (`tests/test_ws_audio.py`); **1d-2** (questa PR) riduce `control_server.py` al montaggio dei router: la logica sta in `runtime/py/server/` (`context` stato condiviso, `engines` slot legacy, `routes_legacy`, `routes_models` setup/kernel, `routes_audio`, `tls`). Spostamento senza modifiche: route, OpenAPI e corpo delle funzioni identici (tranne due riferimenti a stato condiviso). Con la 1d la fase 1 è chiusa.
- `devices.py` (probe reali, compresa NVML), `catalog.py` (manifest per modello, generato dai `config.json`
  esistenti, con migrazione), `engines/` (alveare-native, llama.cpp, whisper, kokoro, audio8), `slots.py`
  (`SlotManager`), `jobs.py`, `events.py` (`/ws/state`).
- L'operaio diventa un engine llama.cpp dentro il `SlotManager`; `worker_engine.py` viene rifattorizzato, non
  buttato.
- Livello di compatibilità per gli endpoint vecchi; `control_server.py` diventa solo il montaggio dei router.
- **Fatto quando**:
  - nessuna regola modello↔dispositivo esiste fuori dal catalogo e dagli engine (verifica con grep nei test);
  - `/api/v1/devices` riporta i valori reali delle 4 unità;
  - le vecchie app web e Android funzionano ancora;
  - copertura dei test sul control plane: slot start/stop/validazione, setup, delete, `/ws/stt`, `/ws/tts`, eventi.

### Fase 2: Contratti (S, in parallelo con la fine della fase 1)
> **Stato**: fatta. Contratti in `runtime/py/contracts.py`, esportati in `docs/contracts/` (`tools/export_contracts.py`), tipi in `frontend/src/api/schema.gen.ts` (`npm run gen:api`), protocolli vocali in `docs/protocols/voice.md`, CI in `.github/workflows/ci.yml` (test senza hardware elencati in `tests/ci.txt`). Il lato web dei test di contratto è il controllo dei tipi (`npm run typecheck`).
- OpenAPI esportato in CI, tipi TS generati, JSON Schema per i 3 WebSocket con versione di protocollo, test di
  contratto da entrambi i lati.
- **Fatto quando**: la CI fallisce se il server invia un messaggio fuori contratto o se i tipi TS non sono aggiornati.

### Fase 3: Nuova web UI (L)
> **Stato**: **3a** fatta: shell in TypeScript (indirizzi con hash, stato da `/ws/state`, client API, avvisi), design "arnia dipinta" (un colore per tipo di dispositivo), viste Arnia, Modelli e Impostazioni con abbinamento QR. **3b** fatta: Operaio con le deleghe, Log in diretta, Benchmark dai risultati misurati, app installabile (PWA). **3c** fatta: Chat (anche con l'operaio), che continua a rispondere cambiando vista. **3d** fatta: Audio (trascrivi e parla), con le voci descritte dal server. **3e** fatta: Live. Tutte le viste sono nuove. **3f** fatta: prove Playwright in CI (ogni vista a 360, 768 e 1440 px con schermate, e accessibilità nei due temi). Con la 3f la fase 3 è chiusa; resta da verificare l'installazione come PWA con un certificato attendibile.
- Shell (router, store su `/ws/state`, client API, design system), poi le viste in ordine di rischio: Risorse e
  Modelli, Chat, Audio, Live, Operaio, Benchmark, Log, Impostazioni.
- Ogni vista nuova sostituisce la vecchia solo quando ha almeno gli stessi test. I 116 test esistenti si migrano,
  non si buttano.
- PWA e i18n completa.
- **Fatto quando**:
  - ogni funzione di oggi è raggiungibile da 360px a 1440px (screenshot automatici Playwright per ogni vista);
  - nessun nome di modello o dispositivo è scritto fisso nel codice UI (grep nei test);
  - Lighthouse PWA installabile.

### Fase 4: Android ibrido (M)
- WebView + bridge, abbinamento QR con pinning, rimozione del pannello nativo e del trust-all, release firmata,
  correzione dei bug Android della sezione 3.2.
- **Fatto quando**:
  - tutti gli strumenti della web UI funzionano dall'app;
  - wake word, Live e microfono in background funzionano come oggi;
  - i 52 test JVM sono verdi, più i test del bridge;
  - la checklist QA su dispositivo fisico (già prevista in `docs/verification-android.md`) è superata.

### Fase 5: Qualità e rilascio 1.0 (M)
- End-to-end:
  - Playwright desktop e mobile contro un backend con engine finti (come `tests/fixtures/fake_llama_server.py`);
  - smoke test sull'hardware vero;
  - benchmark di non regressione dell'operaio e della NPU.
- Documentazione utente (installazione, abbinamento, operaio/MCP), CHANGELOG con il reset di versione, release
  GitHub `v1.0.0` e APK firmato.

## 6. Parallelizzazione e coordinamento

- **Sessione kernel NPU** (`alveare-npu`, branch `perf/npu-gemv-core`): lavora su `runtime/cpp` e `kernels/`. La
  fase 1 tocca la parte Python, quindi i conflitti attesi sono minimi. Regola: l'interfaccia verso
  `alveare_runtime` (CLI `serve`, output di progresso) cambia solo d'accordo tra le due sessioni.
- Si possono svolgere in parallelo, ciascuna in un proprio worktree:
  - fase 0 sicurezza ↔ fase 0 bug;
  - fase 1 dispositivi/catalogo ↔ fase 1 engine;
  - fase 3 design system ↔ fase 1, appena l'API v1 è stabile;
  - fase 4 bridge nativo ↔ fase 3 viste.
- Le misure di prestazioni (NPU, operaio) non vanno fatte mentre l'altra parte usa la banda di memoria.

## 7. Versioni e rilascio

- **1.0.0 riparte la numerazione**: i tag `v2.x` e `v3.0.0-alpha.*` restano nella storia, le release vecchie si
  marcano come "pre-1.0", il CHANGELOG spiega il reset. Le prerelease intermedie si chiamano `v1.0.0-alpha.N` e
  poi `-beta.N`.
- Frontend `package.json` e Android `versionName` allineati a `1.0.0`; il `versionCode` Android continua a crescere.
- API: `/api/v1` stabile dalla 1.0; il protocollo WebSocket ha un numero di versione negoziato all'apertura.

## 8. Fuori dalla 1.0
- Multi-utente vero con account; accesso da Internet (si usa VPN/Tailscale, non l'esposizione diretta).
- Esecuzione distribuita su più PC (llama.cpp RPC).
- Riscrittura dei kernel CUDA in alveare (l'operaio resta llama.cpp).
- iOS.

## 9. Decisioni (prese il 2026-12-05)
1. **Branch**: `main` è l'unica linea. Ogni fase o pezzo di fase arriva con una PR verso `main`; gli altri branch
   sono stati cancellati, tutti già integrati.
2. **TypeScript** nella nuova UI, con i tipi generati dall'API.
3. **CSS nostro** sui token esistenti, senza librerie di componenti.
4. **Android con WebView** per la prima versione. Requisito esplicito: deve essere veloce, bella e funzionare bene.
   Se la WebView si rivela un limite, si rivaluta dopo la 1.0.
5. **Niente accesso da fuori casa** nella 1.0: chi vuole usa la propria VPN.

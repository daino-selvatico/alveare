# API v1

Le API `/api/v1` sono quelle stabili per la 1.0: il server descrive hardware, modelli e regole, e i client
(web UI, app Android, CLI, MCP) le mostrano senza conoscere nomi di modelli o dispositivi. Le API vecchie
(`/api/status`, `/api/control/*`) restano attive come livello di compatibilità finché i client non sono migrati.

Accesso: vedi `docs/security.md` (ruolo `user` per la lettura).

## Dispositivi: `GET /api/v1/devices`

Un elemento per dispositivo, con id stabile:

| id | tipo | cosa |
|---|---|---|
| `npu0` | `npu` | NPU AMD XDNA (driver `amdxdna`) |
| `igpu0` | `igpu` | GPU integrata AMD (driver `amdgpu`, Vulkan) |
| `cuda0` | `cuda` | GPU NVIDIA (driver `nvidia`), anche eGPU: `extra.connection` = `thunderbolt` o `pcie` |
| `cpu` | `cpu` | CPU e RAM di sistema |

Campi:
- `status`: `ok`, `driver_error`, `unavailable` (es. NVIDIA assegnata a `vfio-pci`) o `missing`.
- `status_detail`: messaggio azionabile, es. "driver aggiornato ma modulo del kernel vecchio: riavvia".
- `backends`: i backend disponibili sul dispositivo.
- `memory_total_mb`, `memory_used_mb`, `memory_free_mb`, `memory_kind`.
- `utilization_percent`.
- `measured`: per ogni grandezza dice **come** è stata misurata. Se non è misurabile il valore è `null`, mai
  inventato. Per la NPU la percentuale è la frazione di tempo con comandi completati (indica attività, non
  l'occupazione dei core).

Gli id non dipendono dall'ordine `card0`/`card1`, che cambia tra un avvio e l'altro. I comandi lenti
(`nvidia-smi`, `xrt-smi`, `lspci`) vengono eseguiti al massimo ogni 5 secondi.

## Modelli installati: `GET /api/v1/models`, `GET /api/v1/models/{id}`

Restituisce `id`, `name`, `task` (`text-generation` | `speech-to-text` | `text-to-speech`), `arch`, `engine`,
`path`, `size_mb` (dimensione reale, compresa la cache Hugging Face per Whisper/Kokoro/Audio8) e `source`
(`alveare-weights` | `gguf`). In `extra`, per i modelli da testo a voce: `voices` (`id`, `name`, `language`; la prima è
quella predefinita) e `cloning` (se sa imitare una registrazione).

Sono inclusi i GGUF per llama.cpp (l'operaio), cercati in `~/models/llm`; le cartelle si cambiano con
`catalog.gguf_dirs` in `.alveare_config.json`. Più alias che puntano alla stessa cartella di pesi compaiono una
volta sola.

## Dove può girare: `GET /api/v1/models/{id}/placements`

Per ogni dispositivo restituisce:
- `possible`;
- `reasons`: perché no, oppure avvisi che iniziano con `avviso:`;
- `backend` usato;
- `memory_needed_mb` e `memory_free_mb`;
- `default`: il dispositivo consigliato.

Le regole vivono **solo** in `runtime/py/catalog.py` (`ENGINES`, `ARCH_ENGINE`, `DEFAULT_ORDER`):

| engine | dispositivi |
|---|---|
| `alveare` (Gemma, Llama, Qwen) | npu (servono i kernel compilati per quel modello), igpu (shader Vulkan), cpu |
| `whisper` | npu (servono i kernel), igpu, cpu |
| `kokoro` | cpu, cuda |
| `audio8` | npu, cpu |
| `llama.cpp` | cuda, igpu. Per cuda la memoria richiesta è la RAM per i pesi che non stanno in VRAM |

## Slot: `GET /api/v1/slots`, `GET /api/v1/slots/{id}`

Uno slot è il posto in cui gira un modello:

| id | task | engine ammessi |
|---|---|---|
| `llm` | `text-generation` | `alveare` |
| `stt` | `speech-to-text` | `whisper` |
| `tts` | `text-to-speech` | `kokoro`, `audio8` |
| `operaio` | `text-generation` | `llama.cpp` (il modello a cui delegare) |

Campi: `status` (`stopped` | `starting` | `running` | `error`), `model` (id del catalogo, `null` se non
riconosciuto), `engines` (gli engine ammessi nello slot), `model_ref` (quello scritto nello slot, es. l'id Hugging Face), `engine`, `device` (id v1),
`progress`, `step`, `error`, `tok_per_sec`, `endpoint`, `busy` (operazione in corso), `extra` (per l'operaio:
profilo, richieste servite, inattività).

Lo stato è unico: le API vecchie, la modalità live e l'operaio (che si avvia alla prima richiesta e si scarica
quando è inattivo) cambiano gli stessi slot che si leggono qui.

### Caricare: `POST /api/v1/slots/{id}/load`

Corpo: `{"model": "<id>", "device": "<id v1>"}`; `device` è facoltativo (si usa quello consigliato dal
catalogo). Il modello si può indicare anche con l'id Hugging Face.

- `202`: caricamento avviato. Risposta `{"slot": ..., "job": ...}`: lo slot è in `starting` e il job
  (`slot.load`) si segue con `GET /api/v1/jobs/{id}` o su `/ws/state`. Lo slot riporta in `job` l'id del
  caricamento in corso.
- `404`: slot, modello o dispositivo sconosciuto.
- `409`: non si può, con i motivi in `reasons`. Casi: modello dell'engine sbagliato per lo slot; dispositivo non
  compatibile, senza kernel o senza memoria (la memoria del modello che esce dallo slot viene contata come
  libera); slot già in caricamento; operaio impegnato in una richiesta; GGUF senza profilo dell'operaio.

### Scaricare: `POST /api/v1/slots/{id}/unload`

Corpo facoltativo `{"force": true}`: serve solo per interrompere l'operaio mentre lavora.

Accesso: lettura e slot `llm`/`stt`/`tts` con ruolo `user` (come `/api/control/slot/*`); caricare e scaricare
l'`operaio` è riservato agli admin (come `/api/worker/start|stop`).

L'operaio usa profili tarati su un GGUF preciso (`worker.model_path` e `worker.profiles` in
`.alveare_config.json`): gli altri GGUF vengono rifiutati. llama.cpp sull'iGPU richiede un llama-server Vulkan
indicato in `catalog.llama_binaries.igpu`; quello per CUDA è di default il binario dell'operaio.

## Job: `GET /api/v1/jobs`, `GET /api/v1/jobs/{id}`, `DELETE /api/v1/jobs/{id}`

Le operazioni lunghe in un solo elenco, con id stabili e una cronologia degli ultimi 50 conclusi:

| kind | cosa | annullabile |
|---|---|---|
| `slot.load` | caricamento di uno slot (annullare = scaricarlo) | sì, tranne l'operaio |
| `model.install` | installazione di un modello | no |
| `kernels.build` | compilazione dei kernel | sì (termina la build) |
| `delegation` | lavoro delegato all'operaio (visibile solo agli admin) | no |

Campi: `id`, `kind`, `target`, `title`, `status` (`queued` | `running` | `done` | `failed` | `cancelled` |
`superseded`), `active`, `progress` (0-100 o `null` se non misurabile), `step`, `error`, `created`, `finished`,
`cancellable`, `private`, `detail`. `DELETE` annulla (admin): `409` se il job è concluso o non annullabile.

## Installare ed eliminare: `POST /api/v1/models`, `DELETE /api/v1/models/{id}`

`POST` (admin) accetta lo stesso corpo di `/api/models/setup` (`alias`, `arch`, `source_type`, `url_or_repo`, ...)
e risponde `202` con `{"job": ...}`; `409` se un'installazione è già in corso. `DELETE` (admin) rifiuta con `409`
un modello caricato in uno slot.

## Stato in tempo reale: `WS /ws/state`

Snapshot iniziale e poi eventi: vedi `docs/protocols/state.md`.

## Altro
- `GET /api/v1/catalog`: modelli installabili, con `engine`, `task`, `device_kinds` e `installed`.
- `GET /api/v1/benchmarks`: risultati dei benchmark dell'operaio, letti dalla cartella `benchmarks.dir` di
  `.alveare_config.json` (vuoto se non configurata).
- `GET /api/v1/engines`: la tabella degli engine.
- `GET /api/version`: versione e `api_v1: true`.

## Contratti

Lo schema di risposte e messaggi è in `docs/contracts/` (generato). Se cambi una risposta, aggiorna
`runtime/py/contracts.py` ed esegui `python tools/export_contracts.py && npm --prefix frontend run gen:api`.

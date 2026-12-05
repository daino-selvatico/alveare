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
(`alveare-weights` | `gguf`).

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

## Altro
- `GET /api/v1/catalog`: modelli installabili, con `engine`, `task`, `device_kinds` e `installed`.
- `GET /api/v1/engines`: la tabella degli engine.
- `GET /api/version`: versione e `api_v1: true`.

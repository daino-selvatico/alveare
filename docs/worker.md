# Operaio locale e delega

L'**operaio** è un LLM locale a cui un orchestratore (Claude Code con Opus/Fable, o altro) delega lavori minori,
come oggi si delega a un modello più piccolo: scrivere test, refactor meccanici, piccoli bugfix, documentazione,
riassunti di testi lunghi. Non sostituisce il modello di frontiera: lo affianca e parallelizza il lavoro, in locale e gratis.

Alveare non riscrive i kernel CUDA: avvia e governa un `llama-server` (llama.cpp, CUDA) sulla eGPU NVIDIA, con
i parametri ricavati dal benchmark in `/mnt/ProgettiNas/llm-bench` (`results/SUMMARY.md`).

## Architettura

```
orchestratore ──MCP──▶ tools/alveare_mcp.py ──HTTP──▶ control server (alveare)
                                                     ├─ /v1/worker/chat/completions ─┐
                                                     ├─ /v1/chat/completions (model "operaio")
                                                     └─ /api/delegate ── agente ─────┤
                                                                                     ▼
                                                      WorkerEngine ── coda seriale ── llama-server (CUDA)
```

* `runtime/py/worker_engine.py`: profili, governo delle risorse, ciclo di vita di llama-server.
* `runtime/py/delegate.py`: agente multi-turno che lavora in un **worktree git isolato**.
* `runtime/py/worker_api.py`: endpoint HTTP, montati da `control_server.py`.
* `tools/alveare_mcp.py`: server MCP stdio, senza dipendenze esterne.

## Scelte guidate dalle misure

| Misura (4070 Ti su Thunderbolt 3 + HX 470, Qwen3.6-35B-A3B Q4) | Scelta |
|---|---|
| Il parallelismo (`-np` 2/4) non aumenta il throughput: il prefill è già saturo | Coda **seriale**, `-np 1` |
| Ragionamento spento + MTP: decode ~74 tok/s a 32k, agente 3/3 in 62 s | Profilo **fast** (64k, `-ncmoe 28`) |
| Con MTP e `-ncmoe 28`, 128k va in OOM; `--fit` regge fino a 256k | Profilo **long** (256k, `--fit`) |
| La cache dinamica MoE (`--moe-cache-mib`) peggiora il prefill del 25% su PCIe x4 | Non usata |
| I system prompt degli agenti si ripetono a ogni turno | `cache_prompt` + `--cache-ram` (budget in MiB) |

Il profilo viene scelto **per richiesta** stimando i token: si tiene quello caricato se basta, altrimenti si passa al
più piccolo che contiene la richiesta (il cambio costa il caricamento del modello, ~10–40 s da NVMe).

## Governo delle risorse

* **RAM**: prima dell'avvio si verifica che restino `ram_margin_gb` (default 6 GB) liberi per il desktop dopo il
  caricamento; altrimenti errore esplicito, mai OOM.
* **CPU**: il processo gira in uno scope `systemd-run --user` con `CPUWeight=50` (il desktop ha peso 100) e `nice 5`.
  Con `memory_high_gb` si può aggiungere un tetto `MemoryHigh`.
* **Inattività**: dopo `idle_unload_s` (default 15 min) l'operaio viene scaricato e VRAM e RAM tornano libere.
  La richiesta successiva lo ricarica.
* Lo stato (`/api/worker/status`) espone RAM libera e pressione di memoria (PSI `avg10`).

## Delega

Riservata agli **admin**: da questo PC sempre, dalla LAN solo con un token admin (vedi `docs/security.md`).

`POST /api/delegate` `{task, repo, allowed_commands?, max_turns?, wait_s?}`, oppure lo strumento MCP `delegate`:

1. crea il worktree `../.alveare-delegate-<repo>/<id>` sul branch `alveare/delegate-<id>` dal HEAD del repo
   (il checkout dell'utente non viene toccato);
2. l'agente usa `list_files`, `read_file`, `grep`, `edit_file`, `write_file`, confinati al worktree (niente `.git`),
   e `run_command` limitato ai **prefissi permessi** (test/linter/git di sola lettura), eseguiti **senza shell**.
   Sono rifiutati argomenti con percorsi assoluti, `..` e opzioni che scrivono fuori dal worktree
   (`--basetemp`, `--output`, `-o`, `-c`, …). I comandi trovano prima il `.venv`/`venv` del repository;
3. a fine lavoro committa sul branch di delega e restituisce riepilogo, diffstat e diff **da rivedere**.

Per integrare: `git merge alveare/delegate-<id>` (o cherry-pick). Per eliminare:
`git worktree remove ../.alveare-delegate-<repo>/<id> && git branch -D alveare/delegate-<id>`.

## Configurazione

Chiave `worker` in `.alveare_config.json` (tutto opzionale; default in `WorkerConfig`):

```json
{
  "worker": {
    "binary": "/home/daino/llm-bench/llama.cpp/build/bin/llama-server",
    "model_path": "/home/daino/models/llm/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
    "port": 8090,
    "idle_unload_s": 900,
    "ram_margin_gb": 6,
    "profiles": {"fast": {"ncmoe": 28}, "long": {"ctx": 262144}}
  }
}
```

Il modello deve stare su disco locale: dal NAS (SMB) il caricamento richiede ~10 minuti invece di ~30 s.

### Più modelli

L'operaio può servire qualsiasi GGUF del catalogo: si sceglie caricando lo slot `operaio`
(`POST /api/v1/slots/operaio/load {"model": "<id>"}`). Il server acceso viene fermato e il prossimo avvio usa il
nuovo modello; la scelta resta in `worker.active_model` anche dopo un riavvio di alveare. Durante una richiesta
o una delega il cambio viene rifiutato (409).

Il catalogo cerca i GGUF nelle cartelle `catalog.gguf_dirs` (default `~/models/llm`) e in una loro sottocartella;
un GGUF diviso (`x-00001-of-00003.gguf`) è un solo modello, con la dimensione di tutte le parti. Se lo stesso file
è in più cartelle vince la prima, così una copia locale ha la precedenza su quella del NAS:

```json
{"catalog": {"gguf_dirs": ["/home/daino/models/llm", "/mnt/ProgettiNas/llm-bench/models"]}}
```

Impostazioni per modello, per nome del file (la prima parte se diviso), in `worker.models` sopra i preset di
`MODEL_PRESETS` (`worker_engine.py`):

```json
{"worker": {"models": {"Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf": {
  "default_profile": "fast",
  "ram_gb": 14, "load_mode": "mmap", "extra": ["--lazy-mode", "on"],
  "profiles": {"fast": {"ctx": 65536, "ncmoe": 20, "mtp": true}}
}}}}
```

* Un modello mai misurato riceve il profilo prudente `auto` (contesto 32k, `--fit on`, niente MTP).
* Con un profilo `mtp: true`, un sidecar `mtp-*.gguf` nella cartella del modello viene passato con `-md`
  (o si indica con `mtp_model`).
* `ram_gb` sostituisce la stima della RAM dalla dimensione dei file: serve per i modelli con tensori caricati
  dal disco su richiesta (tabelle PLE), che pesano su disco più di quanto occupano in RAM.

## Uso da Claude Code

```bash
claude mcp add alveare -e ALVEARE_URL=https://127.0.0.1:8443 -- python3 /home/daino/progetti/alveare/tools/alveare_mcp.py
```

Strumenti: `delegate`, `delegate_status`, `ask_operaio` (domanda singola, anche su testi lunghi), `operaio_status`.
Endpoint OpenAI-compatibile per altri client: `POST /v1/chat/completions` con `"model": "operaio"`
(campo opzionale `alveare_profile`: `fast` | `long`).

## Verifica

* `tests/test_worker_operaio.py`: profili, comandi, rifiuto per RAM, crash in avvio, scarico per inattività
  (con un finto llama-server), confinamento degli strumenti, delega end-to-end con modello scriptato su un repo git
  vero, handshake MCP.
* End-to-end reale (2026-12-04, control server di test su :8555, via MCP): rinomina di un'API su 3 file con alias
  deprecato. 62 s compreso il caricamento del modello, 7 turni, test 4/4 verificati in modo indipendente nel worktree,
  repo originale intatto.

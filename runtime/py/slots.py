"""Gestore unico degli slot (fase 1b, docs/ROADMAP_1.0.md §4.2).

Uno slot è un "posto" in cui gira un modello: `llm` (runtime alveare), `stt` (Whisper), `tts` (Kokoro/Audio8) e
`operaio` (llama.cpp, il modello a cui delegare).

Regole:
* lo stato vive in UN posto solo: per llm/stt/tts sono i `ModelSlot` del control server (gli stessi che leggono e
  scrivono le API vecchie, il log del runtime e la modalità live); per l'operaio è il `WorkerEngine`, che si avvia
  e si scarica anche da solo. La vista v1 viene ricalcolata a ogni lettura, mai copiata.
* cosa può girare dove lo decide il catalogo (`Catalog.placements`): qui si traduce soltanto fra gli id v1
  (`npu0`, `igpu0`, `cuda0`, `cpu`) e le stringhe vecchie (`npu`, `gpu`, `cpu`) che capiscono gli engine.
* caricare è asincrono: `load` controlla, avvia e risponde subito con lo slot in `starting`.
"""
from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from runtime.py.catalog import Catalog, Model, legacy_device_kind
from runtime.py.jobs import ACTIVE, Job, JobRegistry

# slot -> (task, engine ammessi, etichetta)
SLOTS: Dict[str, Dict[str, Any]] = {
    "llm": {"task": "text-generation", "engines": ["alveare"], "label": "Modello linguistico"},
    "stt": {"task": "speech-to-text", "engines": ["whisper"], "label": "Riconoscimento vocale"},
    "tts": {"task": "text-to-speech", "engines": ["kokoro", "audio8"], "label": "Sintesi vocale"},
    "operaio": {"task": "text-generation", "engines": ["llama.cpp"], "label": "Operaio (delega)"},
}

# tipo di dispositivo v1 -> stringa che capiscono gli engine (le API vecchie)
_TO_LEGACY = {"npu": "npu", "igpu": "gpu", "cpu": "cpu", "cuda": "gpu"}


class SlotError(Exception):
    """Errore con codice HTTP: 404 slot/modello sconosciuto, 409 non si può fare adesso o qui."""

    def __init__(self, status: int, message: str, reasons: Optional[List[str]] = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.reasons = reasons or []


@dataclass
class SlotView:
    id: str
    label: str
    task: str
    status: str  # stopped | starting | running | error
    model: Optional[str]  # id del catalogo, se riconosciuto
    model_ref: Optional[str]  # quello che c'è scritto nello slot (alias o id Hugging Face)
    engine: Optional[str]
    device: Optional[str]  # id v1
    progress: float = 0.0
    step: str = ""
    error: str = ""
    tok_per_sec: Optional[float] = None
    endpoint: Optional[str] = None
    busy: bool = False
    job: Optional[str] = None  # id del job di caricamento in corso
    engines: List[str] = field(default_factory=list)  # engine ammessi nello slot
    extra: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def device_id_for_kind(kind: Optional[str], devices: List[Dict]) -> Optional[str]:
    if not kind:
        return None
    return next((d["id"] for d in devices if d["kind"] == kind), None)


class SlotManager:
    def __init__(self, *, slots: Dict[str, Any], starters: Dict[str, Callable[[str, str], Any]],
                 stopper: Callable[[str], Any], worker_getter: Callable[[], Any],
                 catalog_getter: Callable[[], Catalog], devices_getter: Callable[[], List[Dict]],
                 log: Callable[[str], None] = print, run_async: Optional[Callable[[Callable[[], None]], None]] = None,
                 jobs: Optional[JobRegistry] = None):
        self._slots = slots  # i ModelSlot del control server (stato condiviso con le API vecchie)
        self._starters = starters  # slot -> fn(model_ref, device_legacy)
        self._stopper = stopper
        self._worker = worker_getter
        self._catalog = catalog_getter
        self._devices = devices_getter
        self.log = log
        self._run_async = run_async or (lambda fn: threading.Thread(target=fn, daemon=True).start())
        self._locks = {sid: threading.Lock() for sid in SLOTS}
        self.jobs = jobs or JobRegistry()
        self._jobs: Dict[str, Job] = {}  # slot -> ultimo job di caricamento

    # ------------------------------------------------------------------ lettura
    def lock(self, slot_id: str) -> threading.Lock:
        """Lo stesso lock lo prendono le API vecchie: niente avvii incrociati sullo stesso slot."""
        return self._locks[slot_id]

    def _resolve(self, ref: Optional[str], models: List[Model]) -> Optional[Model]:
        """Trova il modello del catalogo da alias, id Hugging Face o nome dopo la '/'."""
        if not ref:
            return None
        r = ref.lower()
        for m in models:
            if r == m.id.lower() or (m.hf_model_id and r == m.hf_model_id.lower()):
                return m
        tail = r.rsplit("/", 1)[-1]
        return next((m for m in models if m.id.lower() == tail
                     or (m.hf_model_id and m.hf_model_id.lower().rsplit("/", 1)[-1] == tail)), None)

    def _operaio_model(self, models: List[Model]) -> Optional[Model]:
        path = Path(self._worker().cfg.model_path)
        for m in models:
            if m.engine == "llama.cpp" and Path(m.path).resolve() == path.resolve():
                return m
        return None

    def _active_job(self, slot_id: str) -> Optional[str]:
        j = self._jobs.get(slot_id)
        if j is not None and j.status in ACTIVE and j.refresh is not None:
            j.refresh(j)
        return j.id if j is not None and j.status in ACTIVE else None

    def view(self, slot_id: str, devices: Optional[List[Dict]] = None, models: Optional[List[Model]] = None) -> SlotView:
        v = self._view(slot_id, devices, models)
        v.job = self._active_job(slot_id)
        return v

    def _view(self, slot_id: str, devices: Optional[List[Dict]] = None, models: Optional[List[Model]] = None) -> SlotView:
        if slot_id not in SLOTS:
            raise SlotError(404, f"slot '{slot_id}' sconosciuto")
        devices = self._devices() if devices is None else devices
        models = self._catalog().models() if models is None else models
        spec = SLOTS[slot_id]
        if slot_id == "operaio":
            eng = self._worker().engine
            st = eng.status_dict()  # sempre dal vivo: l'operaio si avvia e si scarica da solo
            m = self._operaio_model(models)
            return SlotView(id=slot_id, label=spec["label"], task=spec["task"], status=st["status"],
                            model=m.id if m else None, model_ref=st["model"], engine="llama.cpp", engines=list(spec["engines"]),
                            device=device_id_for_kind("cuda", devices),
                            progress=100.0 if st["status"] == "running" else 0.0,
                            step=f"profilo {st['profile']}" if st.get("profile") else "",
                            error=st.get("last_error") or "", endpoint=st.get("endpoint"), busy=bool(st.get("busy")),
                            extra={k: st.get(k) for k in ("profile", "profiles", "requests_served", "idle_s",
                                                          "idle_unload_s", "last_timings")})
        s = self._slots[slot_id]
        if s.process is not None and s.process.poll() is not None and s.status == "running":
            s.status, s.is_loaded = "stopped", False
        m = self._resolve(s.model, models)
        engine = m.engine if m else (spec["engines"][0] if len(spec["engines"]) == 1 else None)
        kind = legacy_device_kind(engine, s.device) if engine else None
        return SlotView(id=slot_id, label=spec["label"], task=spec["task"], status=s.status,
                        model=m.id if m else None, model_ref=s.model, engine=engine, engines=list(spec["engines"]),
                        device=device_id_for_kind(kind, devices), progress=s.load_progress, step=s.load_step,
                        error=s.last_error, tok_per_sec=s.tok_per_sec if slot_id == "llm" else None,
                        endpoint=f"http://{s.host}:{s.port}" if slot_id == "llm" else None,
                        busy=self._locks[slot_id].locked())

    def list(self) -> List[SlotView]:
        devices, models = self._devices(), self._catalog().models()
        return [self.view(sid, devices, models) for sid in SLOTS]

    # ------------------------------------------------------------------ scrittura
    def _free_after_unload(self, slot_id: str, devices: List[Dict], models: List[Model]) -> List[Dict]:
        """Lo slot occupato libera la sua memoria quando cambia modello: la si conta come libera."""
        cur = self._view(slot_id, devices, models)
        if cur.status not in ("running", "starting") or not cur.model:
            return devices
        m = next((x for x in models if x.id == cur.model), None)
        if m is None:
            return devices
        out = []
        for d in devices:
            d = dict(d)
            # i pesi stanno nella memoria del dispositivo (VRAM) oppure, per NPU/CPU/iGPU, nella RAM di sistema
            if d.get("memory_free_mb") is not None and (d["id"] == cur.device or d["kind"] == "cpu"):
                d["memory_free_mb"] = d["memory_free_mb"] + m.size_mb
            out.append(d)
        return out

    def load(self, slot_id: str, model_id: str, device: Optional[str] = None) -> SlotView:
        if slot_id not in SLOTS:
            raise SlotError(404, f"slot '{slot_id}' sconosciuto")
        spec = SLOTS[slot_id]
        cat = self._catalog()
        models = cat.models()
        m = self._resolve(model_id, models)
        if m is None:
            raise SlotError(404, f"modello '{model_id}' non installato")
        if m.engine not in spec["engines"]:
            raise SlotError(409, f"'{m.id}' ({m.engine}) non va nello slot '{slot_id}'",
                            [f"lo slot '{slot_id}' accetta: {', '.join(spec['engines'])}"])
        devices = self._devices()
        placements = cat.placements(m, self._free_after_unload(slot_id, devices, models))
        if device is None:
            p = next((p for p in placements if p.default), None)
            if p is None:
                reasons = [f"{p.device}: {r}" for p in placements for r in p.reasons]
                raise SlotError(409, f"'{m.id}' non può girare su nessun dispositivo", reasons)
        else:
            p = next((p for p in placements if p.device == device), None)
            if p is None:
                raise SlotError(404, f"dispositivo '{device}' sconosciuto")
            if not p.possible:
                raise SlotError(409, f"'{m.id}' non può girare su {device}", p.reasons)

        if slot_id == "operaio":
            return self._load_operaio(m, p.device)

        lock = self._locks[slot_id]
        if not lock.acquire(blocking=False):
            raise SlotError(409, f"lo slot '{slot_id}' sta già cambiando modello")
        try:
            if self._slots[slot_id].status == "starting":
                raise SlotError(409, f"lo slot '{slot_id}' sta già caricando un modello")
            legacy = _TO_LEGACY[p.kind]
            ref = m.id
            if slot_id in ("stt", "tts") and m.hf_model_id:
                ref = m.hf_model_id  # gli engine audio si aspettano l'id Hugging Face (come le API vecchie)
            self.log(f"[Slot {slot_id}] carico {m.id} su {p.device} ({p.backend})")
            # il job nasce prima dell'avvio: un caricamento velocissimo non deve sfuggire
            job = self.jobs.create("slot.load", slot_id, f"Carico {m.id} su {p.device}", status="running",
                                   progress=0.0, cancellable=True, detail={"model": m.id, "device": p.device})
            self._jobs[slot_id] = job
            ok = self._starters[slot_id](ref, legacy)
            s = self._slots[slot_id]
            if ok is False:
                job.finish("failed", s.last_error or f"avvio di '{m.id}' fallito")
                raise SlotError(409, s.last_error or f"avvio di '{m.id}' fallito")
            job.refresh = self._slot_job_refresher(slot_id, s.start_time)
            job.cancel = lambda j, sid=slot_id: self._cancel_load(sid)
            job.refresh(job)
        finally:
            lock.release()
        return self.view(slot_id)

    def _slot_job_refresher(self, slot_id: str, marker: float) -> Callable[[Job], None]:
        """Lo stato del job si ricava dallo slot. `start_time` distingue questo caricamento da uno successivo."""
        def refresh(j: Job) -> None:
            s = self._slots[slot_id]
            if s.start_time != marker:
                j.finish("superseded", step="sostituito da un altro caricamento")
            elif s.status == "running":
                j.finish("done", step=s.load_step or "pronto")
            elif s.status == "error":
                j.finish("failed", s.last_error or "errore di caricamento")
            elif s.status == "stopped":
                j.finish("cancelled", step="slot arrestato")
            else:
                j.progress, j.step = s.load_progress, s.load_step
        return refresh

    def _cancel_load(self, slot_id: str) -> None:
        with self._locks[slot_id]:
            self._stopper(slot_id)

    def _load_operaio(self, m: Model, device: str) -> SlotView:
        svc = self._worker()
        eng = svc.engine
        if eng.serial.locked():
            raise SlotError(409, "l'operaio sta lavorando a una richiesta: riprova quando ha finito")
        lock = self._locks["operaio"]
        if not lock.acquire(blocking=False):
            raise SlotError(409, "l'operaio si sta già avviando")
        try:  # un GGUF diverso da quello attuale: si cambia modello (il server acceso viene fermato)
            svc.use_model(m.path)
        except Exception as e:
            lock.release()
            raise SlotError(409, str(e))
        profile = svc.cfg.profiles[svc.cfg.default_profile]
        if not eng.is_alive():
            eng.status = "starting"  # visibile subito; se è già acceso, ensure() non lo tocca
        # ensure() blocca fino a server pronto: è il thread a chiudere il job (avvio non interrompibile)
        job = self.jobs.create("slot.load", "operaio", f"Avvio operaio ({m.id}, profilo {profile.name})",
                               status="running", detail={"model": m.id, "device": device, "profile": profile.name})
        self._jobs["operaio"] = job

        def run():
            try:
                eng.ensure(profile)
                job.finish("done", step=f"pronto (profilo {profile.name})")
            except Exception as e:  # lo stato di errore lo imposta già l'engine
                self.log(f"[Slot operaio] avvio fallito: {e}")
                job.finish("failed", str(e))
            finally:
                lock.release()

        self._run_async(run)
        return self.view("operaio")

    def unload(self, slot_id: str, force: bool = False) -> SlotView:
        if slot_id not in SLOTS:
            raise SlotError(404, f"slot '{slot_id}' sconosciuto")
        if slot_id == "operaio":
            eng = self._worker().engine
            if eng.serial.locked() and not force:
                raise SlotError(409, "l'operaio sta lavorando a una richiesta (usa force per interromperla)")
            eng.stop()
            return self.view(slot_id)
        j = self._jobs.get(slot_id)
        if j is not None and j.status in ACTIVE:
            j.finish("cancelled", step="slot scaricato")
        with self._locks[slot_id]:
            self._stopper(slot_id)
        return self.view(slot_id)

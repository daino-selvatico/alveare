"""Job: le operazioni lunghe (caricare uno slot, installare un modello, compilare i kernel, deleghe) viste in un
solo elenco con id stabili (fase 1c, docs/ROADMAP_1.0.md §4.2).

Un job non duplica lo stato dell'operazione: finché è attivo, `refresh` lo ricalcola da chi fa davvero il lavoro
(lo slot, il setup, il processo di build). Quando finisce viene congelato e resta nella cronologia (limitata).
Le deleghe arrivano da un provider esterno (`DelegateManager`) e sono private: solo gli admin le vedono.
"""
from __future__ import annotations

import itertools
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

ACTIVE = ("queued", "running")
FINAL = ("done", "failed", "cancelled", "superseded")


class JobError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class Job:
    id: str
    kind: str  # slot.load | model.install | kernels.build | delegation
    target: str  # slot, alias del modello, ...
    title: str
    status: str = "queued"  # queued | running | done | failed | cancelled | superseded
    progress: Optional[float] = None  # 0-100, None se non misurabile
    step: str = ""
    error: str = ""
    created: float = field(default_factory=time.time)
    finished: float = 0.0
    cancellable: bool = False
    private: bool = False  # visibile solo agli admin
    detail: Dict[str, Any] = field(default_factory=dict)
    # non serializzati
    refresh: Optional[Callable[["Job"], None]] = field(default=None, repr=False, compare=False)
    cancel: Optional[Callable[["Job"], None]] = field(default=None, repr=False, compare=False)

    def as_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("refresh", None)
        d.pop("cancel", None)
        d["active"] = self.status in ACTIVE
        return d

    def finish(self, status: str, error: str = "", step: Optional[str] = None) -> None:
        if self.status in FINAL:
            return
        self.status, self.error, self.finished = status, error, time.time()
        if status == "done":
            self.progress = 100.0
        if step is not None:
            self.step = step
        self.cancellable = False


class JobRegistry:
    def __init__(self, history: int = 50):
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.RLock()
        self._history = history
        self._seq = itertools.count(1)
        self._providers: List[Callable[[], List[Job]]] = []

    def add_provider(self, fn: Callable[[], List[Job]]) -> None:
        """Job gestiti altrove (es. deleghe): letti dal vivo a ogni elenco."""
        self._providers.append(fn)

    def create(self, kind: str, target: str, title: str, **kw) -> Job:
        with self._lock:
            job = Job(id=f"{kind.split('.')[0]}-{next(self._seq)}-{int(time.time())}", kind=kind, target=target,
                      title=title, **kw)
            self._jobs[job.id] = job
            self._trim()
            return job

    def _trim(self) -> None:
        done = sorted((j for j in self._jobs.values() if j.status in FINAL), key=lambda j: j.finished)
        for j in done[:max(0, len(done) - self._history)]:
            del self._jobs[j.id]

    def refresh(self) -> None:
        with self._lock:
            for j in list(self._jobs.values()):
                if j.status in ACTIVE and j.refresh is not None:
                    try:
                        j.refresh(j)
                    except Exception as e:  # un job rotto non deve fermare gli altri
                        j.finish("failed", f"stato non leggibile: {e}")
            self._trim()

    def list(self, include_private: bool = True) -> List[Job]:
        self.refresh()
        with self._lock:
            jobs = list(self._jobs.values())
        for p in self._providers:
            try:
                jobs += p()
            except Exception:
                pass
        if not include_private:
            jobs = [j for j in jobs if not j.private]
        return sorted(jobs, key=lambda j: j.created, reverse=True)

    def get(self, job_id: str, include_private: bool = True) -> Job:
        j = next((x for x in self.list(include_private) if x.id == job_id), None)
        if j is None:
            raise JobError(404, f"job '{job_id}' sconosciuto")
        return j

    def cancel(self, job_id: str) -> Job:
        j = self.get(job_id)
        if j.status not in ACTIVE:
            raise JobError(409, f"il job è già concluso ({j.status})")
        if not j.cancellable or j.cancel is None:
            raise JobError(409, "questo job non si può annullare")
        j.cancel(j)
        j.finish("cancelled", step="annullato")
        return j

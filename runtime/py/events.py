"""Stato in tempo reale: `WS /ws/state` (fase 1c, protocollo in docs/protocols/state.md).

Il client riceve uno snapshot (`devices`, `slots`, `jobs`) e poi solo gli eventi che lo cambiano:
`device.updated`, `slot.changed`, `job.changed`, `job.removed` e, se richiesto, `log`.
Ogni messaggio ha `seq` crescente. Se un client resta indietro (coda piena) riceve `resync` e la connessione viene
chiusa: deve riconnettersi e ripartire dallo snapshot, così lo store della UI non diverge mai in silenzio.

Il ticker gira dall'avvio del server (non solo con client connessi) perché è lui a far avanzare i job; le letture
lente (sysfs, nvidia-smi, filesystem del catalogo) vanno nel threadpool, mai sull'event loop.
"""
from __future__ import annotations

import asyncio
import itertools
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

PROTOCOL_VERSION = 1


@dataclass
class Subscriber:
    queue: "asyncio.Queue[Dict[str, Any]]"
    admin: bool
    logs: bool
    overflow: bool = False


@dataclass
class _Sections:
    devices: Dict[str, Dict] = field(default_factory=dict)
    slots: Dict[str, Dict] = field(default_factory=dict)
    jobs: Dict[str, Dict] = field(default_factory=dict)


class EventHub:
    def __init__(self, *, devices: Callable[[], List[Dict]], slots: Callable[[], List[Dict]],
                 jobs: Callable[[], List[Dict]], interval_s: float = 1.0, device_every: int = 3,
                 queue_size: int = 512, run_sync: Optional[Callable] = None):
        self._read = {"devices": devices, "slots": slots, "jobs": jobs}
        self.interval_s = interval_s
        self.device_every = max(1, device_every)
        self.queue_size = queue_size
        self._run_sync = run_sync  # es. fastapi.concurrency.run_in_threadpool
        self._seq = itertools.count(1)
        self.seq = 0
        self._subs: List[Subscriber] = []
        self._state = _Sections()
        self._ticks = 0
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._task: Optional[asyncio.Task] = None
        self._tick_lock = asyncio.Lock()  # ticker e nuovi client non leggono/confrontano lo stato insieme

    # ------------------------------------------------------------------ lettura
    async def _call(self, fn: Callable[[], Any]) -> Any:
        if self._run_sync is not None:
            return await self._run_sync(fn)
        return fn()

    async def _read_section(self, name: str) -> Dict[str, Dict]:
        rows = await self._call(self._read[name])
        return {r["id"]: r for r in rows}

    async def tick(self, force_devices: bool = False) -> None:
        """Rilegge lo stato e pubblica le differenze. Chiamabile a mano nei test."""
        async with self._tick_lock:
            await self._tick(force_devices)

    async def _tick(self, force_devices: bool) -> None:
        self._ticks += 1
        sections = ["slots", "jobs"]
        if force_devices or self._ticks % self.device_every == 1 or not self._state.devices:
            sections.insert(0, "devices")
        for name in sections:
            try:
                new = await self._read_section(name)
            except Exception:
                continue  # una lettura fallita non ferma le altre; riprova al prossimo giro
            old = getattr(self._state, name)
            setattr(self._state, name, new)
            ev = {"devices": "device.updated", "slots": "slot.changed", "jobs": "job.changed"}[name]
            for key, row in new.items():
                if old.get(key) != row:
                    self._publish(ev, row)
            if name == "jobs":
                for key in old.keys() - new.keys():
                    self._publish("job.removed", {"id": key, "private": old[key].get("private", False)})

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        while True:
            try:
                await self.tick()
            except Exception:
                pass
            await asyncio.sleep(self.interval_s)

    def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        if self._task is None:
            self._task = self._loop.create_task(self.run())

    # ------------------------------------------------------------------ pubblicazione
    def _publish(self, type_: str, data: Dict[str, Any]) -> None:
        self.seq = next(self._seq)
        msg = {"type": type_, "seq": self.seq, "ts": time.time(), "data": data}
        private = type_.startswith("job.") and bool(data.get("private"))
        for sub in list(self._subs):
            if sub.overflow or (private and not sub.admin) or (type_ == "log" and not sub.logs):
                continue
            try:
                sub.queue.put_nowait(msg)
            except asyncio.QueueFull:
                sub.overflow = True
                try:  # spazio per il messaggio di resync: si svuota la coda, il client ripartirà dallo snapshot
                    while True:
                        sub.queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                sub.queue.put_nowait({"type": "resync", "seq": self.seq, "ts": time.time(),
                                      "data": {"reason": "client troppo lento: riconnettersi"}})

    def log(self, line: str) -> None:
        """Da qualsiasi thread; non solleva mai e non blocca (la chiama append_log ovunque)."""
        loop = self._loop
        if loop is None or loop.is_closed() or not self._subs:
            return
        try:
            loop.call_soon_threadsafe(self._publish, "log", {"line": line})
        except Exception:
            pass

    # ------------------------------------------------------------------ client
    async def subscribe(self, admin: bool, logs: bool = False) -> tuple:
        """Restituisce (subscriber, snapshot). Lo snapshot è letto ora, così è aggiornato anche col ticker fermo."""
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        await self.tick(force_devices=True)
        sub = Subscriber(queue=asyncio.Queue(self.queue_size), admin=admin, logs=logs)
        self._subs.append(sub)
        jobs = [j for j in self._state.jobs.values() if admin or not j.get("private")]
        snapshot = {"type": "snapshot", "seq": self.seq, "ts": time.time(), "protocol": PROTOCOL_VERSION,
                    "data": {"devices": list(self._state.devices.values()), "slots": list(self._state.slots.values()),
                             "jobs": jobs}}
        return sub, snapshot

    def unsubscribe(self, sub: Subscriber) -> None:
        if sub in self._subs:
            self._subs.remove(sub)

    @property
    def subscribers(self) -> int:
        return len(self._subs)

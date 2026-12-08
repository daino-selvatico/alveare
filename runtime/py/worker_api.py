"""Endpoint HTTP dell'operaio locale e della delega (router FastAPI montato dal control server)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from runtime.py import contracts as c
from runtime.py.delegate import DEFAULT_ALLOWED_COMMANDS, DelegateManager
from runtime.py.worker_engine import WorkerConfig, WorkerEngine, WorkerError

WORKER_MODEL_NAMES = {"operaio", "worker", "alveare-operaio"}
LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def require_local(request: Request) -> None:
    """Delega e gestione dell'operaio: solo admin (da localhost, o dalla LAN con token admin).

    Il ruolo lo mette AuthMiddleware in scope["state"]; senza middleware (app di test) vale solo il loopback."""
    role = (request.scope.get("state") or {}).get("alveare_role")
    if role == "admin":
        return
    host = request.client.host if request.client else ""
    if role is None and host in LOOPBACK:
        return
    raise HTTPException(403, "delega e gestione dell'operaio sono riservate agli admin (localhost o token admin)")


class WorkerStartRequest(BaseModel):
    profile: Optional[str] = None


class DelegateRequest(BaseModel):
    task: str
    repo: str
    allowed_commands: Optional[List[str]] = None
    max_turns: int = 30
    wait_s: float = 0  # >0: attende fino a tanto la fine del lavoro prima di rispondere


class WorkerService:
    def __init__(self, cfg_dict: Optional[Dict[str, Any]], log: Callable[[str], None],
                 on_model_change: Optional[Callable[[str], None]] = None):
        """`cfg_dict` è la sezione "worker" della configurazione; `active_model` (se c'è) è il GGUF scelto
        l'ultima volta, `on_model_change` lo salva quando si cambia modello."""
        cfg_dict = dict(cfg_dict or {})
        active = cfg_dict.pop("active_model", None)
        self.base_cfg = WorkerConfig.from_dict(cfg_dict)
        self.cfg = self.base_cfg
        self.log = log
        self.on_model_change = on_model_change
        if active and Path(active).exists():
            try:
                self.cfg = self.base_cfg.for_model(active)
            except WorkerError as e:
                log(f"[Operaio] modello salvato non utilizzabile ({e}): uso {self.base_cfg.model_path}")
        self.engine = WorkerEngine(self.cfg, log=log)
        self.delegates = DelegateManager(self.engine.chat, log=log)

    def use_model(self, path: str) -> bool:
        """Sceglie il GGUF servito dall'operaio. Rifiuta mentre sta lavorando (la richiesta in corso verrebbe
        troncata). Restituisce True se il modello è cambiato."""
        if self.engine.serial.locked():
            raise WorkerError("l'operaio sta lavorando a una richiesta: riprova quando ha finito")
        new = self.base_cfg.for_model(path)
        changed = self.engine.use_config(new)
        self.cfg = new
        if changed:
            self.log(f"[Operaio] modello: {Path(path).name} (profili: {', '.join(new.profiles)})")
            if self.on_model_change:
                try:
                    self.on_model_change(str(path))
                except Exception as e:  # salvare la scelta non deve impedire il cambio
                    self.log(f"[Operaio] scelta del modello non salvata: {e}")
        return changed

    async def chat_completions(self, body: Dict[str, Any]):
        engine = self.engine
        if not body.get("stream"):
            try:
                data = await run_in_threadpool(engine.chat, body)
            except WorkerError as e:
                raise HTTPException(status_code=503, detail=str(e))
            return JSONResponse(content=data)

        # streaming: si prende il posto in coda (in un thread, l'attesa può essere lunga), poi si inoltra
        await run_in_threadpool(engine.serial.acquire)
        try:
            prepared = await run_in_threadpool(engine.prepare, body)
        except WorkerError as e:
            engine.serial.release()
            raise HTTPException(status_code=503, detail=str(e))
        except Exception:
            engine.serial.release()
            raise

        async def gen():
            try:
                async with httpx.AsyncClient(timeout=engine.cfg.request_timeout_s) as client:
                    async with client.stream("POST", f"{engine.base_url}/v1/chat/completions", json=prepared) as r:
                        async for chunk in r.aiter_bytes():
                            yield chunk
            except httpx.HTTPError as e:
                yield f"data: {json.dumps({'error': {'message': f'operaio: {e}'}})}\n\n".encode()
            finally:
                import time as _t
                engine.last_used = _t.time()
                engine.requests_served += 1
                engine.serial.release()

        return StreamingResponse(gen(), media_type="text/event-stream")


def create_worker_router(service_getter: Callable[[], WorkerService]) -> APIRouter:
    r = APIRouter()

    @r.get("/api/worker/status", responses=c.doc(c.WorkerStatus))
    def worker_status():
        return service_getter().engine.status_dict()

    @r.post("/api/worker/start", responses=c.doc(c.WorkerStatus), dependencies=[Depends(require_local)])
    async def worker_start(req: WorkerStartRequest):
        svc = service_getter()
        name = req.profile or svc.cfg.default_profile
        if name not in svc.cfg.profiles:
            raise HTTPException(400, f"profilo sconosciuto '{name}'")
        try:
            await run_in_threadpool(svc.engine.ensure, svc.cfg.profiles[name])
        except WorkerError as e:
            raise HTTPException(503, str(e))
        return svc.engine.status_dict()

    @r.post("/api/worker/stop", responses=c.doc(c.WorkerStatus), dependencies=[Depends(require_local)])
    async def worker_stop():
        svc = service_getter()
        await run_in_threadpool(svc.engine.stop)
        return svc.engine.status_dict()

    @r.post("/v1/worker/chat/completions")
    async def worker_chat(request: Request):
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "body JSON non valido")
        return await service_getter().chat_completions(body)

    @r.post("/api/delegate", responses=c.doc(c.DelegationInfo), dependencies=[Depends(require_local)])
    async def delegate(req: DelegateRequest):
        svc = service_getter()
        try:
            job = svc.delegates.submit(req.task, req.repo, req.allowed_commands, req.max_turns)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, str(e))
        if req.wait_s > 0:
            job = await run_in_threadpool(svc.delegates.wait, job.id, req.wait_s)
        return job.public()

    @r.get("/api/delegate", responses=c.doc(List[c.DelegationInfo]), dependencies=[Depends(require_local)])
    def delegate_list():
        return [j.public() for j in service_getter().delegates.jobs.values()]

    @r.get("/api/delegate/{job_id}", responses=c.doc(c.DelegationInfo), dependencies=[Depends(require_local)])
    def delegate_get(job_id: str, transcript: bool = False):
        job = service_getter().delegates.jobs.get(job_id)
        if not job:
            raise HTTPException(404, "lavoro non trovato")
        return job.public(with_transcript=transcript)

    @r.get("/api/delegate-defaults")
    def delegate_defaults():
        return {"allowed_commands": DEFAULT_ALLOWED_COMMANDS}

    return r

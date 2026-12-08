"""API v1 in sola lettura: dispositivi, modelli installati, catalogo installabile, compatibilità (fase 1a)."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from runtime.py import contracts as c
from runtime.py.catalog import ENGINES, Catalog
from runtime.py.devices import DeviceProbe
from runtime.py.events import EventHub
from runtime.py.jobs import JobError, JobRegistry
from runtime.py.slots import SlotError, SlotManager


class SlotLoadRequest(BaseModel):
    model: str
    device: Optional[str] = None  # id v1 (npu0, igpu0, cuda0, cpu); se manca, quello consigliato dal catalogo


class SlotUnloadRequest(BaseModel):
    force: bool = False


def _slot_error(e: SlotError) -> JSONResponse:
    return JSONResponse(status_code=e.status, content={"detail": e.message, "reasons": e.reasons})


def is_admin(scope_holder) -> bool:
    """Ruolo messo dal middleware di autenticazione (HTTP e WebSocket)."""
    st = scope_holder.scope.get("state") or {}
    return st.get("alveare_role") == "admin"


def create_v1_router(probe_getter: Callable[[], DeviceProbe], catalog_getter: Callable[[], Catalog],
                     slots_getter: Optional[Callable[[], SlotManager]] = None,
                     jobs_getter: Optional[Callable[[], JobRegistry]] = None) -> APIRouter:
    r = APIRouter(prefix="/api/v1", tags=["v1"])

    async def devices_list():
        return [d.as_dict() for d in await run_in_threadpool(probe_getter().snapshot)]

    @r.get("/devices", responses=c.doc(List[c.Device]))
    async def devices():
        return await devices_list()

    @r.get("/engines", responses=c.doc(Dict[str, c.EngineInfo]))
    def engines():
        return ENGINES

    @r.get("/models", responses=c.doc(List[c.InstalledModel]))
    async def models():
        return [m.as_dict() for m in await run_in_threadpool(catalog_getter().models)]

    @r.get("/models/{model_id}", responses=c.doc(c.InstalledModel))
    async def model(model_id: str):
        m = await run_in_threadpool(catalog_getter().get, model_id)
        if m is None:
            raise HTTPException(404, f"modello '{model_id}' non installato")
        return m.as_dict()

    @r.get("/models/{model_id}/placements", responses=c.doc(c.ModelPlacements))
    async def placements(model_id: str):
        cat = catalog_getter()
        m = await run_in_threadpool(cat.get, model_id)
        if m is None:
            raise HTTPException(404, f"modello '{model_id}' non installato")
        devs = await devices_list()
        return {"model": m.id, "engine": m.engine, "placements": [p.as_dict() for p in await run_in_threadpool(cat.placements, m, devs)]}

    @r.get("/catalog", responses=c.doc(List[c.CatalogEntry]))
    async def catalog():
        return await run_in_threadpool(catalog_getter().installable)

    if jobs_getter is not None:
        @r.get("/jobs", responses=c.doc(List[c.JobInfo]))
        async def jobs(request: Request):
            admin = is_admin(request)
            return [j.as_dict() for j in await run_in_threadpool(jobs_getter().list, admin)]

        @r.get("/jobs/{job_id}", responses=c.doc(c.JobInfo))
        async def job(job_id: str, request: Request):
            try:
                return (await run_in_threadpool(jobs_getter().get, job_id, is_admin(request))).as_dict()
            except JobError as e:
                return JSONResponse(status_code=e.status, content={"detail": e.message})

        @r.delete("/jobs/{job_id}", responses=c.doc(c.JobInfo))
        async def job_cancel(job_id: str):
            try:
                return (await run_in_threadpool(jobs_getter().cancel, job_id)).as_dict()
            except JobError as e:
                return JSONResponse(status_code=e.status, content={"detail": e.message})

    if slots_getter is None:
        return r

    @r.get("/slots", responses=c.doc(List[c.Slot]))
    async def slots():
        return [v.as_dict() for v in await run_in_threadpool(slots_getter().list)]

    @r.get("/slots/{slot_id}", responses=c.doc(c.Slot))
    async def slot(slot_id: str):
        try:
            return (await run_in_threadpool(slots_getter().view, slot_id)).as_dict()
        except SlotError as e:
            return _slot_error(e)

    @r.post("/slots/{slot_id}/load", status_code=202,
            responses={**c.doc(c.SlotLoadResponse, 202), 409: {"model": c.ApiError}})
    async def slot_load(slot_id: str, req: SlotLoadRequest):
        mgr = slots_getter()
        try:
            v = await run_in_threadpool(mgr.load, slot_id, req.model, req.device)
        except SlotError as e:
            return _slot_error(e)
        job = mgr._jobs.get(slot_id)
        return {"slot": v.as_dict(), "job": job.as_dict() if job else None}

    @r.post("/slots/{slot_id}/unload", responses={**c.doc(c.Slot), 409: {"model": c.ApiError}})
    async def slot_unload(slot_id: str, req: Optional[SlotUnloadRequest] = None):
        try:
            return (await run_in_threadpool(slots_getter().unload, slot_id, bool(req and req.force))).as_dict()
        except SlotError as e:
            return _slot_error(e)

    return r


def create_state_router(hub_getter: Callable[[], EventHub]) -> APIRouter:
    """`WS /ws/state?logs=1`: snapshot iniziale e poi eventi (protocollo in docs/protocols/state.md)."""
    r = APIRouter()

    @r.websocket("/ws/state")
    async def ws_state(websocket: WebSocket):
        await websocket.accept()
        hub = hub_getter()
        logs = websocket.query_params.get("logs") in ("1", "true", "yes")
        sub, snapshot = await hub.subscribe(admin=is_admin(websocket), logs=logs)
        try:
            await websocket.send_json(snapshot)
            while True:
                msg = await sub.queue.get()
                await websocket.send_json(msg)
                if msg["type"] == "resync":
                    await websocket.close(code=1013)
                    break
        except WebSocketDisconnect:
            pass
        finally:
            hub.unsubscribe(sub)

    return r

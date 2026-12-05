"""API v1 in sola lettura: dispositivi, modelli installati, catalogo installabile, compatibilità (fase 1a)."""
from __future__ import annotations

from typing import Callable, Optional

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from runtime.py.catalog import ENGINES, Catalog
from runtime.py.devices import DeviceProbe
from runtime.py.slots import SlotError, SlotManager


class SlotLoadRequest(BaseModel):
    model: str
    device: Optional[str] = None  # id v1 (npu0, igpu0, cuda0, cpu); se manca, quello consigliato dal catalogo


class SlotUnloadRequest(BaseModel):
    force: bool = False


def _slot_error(e: SlotError) -> JSONResponse:
    return JSONResponse(status_code=e.status, content={"detail": e.message, "reasons": e.reasons})


def create_v1_router(probe_getter: Callable[[], DeviceProbe], catalog_getter: Callable[[], Catalog],
                     slots_getter: Optional[Callable[[], SlotManager]] = None) -> APIRouter:
    r = APIRouter(prefix="/api/v1", tags=["v1"])

    async def devices_list():
        return [d.as_dict() for d in await run_in_threadpool(probe_getter().snapshot)]

    @r.get("/devices")
    async def devices():
        return await devices_list()

    @r.get("/engines")
    def engines():
        return ENGINES

    @r.get("/models")
    async def models():
        return [m.as_dict() for m in await run_in_threadpool(catalog_getter().models)]

    @r.get("/models/{model_id}")
    async def model(model_id: str):
        m = await run_in_threadpool(catalog_getter().get, model_id)
        if m is None:
            raise HTTPException(404, f"modello '{model_id}' non installato")
        return m.as_dict()

    @r.get("/models/{model_id}/placements")
    async def placements(model_id: str):
        cat = catalog_getter()
        m = await run_in_threadpool(cat.get, model_id)
        if m is None:
            raise HTTPException(404, f"modello '{model_id}' non installato")
        devs = await devices_list()
        return {"model": m.id, "engine": m.engine, "placements": [p.as_dict() for p in cat.placements(m, devs)]}

    @r.get("/catalog")
    async def catalog():
        return await run_in_threadpool(catalog_getter().installable)

    if slots_getter is None:
        return r

    @r.get("/slots")
    async def slots():
        return [v.as_dict() for v in await run_in_threadpool(slots_getter().list)]

    @r.get("/slots/{slot_id}")
    async def slot(slot_id: str):
        try:
            return (await run_in_threadpool(slots_getter().view, slot_id)).as_dict()
        except SlotError as e:
            return _slot_error(e)

    @r.post("/slots/{slot_id}/load", status_code=202)
    async def slot_load(slot_id: str, req: SlotLoadRequest):
        try:
            return (await run_in_threadpool(slots_getter().load, slot_id, req.model, req.device)).as_dict()
        except SlotError as e:
            return _slot_error(e)

    @r.post("/slots/{slot_id}/unload")
    async def slot_unload(slot_id: str, req: Optional[SlotUnloadRequest] = None):
        try:
            return (await run_in_threadpool(slots_getter().unload, slot_id, bool(req and req.force))).as_dict()
        except SlotError as e:
            return _slot_error(e)

    return r

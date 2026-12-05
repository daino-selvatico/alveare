"""API v1 in sola lettura: dispositivi, modelli installati, catalogo installabile, compatibilità (fase 1a)."""
from __future__ import annotations

from typing import Callable

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool

from runtime.py.catalog import ENGINES, Catalog
from runtime.py.devices import DeviceProbe


def create_v1_router(probe_getter: Callable[[], DeviceProbe], catalog_getter: Callable[[], Catalog]) -> APIRouter:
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

    return r

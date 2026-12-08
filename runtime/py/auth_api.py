"""Endpoint di abbinamento e gestione dei token (`/api/v1/pairing`, `/api/v1/tokens`, `/api/v1/whoami`)."""
from __future__ import annotations

import socket
import subprocess
from pathlib import Path
from typing import Callable, List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from runtime.py import contracts as c
from runtime.py.auth import ROLES, TokenStore, cert_fingerprint


class PairingRequest(BaseModel):
    role: str = "user"
    name: str = ""


class ClaimRequest(BaseModel):
    code: str
    device_name: str = ""


def lan_addresses() -> List[str]:
    ips = []
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=3).stdout.split()
        # escluse loopback e reti virtuali locali (docker 172.17/16, libvirt 192.168.122/24)
        ips = [ip for ip in out if ":" not in ip and not ip.startswith(("127.", "172.17.", "192.168.122."))]
    except (OSError, subprocess.SubprocessError):
        pass
    return ips


def create_auth_router(store_getter: Callable[[], TokenStore], cert_file: Callable[[], Optional[Path]],
                       public_port: Callable[[], int], scheme: Callable[[], str]) -> APIRouter:
    r = APIRouter(prefix="/api/v1")

    def server_info():
        cf = cert_file()
        port = public_port()
        hosts = lan_addresses() + [f"{socket.gethostname()}.local"]
        return {"urls": [f"{scheme()}://{h}:{port}" for h in hosts],
                "cert_sha256": cert_fingerprint(cf) if (cf and scheme() == "https") else None}

    @r.post("/pairing", responses=c.doc(c.Pairing))
    def create_pairing(req: PairingRequest):
        if req.role not in ROLES:
            raise HTTPException(400, f"ruolo non valido (ammessi: {', '.join(ROLES)})")
        code, ttl = store_getter().create_pairing(req.role, req.name)
        return {"code": f"{code[:4]}-{code[4:]}", "role": req.role, "expires_in_s": ttl, **server_info()}

    @r.post("/pairing/claim", responses=c.doc(c.PairingClaim))
    def claim(req: ClaimRequest, request: Request):
        ip = request.client.host if request.client else ""
        try:
            entry, token = store_getter().claim(req.code, req.device_name, ip)
        except PermissionError as e:
            raise HTTPException(403, str(e))
        return {"token": token, "id": entry.id, "role": entry.role, "name": entry.name, **server_info()}

    @r.get("/tokens", responses=c.doc(List[c.TokenInfo]))
    def list_tokens():
        return store_getter().list()

    @r.delete("/tokens/{token_id}", responses=c.doc(c.TokenRevoked))
    def revoke(token_id: str):
        if not store_getter().revoke(token_id):
            raise HTTPException(404, "token non trovato")
        return {"revoked": token_id}

    @r.get("/whoami", responses=c.doc(c.WhoAmI))
    def whoami(request: Request):
        st = request.scope.get("state", {})
        return {"role": st.get("alveare_role"), "via": st.get("alveare_via"), "token_id": st.get("alveare_token_id")}

    return r

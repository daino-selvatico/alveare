"""Autenticazione: politica, token, abbinamento, middleware HTTP/WebSocket (docs/ROADMAP_1.0.md §4.3)."""
import json
import os
import stat
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from runtime.py import auth  # noqa: E402
from runtime.py.auth import TokenStore, decide, required_role  # noqa: E402

LAN = ("192.168.1.50", 40000)
LOCAL = ("127.0.0.1", 40000)


# --------------------------------------------------------------------------- politica

def test_required_roles():
    assert required_role("GET", "/") is None and required_role("GET", "/assets/x.js") is None  # UI statica
    assert required_role("GET", "/api/version") is None and required_role("POST", "/api/v1/pairing/claim") is None
    assert required_role("OPTIONS", "/api/models/setup") is None  # preflight CORS
    assert required_role("GET", "/api/status") == "user" and required_role("GET", "/ws/live") == "user"
    for m, p in [("POST", "/api/models/setup"), ("DELETE", "/api/models/gemma4"), ("POST", "/v1/tools/execute"),
                 ("POST", "/api/control/build-kernels"), ("GET", "/api/delegate/abc"), ("POST", "/api/v1/pairing"),
                 ("GET", "/api/v1/tokens"), ("POST", "/api/worker/start")]:
        assert required_role(m, p) == "admin", (m, p)
    assert required_role("GET", "/api/control/build-kernels") == "user"  # lo stato del build si può leggere


def test_decide_matrix():
    user = auth.TokenEntry("u1", "tel", "user", "h", 0)
    admin = auth.TokenEntry("a1", "pc", "admin", "h", 0)
    assert decide("strict", "POST", "/api/models/setup", "127.0.0.1", None) == ("admin", None)
    assert decide("admin-only", "GET", "/api/status", "192.168.1.5", None) == ("user", None)
    assert decide("admin-only", "POST", "/api/models/setup", "192.168.1.5", None)[1][0] == 403
    assert decide("strict", "GET", "/api/status", "192.168.1.5", None)[1][0] == 401
    assert decide("strict", "GET", "/api/status", "192.168.1.5", user) == ("user", None)
    assert decide("strict", "POST", "/api/models/setup", "192.168.1.5", user)[1][0] == 403
    assert decide("strict", "POST", "/api/models/setup", "192.168.1.5", admin) == ("admin", None)
    assert decide("strict", "GET", "/", "192.168.1.5", None) == (None, None)  # la UI si carica sempre


# --------------------------------------------------------------------------- token e abbinamento

def test_token_store_hashes_and_permissions(tmp_path):
    store = TokenStore(tmp_path / "t.json")
    entry, token = store.create("telefono", "user")
    raw = (tmp_path / "t.json").read_text()
    assert token not in raw and entry.hash in raw  # solo l'hash su disco
    assert stat.S_IMODE(os.stat(tmp_path / "t.json").st_mode) == 0o600
    assert store.verify(token).id == entry.id and store.verify("alv_falso") is None and store.verify(None) is None
    assert TokenStore(tmp_path / "t.json").verify(token).name == "telefono"  # persistito
    assert store.revoke(entry.id) and store.verify(token) is None and not store.revoke(entry.id)
    with pytest.raises(ValueError):
        store.create("x", "root")


def test_pairing_is_single_use_and_expires(tmp_path, monkeypatch):
    store = TokenStore(tmp_path / "t.json")
    code, ttl = store.create_pairing("admin", "pc-studio")
    assert ttl == auth.PAIRING_TTL_S and len(code) == 8
    entry, token = store.claim(f"{code[:4]}-{code[4:].lower()}", "", "10.0.0.2")  # formato con trattino, minuscolo
    assert entry.role == "admin" and entry.name == "pc-studio" and store.verify(token)
    with pytest.raises(PermissionError, match="non valido"):
        store.claim(code, "x", "10.0.0.2")  # monouso
    code2, _ = store.create_pairing("user")
    future = time.time() + auth.PAIRING_TTL_S + 1
    monkeypatch.setattr(auth.time, "time", lambda: future)  # dopo la scadenza
    with pytest.raises(PermissionError, match="scaduto"):
        store.claim(code2, "x", "10.0.0.3")


def test_pairing_rate_limit(tmp_path):
    store = TokenStore(tmp_path / "t.json")
    for _ in range(auth.CLAIM_MAX_FAILURES):
        with pytest.raises(PermissionError, match="non valido"):
            store.claim("ZZZZZZZZ", "x", "10.0.0.9")
    good, _ = store.create_pairing("user")
    with pytest.raises(PermissionError, match="troppi tentativi"):
        store.claim(good, "x", "10.0.0.9")  # anche un codice giusto viene bloccato per quell'IP
    assert store.claim(good, "x", "10.0.0.10")[0].role == "user"  # altri IP no


# --------------------------------------------------------------------------- server vero (middleware)

@pytest.fixture()
def cs(tmp_path, monkeypatch):
    monkeypatch.setenv("ALVEARE_TOKENS_FILE", str(tmp_path / "tokens.json"))
    monkeypatch.setenv("ALVEARE_PRELOAD_STT", "0")
    import runtime.py.control_server as cs
    from runtime.py.server import context, routes_models
    monkeypatch.setattr(context, "_token_store", None)
    monkeypatch.setattr(routes_models, "run_setup_task", lambda req: None)
    return cs


def test_admin_only_mode_keeps_lan_clients_working(cs, monkeypatch):
    monkeypatch.setenv("ALVEARE_AUTH_MODE", "admin-only")
    lan = TestClient(cs.app, client=LAN)
    assert lan.get("/api/status").status_code == 200  # app Android / browser del telefono: come prima
    assert lan.get("/api/version").json()["version"]
    r = lan.post("/api/models/setup", json={"alias": "x", "arch": "whisper"})
    assert r.status_code == 403 and "admin" in r.json()["detail"]
    assert lan.get("/api/v1/whoami").json() == {"role": "user", "via": "anonymous", "token_id": None}


def test_pairing_flow_end_to_end(cs, monkeypatch):
    monkeypatch.setenv("ALVEARE_AUTH_MODE", "strict")
    local, lan = TestClient(cs.app, client=LOCAL), TestClient(cs.app, client=LAN)
    assert lan.get("/api/status").status_code == 401
    assert lan.post("/api/v1/pairing", json={"role": "admin"}).status_code == 401  # solo un admin crea codici
    pairing = local.post("/api/v1/pairing", json={"role": "admin", "name": "laptop"}).json()
    assert "-" in pairing["code"] and "urls" in pairing
    claimed = lan.post("/api/v1/pairing/claim", json={"code": pairing["code"], "device_name": "laptop"}).json()
    hdr = {"Authorization": f"Bearer {claimed['token']}"}
    assert lan.get("/api/status", headers=hdr).status_code == 200
    assert lan.get("/api/v1/whoami", headers=hdr).json()["via"] == "token"
    assert lan.post("/api/models/setup", json={"alias": "x", "arch": "whisper"}, headers=hdr).status_code == 200
    # i token si leggono solo da admin e non contengono mai il segreto
    toks = lan.get("/api/v1/tokens", headers=hdr).json()
    assert [t["name"] for t in toks] == ["laptop"] and "hash" not in toks[0]
    # header alternativo e query string (per i WebSocket)
    assert lan.get("/api/status", headers={"X-Alveare-Token": claimed["token"]}).status_code == 200
    assert lan.get(f"/api/status?token={claimed['token']}").status_code == 200
    # revoca
    assert local.delete(f"/api/v1/tokens/{claimed['id']}").status_code == 200
    assert lan.get("/api/status", headers=hdr).status_code == 401


def test_user_token_cannot_do_admin_things(cs, monkeypatch):
    monkeypatch.setenv("ALVEARE_AUTH_MODE", "strict")
    local, lan = TestClient(cs.app, client=LOCAL), TestClient(cs.app, client=LAN)
    code = local.post("/api/v1/pairing", json={"role": "user"}).json()["code"]
    tok = lan.post("/api/v1/pairing/claim", json={"code": code, "device_name": "telefono"}).json()["token"]
    hdr = {"Authorization": f"Bearer {tok}"}
    assert lan.get("/api/status", headers=hdr).status_code == 200
    for method, path in [("delete", "/api/models/gemma4"), ("post", "/v1/tools/execute"), ("get", "/api/v1/tokens"),
                         ("post", "/api/delegate")]:
        assert getattr(lan, method)(path, headers=hdr).status_code == 403, path


def test_websocket_rejected_without_token_in_strict_mode(cs, monkeypatch):
    monkeypatch.setenv("ALVEARE_AUTH_MODE", "strict")
    lan = TestClient(cs.app, client=LAN)
    with pytest.raises(WebSocketDisconnect) as exc:
        with lan.websocket_connect("/ws/stt"):
            pass
    assert exc.value.code == 4401


def test_unknown_mode_falls_back_to_strict(cs, monkeypatch):
    monkeypatch.setenv("ALVEARE_AUTH_MODE", "boh")
    assert cs.get_auth_mode() == "strict"
    assert TestClient(cs.app, client=LAN).get("/api/status").status_code == 401


def test_cors_only_for_local_dev_origins(cs):
    c = TestClient(cs.app, client=LOCAL)
    ok = c.get("/api/version", headers={"Origin": "http://localhost:5173"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = c.get("/api/version", headers={"Origin": "https://sito-malevolo.example"})
    assert "access-control-allow-origin" not in bad.headers

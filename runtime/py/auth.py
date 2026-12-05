"""Autenticazione di alveare: token per dispositivo, abbinamento con codice monouso, ruoli.

Modello (docs/ROADMAP_1.0.md §4.3):
* le richieste da **loopback** (CLI, MCP, browser locale) sono sempre **admin**;
* dalla LAN serve un **token** (`Authorization: Bearer …`, `X-Alveare-Token`, oppure `?token=` per WebSocket);
  il token si ottiene **abbinando** il dispositivo con un codice monouso generato da un admin;
* ruoli: `admin` (tutto) e `user` (uso normale: chat, voce, stato, slot);
* modalità:
  - `admin-only` (default durante la transizione verso la 1.0): dalla LAN senza token si accede come `user`, quindi
    app Android e browser del telefono continuano a funzionare; le azioni pericolose richiedono un token admin;
  - `strict`: dalla LAN senza token si accede solo alle risorse pubbliche (UI statica, versione, abbinamento).

I token sono salvati solo come hash SHA-256 in `~/.config/alveare/tokens.json` (permessi 0600).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs

LOOPBACK = {"127.0.0.1", "::1", "localhost"}
ROLES = ("user", "admin")
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # senza 0/O/1/I
PAIRING_TTL_S = 600
CLAIM_MAX_FAILURES = 5  # tentativi falliti per IP per finestra
CLAIM_WINDOW_S = 60

# Percorsi pubblici (nessuna autenticazione nemmeno in modalità strict)
PUBLIC_EXACT = {"/api/version", "/api/v1/pairing/claim", "/api/v1/whoami"}
# Prefissi delle API: tutto il resto (UI statica, asset) è pubblico
API_PREFIXES = ("/api/", "/v1/", "/ws/")

# Azioni che richiedono il ruolo admin: (metodo o "*", regex del percorso)
ADMIN_RULES: List[Tuple[str, re.Pattern]] = [(m, re.compile(p)) for m, p in [
    ("POST", r"^/api/models/setup$"),
    ("DELETE", r"^/api/models/.+"),
    ("POST", r"^/api/control/build-kernels$"),
    ("POST", r"^/v1/tools/execute$"),
    ("*", r"^/api/delegate(/.*)?$"),
    ("POST", r"^/api/worker/(start|stop)$"),
    ("POST", r"^/api/v1/slots/operaio/(load|unload)$"),  # come /api/worker/start|stop
    ("POST", r"^/api/v1/models$"),  # installa, come /api/models/setup
    ("DELETE", r"^/api/v1/models/.+"),
    ("DELETE", r"^/api/v1/jobs/.+"),  # annullare build e installazioni
    ("*", r"^/api/v1/tokens(/.*)?$"),
    ("POST", r"^/api/v1/pairing$"),
]]


@dataclass
class TokenEntry:
    id: str
    name: str
    role: str
    hash: str
    created: float
    last_used: float = 0.0

    def public(self) -> Dict:
        d = asdict(self)
        d.pop("hash")
        return d


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class TokenStore:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path or os.environ.get("ALVEARE_TOKENS_FILE",
                                                Path.home() / ".config/alveare/tokens.json"))
        self._lock = threading.Lock()
        self._tokens: Dict[str, TokenEntry] = {}
        self._pairing: Dict[str, Tuple[str, float, str]] = {}  # codice -> (ruolo, scadenza, nome suggerito)
        self._failures: Dict[str, List[float]] = {}
        self._load()

    # -- persistenza
    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text())
            self._tokens = {t["id"]: TokenEntry(**t) for t in data.get("tokens", [])}
        except FileNotFoundError:
            self._tokens = {}
        except (ValueError, TypeError, KeyError) as e:
            raise RuntimeError(f"file dei token illeggibile ({self.path}): {e}")

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"tokens": [asdict(t) for t in self._tokens.values()]}, indent=1))
        os.chmod(tmp, 0o600)
        tmp.replace(self.path)

    # -- token
    def create(self, name: str, role: str) -> Tuple[TokenEntry, str]:
        if role not in ROLES:
            raise ValueError(f"ruolo non valido: {role}")
        token = "alv_" + secrets.token_urlsafe(32)
        entry = TokenEntry(id=secrets.token_hex(4), name=(name or "dispositivo")[:64], role=role,
                           hash=_hash(token), created=time.time())
        with self._lock:
            self._tokens[entry.id] = entry
            self._save()
        return entry, token

    def verify(self, token: Optional[str]) -> Optional[TokenEntry]:
        if not token:
            return None
        h = _hash(token)
        with self._lock:
            for e in self._tokens.values():
                if secrets.compare_digest(e.hash, h):
                    if time.time() - e.last_used > 60:  # non scrive il file a ogni richiesta
                        e.last_used = time.time()
                        self._save()
                    return e
        return None

    def list(self) -> List[Dict]:
        with self._lock:
            return [t.public() for t in sorted(self._tokens.values(), key=lambda t: t.created)]

    def revoke(self, token_id: str) -> bool:
        with self._lock:
            if self._tokens.pop(token_id, None) is None:
                return False
            self._save()
            return True

    # -- abbinamento
    def create_pairing(self, role: str = "user", name_hint: str = "") -> Tuple[str, int]:
        if role not in ROLES:
            raise ValueError(f"ruolo non valido: {role}")
        code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(8))
        with self._lock:
            now = time.time()
            self._pairing = {c: v for c, v in self._pairing.items() if v[1] > now}
            self._pairing[code] = (role, now + PAIRING_TTL_S, name_hint)
        return code, PAIRING_TTL_S

    def claim(self, code: str, device_name: str, client_ip: str) -> Tuple[TokenEntry, str]:
        now = time.time()
        with self._lock:
            fails = [t for t in self._failures.get(client_ip, []) if now - t < CLAIM_WINDOW_S]
            self._failures[client_ip] = fails
            if len(fails) >= CLAIM_MAX_FAILURES:
                raise PermissionError("troppi tentativi falliti: riprova tra un minuto")
            item = self._pairing.pop((code or "").strip().upper().replace("-", ""), None)
            if item is None or item[1] < now:
                fails.append(now)
                raise PermissionError("codice di abbinamento non valido o scaduto")
            role, _, hint = item
        return self.create(device_name or hint, role)


# --------------------------------------------------------------------------- politica

def extract_token(headers: Dict[str, str], query_string: bytes) -> Optional[str]:
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    if headers.get("x-alveare-token"):
        return headers["x-alveare-token"].strip()
    q = parse_qs(query_string.decode(errors="ignore"))
    return (q.get("token") or [None])[0]


def required_role(method: str, path: str) -> Optional[str]:
    """None = pubblico; 'user' o 'admin' = ruolo minimo richiesto."""
    if method == "OPTIONS" or path in PUBLIC_EXACT or not path.startswith(API_PREFIXES):
        return None
    for m, rx in ADMIN_RULES:
        if (m == "*" or m == method) and rx.match(path):
            return "admin"
    return "user"


def decide(mode: str, method: str, path: str, client_host: str, entry: Optional[TokenEntry]) -> Tuple[Optional[str], Optional[Tuple[int, str]]]:
    """Restituisce (ruolo effettivo, errore). errore = (status, messaggio) se la richiesta va respinta."""
    if client_host in LOOPBACK:
        role = "admin"
    elif entry is not None:
        role = entry.role
    else:
        role = "user" if mode == "admin-only" else None
    need = required_role(method, path)
    if need is None:
        return role, None
    if role is None:
        return None, (401, "token richiesto: abbina questo dispositivo (codice da `./alveare pair` o dalla UI sul PC)")
    if need == "admin" and role != "admin":
        return role, (403, "azione riservata agli admin: eseguila dal PC di alveare oppure abbina un dispositivo admin")
    return role, None


class AuthMiddleware:
    """Middleware ASGI (HTTP e WebSocket) che applica la politica e mette il ruolo in scope['state']."""

    def __init__(self, app, store_getter: Callable[[], TokenStore], mode_getter: Callable[[], str]):
        self.app = app
        self.store_getter = store_getter
        self.mode_getter = mode_getter

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = {k.decode().lower(): v.decode(errors="ignore") for k, v in scope.get("headers", [])}
        client_host = (scope.get("client") or ("", 0))[0]
        method = scope.get("method", "GET") if scope["type"] == "http" else "GET"
        path = scope.get("path", "")
        entry = self.store_getter().verify(extract_token(headers, scope.get("query_string", b"")))
        role, err = decide(self.mode_getter(), method, path, client_host, entry)
        if err is None:
            scope.setdefault("state", {})
            scope["state"]["alveare_role"] = role
            scope["state"]["alveare_token_id"] = entry.id if entry else None
            scope["state"]["alveare_via"] = "loopback" if client_host in LOOPBACK else ("token" if entry else "anonymous")
            return await self.app(scope, receive, send)
        status, msg = err
        if scope["type"] == "websocket":
            # chiusura prima dell'accept: il client riceve un rifiuto dell'handshake
            await send({"type": "websocket.close", "code": 4401 if status == 401 else 4403, "reason": msg[:120]})
            return
        body = json.dumps({"detail": msg}).encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
                    + ([(b"www-authenticate", b"Bearer")] if status == 401 else [])})
        await send({"type": "http.response.body", "body": body})


def cert_fingerprint(cert_file: Path) -> Optional[str]:
    """SHA-256 del certificato (DER), nel formato AA:BB:..., per il pinning lato client."""
    import ssl
    try:
        der = ssl.PEM_cert_to_DER_cert(Path(cert_file).read_text())
    except (OSError, ValueError):
        return None
    h = hashlib.sha256(der).hexdigest().upper()
    return ":".join(h[i:i + 2] for i in range(0, len(h), 2))

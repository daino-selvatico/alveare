#!/usr/bin/env python3
"""CLI di abbinamento e gestione dei token (`./alveare pair`, `./alveare tokens`).

Parla col control server in esecuzione su questa macchina (da localhost si è sempre admin).
ALVEARE_URL: default https://127.0.0.1:8443, con ripiego su http://127.0.0.1:8080.
"""
import argparse
import json
import os
import ssl
import sys
import urllib.error
import urllib.request

CANDIDATES = [os.environ["ALVEARE_URL"]] if os.environ.get("ALVEARE_URL") else [
    "https://127.0.0.1:8443", "http://127.0.0.1:8080"]


def _ctx():
    c = ssl.create_default_context()
    c.check_hostname = False
    c.verify_mode = ssl.CERT_NONE  # solo loopback: il certificato self-signed è quello di alveare stesso
    return c


def call(method, path, body=None):
    last = None
    for base in CANDIDATES:
        req = urllib.request.Request(base.rstrip("/") + path, method=method,
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15, context=_ctx() if base.startswith("https") else None) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            try:
                detail = json.loads(detail).get("detail", detail)
            except ValueError:
                pass
            sys.exit(f"errore {e.code}: {detail}")
        except (urllib.error.URLError, OSError) as e:
            last = e
    sys.exit(f"control server non raggiungibile ({', '.join(CANDIDATES)}): {last}")


def main():
    ap = argparse.ArgumentParser(prog="alveare")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pair", help="genera un codice di abbinamento per un dispositivo")
    p.add_argument("--admin", action="store_true", help="il dispositivo avrà il ruolo admin")
    p.add_argument("--name", default="", help="nome suggerito per il dispositivo")
    t = sub.add_parser("tokens", help="elenca o revoca i dispositivi abbinati")
    t.add_argument("action", nargs="?", choices=["list", "revoke"], default="list")
    t.add_argument("id", nargs="?")
    a = ap.parse_args()

    if a.cmd == "pair":
        r = call("POST", "/api/v1/pairing", {"role": "admin" if a.admin else "user", "name": a.name})
        print(f"\n  Codice di abbinamento:  {r['code']}   (ruolo {r['role']}, valido {r['expires_in_s'] // 60} minuti)\n")
        print("  Indirizzi del server:")
        for u in r["urls"]:
            print(f"    {u}")
        if r.get("cert_sha256"):
            print(f"\n  Impronta del certificato (SHA-256):\n    {r['cert_sha256']}")
        print("\n  Sul dispositivo: POST /api/v1/pairing/claim {\"code\": \"...\", \"device_name\": \"...\"}"
              "\n  (le app e la web UI lo faranno dalla schermata di abbinamento)\n")
    elif a.action == "revoke":
        if not a.id:
            sys.exit("indica l'id del token da revocare (vedi `alveare tokens`)")
        call("DELETE", f"/api/v1/tokens/{a.id}")
        print(f"token {a.id} revocato")
    else:
        rows = call("GET", "/api/v1/tokens")
        if not rows:
            print("nessun dispositivo abbinato")
        import time
        for r in rows:
            used = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["last_used"])) if r["last_used"] else "mai"
            print(f"{r['id']}  {r['role']:<5}  {r['name']:<24}  creato {time.strftime('%Y-%m-%d', time.localtime(r['created']))}  ultimo uso {used}")


if __name__ == "__main__":
    main()

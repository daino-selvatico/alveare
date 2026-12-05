#!/usr/bin/env python3
"""Server MCP (stdio) che espone l'operaio locale di alveare a un orchestratore (Claude Code, ecc.).

Registrazione in Claude Code:
    claude mcp add alveare -- python3 /percorso/alveare/tools/alveare_mcp.py

Variabili: ALVEARE_URL (default https://127.0.0.1:8443). Il certificato self-signed di alveare è accettato
solo per indirizzi di loopback. Nessuna dipendenza oltre alla libreria standard.
"""
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

URL = os.environ.get("ALVEARE_URL", "https://127.0.0.1:8443").rstrip("/")
PROTOCOL = "2025-06-18"


def _version():
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "VERSION")) as f:
            return f.read().strip()
    except OSError:
        return "0.0.0-unknown"

TOOLS = [
    {"name": "delegate",
     "description": ("Delega un compito di coding ben delimitato all'operaio LLM locale (Qwen3.6-35B su GPU locale, "
                     "gratuito). Lavora in un worktree git isolato del repository indicato, può leggere/modificare file "
                     "e lanciare test/linter permessi, poi committa su un branch 'alveare/delegate-<id>' e restituisce "
                     "riepilogo e diff da RIVEDERE prima di integrare. Adatto a: scrivere test, refactor meccanici, "
                     "piccoli bugfix, documentazione, migrazioni ripetitive. Non adatto a: debug difficili, decisioni di "
                     "architettura. Scrivi il compito in modo autosufficiente (file, comportamento atteso, come verificare)."),
     "inputSchema": {"type": "object", "properties": {
         "task": {"type": "string", "description": "Compito autosufficiente"},
         "repo": {"type": "string", "description": "Percorso assoluto del repository git"},
         "allowed_commands": {"type": "array", "items": {"type": "string"},
                              "description": "Prefissi di comandi permessi (default: test e linter comuni, git status/diff)"},
         "max_turns": {"type": "integer", "default": 30},
         "wait_s": {"type": "number", "default": 1500, "description": "Attesa massima; se scade, usa delegate_status"}},
         "required": ["task", "repo"]}},
    {"name": "delegate_status",
     "description": "Stato/risultato di un lavoro delegato (riepilogo, diff, branch); transcript=true per i passaggi",
     "inputSchema": {"type": "object", "properties": {"job_id": {"type": "string"}, "transcript": {"type": "boolean"}},
                     "required": ["job_id"]}},
    {"name": "ask_operaio",
     "description": ("Domanda singola all'operaio LLM locale, senza strumenti: riassunti, estrazioni, traduzioni, "
                     "classificazioni, lettura di testi lunghi (fino a ~250k token). Gratuito ma meno capace di te."),
     "inputSchema": {"type": "object", "properties": {"prompt": {"type": "string"}, "system": {"type": "string"},
                                                      "max_tokens": {"type": "integer", "default": 2048}},
                     "required": ["prompt"]}},
    {"name": "operaio_status", "description": "Stato dell'operaio locale (caricato, profilo, RAM libera, ultime velocità)",
     "inputSchema": {"type": "object", "properties": {}}},
]


def _ctx():
    host = urllib.parse.urlparse(URL).hostname or ""
    if URL.startswith("https") and host in ("127.0.0.1", "localhost", "::1"):
        c = ssl.create_default_context()
        c.check_hostname = False
        c.verify_mode = ssl.CERT_NONE
        return c
    return None


def http(method, path, body=None, timeout=3600):
    req = urllib.request.Request(URL + path, method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ctx()) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        try:
            detail = json.loads(detail).get("detail", detail)
        except ValueError:
            pass
        raise RuntimeError(f"alveare HTTP {e.code}: {detail}")


def fmt_job(j):
    lines = [f"lavoro {j['id']}: {j['status']} ({j.get('elapsed_s')} s, {j.get('turns')} turni, {j.get('tool_calls')} strumenti)"]
    if j.get("branch"):
        lines.append(f"branch: {j['branch']}  worktree: {j.get('worktree')}  commit: {j.get('commit') or '(nessuna modifica)'}")
    if j.get("error"):
        lines.append(f"ERRORE: {j['error']}")
    if j.get("summary"):
        lines += ["", "Riepilogo dell'operaio:", j["summary"]]
    if j.get("diffstat"):
        lines += ["", j["diffstat"].rstrip()]
    if j.get("diff"):
        lines += ["", "```diff", j["diff"].rstrip(), "```"]
    if j.get("transcript"):
        lines += ["", "Passaggi:", json.dumps(j["transcript"], ensure_ascii=False, indent=1)[:20000]]
    return "\n".join(lines)


def call_tool(name, a):
    if name == "delegate":
        body = {"task": a["task"], "repo": a["repo"], "max_turns": int(a.get("max_turns", 30)),
                "wait_s": float(a.get("wait_s", 1500))}
        if a.get("allowed_commands"):
            body["allowed_commands"] = a["allowed_commands"]
        j = http("POST", "/api/delegate", body, timeout=body["wait_s"] + 120)
        if j["status"] in ("queued", "running"):
            return fmt_job(j) + "\n\n(ancora in corso: richiama delegate_status con questo job_id)"
        return fmt_job(j)
    if name == "delegate_status":
        q = "?transcript=true" if a.get("transcript") else ""
        return fmt_job(http("GET", f"/api/delegate/{urllib.parse.quote(a['job_id'])}{q}"))
    if name == "ask_operaio":
        msgs = ([{"role": "system", "content": a["system"]}] if a.get("system") else []) + \
               [{"role": "user", "content": a["prompt"]}]
        t0 = time.time()
        r = http("POST", "/v1/worker/chat/completions", {"messages": msgs, "max_tokens": int(a.get("max_tokens", 2048))})
        t = r.get("timings", {})
        txt = r["choices"][0]["message"].get("content") or ""
        return f"{txt}\n\n[operaio: {time.time() - t0:.1f}s, prompt {t.get('prompt_n')} tok, {t.get('predicted_per_second', 0):.0f} tok/s]"
    if name == "operaio_status":
        return json.dumps(http("GET", "/api/worker/status"), ensure_ascii=False, indent=1)
    raise ValueError(f"strumento sconosciuto: {name}")


def reply(id_, result=None, error=None):
    msg = {"jsonrpc": "2.0", "id": id_}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        mid, method = msg.get("id"), msg.get("method")
        if mid is None:  # notifica (es. notifications/initialized)
            continue
        if method == "initialize":
            reply(mid, {"protocolVersion": msg.get("params", {}).get("protocolVersion", PROTOCOL),
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "alveare", "version": _version()}})
        elif method == "tools/list":
            reply(mid, {"tools": TOOLS})
        elif method == "tools/call":
            p = msg.get("params", {})
            try:
                text = call_tool(p.get("name"), p.get("arguments") or {})
                reply(mid, {"content": [{"type": "text", "text": text}], "isError": False})
            except Exception as e:
                reply(mid, {"content": [{"type": "text", "text": f"Errore: {e}"}], "isError": True})
        elif method == "ping":
            reply(mid, {})
        else:
            reply(mid, error={"code": -32601, "message": f"metodo non supportato: {method}"})


if __name__ == "__main__":
    main()

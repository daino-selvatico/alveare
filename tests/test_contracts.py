"""Fase 2: quello che il server invia rispetta `runtime/py/contracts.py`, e i file generati sono aggiornati."""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import get_args

import pytest
from pydantic import TypeAdapter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from fastapi.testclient import TestClient  # noqa: E402
from test_devices_catalog import make_machine, make_repo  # noqa: E402
from test_slots import make_manager  # noqa: E402
from test_ws_audio import _voice, local, stt, tts  # noqa: E402,F401  (fixture)

import runtime.py.control_server as cs  # noqa: E402
from runtime.py import contracts as c  # noqa: E402
from runtime.py.auth import TokenStore  # noqa: E402
from runtime.py.delegate import DelegateJob  # noqa: E402
from runtime.py.jobs import Job  # noqa: E402
from runtime.py.server import context  # noqa: E402
from runtime.py.worker_engine import WorkerConfig, WorkerEngine  # noqa: E402


def check(type_, value):
    return TypeAdapter(type_).validate_json(json.dumps(value), strict=False)


def test_generated_files_are_current():
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "export_contracts.py"), "--check"],
                       capture_output=True, text=True, env={**os.environ, "ALVEARE_PRELOAD_STT": "0"})
    assert p.returncode == 0, p.stderr


def test_every_v1_response_is_described():
    """Ogni rotta /api/v1 dichiara la forma della risposta (altrimenti in TypeScript sarebbe `unknown`)."""
    missing = []
    for path, ops in cs.app.openapi()["paths"].items():
        for method, op in ops.items():
            if path.startswith("/api/v1"):
                ok = next(r for code, r in op["responses"].items() if code.startswith("2"))
                if not ok["content"]["application/json"]["schema"]:
                    missing.append(f"{method} {path}")
    assert missing == []


def test_devices_models_and_placements(tmp_path):
    probe, _, _ = make_machine(tmp_path / "m")
    devs = [d.as_dict() for d in probe.snapshot()]
    for d in devs:
        check(c.Device, d)
    cat = make_repo(tmp_path / "r")
    assert cat.models()
    for m in cat.models():
        check(c.InstalledModel, m.as_dict())
        for p in cat.placements(m, devs):
            check(c.PlacementInfo, p.as_dict())
    from runtime.py.catalog import ENGINES
    for e in ENGINES.values():
        check(c.EngineInfo, e)
    for row in context.get_catalog().installable():
        check(c.CatalogEntry, row)


def test_slots_and_jobs(tmp_path):
    mgr = make_manager(tmp_path)
    mgr = mgr[0] if isinstance(mgr, tuple) else mgr
    views = mgr.list()
    assert {v.id for v in views} == {"llm", "stt", "tts", "operaio"}
    for v in views:
        check(c.Slot, v.as_dict())
    check(c.JobInfo, Job(id="j", kind="slot.load", target="llm", title="t").as_dict())


def test_auth_delegation_and_worker(tmp_path, monkeypatch):
    store = TokenStore(tmp_path / "t.json")
    monkeypatch.setattr(context, "_token_store", store)
    cl = TestClient(cs.app, client=("127.0.0.1", 50000))
    pairing = cl.post("/api/v1/pairing", json={"role": "user"}).json()
    check(c.Pairing, pairing)
    claim = cl.post("/api/v1/pairing/claim", json={"code": pairing["code"], "device_name": "tel"}).json()
    check(c.PairingClaim, claim)
    for t in cl.get("/api/v1/tokens").json():
        check(c.TokenInfo, t)
    check(c.WhoAmI, cl.get("/api/v1/whoami").json())
    check(c.TokenRevoked, cl.delete(f"/api/v1/tokens/{claim['id']}").json())

    job = DelegateJob(id="a", task="t", repo="/r")
    check(c.DelegationInfo, job.public())
    check(c.DelegationInfo, job.public(with_transcript=True))
    check(c.WorkerStatus, WorkerEngine(WorkerConfig(), log=lambda *_: None).status_dict())


def test_ws_state(local):  # noqa: F811
    with local.websocket_connect("/ws/state") as ws:
        check(c.StateSnapshot, ws.receive_json())


def test_ws_stt(local, stt):  # noqa: F811
    with local.websocket_connect("/ws/stt") as ws:
        ws.send_text(json.dumps({"action": "hello"}))
        hello = ws.receive_json()
        assert hello["protocol"] == c.STT_PROTOCOL
        check(c.SttReady, hello)
        ws.send_bytes(_voice(0.3))
        ws.send_text(json.dumps({"action": "flush"}))
        check(c.SttTranscript, ws.receive_json())


def test_ws_tts(local, tts):  # noqa: F811
    with local.websocket_connect("/ws/tts") as ws:
        ws.send_text(json.dumps({"action": "start", "model": "kokoro-82m", "device": "cpu"}))
        check(c.TtsReady, ws.receive_json())
        ws.send_text(json.dumps({"action": "text_chunk", "text": "Ciao.", "is_final": True}))
        check(c.TtsChunkMeta, ws.receive_json())
        assert ws.receive_bytes()
        check(c.TtsCompleted, ws.receive_json())


# ---------------------------------------------------------------- tutti i messaggi, letti dal sorgente
SOURCES = [("runtime/py/live_orchestrator.py", c.LiveServerMessage), ("runtime/py/server/routes_legacy.py", c.LiveServerMessage),
           ("runtime/py/server/routes_audio.py", None)]


def _sent_dicts(path):
    """I dizionari letterali passati a send_event(...) o send_json(...), con la riga."""
    tree = ast.parse((ROOT / path).read_text())
    if path.endswith("routes_legacy.py"):  # qui c'è anche /ws/chat, storico: si guarda solo /ws/live
        tree = next(n for n in tree.body if getattr(n, "name", "") == "websocket_live_endpoint")
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args or not isinstance(node.args[0], ast.Dict):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if name in ("send_event", "send_json"):
            d = node.args[0]
            keys = {k.value: v for k, v in zip(d.keys, d.values) if isinstance(k, ast.Constant)}
            if "event" in keys or "type" in keys:
                yield node.lineno, keys


def _matches(keys, model):
    tag = "event" if "event" in model.model_fields else "type"
    if tag not in keys or not set(keys) <= set(model.model_fields):
        return False
    required = {n for n, f in model.model_fields.items() if f.is_required()}
    literals = [n.value for n in ast.walk(keys[tag]) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    return required <= set(keys) and bool(set(literals) & set(get_args(model.model_fields[tag].annotation)))


@pytest.mark.parametrize("path,union", SOURCES)
def test_every_sent_message_is_in_the_contract(path, union):
    models = get_args(union) if union else get_args(c.SttServerMessage) + get_args(c.TtsServerMessage)
    sent = list(_sent_dicts(path))
    assert len(sent) >= 5
    unknown = [(path, line, sorted(keys)) for line, keys in sent if not any(_matches(keys, m) for m in models)]
    assert unknown == []


def test_benchmarks(tmp_path):
    from runtime.py.benchmarks import list_results
    ok = {"model": "m", "tag": "base", "started": "2026-12-02", "tools": {"score": "12/12"},
          "longctx": [{"ctx": 16384, "prefill_tps": 467.4, "decode_tps": 31.8, "needles": "4/4"}, {"ctx": 1, "error": "x"}]}
    (tmp_path / "a.json").write_text(json.dumps(ok))
    (tmp_path / "b.json").write_text(json.dumps({**ok, "started": "2026-12-03", "longctx": None}))
    (tmp_path / "rotto.json").write_text("{")
    (tmp_path / "altro.json").write_text("[1]")
    rows = list_results(str(tmp_path))
    assert [r["id"] for r in rows] == ["b", "a"] and len(rows[1]["contexts"]) == 1
    for r in rows:
        check(c.BenchmarkResult, r)
    assert list_results(None) == [] and list_results(str(tmp_path / "manca")) == []

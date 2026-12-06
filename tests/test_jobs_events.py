"""Fase 1c: job (runtime/py/jobs.py), stato in tempo reale (runtime/py/events.py, /ws/state) e permessi v1."""
import asyncio
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_slots import make_manager  # noqa: E402

from runtime.py.auth import required_role  # noqa: E402
from runtime.py.events import EventHub  # noqa: E402
from runtime.py.jobs import Job, JobError, JobRegistry  # noqa: E402


# --------------------------------------------------------------------------- registro

def test_registry_history_and_cancel():
    reg = JobRegistry(history=2)
    jobs = [reg.create("kernels.build", "m", f"j{i}", status="running") for i in range(4)]
    for j in jobs[:3]:
        j.finish("done")
    reg.refresh()
    ids = {j.id for j in reg.list()}
    assert jobs[3].id in ids and jobs[0].id not in ids and len(ids) == 3  # 2 conclusi + quello attivo
    with pytest.raises(JobError) as e:
        reg.cancel(jobs[3].id)  # non annullabile
    assert e.value.status == 409
    stopped = []
    c = reg.create("kernels.build", "m", "c", status="running", cancellable=True)
    c.cancel = lambda j: stopped.append(j.id)
    assert reg.cancel(c.id).status == "cancelled" and stopped == [c.id]
    with pytest.raises(JobError):
        reg.cancel(c.id)  # già concluso
    with pytest.raises(JobError) as e:
        reg.get("nessuno")
    assert e.value.status == 404


def test_registry_private_provider_and_ids_stable():
    reg = JobRegistry()
    reg.add_provider(lambda: [Job(id="delegation-x", kind="delegation", target="/repo", title="t", private=True)])
    a = reg.create("model.install", "a", "a", status="running")
    assert {j.id for j in reg.list(include_private=False)} == {a.id}
    assert reg.get("delegation-x").private
    with pytest.raises(JobError):
        reg.get("delegation-x", include_private=False)
    b = reg.create("model.install", "b", "b")
    assert a.id != b.id


# --------------------------------------------------------------------------- job degli slot

def test_slot_load_job_lifecycle(tmp_path):
    mgr, slots, calls, _ = make_manager(tmp_path)
    v = mgr.load("llm", "gemma4-e4b", "cpu")
    job = mgr.jobs.get(v.job)
    assert job.kind == "slot.load" and job.status == "running" and job.cancellable
    slots["llm"].load_progress, slots["llm"].load_step = 40.0, "layer 17/42"
    mgr.jobs.refresh()
    assert job.progress == 40.0 and job.step == "layer 17/42"
    slots["llm"].status = "running"
    assert mgr.view("llm").job is None and job.status == "done" and job.progress == 100.0

    mgr.load("stt", "whisper-base", "cpu")
    slots["stt"].status, slots["stt"].last_error = "error", "worker morto"
    j = mgr.jobs.list()[0]
    assert j.target == "stt" and j.status == "failed" and j.error == "worker morto"


def test_slot_load_job_superseded_and_cancelled(tmp_path):
    mgr, slots, calls, _ = make_manager(tmp_path)
    tick = iter(range(100, 200))

    def starter(ref, dev):
        slots["tts"].status, slots["tts"].start_time = "starting", float(next(tick))
        return True
    mgr._starters["tts"] = starter
    first = mgr.jobs.get(mgr.load("tts", "kokoro-82m", "cpu").job)
    slots["tts"].status = "stopped"  # per ricaricare
    second = mgr.jobs.get(mgr.load("tts", "kokoro-82m", "cuda0").job)
    assert first.status in ("cancelled", "superseded") and second.status == "running"
    # annullare = scaricare lo slot
    assert mgr.jobs.cancel(second.id).status == "cancelled" and calls[-1] == ("tts", "stop")


def test_fast_load_finishes_immediately(tmp_path):
    """Un caricamento che finisce prima che il job venga letto (whisper-base in un secondo) è comunque 'done'."""
    mgr, slots, _, _ = make_manager(tmp_path)

    def instant(ref, dev):
        slots["stt"].status, slots["stt"].start_time = "running", 5.0
        return True
    mgr._starters["stt"] = instant
    v = mgr.load("stt", "whisper-base", "cpu")
    assert v.job is None and mgr.jobs.list()[0].status == "done"


def test_operaio_job_closed_by_thread(tmp_path):
    mgr, _, _, svc = make_manager(tmp_path)
    mgr.load("operaio", "qwen3.6-35b-a3b-ud-q4-k-xl")
    j = mgr.jobs.list()[0]
    assert j.target == "operaio" and j.status == "done" and not j.cancellable


# --------------------------------------------------------------------------- hub eventi

def make_hub(state):
    return EventHub(devices=lambda: state["devices"], slots=lambda: state["slots"], jobs=lambda: state["jobs"],
                    queue_size=4)


def drain(q):
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


def test_hub_snapshot_then_diffs():
    async def go():
        st = {"devices": [{"id": "cpu", "u": 1}], "slots": [{"id": "llm", "status": "stopped"}],
              "jobs": [{"id": "d1", "private": True, "status": "running"}, {"id": "k1", "private": False}]}
        hub = make_hub(st)
        user, snap = await hub.subscribe(admin=False)
        admin, snap_a = await hub.subscribe(admin=True)
        assert snap["type"] == "snapshot" and snap["protocol"] == 1
        assert [j["id"] for j in snap["data"]["jobs"]] == ["k1"]  # la delega è solo per gli admin
        assert {j["id"] for j in snap_a["data"]["jobs"]} == {"d1", "k1"}
        st["slots"] = [{"id": "llm", "status": "starting"}]
        st["jobs"] = [{"id": "d1", "private": True, "status": "done"}]
        await hub.tick()
        ev_u, ev_a = drain(user.queue), drain(admin.queue)
        assert [e["type"] for e in ev_u] == ["slot.changed", "job.removed"]
        assert [e["type"] for e in ev_a] == ["slot.changed", "job.changed", "job.removed"]
        assert all(e["seq"] > snap_a["seq"] for e in ev_a)
        assert [e["seq"] for e in ev_a] == sorted(e["seq"] for e in ev_a)
        await hub.tick()  # nulla è cambiato: nessun evento
        assert drain(user.queue) == []
    asyncio.run(go())


def test_hub_logs_opt_in_and_threadsafe():
    async def go():
        hub = make_hub({"devices": [], "slots": [], "jobs": []})
        quiet, _ = await hub.subscribe(admin=True)
        loud, _ = await hub.subscribe(admin=True, logs=True)
        import threading
        t = threading.Thread(target=hub.log, args=("[LLM Slot] pronto",))
        t.start()
        t.join()
        await asyncio.sleep(0.01)
        assert drain(quiet.queue) == []
        assert drain(loud.queue)[0]["data"]["line"] == "[LLM Slot] pronto"
    asyncio.run(go())


def test_hub_slow_client_gets_resync():
    async def go():
        hub = make_hub({"devices": [], "slots": [], "jobs": []})
        sub, _ = await hub.subscribe(admin=True, logs=True)
        for i in range(10):
            hub._publish("log", {"line": str(i)})
        msgs = drain(sub.queue)
        assert [m["type"] for m in msgs] == ["resync"] and sub.overflow
    asyncio.run(go())


# --------------------------------------------------------------------------- API e permessi

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

import runtime.py.control_server as cs  # noqa: E402
from runtime.py.server import context, engines, routes_audio, routes_legacy, routes_models  # noqa: E402

# mutazioni v1 consentite al ruolo user: tutte le altre devono essere admin
USER_MUTATIONS = {("POST", "/api/v1/slots/{slot_id}/load"), ("POST", "/api/v1/slots/{slot_id}/unload"),
                  ("POST", "/api/v1/pairing/claim")}


def test_every_v1_mutation_is_admin_unless_allowed():
    checked = 0
    # dallo schema OpenAPI: comprende i router inclusi (che FastAPI non espande più in app.routes)
    for path, ops in cs.app.openapi()["paths"].items():
        if not path.startswith("/api/v1"):
            continue
        for method in {m.upper() for m in ops} & {"POST", "PUT", "PATCH", "DELETE"}:
            concrete = re.sub(r"\{[^}]+\}", "x", path)
            role = required_role(method, concrete)
            if (method, path) in USER_MUTATIONS:
                continue
            assert role == "admin", f"{method} {path} richiede '{role}': aggiungilo ad ADMIN_RULES"
            checked += 1
    assert checked >= 5


def test_ws_state_snapshot_and_auth(monkeypatch, tmp_path):
    mgr, _, _, _ = make_manager(tmp_path)
    hub = EventHub(devices=lambda: [{"id": "cpu"}], slots=lambda: [v.as_dict() for v in mgr.list()],
                   jobs=lambda: [j.as_dict() for j in mgr.jobs.list()])
    monkeypatch.setattr(context, "event_hub", hub)
    local = TestClient(cs.app, client=("127.0.0.1", 50000))
    with local.websocket_connect("/ws/state") as ws:
        snap = ws.receive_json()
    assert snap["type"] == "snapshot" and [s["id"] for s in snap["data"]["slots"]] == ["llm", "stt", "tts", "operaio"]

    monkeypatch.setattr(context, "get_auth_mode", lambda: "strict")
    lan = TestClient(cs.app, client=("192.168.1.50", 50000))
    with pytest.raises(WebSocketDisconnect) as e:
        with lan.websocket_connect("/ws/state") as ws:
            ws.receive_json()
    assert e.value.code == 4401


def test_v1_install_and_delete_guards(monkeypatch, tmp_path):
    mgr, slots, _, _ = make_manager(tmp_path)
    monkeypatch.setattr(context, "_slot_manager", mgr)
    monkeypatch.setattr(context, "get_auth_mode", lambda: "admin-only")
    lan = TestClient(cs.app, client=("192.168.1.50", 50000))
    assert lan.post("/api/v1/models", json={"alias": "x", "arch": "whisper"}).status_code == 403
    assert lan.delete("/api/v1/models/whisper-base").status_code == 403
    assert lan.delete("/api/v1/jobs/qualcosa").status_code == 403
    local = TestClient(cs.app, client=("127.0.0.1", 50000))
    assert local.post("/api/v1/models", json={"alias": "con spazi", "arch": "whisper"}).status_code == 400
    slots["llm"].status = "running"  # gemma4-e4b caricato
    r = local.delete("/api/v1/models/gemma4-e4b")
    assert r.status_code == 409 and "llm" in r.json()["detail"]


def test_v1_install_returns_job(monkeypatch):
    started = []
    monkeypatch.setattr(routes_models, "run_setup_task", lambda req: started.append(req.alias))
    monkeypatch.setattr(cs.setup_state, "is_running", False)
    local = TestClient(cs.app, client=("127.0.0.1", 50000))
    r = local.post("/api/v1/models", json={"alias": "prova-whisper", "arch": "whisper"})
    assert r.status_code == 202, r.text
    job_id = r.json()["job"]["id"]
    for _ in range(50):
        j = local.get(f"/api/v1/jobs/{job_id}").json()
        if j["status"] == "done":
            break
        import time
        time.sleep(0.02)
    assert j["kind"] == "model.install" and j["status"] == "done" and started == ["prova-whisper"]


def test_openapi_schema_builds():
    """/openapi.json serve alla fase 2 (tipi TypeScript): deve generarsi senza errori."""
    cs.app.openapi_schema = None
    paths = cs.app.openapi()["paths"]
    assert "/api/v1/slots/{slot_id}/load" in paths and "/api/delegate" in paths


def test_worker_and_delegate_routes_accept_json_body(monkeypatch, tmp_path):
    """Regressione: la fase 0 aveva perso WorkerStartRequest/DelegateRequest -> 422 su /api/worker/start e /api/delegate."""
    _, _, _, svc = make_manager(tmp_path)
    submitted = []
    svc.delegates = SimpleNamespace(
        submit=lambda task, repo, allowed, turns: submitted.append((task, repo)) or SimpleNamespace(
            id="d1", public=lambda: {"id": "d1", "status": "queued"}),
        jobs={})
    monkeypatch.setattr(context, "_worker_service", svc)
    local = TestClient(cs.app, client=("127.0.0.1", 50000))
    r = local.post("/api/delegate", json={"task": "aggiungi un test", "repo": str(tmp_path)})
    assert r.status_code == 200, r.text
    assert submitted == [("aggiungi un test", str(tmp_path))]
    r = local.post("/api/worker/start", json={"profile": "inesistente"})
    assert r.status_code == 400 and "profilo" in r.json()["detail"]

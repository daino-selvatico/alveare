"""Fase 1b: gestore unico degli slot (runtime/py/slots.py) e compatibilità delle API vecchie."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_devices_catalog import DEVS, make_repo  # noqa: E402

from runtime.py.auth import decide  # noqa: E402
from runtime.py.slots import SlotError, SlotManager  # noqa: E402


def mk_slot(model, device, status="stopped"):
    return SimpleNamespace(model=model, device=device, status=status, process=None, is_loaded=status == "running",
                           load_progress=100.0 if status == "running" else 0.0, load_step="", last_error="",
                           tok_per_sec=0.0, host="127.0.0.1", port=8000, start_time=0.0)


class FakeEngine:
    def __init__(self):
        self.status = "stopped"
        self.serial = threading.Lock()
        self.ensured = []
        self.stopped = 0
        self.alive = False

    def is_alive(self):
        return self.alive

    def ensure(self, profile):
        self.ensured.append(profile.name)
        self.status, self.alive = "running", True

    def stop(self):
        self.stopped += 1
        self.status, self.alive = "stopped", False

    def status_dict(self):
        return {"status": self.status, "profile": "fast" if self.alive else None, "profiles": {}, "model": "q.gguf",
                "endpoint": "http://127.0.0.1:8090", "busy": self.serial.locked(), "requests_served": 0,
                "idle_s": None, "idle_unload_s": 900, "last_timings": {}, "last_error": ""}


class FakeService:
    """Come WorkerService: la scelta del modello usa la vera `WorkerConfig.for_model`."""
    def __init__(self, cfg):
        self.base_cfg = self.cfg = cfg
        self.engine = FakeEngine()
        self.switched = []

    def use_model(self, path):
        if self.engine.serial.locked():
            raise RuntimeError("l'operaio sta lavorando a una richiesta")
        new = self.base_cfg.for_model(path)
        changed = Path(new.model_path).resolve() != Path(self.cfg.model_path).resolve()
        if changed:
            self.switched.append(Path(path).name)
            if self.engine.alive:
                self.engine.stop()
        self.cfg = new
        return changed


def make_manager(tmp_path, devices=None):
    cat = make_repo(tmp_path)
    # whisper turbo come lo crea il setup: alias + id Hugging Face nel config
    d = tmp_path / "quantized_weights_whisper-large-v3-turbo"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "whisper", "hf_model_id": "openai/whisper-large-v3-turbo"}))
    k = tmp_path / "quantized_weights_kokoro-82m" / "config.json"
    k.write_text(json.dumps({"model_type": "kokoro", "hf_model_id": "hexgrad/Kokoro-82M"}))
    slots = {"llm": mk_slot("gemma4-e4b", "gpu"), "stt": mk_slot("openai/whisper-large-v3-turbo", "cpu"),
             "tts": mk_slot("hexgrad/Kokoro-82M", "cpu")}
    calls = []

    def starter(sid):
        def fn(ref, dev):
            calls.append((sid, ref, dev))
            slots[sid].model, slots[sid].device, slots[sid].status = ref, dev, "starting"
            slots[sid].start_time += 1.0  # come gli starter veri: ogni avvio ha il suo start_time
            return True
        return fn

    gguf = next((tmp_path / "gguf").glob("Qwen*.gguf"))
    from runtime.py.worker_engine import WorkerConfig
    svc = FakeService(WorkerConfig(model_path=str(gguf)))
    mgr = SlotManager(slots=slots, starters={s: starter(s) for s in ("llm", "stt", "tts")},
                      stopper=lambda sid: calls.append((sid, "stop")), worker_getter=lambda: svc,
                      catalog_getter=lambda: cat, devices_getter=lambda: [dict(x) for x in (devices or DEVS)],
                      log=lambda m: None, run_async=lambda fn: fn())
    return mgr, slots, calls, svc


def test_views_resolve_legacy_names(tmp_path):
    mgr, slots, _, _ = make_manager(tmp_path)
    v = {x.id: x for x in mgr.list()}
    assert list(v) == ["llm", "stt", "tts", "operaio"]
    # il vecchio "gpu" del runtime alveare è l'iGPU, l'id Hugging Face di Whisper è il modello del catalogo
    assert v["llm"].model == "gemma4-e4b" and v["llm"].device == "igpu0" and v["llm"].engine == "alveare"
    assert v["stt"].model == "whisper-large-v3-turbo" and v["stt"].device == "cpu"
    assert v["tts"].model == "kokoro-82m" and v["tts"].engine == "kokoro"
    slots["tts"].device = "gpu"  # per Kokoro il vecchio "gpu" era CUDA
    assert mgr.view("tts").device == "cuda0"
    assert v["operaio"].model == "qwen3.6-35b-a3b-ud-q4-k-xl" and v["operaio"].device == "cuda0"


def test_view_reads_live_state(tmp_path):
    """Nessuna copia: quello che scrivono le API vecchie o il log del runtime si vede subito."""
    mgr, slots, _, svc = make_manager(tmp_path)
    slots["llm"].status, slots["llm"].load_progress = "starting", 42.0
    assert mgr.view("llm").status == "starting" and mgr.view("llm").progress == 42.0
    svc.engine.status, svc.engine.alive = "running", True  # l'operaio si è avviato da solo con una chat
    assert mgr.view("operaio").status == "running"


def test_load_translates_device_and_model(tmp_path):
    mgr, _, calls, _ = make_manager(tmp_path)
    assert mgr.load("llm", "gemma4-e4b", "igpu0").status == "starting"
    assert calls[-1] == ("llm", "gemma4-e4b", "gpu")
    mgr.load("tts", "kokoro-82m", "cuda0")
    assert calls[-1] == ("tts", "hexgrad/Kokoro-82M", "gpu")  # Kokoro vuole l'id HF e "gpu" per CUDA
    mgr.load("stt", "whisper-base")  # senza dispositivo: quello consigliato (NPU senza kernel -> cpu)
    assert calls[-1] == ("stt", "whisper-base", "cpu")


def test_load_refusals(tmp_path):
    mgr, _, calls, _ = make_manager(tmp_path)
    with pytest.raises(SlotError) as e:
        mgr.load("llm", "kokoro-82m")
    assert e.value.status == 409 and "alveare" in e.value.reasons[0]
    with pytest.raises(SlotError) as e:
        mgr.load("llm", "gemma4-e4b", "npu0")  # niente kernel NPU nel repo finto
    assert e.value.status == 409 and any("build-kernels" in r for r in e.value.reasons)
    with pytest.raises(SlotError) as e:
        mgr.load("llm", "non-esiste")
    assert e.value.status == 404
    with pytest.raises(SlotError) as e:
        mgr.load("nessuno", "gemma4-e4b")
    assert e.value.status == 404
    assert calls == []


def test_load_refused_while_busy(tmp_path):
    mgr, slots, calls, _ = make_manager(tmp_path)
    with mgr.lock("llm"):  # un'API vecchia sta avviando lo slot
        with pytest.raises(SlotError) as e:
            mgr.load("llm", "gemma4-e4b", "cpu")
        assert e.value.status == 409
    slots["llm"].status = "starting"
    with pytest.raises(SlotError):
        mgr.load("llm", "gemma4-e4b", "cpu")
    assert calls == []


def test_swap_counts_memory_of_outgoing_model(tmp_path):
    devs = [dict(d) for d in DEVS]
    devs[3]["memory_free_mb"] = 1000  # RAM quasi piena...
    mgr, slots, calls, _ = make_manager(tmp_path, devs)
    with open(tmp_path / "quantized_weights_qwen" / "w.bin", "wb") as f:
        f.truncate(2 * 2**30)  # 2 GB, sparso
    with pytest.raises(SlotError):
        mgr.load("llm", "gemma4-e4b", "cpu")
    # ...ma se lo slot ha già un modello grande, cambiarlo libera la sua memoria
    slots["llm"].model, slots["llm"].device, slots["llm"].status = "qwen", "cpu", "running"
    mgr.load("llm", "gemma4-e4b", "cpu")
    assert calls[-1] == ("llm", "gemma4-e4b", "cpu")


def test_operaio_load_and_unload(tmp_path):
    mgr, _, _, svc = make_manager(tmp_path)
    v = mgr.load("operaio", "qwen3.6-35b-a3b-ud-q4-k-xl", "cuda0")
    assert svc.engine.ensured == ["fast"] and v.status == "running"
    with svc.engine.serial:  # sta servendo una delega: non si interrompe
        with pytest.raises(SlotError) as e:
            mgr.unload("operaio")
        assert e.value.status == 409
        with pytest.raises(SlotError):
            mgr.load("operaio", "qwen3.6-35b-a3b-ud-q4-k-xl")
    assert mgr.unload("operaio").status == "stopped"


def test_operaio_switches_model(tmp_path):
    """Un altro GGUF (anche diviso in parti, con sidecar MTP) si carica cambiando il modello dell'operaio."""
    mgr, _, _, svc = make_manager(tmp_path)
    q4 = tmp_path / "gguf" / "Qwen4-35B-A3B"
    q4.mkdir()
    for i, gb in ((1, 0), (2, 28), (3, 5)):
        with open(q4 / f"Qwen4-35B-A3B-Q4_K_M-0000{i}-of-00003.gguf", "wb") as f:
            f.truncate(gb * 2**30)
    (q4 / "mtp-Qwen4-35B-A3B-Q8_0.gguf").write_text("")
    mgr.load("operaio", "qwen3.6-35b-a3b-ud-q4-k-xl", "cuda0")
    assert svc.engine.ensured == ["fast"] and svc.switched == []
    v = mgr.load("operaio", "qwen4-35b-a3b-q4-k-m", "cuda0")
    assert svc.switched == ["Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"] and svc.engine.stopped == 1
    assert svc.engine.ensured == ["fast", "fast"]  # Qwen4 ha il suo preset misurato
    assert svc.cfg.profiles["long"].ctx == 131072 and svc.cfg.mtp_model.endswith("mtp-Qwen4-35B-A3B-Q8_0.gguf")
    assert v.model == "qwen4-35b-a3b-q4-k-m" and v.status == "running"
    # durante una richiesta non si cambia modello
    with svc.engine.serial:
        with pytest.raises(SlotError) as e:
            mgr.load("operaio", "qwen3.6-35b-a3b-ud-q4-k-xl")
        assert e.value.status == 409
    with pytest.raises(SlotError) as e:
        mgr.load("operaio", "gemma4-e4b")  # non è un GGUF
    assert e.value.status == 409


def test_operaio_slot_mutations_are_admin_only():
    """Come /api/worker/start|stop: un token 'user' sulla LAN non accende l'operaio."""
    user = SimpleNamespace(role="user")
    for path in ("/api/v1/slots/operaio/load", "/api/v1/slots/operaio/unload"):
        _, err = decide("strict", "POST", path, "192.168.1.50", user)
        assert err and err[0] == 403
    _, err = decide("strict", "POST", "/api/v1/slots/llm/load", "192.168.1.50", user)
    assert err is None  # gli altri slot come /api/control/slot/start
    _, err = decide("strict", "GET", "/api/v1/slots", "192.168.1.50", user)
    assert err is None


# --------------------------------------------------------------------------- API (control server)

from fastapi.testclient import TestClient  # noqa: E402

import runtime.py.control_server as cs  # noqa: E402
from runtime.py.server import context, engines, routes_audio, routes_legacy, routes_models  # noqa: E402

client = TestClient(cs.app, client=("127.0.0.1", 50000))

LEGACY_STATUS_KEYS = {"status", "is_running", "is_loaded", "load_progress", "load_step", "tok_per_sec", "model",
                      "device", "host", "port", "legacy", "offline", "pid", "uptime_seconds", "first_launch",
                      "last_error", "cpu_usage", "npu_usage", "gpu_usage", "slots"}
LEGACY_SLOT_KEYS = {"slot_id", "task", "status", "model", "device", "is_loaded", "tok_per_sec", "port",
                    "load_progress", "load_step", "error", "last_error"}


@pytest.fixture
def api(tmp_path, monkeypatch):
    mgr, slots, calls, svc = make_manager(tmp_path)
    monkeypatch.setattr(context, "_slot_manager", mgr)
    return mgr, slots, calls, svc


def test_legacy_status_shape_unchanged():
    """L'app Android legge /api/status: stesse chiavi e solo i tre slot di sempre."""
    r = client.get("/api/status")
    assert r.status_code == 200
    d = r.json()
    assert set(d) == LEGACY_STATUS_KEYS
    assert set(d["slots"]) == {"llm", "stt", "tts"}
    for s in d["slots"].values():
        assert set(s) == LEGACY_SLOT_KEYS


def test_legacy_slot_routes_use_slot_lock(api):
    mgr, _, _, _ = api
    seen = []
    with patch.object(routes_legacy, "start_stt_slot", lambda model, device: seen.append(mgr.lock("stt").locked())), \
            patch.object(routes_legacy, "stop_slot", lambda sid: seen.append((sid, mgr.lock("stt").locked()))):
        r = client.post("/api/control/slot/start", json={"slot": "stt", "model": "whisper-base", "device": "cpu"})
        assert r.status_code == 200 and r.json()["slot"] == "stt"
        r = client.post("/api/control/slot/stop", json={"slot": "stt"})
        assert r.status_code == 200
    assert seen == [True, ("stt", True)]


def test_v1_slot_routes(api):
    _, _, calls, _ = api
    r = client.get("/api/v1/slots")
    assert r.status_code == 200 and [s["id"] for s in r.json()] == ["llm", "stt", "tts", "operaio"]
    r = client.post("/api/v1/slots/llm/load", json={"model": "gemma4-e4b", "device": "cpu"})
    assert r.status_code == 202 and r.json()["slot"]["status"] == "starting"
    assert r.json()["job"]["kind"] == "slot.load" and r.json()["slot"]["job"] == r.json()["job"]["id"]
    assert calls[-1] == ("llm", "gemma4-e4b", "cpu")
    r = client.post("/api/v1/slots/llm/load", json={"model": "gemma4-e4b", "device": "npu0"})
    assert r.status_code == 409 and r.json()["reasons"]
    r = client.post("/api/v1/slots/llm/unload")
    assert r.status_code == 200 and calls[-1] == ("llm", "stop")
    assert client.get("/api/v1/slots/boh").status_code == 404


def test_v1_operaio_load_forbidden_from_lan_user(api, monkeypatch):
    store = cs.get_token_store()
    monkeypatch.setattr(context, "get_auth_mode", lambda: "admin-only")
    lan = TestClient(cs.app, client=("192.168.1.50", 50000))
    r = lan.post("/api/v1/slots/operaio/load", json={"model": "qwen3.6-35b-a3b-ud-q4-k-xl"})
    assert r.status_code == 403
    assert lan.get("/api/v1/slots").status_code == 200
    del store

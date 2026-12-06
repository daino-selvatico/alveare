"""Test dell'operaio locale (worker_engine), della delega (delegate) e del server MCP.

Non serve una GPU: llama-server è sostituito da un finto server HTTP (tests/fixtures/fake_llama_server.py).
"""
import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.py.worker_engine import (  # noqa: E402
    Profile, WorkerConfig, WorkerEngine, WorkerError, build_command, check_ram, choose_profile, estimate_tokens,
    find_sidecars, model_parts, model_size_gb, ram_required_gb)
from runtime.py.delegate import DelegateManager, Toolbox, DEFAULT_ALLOWED_COMMANDS  # noqa: E402

FAKE = ROOT / "tests" / "fixtures" / "fake_llama_server.py"


@pytest.fixture(autouse=True)
def _isolated_worker_log(tmp_path, monkeypatch):
    monkeypatch.setenv("ALVEARE_WORKER_LOG", str(tmp_path / "operaio.log"))


def _free_port():
    import socket
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def _cfg(tmp_path, **kw):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"\0" * 1024)
    wrapper = tmp_path / "llama-server"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {FAKE} \"$@\"\n")
    wrapper.chmod(0o755)
    base = dict(binary=str(wrapper), model_path=str(model), port=_free_port(), use_scope=False, nice=0,
                vram_gb=0, ram_margin_gb=1, startup_timeout_s=20, idle_unload_s=0)
    base.update(kw)
    return WorkerConfig.from_dict(base)


# ----------------------------------------------------------------------------- governo

def test_config_override_profiles():
    cfg = WorkerConfig.from_dict({"profiles": {"fast": {"ncmoe": 30}, "tiny": {"ctx": 8192}}, "port": 9999})
    assert cfg.profiles["fast"].ncmoe == 30 and cfg.profiles["fast"].mtp is True
    assert cfg.profiles["tiny"].ctx == 8192 and cfg.port == 9999
    with pytest.raises(WorkerError):
        WorkerConfig.from_dict({"default_profile": "nope"})


def test_choose_profile():
    cfg = WorkerConfig()
    assert choose_profile(cfg, 1000, 1000).name == "fast"
    assert choose_profile(cfg, 100_000, 2000).name == "long"
    # profilo già caricato che basta: si tiene (niente riavvio)
    assert choose_profile(cfg, 1000, 1000, current="long").name == "long"
    with pytest.raises(WorkerError, match="troppo grande"):
        choose_profile(cfg, 300_000, 1000)
    with pytest.raises(WorkerError, match="contesto"):
        choose_profile(cfg, 100_000, 1000, requested="fast")
    with pytest.raises(WorkerError, match="sconosciuto"):
        choose_profile(cfg, 10, 10, requested="boh")


def test_estimate_tokens_scales_with_content():
    small = estimate_tokens({"messages": [{"role": "user", "content": "ciao"}]})
    big = estimate_tokens({"messages": [{"role": "user", "content": "x" * 32000}], "tools": [{"a": "b" * 3200}]})
    assert small < 50 and 10_000 < big < 12_000


def test_build_command_profiles():
    cfg = WorkerConfig(use_scope=True, nice=5)
    fast = build_command(cfg, cfg.profiles["fast"], scope_available=True)
    assert fast[:3] == ["systemd-run", "--user", "--scope"] and "CPUWeight=50" in fast
    assert fast[fast.index("-ncmoe") + 1] == "28" and "--fit" in fast and fast[fast.index("--fit") + 1] == "off"
    assert "draft-mtp" in fast and fast[fast.index("--reasoning") + 1] == "off"
    assert fast[fast.index("--cache-ram") + 1] == "8192" and fast[fast.index("-np") + 1] == "1"
    long_ = build_command(cfg, cfg.profiles["long"], scope_available=False)
    assert long_[0] == "nice" and "-ncmoe" not in long_ and long_[long_.index("--fit") + 1] == "on"
    thinking = build_command(WorkerConfig(use_scope=False, nice=0), Profile("t", 4096, thinking=True, mtp=False))
    assert thinking[thinking.index("--reasoning") + 1] == "on" and "--spec-type" not in thinking


def test_check_ram(tmp_path):
    m = tmp_path / "m.gguf"
    with open(m, "wb") as f:
        f.truncate(int(20e9))  # file sparso da 20 GB
    cfg = WorkerConfig(model_path=str(m), vram_gb=10, ram_margin_gb=6)
    check_ram(cfg, 20.0)  # serve 10+2+6 = 18
    with pytest.raises(WorkerError, match="RAM insufficiente"):
        check_ram(cfg, 15.0)


def _split_model(d: Path, sizes_gb=(0, 28, 5), name="Qwen4-35B-A3B-Q4_K_M") -> Path:
    d.mkdir(parents=True, exist_ok=True)
    n = len(sizes_gb)
    for i, gb in enumerate(sizes_gb, 1):
        with open(d / f"{name}-{i:05d}-of-{n:05d}.gguf", "wb") as f:
            f.truncate(int(gb * 1e9))
    return d / f"{name}-00001-of-{n:05d}.gguf"


def test_split_gguf_parts_size_and_sidecars(tmp_path):
    first = _split_model(tmp_path / "q4")
    assert [p.name for p in model_parts(str(first))] == [
        f"Qwen4-35B-A3B-Q4_K_M-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
    assert round(model_size_gb(str(first))) == 33  # tutte le parti, non solo la prima (che pesa pochi KB)
    assert find_sidecars(str(first)) == {}
    (tmp_path / "q4" / "mtp-Qwen4-35B-A3B-Q4_0.gguf").write_text("")
    (tmp_path / "q4" / "mtp-Qwen4-35B-A3B-Q8_0.gguf").write_text("")
    (tmp_path / "q4" / "mmproj-Qwen4-35B-A3B-Q8_0.gguf").write_text("")
    sc = find_sidecars(str(first))
    assert sc["mtp"].endswith("mtp-Qwen4-35B-A3B-Q8_0.gguf") and sc["mmproj"].endswith("mmproj-Qwen4-35B-A3B-Q8_0.gguf")
    # cartella con più modelli: niente abbinamenti a caso
    (tmp_path / "q4" / "altro.gguf").write_text("")
    assert find_sidecars(str(first)) == {}


def test_for_model_presets_generic_and_overrides(tmp_path):
    base = WorkerConfig.from_dict({"use_scope": False, "nice": 0})
    # il modello di base tiene i suoi profili misurati
    assert base.for_model(base.model_path) is base
    # un altro file con lo stesso nome del preset Qwen3.6 (es. la copia sul NAS) eredita i profili misurati
    nas = tmp_path / "nas" / "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
    nas.parent.mkdir()
    nas.write_text("")
    c = base.for_model(str(nas))
    assert set(c.profiles) == {"fast", "long"} and c.default_profile == "fast" and c.profiles["fast"].ncmoe == 28
    # mai misurato: profilo prudente con --fit e senza MTP
    first = _split_model(tmp_path / "q4", name="Nuovo-30B-Q4_K_M")
    (tmp_path / "q4" / "mtp-Nuovo-30B-Q8_0.gguf").write_text("")
    g = base.for_model(str(first))
    assert list(g.profiles) == ["auto"] and g.mtp_model is None and g.model_path == str(first)
    cmd = build_command(g, g.profiles["auto"], scope_available=False)
    assert cmd[cmd.index("--fit") + 1] == "on" and "--spec-type" not in cmd and cmd[cmd.index("-m") + 1] == str(first)
    assert base.model_path != str(first) and list(base.profiles) == ["fast", "long"]  # la base non cambia
    # impostazioni dalla configurazione: profili, RAM dichiarata, mmap, sidecar MTP trovato da solo
    cfg = WorkerConfig.from_dict({"use_scope": False, "nice": 0, "models": {first.name: {
        "default_profile": "fast", "ram_gb": 14, "load_mode": "mmap", "extra": ["--lazy-mode", "on"],
        "profiles": {"fast": {"ctx": 65536, "ncmoe": 20, "mtp": True}}}}})
    q = cfg.for_model(str(first))
    assert q.default_profile == "fast" and ram_required_gb(q) == 14 and q.mtp_model.endswith("mtp-Nuovo-30B-Q8_0.gguf")
    cmd = build_command(q, q.profiles["fast"], scope_available=False)
    assert cmd[cmd.index("-md") + 1] == q.mtp_model and "draft-mtp" in cmd
    assert cmd[cmd.index("-lm") + 1] == "mmap" and cmd[cmd.index("--lazy-mode") + 1] == "on"
    assert cmd[cmd.index("-ncmoe") + 1] == "20"
    with pytest.raises(WorkerError, match="profilo di default"):
        WorkerConfig.from_dict({"models": {first.name: {"default_profile": "x"}}}).for_model(str(first))


def test_qwen4_preset(tmp_path):
    """Preset misurato: profili fast/long con MTP dal sidecar, PLE in RAM, RAM dichiarata."""
    first = _split_model(tmp_path / "q4")
    (tmp_path / "q4" / "mtp-Qwen4-35B-A3B-Q8_0.gguf").write_text("")
    q = WorkerConfig.from_dict({"use_scope": False, "nice": 0}).for_model(str(first))
    assert q.default_profile == "fast" and q.profiles["long"].ctx == 131072 and ram_required_gb(q) == 28.0
    cmd = build_command(q, q.profiles["fast"], scope_available=False)
    assert cmd[cmd.index("--lazy-mode") + 1] == "off" and cmd[cmd.index("-md") + 1].endswith("mtp-Qwen4-35B-A3B-Q8_0.gguf")
    assert cmd[cmd.index("-lm") + 1] == "none" and cmd[cmd.index("--fit") + 1] == "on"


def test_ram_check_counts_all_parts(tmp_path):
    first = _split_model(tmp_path / "q4", name="Nuovo-30B-Q4_K_M")
    cfg = WorkerConfig.from_dict({"vram_gb": 11, "ram_margin_gb": 6}).for_model(str(first))
    assert round(ram_required_gb(cfg)) == 24  # 33 GB - 11 in VRAM + 2
    with pytest.raises(WorkerError, match="RAM insufficiente"):
        check_ram(cfg, 25.0)


# ----------------------------------------------------------------------------- motore (finto llama-server)

def test_engine_start_chat_switch_and_stop(tmp_path):
    cfg = _cfg(tmp_path, profiles={"fast": {"ctx": 4096}, "long": {"ctx": 65536}})
    eng = WorkerEngine(cfg, log=lambda m: None, mem_available=lambda: 64.0)
    try:
        r = eng.chat({"messages": [{"role": "user", "content": "ciao"}], "max_tokens": 64})
        assert r["choices"][0]["message"]["content"].startswith("eco:") and eng.profile.name == "fast"
        assert r["_seen"]["model"] == "operaio" and r["_seen"]["cache_prompt"] is True
        pid = eng.process.pid
        eng.chat({"messages": [{"role": "user", "content": "x" * 40000}], "max_tokens": 64})
        assert eng.profile.name == "long" and eng.process.pid != pid  # riavvio con profilo più ampio
        args = json.loads((tmp_path / "args.json").read_text()) if (tmp_path / "args.json").exists() else None
        assert eng.status_dict()["status"] == "running" and eng.requests_served == 2
    finally:
        eng.shutdown()
    assert eng.status_dict()["status"] == "stopped" and eng.process is None


def test_service_switches_model_and_remembers(tmp_path):
    from runtime.py.worker_api import WorkerService
    base = _cfg(tmp_path)
    other = tmp_path / "altro" / "Altro-7B-Q4_K_M.gguf"
    other.parent.mkdir()
    other.write_bytes(b"\0" * 1024)
    saved = []
    d = {k: getattr(base, k) for k in ("binary", "model_path", "port", "use_scope", "nice", "vram_gb",
                                        "ram_margin_gb", "startup_timeout_s", "idle_unload_s")}
    svc = WorkerService(d, log=lambda m: None, on_model_change=saved.append)
    svc.engine.mem_available = lambda: 64.0
    try:
        svc.engine.ensure(svc.cfg.profiles["fast"])
        pid = svc.engine.process.pid
        assert svc.use_model(str(other)) is True
        assert not svc.engine.is_alive() and svc.engine.status == "stopped"  # il server vecchio è fermato
        assert saved == [str(other)] and svc.cfg.default_profile == "auto"
        svc.engine.ensure(svc.cfg.profiles["auto"])
        assert svc.engine.process.pid != pid and svc.engine.status_dict()["model"] == other.name
        assert svc.use_model(str(other)) is False and saved == [str(other)]  # stesso modello: niente da fare
        with svc.engine.serial:
            with pytest.raises(WorkerError, match="sta lavorando"):
                svc.use_model(base.model_path)
    finally:
        svc.engine.shutdown()
    # al riavvio di alveare riparte dal modello scelto
    svc2 = WorkerService({**d, "active_model": str(other)}, log=lambda m: None)
    assert svc2.cfg.model_path == str(other) and svc2.base_cfg.model_path == base.model_path
    svc2.engine.shutdown()
    svc3 = WorkerService({**d, "active_model": "/sparito.gguf"}, log=lambda m: None)
    assert svc3.cfg.model_path == base.model_path  # file non più presente: si torna al modello di base
    svc3.engine.shutdown()


def test_engine_refuses_when_ram_low(tmp_path):
    cfg = _cfg(tmp_path)
    eng = WorkerEngine(cfg, log=lambda m: None, mem_available=lambda: 0.5)
    with pytest.raises(WorkerError, match="RAM insufficiente"):
        eng.chat({"messages": [{"role": "user", "content": "ciao"}]})
    assert eng.status == "error" and eng.process is None
    eng.shutdown()


def test_engine_reports_crash_on_startup(tmp_path):
    cfg = _cfg(tmp_path)
    Path(cfg.binary).write_text("#!/bin/sh\necho 'cudaMalloc failed: out of memory' >&2\nexit 1\n")
    eng = WorkerEngine(cfg, log=lambda m: None, mem_available=lambda: 64.0)
    with pytest.raises(WorkerError, match="out of memory"):
        eng.ensure(cfg.profiles["fast"])
    eng.shutdown()


def test_engine_idle_unload(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, idle_unload_s=1)
    eng = WorkerEngine(cfg, log=lambda m: None, mem_available=lambda: 64.0)
    try:
        eng.ensure(cfg.profiles["fast"])
        eng.last_used = time.time() - 10
        # il watcher controlla ogni 30 s: lo si invoca direttamente con un evento che scatta subito
        eng._stop_idle.set(); eng._idle_thread.join(timeout=5); eng._stop_idle.clear()
        assert eng.is_alive()
        import threading
        t = threading.Thread(target=eng._idle_watcher, daemon=True)
        monkeypatch.setattr(eng._stop_idle, "wait", lambda s: (eng._stop_idle.is_set()))
        t.start()
        deadline = time.time() + 15
        while eng.is_alive() and time.time() < deadline:
            time.sleep(0.2)
        assert not eng.is_alive()
    finally:
        eng._stop_idle.set()
        eng.shutdown()


# ----------------------------------------------------------------------------- toolbox e delega

def test_toolbox_confinement(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / ".git").mkdir()
    tb = Toolbox(tmp_path, DEFAULT_ALLOWED_COMMANDS, command_timeout_s=30)
    assert "ERRORE" in tb.run("read_file", {"path": "../etc/passwd"})
    assert "ERRORE" in tb.run("read_file", {"path": ".git/config"})
    assert tb.run("read_file", {"path": "/a.py"}).endswith("x = 1")  # assoluto = relativo alla root
    assert "ERRORE" in tb.run("edit_file", {"path": "a.py", "old": "y", "new": "z"})
    for bad in ["rm -rf .", "pytest --basetemp=/home", "pytest ../x", "git diff --output=/tmp/x",
                "python -m pytest -o cache_dir=/", "pytest /etc", "bash -c ls"]:
        assert "non permesso" in tb.run("run_command", {"command": bad}), bad
    assert tb.run("run_command", {"command": "ls"}).startswith("[exit 0]")
    # i comandi trovano prima il venv del repo, poi l'interprete di alveare
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    path = tb.command_env()["PATH"].split(":")
    assert path[0] == str(tmp_path / ".venv" / "bin") and path[1] == str(Path(sys.executable).parent)
    assert "ERRORE" in tb.run("nope", {})


def _git_repo(path: Path) -> Path:
    path.mkdir()
    (path / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (path / "test_calc.py").write_text("from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    for c in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"]):
        subprocess.run(["git", "-C", str(path), *c], check=True)
    return path


def _scripted_chat(script):
    calls = iter(script)

    def chat(body):
        assert body["tools"] and body["messages"][0]["role"] == "system"
        step = next(calls)
        msg = {"role": "assistant", "content": step.get("content", "")}
        if "tools" in step:
            msg["tool_calls"] = [{"id": f"c{i}", "type": "function",
                                  "function": {"name": n, "arguments": json.dumps(a)}} for i, (n, a) in enumerate(step["tools"])]
        return {"choices": [{"message": msg}]}
    return chat


def test_delegate_end_to_end_with_scripted_model(tmp_path):
    repo = _git_repo(tmp_path / "repo")
    chat = _scripted_chat([
        {"tools": [("read_file", {"path": "calc.py"})]},
        {"tools": [("edit_file", {"path": "calc.py", "old": "a - b", "new": "a + b"}),
                   ("run_command", {"command": f"{Path(sys.executable).name} -m pytest -q"})]},
        {"content": "Corretto add: usava la sottrazione. Test verdi."},
    ])
    mgr = DelegateManager(chat, log=lambda m: None)
    # l'interprete dei test potrebbe non chiamarsi 'python': lo si permette esplicitamente
    allowed = DEFAULT_ALLOWED_COMMANDS + [f"{Path(sys.executable).name} -m pytest"]
    job = mgr.wait(mgr.submit("Correggi add in calc.py", str(repo), allowed).id, 60)
    assert job.status == "done", job.error
    assert "Corretto add" in job.summary and job.turns == 3 and job.tool_calls == 3
    assert "+    return a + b" in job.diff and job.commit and job.branch.startswith("alveare/delegate-")
    test_out = next(t for t in job.transcript if t.get("tool") == "run_command")["result"]
    assert test_out.startswith("[exit 0]") and "1 passed" in test_out
    # il checkout dell'utente non è toccato, il commit sta solo sul branch di delega
    assert "a - b" in (repo / "calc.py").read_text()
    log = subprocess.run(["git", "-C", str(repo), "log", "--oneline", job.branch], capture_output=True, text=True).stdout
    assert "alveare delegate" in log


def test_delegate_rejects_non_git(tmp_path):
    mgr = DelegateManager(lambda b: {}, log=lambda m: None)
    with pytest.raises(RuntimeError):
        mgr.submit("x", str(tmp_path))
    with pytest.raises(ValueError):
        mgr.submit("x", str(tmp_path / "manca"))


def test_delegate_model_error_marks_failed(tmp_path):
    repo = _git_repo(tmp_path / "repo")

    def chat(body):
        raise WorkerError("RAM insufficiente per l'operaio")
    mgr = DelegateManager(chat, log=lambda m: None)
    job = mgr.wait(mgr.submit("x", str(repo)).id, 30)
    assert job.status == "failed" and "RAM insufficiente" in job.error


# ----------------------------------------------------------------------------- MCP

def test_mcp_handshake_and_tools_list():
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "alveare_mcp.py")], text=True, capture_output=True,
                       input="\n".join(json.dumps(m) for m in [
                           {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
                           {"jsonrpc": "2.0", "method": "notifications/initialized"},
                           {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                           {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "nope", "arguments": {}}},
                       ]) + "\n", timeout=30)
    out = [json.loads(l) for l in p.stdout.splitlines()]
    assert [o["id"] for o in out] == [1, 2, 3]
    assert out[0]["result"]["serverInfo"]["name"] == "alveare"
    assert {t["name"] for t in out[1]["result"]["tools"]} == {"delegate", "delegate_status", "ask_operaio", "operaio_status"}
    assert out[2]["result"]["isError"] is True


def test_delegate_endpoints_are_localhost_only():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from runtime.py import worker_api

    class Svc:  # servizio finto: se la guardia funziona non viene mai usato
        def __getattr__(self, name):
            raise AssertionError("raggiunto il servizio senza passare la guardia")
    app = FastAPI()
    app.include_router(worker_api.create_worker_router(lambda: Svc()))
    remote = TestClient(app, client=("192.168.1.50", 5555))
    for method, path in [("post", "/api/delegate"), ("get", "/api/delegate"), ("get", "/api/delegate/x"),
                         ("post", "/api/worker/start"), ("post", "/api/worker/stop")]:
        r = remote.post(path, json={"task": "x", "repo": "/tmp"}) if method == "post" else remote.get(path)
        assert r.status_code == 403, (path, r.status_code)
    local = TestClient(app, client=("127.0.0.1", 5555))
    # da localhost la guardia lascia passare (il servizio finto allora esplode: prova che è stato raggiunto)
    import pytest as _pt
    with _pt.raises(AssertionError, match="senza passare la guardia"):
        local.get("/api/delegate/x")

"""Fase 1a: rilevamento dispositivi (sysfs/procfs finti) e catalogo con regole di compatibilità."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.py.catalog import Catalog, legacy_device_kind  # noqa: E402
from runtime.py.devices import DeviceProbe  # noqa: E402


# --------------------------------------------------------------------------- finto hardware

def _w(p: Path, text: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


class FakeRun:
    def __init__(self):
        self.smi = (0, "12282, 512, 7, 595.112.07, 41, 12.3\n", "")
        self.completions = 0
        self.names = {"0000:c5:00.0": "Strix [Radeon 880M / 890M]", "0000:03:00.0": "AD104 [GeForce RTX 4070 Ti]",
                      "0000:01:00.0": "JHL6340 Thunderbolt 3 Bridge", "0000:c6:00.1": "Strix Neural Processing Unit"}
        self.calls = []

    def __call__(self, cmd, timeout=3.0):
        self.calls.append(cmd[0])
        if cmd[0] == "lspci":
            n = self.names.get(cmd[-1], "")
            return subprocess.CompletedProcess(cmd, 0, f'{cmd[-1]} "VGA" "Vendor" "{n}" -r00\n', "")
        if cmd[0] == "nvidia-smi":
            rc, out, err = self.smi
            return subprocess.CompletedProcess(cmd, rc, out, err)
        if cmd[0] == "xrt-smi":
            data = {"devices": [{"aie_partitions": {"partitions": [
                {"num_cols": 8, "hw_contexts": [{"status": "Active", "command_completions": self.completions}]}]}}]}
            return subprocess.CompletedProcess(cmd, 0, "header\n" + json.dumps(data), "")
        raise FileNotFoundError(cmd[0])


def make_machine(tmp: Path, nvidia_driver="nvidia", nvidia_first=True):
    sysd, proc, dev = tmp / "sys", tmp / "proc", tmp / "dev"
    devs = sysd / "devices" / "pci0000:00"
    drivers = sysd / "bus" / "pci" / "drivers"
    bus = sysd / "bus" / "pci" / "devices"
    bus.mkdir(parents=True)

    def pci(path: Path, vendor, cls, driver=None, files=None):
        _w(path / "vendor", vendor)
        _w(path / "class", cls)
        for k, v in (files or {}).items():
            _w(path / k, v)
        if driver:
            (drivers / driver).mkdir(parents=True, exist_ok=True)
            os.symlink(drivers / driver, path / "driver")
        os.symlink(path, bus / path.name)

    # eGPU NVIDIA dietro un bridge Thunderbolt Intel
    bridge = devs / "0000:00:01.1" / "0000:01:00.0"
    nv = bridge / "0000:03:00.0"
    igpu = devs / "0000:c5:00.0"
    order = [("nv",), ("ig",)] if nvidia_first else [("ig",), ("nv",)]
    for (which,) in order:
        if which == "nv":
            pci(bridge, "0x8086", "0x060400")
            pci(nv, "0x10de", "0x030000", nvidia_driver, {"current_link_speed": "8.0 GT/s PCIe", "current_link_width": "4"})
        else:
            pci(igpu, "0x1002", "0x038000", "amdgpu", {
                "mem_info_vram_total": str(2 * 2**30), "mem_info_vram_used": str(1 * 2**30),
                "mem_info_gtt_total": str(48 * 2**30), "mem_info_gtt_used": str(3 * 2**30), "gpu_busy_percent": "37"})
    npu = devs / "0000:c6:00.1"
    pci(npu, "0x1022", "0x118000", "amdxdna")
    (sysd / "class" / "accel" / "accel0").mkdir(parents=True)
    os.symlink(npu, sysd / "class" / "accel" / "accel0" / "device")
    _w(dev / "accel" / "accel0", "")
    _w(proc / "cpuinfo", "processor : 0\nmodel name : AMD Ryzen AI 9 HX 470\nflags : fpu avx2 avx512f\nprocessor : 1\n")
    _w(proc / "stat", "cpu 100 0 100 800 0 0 0 0 0 0\n")
    _w(proc / "meminfo", "MemTotal: 62914560 kB\nMemAvailable: 41943040 kB\nSwapTotal: 8388608 kB\nSwapFree: 6291456 kB\n")
    _w(proc / "pressure" / "memory", "some avg10=1.25 avg60=0.50 avg300=0.10 total=1\nfull avg10=0.00\n")
    run = FakeRun()
    return DeviceProbe(sysfs=str(sysd), procfs=str(proc), devfs=str(dev), run=run, slow_interval_s=0), run, proc


# --------------------------------------------------------------------------- dispositivi

def test_ids_kinds_and_measures(tmp_path):
    probe, run, proc = make_machine(tmp_path)
    devs = {d.id: d for d in probe.snapshot()}
    assert set(devs) == {"npu0", "igpu0", "cuda0", "cpu"}
    ig, nv, cpu = devs["igpu0"], devs["cuda0"], devs["cpu"]
    assert ig.name == "Strix [Radeon 880M / 890M]" and ig.utilization_percent == 37
    assert ig.memory_total_mb == 50 * 1024 and ig.memory_used_mb == 4 * 1024 and "vulkan" in ig.backends
    assert nv.status == "ok" and nv.memory_total_mb == 12282 and nv.memory_free_mb == 12282 - 512
    assert nv.extra["connection"] == "thunderbolt" and nv.extra["pcie_width"] == "4"
    assert cpu.memory_total_mb == 61440 and cpu.memory_free_mb == 40960 and "avx512" in cpu.backends
    assert cpu.extra["memory_pressure_avg10"] == 1.25 and cpu.extra["swap_used_mb"] == 2048
    assert cpu.utilization_percent is None  # serve una seconda lettura
    _w(proc / "stat", "cpu 200 0 200 900 0 0 0 0 0 0\n")  # +200 occupato, +100 idle
    assert next(d for d in probe.snapshot() if d.id == "cpu").utilization_percent == pytest.approx(66.7)


def test_ids_do_not_depend_on_card_order(tmp_path):
    a, _, _ = make_machine(tmp_path / "a", nvidia_first=True)
    b, _, _ = make_machine(tmp_path / "b", nvidia_first=False)
    assert [d.id for d in a.snapshot()] == [d.id for d in b.snapshot()] == ["npu0", "igpu0", "cuda0", "cpu"]


def test_nvidia_driver_mismatch_is_actionable(tmp_path):
    probe, run, _ = make_machine(tmp_path)
    run.smi = (18, "", "Failed to initialize NVML: Driver/library version mismatch\nNVML library version: 595.112\n")
    nv = next(d for d in probe.snapshot() if d.id == "cuda0")
    assert nv.status == "driver_error" and "riavvia" in nv.status_detail and nv.utilization_percent is None


def test_nvidia_bound_to_vfio_is_unavailable(tmp_path):
    probe, _, _ = make_machine(tmp_path, nvidia_driver="vfio-pci")
    nv = next(d for d in probe.snapshot() if d.id == "cuda0")
    assert nv.status == "unavailable" and "vfio-pci" in nv.status_detail and nv.backends == []


def test_npu_activity_is_measured_not_invented(tmp_path):
    probe, run, _ = make_machine(tmp_path)
    npu = lambda: next(d for d in probe.snapshot() if d.id == "npu0")  # noqa: E731
    first = npu()
    assert first.status == "ok" and first.utilization_percent is None and first.extra["columns"] == 8
    run.completions = 50
    assert npu().utilization_percent == 100.0  # attività reale tra le due letture
    vals = [npu().utilization_percent for _ in range(4)]  # nessun nuovo comando: scende
    assert vals == sorted(vals, reverse=True) and vals[-1] < 20


def test_slow_commands_are_cached(tmp_path):
    probe, run, _ = make_machine(tmp_path)
    probe.slow_interval_s = 60
    for _ in range(5):
        probe.snapshot()
    assert run.calls.count("nvidia-smi") == 1 and run.calls.count("xrt-smi") == 1


# --------------------------------------------------------------------------- catalogo

DEVS = [
    {"id": "npu0", "kind": "npu", "status": "ok", "memory_free_mb": None, "memory_kind": "system"},
    {"id": "igpu0", "kind": "igpu", "status": "ok", "memory_free_mb": 40000, "memory_kind": "gtt+vram"},
    {"id": "cuda0", "kind": "cuda", "status": "ok", "memory_free_mb": 11000, "memory_total_mb": 12282, "memory_kind": "vram"},
    {"id": "cpu", "kind": "cpu", "status": "ok", "memory_free_mb": 30000, "memory_kind": "system"},
]


def make_repo(tmp: Path):
    tmp.mkdir(parents=True, exist_ok=True)

    def weights(alias, cfg=None, size=1024):
        d = tmp / f"quantized_weights_{alias}"
        d.mkdir()
        (d / "w.bin").write_bytes(b"\0" * size)
        if cfg is not None:
            (d / "config.json").write_text(json.dumps(cfg))
        return d
    weights("gemma4-e4b", {"model_type": "gemma4-e4b", "name": "Gemma 4 E4B"}, 2 * 2**20)
    weights("whisper-base", {"model_type": "whisper", "task": "speech-to-text"})
    weights("kokoro-82m", {"model_type": "kokoro", "task": "text-to-speech"})
    q = weights("qwen", {"model_type": "qwen", "num_hidden_layers": 48})
    os.symlink(q, tmp / "quantized_weights_qwen3.6-27b")  # alias che punta agli stessi pesi
    weights("gemma3")  # nascosto
    (tmp / "runtime" / "cpp" / "build").mkdir(parents=True)
    (tmp / "runtime" / "cpp" / "build" / "alveare_runtime").write_text("")
    (tmp / "kernels" / "gpu").mkdir(parents=True)
    (tmp / "kernels" / "gpu" / "gemv.spv").write_text("")
    gg = tmp / "gguf"
    gg.mkdir()
    with open(gg / "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", "wb") as f:
        f.truncate(22 * 2**30)  # sparso
    (gg / "mmproj-x.gguf").write_text("")
    (tmp / "llama-server").write_text("")
    return Catalog(tmp, gguf_dirs=[gg], supported=[{"id": "whisper-base", "arch": "whisper"},
                                                    {"id": "audio8-0.6b", "arch": "audio8"}],
                   llama_binaries={"cuda": str(tmp / "llama-server")})


def _pl(cat, mid):
    return {p.device: p for p in cat.placements(cat.get(mid), DEVS)}


def test_catalog_discovery(tmp_path):
    cat = make_repo(tmp_path)
    ms = {m.id: m for m in cat.models()}
    assert set(ms) == {"gemma4-e4b", "whisper-base", "kokoro-82m", "qwen", "qwen3.6-35b-a3b-ud-q4-k-xl"}
    assert ms["gemma4-e4b"].engine == "alveare" and ms["gemma4-e4b"].size_mb == 2.0
    assert ms["whisper-base"].engine == "whisper" and ms["kokoro-82m"].task == "text-to-speech"
    assert ms["qwen3.6-35b-a3b-ud-q4-k-xl"].engine == "llama.cpp" and ms["qwen3.6-35b-a3b-ud-q4-k-xl"].size_mb == 22528
    inst = {r["id"]: r for r in cat.installable()}
    assert inst["whisper-base"]["installed"] and not inst["audio8-0.6b"]["installed"]
    assert inst["audio8-0.6b"]["device_kinds"] == ["npu", "cpu"]


def test_catalog_split_gguf_subdirs_and_duplicates(tmp_path):
    cat = make_repo(tmp_path)
    q4 = tmp_path / "gguf" / "Qwen4-35B-A3B"
    q4.mkdir()
    for i, gb in ((1, 0), (2, 28), (3, 5)):
        with open(q4 / f"Qwen4-35B-A3B-Q4_K_M-0000{i}-of-00003.gguf", "wb") as f:
            f.truncate(gb * 2**30)
    (q4 / "mtp-Qwen4-35B-A3B-Q8_0.gguf").write_text("")
    (q4 / "mmproj-Qwen4-35B-A3B-Q8_0.gguf").write_text("")
    nas = tmp_path / "nas"
    nas.mkdir()
    with open(nas / "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", "wb") as f:  # stessa copia anche sul NAS
        f.truncate(22 * 2**30)
    cat.gguf_dirs.append(nas)
    gg = [m for m in cat.models() if m.engine == "llama.cpp"]
    assert sorted(m.id for m in gg) == ["qwen3.6-35b-a3b-ud-q4-k-xl", "qwen4-35b-a3b-q4-k-m"]
    q = cat.get("qwen4-35b-a3b-q4-k-m")
    assert q.size_mb == 33 * 1024 and q.extra == {"parts": 3} and q.path.endswith("-00001-of-00003.gguf")
    assert "gguf" in cat.get("qwen3.6-35b-a3b-ud-q4-k-xl").path.split("/")[-2]  # vince la prima cartella
    assert _pl(cat, "qwen4-35b-a3b-q4-k-m")["cuda0"].possible
    (q4 / "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf").unlink()  # download a metà
    p = _pl(cat, "qwen4-35b-a3b-q4-k-m")["cuda0"]
    assert not p.possible and "incompleto" in p.reasons[0]


def test_alveare_npu_requires_kernels(tmp_path):
    cat = make_repo(tmp_path)
    p = _pl(cat, "gemma4-e4b")
    assert not p["npu0"].possible and "build-kernels gemma4-e4b" in p["npu0"].reasons[0]
    assert p["igpu0"].possible and p["igpu0"].default and p["cpu"].possible and not p["cuda0"].possible
    m = tmp_path / "kernels" / "build" / "gemma4-e4b"
    m.mkdir(parents=True)
    (m / "manifest.json").write_text("{}")
    p = _pl(cat, "gemma4-e4b")
    assert p["npu0"].possible and p["npu0"].default and not p["igpu0"].default
    assert p["npu0"].memory_free_mb == 30000  # la NPU usa la RAM di sistema


def test_engine_device_rules(tmp_path):
    cat = make_repo(tmp_path)
    k = _pl(cat, "kokoro-82m")
    assert [d for d, p in k.items() if p.possible] == ["cuda0", "cpu"] and k["cpu"].default
    assert "non gira su npu" in k["npu0"].reasons[0]
    w = _pl(cat, "whisper-base")
    assert not w["npu0"].possible and w["cpu"].default  # niente kernel whisper NPU in questo repo finto


def test_llamacpp_counts_ram_for_offloaded_weights(tmp_path):
    cat = make_repo(tmp_path)
    p = _pl(cat, "qwen3.6-35b-a3b-ud-q4-k-xl")
    assert p["cuda0"].possible and p["cuda0"].default
    assert p["cuda0"].memory_free_mb == 30000 and 12000 < p["cuda0"].memory_needed_mb < 14000  # 22 GB - ~11 GB VRAM + 2
    assert not p["cpu"].possible and not p["npu0"].possible
    # la build dell'operaio è CUDA: sull'iGPU serve un llama-server Vulkan configurato
    assert not p["igpu0"].possible and "catalog.llama_binaries.igpu" in p["igpu0"].reasons[0]


def test_insufficient_memory_and_broken_device(tmp_path):
    cat = make_repo(tmp_path)
    devs = [dict(d) for d in DEVS]
    devs[3]["memory_free_mb"] = 500
    devs[2]["status"], devs[2]["status_detail"] = "unavailable", "vfio-pci"
    p = {x.device: x for x in cat.placements(cat.get("gemma4-e4b"), devs)}
    assert not p["cpu"].possible and "memoria insufficiente" in p["cpu"].reasons[0]
    k = {x.device: x for x in cat.placements(cat.get("kokoro-82m"), devs)}
    assert not k["cuda0"].possible and "vfio-pci" in k["cuda0"].reasons[0]


def test_legacy_gpu_meant_different_things():
    assert legacy_device_kind("alveare", "gpu") == "igpu"
    assert legacy_device_kind("whisper", "gpu") == "igpu"
    assert legacy_device_kind("kokoro", "gpu") == "cuda"
    assert legacy_device_kind("alveare", "npu") == "npu" and legacy_device_kind("alveare", "vulkan") == "igpu"


def test_legacy_start_plan_from_catalog(tmp_path):
    """Le API vecchie: niente regole sul nome del modello, solo quelle del catalogo (fase 1d)."""
    cat = make_repo(tmp_path)
    # Qwen senza kernel NPU: si ripiega sulla iGPU spiegando il motivo (comportamento storico)
    plan = cat.plan_legacy_start("qwen", "npu", DEVS)
    assert plan.device == "gpu" and plan.error is None and "kernel" in plan.notes[0]
    assert plan.layers == 48
    # con i kernel la NPU resta
    m = tmp_path / "kernels" / "build" / "qwen"
    m.mkdir(parents=True)
    (m / "manifest.json").write_text("{}")
    plan = cat.plan_legacy_start("qwen", "npu", DEVS)
    assert plan.device == "npu" and not plan.notes
    # memoria insufficiente: avvio rifiutato con un motivo leggibile
    devs = [dict(d) for d in DEVS]
    devs[1]["memory_free_mb"] = 100
    plan = cat.plan_legacy_start("gemma4-e4b", "gpu", devs)
    assert plan.error and "memoria insufficiente" in plan.error and plan.device == "gpu"
    # modello sconosciuto al catalogo: si passa così com'è, senza verifiche
    plan = cat.plan_legacy_start("modello-da-scaricare", "NPU", DEVS)
    assert plan.device == "npu" and plan.error is None and plan.layers is None


# --------------------------------------------------------------------------- API

def test_v1_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("ALVEARE_PRELOAD_STT", "0")
    from fastapi.testclient import TestClient
    import runtime.py.control_server as cs
    from runtime.py.server import context
    probe, _, _ = make_machine(tmp_path / "hw")
    cat = make_repo(tmp_path / "repo")
    monkeypatch.setattr(context, "_catalog", cat)
    import runtime.py.devices as devmod
    monkeypatch.setattr(devmod, "_default", probe)
    c = TestClient(cs.app, client=("127.0.0.1", 1))
    assert [d["id"] for d in c.get("/api/v1/devices").json()] == ["npu0", "igpu0", "cuda0", "cpu"]
    assert {m["id"] for m in c.get("/api/v1/models").json()} >= {"gemma4-e4b", "kokoro-82m"}
    r = c.get("/api/v1/models/kokoro-82m/placements").json()
    assert r["engine"] == "kokoro" and [p["device"] for p in r["placements"] if p["possible"]] == ["cuda0", "cpu"]
    assert c.get("/api/v1/models/nope").status_code == 404
    assert c.get("/api/v1/catalog").status_code == 200 and "alveare" in c.get("/api/v1/engines").json()
    assert c.get("/api/version").json()["api_v1"] is True


def test_models_are_cached_and_refreshed_in_background(tmp_path, monkeypatch):
    """Con i pesi sul NAS la scansione è lenta: entro il TTL non si ripete, poi si rifà senza far aspettare."""
    import threading
    cat = make_repo(tmp_path)
    cat.models_ttl_s = 60
    real, calls, go = cat._scan, [], threading.Event()

    def scan():
        calls.append(1)
        if len(calls) == 3:
            assert go.wait(5)
        return real()
    monkeypatch.setattr(cat, "_scan", scan)
    first = cat.models()
    assert cat.models() == first and len(calls) == 1
    cat.invalidate()  # dopo un'installazione: subito aggiornato
    cat.models()
    assert len(calls) == 2
    cat._models = (cat._models[0] - 3600, *cat._models[1:])  # elenco scaduto
    assert cat.models() == first  # risponde col vecchio mentre la scansione (bloccata) gira altrove
    go.set()
    for t in threading.enumerate():
        if t.name == "catalog-scan":
            t.join(5)
    assert len(calls) == 3 and not cat._refreshing


@pytest.mark.parametrize("module,name", [("routes_models", "get_models"), ("routes_models", "get_kernels_status"),
                                         ("routes_legacy", "openai_get_models")])
def test_disk_scanning_routes_do_not_block_the_loop(module, name):
    import asyncio
    import importlib
    fn = getattr(importlib.import_module(f"runtime.py.server.{module}"), name)
    assert not asyncio.iscoroutinefunction(fn)


def test_tts_models_describe_their_voices(tmp_path):
    by_id = {m.id: m for m in make_repo(tmp_path).models()}
    tts = by_id["kokoro-82m"].extra
    assert tts["voices"][0] == {"id": "if_sara", "name": "Sara", "language": "it"} and tts["cloning"] is False
    assert "voices" not in by_id["gemma4-e4b"].extra

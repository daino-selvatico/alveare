"""Rilevamento dei dispositivi di calcolo con misure reali (docs/ROADMAP_1.0.md §4.1).

Ogni dispositivo ha un id stabile e preciso al posto del vecchio "gpu" ambiguo:
    npu0  NPU AMD XDNA (driver amdxdna, /dev/accel)
    igpu0 GPU integrata AMD (amdgpu, Vulkan)
    cuda0 GPU NVIDIA (driver nvidia, CUDA), anche eGPU su Thunderbolt/OCuLink
    cpu   CPU e RAM di sistema

Si identificano dal vendor PCI e dal driver, non dalla posizione (`card0`/`card1` cambiano tra un avvio e l'altro).
Niente valori inventati: se una grandezza non è misurabile vale None, e `measured` dice come è stata ottenuta.
I percorsi di sistema e l'esecuzione dei comandi sono iniettabili per i test.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

VENDOR_AMD, VENDOR_NVIDIA = "0x1002", "0x10de"


@dataclass
class Device:
    id: str
    kind: str  # npu | igpu | cuda | cpu
    name: str
    status: str = "ok"  # ok | missing | driver_error | unavailable
    status_detail: str = ""
    backends: List[str] = field(default_factory=list)
    memory_total_mb: Optional[float] = None
    memory_used_mb: Optional[float] = None
    memory_free_mb: Optional[float] = None
    memory_kind: str = ""  # vram | gtt+vram | system
    utilization_percent: Optional[float] = None
    measured: Dict[str, str] = field(default_factory=dict)  # grandezza -> come è misurata
    extra: Dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> Dict:
        return asdict(self)


def _run(cmd: List[str], timeout: float = 3.0) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _read(p: Path) -> Optional[str]:
    try:
        return p.read_text().strip()
    except OSError:
        return None


def _num(p: Path) -> Optional[float]:
    v = _read(p)
    try:
        return float(v) if v is not None else None
    except ValueError:
        return None


class DeviceProbe:
    """Rileva i dispositivi. `snapshot()` è economico (sysfs, /proc, contatori in cache); i comandi esterni
    (lspci, nvidia-smi, xrt-smi) si eseguono al massimo ogni `slow_interval_s`."""

    def __init__(self, sysfs: str = "/sys", procfs: str = "/proc", devfs: str = "/dev",
                 run: Callable[..., subprocess.CompletedProcess] = _run, slow_interval_s: float = 5.0):
        self.sys, self.proc, self.dev = Path(sysfs), Path(procfs), Path(devfs)
        self.run = run
        self.slow_interval_s = slow_interval_s
        self._lock = threading.Lock()
        self._pci_names: Dict[str, str] = {}
        self._cpu_prev: Optional[tuple] = None
        self._npu_prev: Optional[tuple] = None  # (t, completions)
        self._npu_busy_ema: Optional[float] = None
        self._slow_cache: Dict[str, tuple] = {}  # chiave -> (t, valore)

    # ------------------------------------------------------------------ utilità
    def _cached(self, key: str, fn: Callable[[], object]):
        now = time.monotonic()
        hit = self._slow_cache.get(key)
        if hit and now - hit[0] < self.slow_interval_s:
            return hit[1]
        val = fn()
        self._slow_cache[key] = (now, val)
        return val

    def _pci_name(self, slot: str) -> str:
        if slot not in self._pci_names:
            name = ""
            try:
                r = self.run(["lspci", "-mm", "-s", slot])
                f = re.findall(r'"([^"]*)"', r.stdout)
                if len(f) >= 3:
                    name = f[2]
            except (OSError, subprocess.SubprocessError):
                pass
            self._pci_names[slot] = name
        return self._pci_names[slot]

    def _pci_devices(self, vendor: str) -> List[Path]:
        base = self.sys / "bus" / "pci" / "devices"
        out = []
        for d in sorted(base.glob("*")) if base.exists() else []:
            cls = _read(d / "class") or ""
            if _read(d / "vendor") == vendor and cls.startswith(("0x0300", "0x0302", "0x0380")):
                out.append(d)
        return out

    def _link(self, pci: Path) -> Dict[str, object]:
        info = {"pcie_speed": _read(pci / "current_link_speed"), "pcie_width": _read(pci / "current_link_width")}
        # dietro un bridge Thunderbolt? si risale la catena dei bridge PCI
        try:
            chain = Path(os.path.realpath(pci)).parts
            tb = any(_read(self.sys / "bus" / "pci" / "devices" / p / "vendor") == "0x8086" and
                     "thunderbolt" in (self._pci_name(p) or "").lower() for p in chain if re.match(r"^[0-9a-f]{4}:", p))
            info["connection"] = "thunderbolt" if tb else "pcie"
        except OSError:
            pass
        return info

    # ------------------------------------------------------------------ CPU e RAM
    def cpu(self) -> Device:
        name = ""
        cores = 0
        flags = ""
        for line in (_read(self.proc / "cpuinfo") or "").splitlines():
            if line.startswith("model name") and not name:
                name = line.split(":", 1)[1].strip()
            elif line.startswith("processor"):
                cores += 1
            elif line.startswith("flags") and not flags:
                flags = line
        mem = self.meminfo()
        util = None
        stat = (_read(self.proc / "stat") or "").splitlines()
        if stat and stat[0].startswith("cpu "):
            parts = [float(x) for x in stat[0].split()[1:]]
            total, idle = sum(parts), parts[3] + (parts[4] if len(parts) > 4 else 0)
            with self._lock:
                if self._cpu_prev:
                    dt, di = total - self._cpu_prev[0], idle - self._cpu_prev[1]
                    util = round(max(0.0, min(100.0, (1 - di / dt) * 100)), 1) if dt > 0 else None
                self._cpu_prev = (total, idle)
        backends = ["alveare-cpu", "whisper", "kokoro", "audio8"]
        if "avx512f" in flags:
            backends.insert(0, "avx512")
        return Device("cpu", "cpu", name or "CPU", backends=backends,
                      memory_total_mb=mem.get("total_mb"), memory_free_mb=mem.get("available_mb"),
                      memory_used_mb=(mem["total_mb"] - mem["available_mb"]) if mem else None, memory_kind="system",
                      utilization_percent=util,
                      measured={"utilization_percent": "/proc/stat (delta tra due letture)",
                                "memory": "/proc/meminfo MemAvailable"},
                      extra={"threads": cores, "swap_used_mb": mem.get("swap_used_mb"),
                             "memory_pressure_avg10": self.memory_pressure()})

    def meminfo(self) -> Dict[str, float]:
        vals = {}
        for line in (_read(self.proc / "meminfo") or "").splitlines():
            k, _, v = line.partition(":")
            if v.strip().endswith("kB"):
                vals[k] = float(v.split()[0]) / 1024
        if "MemTotal" not in vals:
            return {}
        return {"total_mb": round(vals["MemTotal"]), "available_mb": round(vals.get("MemAvailable", 0)),
                "swap_used_mb": round(vals.get("SwapTotal", 0) - vals.get("SwapFree", 0))}

    def memory_pressure(self) -> Optional[float]:
        for line in (_read(self.proc / "pressure" / "memory") or "").splitlines():
            if line.startswith("some") and "avg10=" in line:
                try:
                    return float(line.split("avg10=")[1].split()[0])
                except ValueError:
                    return None
        return None

    # ------------------------------------------------------------------ iGPU AMD
    def igpus(self) -> List[Device]:
        out = []
        for i, pci in enumerate(d for d in self._pci_devices(VENDOR_AMD)):
            vram_t, vram_u = _num(pci / "mem_info_vram_total"), _num(pci / "mem_info_vram_used")
            gtt_t, gtt_u = _num(pci / "mem_info_gtt_total"), _num(pci / "mem_info_gtt_used")
            busy = _num(pci / "gpu_busy_percent")
            total = ((vram_t or 0) + (gtt_t or 0)) / 2**20 or None
            used = ((vram_u or 0) + (gtt_u or 0)) / 2**20 if (vram_u is not None or gtt_u is not None) else None
            driver = os.path.basename(os.path.realpath(pci / "driver")) if (pci / "driver").exists() else ""
            ok = driver == "amdgpu"
            out.append(Device(
                f"igpu{i}", "igpu", self._pci_name(pci.name) or "GPU AMD",
                status="ok" if ok else "driver_error", status_detail="" if ok else f"driver '{driver or 'nessuno'}'",
                backends=["vulkan", "alveare-vulkan", "llama.cpp-vulkan"] if ok else [],
                memory_total_mb=round(total) if total else None, memory_used_mb=round(used) if used is not None else None,
                memory_free_mb=round(total - used) if (total and used is not None) else None, memory_kind="gtt+vram",
                utilization_percent=busy,
                measured={"utilization_percent": "sysfs gpu_busy_percent", "memory": "sysfs mem_info_{vram,gtt}"},
                extra={"pci": pci.name, "vram_dedicated_mb": round(vram_t / 2**20) if vram_t else None}))
        return out

    # ------------------------------------------------------------------ NVIDIA
    def cudas(self) -> List[Device]:
        pcis = self._pci_devices(VENDOR_NVIDIA)
        if not pcis:
            return []
        smi = self._cached("nvidia-smi", self._nvidia_smi)
        out = []
        for i, pci in enumerate(pcis):
            driver = os.path.basename(os.path.realpath(pci / "driver")) if (pci / "driver").exists() else ""
            d = Device(f"cuda{i}", "cuda", self._pci_name(pci.name) or "GPU NVIDIA", memory_kind="vram",
                       extra={"pci": pci.name, **self._link(pci)})
            if driver != "nvidia":
                d.status = "unavailable"
                d.status_detail = (f"la scheda usa il driver '{driver}' (passthrough a una VM?)" if driver
                                   else "nessun driver caricato")
            elif smi.get("error"):
                d.status, d.status_detail = "driver_error", smi["error"]
                d.backends = ["cuda"]  # il runtime CUDA può funzionare anche se nvidia-smi no (compat lib)
            else:
                row = smi["gpus"][i] if i < len(smi["gpus"]) else {}
                d.backends = ["cuda", "llama.cpp-cuda", "torch-cuda"]
                d.memory_total_mb, d.memory_used_mb = row.get("memory.total"), row.get("memory.used")
                if d.memory_total_mb is not None and d.memory_used_mb is not None:
                    d.memory_free_mb = d.memory_total_mb - d.memory_used_mb
                d.utilization_percent = row.get("utilization.gpu")
                d.extra.update({k: row.get(k) for k in ("driver_version", "temperature.gpu", "power.draw")})
                d.measured = {"utilization_percent": "nvidia-smi (cache 5 s)", "memory": "nvidia-smi"}
            out.append(d)
        return out

    def _nvidia_smi(self) -> Dict:
        q = "memory.total,memory.used,utilization.gpu,driver_version,temperature.gpu,power.draw"
        try:
            r = self.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"])
        except FileNotFoundError:
            return {"error": "nvidia-smi non installato", "gpus": []}
        except (OSError, subprocess.SubprocessError) as e:
            return {"error": f"nvidia-smi non risponde: {e}", "gpus": []}
        text = (r.stdout + r.stderr).strip()
        if r.returncode != 0:
            if "mismatch" in text.lower():
                return {"error": "driver aggiornato ma modulo del kernel vecchio: riavvia per caricarlo "
                                 f"({text.splitlines()[-1] if text else 'version mismatch'})", "gpus": []}
            return {"error": text.splitlines()[0] if text else f"nvidia-smi rc={r.returncode}", "gpus": []}
        gpus = []
        keys = q.split(",")
        for line in r.stdout.strip().splitlines():
            vals = [v.strip() for v in line.split(",")]
            row = {}
            for k, v in zip(keys, vals):
                try:
                    row[k] = float(v)
                except ValueError:
                    row[k] = v
            gpus.append(row)
        return {"gpus": gpus}

    # ------------------------------------------------------------------ NPU
    def npus(self) -> List[Device]:
        accel = sorted(self.dev.glob("accel/accel*")) if (self.dev / "accel").exists() else []
        out = []
        for i, node in enumerate(accel):
            sys_dev = self.sys / "class" / "accel" / node.name / "device"
            driver = os.path.basename(os.path.realpath(sys_dev / "driver")) if (sys_dev / "driver").exists() else ""
            pci = os.path.basename(os.path.realpath(sys_dev)) if sys_dev.exists() else ""
            d = Device(f"npu{i}", "npu", self._pci_name(pci) if pci else "NPU", memory_kind="system",
                       extra={"pci": pci, "device_node": str(node)})
            if driver != "amdxdna":
                d.status, d.status_detail = "driver_error", f"driver '{driver or 'nessuno'}' invece di amdxdna"
                out.append(d)
                continue
            d.backends = ["xrt", "alveare-npu", "whisper-npu", "audio8-npu"]
            info = self._cached(f"xrt-{i}", self._xrt_partitions)
            if info.get("error"):
                d.status_detail = info["error"]
                d.measured = {"utilization_percent": "non disponibile: xrt-smi non risponde"}
            else:
                d.extra.update({"columns": info.get("columns"), "active_contexts": info.get("active_contexts")})
                d.utilization_percent = self._npu_busy(info.get("completions"))
                d.measured = {"utilization_percent": "frazione del tempo con comandi completati (xrt-smi, media "
                                                     "mobile): indica attività, non occupazione dei core"}
            out.append(d)
        return out

    def _xrt_partitions(self) -> Dict:
        try:
            r = self.run(["xrt-smi", "examine", "-r", "aie-partitions", "-f", "JSON", "-o", "/dev/stdout"], timeout=4)
            data = json.loads(r.stdout[r.stdout.index("{"):]) if "{" in r.stdout else {}
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            return {"error": f"xrt-smi: {e}"}
        parts = ((data.get("devices") or [{}])[0].get("aie_partitions") or {}).get("partitions") or []
        if not parts:
            return {"columns": None, "active_contexts": 0, "completions": 0}
        ctxs = parts[0].get("hw_contexts", [])
        return {"columns": int(parts[0].get("num_cols", 0)) or None,
                "active_contexts": sum(1 for c in ctxs if c.get("status") == "Active"),
                "completions": sum(int(c.get("command_completions", 0)) for c in ctxs)}

    def _npu_busy(self, completions: Optional[int]) -> Optional[float]:
        if completions is None:
            return None
        now = time.monotonic()
        with self._lock:
            prev, self._npu_prev = self._npu_prev, (now, completions)
            if prev is None:
                return None
            busy = 100.0 if completions > prev[1] else 0.0
            self._npu_busy_ema = busy if self._npu_busy_ema is None else 0.6 * self._npu_busy_ema + 0.4 * busy
            return round(self._npu_busy_ema, 1)

    # ------------------------------------------------------------------ tutto
    def snapshot(self) -> List[Device]:
        return [*self.npus(), *self.igpus(), *self.cudas(), self.cpu()]


_default: Optional[DeviceProbe] = None


def default_probe() -> DeviceProbe:
    global _default
    if _default is None:
        _default = DeviceProbe()
    return _default

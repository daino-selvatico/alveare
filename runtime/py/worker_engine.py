"""Operaio locale: motore LLM esterno (llama.cpp CUDA su eGPU) gestito da alveare.

Alveare non riscrive i kernel CUDA: avvia e governa un `llama-server` con profili misurati
(vedi docs/worker.md e il benchmark in /mnt/ProgettiNas/llm-bench):

* un solo processo alla volta, richieste servite in **coda seriale** (sull'hardware misurato il
  parallelismo non aumenta il throughput: il prefill è già saturo con una richiesta);
* **profilo scelto per richiesta** in base ai token stimati: "fast" (ragionamento spento + MTP,
  ~70 tok/s fino a 64k) o "long" (fit automatico, fino a 256k);
* **cache dei prompt con budget in MiB** (`--cache-ram`), così i prefissi ripetuti (system prompt
  degli agenti) non si ripagano;
* **governo delle risorse**: controllo RAM prima dell'avvio, processo in uno scope systemd con
  CPUWeight/MemoryHigh e nice, scarico automatico dopo inattività per liberare VRAM e RAM.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx

CHARS_PER_TOKEN = 3.2  # stima prudente misurata su codice/italiano col tokenizer Qwen


class WorkerError(RuntimeError):
    """Errore azionabile da mostrare all'utente/al chiamante."""


@dataclass
class Profile:
    name: str
    ctx: int
    ncmoe: Optional[int] = None  # None = --fit automatico
    mtp: bool = True
    thinking: bool = False
    fit_target_mib: int = 512
    extra: List[str] = field(default_factory=list)


DEFAULT_PROFILES = {
    # Misurati il 2026-12-03 (Qwen3.6-35B-A3B UD-Q4_K_XL, 4070 Ti TB3 + ReBAR):
    # fast: decode ~74 tok/s a 32k, 68 a 64k; agente 3/3 in 62 s. ncmoe 28 + MTP va in OOM a 128k.
    "fast": Profile("fast", ctx=65536, ncmoe=28, mtp=True, thinking=False),
    # long: --fit + MTP regge 128k–256k (aghi 4/4), prefill ~395 tok/s a 128k.
    "long": Profile("long", ctx=262144, ncmoe=None, mtp=True, thinking=False),
}


@dataclass
class WorkerConfig:
    binary: str = str(Path.home() / "llm-bench/llama.cpp/build/bin/llama-server")
    model_path: str = str(Path.home() / "models/llm/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")
    model_alias: str = "operaio"
    host: str = "127.0.0.1"
    port: int = 8090
    default_profile: str = "fast"
    profiles: Dict[str, Profile] = field(default_factory=lambda: dict(DEFAULT_PROFILES))
    threads: int = 8
    threads_batch: int = 12
    ubatch: int = 2048
    kv_type: str = "q8_0"
    cache_ram_mib: int = 8192
    idle_unload_s: int = 900
    vram_gb: float = 11.0  # quanto del modello finisce in VRAM (approssimato)
    ram_margin_gb: float = 6.0  # RAM che deve restare libera per l'utente dopo il caricamento
    use_scope: bool = True
    cpu_weight: int = 50  # default systemd 100: il desktop vince sulla CPU
    memory_high_gb: Optional[float] = None
    nice: int = 5
    request_timeout_s: float = 3600.0
    startup_timeout_s: float = 600.0

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "WorkerConfig":
        d = dict(d or {})
        profiles = dict(DEFAULT_PROFILES)
        for name, p in (d.pop("profiles", None) or {}).items():
            base = asdict(profiles[name]) if name in profiles else {"name": name, "ctx": 32768}
            base.update(p)
            base["name"] = name
            profiles[name] = Profile(**base)
        known = {f for f in cls.__dataclass_fields__}
        cfg = cls(**{k: v for k, v in d.items() if k in known})
        cfg.profiles = profiles
        if cfg.default_profile not in cfg.profiles:
            raise WorkerError(f"profilo di default '{cfg.default_profile}' non definito")
        return cfg


# --------------------------------------------------------------------------- governo (funzioni pure)

def estimate_tokens(body: Dict[str, Any]) -> int:
    """Stima i token del prompt di una richiesta chat (messaggi + tool), senza tokenizer."""
    n = 0
    for m in body.get("messages") or []:
        c = m.get("content")
        if isinstance(c, str):
            n += len(c)
        elif isinstance(c, list):
            n += sum(len(p.get("text", "")) for p in c if isinstance(p, dict))
        for tc in m.get("tool_calls") or []:
            n += len(json.dumps(tc, ensure_ascii=False))
    if body.get("tools"):
        n += len(json.dumps(body["tools"], ensure_ascii=False))
    return int(n / CHARS_PER_TOKEN) + 16 * len(body.get("messages") or [])


def choose_profile(cfg: WorkerConfig, prompt_tokens: int, max_tokens: int, requested: Optional[str] = None,
                   current: Optional[str] = None) -> Profile:
    """Sceglie il profilo: quello richiesto se basta, altrimenti il più piccolo che contiene la richiesta.

    Se il profilo già caricato basta, lo si tiene (evita riavvii, che costano 10–60 s).
    """
    need = prompt_tokens + max_tokens + 512
    if requested:
        if requested not in cfg.profiles:
            raise WorkerError(f"profilo sconosciuto '{requested}' (disponibili: {', '.join(cfg.profiles)})")
        p = cfg.profiles[requested]
        if p.ctx < need:
            raise WorkerError(f"il profilo '{requested}' ha {p.ctx} token di contesto, la richiesta ne stima {need}")
        return p
    if current and current in cfg.profiles and cfg.profiles[current].ctx >= need:
        return cfg.profiles[current]
    default = cfg.profiles[cfg.default_profile]
    if default.ctx >= need:
        return default
    fitting = sorted((p for p in cfg.profiles.values() if p.ctx >= need), key=lambda p: p.ctx)
    if not fitting:
        biggest = max(p.ctx for p in cfg.profiles.values())
        raise WorkerError(f"richiesta troppo grande: ~{need} token stimati, il profilo più ampio ne regge {biggest}")
    return fitting[0]


def ram_required_gb(cfg: WorkerConfig) -> float:
    """RAM di sistema che il modello occuperà (pesi fuori VRAM + buffer), in GB."""
    size_gb = Path(cfg.model_path).stat().st_size / 1e9
    return max(size_gb - cfg.vram_gb, 0.0) + 2.0


def check_ram(cfg: WorkerConfig, available_gb: float) -> None:
    need = ram_required_gb(cfg)
    if available_gb < need + cfg.ram_margin_gb:
        raise WorkerError(
            f"RAM insufficiente per l'operaio: servono ~{need:.1f} GB + {cfg.ram_margin_gb:.0f} GB di margine per il "
            f"desktop, disponibili {available_gb:.1f} GB. Chiudi qualche applicazione o ferma altri slot di alveare.")


def build_command(cfg: WorkerConfig, profile: Profile, scope_available: bool = True) -> List[str]:
    cmd = [cfg.binary, "-m", cfg.model_path, "--alias", cfg.model_alias,
           "--host", cfg.host, "--port", str(cfg.port),
           "-c", str(profile.ctx), "-np", "1",
           "-fa", "on", "-ctk", cfg.kv_type, "-ctv", cfg.kv_type,
           "-b", "2048", "-ub", str(cfg.ubatch), "-t", str(cfg.threads), "-tb", str(cfg.threads_batch),
           "-lm", "none", "--jinja", "--metrics", "--no-webui",
           "--cache-ram", str(cfg.cache_ram_mib)]
    if profile.ncmoe is None:
        cmd += ["--fit", "on", "--fit-target", str(profile.fit_target_mib)]
    else:
        cmd += ["--fit", "off", "-ngl", "99", "-ncmoe", str(profile.ncmoe)]
    if profile.mtp:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    cmd += ["--reasoning", "on" if profile.thinking else "off"]
    cmd += list(profile.extra)
    prefix: List[str] = []
    if cfg.use_scope and scope_available:
        prefix = ["systemd-run", "--user", "--scope", "--quiet", "--collect",
                  f"--unit=alveare-operaio-{profile.name}-{int(time.time())}", "-p", f"CPUWeight={cfg.cpu_weight}"]
        if cfg.memory_high_gb:
            prefix += ["-p", f"MemoryHigh={cfg.memory_high_gb}G"]
    if cfg.nice:
        prefix += ["nice", "-n", str(cfg.nice)]
    return prefix + cmd


def read_mem_available_gb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 0.0


def read_memory_pressure() -> Optional[float]:
    """avg10 di 'some' in /proc/pressure/memory (percentuale di tempo in stallo), se disponibile."""
    try:
        with open("/proc/pressure/memory") as f:
            for line in f:
                if line.startswith("some"):
                    return float(line.split("avg10=")[1].split()[0])
    except (OSError, IndexError, ValueError):
        pass
    return None


# --------------------------------------------------------------------------- motore

class WorkerEngine:
    def __init__(self, cfg: WorkerConfig, log: Callable[[str], None] = print,
                 mem_available: Callable[[], float] = read_mem_available_gb):
        self.cfg = cfg
        self.log = log
        self.mem_available = mem_available
        self.process: Optional[subprocess.Popen] = None
        self.profile: Optional[Profile] = None
        self.status = "stopped"  # stopped | starting | running | error
        self.last_error = ""
        self.last_used = 0.0
        self.started_at = 0.0
        self.requests_served = 0
        self.last_timings: Dict[str, Any] = {}
        self.serial = threading.Lock()  # coda seriale delle richieste
        self._lifecycle = threading.Lock()  # avvio/arresto
        self._stop_idle = threading.Event()
        self._idle_thread = threading.Thread(target=self._idle_watcher, daemon=True)
        self._idle_thread.start()

    # -- ciclo di vita ----------------------------------------------------------------
    @property
    def base_url(self) -> str:
        return f"http://{self.cfg.host}:{self.cfg.port}"

    def is_alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def ensure(self, profile: Profile) -> None:
        """Garantisce che il server giri col profilo dato (riavviandolo se serve)."""
        with self._lifecycle:
            if self.is_alive() and self.profile and self.profile.name == profile.name and self.status == "running":
                return
            self._stop_locked()
            self._start_locked(profile)

    def _start_locked(self, profile: Profile) -> None:
        if not Path(self.cfg.binary).exists():
            raise self._fail(f"binario llama-server non trovato: {self.cfg.binary}")
        if not Path(self.cfg.model_path).exists():
            raise self._fail(f"modello non trovato: {self.cfg.model_path}")
        try:
            check_ram(self.cfg, self.mem_available())
        except WorkerError as e:
            raise self._fail(str(e))
        cmd = build_command(self.cfg, profile, scope_available=shutil.which("systemd-run") is not None)
        self.log(f"[Operaio] avvio profilo '{profile.name}' (ctx {profile.ctx}): {' '.join(cmd)}")
        self.status, self.profile, self.last_error = "starting", profile, ""
        log_path = Path(os.environ.get("ALVEARE_WORKER_LOG", Path.home() / ".cache/alveare/operaio.log"))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(log_path, "a")
        self.process = subprocess.Popen(cmd, stdout=self._log_file, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < self.cfg.startup_timeout_s:
            if self.process.poll() is not None:
                tail = _tail(log_path, 15)
                raise self._fail(f"llama-server terminato in avvio (rc={self.process.returncode}). Ultime righe:\n{tail}")
            try:
                r = httpx.get(f"{self.base_url}/health", timeout=3)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    self.status, self.started_at, self.last_used = "running", time.time(), time.time()
                    self.log(f"[Operaio] pronto in {time.time() - t0:.1f}s (profilo {profile.name})")
                    return
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(1)
        self._stop_locked()
        raise self._fail(f"timeout di avvio ({self.cfg.startup_timeout_s:.0f}s)")

    def _fail(self, msg: str) -> WorkerError:
        self.status, self.last_error = "error", msg
        self.log(f"[Operaio] ERRORE: {msg}")
        return WorkerError(msg)

    def stop(self) -> None:
        with self._lifecycle:
            self._stop_locked()

    def _stop_locked(self) -> None:
        p = self.process
        if p is not None and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self.log("[Operaio] arrestato")
        self.process = None
        if self.status != "error":
            self.status = "stopped"
        self.profile = None if self.status == "stopped" else self.profile

    def shutdown(self) -> None:
        self._stop_idle.set()
        self.stop()

    def _idle_watcher(self) -> None:
        while not self._stop_idle.wait(30):
            if (self.cfg.idle_unload_s > 0 and self.is_alive() and self.status == "running"
                    and not self.serial.locked() and time.time() - self.last_used > self.cfg.idle_unload_s):
                self.log(f"[Operaio] inattivo da {self.cfg.idle_unload_s}s: scarico per liberare VRAM e RAM")
                self.stop()

    # -- richieste --------------------------------------------------------------------
    def prepare(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Sceglie il profilo, avvia il server se serve, e normalizza il body. Da chiamare con `serial` preso."""
        body = dict(body)
        requested = body.pop("alveare_profile", None)
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
        cur = self.profile.name if (self.is_alive() and self.profile) else None
        profile = choose_profile(self.cfg, estimate_tokens(body), max_tokens, requested, cur)
        self.ensure(profile)
        body["model"] = self.cfg.model_alias
        body.setdefault("cache_prompt", True)
        return body

    def chat(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Chat completion non in streaming, servita in coda seriale."""
        with self.serial:
            b = self.prepare(body)
            b["stream"] = False
            r = httpx.post(f"{self.base_url}/v1/chat/completions", json=b, timeout=self.cfg.request_timeout_s)
            self.last_used = time.time()
            self.requests_served += 1
            try:
                data = r.json()
            except ValueError:
                raise WorkerError(f"risposta non JSON da llama-server (HTTP {r.status_code})")
            if r.status_code != 200:
                raise WorkerError(f"llama-server HTTP {r.status_code}: {json.dumps(data)[:500]}")
            self.last_timings = data.get("timings", {})
            return data

    def status_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status if (self.is_alive() or self.status in ("error", "starting")) else "stopped",
            "profile": self.profile.name if self.profile else None,
            "profiles": {k: asdict(v) for k, v in self.cfg.profiles.items()},
            "model": Path(self.cfg.model_path).name,
            "endpoint": self.base_url,
            "busy": self.serial.locked(),
            "requests_served": self.requests_served,
            "idle_s": round(time.time() - self.last_used, 1) if self.last_used else None,
            "idle_unload_s": self.cfg.idle_unload_s,
            "last_timings": self.last_timings,
            "last_error": self.last_error,
            "ram_available_gb": round(self.mem_available(), 1),
            "memory_pressure_avg10": read_memory_pressure(),
        }


def _tail(path: Path, n: int) -> str:
    try:
        return "\n".join(path.read_text(errors="ignore").splitlines()[-n:])
    except OSError:
        return ""

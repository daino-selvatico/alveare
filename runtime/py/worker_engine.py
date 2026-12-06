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
  CPUWeight/MemoryHigh e nice, scarico automatico dopo inattività per liberare VRAM e RAM;
* **più modelli**: `WorkerConfig.for_model()` applica le impostazioni del modello scelto (profili misurati in
  `models`/`MODEL_PRESETS`, altrimenti un profilo prudente con `--fit`), GGUF divisi in più parti e
  sidecar MTP (`-md`) compresi.
"""
from __future__ import annotations

import json
import os
import re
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

# Modello senza misure: contesto moderato, `--fit` sceglie da solo quanti esperti tenere in VRAM, niente MTP
# finché non si sa se il modello ha le teste MTP (o un sidecar) e se convengono.
GENERIC_PROFILES = {
    "auto": Profile("auto", ctx=32768, ncmoe=None, mtp=False, thinking=False),
}

# Impostazioni per nome del file GGUF (prima parte se diviso). Le voci in `worker.models` della configurazione
# le sovrascrivono. Campi: profiles, default_profile, vram_gb, ram_gb, load_mode, mtp_model, extra.
MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf": {"default_profile": "fast",
                                          "profiles": {k: asdict(v) for k, v in DEFAULT_PROFILES.items()}},
    # Qwen4-35B-A3B Q4_K_M di ggml-org (3 parti + sidecar mtp-*-Q8_0), misurato il 2026-12-06 sulla 4070 Ti
    # caricando dal NAS: --fit + MTP, decode 51–65 tok/s a 32k e 43–57 a 128k, prefill 407 tok/s a 18k e
    # 331 a 84k (ago trovato), avvio ~6 min da SMB, RSS ~27 GB. La tabella PLE da 20B va tenuta in RAM
    # (--lazy-mode off): letta dal disco a richiesta, dal NAS il decode crolla a 0,4–0,7 tok/s.
    "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf": {
        "default_profile": "fast", "ram_gb": 28.0, "extra": ["--lazy-mode", "off"],
        "profiles": {"fast": {"ctx": 32768, "ncmoe": None, "mtp": True, "thinking": False},
                     "long": {"ctx": 131072, "ncmoe": None, "mtp": True, "thinking": False}}},
}

_SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def model_parts(path: str) -> List[Path]:
    """Tutti i file di un GGUF diviso (`x-00001-of-00003.gguf` → 3 file); il file stesso se non è diviso."""
    p = Path(path)
    m = _SPLIT_RE.search(p.name)
    if not m:
        return [p]
    n = int(m.group(2))
    stem = p.name[:m.start()]
    return [p.with_name(f"{stem}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


def model_size_gb(path: str) -> float:
    return sum(f.stat().st_size for f in model_parts(path) if f.exists()) / 1e9


def find_sidecars(path: str) -> Dict[str, str]:
    """Sidecar nella stessa cartella del modello: `mtp-*.gguf` (teste MTP) e `mmproj-*.gguf` (visione).

    Si considerano solo se la cartella contiene un solo modello, così non si abbina il sidecar sbagliato.
    Con più quantizzazioni dello stesso sidecar si preferisce Q8_0."""
    d = Path(path).parent
    if not d.is_dir():
        return {}
    files = sorted(d.glob("*.gguf"))
    mains = {_SPLIT_RE.sub(".gguf", f.name) for f in files if not f.name.startswith(("mtp-", "mmproj-"))}
    if len(mains) != 1:
        return {}
    out = {}
    for kind in ("mtp", "mmproj"):
        cands = [f for f in files if f.name.startswith(kind + "-")]
        if cands:
            out[kind] = str(next((f for f in cands if "Q8_0" in f.name), cands[0]))
    return out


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
    ram_gb: Optional[float] = None  # RAM occupata dichiarata per il modello (vince sulla stima dalla dimensione)
    load_mode: str = "none"  # -lm: "none" carica tutto in RAM (niente pagine perse), "mmap" serve al lazy loading
    mtp_model: Optional[str] = None  # sidecar MTP (-md) per i modelli che non hanno le teste nel file principale
    extra: List[str] = field(default_factory=list)  # argomenti aggiuntivi per questo modello
    models: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # impostazioni per nome di file GGUF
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
        user_profiles = d.pop("profiles", None) or {}
        known = {f for f in cls.__dataclass_fields__}
        cfg = cls(**{k: v for k, v in d.items() if k in known and k != "profiles"})
        cfg.profiles = _merge_profiles(dict(DEFAULT_PROFILES), user_profiles)
        if cfg.default_profile not in cfg.profiles:
            raise WorkerError(f"profilo di default '{cfg.default_profile}' non definito")
        return cfg

    def model_settings(self, path: str) -> Optional[Dict[str, Any]]:
        """Impostazioni note per quel file (configurazione utente sopra i preset), None se mai misurato."""
        name = Path(path).name
        preset, user = MODEL_PRESETS.get(name), self.models.get(name)
        if preset is None and user is None:
            return None
        merged = dict(preset or {})
        for k, v in (user or {}).items():
            if k == "profiles" and "profiles" in merged:
                merged["profiles"] = {**merged["profiles"], **v}
            else:
                merged[k] = v
        return merged

    def for_model(self, path: str) -> "WorkerConfig":
        """Copia della configurazione pronta per servire il GGUF `path`.

        Il modello configurato di base (`model_path`) tiene i profili di primo livello; gli altri usano le loro
        impostazioni (`models` / `MODEL_PRESETS`) o, se mai misurati, il profilo prudente `auto`."""
        if Path(path).resolve() == Path(self.model_path).resolve():
            return self
        new = WorkerConfig(**{f: getattr(self, f) for f in self.__dataclass_fields__
                              if f not in ("profiles", "models", "extra")})
        new.models = dict(self.models)
        new.model_path, new.ram_gb, new.mtp_model, new.extra = str(path), None, None, []
        st = self.model_settings(path)
        if st is None:
            new.profiles, new.default_profile = dict(GENERIC_PROFILES), "auto"
        else:
            new.profiles = _merge_profiles({}, st.get("profiles") or {}) or dict(GENERIC_PROFILES)
            new.default_profile = st.get("default_profile") or next(iter(new.profiles))
            for k in ("vram_gb", "ram_gb", "load_mode", "mtp_model"):
                if k in st:
                    setattr(new, k, st[k])
            new.extra = list(st.get("extra") or [])
            if new.default_profile not in new.profiles:
                raise WorkerError(f"profilo di default '{new.default_profile}' non definito per {Path(path).name}")
        if new.mtp_model is None and any(p.mtp for p in new.profiles.values()):
            new.mtp_model = find_sidecars(path).get("mtp")
        return new


def _merge_profiles(base: Dict[str, Profile], overrides: Dict[str, Dict[str, Any]]) -> Dict[str, Profile]:
    for name, p in overrides.items():
        cur = asdict(base[name]) if name in base else {"name": name, "ctx": 32768}
        cur.update(p)
        cur["name"] = name
        base[name] = Profile(**cur)
    return base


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
    if cfg.ram_gb is not None:
        return float(cfg.ram_gb)
    return max(model_size_gb(cfg.model_path) - cfg.vram_gb, 0.0) + 2.0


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
           "-lm", cfg.load_mode, "--jinja", "--metrics", "--no-webui",
           "--cache-ram", str(cfg.cache_ram_mib)]
    if profile.ncmoe is None:
        cmd += ["--fit", "on", "--fit-target", str(profile.fit_target_mib)]
    else:
        cmd += ["--fit", "off", "-ngl", "99", "-ncmoe", str(profile.ncmoe)]
    if profile.mtp:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
        if cfg.mtp_model:
            cmd += ["-md", cfg.mtp_model]
    cmd += ["--reasoning", "on" if profile.thinking else "off"]
    cmd += list(cfg.extra) + list(profile.extra)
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
        missing = [str(f) for f in model_parts(self.cfg.model_path) if not f.exists()]
        if missing:
            raise self._fail(f"modello non trovato: {', '.join(missing)}")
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

    def use_config(self, cfg: WorkerConfig) -> bool:
        """Passa a un'altra configurazione (di solito un altro modello). Se il modello cambia, il server acceso
        viene fermato: il prossimo `ensure()` parte col nuovo. Restituisce True se il modello è cambiato."""
        with self._lifecycle:
            changed = Path(cfg.model_path).resolve() != Path(self.cfg.model_path).resolve()
            if changed and self.is_alive():
                self._stop_locked()
            self.cfg = cfg
            if changed and self.status == "error":
                self.status, self.last_error = "stopped", ""
            return changed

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
            "model_path": self.cfg.model_path,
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

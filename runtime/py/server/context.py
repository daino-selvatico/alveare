"""Stato condiviso del control server: config, slot legacy, autenticazione, catalogo, job, eventi, operaio."""
import os
import sys
import time
import json
import subprocess
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional

from fastapi.concurrency import run_in_threadpool


# Root directory of the repository
ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


CONFIG_FILE = ROOT_DIR / ".alveare_config.json"



# Operaio locale (llama.cpp su eGPU) + delega: istanziato alla prima richiesta, configurato da "worker" in .alveare_config.json
from runtime.py.worker_api import WorkerService
_worker_service: Optional[WorkerService] = None
_worker_service_lock = threading.Lock()


def get_worker_service() -> WorkerService:
    global _worker_service
    with _worker_service_lock:
        if _worker_service is None:
            cfg = {}
            try:
                cfg = json.loads(CONFIG_FILE.read_text()).get("worker", {}) if CONFIG_FILE.exists() else {}
            except Exception as e:
                print(f"[ControlServer] config operaio non leggibile, uso i default: {e}")
            _worker_service = WorkerService(cfg, log=lambda m: append_log(m), on_model_change=_save_worker_model)
        return _worker_service


def _save_worker_model(path: str) -> None:
    """Ricorda il GGUF scelto per l'operaio (sezione "worker" di .alveare_config.json)."""
    cfg = json.loads(CONFIG_FILE.read_text()) if CONFIG_FILE.exists() else {}
    cfg.setdefault("worker", {})["active_model"] = path
    tmp = CONFIG_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2))
    tmp.replace(CONFIG_FILE)



# --- Autenticazione (docs/ROADMAP_1.0.md §4.3, runtime/py/auth.py) -------------------------------------
from runtime.py.auth import TokenStore

_token_store: Optional[TokenStore] = None
RUNTIME_INFO: Dict[str, Any] = {"scheme": "http", "port": 8080, "cert_file": None}


def get_token_store() -> TokenStore:
    global _token_store
    if _token_store is None:
        _token_store = TokenStore()
    return _token_store


def get_auth_mode() -> str:
    mode = os.getenv("ALVEARE_AUTH_MODE") or (load_config().get("auth") or {}).get("mode") or "admin-only"
    return mode if mode in ("admin-only", "strict") else "strict"  # valore sconosciuto -> il più sicuro



# --- API v1 in sola lettura: dispositivi e catalogo (fase 1a) ----------------------------------------
from runtime.py.catalog import Catalog
from runtime.py.slots import SlotManager
from runtime.py.jobs import Job, JobRegistry
from runtime.py.events import EventHub
from runtime.py.worker_engine import WorkerConfig
from runtime.py.devices import default_probe

_catalog: Optional[Catalog] = None


def get_catalog() -> Catalog:
    global _catalog
    if _catalog is None:
        from tools.setup_model import SUPPORTED_MODELS as _SM
        cfg = {}
        try:
            cfg = json.loads(CONFIG_FILE.read_text()) if CONFIG_FILE.exists() else {}
        except Exception:
            pass
        cat_cfg = cfg.get("catalog") or {}
        gguf_dirs = cat_cfg.get("gguf_dirs") or [str(Path.home() / "models" / "llm")]
        # llama-server per tipo di dispositivo: di default quello dell'operaio (build CUDA)
        binaries = cat_cfg.get("llama_binaries") or {"cuda": (cfg.get("worker") or {}).get("binary")
                                                     or WorkerConfig().binary}
        _catalog = Catalog(ROOT_DIR, gguf_dirs=gguf_dirs, supported=_SM, llama_binaries=binaries,
                           size_ttl_s=6 * 3600, models_ttl_s=30)
    return _catalog


job_registry = JobRegistry()


def _delegation_jobs() -> List[Job]:
    """Le deleghe vivono nel DelegateManager: qui solo la vista (privata, come /api/delegate*)."""
    if _worker_service is None:
        return []
    out = []
    for dj in list(_worker_service.delegates.jobs.values()):
        out.append(Job(id=f"delegation-{dj.id}", kind="delegation", target=dj.repo, title=dj.task[:120],
                       status=dj.status, step=f"turno {dj.turns}, {dj.tool_calls} strumenti" if dj.turns else "",
                       error=dj.error, created=dj.created, finished=dj.finished, private=True,
                       detail={"delegation_id": dj.id, "branch": dj.branch, "commit": dj.commit}))
    return out


job_registry.add_provider(_delegation_jobs)

_slot_manager: Optional[SlotManager] = None


def get_slot_manager() -> SlotManager:
    """Gestore unico degli slot: lavora sugli stessi ModelSlot delle API vecchie (state.slots)."""
    global _slot_manager
    if _slot_manager is None:
        from runtime.py.server import engines  # import circolare: engines usa lo stato di questo modulo
        _slot_manager = SlotManager(
            slots=state.slots,
            starters={
                "llm": lambda ref, dev: engines.start_llm_slot(model=ref, host="127.0.0.1",
                                                       port=state.slots["llm"].port or 8000, device=dev),
                "stt": lambda ref, dev: engines.start_stt_slot(model=ref, device=dev),
                "tts": lambda ref, dev: engines.start_tts_slot(model=ref, device=dev),
            },
            stopper=lambda sid: engines.stop_slot(sid),
            worker_getter=get_worker_service,
            catalog_getter=get_catalog,
            devices_getter=lambda: [d.as_dict() for d in default_probe().snapshot()],
            log=lambda m: append_log(m),
            jobs=job_registry,
        )
    return _slot_manager


event_hub = EventHub(
    devices=lambda: [d.as_dict() for d in default_probe().snapshot()],
    slots=lambda: [v.as_dict() for v in get_slot_manager().list()],
    jobs=lambda: [j.as_dict() for j in job_registry.list()],
    run_sync=run_in_threadpool,
)


def with_slot_lock(slot_id: str, fn, *args, **kwargs):
    """Le API vecchie passano dallo stesso lock per slot del gestore v1 (niente avvii incrociati)."""
    if slot_id == "all":
        with with_all_locks():
            return fn(*args, **kwargs)
    with get_slot_manager().lock(slot_id):
        return fn(*args, **kwargs)


class with_all_locks:
    def __enter__(self):
        self._locks = [get_slot_manager().lock(s) for s in ("llm", "stt", "tts")]
        for lk in self._locks:
            lk.acquire()

    def __exit__(self, *exc):
        for lk in reversed(self._locks):
            lk.release()



# CORS: la UI è servita dallo stesso server (stessa origine, CORS non serve). Cross-origin solo per lo
# sviluppo locale (Vite su localhost) e per origini aggiunte in config "auth.cors_origins".
# Niente credenziali via cookie: i token viaggiano in header.
def _cors_origins() -> List[str]:
    try:
        return list((json.loads(CONFIG_FILE.read_text()).get("auth") or {}).get("cors_origins", []))
    except Exception:
        return []




# Global State
class ModelSlot:
    def __init__(self, slot_id: str, default_task: str, default_model: str, default_device: str, default_port: int = 8000):
        self.slot_id: str = slot_id  # "llm", "stt", "tts"
        self.task: str = default_task  # "text-generation", "speech-to-text", "text-to-speech"
        self.status: str = "stopped"  # "stopped", "starting", "running", "error"
        self.model: str = default_model
        self.device: str = default_device  # "gpu", "npu", "cpu"
        self.host: str = "127.0.0.1"
        self.port: int = default_port
        self.process: Optional[subprocess.Popen] = None
        self.instance: Any = None
        self.load_progress: float = 0.0
        self.load_step: str = ""
        self.is_loaded: bool = False
        self.tok_per_sec: float = 0.0
        self.total_layers: int = 32
        self.last_error: str = ""
        self.start_time: float = 0.0

# Global State supporting concurrent multi-hardware slots
class ServerState:
    def __init__(self):
        self.slots: Dict[str, ModelSlot] = {
            "llm": ModelSlot("llm", "text-generation", "gemma4-e4b", "gpu", 8000),
            "stt": ModelSlot("stt", "speech-to-text", "openai/whisper-large-v3-turbo", "cpu", 8001),
            "tts": ModelSlot("tts", "text-to-speech", "hexgrad/Kokoro-82M", "cpu", 8002),
        }
        self.legacy: bool = False
        self.offline: bool = False
        self.log_buffer: List[str] = []
        self.max_logs: int = 500
        self.is_transcribing: bool = False
        self.last_transcribe_time: float = 0.0

    @property
    def process(self) -> Optional[subprocess.Popen]:
        return self.slots["llm"].process

    @process.setter
    def process(self, val: Optional[subprocess.Popen]):
        self.slots["llm"].process = val

    @property
    def status(self) -> str:
        return self.slots["llm"].status

    @status.setter
    def status(self, val: str):
        self.slots["llm"].status = val

    @property
    def active_model(self) -> str:
        return self.slots["llm"].model

    @active_model.setter
    def active_model(self, val: str):
        self.slots["llm"].model = val

    @property
    def device(self) -> str:
        return self.slots["llm"].device

    @device.setter
    def device(self, val: str):
        self.slots["llm"].device = val

    @property
    def host(self) -> str:
        return self.slots["llm"].host

    @host.setter
    def host(self, val: str):
        self.slots["llm"].host = val

    @property
    def port(self) -> int:
        return self.slots["llm"].port

    @port.setter
    def port(self, val: int):
        self.slots["llm"].port = val

    @property
    def load_progress(self) -> float:
        return self.slots["llm"].load_progress

    @load_progress.setter
    def load_progress(self, val: float):
        self.slots["llm"].load_progress = val

    @property
    def load_step(self) -> str:
        return self.slots["llm"].load_step

    @load_step.setter
    def load_step(self, val: str):
        self.slots["llm"].load_step = val

    @property
    def is_loaded(self) -> bool:
        return self.slots["llm"].is_loaded

    @is_loaded.setter
    def is_loaded(self, val: bool):
        self.slots["llm"].is_loaded = val

    @property
    def tok_per_sec(self) -> float:
        return self.slots["llm"].tok_per_sec

    @tok_per_sec.setter
    def tok_per_sec(self, val: float):
        self.slots["llm"].tok_per_sec = val

    @property
    def total_layers(self) -> int:
        return self.slots["llm"].total_layers

    @total_layers.setter
    def total_layers(self, val: int):
        self.slots["llm"].total_layers = val

    @property
    def last_error(self) -> str:
        return self.slots["llm"].last_error

    @last_error.setter
    def last_error(self, val: str):
        self.slots["llm"].last_error = val

    @property
    def start_time(self) -> float:
        return self.slots["llm"].start_time

    @start_time.setter
    def start_time(self, val: float):
        self.slots["llm"].start_time = val

class SetupState:
    def __init__(self):
        self.is_running: bool = False
        self.progress: float = 0.0
        self.step: str = ""
        self.logs: List[Dict[str, Any]] = []
        self.error: str = ""
        self.active_alias: str = ""
        self.job_id: str = ""

class HardwareTelemetryTracker:
    def __init__(self):
        self.cpu_percent: float = 0.0
        self.npu_percent: float = 0.0
        self.npu_present: bool = Path("/dev/accel/accel0").exists()
        self.npu_cols: int = 8
        self.npu_active_contexts: int = 0
        self.npu_submissions: int = 0
        self.npu_completions: int = 0
        self.gpu_percent: float = 0.0
        self.gpu_present: bool = False
        self.gpu_vram_used_mb: float = 0.0
        self.gpu_vram_total_mb: float = 0.0
        self.gpu_name: str = "GPU integrata"  # sostituito dal nome rilevato (runtime/py/devices.py)
        self.last_cpu_total: float = 0.0
        self.last_cpu_idle: float = 0.0
        self.last_npu_subs: int = 0
        self.last_npu_time: float = time.time()
        self._running: bool = True
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def _poll_loop(self):
        try:
            with open('/proc/stat', 'r') as f:
                line = f.readline()
            parts = [float(x) for x in line.split()[1:]]
            self.last_cpu_total = sum(parts)
            self.last_cpu_idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
        except Exception:
            pass

        while self._running:
            try:
                time.sleep(1.0)
                # 1. Real CPU %
                try:
                    with open('/proc/stat', 'r') as f:
                        line = f.readline()
                    parts = [float(x) for x in line.split()[1:]]
                    total = sum(parts)
                    idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
                    d_total = max(1.0, total - self.last_cpu_total)
                    d_idle = idle - self.last_cpu_idle
                    self.cpu_percent = max(0.0, min(100.0, round((1.0 - d_idle / d_total) * 100.0, 1)))
                    self.last_cpu_total = total
                    self.last_cpu_idle = idle
                except Exception:
                    pass

                # 2-3. NPU e iGPU dal modulo devices (misure vere; prima la % NPU era stimata dai tok/s,
                # o fissa a 92,4 durante le trascrizioni, e la GPU era "la prima card*")
                try:
                    probe = default_probe()
                    npu = next(iter(probe.npus()), None)
                    if npu is not None:
                        self.npu_present = npu.status == "ok"
                        self.npu_cols = int(npu.extra.get("columns") or self.npu_cols)
                        self.npu_active_contexts = int(npu.extra.get("active_contexts") or 0)
                        self.npu_percent = float(npu.utilization_percent or 0.0)
                    igpu = next(iter(probe.igpus()), None)
                    if igpu is not None:
                        self.gpu_present = igpu.status == "ok"
                        self.gpu_name = igpu.name or self.gpu_name
                        self.gpu_percent = float(igpu.utilization_percent or 0.0)
                        self.gpu_vram_used_mb = float(igpu.memory_used_mb or 0.0)
                        self.gpu_vram_total_mb = float(igpu.memory_total_mb or 0.0)
                except Exception:
                    pass

            except Exception:
                time.sleep(1.0)

state = ServerState()
setup_state = SetupState()
telemetry_tracker = HardwareTelemetryTracker()

def load_config() -> Dict[str, Any]:
    default_config = {
        "first_launch": True,
        "default_model": "gemma4-e4b",
        "host": "0.0.0.0",
        "port": 8000,
        "device": "gpu",
        "legacy": False,
        "offline": False
    }
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, "r") as f:
                data = json.load(f)
                default_config.update(data)
                if default_config.get("default_model") in ("gemma3", "gemma-3", "gemma4"):
                    default_config["default_model"] = "gemma4-e4b"
        except Exception as e:
            print(f"[ControlServer] Warning: failed to read config file: {e}")
    return default_config

def save_config(cfg: Dict[str, Any]):
    current = load_config()
    current.update(cfg)
    try:
        with open(CONFIG_FILE, "w") as f:
            json.dump(current, f, indent=2)
    except Exception as e:
        print(f"[ControlServer] Error saving config: {e}")

# Initialize state from saved config
_saved_cfg = load_config()
state.active_model = _saved_cfg.get("default_model", "gemma4-e4b")
state.host = _saved_cfg.get("host", "127.0.0.1")
state.port = _saved_cfg.get("port", 8000)
state.device = _saved_cfg.get("device", "gpu")
state.legacy = _saved_cfg.get("legacy", False)
state.offline = _saved_cfg.get("offline", False)

def append_log(msg: str):
    timestamp = time.strftime("[%H:%M:%S]")
    line = f"{timestamp} {msg}"
    state.log_buffer.append(line)
    if len(state.log_buffer) > state.max_logs:
        state.log_buffer.pop(0)
    try:
        event_hub.log(line)
    except Exception:
        pass

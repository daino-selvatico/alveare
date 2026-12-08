"""Rotte di installazione/cancellazione modelli, compilazione kernel NPU e controllo NPU."""
import os
import sys
import time
import json
import subprocess
import signal
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from runtime.py import contracts
from runtime.py.benchmarks import list_results
from runtime.py.jobs import Job
from tools.setup_model import SUPPORTED_MODELS
from runtime.py.server.context import ROOT_DIR, append_log, get_catalog, get_slot_manager, job_registry, load_config, setup_state, state
from runtime.py.server.engines import discover_models, stop_slot

router = APIRouter()


@router.get("/api/models")
def get_models():  # senza async: FastAPI la esegue in un thread e il disco non blocca il server
    return discover_models()

@router.delete("/api/models/{model_id}")
async def delete_model(model_id: str):
    is_running = state.process is not None and state.process.poll() is None
    if is_running and state.active_model == model_id:
        raise HTTPException(
            status_code=400,
            detail=f"Impossibile eliminare il modello '{model_id}' perché è attualmente in esecuzione. Arresta prima il server."
        )

    # Find model directories and aliases
    possible_dirs = [
        ROOT_DIR / f"quantized_weights_{model_id}",
        ROOT_DIR / "kernels" / "build" / model_id
    ]
    if model_id in ("gemma3", "gemma-3"):
        possible_dirs.extend([
            ROOT_DIR / "quantized_weights_gemma3",
            ROOT_DIR / "kernels" / "build" / "gemma3"
        ])
    elif model_id in ("gemma4", "gemma4-12b"):
        possible_dirs.extend([
            ROOT_DIR / "quantized_weights_gemma4",
            ROOT_DIR / "kernels" / "build" / "gemma4"
        ])
    elif model_id in ("gemma4-e4b", "e4b"):
        possible_dirs.extend([
            ROOT_DIR / "quantized_weights_gemma4-e4b",
            ROOT_DIR / "kernels" / "build" / "gemma4-e4b"
        ])
    elif model_id in ("qwen", "qwen3.8-27b", "qwen-27b"):
        possible_dirs.extend([
            ROOT_DIR / "quantized_weights_qwen",
            ROOT_DIR / "quantized_weights_qwen3.8-27b",
            ROOT_DIR / "kernels" / "build" / "qwen",
            ROOT_DIR / "kernels" / "build" / "qwen3.8-27b"
        ])

    import shutil
    deleted_items = []
    seen = set()

    for d in possible_dirs:
        str_p = str(d)
        if str_p in seen:
            continue
        seen.add(str_p)

        if d.is_symlink():
            try:
                target = d.resolve()
                d.unlink()
                deleted_items.append(d.name)
                if target.exists() and str(target).startswith(str(ROOT_DIR)):
                    shutil.rmtree(target)
                    deleted_items.append(target.name)
            except Exception as e:
                print(f"[ControlServer] Warning: failed to remove symlink {d}: {e}")
        elif d.exists():
            try:
                if d.is_dir():
                    shutil.rmtree(d)
                else:
                    d.unlink()
                deleted_items.append(d.name)
            except Exception as e:
                print(f"[ControlServer] Warning: failed to delete {d}: {e}")

    if not deleted_items:
        raise HTTPException(status_code=404, detail=f"Nessuna cartella trovata per il modello '{model_id}'")

    get_catalog().invalidate()
    append_log(f"Modello '{model_id}' eliminato con successo (elementi rimossi: {', '.join(deleted_items)}).")
    return {"status": "ok", "message": f"Modello '{model_id}' eliminato con successo", "deleted": deleted_items}

@router.get("/api/supported_models")
async def get_supported_models():
    return SUPPORTED_MODELS

class ModelSetupRequest(BaseModel):
    alias: str
    arch: str = "gemma4"
    source_type: str = "auto"
    url_or_repo: Optional[str] = None
    filename: Optional[str] = None
    local_gguf_path: Optional[str] = None
    custom_script: Optional[str] = None

@router.get("/api/models/setup/status")
async def get_setup_status():
    return {
        "is_running": setup_state.is_running,
        "progress": setup_state.progress,
        "step": setup_state.step,
        "active_alias": setup_state.active_alias,
        "logs": setup_state.logs[-100:],
        "error": setup_state.error
    }

def run_setup_task(req: ModelSetupRequest):
    setup_state.is_running = True
    setup_state.progress = 0.0
    setup_state.step = "start"
    setup_state.logs.clear()
    setup_state.error = ""
    setup_state.active_alias = req.alias

    def progress_callback(step: str, percent: float, msg: str):
        setup_state.step = step
        setup_state.progress = percent
        entry = {
            "timestamp": time.strftime("[%H:%M:%S]"),
            "step": step,
            "percent": percent,
            "message": msg
        }
        setup_state.logs.append(entry)
        append_log(f"[Setup:{req.alias}] {msg}")

    try:
        py_exe = os.environ.get("ALVEARE_PYTHON")
        if not py_exe and os.environ.get("CONDA_PREFIX"):
            py_exe = str(Path(os.environ.get("CONDA_PREFIX")) / "bin" / "python")
        if not py_exe:
            alveare_env_py = Path("/home/daino/miniconda3/envs/alveare-aie/bin/python")
            if alveare_env_py.exists():
                py_exe = str(alveare_env_py)
            else:
                py_exe = sys.executable

        setup_script = ROOT_DIR / "tools" / "setup_model.py"
        cmd = [py_exe, str(setup_script), req.alias, "--arch", req.arch]
        if req.source_type == "local" and req.local_gguf_path:
            cmd.extend(["--gguf", req.local_gguf_path])
        else:
            if req.url_or_repo:
                cmd.extend(["--url", req.url_or_repo])
            if req.filename:
                cmd.extend(["--filename", req.filename])
        if req.arch == "custom" and req.custom_script:
            cmd.extend(["--custom-script", req.custom_script])

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=str(ROOT_DIR)
        )

        for line in iter(proc.stdout.readline, ''):
            if not line:
                continue
            line_str = line.strip()
            if "[SETUP_PROGRESS]" in line_str:
                try:
                    payload = json.loads(line_str.split("[SETUP_PROGRESS]")[1].strip())
                    progress_callback(payload.get("step", "running"), payload.get("percent", setup_state.progress), payload.get("message", ""))
                except Exception:
                    progress_callback("running", setup_state.progress, line_str)
            else:
                progress_callback("running", setup_state.progress, line_str)

        proc.wait()
        if proc.returncode == 0:
            setup_state.progress = 100.0
            setup_state.step = "complete"
            progress_callback("complete", 100.0, f"Model '{req.alias}' set up successfully!")
        else:
            setup_state.error = f"Setup exited with code {proc.returncode}"
            setup_state.step = "error"
            progress_callback("error", setup_state.progress, setup_state.error)
    except Exception as e:
        setup_state.error = str(e)
        setup_state.step = "error"
        progress_callback("error", setup_state.progress, f"Error: {e}")
    finally:
        setup_state.is_running = False
        get_catalog().invalidate()

def validate_setup_request(req: ModelSetupRequest) -> None:
    """Controlli comuni a /api/models/setup e POST /api/v1/models (HTTPException se la richiesta non va)."""
    if setup_state.is_running:
        raise HTTPException(status_code=400, detail="Un'operazione di setup modello è già in corso.")
    
    alias = (req.alias or "").strip()
    if not alias:
        raise HTTPException(status_code=400, detail="L'alias del modello è obbligatorio.")
    
    if not re.match(r'^[a-zA-Z0-9_\-]+$', alias):
        raise HTTPException(status_code=400, detail="L'alias può contenere solo lettere, numeri, trattini e underscore.")

    # le architetture ammesse vengono dal catalogo (prima era una lista a mano che escludeva whisper/kokoro/audio8)
    valid_archs = {m["arch"] for m in SUPPORTED_MODELS} | {"custom"}
    if req.arch not in valid_archs:
        raise HTTPException(status_code=400, detail=f"Architettura non supportata '{req.arch}'. Opzioni ammesse: {', '.join(sorted(valid_archs))}")

    if req.source_type == "local":
        if not req.local_gguf_path:
            raise HTTPException(status_code=400, detail="Il percorso del file GGUF locale è obbligatorio in modalità manuale.")
        
        gguf_p = Path(req.local_gguf_path).resolve()
        if not gguf_p.exists() or not gguf_p.is_file():
            raise HTTPException(status_code=400, detail=f"Il file GGUF locale non esiste: {req.local_gguf_path}")
        
        if not gguf_p.name.endswith(".gguf"):
            raise HTTPException(status_code=400, detail="Il file deve avere estensione .gguf")
        
        try:
            with open(gguf_p, "rb") as f:
                magic = f.read(4)
                if magic != b"GGUF":
                    raise HTTPException(status_code=400, detail=f"Il file {gguf_p.name} non è un file GGUF valido (magic header atteso: GGUF, trovato: {magic}).")
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Impossibile leggere il file GGUF locale: {e}")
    else:
        # Auto mode
        if not req.url_or_repo and not any(m["id"] == alias or m["arch"] == req.arch for m in SUPPORTED_MODELS):
            raise HTTPException(status_code=400, detail="Specificare un repository HuggingFace/URL GGUF o selezionare un modello supportato predefinito.")

    return


def start_setup_job(req: ModelSetupRequest) -> Job:
    """Installazione come job: id stabile, progresso letto da setup_state finché è il suo turno."""
    job = job_registry.create("model.install", req.alias, f"Installo {req.alias} ({req.arch})", status="running",
                              progress=0.0, detail={"arch": req.arch, "source_type": req.source_type})

    def refresh(j: Job) -> None:
        if setup_state.job_id == j.id and setup_state.is_running:
            j.progress, j.step = setup_state.progress, setup_state.step

    job.refresh = refresh

    def run():
        setup_state.job_id = job.id
        try:
            run_setup_task(req)
        except Exception as e:
            setup_state.error = setup_state.error or str(e)
        finally:
            if setup_state.error:
                job.finish("failed", setup_state.error)
            else:
                job.finish("done", step="installato")

    threading.Thread(target=run, daemon=True).start()
    return job


@router.post("/api/models/setup")
async def start_model_setup(req: ModelSetupRequest):
    validate_setup_request(req)
    job = start_setup_job(req)
    return {"status": "ok", "message": f"Setup started for model {req.alias}", "job": job.id}



class BuildKernelsRequest(BaseModel):
    model: Optional[str] = None
    device: Optional[str] = "npu"
    force_arch: Optional[str] = None
    no_gemm: Optional[bool] = False
    max_batch: Optional[int] = 16

@router.get("/api/kernels/status")
def get_kernels_status():
    result = {}
    models = discover_models()
    gpu_spv_gemv = ROOT_DIR / "kernels" / "gpu" / "gemv_q4_0.spv"
    gpu_spv_gemm = ROOT_DIR / "kernels" / "gpu" / "gemm_q4_0.spv"
    gpu_ready = gpu_spv_gemv.exists() and gpu_spv_gemm.exists()

    for m in models:
        alias = m["alias"]
        possible_paths = [
            ROOT_DIR / "kernels" / "build" / alias / "manifest.json",
            ROOT_DIR / "kernels" / f"build_{alias}" / "manifest.json",
            Path(m["path"]) / "manifest.json",
            ROOT_DIR / "kernels" / "build" / "manifest.json"
        ]
        manifest_found = None
        manifest_data = None
        for p in possible_paths:
            if p.exists():
                try:
                    with open(p, "r") as f:
                        d = json.load(f)
                    if d.get("model_type") == m["arch"]:
                        manifest_found = p
                        manifest_data = d
                        break
                    elif not manifest_found:
                        manifest_found = p
                        manifest_data = d
                except Exception:
                    pass

        is_tts = (m.get("task") == "text-to-speech")
        is_stt = (m.get("task") == "speech-to-text")
        is_kokoro = ("kokoro" in alias.lower() or m.get("arch") == "kokoro")
        npu_manifest_exists = bool(manifest_found and manifest_data)
        npu_count = len(manifest_data.get("kernels", [])) if npu_manifest_exists else 0

        backends = {
            "npu": {
                "supported": "npu" in m.get("supported_devices", []),
                "compiled": npu_manifest_exists,
                "info": f"{npu_count} micro-kernel .xclbin AIE2" if npu_manifest_exists else ("Non applicabile (Architettura StyleTTS2)" if is_kokoro else "Non compilato")
            },
            "gpu": {
                "supported": "gpu" in m.get("supported_devices", []),
                "compiled": True if is_tts else gpu_ready,
                "info": "PyTorch CUDA / ROCm" if is_tts else ("SPIR-V Compute Shaders Vulkan 1.3/1.4" if gpu_ready else "Shader da compilare")
            },
            "cpu": {
                "supported": "cpu" in m.get("supported_devices", []),
                "compiled": True,
                "info": "PyTorch AVX-512 Zen 5 (Nativo RTF ~0.10x)" if is_kokoro else "AVX-512 / OpenMP Vector Engine (Nativo)"
            }
        }

        result[m["id"]] = {
            "manifest_exists": npu_manifest_exists,
            "manifest_model_type": manifest_data.get("model_type") if npu_manifest_exists else None,
            "kernels_count": npu_count,
            "manifest_path": str(manifest_found) if manifest_found else None,
            "gpu_shaders_ready": gpu_ready,
            "cpu_kernels_ready": True,
            "is_kokoro": is_kokoro,
            "is_tts": is_tts,
            "is_stt": is_stt,
            "backends": backends
        }
    return result

class KernelBuildJob:
    """Build dei kernel come lavoro separato: prima riusava state.process, cioè il processo dello slot LLM,
    sovrascrivendo stato e processo dello slot."""

    def __init__(self):
        self.process: Optional[subprocess.Popen] = None
        self.model: str = ""
        self.device: str = ""
        self.status: str = "idle"  # idle | running | done | failed
        self.returncode: Optional[int] = None
        self.started: float = 0.0
        self.finished: float = 0.0
        self.job_id: str = ""

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def as_dict(self) -> Dict[str, Any]:
        return {"status": self.status, "model": self.model, "device": self.device, "returncode": self.returncode,
                "started": self.started, "finished": self.finished, "job": self.job_id or None}


kernel_build = KernelBuildJob()


@router.post("/api/control/build-kernels")
async def control_build_kernels(req: BuildKernelsRequest):
    if kernel_build.running():
        raise HTTPException(status_code=409, detail=f"Build dei kernel già in corso per {kernel_build.model}")
    model = req.model or state.slots["llm"].model
    device = req.device or "npu"
    llm = state.slots["llm"]
    if llm.process and llm.process.poll() is None and llm.device == device:
        # il build usa lo stesso dispositivo dello slot LLM: lo si ferma, ma come slot (non sovrascrivendone lo stato)
        stop_slot("llm")

    alveare_bin = ROOT_DIR / "alveare"
    cmd = [str(alveare_bin), "build-kernels", model, "--device", device]
    if req.no_gemm:
        cmd.append("--no-gemm")
    if req.max_batch and req.max_batch != 16:
        cmd.extend(["--max-batch", str(req.max_batch)])

    append_log(f"Starting kernel compilation: {' '.join(cmd)}")
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                cwd=str(ROOT_DIR), env=os.environ.copy(), start_new_session=True)
    except Exception as e:
        kernel_build.status = "failed"
        append_log(f"Failed to start kernel build: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    kernel_build.process, kernel_build.model, kernel_build.device = proc, model, device
    kernel_build.status, kernel_build.returncode = "running", None
    kernel_build.started, kernel_build.finished = time.time(), 0.0

    def cancel(_j: Job) -> None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    job = job_registry.create("kernels.build", model, f"Compilo i kernel {device} per {model}", status="running",
                              cancellable=True, detail={"device": device})
    job.cancel = cancel
    kernel_build.job_id = job.id

    def log_reader():
        for line in iter(proc.stdout.readline, ''):
            if line:
                append_log(line.strip())
                job.step = line.strip()[:200]
        rc = proc.wait()
        kernel_build.returncode, kernel_build.finished = rc, time.time()
        kernel_build.status = "done" if rc == 0 else "failed"
        append_log(f"Kernel compilation {'completed' if rc == 0 else f'FAILED (exit {rc})'}.")
        if rc == 0:
            job.finish("done", step="kernel compilati")
        else:
            job.finish("failed", f"build terminata con codice {rc}")

    threading.Thread(target=log_reader, daemon=True).start()
    return {"status": "ok", "message": f"Building kernels for model {model}", "build": kernel_build.as_dict()}


@router.get("/api/control/build-kernels")
async def control_build_kernels_status():
    return kernel_build.as_dict()



@router.get("/api/npu/check")
async def npu_check():
    device_node = Path("/dev/accel/accel0").exists()
    xrt_smi = False
    pyxrt_import = False
    
    try:
        res = subprocess.run(["which", "xrt-smi"], capture_output=True, text=True)
        xrt_smi = res.returncode == 0
    except Exception:
        pass

    try:
        import pyxrt
        pyxrt_import = True
    except ImportError:
        try:
            if "/usr/lib/python3/dist-packages" not in sys.path:
                sys.path.append("/usr/lib/python3/dist-packages")
            import pyxrt
            pyxrt_import = True
        except Exception:
            pyxrt_import = False

    return {
        "device_node": device_node,
        "xrt_smi": xrt_smi,
        "pyxrt_import": pyxrt_import,
        "all_ok": device_node and pyxrt_import
    }


@router.get("/api/v1/benchmarks", tags=["v1"], responses=contracts.doc(List[contracts.BenchmarkResult]))
def v1_benchmarks():
    return list_results((load_config().get("benchmarks") or {}).get("dir"))


@router.post("/api/v1/models", status_code=202, tags=["v1"], responses=contracts.doc(contracts.JobResponse, 202))
async def v1_install_model(req: ModelSetupRequest):
    """Installa un modello: risponde subito con il job da seguire (GET /api/v1/jobs/{id} o /ws/state)."""
    if setup_state.is_running:
        raise HTTPException(status_code=409, detail="un'installazione è già in corso")
    validate_setup_request(req)
    return {"job": start_setup_job(req).as_dict()}


@router.delete("/api/v1/models/{model_id}", tags=["v1"], responses=contracts.doc(contracts.ModelDeleted))
async def v1_delete_model(model_id: str):
    busy = [v for v in await run_in_threadpool(get_slot_manager().list)
            if v.model == model_id and v.status in ("starting", "running")]
    if busy:
        raise HTTPException(status_code=409, detail=f"'{model_id}' è caricato nello slot '{busy[0].id}': scaricalo prima")
    return await delete_model(model_id)

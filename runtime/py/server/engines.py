"""Avvio e arresto degli slot legacy (LLM alveare, STT Whisper, TTS) e scoperta dei modelli locali."""
import os
import time
import json
import subprocess
import signal
import re
import httpx
import shutil
import threading
from typing import List, Dict, Any, Optional


from runtime.py.catalog import LegacyPlan
from runtime.py.devices import default_probe
from runtime.py.server import context
from runtime.py.server.context import ROOT_DIR, append_log, get_catalog, save_config, state

def discover_models() -> List[Dict[str, Any]]:
    models = []
    seen_paths = set()
    # Search strictly for quantized_weights_* directories and symlinks
    for d in sorted(ROOT_DIR.glob("quantized_weights_*")):
        if not d.exists():
            continue
        try:
            real_p = d.resolve()
        except Exception:
            real_p = d

        if real_p in seen_paths:
            continue
        seen_paths.add(real_p)

        folder_name = d.name
        if not folder_name.startswith("quantized_weights_"):
            continue
        alias = folder_name[len("quantized_weights_"):]
        if not alias or alias in ("gemma3", "gemma-3"):
            continue

        cfg_path = real_p / "config.json"
        task = "text-generation"
        name = alias
        description = ""
        if cfg_path.exists():
            try:
                with open(cfg_path, "r") as f:
                    cdata = json.load(f)
                    arch = cdata.get("model_type", "unknown")
                    if arch in ("gemma3", "gemma-3"):
                        continue
                    task = cdata.get("task", "text-generation")
                    name = cdata.get("name", alias)
                    description = cdata.get("description", "")
            except Exception:
                pass
        else:
            if "llama" in alias:
                arch = "llama"
            elif "qwen" in alias:
                arch = "qwen"

        # Calculate approximate size
        size_bytes = 0
        try:
            for p in real_p.rglob("*"):
                if p.is_file() and not p.is_symlink():
                    size_bytes += p.stat().st_size
        except Exception:
            pass

        size_mb = round(size_bytes / (1024 * 1024), 1)

        if "whisper" in alias or arch == "whisper" or task == "speech-to-text":
            task = "speech-to-text"
            arch = "whisper"
            if not name or name == alias:
                if "turbo" in alias:
                    name = "Whisper Large v3 Turbo STT"
                    description = "State-of-the-art multilingual speech recognition with maximum accuracy and high speed on AMD NPU and CPU."
                elif "large" in alias:
                    name = "Whisper Large v3 STT"
                    description = "Full Whisper Large v3 model for maximum depth transcription accuracy on AMD NPU and CPU."
                else:
                    name = "Whisper Base STT"
                    description = "High-accuracy multilingual speech recognition with AMD Ryzen AI NPU acceleration (XDNA2) and CPU fallback."
            if size_mb == 0:
                size_mb = 1600.0 if "large" in alias else 145.0

        elif "kokoro" in alias or arch == "kokoro":
            task = "text-to-speech"
            arch = "kokoro"
            if not name or name == alias:
                name = "Kokoro 82M TTS"
                description = "Ultra-fast non-autoregressive neural text-to-speech (StyleTTS2 + ISTFTNet, 82M) with natural Italian prosody and RTF ~0.10x on CPU."
            if size_mb == 0:
                size_mb = 320.0

        elif "audio8" in alias or arch == "audio8" or task == "text-to-speech":
            task = "text-to-speech"
            arch = "audio8"
            if not name or name == alias:
                if "0.6b" in alias or "600m" in alias:
                    name = "Audio8 TTS 0.6B Preview"
                    description = "SOTA-class 600M multilingual text-to-speech with rich acoustic details and zero-shot voice cloning."
                else:
                    name = "Audio8 TTS 0.1B Preview"
                    description = "Ultra-compact neural text-to-speech with natural Italian prosody, zero-shot voice cloning and NPU acceleration."
            if size_mb == 0:
                size_mb = 1200.0 if "0.6b" in alias else 340.0

        elif "qwen" in alias or arch == "qwen":
            task = "text-generation"
            arch = "qwen"
            if not name or name == alias:
                name = "Qwen 3.8 27B GSQ-RCO (MTP Speculative)"
                description = "State-of-the-art 27B reasoning model with GSQ-RCO mixed precision and Multi-Token Prediction (MTP) speculative decoding."
            if size_mb == 0:
                size_mb = 11400.0

        if task == "speech-to-text":
            supported_devices = ["cpu", "npu", "gpu"]
            default_dev = "cpu"
        elif task == "text-to-speech":
            if arch == "kokoro" or "kokoro" in alias:
                supported_devices = ["cpu", "gpu"]
                default_dev = "cpu"
            elif arch == "audio8" or "audio8" in alias:
                supported_devices = ["npu", "cpu"]
                default_dev = "npu"
            else:
                supported_devices = ["npu", "cpu", "gpu"]
                default_dev = "npu"
        else:
            if arch == "qwen" or "qwen" in alias:
                qwen_npu_manifest = ROOT_DIR / "kernels" / "build" / "qwen" / "manifest.json"
                if qwen_npu_manifest.exists():
                    supported_devices = ["gpu", "npu", "cpu"]
                else:
                    supported_devices = ["gpu", "cpu"]
                default_dev = "gpu"
            else:
                supported_devices = ["gpu", "npu", "cpu"]
                default_dev = "gpu"
        models.append({
            "id": alias,
            "alias": alias,
            "name": name,
            "arch": arch,
            "task": task,
            "description": description,
            "path": str(real_p),
            "size_mb": size_mb,
            "supported_devices": supported_devices,
            "default_device": default_dev,
            "has_config": cfg_path.exists(),
            "active": (alias == state.active_model)
        })
    return models

def is_active_stt_model() -> bool:
    if state.active_model and "whisper" in state.active_model.lower():
        return True
    for m in discover_models():
        if m["id"] == state.active_model and m.get("task") == "speech-to-text":
            return True
    return False

def is_active_tts_model() -> bool:
    if state.active_model and ("audio8" in state.active_model.lower() or "kokoro" in state.active_model.lower() or "cocore" in state.active_model.lower() or "82m" in state.active_model.lower()):
        return True
    for m in discover_models():
        if m["id"] == state.active_model and m.get("task") == "text-to-speech":
            return True
    return False

# Regex patterns for parsing C++ / Python server stdout
LAYER_LOAD_RE = re.compile(r'(?:Loading weights for layer|Loading layer|Pre-packing FFN fused weights for layer|layer)\s+(\d+)(?:/(\d+))?', re.IGNORECASE)
TOKEN_SPEED_RE = re.compile(r'(?:Token\s+\d+/\d+\s+in|generated in|tok in)\s+([\d\.]+)\s*ms', re.IGNORECASE)
MS_PER_TOK_RE = re.compile(r'\(([\d\.]+)\s*ms/tok\)', re.IGNORECASE)
TPS_RE = re.compile(r'([\d\.]+)\s*tok/s', re.IGNORECASE)

def parse_server_log_line(line_str: str):
    llm_slot = state.slots.get("llm")
    # 1. Parse layer load progress
    m_layer = LAYER_LOAD_RE.search(line_str)
    if m_layer:
        current_layer = int(m_layer.group(1))
        if m_layer.group(2):
            state.total_layers = int(m_layer.group(2))
        else:
            state.total_layers = max(state.total_layers, current_layer + 1)
        
        state.load_progress = min(99.0, round((current_layer / max(1, state.total_layers)) * 100.0, 1))
        state.load_step = line_str.strip()
        if llm_slot:
            llm_slot.total_layers = state.total_layers
            llm_slot.load_progress = state.load_progress
            llm_slot.load_step = state.load_step

    if "Model ready" in line_str or "Server ready" in line_str:
        state.load_progress = 100.0
        state.is_loaded = True
        state.load_step = "Modello pronto"
        state.status = "running"
        if llm_slot:
            llm_slot.load_progress = 100.0
            llm_slot.is_loaded = True
            llm_slot.load_step = "Modello pronto"
            llm_slot.status = "running"

    # 2. Parse tok/s speed metrics
    m_ms_tok = MS_PER_TOK_RE.search(line_str)
    if m_ms_tok:
        try:
            ms_tok = float(m_ms_tok.group(1))
            if ms_tok > 0:
                instant_tps = 1000.0 / ms_tok
                state.tok_per_sec = round(instant_tps if state.tok_per_sec == 0 else (state.tok_per_sec * 0.7 + instant_tps * 0.3), 1)
        except Exception:
            pass

    m_token = TOKEN_SPEED_RE.search(line_str)
    if m_token:
        try:
            ms = float(m_token.group(1))
            if ms > 0:
                instant_tps = 1000.0 / ms
                state.tok_per_sec = round(instant_tps if state.tok_per_sec == 0 else (state.tok_per_sec * 0.7 + instant_tps * 0.3), 1)
        except Exception:
            pass

    # 2. Performance detection
    tps_match = re.search(r"(\d+\.?\d*)\s*tokens?/sec", line_str, re.IGNORECASE)
    if tps_match:
        try:
            state.tok_per_sec = float(tps_match.group(1))
        except ValueError:
            pass

    # 3. Error detection
    if any(err_kw in line_str for err_kw in ["Error:", "Exception:", "CUDA error", "XRT error", "FATAL", "Aborted", "Segmentation fault"]):
        state.last_error = line_str.strip()


def resolve_stt_model_id(model: str) -> str:
    """Alias dello slot STT -> id Hugging Face usato da WhisperSTT."""
    m = (model or "").lower()
    if "large-v3-turbo" in m or "turbo" in m:
        return "openai/whisper-large-v3-turbo"
    if "large-v3" in m or "large" in m:
        return "openai/whisper-large-v3"
    if "whisper" in m:
        return "openai/whisper-base"
    cfg_path = ROOT_DIR / f"quantized_weights_{model}" / "config.json"
    if cfg_path.exists():
        try:
            with open(cfg_path) as cf:
                cdata = json.load(cf)
            if "hf_model_id" in cdata:
                return cdata["hf_model_id"]
        except Exception:
            pass
    return model or "openai/whisper-large-v3-turbo"


def get_stt_engine(model: Optional[str] = None):
    """Istanza Whisper coerente con lo slot STT (modello e dispositivo dello slot).

    Prima gli endpoint chiamavano WhisperSTT.get_instance() coi default: questo sostituiva in silenzio
    il modello/dispositivo dello slot (es. NPU -> CPU) senza che lo stato lo riflettesse.
    Se si chiede esplicitamente un altro modello, lo slot viene aggiornato.
    """
    from runtime.py.whisper_stt import WhisperSTT
    slot = state.slots["stt"]
    alias = model or slot.model or "openai/whisper-large-v3-turbo"
    device = slot.device or "cpu"
    stt = WhisperSTT.get_instance(model_id=resolve_stt_model_id(alias), device=device)
    if model and model != slot.model:
        append_log(f"[STT Slot] modello cambiato su richiesta: {slot.model} -> {model} ({device})")
        slot.model = model
    return stt


def start_stt_slot(model: str = "openai/whisper-large-v3-turbo", device: str = "cpu") -> bool:
    device = (device or "cpu").lower()
    dev_label = "NPU (AMD Ryzen AI XDNA2)" if device == "npu" else ("GPU (AMD Radeon 890M)" if device in ("gpu", "vulkan") else "CPU (Multi-Threaded)")
    append_log(f"[STT Slot] Avvio del motore Speech-to-Text ({model}) su {dev_label}...")
    stt_slot = state.slots["stt"]

    if stt_slot.status in ("starting", "running") and stt_slot.model == model and stt_slot.device == device and stt_slot.is_loaded:
        append_log(f"[STT Slot] Già in esecuzione con {model} su {dev_label}.")
        return True

    if stt_slot.status in ("starting", "running"):
        stop_slot("stt")

    stt_slot.status = "starting"
    stt_slot.model = model
    stt_slot.device = device
    stt_slot.load_progress = 15.0
    stt_slot.load_step = f"Caricamento modello STT {model} su {dev_label}..."
    stt_slot.is_loaded = False
    stt_slot.last_error = ""
    stt_slot.start_time = time.time()

    def _load_stt_async():
        try:
            stt_id = resolve_stt_model_id(model)
            from runtime.py.whisper_stt import WhisperSTT
            stt = WhisperSTT.get_instance(model_id=stt_id, device=device)
            stt._ensure_loaded()
            stt_slot.process = stt._worker_proc
            stt_slot.load_progress = 100.0
            stt_slot.is_loaded = True
            stt_slot.load_step = "Modello pronto"
            stt_slot.status = "running"
            stt_slot.last_error = ""
            append_log(f"[STT Slot] Server STT attivo su {dev_label} con {stt_id}. Pronto per streaming WebSocket (/ws/stt) e REST API (/v1/audio/transcriptions).")
        except Exception as e:
            stt_slot.status = "error"
            stt_slot.last_error = str(e)
            stt_slot.is_loaded = False
            append_log(f"[STT Slot] Errore avvio modello STT: {e}")

    threading.Thread(target=_load_stt_async, daemon=True).start()
    return True

def start_tts_slot(model: str = "hexgrad/Kokoro-82M", device: Optional[str] = None) -> bool:
    from runtime.py.tts_factory import is_kokoro_model, get_tts_engine
    if is_kokoro_model(model):
        device = (device or "cpu").lower()
        dev_label = "GPU (CUDA)" if device in ("gpu", "cuda") else "CPU (Multi-Threaded Zen 5)"
        engine_name = "Kokoro TTS"
    else:
        device = (device or "npu").lower()
        dev_label = "NPU (AMD Ryzen AI XDNA2)" if device == "npu" else ("GPU (AMD Radeon 890M)" if device in ("gpu", "vulkan") else "CPU (Multi-Threaded)")
        engine_name = "Audio8 TTS"

    append_log(f"[TTS Slot] Avvio del motore {engine_name} ({model}) su {dev_label}...")
    tts_slot = state.slots["tts"]

    if tts_slot.status in ("starting", "running") and tts_slot.model == model and tts_slot.device == device and tts_slot.is_loaded:
        append_log(f"[TTS Slot] Già in esecuzione con {model} su {dev_label}.")
        return True

    if tts_slot.status in ("starting", "running"):
        stop_slot("tts")

    tts_slot.status = "starting"
    tts_slot.model = model
    tts_slot.device = device
    tts_slot.load_progress = 15.0
    tts_slot.load_step = f"Caricamento modello TTS {model} su {dev_label}..."
    tts_slot.is_loaded = False
    tts_slot.last_error = ""
    tts_slot.start_time = time.time()

    def _load_tts_async():
        try:
            tts_id = model
            if is_kokoro_model(model):
                tts_id = "hexgrad/Kokoro-82M"
            elif "0.6b" in model.lower() or "600m" in model.lower():
                tts_id = "Audio8/Audio8-TTS-Preview-0.6b"
            elif "0.1b" in model.lower() or "100m" in model.lower() or model in ("audio8-0.1b", "audio8"):
                tts_id = "Audio8/Audio8-TTS-Preview-0.1b"
            else:
                cfg_path = ROOT_DIR / f"quantized_weights_{model}" / "config.json"
                if cfg_path.exists():
                    try:
                        with open(cfg_path) as cf:
                            cdata = json.load(cf)
                            if "hf_model_id" in cdata:
                                tts_id = cdata["hf_model_id"]
                    except Exception:
                        pass

            tts = get_tts_engine(model_id=tts_id, device=device)
            tts._ensure_loaded()
            tts_slot.process = tts._worker_proc
            tts_slot.load_progress = 100.0
            tts_slot.is_loaded = True
            tts_slot.load_step = "Modello pronto"
            tts_slot.status = "running"
            tts_slot.last_error = ""
            append_log(f"[TTS Slot] Server TTS attivo su {dev_label} con {tts_id}. Pronto per sintesi vocale (/v1/audio/speech).")
        except Exception as e:
            tts_slot.status = "error"
            tts_slot.last_error = str(e)
            tts_slot.is_loaded = False
            append_log(f"[TTS Slot] Errore avvio modello TTS: {e}")

    threading.Thread(target=_load_tts_async, daemon=True).start()
    return True

def start_llm_slot(model: str = "gemma4-e4b", host: str = "127.0.0.1", port: int = 8000, device: str = "gpu", legacy: bool = False, offline: bool = False) -> bool:
    llm_slot = state.slots["llm"]
    # regole modello ↔ dispositivo e memoria: dal catalogo (runtime/py/catalog.py), non dal nome del modello
    try:
        plan = get_catalog().plan_legacy_start(model, device, [d.as_dict() for d in default_probe().snapshot()])
    except Exception as e:  # il catalogo non deve impedire l'avvio: si prosegue come richiesto
        append_log(f"[LLM Slot] Avviso: verifica di compatibilità non riuscita ({e}).")
        plan = LegacyPlan(device=(device or "gpu").lower())
    for note in plan.notes:
        append_log(f"[LLM Slot] Avviso: {note}")
    device = plan.device

    if llm_slot.process and llm_slot.process.poll() is None and llm_slot.model == model and llm_slot.device == device and llm_slot.is_loaded:
        append_log(f"[LLM Slot] Già in esecuzione con {model} su {device}.")
        return True

    if llm_slot.process and llm_slot.process.poll() is None:
        stop_slot("llm")

    if plan.error:
        append_log(f"[LLM Slot] ERRORE: {plan.error}")
        llm_slot.status = "error"
        llm_slot.last_error = plan.error
        return False

    alveare_bin = ROOT_DIR / "alveare"
    cmd = [str(alveare_bin), "serve", model, "--device", device, "--host", host, "--port", str(port)]
    if legacy:
        cmd.append("--legacy")
    if offline:
        cmd.append("--offline")

    stdbuf_bin = shutil.which("stdbuf")
    if stdbuf_bin:
        cmd = [stdbuf_bin, "-oL", "-eL"] + cmd

    append_log(f"[LLM Slot] Avvio LLM server: {' '.join(cmd)}")
    llm_slot.status = "starting"
    llm_slot.model = model
    llm_slot.host = host
    llm_slot.port = port
    llm_slot.device = device
    state.legacy = legacy
    state.offline = offline
    llm_slot.load_progress = 0.0
    llm_slot.load_step = "Avvio processo server..."
    llm_slot.is_loaded = False
    llm_slot.tok_per_sec = 0.0
    llm_slot.last_error = ""

    # numero di layer dal config.json del modello; il parser del log lo corregge con le righe "layer N/M"
    llm_slot.total_layers = plan.layers or 32

    env = os.environ.copy()
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    try:
        llm_slot.process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=str(ROOT_DIR),
            env=env,
            start_new_session=True
        )
        llm_slot.start_time = time.time()
        proc_ref = llm_slot.process

        def log_reader():
            if not proc_ref or not proc_ref.stdout:
                return
            for line in iter(proc_ref.stdout.readline, ''):
                if line:
                    stripped = line.strip()
                    append_log(stripped)
                    parse_server_log_line(stripped)

            exit_code = proc_ref.poll() if proc_ref else None
            if exit_code is not None and exit_code != 0 and exit_code != -signal.SIGTERM and exit_code != -signal.SIGKILL:
                llm_slot.status = "error"
                if not llm_slot.last_error:
                    llm_slot.last_error = f"Il server di inferenza si è arrestato in modo anomalo (exit code {exit_code})."
            else:
                llm_slot.status = "stopped"
            append_log("[LLM Slot] Processo di inferenza terminato.")

        t_log = threading.Thread(target=log_reader, daemon=True)
        t_log.start()

        def health_check_worker():
            check_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
            url_models = f"http://{check_host}:{port}/v1/models"
            url_root = f"http://{check_host}:{port}/"

            time.sleep(0.5)
            while llm_slot.process is proc_ref and proc_ref.poll() is None and not llm_slot.is_loaded and llm_slot.status == "starting":
                try:
                    with httpx.Client(timeout=1.5) as client:
                        try:
                            resp = client.get(url_models)
                        except Exception:
                            resp = client.get(url_root)

                        if resp.status_code < 500:
                            if llm_slot.process is proc_ref and not llm_slot.is_loaded and llm_slot.status == "starting":
                                llm_slot.load_progress = 100.0
                                llm_slot.is_loaded = True
                                llm_slot.load_step = "Modello pronto"
                                llm_slot.status = "running"
                                append_log("[LLM Slot] Health check riuscito: modello LLM pronto.")
                            break
                except Exception:
                    pass
                time.sleep(0.5)

        t_health = threading.Thread(target=health_check_worker, daemon=True)
        t_health.start()

        return True
    except Exception as e:
        llm_slot.status = "error"
        llm_slot.last_error = str(e)
        append_log(f"[LLM Slot] Errore avvio server LLM: {e}")
        return False

def start_inference_server(model: str, host: str, port: int, device: str = "gpu", legacy: bool = False, offline: bool = False) -> bool:
    is_stt = "whisper" in model.lower()
    if not is_stt:
        for m in discover_models():
            if m["id"] == model and m.get("task") == "speech-to-text":
                is_stt = True
                break

    if is_stt:
        save_config({"default_model": model, "host": host, "port": port, "device": device})
        return start_stt_slot(model=model, device=device)

    is_tts = model.startswith("audio8") or "tts" in model.lower() or "audio" in model.lower() or "kokoro" in model.lower() or "cocore" in model.lower() or "82m" in model.lower()
    if not is_tts:
        for m in discover_models():
            if m["id"] == model and m.get("task") == "text-to-speech":
                is_tts = True
                break

    if is_tts:
        save_config({"default_model": model, "host": host, "port": port, "device": device})
        return start_tts_slot(model=model, device=device)

    save_config({"default_model": model, "host": host, "port": port, "device": device})
    return start_llm_slot(model=model, host=host, port=port, device=device, legacy=legacy, offline=offline)

def stop_slot(slot_name: str):
    if slot_name == "all":
        stop_slot("llm")
        stop_slot("stt")
        stop_slot("tts")
        return

    if slot_name not in state.slots:
        return
    slot = state.slots[slot_name]

    if slot_name == "stt":
        try:
            from runtime.py.whisper_stt import WhisperSTT
            if WhisperSTT._instance:
                if WhisperSTT._instance._worker_proc:
                    try:
                        WhisperSTT._instance._worker_proc.terminate()
                        WhisperSTT._instance._worker_proc.wait(timeout=1.0)
                    except Exception:
                        try:
                            WhisperSTT._instance._worker_proc.kill()
                        except Exception:
                            pass
                WhisperSTT._instance = None
        except Exception as e:
            append_log(f"[STT Slot] Errore arresto worker: {e}")

    elif slot_name == "tts":
        try:
            from runtime.py.tts_factory import stop_all_tts
            stop_all_tts()
        except Exception as e:
            append_log(f"[TTS Slot] Errore arresto worker: {e}")

    if slot.process and slot.process.poll() is None:
        proc = slot.process
        append_log(f"Arresto processo slot '{slot_name}' (PID {proc.pid})...")
        try:
            try:
                pgid = os.getpgid(proc.pid)
                if pgid != os.getpgrp() and pgid != os.getpid():
                    os.killpg(pgid, signal.SIGTERM)
                else:
                    proc.terminate()
            except Exception:
                proc.terminate()

            try:
                proc.wait(timeout=3.0)
            except Exception:
                append_log(f"[stop_slot] Timeout SIGTERM per PID {proc.pid}, invio SIGKILL...")
                try:
                    pgid = os.getpgid(proc.pid)
                    if pgid != os.getpgrp() and pgid != os.getpid():
                        os.killpg(pgid, signal.SIGKILL)
                    else:
                        proc.kill()
                except Exception:
                    proc.kill()
                try:
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
        except Exception as e:
            append_log(f"Errore arresto processo slot '{slot_name}': {e}")

        # Breve pausa per consentire al kernel Linux e al driver AMDGPU (TTM) di deallocare i buffer GPU
        time.sleep(0.5)
    slot.process = None
    slot.status = "stopped"
    slot.is_loaded = False
    slot.load_progress = 0.0
    slot.tok_per_sec = 0.0
    slot.load_step = "Arrestato"
    append_log(f"[{slot_name.upper()} Slot] Arrestato con successo.")

def stop_inference_server():
    stop_slot("llm")


def shutdown_all():
    """Chiusura del control server: slot LLM + operaio esterno."""
    stop_inference_server()
    if context._worker_service is not None:
        try:
            context._worker_service.engine.shutdown()
        except Exception as e:
            print(f"[ControlServer] errore arresto operaio: {e}")

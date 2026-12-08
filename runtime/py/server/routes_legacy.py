"""Rotte storiche della web UI: stato, controllo slot, proxy chat, upload, tool, live, config, log."""
import time
import json
import asyncio
import httpx
import base64
import io
import mimetypes
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional

from fastapi import APIRouter, Request, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from runtime.py.contracts import LIVE_PROTOCOL
from runtime.py.live_orchestrator import LiveSession
from runtime.py.version import __version__ as ALVEARE_VERSION
from runtime.py.worker_api import WORKER_MODEL_NAMES
from runtime.py.server.context import get_worker_service, load_config, save_config, state, telemetry_tracker, with_slot_lock
from runtime.py.server.engines import discover_models, get_stt_engine, start_inference_server, start_llm_slot, start_stt_slot, start_tts_slot, stop_inference_server, stop_slot

router = APIRouter()


def format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{round(size_bytes / 1024, 1)} KB"
    else:
        return f"{round(size_bytes / (1024 * 1024), 1)} MB"

def extract_document_text(data: bytes, filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        try:
            import pypdf
            reader = pypdf.PdfReader(io.BytesIO(data))
            text = "\n".join([page.extract_text() or "" for page in reader.pages])
            if text.strip():
                return text.strip()
        except Exception:
            pass
        try:
            import PyPDF2
            reader = PyPDF2.PdfReader(io.BytesIO(data))
            text = "\n".join([page.extract_text() or "" for page in reader.pages])
            if text.strip():
                return text.strip()
        except Exception:
            pass
        import re
        matches = re.findall(rb'\((.*?)\)\s*Tj', data)
        if matches:
            extracted = " ".join([m.decode('utf-8', errors='ignore') for m in matches if len(m) > 1])
            if len(extracted.strip()) > 20:
                return extracted.strip()

    try:
        return data.decode("utf-8", errors="replace")
    except Exception:
        try:
            return data.decode("latin-1", errors="replace")
        except Exception:
            return f"[File binario non leggibile come testo: {filename}]"

def parse_file_upload(file_name: str, content: bytes, mime_type: Optional[str] = None) -> Dict[str, Any]:
    if not mime_type or mime_type == "application/octet-stream":
        mime_type = mimetypes.guess_type(file_name)[0] or "application/octet-stream"

    ext = Path(file_name).suffix.lower()
    size_bytes = len(content)
    size_str = format_size(size_bytes)
    file_id = f"file-{uuid.uuid4().hex[:8]}"

    file_type = "other"
    if mime_type.startswith("image/") or ext in [".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg"]:
        file_type = "image"
    elif mime_type.startswith("audio/") or ext in [".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac"]:
        file_type = "audio"
    elif mime_type.startswith("text/") or mime_type in ["application/pdf", "application/json", "application/xml"] or ext in [
        ".pdf", ".txt", ".md", ".csv", ".json", ".py", ".js", ".ts", ".jsx", ".tsx", ".html", ".css",
        ".cpp", ".h", ".c", ".rs", ".go", ".java", ".yaml", ".yml", ".sh", ".log", ".rst", ".tex", ".ini", ".env"
    ]:
        file_type = "document"

    preview_url = ""
    extracted_text = ""
    metadata = {}

    if file_type == "audio":
        try:
            stt = get_stt_engine()
            res = stt.transcribe(content, language="auto")
            text = res.get("text", "").strip()
            lang = res.get("language", "auto").upper()
            if text:
                extracted_text = f"[Trascrizione Audio ({lang}) - '{file_name}']:\n\"{text}\""
            else:
                extracted_text = f"[Allegato File Audio: '{file_name}' ({size_str})]"
            metadata["transcription"] = res
            metadata["language"] = res.get("language", "auto")
            metadata["latency_ms"] = res.get("latency_ms", 0.0)
        except Exception as e:
            extracted_text = f"[Allegato File Audio: '{file_name}' ({size_str}) - Errore trascrizione: {e}]"

    elif file_type == "image":
        preview_url = f"data:{mime_type};base64,{base64.b64encode(content).decode('ascii')}"
        extracted_text = f"[Allegato Immagine '{file_name}' ({size_str})]"

    elif file_type == "document":
        full_text = extract_document_text(content, file_name)
        truncated_text = full_text[:12000]
        if len(full_text) > 12000:
            truncated_text += f"\n... [Testo troncato a 12.000 car. su {len(full_text)} totali]"
        
        extracted_text = f"[Allegato Documento '{file_name}' ({size_str})]:\n```\n{truncated_text}\n```"
        metadata["character_count"] = len(full_text)

    else:
        extracted_text = f"[Allegato File: '{file_name}' ({size_str}, Tipo: {mime_type})]"

    return {
        "file_id": file_id,
        "filename": file_name,
        "file_type": file_type,
        "mime_type": mime_type,
        "size_bytes": size_bytes,
        "size_formatted": size_str,
        "extracted_text": extracted_text,
        "preview_url": preview_url,
        "metadata": metadata
    }


class StartRequest(BaseModel):
    model: Optional[str] = None
    host: Optional[str] = "127.0.0.1"
    port: Optional[int] = 8000
    device: Optional[str] = "npu"
    legacy: Optional[bool] = False
    offline: Optional[bool] = False

class ConfigUpdateRequest(BaseModel):
    first_launch: Optional[bool] = None
    default_model: Optional[str] = None
    host: Optional[str] = None
    port: Optional[int] = None
    legacy: Optional[bool] = None
    offline: Optional[bool] = None

@router.get("/api/version")
def get_version_info():
    return {"version": ALVEARE_VERSION, "api": "legacy+v1", "api_v1": True}


@router.get("/api/status")
async def get_status():
    for s in state.slots.values():
        if s.process and s.process.poll() is not None and s.status == "running":
            s.status = "stopped"
            s.is_loaded = False

    is_running_llm = state.slots["llm"].is_loaded or (state.slots["llm"].process is not None and state.slots["llm"].process.poll() is None)
    is_running_stt = state.slots["stt"].is_loaded or (state.slots["stt"].process is not None and state.slots["stt"].process.poll() is None)
    is_running_tts = state.slots["tts"].is_loaded or (state.slots["tts"].process is not None and state.slots["tts"].process.poll() is None)
    is_running = is_running_llm or is_running_stt or is_running_tts

    uptime = round(time.time() - state.slots["llm"].start_time, 1) if (is_running and state.slots["llm"].start_time > 0) else 0
    cfg = load_config()

    return {
        "status": state.status,
        "is_running": is_running,
        "is_loaded": state.is_loaded,
        "load_progress": state.load_progress,
        "load_step": state.load_step,
        "tok_per_sec": state.tok_per_sec,
        "model": state.active_model,
        "device": getattr(state, "device", "gpu"),
        "host": state.host,
        "port": state.port,
        "legacy": state.legacy,
        "offline": state.offline,
        "pid": state.process.pid if (state.process and is_running_llm) else None,
        "uptime_seconds": uptime,
        "first_launch": cfg.get("first_launch", True),
        "last_error": state.last_error,
        "cpu_usage": {
            "percent": telemetry_tracker.cpu_percent
        },
        "npu_usage": {
            "percent": telemetry_tracker.npu_percent,
            "present": telemetry_tracker.npu_present,
            "num_cols": telemetry_tracker.npu_cols,
            "active_contexts": telemetry_tracker.npu_active_contexts,
            "command_submissions": telemetry_tracker.npu_submissions,
            "command_completions": telemetry_tracker.npu_completions,
            "device_name": "AMD Ryzen AI XDNA2"
        },
        "gpu_usage": {
            "percent": telemetry_tracker.gpu_percent,
            "present": telemetry_tracker.gpu_present,
            "vram_used_mb": telemetry_tracker.gpu_vram_used_mb,
            "vram_total_mb": telemetry_tracker.gpu_vram_total_mb,
            "device_name": telemetry_tracker.gpu_name
        },
        "slots": {
            k: {
                "slot_id": v.slot_id,
                "task": v.task,
                "status": v.status,
                "model": v.model,
                "device": v.device,
                "is_loaded": v.is_loaded,
                "tok_per_sec": v.tok_per_sec,
                "port": v.port,
                "load_progress": v.load_progress,
                "load_step": v.load_step,
                "error": v.last_error,
                "last_error": v.last_error
            } for k, v in state.slots.items()
        }
    }

@router.get("/api/system/metrics")
async def get_system_metrics():
    return {
        "cpu": {
            "percent": telemetry_tracker.cpu_percent
        },
        "npu": {
            "percent": telemetry_tracker.npu_percent,
            "present": telemetry_tracker.npu_present,
            "num_cols": telemetry_tracker.npu_cols,
            "active_contexts": telemetry_tracker.npu_active_contexts,
            "command_submissions": telemetry_tracker.npu_submissions,
            "command_completions": telemetry_tracker.npu_completions,
            "device_name": "AMD Ryzen AI XDNA2"
        },
        "gpu": {
            "percent": telemetry_tracker.gpu_percent,
            "present": telemetry_tracker.gpu_present,
            "vram_used_mb": telemetry_tracker.gpu_vram_used_mb,
            "vram_total_mb": telemetry_tracker.gpu_vram_total_mb,
            "device_name": telemetry_tracker.gpu_name
        }
    }



# HTTP Unbuffered SSE Proxy for /v1/chat/completions
@router.post("/v1/chat/completions")
async def proxy_chat_completions(request: Request):
    try:
        _peek = json.loads((await request.body()) or b"{}")
    except Exception:
        _peek = {}
    if isinstance(_peek, dict) and str(_peek.get("model", "")).lower() in WORKER_MODEL_NAMES:
        return await get_worker_service().chat_completions(_peek)
    if not (state.process and state.process.poll() is None):
        raise HTTPException(status_code=503, detail="Inference server is not running. Start it from the Control Panel.")

    body = await request.body()
    target_url = f"http://{state.host}:{state.port}/v1/chat/completions"
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}

    req_json = {}
    try:
        req_json = json.loads(body.decode("utf-8"))
    except Exception:
        pass

    is_stream = req_json.get("stream", False)

    if is_stream:
        async def stream_generator():
            async with httpx.AsyncClient(timeout=300.0) as client:
                try:
                    async with client.stream("POST", target_url, headers=headers, content=body) as resp:
                        if resp.status_code != 200:
                            err_content = await resp.aread()
                            yield err_content
                            return
                        async for chunk in resp.aiter_bytes():
                            yield chunk
                except Exception as e:
                    err_json = json.dumps({"error": {"message": f"Proxy streaming error: {e}"}})
                    yield f"data: {err_json}\n\n".encode("utf-8")

        return StreamingResponse(stream_generator(), media_type="text/event-stream")
    else:
        async with httpx.AsyncClient(timeout=300.0) as client:
            try:
                resp = await client.post(target_url, headers=headers, content=body)
                return JSONResponse(status_code=resp.status_code, content=resp.json())
            except Exception as e:
                raise HTTPException(status_code=502, detail=f"Error connecting to inference server: {e}")

class FileUploadItem(BaseModel):
    filename: str
    content_b64: str
    mime_type: Optional[str] = None

class FileUploadRequest(BaseModel):
    files: List[FileUploadItem]

@router.post("/api/upload")
async def upload_files(req: FileUploadRequest):
    results = []
    for item in req.files:
        try:
            content = base64.b64decode(item.content_b64)
            parsed = parse_file_upload(item.filename, content, item.mime_type)
            results.append(parsed)
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Errore decodifica file '{item.filename}': {e}")
    return {"files": results}



@router.post("/api/control/start")
async def control_start(req: StartRequest):
    model = req.model or state.active_model
    success = await run_in_threadpool(
        _locked_start_inference, model, req.host or "127.0.0.1", req.port or 8000, req.device or "npu",
        bool(req.legacy), bool(req.offline))
    if not success:
        raise HTTPException(status_code=500, detail=state.last_error or "Failed to start server")
    return {"status": "ok", "message": f"Server starting with model {model} on {req.device or 'npu'}"}

@router.post("/api/control/stop")
async def control_stop():
    await run_in_threadpool(with_slot_lock, "llm", stop_inference_server)
    return {"status": "ok", "message": "Server stopped"}

@router.post("/api/control/restart")
async def control_restart(req: StartRequest):
    await run_in_threadpool(with_slot_lock, "llm", stop_inference_server)
    await asyncio.sleep(1)
    model = req.model or state.active_model
    success = await run_in_threadpool(
        _locked_start_inference, model, req.host or "127.0.0.1", req.port or 8000, req.device or "npu",
        bool(req.legacy), bool(req.offline))
    if not success:
        raise HTTPException(status_code=500, detail=state.last_error or "Failed to restart server")
    return {"status": "ok", "message": f"Server restarted with model {model} on {req.device or 'npu'}"}

@router.get("/v1/models")
async def openai_get_models():
    models_data = []
    for m in discover_models():
        task = m.get("task", "text-generation")
        active_dev = "cpu"
        if task == "speech-to-text":
            active_dev = state.slots["stt"].device
        elif task == "text-to-speech":
            active_dev = state.slots["tts"].device
        else:
            active_dev = state.slots["llm"].device

        models_data.append({
            "id": m["id"],
            "object": "model",
            "created": int(time.time()),
            "owned_by": "alveare",
            "task": task,
            "device": active_dev
        })
    return {"object": "list", "data": models_data}

@router.get("/v1/tools")
async def get_tools_list():
    """Returns OpenAI-compatible schemas for all registered tools."""
    from runtime.py.tool_engine import get_tool_engine
    return {"tools": get_tool_engine().get_tool_schemas()}

class ToolExecuteRequest(BaseModel):
    name: str
    arguments: Dict[str, Any] = {}

@router.post("/v1/tools/execute")
async def execute_tool_endpoint(req: ToolExecuteRequest):
    """Executes a tool inside the sandbox or via registered handler."""
    from runtime.py.tool_engine import get_tool_engine
    res = get_tool_engine().execute_tool(req.name, req.arguments)
    return res


class SlotControlRequest(BaseModel):
    slot: str = "llm"  # "llm", "stt", "tts"
    model: Optional[str] = None
    device: Optional[str] = None
    host: Optional[str] = "127.0.0.1"
    port: Optional[int] = None

class LiveStartRequest(BaseModel):
    llm_model: Optional[str] = "gemma4-e4b"
    llm_device: Optional[str] = "gpu"
    stt_model: Optional[str] = "openai/whisper-large-v3-turbo"
    stt_device: Optional[str] = "cpu"
    tts_model: Optional[str] = "hexgrad/Kokoro-82M"
    tts_device: Optional[str] = "cpu"
    voice: Optional[str] = "if_sara"
    system_prompt: Optional[str] = None
    max_context_turns: Optional[int] = 4
    max_tokens: Optional[int] = 120
    temperature: Optional[float] = 0.5
    speed: Optional[float] = 1.0
    min_silence_duration_s: Optional[float] = 0.35
    enable_thinking: Optional[bool] = False
    tts_mode: Optional[str] = "server"

@router.post("/api/control/slot/start")
async def control_slot_start(req: SlotControlRequest):
    slot_id = req.slot.lower()
    if slot_id != "all" and slot_id not in state.slots:
        raise HTTPException(status_code=400, detail=f"Slot '{slot_id}' sconosciuto.")
    await run_in_threadpool(with_slot_lock, slot_id, _legacy_slot_start, slot_id, req)
    if slot_id == "all":
        return {"status": "ok", "message": "Tutti gli slot avviati con preset ottimale"}
    return {"status": "ok", "message": f"Avvio slot '{slot_id}' richiesto", "slot": slot_id}


def _legacy_slot_start(slot_id: str, req: "SlotControlRequest") -> None:
    if slot_id in ("all", "llm"):
        m = req.model or state.slots["llm"].model or "gemma4-e4b"
        d = req.device or state.slots["llm"].device or "gpu"
        start_llm_slot(model=m, host=req.host or "127.0.0.1", port=req.port or 8000, device=d)
    if slot_id in ("all", "stt"):
        m = (req.model if slot_id == "stt" else None) or state.slots["stt"].model or "openai/whisper-large-v3-turbo"
        d = (req.device if slot_id == "stt" else None) or state.slots["stt"].device or "cpu"
        start_stt_slot(model=m, device=d)
    if slot_id in ("all", "tts"):
        m = (req.model if slot_id == "tts" else None) or state.slots["tts"].model or "hexgrad/Kokoro-82M"
        d = (req.device if slot_id == "tts" else None) or state.slots["tts"].device or "cpu"
        start_tts_slot(model=m, device=d)


def _locked_start_inference(model, host, port, device, legacy, offline) -> bool:
    # start_inference_server smista anche modelli STT/TTS sui loro slot: si bloccano tutti
    return with_slot_lock("all", start_inference_server, model=model, host=host, port=port, device=device,
                          legacy=legacy, offline=offline)

@router.post("/api/control/slot/stop")
async def control_slot_stop(req: SlotControlRequest):
    slot_id = req.slot.lower()
    if slot_id == "all":
        await run_in_threadpool(with_slot_lock, "all", stop_slot, "all")
        return {"status": "ok", "message": "Tutti gli slot arrestati"}
    if slot_id not in state.slots:
        raise HTTPException(status_code=400, detail=f"Slot '{slot_id}' sconosciuto.")
    await run_in_threadpool(with_slot_lock, slot_id, stop_slot, slot_id)
    return {"status": "ok", "message": f"Slot '{slot_id}' arrestato", "slot": slot_id}

@router.post("/api/live/start")
async def api_live_start(req: LiveStartRequest):
    llm_model = req.llm_model or "gemma4-e4b"
    llm_device = req.llm_device or "gpu"
    stt_model = req.stt_model or "openai/whisper-large-v3-turbo"
    stt_device = req.stt_device or "cpu"
    tts_mode = (req.tts_mode or "server").lower()
    tts_model = req.tts_model or "hexgrad/Kokoro-82M"
    from runtime.py.tts_factory import is_kokoro_model
    is_kokoro = is_kokoro_model(tts_model)
    tts_device = req.tts_device or ("cpu" if is_kokoro else "npu")

    def _start_all():
        start_llm_slot(model=llm_model, host="127.0.0.1", port=8000, device=llm_device)
        start_stt_slot(model=stt_model, device=stt_device)
        if tts_mode == "server":
            start_tts_slot(model=tts_model, device=tts_device)

    await run_in_threadpool(with_slot_lock, "all", _start_all)

    default_voice = "if_sara" if is_kokoro else "valeria"
    chosen_voice = req.voice or default_voice

    return {
        "status": "ok",
        "message": "Live engine avviato con routing tri-hardware",
        "profile": {
            "llm": {"model": llm_model, "device": llm_device, "port": 8000},
            "stt": {"model": stt_model, "device": stt_device},
            "tts": {"model": tts_model, "device": tts_device, "voice": chosen_voice},
            "settings": {
                "max_context_turns": req.max_context_turns or 4,
                "max_tokens": req.max_tokens or 120,
                "temperature": req.temperature or 0.5,
                "speed": req.speed or 1.0,
                "enable_thinking": req.enable_thinking or False,
                "tts_mode": tts_mode
            }
        }
    }

@router.post("/api/live/stop")
async def api_live_stop():
    await run_in_threadpool(with_slot_lock, "all", stop_slot, "all")
    return {"status": "ok", "message": "Live engine arrestato"}

@router.websocket("/ws/live")
async def websocket_live_endpoint(websocket: WebSocket):
    await websocket.accept()
    session_id = str(uuid.uuid4())

    async def send_event(event_dict: Dict[str, Any]):
        try:
            await websocket.send_text(json.dumps(event_dict))
        except Exception:
            pass

    llm_slot = state.slots["llm"]
    stt_slot = state.slots["stt"]
    tts_slot = state.slots["tts"]

    from runtime.py.tts_factory import is_kokoro_model
    is_kokoro = is_kokoro_model(tts_slot.model or "hexgrad/Kokoro-82M")
    tts_dev = tts_slot.device or ("cpu" if is_kokoro else "npu")
    default_voice = "if_sara" if is_kokoro else "valeria"

    # Query param override for tts_mode
    tts_mode_param = "server"
    try:
        if hasattr(websocket, "query_params") and "tts_mode" in websocket.query_params:
            candidate_mode = str(websocket.query_params.get("tts_mode", "")).strip().lower()
            if candidate_mode in ("server", "client"):
                tts_mode_param = candidate_mode
    except Exception:
        pass

    # Auto-activate neural runtime slots if not already running
    if llm_slot.status not in ("starting", "running") or not (llm_slot.process and llm_slot.process.poll() is None):
        start_llm_slot(model=llm_slot.model or "gemma4-e4b", device=llm_slot.device or "gpu")
    if stt_slot.status not in ("starting", "running"):
        start_stt_slot(model=stt_slot.model or "openai/whisper-large-v3-turbo", device=stt_slot.device or "cpu")
    if tts_mode_param == "server" and tts_slot.status not in ("starting", "running"):
        start_tts_slot(model=tts_slot.model or "hexgrad/Kokoro-82M", device=tts_dev)

    session = None
    try:
        session = LiveSession(
            session_id=session_id,
            send_event_fn=send_event,
            llm_host=llm_slot.host,
            llm_port=llm_slot.port,
            llm_model=llm_slot.model or "gemma4-e4b",
            stt_device=stt_slot.device or "cpu",
            tts_device=tts_dev,
            stt_model=stt_slot.model or "openai/whisper-large-v3-turbo",
            tts_model=tts_slot.model or "hexgrad/Kokoro-82M",
            voice=default_voice,
            tts_mode=tts_mode_param
        )
        session.initialize_workers()

        await send_event({
            "event": "live_connected",
            "protocol": LIVE_PROTOCOL,
            "session_id": session_id,
            "hardware_profile": {
                "llm": {"model": session.llm_model, "device": llm_slot.device, "status": llm_slot.status},
                "stt": {"model": session.stt_model, "device": session.stt_device, "status": stt_slot.status},
                "tts": {"model": session.tts_model, "device": session.tts_device, "status": tts_slot.status, "voice": session.voice}
            },
            "sample_rate": session.sample_rate,  # 16000 INPUT for legacy clients
            "input_sample_rate": session.input_sample_rate,  # 16000
            "output_sample_rate": session.output_sample_rate,  # 24000 or 44100
            "audio_format": session.audio_format,  # 'wav'
            "settings": {
                "max_context_turns": session.max_context_turns,
                "max_tokens": session.max_tokens,
                "temperature": session.temperature,
                "voice": session.voice,
                "speed": getattr(session, "speed", 1.0),
                "min_silence_duration_s": session.min_silence_duration_s,
                "enable_thinking": session.enable_thinking,
                "tts_mode": session.tts_mode
            }
        })

        while True:
            message = await websocket.receive()
            if "bytes" in message and message["bytes"]:
                await session.handle_audio_chunk(message["bytes"])
            elif "text" in message and message["text"]:
                try:
                    payload = json.loads(message["text"])
                except Exception:
                    await send_event({"event": "error", "error": "Invalid JSON format in text message"})
                    continue

                if not isinstance(payload, dict):
                    await send_event({"event": "error", "error": "Message payload must be a JSON object"})
                    continue

                msg_type = payload.get("type", "")
                if msg_type == "audio":
                    audio_b64 = payload.get("data", "")
                    if audio_b64:
                        try:
                            raw_pcm = base64.b64decode(audio_b64)
                            await session.handle_audio_chunk(raw_pcm)
                        except Exception:
                            await send_event({"event": "error", "error": "Invalid base64 audio payload"})
                    else:
                        await send_event({"event": "error", "error": "Missing audio data in payload"})
                elif msg_type == "interrupt":
                    session.is_ai_speaking = False
                    session.turn_id += 1
                    if session.current_processing_task and not session.current_processing_task.done():
                        session.current_processing_task.cancel()
                    if session.current_tts_task and not session.current_tts_task.done():
                        session.current_tts_task.cancel()
                    if session.current_tts_queue is not None:
                        while not session.current_tts_queue.empty():
                            try:
                                session.current_tts_queue.get_nowait()
                                session.current_tts_queue.task_done()
                            except Exception:
                                break
                    session.current_tts_queue = None
                    await send_event({"event": "interrupted", "turn_id": session.turn_id})
                elif msg_type in ("end_of_speech", "flush"):
                    if session.in_speech or len(session.speech_buffer) > 0:
                        await session._trigger_turn_completion()
                elif msg_type == "ping":
                    await send_event({"event": "pong", "timestamp": time.time()})
                elif msg_type in ("config", "update_settings"):
                    settings = payload.get("settings", {})
                    if not isinstance(settings, dict):
                        await send_event({"event": "error", "error": "Settings must be a JSON object"})
                        continue
                    session.update_settings(settings)
                    await send_event({
                        "event": "settings_updated",
                        "settings": {
                            "max_context_turns": session.max_context_turns,
                            "max_tokens": session.max_tokens,
                            "temperature": session.temperature,
                            "voice": session.voice,
                            "speed": getattr(session, "speed", 1.0),
                            "min_silence_duration_s": session.min_silence_duration_s,
                            "enable_thinking": session.enable_thinking,
                            "tts_mode": session.tts_mode
                        }
                    })
                elif msg_type in ("clear_memory", "reset_context", "reset_history"):
                    clear_res = session.clear_memory()
                    await send_event({
                        "event": "memory_cleared",
                        "turn_id": session.turn_id,
                        "message": clear_res.get("message", "Memoria conversazione azzerata."),
                        "timestamp": time.time()
                    })
                elif msg_type in ("register_client", "register", "handshake"):
                    client_id = str(payload.get("client_id", "anonymous"))[:128].strip()
                    room_val = payload.get("room", "")
                    if isinstance(room_val, str):
                        room_val = room_val.strip().strip('"\'')[:128]
                    else:
                        room_val = str(room_val)[:128]
                    mode = str(payload.get("mode", "voice_satellite"))[:64].strip()
                    device_name = str(payload.get("device_name", ""))[:128].strip()

                    session.client_id = client_id
                    session.room = room_val
                    session.client_mode = mode
                    session.device_name = device_name

                    await send_event({
                        "event": "client_registered",
                        "client_id": client_id,
                        "room": room_val,
                        "mode": mode,
                        "status": "ok",
                        "timestamp": time.time()
                    })
                elif msg_type in ("heartbeat", "keepalive"):
                    await send_event({"event": "pong", "timestamp": time.time()})
                else:
                    await send_event({"event": "error", "error": f"Unknown message type: '{msg_type}'"})
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.close(code=1011, reason=f"Server error: {e}")
        except Exception:
            pass
    finally:
        if session is not None:
            session.close()



@router.get("/api/config")
async def get_config():
    return load_config()

@router.post("/api/config")
async def update_config(req: ConfigUpdateRequest):
    updates = {k: v for k, v in req.dict().items() if v is not None}
    save_config(updates)
    return load_config()


@router.get("/api/logs")
async def get_logs():
    return {"logs": state.log_buffer}


# WebSocket Chat Bridge
@router.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data_text = await websocket.receive_text()
            data = json.loads(data_text)
            
            messages = data.get("messages", [])
            model_name = data.get("model", state.active_model)
            temperature = data.get("temperature", 0.7)
            top_p = data.get("top_p", 0.9)
            top_k = data.get("top_k", 50)
            max_tokens = data.get("max_tokens", 512)
            max_context_length = data.get("max_context_length", 4096)
            enable_thinking = data.get("enable_thinking", True)

            # Check if inference server is running
            if not (state.process and state.process.poll() is None):
                await websocket.send_json({
                    "type": "error",
                    "message": "Inference server is not running. Please start it from the Control Panel."
                })
                continue

            # Forward request to OpenAI API on localhost:port
            import urllib.request
            req_payload = json.dumps({
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "max_tokens": max_tokens,
                "max_context_length": max_context_length,
                "enable_thinking": enable_thinking,
                "stream": True
            }).encode("utf-8")

            url = f"http://{state.host}:{state.port}/v1/chat/completions"
            req = urllib.request.Request(url, data=req_payload, headers={"Content-Type": "application/json"})

            try:
                t0 = time.time()
                token_count = 0
                
                with urllib.request.urlopen(req) as resp:
                    for line in resp:
                        line_str = line.decode("utf-8").strip()
                        if not line_str or line_str.startswith(":"):
                            continue
                        if line_str == "data: [DONE]":
                            break
                        if line_str.startswith("data: "):
                            json_str = line_str[6:]
                            try:
                                chunk = json.loads(json_str)
                                choices = chunk.get("choices", [])
                                if choices:
                                    delta = choices[0].get("delta", {})
                                    content = delta.get("content", "")
                                    if content:
                                        token_count += 1
                                        await websocket.send_json({
                                            "type": "token",
                                            "content": content
                                        })
                            except json.JSONDecodeError:
                                pass
                
                elapsed = time.time() - t0
                tps = round(token_count / elapsed, 1) if elapsed > 0 else 0
                await websocket.send_json({
                    "type": "done",
                    "finish_reason": "stop",
                    "metrics": {
                        "tokens": token_count,
                        "elapsed_seconds": round(elapsed, 2),
                        "tps": tps
                    }
                })
            except Exception as req_err:
                await websocket.send_json({
                    "type": "error",
                    "message": f"Error communicating with inference server: {req_err}"
                })

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[WebSocket] Exception: {e}")

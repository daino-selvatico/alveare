"""Rotte vocali: API OpenAI audio, TTS/STT HTTP e WebSocket /ws/stt e /ws/tts."""
import time
import json
import asyncio
import base64
import threading
import tempfile
from pathlib import Path
from typing import Optional
import numpy as np

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.responses import StreamingResponse, FileResponse, PlainTextResponse, Response
from pydantic import BaseModel

from runtime.py.contracts import STT_PROTOCOL, TTS_PROTOCOL
from runtime.py.server.context import state
from runtime.py.server.engines import get_stt_engine

router = APIRouter()


# OpenAI-compatible Audio Transcription API
@router.post("/v1/audio/transcriptions")
async def audio_transcriptions(
    file: UploadFile = File(...),
    model: Optional[str] = Form(None),
    language: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    response_format: Optional[str] = Form("json"),
    temperature: Optional[float] = Form(0.0)
):
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Empty audio file provided")

        # "whisper-1" è il nome del modello OpenAI che molti client mandano di default: si usa lo slot
        stt = get_stt_engine(None if model in (None, "", "whisper-1") else model)
        state.is_transcribing = True
        try:
            res = await asyncio.to_thread(stt.transcribe, content, language or "auto")
        finally:
            state.is_transcribing = False
            state.last_transcribe_time = time.time()
        
        if res.get("status") == "error":
            raise HTTPException(status_code=500, detail=res.get("error", "Transcription failed"))

        if response_format == "text":
            return PlainTextResponse(res.get("text", ""))
        elif response_format == "verbose_json":
            return {
                "task": "transcribe",
                "language": res.get("language", "auto"),
                "duration": round(len(content) / 32000.0, 2),
                "text": res.get("text", ""),
                "latency_ms": res.get("latency_ms", 0.0)
            }
        else:
            return {"text": res.get("text", "")}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio transcription error: {e}")

# OpenAI-compatible Text-to-Speech (TTS) API
GENERIC_TTS_MODELS = (None, "", "tts", "default", "tts-1", "tts-1-hd")


class OpenAISpeechRequest(BaseModel):
    model: Optional[str] = None  # None/nomi generici OpenAI = modello dello slot TTS
    input: str
    voice: Optional[str] = None  # None = voce predefinita del modello scelto
    response_format: Optional[str] = "wav"
    speed: Optional[float] = 1.0
    pitch: Optional[float] = 0.0
    language: Optional[str] = "it"
    temperature: Optional[float] = 0.8
    stream: Optional[bool] = False
    prebuffer_chunks: Optional[int] = 2

@router.post("/v1/audio/speech")
async def audio_speech(req: OpenAISpeechRequest):
    try:
        text = req.input.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Empty input text provided")

        from runtime.py.tts_factory import get_tts_engine, is_kokoro_model

        tts_slot = state.slots.get("tts")
        is_slot_loaded = tts_slot and tts_slot.is_loaded

        # If TTS slot is active and model was not explicitly overridden
        req_model = None if req.model in GENERIC_TTS_MODELS else req.model
        if is_slot_loaded and not req_model:
            target_model = tts_slot.model
            target_device = tts_slot.device
        else:
            target_model = req_model or (tts_slot.model if is_slot_loaded else None) or tts_slot.model or "audio8-0.1b"
            target_device = (tts_slot.device if is_slot_loaded else None) or tts_slot.device or ("cpu" if is_kokoro_model(target_model) else "npu")

        is_kokoro = is_kokoro_model(target_model)
        native_sr = 24000 if is_kokoro else 44100
        tts = get_tts_engine(model_id=target_model, device=target_device)
        default_voice = "if_sara" if is_kokoro else "valeria"
        chosen_voice = req.voice or default_voice

        if req.stream:
            async def pcm_streamer():
                state.is_transcribing = True
                try:
                    queue = asyncio.Queue()
                    loop = asyncio.get_running_loop()

                    def _producer():
                        try:
                            for chunk_bytes, meta in tts.generate_stream(
                                text=text,
                                voice=chosen_voice,
                                speed=req.speed or 1.0,
                                pitch=req.pitch or 0.0,
                                language=req.language or "it",
                                temperature=req.temperature or 0.8,
                                sample_rate=native_sr,
                                format="pcm16"
                            ):
                                loop.call_soon_threadsafe(queue.put_nowait, (chunk_bytes, meta))
                        except Exception as e:
                            loop.call_soon_threadsafe(queue.put_nowait, (None, e))
                        finally:
                            loop.call_soon_threadsafe(queue.put_nowait, (None, None))

                    threading.Thread(target=_producer, daemon=True).start()

                    while True:
                        item = await queue.get()
                        chunk_bytes, meta_or_err = item
                        if chunk_bytes is None and meta_or_err is None:
                            break
                        if chunk_bytes is None and isinstance(meta_or_err, Exception):
                            raise meta_or_err
                        if chunk_bytes:
                            yield chunk_bytes
                finally:
                    state.is_transcribing = False
                    state.last_transcribe_time = time.time()

            headers = {
                "Content-Type": "audio/pcm",
                "X-Alveare-Sample-Rate": str(native_sr),
                "X-Alveare-Channels": "1",
                "X-Alveare-Bits-Per-Sample": "16",
                "X-Alveare-Frame-Rate": "12.5"
            }
            return StreamingResponse(pcm_streamer(), media_type="audio/pcm", headers=headers)

        state.is_transcribing = True
        try:
            wav_bytes, res = await asyncio.to_thread(
                tts.generate_bytes,
                text,
                voice=chosen_voice,
                speed=req.speed or 1.0,
                pitch=req.pitch or 0.0,
                language=req.language or "it",
                temperature=req.temperature or 0.8,
                sample_rate=native_sr
            )
        finally:
            state.is_transcribing = False
            state.last_transcribe_time = time.time()

        return Response(content=wav_bytes, media_type="audio/wav")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio speech synthesis error: {e}")

# High-level TTS endpoint for Web UI / Audio Playground
@router.post("/api/tts/generate")
async def api_tts_generate(
    text: str = Form(...),
    model: Optional[str] = Form(None),
    device: Optional[str] = Form(None),
    voice: Optional[str] = Form(None),
    language: Optional[str] = Form("it"),
    speed: Optional[float] = Form(1.0),
    pitch: Optional[float] = Form(0.0),
    reference_audio: Optional[UploadFile] = File(None),
    reference_text: Optional[str] = Form(None),
    max_new_tokens: Optional[int] = Form(300),
    temperature: Optional[float] = Form(0.8),
    top_p: Optional[float] = Form(0.95),
    top_k: Optional[int] = Form(50),
    prebuffer_chunks: Optional[int] = Form(2)
):
    try:
        text = text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Il testo da sintetizzare non può essere vuoto.")

        ref_audio_path = None
        if reference_audio is not None and reference_audio.filename:
            ref_content = await reference_audio.read()
            if ref_content:
                tmp_ref = tempfile.NamedTemporaryFile(suffix=Path(reference_audio.filename).suffix or ".wav", delete=False)
                tmp_ref.write(ref_content)
                tmp_ref.close()
                ref_audio_path = tmp_ref.name

        from runtime.py.tts_factory import get_tts_engine, is_kokoro_model

        tts_slot = state.slots.get("tts")
        is_slot_loaded = tts_slot and tts_slot.is_loaded

        target_model = model or (tts_slot.model if is_slot_loaded else None) or tts_slot.model or "audio8-0.1b"
        target_device = device or (tts_slot.device if is_slot_loaded else None) or tts_slot.device or ("cpu" if is_kokoro_model(target_model) else "npu")

        is_kokoro = is_kokoro_model(target_model)
        tts = get_tts_engine(model_id=target_model, device=target_device)
        chosen_voice = voice or ("if_sara" if is_kokoro else "valeria")
        native_sr = 24000 if is_kokoro else 44100

        state.is_transcribing = True
        try:
            res = await asyncio.to_thread(
                tts.generate,
                text=text,
                voice=chosen_voice,
                language=language or "it",
                speed=speed if speed is not None else 1.0,
                pitch=pitch if pitch is not None else 0.0,
                reference_audio=ref_audio_path,
                reference_text=reference_text,
                max_new_tokens=max_new_tokens or 300,
                temperature=temperature if temperature is not None else 0.8,
                top_p=top_p or 0.95,
                top_k=top_k or 50,
                sample_rate=native_sr,
                do_sample=True
            )
        finally:
            state.is_transcribing = False
            state.last_transcribe_time = time.time()

        if res.get("status") == "error":
            raise HTTPException(status_code=500, detail=res.get("error", "Sintesi vocale fallita"))

        # Add URL to fetch audio
        audio_path = res.get("audio_path")
        audio_filename = Path(audio_path).name if audio_path else ""
        res["audio_url"] = f"/api/tts/audio/{audio_filename}" if audio_filename else ""

        return res
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Errore generazione TTS: {e}")

@router.get("/api/tts/audio/{filename}")
async def api_tts_get_audio(filename: str):
    tmp_path = Path(tempfile.gettempdir()) / filename
    if not tmp_path.exists():
        raise HTTPException(status_code=404, detail="File audio non trovato o scaduto.")
    return FileResponse(path=str(tmp_path), media_type="audio/wav", filename=filename)

# Fast STT endpoint for React Web UI Microphone recording
class SttJsonRequest(BaseModel):
    audio_b64: Optional[str] = None
    language: Optional[str] = "auto"

@router.post("/api/stt")
async def api_stt_transcribe(
    file: Optional[UploadFile] = File(None),
    audio_b64: Optional[str] = Form(None),
    language: Optional[str] = Form("auto")
):
    try:
        content = b""
        if file is not None:
            content = await file.read()
        elif audio_b64:
            content = base64.b64decode(audio_b64)
        else:
            raise HTTPException(status_code=400, detail="Nessun flusso audio inviato.")

        stt = get_stt_engine()
        state.is_transcribing = True
        try:
            res = await asyncio.to_thread(stt.transcribe, content, language=language or "auto")
        finally:
            state.is_transcribing = False
            state.last_transcribe_time = time.time()
        return res
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Errore STT: {e}")

# Real-Time WebSocket Streaming STT Engine with Voice Activity Detection (VAD) & Continuous Sentence Segmentation
async def handle_stt_stream_connection(websocket: WebSocket):
    await websocket.accept()
    stt = get_stt_engine()

    stream_language = "auto"
    utterance_buffer = bytearray()
    
    SILENCE_THRESHOLD_RMS = 15.0  # Sensitive RMS threshold for 16-bit PCM silence detection
    MIN_UTTERANCE_BYTES = int(16000 * 2 * 0.35)  # 0.35s minimum audio (~11,200 bytes)
    SILENCE_COMMIT_SECS = 1.8  # 1.8s silence commits and splits sentence into history
    MAX_PHRASE_BYTES = int(16000 * 2 * 25.0)  # 25.0s max phrase before auto-commit
    PARTIAL_INTERVAL_SECS = 1.0  # Emits live partial every 1.0s if speaking
    
    speech_active = False
    last_voice_time = time.time()
    last_partial_time = time.time()
    is_busy = False

    async def _transcribe_audio(pcm_bytes: bytes, is_final: bool):
        nonlocal is_busy
        if len(pcm_bytes) < 3200:  # < 100ms
            if is_final:
                try:
                    await websocket.send_json({
                        "type": "final",
                        "text": "",
                        "language": stream_language,
                        "latency_ms": 0.0,
                        "is_final": True
                    })
                except Exception:
                    pass
            return
            
        if is_final:
            while is_busy:
                await asyncio.sleep(0.05)
        elif is_busy:
            return
            
        is_busy = True
        state.is_transcribing = True
        try:
            usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
            pcm_arr = np.frombuffer(pcm_bytes[:usable_len], dtype=np.int16).astype(np.float32) / 32768.0
            res = await asyncio.to_thread(stt.transcribe, pcm_arr, stream_language)
            text = res.get("text", "").strip()
            if text or is_final:
                await websocket.send_json({
                    "type": "final" if is_final else "partial",
                    "text": text,
                    "language": res.get("language", stream_language),
                    "latency_ms": res.get("latency_ms", 0.0),
                    "is_final": is_final
                })
        except Exception as e:
            print(f"[WebSocket STT] Transcription error: {e}")
        finally:
            is_busy = False
            state.is_transcribing = False
            state.last_transcribe_time = time.time()

    try:
        while True:
            # Check timeout every 50ms so silence and partials update responsively
            try:
                msg = await asyncio.wait_for(websocket.receive(), timeout=0.05)
            except asyncio.TimeoutError:
                msg = None

            now = time.time()

            if msg is not None:
                if "bytes" in msg and msg["bytes"]:
                    chunk = msg["bytes"]
                    usable_chunk_len = len(chunk) - (len(chunk) % 2)
                    if usable_chunk_len > 0:
                        samples = np.frombuffer(chunk[:usable_chunk_len], dtype=np.int16)
                        rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2))) if len(samples) > 0 else 0.0
                        if rms >= SILENCE_THRESHOLD_RMS:
                            speech_active = True
                            last_voice_time = now
                            utterance_buffer.extend(chunk)
                        elif speech_active:
                            # Short pause/silence while user is in active conversation
                            utterance_buffer.extend(chunk)
                elif "text" in msg and msg["text"]:
                    try:
                        payload = json.loads(msg["text"])
                        action = payload.get("action", "")
                        if action == "set_language":
                            stream_language = payload.get("language", "auto")
                        elif action in ("flush", "stop", "final"):
                            if len(utterance_buffer) >= 3200:
                                current_pcm = bytes(utterance_buffer)
                                utterance_buffer.clear()
                                speech_active = False
                                await _transcribe_audio(current_pcm, is_final=True)
                            else:
                                await websocket.send_json({
                                    "type": "final",
                                    "text": "",
                                    "language": stream_language,
                                    "latency_ms": 0.0,
                                    "is_final": True
                                })
                            utterance_buffer.clear()
                            speech_active = False
                        elif action == "clear":
                            utterance_buffer.clear()
                            speech_active = False
                        elif action == "hello":  # solo su richiesta: i client vecchi non si aspettano messaggi
                            await websocket.send_json({"type": "ready", "protocol": STT_PROTOCOL,
                                                       "sample_rate": 16000, "format": "pcm16"})
                        elif action == "ping":
                            await websocket.send_json({"type": "pong"})
                    except Exception as err:
                        print(f"[WebSocket STT] JSON error: {err}")

            # Check if current utterance needs partial update or finalization
            if speech_active and len(utterance_buffer) >= MIN_UTTERANCE_BYTES:
                time_since_voice = now - last_voice_time
                phrase_too_long = len(utterance_buffer) >= MAX_PHRASE_BYTES
                
                if (time_since_voice >= SILENCE_COMMIT_SECS or phrase_too_long) and not is_busy:
                    # Finalize sentence into history
                    current_pcm = bytes(utterance_buffer)
                    utterance_buffer.clear()
                    speech_active = False
                    last_partial_time = now
                    asyncio.create_task(_transcribe_audio(current_pcm, is_final=True))
                elif (now - last_partial_time >= PARTIAL_INTERVAL_SECS) and not is_busy:
                    last_partial_time = now
                    current_pcm = bytes(utterance_buffer)
                    asyncio.create_task(_transcribe_audio(current_pcm, is_final=False))

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[WebSocket STT] Connection exception: {e}")

@router.websocket("/ws/stt")
async def websocket_stt_root(websocket: WebSocket):
    await handle_stt_stream_connection(websocket)

@router.websocket("/api/stt/stream")
async def websocket_stt_api(websocket: WebSocket):
    await handle_stt_stream_connection(websocket)

async def handle_tts_stream_connection(websocket: WebSocket):
    await websocket.accept()
    from runtime.py.tts_factory import get_tts_engine, is_kokoro_model, split_into_chunks, extract_completed_chunks
    import uuid

    session_id = f"tts-{uuid.uuid4().hex[:8]}"
    tts_slot = state.slots.get("tts")
    is_slot_loaded = tts_slot and tts_slot.is_loaded

    model_name = (tts_slot.model if is_slot_loaded else None) or tts_slot.model or "audio8-0.1b"
    is_kokoro = is_kokoro_model(model_name)
    device_name = (tts_slot.device if is_slot_loaded else None) or tts_slot.device or ("cpu" if is_kokoro else "npu")
    voice = "if_sara" if is_kokoro else "valeria"
    sample_rate = 24000 if is_kokoro else 44100
    format_type = "pcm16"
    speed = 1.0
    pitch = 0.0
    temperature = 0.8
    chunk_strategy = "sentences"
    words_per_chunk = 8
    prebuffer_chunks = 2
    reference_audio = None
    reference_text = None

    interrupted = False
    seq_id = 0
    total_samples = 0
    total_duration = 0.0
    t_start = None
    ttfa_ms = None
    text_buffer = ""
    is_first_chunk = True

    tts = get_tts_engine(model_id=model_name, device=device_name)

    async def _synthesize_and_send_chunk(chunk_str: str) -> bool:
        nonlocal seq_id, total_samples, total_duration, ttfa_ms, is_first_chunk
        if interrupted or not chunk_str.strip():
            return False

        t_chunk_start = time.perf_counter()
        try:
            state.is_transcribing = True
            pcm_bytes, meta = await asyncio.to_thread(
                tts.generate_chunk,
                text=chunk_str,
                seq=seq_id,
                voice=voice,
                speed=speed,
                pitch=pitch,
                language="it",
                reference_audio=reference_audio,
                reference_text=reference_text,
                temperature=temperature,
                sample_rate=sample_rate,
                format=format_type
            )

            if interrupted:
                return False

            if ttfa_ms is None and t_start is not None:
                ttfa_ms = (time.perf_counter() - t_start) * 1000.0

            dur_sec = meta.get("duration_sec", 0.0)
            n_samples = meta.get("num_samples", len(pcm_bytes) // 2)
            total_samples += n_samples
            total_duration += dur_sec
            word_timestamps = meta.get("word_timestamps", [])

            # Send metadata JSON event first so client has word timestamps and text ready
            await websocket.send_json({
                "event": "chunk_meta",
                "seq": seq_id,
                "num_samples": n_samples,
                "sample_rate": sample_rate,
                "duration_ms": round(dur_sec * 1000.0, 2),
                "latency_ms": round((time.perf_counter() - t_chunk_start) * 1000.0, 2),
                "ttfa_ms": round(ttfa_ms, 2) if is_first_chunk else None,
                "text": chunk_str,
                "word_timestamps": word_timestamps
            })

            # Send binary PCM frame directly to client for zero latency
            await websocket.send_bytes(pcm_bytes)

            seq_id += 1
            is_first_chunk = False
            return True
        except (WebSocketDisconnect, RuntimeError):
            return False
        except Exception as e:
            if "websocket.send" in str(e) or "disconnect" in str(e).lower() or "close" in str(e).lower():
                return False
            print(f"[WebSocket TTS] Chunk synthesis error: {e}")
            try:
                await websocket.send_json({"event": "error", "message": str(e)})
            except Exception:
                pass
            return False
        finally:
            state.is_transcribing = False
            state.last_transcribe_time = time.time()

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if "text" in msg and msg["text"]:
                try:
                    payload = json.loads(msg["text"])
                    action = payload.get("action", "")

                    if action == "start":
                        interrupted = False
                        seq_id = 0
                        total_samples = 0
                        total_duration = 0.0
                        ttfa_ms = None
                        text_buffer = ""
                        is_first_chunk = True
                        t_start = time.perf_counter()

                        tts_slot = state.slots.get("tts")
                        is_slot_loaded = tts_slot and tts_slot.is_loaded

                        model_name = payload.get("model", (tts_slot.model if is_slot_loaded else None) or tts_slot.model or "audio8-0.1b")
                        is_kokoro = is_kokoro_model(model_name)
                        default_dev = (tts_slot.device if is_slot_loaded else None) or tts_slot.device or ("cpu" if is_kokoro else "npu")
                        device_name = payload.get("device", default_dev)
                        voice = payload.get("voice", "if_sara" if is_kokoro else "valeria")
                        default_sr = 24000 if is_kokoro else 44100
                        sample_rate = int(payload.get("sample_rate", default_sr))
                        format_type = str(payload.get("format", "pcm16")).lower()
                        speed = float(payload.get("speed", 1.0))
                        pitch = float(payload.get("pitch", 0.0))
                        temperature = float(payload.get("temperature", 0.8))
                        chunk_strategy = payload.get("chunk_strategy", "sentences")
                        words_per_chunk = int(payload.get("words_per_chunk", 8))
                        prebuffer_chunks = max(1, min(5, int(payload.get("prebuffer_chunks", 2))))
                        reference_audio = payload.get("reference_audio")
                        reference_text = payload.get("reference_text")

                        tts = get_tts_engine(model_id=model_name, device=device_name)

                        await websocket.send_json({
                            "event": "ready",
                            "protocol": TTS_PROTOCOL,
                            "session_id": session_id,
                            "sample_rate": sample_rate,
                            "channels": 1,
                            "format": format_type,
                            "frame_duration_ms": 80.0,
                            "prebuffer_chunks": prebuffer_chunks
                        })

                    elif action == "text_chunk":
                        if interrupted:
                            continue
                        incoming_text = payload.get("text", "")
                        is_final = bool(payload.get("is_final", False))

                        if t_start is None:
                            t_start = time.perf_counter()

                        text_buffer += incoming_text

                        if is_final:
                            # Flush all chunks, guaranteeing residual text is synthesized
                            to_synth = text_buffer.strip()
                            text_buffer = ""
                            if to_synth:
                                chunks = split_into_chunks(to_synth, strategy=chunk_strategy, words_per_chunk=words_per_chunk)
                                if not chunks:
                                    chunks = [to_synth]
                                for c in chunks:
                                    if interrupted:
                                        break
                                    if c.strip():
                                        await _synthesize_and_send_chunk(c.strip())

                            if not interrupted:
                                elapsed_sec = (time.perf_counter() - t_start) if t_start else 0.0
                                rtf = elapsed_sec / total_duration if total_duration > 0 else 0.0
                                await websocket.send_json({
                                    "event": "completed",
                                    "total_samples": total_samples,
                                    "total_duration_sec": round(total_duration, 3),
                                    "latency_ttfa_ms": round(ttfa_ms, 2) if ttfa_ms else 0.0,
                                    "rtf": round(rtf, 3),
                                    "num_chunks": seq_id
                                })
                        else:
                            ready_chunks, remaining = extract_completed_chunks(
                                text_buffer,
                                strategy=chunk_strategy,
                                words_per_chunk=words_per_chunk,
                                is_first=is_first_chunk
                            )
                            if ready_chunks:
                                text_buffer = remaining
                                for c in ready_chunks:
                                    if interrupted:
                                        break
                                    await _synthesize_and_send_chunk(c)

                    elif action == "flush":
                        if not interrupted and text_buffer.strip():
                            to_synth = text_buffer.strip()
                            text_buffer = ""
                            chunks = split_into_chunks(to_synth, strategy=chunk_strategy, words_per_chunk=words_per_chunk)
                            if not chunks:
                                chunks = [to_synth]
                            for c in chunks:
                                if interrupted:
                                    break
                                if c.strip():
                                    await _synthesize_and_send_chunk(c.strip())

                        if not interrupted:
                            elapsed_sec = (time.perf_counter() - t_start) if t_start else 0.0
                            rtf = elapsed_sec / total_duration if total_duration > 0 else 0.0
                            await websocket.send_json({
                                "event": "completed",
                                "total_samples": total_samples,
                                "total_duration_sec": round(total_duration, 3),
                                "latency_ttfa_ms": round(ttfa_ms, 2) if ttfa_ms else 0.0,
                                "rtf": round(rtf, 3),
                                "num_chunks": seq_id
                            })

                    elif action == "interrupt":
                        interrupted = True
                        text_buffer = ""
                        await websocket.send_json({
                            "event": "interrupted",
                            "flushed_chunks": seq_id,
                            "reason": payload.get("reason", "user_interrupted")
                        })

                    elif action == "ping":
                        await websocket.send_json({"event": "pong"})

                except json.JSONDecodeError:
                    pass
                except (WebSocketDisconnect, RuntimeError):
                    break
                except Exception as err:
                    if "disconnect" not in str(err).lower() and "close" not in str(err).lower():
                        print(f"[WebSocket TTS] Message handling error: {err}")
                        try:
                            await websocket.send_json({"event": "error", "message": str(err)})
                        except Exception:
                            pass

    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception as e:
        if "disconnect" not in str(e).lower() and "close" not in str(e).lower() and "receive" not in str(e).lower():
            print(f"[WebSocket TTS] Connection exception: {e}")

@router.websocket("/ws/tts")
async def websocket_tts_root(websocket: WebSocket):
    await handle_tts_stream_connection(websocket)

@router.websocket("/api/tts/stream")
async def websocket_tts_api(websocket: WebSocket):
    await handle_tts_stream_connection(websocket)

"""Fase 1d: contratto dei canali vocali `/ws/stt` e `/ws/tts` (li usano la web UI e l'app Android).

Gli engine veri (Whisper, Kokoro/Audio8) sono sostituiti da finti: qui si verifica il protocollo dei messaggi,
non la qualità dell'audio.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

import runtime.py.control_server as cs  # noqa: E402
from runtime.py.server import context, engines, routes_audio, routes_legacy, routes_models  # noqa: E402
import runtime.py.tts_factory as tts_factory  # noqa: E402


class FakeSTT:
    def __init__(self):
        self.calls = []

    def transcribe(self, pcm, language):
        self.calls.append((len(pcm), float(np.abs(pcm).max()), language))
        return {"text": " ciao alveare ", "language": "it", "latency_ms": 12.5}


class FakeTTS:
    def __init__(self):
        self.chunks = []

    def generate_chunk(self, text, seq, sample_rate, **kw):
        self.chunks.append((seq, text, kw.get("voice")))
        n = sample_rate // 10  # 100 ms di silenzio
        return b"\0\0" * n, {"duration_sec": 0.1, "num_samples": n, "word_timestamps": []}


@pytest.fixture
def local():
    return TestClient(cs.app, client=("127.0.0.1", 50000))


@pytest.fixture
def stt(monkeypatch):
    fake = FakeSTT()
    monkeypatch.setattr(routes_audio, "get_stt_engine", lambda *a, **k: fake)
    return fake


@pytest.fixture
def tts(monkeypatch):
    fake = FakeTTS()
    seen = []

    def factory(model_id=None, device=None):
        seen.append((model_id, device))
        return fake
    monkeypatch.setattr(tts_factory, "get_tts_engine", factory)
    fake.seen = seen
    return fake


def _voice(seconds: float, amp: int = 8000) -> bytes:
    t = np.arange(int(16000 * seconds)) / 16000
    return (np.sin(2 * np.pi * 220 * t) * amp).astype(np.int16).tobytes()


@pytest.mark.parametrize("path", ["/ws/stt", "/api/stt/stream"])
def test_stt_ping_and_flush_returns_final(local, stt, path):
    with local.websocket_connect(path) as ws:
        ws.send_text(json.dumps({"action": "ping"}))
        assert ws.receive_json() == {"type": "pong"}
        ws.send_text(json.dumps({"action": "set_language", "language": "it"}))
        ws.send_bytes(_voice(0.3))
        ws.send_text(json.dumps({"action": "flush"}))
        msg = ws.receive_json()
    assert msg["type"] == "final" and msg["is_final"] is True
    assert msg["text"] == "ciao alveare" and msg["language"] == "it" and msg["latency_ms"] == 12.5
    n, peak, lang = stt.calls[-1]
    assert n == 16000 * 0.3 and 0.2 < peak < 0.3 and lang == "it"  # PCM16 → float32 in [-1, 1]


def test_stt_silence_and_empty_flush(local, stt):
    with local.websocket_connect("/ws/stt") as ws:
        ws.send_bytes(b"\0\0" * 8000)  # silenzio: non entra nel buffer
        ws.send_text(json.dumps({"action": "flush"}))
        msg = ws.receive_json()
    assert msg == {"type": "final", "text": "", "language": "auto", "latency_ms": 0.0, "is_final": True}
    assert stt.calls == []


def test_stt_clear_discards_audio(local, stt):
    with local.websocket_connect("/ws/stt") as ws:
        ws.send_bytes(_voice(0.3))
        ws.send_text(json.dumps({"action": "clear"}))
        ws.send_text(json.dumps({"action": "flush"}))
        msg = ws.receive_json()
    assert msg["text"] == "" and stt.calls == []


@pytest.mark.parametrize("path", ["/ws/tts", "/api/tts/stream"])
def test_tts_start_text_and_completed(local, tts, path):
    with local.websocket_connect(path) as ws:
        ws.send_text(json.dumps({"action": "start", "model": "kokoro-82m", "device": "cpu", "voice": "if_sara"}))
        ready = ws.receive_json()
        assert ready["event"] == "ready" and ready["sample_rate"] == 24000 and ready["channels"] == 1
        assert ready["format"] == "pcm16" and ready["session_id"].startswith("tts-")
        ws.send_text(json.dumps({"action": "text_chunk", "text": "Ciao a tutti. Come state?", "is_final": True}))
        frames = []
        while True:
            msg = ws.receive()
            if msg.get("bytes") is not None:
                frames.append(msg["bytes"])
                continue
            ev = json.loads(msg["text"])
            if ev["event"] == "completed":
                break
            assert ev["event"] == "chunk_meta" and ev["sample_rate"] == 24000 and ev["text"]
    assert ev["num_chunks"] == len(frames) >= 1 and all(len(f) == 2 * 2400 for f in frames)
    assert ev["total_samples"] == 2400 * len(frames)
    assert ("kokoro-82m", "cpu") in tts.seen and tts.chunks[0][2] == "if_sara"


def test_tts_ping_and_interrupt(local, tts):
    with local.websocket_connect("/ws/tts") as ws:
        ws.send_text(json.dumps({"action": "ping"}))
        assert ws.receive_json() == {"event": "pong"}
        ws.send_text(json.dumps({"action": "interrupt", "reason": "barge_in"}))
        msg = ws.receive_json()
        assert msg == {"event": "interrupted", "flushed_chunks": 0, "reason": "barge_in"}
        ws.send_text(json.dumps({"action": "text_chunk", "text": "ignorato.", "is_final": True}))
        ws.send_text(json.dumps({"action": "ping"}))
        assert ws.receive_json() == {"event": "pong"}  # dopo l'interruzione il testo viene scartato
    assert tts.chunks == []


@pytest.mark.parametrize("path", ["/ws/stt", "/ws/tts"])
def test_audio_ws_require_auth_in_strict_mode(monkeypatch, stt, tts, path):
    monkeypatch.setattr(context, "get_auth_mode", lambda: "strict")
    lan = TestClient(cs.app, client=("192.168.1.50", 50000))
    with pytest.raises(WebSocketDisconnect) as e:
        with lan.websocket_connect(path) as ws:
            ws.receive_json()
    assert e.value.code == 4401

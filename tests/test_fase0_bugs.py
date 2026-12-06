"""Regressioni della fase 0 (docs/ROADMAP_1.0.md §3.2): ogni test riproduce un bug trovato nell'inventario."""
import base64
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

import runtime.py.control_server as cs  # noqa: E402
from runtime.py.server import context, engines, routes_audio, routes_legacy, routes_models  # noqa: E402

client = TestClient(cs.app, client=("127.0.0.1", 50000))  # da localhost: admin


@pytest.fixture(autouse=True)
def _restore_slots():
    saved = {k: (v.model, v.device, v.process, v.is_loaded, v.status) for k, v in cs.state.slots.items()}
    yield
    for k, (m, d, p, loaded, st) in saved.items():
        s = cs.state.slots[k]
        s.model, s.device, s.process, s.is_loaded, s.status = m, d, p, loaded, st


# --- bug 1: /api/models/setup rifiutava whisper / kokoro / audio8 -------------------------------

@pytest.mark.parametrize("arch", ["whisper", "kokoro", "audio8", "gemma4", "qwen", "custom"])
def test_setup_accepts_every_catalog_arch(arch):
    body = {"alias": f"prova-{arch}", "arch": arch}
    if arch == "custom":  # custom non ha un modello predefinito: serve la sorgente
        body["url_or_repo"] = "org/modello-GGUF"
    with patch.object(routes_models, "run_setup_task", lambda req: None), patch.object(cs.setup_state, "is_running", False):
        r = client.post("/api/models/setup", json=body)
    assert r.status_code == 200, r.text


def test_setup_rejects_unknown_arch():
    with patch.object(routes_models, "run_setup_task", lambda req: None), patch.object(cs.setup_state, "is_running", False):
        r = client.post("/api/models/setup", json={"alias": "x", "arch": "boh"})
    assert r.status_code == 400 and "whisper" in r.json()["detail"]


def test_kokoro_setup_writes_tts_config(tmp_path, monkeypatch):
    import tools.setup_model as sm
    monkeypatch.setattr(sm, "ROOT_DIR", tmp_path)
    fake = MagicMock()
    with patch("runtime.py.kokoro_tts.KokoroTTS.get_instance", return_value=fake):
        res = sm.run_setup("kokoro-82m", "kokoro")
    fake._ensure_loaded.assert_called_once()
    cfg = json.loads((tmp_path / "quantized_weights_kokoro-82m" / "config.json").read_text())
    assert res["status"] == "success" and cfg["task"] == "text-to-speech" and cfg["hf_model_id"] == "hexgrad/Kokoro-82M"


# --- bug 2: la CLI caricava quantized_weights_qwen per qwen3.5-9b / qwen3.6-27b / qwen2.5-coder-14b -

def _resolve(root: Path, model: str) -> str:
    fn = subprocess.run(["sed", "-n", "/^resolve_weights_dir()/,/^}/p", str(ROOT / "alveare")],
                        capture_output=True, text=True, check=True).stdout
    return subprocess.run(["bash", "-c", f'ROOT="{root}"; {fn}\nresolve_weights_dir "$1"', "_", model],
                          capture_output=True, text=True, check=True).stdout.strip()


def test_cli_prefers_exact_weights_dir(tmp_path):
    for d in ("qwen", "qwen3.5-9b", "qwen3.6-27b"):
        (tmp_path / f"quantized_weights_{d}").mkdir()
    assert _resolve(tmp_path, "qwen3.5-9b").endswith("quantized_weights_qwen3.5-9b")
    assert _resolve(tmp_path, "qwen3.6-27b").endswith("quantized_weights_qwen3.6-27b")
    assert _resolve(tmp_path, "qwen").endswith("quantized_weights_qwen")
    # alias generico senza cartella propria: continua a usare la cartella comune
    assert _resolve(tmp_path, "qwen-27b").endswith("quantized_weights_qwen")
    assert _resolve(tmp_path, "whisper").endswith("quantized_weights_whisper-large-v3-turbo")


# --- bug 3: il TTS usava dispositivo e modello dello slot LLM ------------------------------------

class _Stop(Exception):
    pass


def test_tts_uses_its_own_slot_not_llm():
    seen = {}

    def fake_engine(model_id, device):
        seen.update(model=model_id, device=device)
        raise _Stop()

    llm, tts = cs.state.slots["llm"], cs.state.slots["tts"]
    llm.model, llm.device = "gemma4-e4b", "npu"
    tts.model, tts.device, tts.is_loaded = "kokoro-82m", "cpu", False
    with patch("runtime.py.tts_factory.get_tts_engine", fake_engine):
        client.post("/v1/audio/speech", json={"input": "ciao"})
    assert seen == {"model": "kokoro-82m", "device": "cpu"}
    # i nomi generici dei client OpenAI valgono "modello dello slot"
    seen.clear()
    with patch("runtime.py.tts_factory.get_tts_engine", fake_engine):
        client.post("/v1/audio/speech", json={"input": "ciao", "model": "tts-1"})
    assert seen["model"] == "kokoro-82m"


# --- bug 4: gli endpoint STT sostituivano in silenzio il modello/dispositivo dello slot -------------

def _fake_stt():
    calls = []
    inst = MagicMock()
    inst.transcribe.return_value = {"text": "ciao", "language": "it"}

    def get_instance(model_id="openai/whisper-large-v3-turbo", device="cpu"):
        calls.append((model_id, device))
        return inst
    return calls, get_instance


def test_stt_endpoints_follow_the_stt_slot():
    stt = cs.state.slots["stt"]
    stt.model, stt.device = "whisper-base", "npu"
    calls, gi = _fake_stt()
    wav = base64.b64encode(b"RIFF0000WAVE").decode()
    with patch("runtime.py.whisper_stt.WhisperSTT.get_instance", gi):
        assert client.post("/api/stt", data={"audio_b64": wav}).status_code == 200
        r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"RIFF0000WAVE", "audio/wav")},
                        data={"model": "whisper-1"})
        assert r.status_code == 200, r.text
        r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"RIFF0000WAVE", "audio/wav")})
        assert r.status_code == 200, r.text
    assert calls == [("openai/whisper-base", "npu")] * 3
    assert stt.model == "whisper-base" and stt.device == "npu"


def test_explicit_stt_model_updates_the_slot():
    stt = cs.state.slots["stt"]
    stt.model, stt.device = "whisper-base", "npu"
    calls, gi = _fake_stt()
    with patch("runtime.py.whisper_stt.WhisperSTT.get_instance", gi):
        r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"RIFF0000WAVE", "audio/wav")},
                        data={"model": "whisper-large-v3-turbo"})
    assert r.status_code == 200
    assert calls == [("openai/whisper-large-v3-turbo", "npu")] and stt.model == "whisper-large-v3-turbo"


# --- bug 7: il build dei kernel sovrascriveva processo e stato dello slot LLM ------------------------

def test_kernel_build_does_not_touch_llm_slot(monkeypatch):
    llm = cs.state.slots["llm"]
    sentinel = MagicMock()
    sentinel.poll.return_value = None  # slot LLM "vivo" su GPU
    llm.process, llm.device, llm.status = sentinel, "gpu", "running"
    fake = MagicMock()
    fake.poll.return_value = None
    fake.stdout.readline.return_value = ""
    fake.wait.return_value = 0
    monkeypatch.setattr(cs.kernel_build, "process", None)
    with patch.object(routes_models.subprocess, "Popen", return_value=fake) as popen:
        r = client.post("/api/control/build-kernels", json={"model": "gemma4-e4b", "device": "npu"})
        assert r.status_code == 200, r.text
        assert popen.call_args[0][0][-3:] == ["gemma4-e4b", "--device", "npu"]
        assert llm.process is sentinel and llm.status == "running"  # slot LLM intatto (era su un altro device)
        assert client.post("/api/control/build-kernels", json={"model": "x"}).status_code == 409  # già in corso
    fake.poll.return_value = 0
    assert client.get("/api/control/build-kernels").json()["model"] == "gemma4-e4b"

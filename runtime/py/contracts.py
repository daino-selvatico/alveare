"""Contratti dell'API (fase 2): forma delle risposte `/api/v1` e dei messaggi WebSocket.

Sono **solo descrizione**: le rotte li dichiarano con `responses=doc(...)` (non `response_model`), quindi non
cambiano ciò che il server invia. Da qui `tools/export_contracts.py` genera `docs/contracts/`, e da lì la web UI
genera i tipi TypeScript (`npm run gen:api`). I test (`tests/test_contracts.py`) validano i messaggi veri contro
questi modelli: un campo aggiunto o tolto sul server senza aggiornare il contratto fa fallire i test.

Dentro una versione di protocollo si possono solo aggiungere campi o messaggi; i client ignorano ciò che non
conoscono. Togliere o cambiare significato richiede una versione nuova.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict

LIVE_PROTOCOL = 1
STT_PROTOCOL = 1
TTS_PROTOCOL = 1


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")  # rigido nei test; l'export toglie additionalProperties


def doc(model: Any, status: int = 200) -> Dict[int, Dict[str, Any]]:
    return {status: {"model": model, "description": "OK"}}


# ------------------------------------------------------------------------------------------- /api/v1
Task = Literal["text-generation", "speech-to-text", "text-to-speech"]
DeviceKind = Literal["npu", "igpu", "cuda", "cpu"]


class Device(Contract):
    id: str
    kind: DeviceKind
    name: str
    status: Literal["ok", "missing", "driver_error", "unavailable"]
    status_detail: str
    backends: List[str]
    memory_total_mb: Optional[float]
    memory_used_mb: Optional[float]
    memory_free_mb: Optional[float]
    memory_kind: str
    utilization_percent: Optional[float]
    measured: Dict[str, str]
    extra: Dict[str, Any]


class EngineInfo(Contract):
    task: Task
    label: str
    devices: Dict[str, str]


class InstalledModel(Contract):
    id: str
    name: str
    task: Task
    arch: str
    engine: str
    path: str
    size_mb: float
    description: str
    hf_model_id: Optional[str]
    source: Literal["alveare-weights", "gguf"]
    extra: Dict[str, Any]


class PlacementInfo(Contract):
    device: str
    kind: DeviceKind
    possible: bool
    reasons: List[str]
    backend: Optional[str]
    memory_needed_mb: Optional[float]
    memory_free_mb: Optional[float]
    default: bool


class ModelPlacements(Contract):
    model: str
    engine: str
    placements: List[PlacementInfo]


class CatalogEntry(Contract):
    id: str
    name: str
    arch: str
    default_url: str
    repo_id: str
    filename: str
    size_approx: str
    description: str
    engine: Optional[str]
    task: Optional[Task]
    device_kinds: List[DeviceKind]
    installed: bool


class BenchmarkContext(Contract):
    ctx: int
    prefill_tps: Optional[float]
    decode_tps: float
    needles: Optional[str]  # informazioni ritrovate nel testo lungo, es. "4/4"


class BenchmarkResult(Contract):
    id: str
    model: str
    tag: str
    started: str
    contexts: List[BenchmarkContext]
    tools: Optional[str]
    code: Optional[str]


class JobInfo(Contract):
    id: str
    kind: str
    target: str
    title: str
    status: Literal["queued", "running", "done", "failed", "cancelled", "superseded"]
    active: bool
    progress: Optional[float]
    step: str
    error: str
    created: float
    finished: float
    cancellable: bool
    private: bool
    detail: Dict[str, Any]


class Slot(Contract):
    id: str
    label: str
    task: Task
    status: Literal["stopped", "starting", "running", "error"]
    model: Optional[str]
    model_ref: Optional[str]
    engine: Optional[str]
    device: Optional[str]
    progress: float
    step: str
    error: str
    tok_per_sec: Optional[float]
    endpoint: Optional[str]
    busy: bool
    job: Optional[str]
    engines: List[str]
    extra: Dict[str, Any]


class SlotLoadResponse(Contract):
    slot: Slot
    job: Optional[JobInfo]


class JobResponse(Contract):
    job: JobInfo


class ModelDeleted(Contract):
    status: str
    message: str
    deleted: List[str]


class ApiError(Contract):
    """Corpo degli errori 4xx; `reasons` solo per gli slot."""
    detail: str
    reasons: List[str] = []


class Pairing(Contract):
    code: str
    role: Literal["user", "admin"]
    expires_in_s: int
    urls: List[str]
    cert_sha256: Optional[str]


class PairingClaim(Contract):
    token: str
    id: str
    role: Literal["user", "admin"]
    name: str
    urls: List[str]
    cert_sha256: Optional[str]


class TokenInfo(Contract):
    id: str
    name: str
    role: Literal["user", "admin"]
    created: float
    last_used: float


class TokenRevoked(Contract):
    revoked: str


class WhoAmI(Contract):
    role: Optional[str]
    via: Optional[str]
    token_id: Optional[str]


class DelegationInfo(Contract):
    id: str
    task: str
    repo: str
    status: Literal["queued", "running", "done", "failed"]
    branch: str
    worktree: str
    turns: int
    tool_calls: int
    summary: str
    diffstat: str
    diff: str
    commit: str
    error: str
    created: float
    finished: float
    elapsed_s: float
    transcript: List[Dict[str, Any]] = []


class WorkerStatus(Contract):
    status: Literal["stopped", "starting", "running", "error"]
    profile: Optional[str]
    profiles: Dict[str, Dict[str, Any]]
    model: str
    model_path: str
    endpoint: str
    busy: bool
    requests_served: int
    idle_s: Optional[float]
    idle_unload_s: float
    last_timings: Optional[Dict[str, Any]]
    last_error: Optional[str]
    ram_available_gb: float
    memory_pressure_avg10: Optional[float]


# ------------------------------------------------------------------------------------------ /ws/state
class StateData(Contract):
    devices: List[Device]
    slots: List[Slot]
    jobs: List[JobInfo]


class _StateMsg(Contract):
    seq: int
    ts: float


class StateSnapshot(_StateMsg):
    type: Literal["snapshot"]
    protocol: int
    data: StateData


class StateDeviceUpdated(_StateMsg):
    type: Literal["device.updated"]
    data: Device


class StateSlotChanged(_StateMsg):
    type: Literal["slot.changed"]
    data: Slot


class StateJobChanged(_StateMsg):
    type: Literal["job.changed"]
    data: JobInfo


class JobRef(Contract):
    id: str
    private: bool


class StateJobRemoved(_StateMsg):
    type: Literal["job.removed"]
    data: JobRef


class LogLine(Contract):
    line: str


class StateLog(_StateMsg):
    type: Literal["log"]
    data: LogLine


class Reason(Contract):
    reason: str


class StateResync(_StateMsg):
    type: Literal["resync"]
    data: Reason


StateServerMessage = Union[StateSnapshot, StateDeviceUpdated, StateSlotChanged, StateJobChanged, StateJobRemoved,
                           StateLog, StateResync]


# -------------------------------------------------------------------------------------------- /ws/stt
class SttHello(Contract):
    action: Literal["hello"]


class SttSetLanguage(Contract):
    action: Literal["set_language"]
    language: str


class SttControl(Contract):
    action: Literal["flush", "stop", "final", "clear", "ping"]


SttClientMessage = Union[SttHello, SttSetLanguage, SttControl]


class SttReady(Contract):
    type: Literal["ready"]
    protocol: int
    sample_rate: int
    format: Literal["pcm16"]


class SttTranscript(Contract):
    type: Literal["partial", "final"]
    text: str
    language: str
    latency_ms: float
    is_final: bool


class SttPong(Contract):
    type: Literal["pong"]


SttServerMessage = Union[SttReady, SttTranscript, SttPong]


# -------------------------------------------------------------------------------------------- /ws/tts
class TtsStart(Contract):
    action: Literal["start"]
    model: Optional[str] = None
    device: Optional[str] = None
    voice: Optional[str] = None
    sample_rate: Optional[int] = None
    format: Optional[str] = None
    speed: Optional[float] = None
    pitch: Optional[float] = None
    temperature: Optional[float] = None
    chunk_strategy: Optional[str] = None
    words_per_chunk: Optional[int] = None
    prebuffer_chunks: Optional[int] = None
    reference_audio: Optional[str] = None
    reference_text: Optional[str] = None


class TtsText(Contract):
    action: Literal["text_chunk"]
    text: str
    is_final: bool = False


class TtsInterrupt(Contract):
    action: Literal["interrupt"]
    reason: Optional[str] = None


class TtsControl(Contract):
    action: Literal["flush", "ping"]


TtsClientMessage = Union[TtsStart, TtsText, TtsInterrupt, TtsControl]


class TtsReady(Contract):
    event: Literal["ready"]
    protocol: int
    session_id: str
    sample_rate: int
    channels: int
    format: str
    frame_duration_ms: float
    prebuffer_chunks: int


class TtsChunkMeta(Contract):
    """Precede sempre il frame binario PCM dello stesso pezzo."""
    event: Literal["chunk_meta"]
    seq: int
    num_samples: int
    sample_rate: int
    duration_ms: float
    latency_ms: float
    ttfa_ms: Optional[float]
    text: str
    word_timestamps: List[Dict[str, Any]]


class TtsCompleted(Contract):
    event: Literal["completed"]
    total_samples: int
    total_duration_sec: float
    latency_ttfa_ms: float
    rtf: float
    num_chunks: int


class TtsInterrupted(Contract):
    event: Literal["interrupted"]
    flushed_chunks: int
    reason: str


class TtsError(Contract):
    event: Literal["error"]
    message: str


class TtsPong(Contract):
    event: Literal["pong"]


TtsServerMessage = Union[TtsReady, TtsChunkMeta, TtsCompleted, TtsInterrupted, TtsError, TtsPong]


# ------------------------------------------------------------------------------------------- /ws/live
class LiveSettings(Contract):
    max_context_turns: int
    max_tokens: int
    temperature: float
    voice: str
    speed: float
    min_silence_duration_s: float
    enable_thinking: bool
    tts_mode: Literal["server", "client"]


class LiveSettingsPatch(Contract):
    max_context_turns: Optional[int] = None
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    voice: Optional[str] = None
    speed: Optional[float] = None
    min_silence_duration_s: Optional[float] = None
    enable_thinking: Optional[bool] = None
    tts_mode: Optional[Literal["server", "client"]] = None
    system_prompt: Optional[str] = None


class LiveAudioIn(Contract):
    type: Literal["audio"]
    data: str  # PCM16 16 kHz in base64; in alternativa frame binari


class LiveControl(Contract):
    type: Literal["interrupt", "end_of_speech", "flush", "ping", "heartbeat", "keepalive", "clear_memory",
                  "reset_context", "reset_history"]


class LiveConfig(Contract):
    type: Literal["config", "update_settings"]
    settings: LiveSettingsPatch


class LiveRegister(Contract):
    type: Literal["register_client", "register", "handshake"]
    client_id: str = ""
    room: str = ""
    mode: str = ""
    device_name: str = ""


LiveClientMessage = Union[LiveAudioIn, LiveControl, LiveConfig, LiveRegister]


class LiveConnected(Contract):
    event: Literal["live_connected"]
    protocol: int
    session_id: str
    hardware_profile: Dict[str, Dict[str, Optional[str]]]
    sample_rate: int
    input_sample_rate: int
    output_sample_rate: int
    audio_format: str
    settings: LiveSettings


class LiveRegistered(Contract):
    event: Literal["client_registered"]
    client_id: str
    room: str
    mode: str
    status: str
    timestamp: float


class LivePong(Contract):
    event: Literal["pong"]
    timestamp: float


class LiveSettingsUpdated(Contract):
    event: Literal["settings_updated"]
    settings: LiveSettings


class LiveMemoryCleared(Contract):
    event: Literal["memory_cleared"]
    turn_id: int
    message: str
    timestamp: float


class LiveInterrupted(Contract):
    event: Literal["interrupted"]
    turn_id: int
    message: str = ""
    timestamp: float = 0


class LiveSpeechStart(Contract):
    event: Literal["vad_speech_start"]
    timestamp: float


class LiveSpeechEnd(Contract):
    event: Literal["vad_speech_end"]
    turn_id: int
    timestamp: float


class LiveUserTranscript(Contract):
    event: Literal["user_transcript"]
    text: str
    turn_id: int
    stt_latency_ms: float


class LiveTtft(Contract):
    event: Literal["ttft"]
    ttft_ms: float
    turn_id: int


class LiveLlmChunk(Contract):
    event: Literal["llm_chunk"]
    chunk_idx: int
    text: str
    turn_id: int


class LiveAudioChunk(Contract):
    event: Literal["audio_chunk"]
    chunk_idx: int
    audio_b64: str
    format: str
    sample_rate: int
    text: str
    turn_id: int
    duration_sec: float
    ttfa_ms: float
    chunk_latency_ms: float


class LiveToolStart(Contract):
    event: Literal["tool_call_start"]
    tool: str
    query: str
    command: str
    tool_name: str
    tool_args: Dict[str, Any]
    turn_id: int
    timestamp: float


class LiveToolDone(Contract):
    event: Literal["tool_call_done"]
    tool: str
    status: Literal["ok", "error"]
    summary: str
    tool_name: str
    result_summary: str
    turn_id: int
    timestamp: float


class LiveToolLegacy(Contract):
    """Doppioni di tool_call_start/tool_call_done per i client vecchi: i nuovi li ignorano."""
    event: Literal["tool_call", "tool_call_end"]
    tool_name: str
    tool_args: Dict[str, Any]
    turn_id: int
    status: str
    result_summary: str = ""
    timestamp: float


class LiveTurnMetricsInfo(Contract):
    stt_latency_ms: float
    ttft_ms: float
    ttfa_ms: float
    tts_total_ms: float
    e2e_latency_ms: float


class LiveTurnComplete(Contract):
    event: Literal["turn_complete"]
    turn_id: int
    full_text: str
    metrics: LiveTurnMetricsInfo
    timestamp: float


class LiveTtsError(Contract):
    """Un pezzo di voce non riuscito: il turno prosegue (il testo arriva comunque)."""
    event: Literal["tts_error"]
    chunk_idx: int
    turn_id: int
    error: str


class LiveError(Contract):
    event: Literal["error"]
    error: str


LiveServerMessage = Union[
    LiveConnected, LiveRegistered, LivePong, LiveSettingsUpdated, LiveMemoryCleared, LiveInterrupted, LiveSpeechStart,
    LiveSpeechEnd, LiveUserTranscript, LiveTtft, LiveLlmChunk, LiveAudioChunk, LiveToolStart, LiveToolDone,
    LiveToolLegacy, LiveTurnComplete, LiveTtsError, LiveError]

WS_MESSAGES: Dict[str, Any] = {
    "StateServerMessage": StateServerMessage,
    "SttClientMessage": SttClientMessage, "SttServerMessage": SttServerMessage,
    "TtsClientMessage": TtsClientMessage, "TtsServerMessage": TtsServerMessage,
    "LiveClientMessage": LiveClientMessage, "LiveServerMessage": LiveServerMessage,
}

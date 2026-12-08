"""Catalogo dei modelli e regole di compatibilità modello ↔ engine ↔ dispositivo (docs/ROADMAP_1.0.md §4.1).

È l'UNICO posto in cui vivono le regole tipo "Qwen su NPU solo se ci sono i kernel" o "Kokoro su CPU o CUDA":
backend, web UI e app Android le leggono da qui tramite `/api/v1/models/{id}/placements`.

Modelli conosciuti:
* cartelle `quantized_weights_<alias>` (engine di alveare, Whisper, Kokoro, Audio8), con `config.json` se presente;
* file GGUF per llama.cpp (l'operaio), cercati nelle cartelle configurate (default `~/models/llm`).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

# --------------------------------------------------------------------------- regole (unica fonte)

# engine -> {tipo di dispositivo: backend richiesto sul dispositivo}
ENGINES: Dict[str, Dict] = {
    "alveare": {"task": "text-generation", "label": "Runtime nativo alveare",
                "devices": {"npu": "alveare-npu", "igpu": "alveare-vulkan", "cpu": "alveare-cpu"}},
    "whisper": {"task": "speech-to-text", "label": "Whisper",
                "devices": {"npu": "whisper-npu", "igpu": "vulkan", "cpu": "whisper"}},
    "kokoro": {"task": "text-to-speech", "label": "Kokoro (PyTorch)",
               "devices": {"cpu": "kokoro", "cuda": "torch-cuda"}},
    "audio8": {"task": "text-to-speech", "label": "Audio8",
               "devices": {"npu": "audio8-npu", "cpu": "audio8"}},
    "llama.cpp": {"task": "text-generation", "label": "llama.cpp",
                  "devices": {"cuda": "llama.cpp-cuda", "igpu": "llama.cpp-vulkan"}},
}

# engine TTS -> voci pronte; `cloning`: accetta anche una registrazione da imitare
VOICES: Dict[str, List[Dict[str, str]]] = {
    "kokoro": [{"id": "if_sara", "name": "Sara", "language": "it"}, {"id": "im_nicola", "name": "Nicola", "language": "it"},
               {"id": "af_heart", "name": "Heart", "language": "en"}],
    "audio8": [{"id": "valeria", "name": "Valeria", "language": "it"}, {"id": "daino", "name": "Daino", "language": "it"},
               {"id": "narratore", "name": "Narratore", "language": "it"}],
}
CLONING = {"audio8"}

# architettura -> engine
ARCH_ENGINE = {"gemma4": "alveare", "gemma4-e4b": "alveare", "gemma3": "alveare", "llama": "alveare",
               "qwen": "alveare", "whisper": "whisper", "kokoro": "kokoro", "audio8": "audio8", "gguf": "llama.cpp"}

# preferenza del dispositivo predefinito per engine (il primo disponibile vince)
DEFAULT_ORDER = {"alveare": ["npu", "igpu", "cpu"], "whisper": ["npu", "cpu", "igpu"], "kokoro": ["cpu", "cuda"],
                 "audio8": ["npu", "cpu"], "llama.cpp": ["cuda", "igpu"]}


@dataclass
class Model:
    id: str
    name: str
    task: str
    arch: str
    engine: str
    path: str
    size_mb: float
    description: str = ""
    hf_model_id: Optional[str] = None
    source: str = "alveare-weights"  # alveare-weights | gguf
    extra: Dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> Dict:
        return asdict(self)


@dataclass
class Placement:
    device: str
    kind: str
    possible: bool
    reasons: List[str] = field(default_factory=list)
    backend: Optional[str] = None
    memory_needed_mb: Optional[float] = None
    memory_free_mb: Optional[float] = None
    default: bool = False

    def as_dict(self) -> Dict:
        return asdict(self)


# --------------------------------------------------------------------------- scoperta

_ARCH_FROM_NAME = [("whisper", "whisper"), ("kokoro", "kokoro"), ("audio8", "audio8"), ("gemma4-e4b", "gemma4-e4b"),
                   ("e4b", "gemma4-e4b"), ("gemma4", "gemma4"), ("gemma3", "gemma3"), ("llama", "llama"), ("qwen", "qwen")]
_TASK_OF_ENGINE = {e: v["task"] for e, v in ENGINES.items()}
_SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def _arch_for(alias: str, cfg: Dict) -> str:
    a = (cfg.get("model_type") or cfg.get("architecture") or "").lower()
    if a in ARCH_ENGINE:
        return a
    for key, arch in _ARCH_FROM_NAME:
        if key in alias.lower() or key in a:
            return arch
    return a or "unknown"


class Catalog:
    def __init__(self, root: Path, gguf_dirs: Iterable[Path] = (), supported: Optional[List[Dict]] = None,
                 size_ttl_s: float = 300.0, llama_binaries: Optional[Dict[str, str]] = None,
                 models_ttl_s: float = 0.0):
        self.root = Path(root)
        self.gguf_dirs = [Path(p).expanduser() for p in gguf_dirs]
        self.supported = supported or []
        # tipo di dispositivo -> llama-server compilato per quel backend (la build dell'operaio è CUDA)
        self.llama_binaries = {k: Path(v).expanduser() for k, v in (llama_binaries or {}).items()}
        self.size_ttl_s = size_ttl_s
        self._sizes: Dict[str, tuple] = {}  # path -> (t, mtime, mb)
        # Con i pesi su un disco di rete una scansione può durare secondi, e /ws/state la chiederebbe ogni secondo:
        # entro `models_ttl_s` si riusa l'elenco, poi lo si rilegge in sottofondo continuando a servire il vecchio.
        self.models_ttl_s = models_ttl_s
        self._models: Optional[tuple] = None  # (t, generazione, elenco)
        self._generation = 0
        self._scan_lock = threading.Lock()
        self._refreshing = False

    def dir_size_mb(self, d: Path) -> float:
        key, now = str(d), time.monotonic()
        mtime = d.stat().st_mtime
        hit = self._sizes.get(key)
        if hit and hit[1] == mtime and now - hit[0] < self.size_ttl_s:
            return hit[2]
        total = sum(p.stat().st_size for p in d.rglob("*") if p.is_file() and not p.is_symlink())
        mb = round(total / 2**20, 1)
        self._sizes[key] = (now, mtime, mb)
        return mb

    def _hf_cache_size_mb(self, hf_id: Optional[str]) -> float:
        """I modelli Whisper/Kokoro/Audio8 tengono i pesi nella cache Hugging Face, non nella cartella."""
        if not hf_id or "/" not in hf_id:
            return 0.0
        hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub")
        d = hub / ("models--" + hf_id.replace("/", "--")) / "blobs"
        return self.dir_size_mb(d) if d.is_dir() else 0.0

    def invalidate(self) -> None:
        """Dopo un'installazione o un'eliminazione: la prossima lettura rifà la scansione."""
        self._generation += 1

    def models(self) -> List[Model]:
        hit = self._models
        if self.models_ttl_s <= 0:
            return self._scan()
        if hit is None or hit[1] != self._generation:
            with self._scan_lock:  # una scansione sola anche con più richieste insieme
                hit = self._models
                if hit is None or hit[1] != self._generation:
                    gen = self._generation
                    hit = self._models = (time.monotonic(), gen, self._scan())
        elif time.monotonic() - hit[0] >= self.models_ttl_s and not self._refreshing:
            self._refreshing = True
            threading.Thread(target=self._refresh, name="catalog-scan", daemon=True).start()
        return list(hit[2])

    def _refresh(self) -> None:
        try:
            with self._scan_lock:
                gen = self._generation
                self._models = (time.monotonic(), gen, self._scan())
        except OSError:
            pass  # disco di rete assente: resta l'elenco precedente, si riprova al prossimo giro
        finally:
            self._refreshing = False

    def _scan(self) -> List[Model]:
        out: List[Model] = []
        seen = set()
        for d in sorted(self.root.glob("quantized_weights_*")):
            if not d.is_dir():
                continue
            real = d.resolve()
            if real in seen:
                continue
            seen.add(real)
            alias = d.name[len("quantized_weights_"):]
            cfg = {}
            if (real / "config.json").exists():
                try:
                    cfg = json.loads((real / "config.json").read_text())
                except (OSError, ValueError):
                    cfg = {}
            arch = _arch_for(alias, cfg)
            if arch == "gemma3":  # modello di sviluppo, nascosto come prima
                continue
            engine = ARCH_ENGINE.get(arch)
            if engine is None:
                continue
            size = self.dir_size_mb(real)
            if size < 1:
                size = self._hf_cache_size_mb(cfg.get("hf_model_id"))
            extra = {}
            layers = cfg.get("num_hidden_layers") or (cfg.get("text_config") or {}).get("num_hidden_layers")
            if isinstance(layers, int) and layers > 0:
                extra["layers"] = layers
            if engine in VOICES:
                extra["voices"] = [dict(v) for v in VOICES[engine]]
                extra["cloning"] = engine in CLONING
            out.append(Model(id=alias, name=cfg.get("name") or alias, task=cfg.get("task") or _TASK_OF_ENGINE[engine],
                             arch=arch, engine=engine, path=str(real), size_mb=size,
                             description=cfg.get("description", ""), hf_model_id=cfg.get("hf_model_id"), extra=extra))
        names = set()
        for gdir in self.gguf_dirs:
            files = (sorted(gdir.glob("*.gguf")) + sorted(gdir.glob("*/*.gguf"))) if gdir.is_dir() else []
            for f in files:
                if f.name.startswith(("mmproj", "mtp-")):
                    continue
                split = _SPLIT_RE.search(f.name)
                if split and split.group(1) != "00001":
                    continue  # le parti successive alla prima appartengono allo stesso modello
                base = f.name[:split.start()] if split else f.stem
                if base in names:
                    continue  # stesso modello in più cartelle (es. copia locale e NAS): vince la prima cartella
                names.add(base)
                parts = [f]
                if split:
                    n = int(split.group(2))
                    parts = [f.with_name(f"{base}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]
                size = sum(x.stat().st_size for x in parts if x.exists())
                extra = {"parts": len(parts)} if split else {}
                if split and not all(x.exists() for x in parts):
                    extra["incomplete"] = True
                mid = re.sub(r"[^a-z0-9.\-]+", "-", base.lower()).strip("-")
                out.append(Model(id=mid, name=base, task="text-generation", arch="gguf", engine="llama.cpp",
                                 path=str(f), size_mb=round(size / 2**20, 1), source="gguf",
                                 description="GGUF per llama.cpp (operaio)", extra=extra))
        return out

    def get(self, model_id: str) -> Optional[Model]:
        return next((m for m in self.models() if m.id == model_id), None)

    def installable(self) -> List[Dict]:
        rows = []
        installed = {m.id for m in self.models()}
        for s in self.supported:
            engine = ARCH_ENGINE.get(s.get("arch", ""))
            rows.append({**s, "engine": engine, "task": _TASK_OF_ENGINE.get(engine),
                         "device_kinds": list(ENGINES[engine]["devices"]) if engine else [],
                         "installed": s.get("id") in installed})
        return rows

    # ----------------------------------------------------------------------- compatibilità
    def npu_manifest(self, model: Model) -> Optional[Path]:
        """Stessa ricerca della CLI (`alveare serve`)."""
        cands = [self.root / "kernels" / "build" / model.id / "manifest.json",
                 self.root / "kernels" / f"build_{model.id}" / "manifest.json",
                 Path(model.path) / "manifest.json"]
        if model.arch != model.id:
            cands.append(self.root / "kernels" / "build" / model.arch / "manifest.json")
        return next((c for c in cands if c.exists()), None)

    def _requirements(self, model: Model, kind: str) -> List[str]:
        """Motivi per cui il modello NON può girare su quel tipo di dispositivo (lista vuota = ok)."""
        missing = []
        if model.engine == "alveare":
            if not (self.root / "runtime" / "cpp" / "build" / "alveare_runtime").exists():
                missing.append("runtime nativo non compilato (runtime/cpp/build/alveare_runtime)")
            if kind == "npu" and self.npu_manifest(model) is None:
                missing.append(f"nessun kernel NPU compilato per '{model.id}' (./alveare build-kernels {model.id})")
            if kind == "igpu" and not list((self.root / "kernels" / "gpu").glob("*.spv")):
                missing.append("shader Vulkan non compilati (tools/build_gpu_shaders.py)")
        if model.engine == "llama.cpp":
            if model.extra.get("incomplete"):
                missing.append("GGUF incompleto: mancano alcune parti (download non finito?)")
            b = self.llama_binaries.get(kind)
            if b is None:
                missing.append(f"nessun llama-server per {kind} configurato (catalog.llama_binaries.{kind})")
            elif not b.exists():
                missing.append(f"llama-server per {kind} non trovato: {b}")
        if model.engine == "whisper" and kind == "npu" and self.npu_manifest(model) is None:
            missing.append(f"nessun kernel NPU per '{model.id}'")
        return missing

    def _memory_needed_mb(self, model: Model, kind: str) -> float:
        # pesi + margine per KV cache/buffer; per i modelli piccoli un minimo fisso
        return round(max(model.size_mb * 1.15 + 512, 1024 if model.task != "text-generation" else 1536))

    def placements(self, model: Model, devices: List[Dict]) -> List[Placement]:
        allowed = ENGINES[model.engine]["devices"]
        out: List[Placement] = []
        for dev in devices:
            kind = dev["kind"]
            free = dev.get("memory_free_mb")
            if free is None and dev.get("memory_kind") == "system":  # la NPU usa la RAM di sistema
                free = next((d.get("memory_free_mb") for d in devices if d["kind"] == "cpu"), None)
            p = Placement(device=dev["id"], kind=kind, possible=False, backend=allowed.get(kind), memory_free_mb=free)
            if kind not in allowed:
                p.reasons.append(f"{ENGINES[model.engine]['label']} non gira su {kind}")
                out.append(p)
                continue
            if dev.get("status") not in ("ok", "driver_error") or (dev.get("status") == "driver_error" and kind != "cuda"):
                p.reasons.append(f"dispositivo non utilizzabile: {dev.get('status_detail') or dev.get('status')}")
            elif dev.get("status") == "driver_error":
                p.reasons.append(f"avviso: {dev.get('status_detail')}")
            p.reasons += self._requirements(model, kind)
            need = self._memory_needed_mb(model, kind)
            if model.engine == "llama.cpp" and kind == "cuda":
                # i pesi in eccesso rispetto alla VRAM vanno in RAM (esperti MoE su CPU): conta la RAM di sistema
                vram = dev.get("memory_total_mb") or 0
                need = round(max(model.size_mb - vram * 0.9, 0) + 2048)
                cpu = next((d for d in devices if d["kind"] == "cpu"), {})
                p.memory_free_mb = cpu.get("memory_free_mb")
            p.memory_needed_mb = need
            if p.memory_free_mb is not None and need > p.memory_free_mb:
                p.reasons.append(f"memoria insufficiente: servono ~{need / 1024:.1f} GB, liberi {p.memory_free_mb / 1024:.1f} GB")
            blocking = [r for r in p.reasons if not r.startswith("avviso:")]
            p.possible = not blocking
            out.append(p)
        for kind in DEFAULT_ORDER[model.engine]:
            first = next((p for p in out if p.kind == kind and p.possible), None)
            if first:
                first.default = True
                break
        return out


    def plan_legacy_start(self, model_id: str, legacy_device: str, devices: List[Dict]) -> "LegacyPlan":
        """Le API vecchie (`/api/control/*`, app Android) avviano un modello su un device scritto alla vecchia.

        Comportamento storico conservato, ma ricavato dalle regole del catalogo invece che dal nome del modello:
        se sulla NPU non può girare (es. kernel mancanti) e la iGPU sì, si ripiega sulla iGPU spiegando perché;
        se la memoria non basta si rifiuta l'avvio (evita OOM che bloccano la macchina). Gli altri motivi non
        bloccano: il processo li riporterà da sé, come prima.
        """
        plan = LegacyPlan(device=(legacy_device or "gpu").lower())
        m = self.get(model_id)
        if m is None:  # modello non installato (es. scaricato al volo da `alveare serve`): niente da verificare
            return plan
        plan.layers = m.extra.get("layers") if isinstance(m.extra.get("layers"), int) else None
        kind = legacy_device_kind(m.engine, plan.device)
        by_kind = {}
        for p in self.placements(m, devices):
            by_kind.setdefault(p.kind, p)
        p = by_kind.get(kind)
        if p is None:
            return plan
        if kind == "npu" and not p.possible:
            alt = by_kind.get("igpu")
            if alt is not None and alt.possible:
                plan.device, p = "gpu", alt
                plan.notes.append(f"{m.id} non può girare sulla NPU ({'; '.join(by_kind['npu'].reasons)}): "
                                  "uso la iGPU")
        mem = [r for r in p.reasons if r.startswith("memoria insufficiente")]
        if mem:
            plan.error = f"{m.id} su {p.kind}: {mem[0]}. Ferma altri slot o chiudi qualche applicazione."
        return plan


@dataclass
class LegacyPlan:
    device: str  # nome vecchio ("npu", "gpu", "cpu") da passare a `alveare serve`
    notes: List[str] = field(default_factory=list)
    error: Optional[str] = None
    layers: Optional[int] = None


# --------------------------------------------------------------------------- compatibilità coi nomi vecchi

LEGACY_TO_KIND = {"npu": "npu", "cpu": "cpu", "vulkan": "igpu"}


def legacy_device_kind(engine: str, legacy: str) -> Optional[str]:
    """Il vecchio "gpu" significava cose diverse per engine: Vulkan per alveare/whisper, CUDA per Kokoro."""
    legacy = (legacy or "").lower()
    if legacy == "gpu":
        return {"kokoro": "cuda", "llama.cpp": "cuda"}.get(engine, "igpu")
    return LEGACY_TO_KIND.get(legacy, legacy or None)

"""Risultati dei benchmark dell'operaio (JSON scritti dall'harness), in sola lettura per la web UI.

La cartella si indica con `benchmarks.dir` in `.alveare_config.json`; senza, l'elenco è vuoto.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

_cache: Dict[str, tuple] = {}  # file -> (mtime, riga): stanno sul NAS e non cambiano più


def _num(v: Any) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _score(section: Any) -> Optional[str]:
    return section.get("score") if isinstance(section, dict) and isinstance(section.get("score"), str) else None


def _row(path: Path) -> Optional[Dict[str, Any]]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not data.get("model"):
        return None
    contexts = []
    for c in data.get("longctx") or []:
        if isinstance(c, dict) and _num(c.get("decode_tps")) is not None and isinstance(c.get("ctx"), int):
            needles = c.get("needles")
            contexts.append({"ctx": c["ctx"], "prefill_tps": _num(c.get("prefill_tps")), "decode_tps": _num(c["decode_tps"]),
                             "needles": needles if isinstance(needles, str) else None})
    row = {"id": path.stem, "model": str(data["model"]), "tag": str(data.get("tag") or ""),
           "started": str(data.get("started") or ""), "contexts": contexts,
           "tools": _score(data.get("tools")), "code": _score(data.get("code"))}
    return row if contexts or row["tools"] or row["code"] else None


def list_results(directory: Optional[str]) -> List[Dict[str, Any]]:
    """Le prove più recenti per prime; i file illeggibili o di altro formato si saltano."""
    if not directory:
        return []
    out = []
    try:
        files = list(Path(directory).expanduser().glob("*.json"))
    except OSError:
        return []
    for f in files:
        try:
            mtime = f.stat().st_mtime
            hit = _cache.get(str(f))
            row = hit[1] if hit and hit[0] == mtime else _row(f)
            _cache[str(f)] = (mtime, row)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
        if row:
            out.append(row)
    return sorted(out, key=lambda r: r["started"], reverse=True)

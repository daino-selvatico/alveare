#!/usr/bin/env python3
"""Esporta i contratti in docs/contracts/: `openapi.json` (solo /api/v1, operaio e deleghe) e `ws.schema.json`.

    python tools/export_contracts.py          # riscrive i file
    python tools/export_contracts.py --check  # esce con 1 se i file versionati non sono aggiornati

I messaggi WebSocket sono anche fra i componenti di openapi.json, così i tipi TypeScript si generano da un file solo.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "docs" / "contracts"
PREFIXES = ("/api/v1/", "/api/worker/", "/api/delegate", "/api/version")


def _clean(node: Any) -> Any:
    """I client devono ignorare i campi che non conoscono: il divieto serve solo ai test del server."""
    if isinstance(node, dict):
        return {k: _clean(v) for k, v in node.items() if not (k == "additionalProperties" and v is False)}
    if isinstance(node, list):
        return [_clean(v) for v in node]
    return node


def ws_schemas(ref_template: str) -> Dict[str, Any]:
    from pydantic import TypeAdapter
    from runtime.py.contracts import WS_MESSAGES
    out: Dict[str, Any] = {}
    for name, union in WS_MESSAGES.items():
        s = TypeAdapter(union).json_schema(ref_template=ref_template)
        out.update(s.pop("$defs", {}))
        out[name] = {"title": name, **s}
    return _clean(out)


def _refs(node: Any, found: set) -> set:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str):
            found.add(ref.rsplit("/", 1)[-1])
        for v in node.values():
            _refs(v, found)
    elif isinstance(node, list):
        for v in node:
            _refs(v, found)
    return found


def build() -> Dict[str, Any]:
    from runtime.py.control_server import app
    full = app.openapi()
    paths = {p: v for p, v in full["paths"].items() if p.startswith(PREFIXES)}
    schemas = full["components"]["schemas"]
    keep, todo = set(), _refs(paths, set())
    while todo:
        name = todo.pop()
        if name not in keep:
            keep.add(name)
            todo |= _refs(schemas[name], set())
    components = {n: schemas[n] for n in keep}
    components.update(ws_schemas("#/components/schemas/{model}"))
    return {"openapi.json": _clean({"openapi": full["openapi"],
                                    "info": {"title": "Alveare API", "version": "v1"},
                                    "paths": paths, "components": {"schemas": components}}),
            "ws.schema.json": {"$schema": "https://json-schema.org/draft/2020-12/schema",
                               "$defs": ws_schemas("#/$defs/{model}")}}


def render(obj: Any) -> str:
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    stale = []
    for name, obj in build().items():
        path, text = OUT / name, render(obj)
        if args.check:
            if not path.exists() or path.read_text() != text:
                stale.append(name)
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    if stale:
        print(f"Contratti non aggiornati: {', '.join(stale)}. Esegui: python tools/export_contracts.py "
              "&& npm --prefix frontend run gen:api", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

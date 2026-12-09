#!/usr/bin/env python3
"""Weight-buffer format shared by the gemv and gemm NPU kernels.

The batched gemm (prefill) reads the SAME resident weight buffers that the
runtime creates for the gemv of the same (N, K) shape (runtime/cpp/src/npu.cpp,
create_gemv_weight / run_gemm). Both kernels must therefore be compiled for the
same Q4 block size (`qblk`: 20 = padded, 18 = no pad, v4 default). Rules:

  * gemv and gemm of one shape are compiled together, or not at all;
  * an artifact on disk is reused only if the format recorded when it was
    compiled (a `<name>.format.json` sidecar) equals the format wanted now:
    a missing sidecar means "unknown", so the pair is recompiled;
  * the final manifest is checked: every gemm has a gemv of its shape with
    the same qblk, and every entry matches the format its artifact was built with.

No IRON / NPU imports here, so CI and a plain shell can run the check:

    python tools/kernel_format.py kernels/build/manifest.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# What the runtime assumes when a manifest entry has no "qblk" (npu.cpp).
DEFAULT_QBLK = 20
MATMUL_KINDS = ("gemv", "gemm")


def entry_qblk(e: dict) -> int:
    return int(e.get("qblk", DEFAULT_QBLK))


def artifact_name(e: dict) -> str | None:
    """Per-shape artifact name (independent of a shared gemv context xclbin)."""
    kind = e.get("kind")
    if kind == "gemv":
        return f"gemv_{e['N']}x{e['K']}"
    if kind == "gemm":
        return f"gemm_{e['N']}x{e['K']}_b{e['B']}"
    return None


def _sidecar(out: Path, name: str) -> Path:
    return out / f"{name}.format.json"


def read_format(out: Path, name: str) -> dict | None:
    """Format recorded when `name` was compiled, or None if unknown."""
    p = _sidecar(out, name)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def write_format(out: Path, name: str, fmt: dict) -> None:
    _sidecar(out, name).write_text(json.dumps(fmt, sort_keys=True) + "\n")


def is_current(out: Path, name: str, fmt: dict) -> bool:
    """True if the xclbin/insts of `name` exist and were built with `fmt`."""
    have = (out / f"{name}.xclbin").exists() and (out / f"{name}.insts").exists()
    return have and read_format(out, name) == fmt


def plan_pair(out: Path, N: int, K: int, B: int, gemv_fmt: dict, gemm_fmt: dict,
              force: bool, with_gemm: bool) -> bool:
    """Whether the gemv/gemm pair of (N, K) must be (re)compiled.

    One decision for both kernels: if either is missing, stale or of unknown
    format (or --force), both are rebuilt, so they always share a format."""
    if force:
        return True
    if not is_current(out, f"gemv_{N}x{K}", gemv_fmt):
        return True
    return with_gemm and not is_current(out, f"gemm_{N}x{K}_b{B}", gemm_fmt)


def apply_recorded_formats(entries: list[dict], out: Path) -> None:
    """Make recovered gemv/gemm entries carry the qblk they were compiled with.

    Entries recovered from an old manifest or from xclbin filenames may carry a
    qblk that does not describe the artifact; the sidecar is the truth."""
    for e in entries:
        name = artifact_name(e)
        if name is None:
            continue
        fmt = read_format(out, name)
        if fmt and "qblk" in fmt:
            e["qblk"] = int(fmt["qblk"])
        if fmt is not None and e.get("kind") == "gemm":
            # x/y layout of the gemm (runtime tiles x and untiles y for "v2")
            if fmt.get("layout"):
                e["layout"] = fmt["layout"]
            else:
                e.pop("layout", None)


def drop_unpaired_gemm(entries: list[dict]) -> list[str]:
    """Remove gemm entries whose gemv has a different qblk (used with --no-gemm).

    Returns the dropped artifact names. The runtime then uses the per-token gemv
    path for those shapes instead of a gemm reading the wrong stride."""
    gemv = {(e["N"], e["K"]): entry_qblk(e) for e in entries if e.get("kind") == "gemv"}
    dropped, keep = [], []
    for e in entries:
        if e.get("kind") == "gemm":
            q = gemv.get((e["N"], e["K"]))
            if q is not None and q != entry_qblk(e):
                dropped.append(artifact_name(e))
                continue
        keep.append(e)
    entries[:] = keep
    return dropped


def check_manifest(manifest: dict, out: Path | None = None) -> list[str]:
    """Errors that would make a gemm read its gemv's weights with the wrong stride.

    The constraint is per shape: kernels of different shapes (e.g. another
    model kept in a superset manifest) may use different formats, since each
    shape has its own resident weights. With `out`, also compare each entry to
    the format recorded when its artifact was compiled."""
    errors: list[str] = []
    kernels = [e for e in manifest.get("kernels", []) if e.get("kind") in MATMUL_KINDS]

    gemv = {(e["N"], e["K"]): e for e in kernels if e["kind"] == "gemv"}
    for e in kernels:
        if e["kind"] != "gemm":
            continue
        v = gemv.get((e["N"], e["K"]))
        if v is None:
            errors.append(f"{artifact_name(e)}: no gemv {e['N']}x{e['K']} (the gemm reads its weights)")
        elif entry_qblk(v) != entry_qblk(e):
            errors.append(f"{artifact_name(e)}: qblk {entry_qblk(e)} but gemv "
                          f"{e['N']}x{e['K']} has qblk {entry_qblk(v)}")

    if out is not None:
        for e in kernels:
            fmt = read_format(out, artifact_name(e))
            if fmt and "qblk" in fmt and int(fmt["qblk"]) != entry_qblk(e):
                errors.append(f"{artifact_name(e)}: manifest says qblk {entry_qblk(e)} but it "
                              f"was compiled with qblk {fmt['qblk']}")
    return errors


def formats_summary(manifest: dict) -> dict[int, int]:
    """qblk -> number of gemv/gemm kernels (informative: mixing across shapes is allowed)."""
    counts: dict[int, int] = {}
    for e in manifest.get("kernels", []):
        if e.get("kind") in MATMUL_KINDS:
            counts[entry_qblk(e)] = counts.get(entry_qblk(e), 0) + 1
    return counts


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python tools/kernel_format.py <kernels/build/manifest.json>", file=sys.stderr)
        return 2
    path = Path(argv[0])
    manifest = json.loads(path.read_text())
    errors = check_manifest(manifest, path.parent)
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    if errors:
        print("Rebuild gemv and gemm together: python tools/build_kernels.py "
              "--weights-dir <weights> --out <dir> --force", file=sys.stderr)
        return 1
    summary = ", ".join(f"qblk {q}: {n}" for q, n in sorted(formats_summary(manifest).items()))
    print(f"OK: every gemm shares its gemv's weight format ({summary or 'no gemv/gemm'})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

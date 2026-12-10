#!/usr/bin/env python3
"""
Phase P1 — AOT kernel harvester for the C++ runtime.

Enumerates every distinct matmul shape a model actually invokes, compiles each
once via the existing IRON designs (no MLIR duplication), and emits a manifest
the C++ runtime loads at startup.

Discovery: dump_p0.py proved the AOT API —
    gemv_q_npu.specialize(N=, K=, m=, k_tile=).compile(xclbin_path=, inst_path=)
We reuse it here for every shape, and the analogous call for gemm_q_npu.

Shapes are read from the *actual* packed weight files on disk (not hardcoded),
so this stays correct across models. A packed weight of logical shape (N, K) is
stored on disk as (N, K/32 * 20) uint8 (Q4_0, 20 bytes/block of 32).

Run on a machine with the mlir-aie / IRON toolchain and the NPU present:
    python tools/build_kernels.py --weights-dir quantized_weights --out kernels/build

Output:
    kernels/build/<name>_<N>x<K>[_bB].xclbin
    kernels/build/<name>_<N>x<K>[_bB].insts
    kernels/build/<name>_<N>x<K>[_bB].format.json (gemv/gemm: weight format it was built with)
    kernels/build/manifest.json (merges all compiled & existing kernels)

gemv and gemm share the resident weight buffers, so they are always compiled
TOGETHER with the same Q4 block size (see tools/kernel_format.py). A pair is
reused only if both artifacts exist and were built with the current format;
otherwise both are recompiled. The manifest is written only if the format check
passes. Check an existing build without the toolchain:
    python tools/kernel_format.py kernels/build/manifest.json
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from kernels.gemv_q.gemv_q import gemv_q_npu
from kernels.gemm_q.gemm_q import gemm_q_npu
from kernels.gemm_q.gemm_ws import gemm_ws_npu

from kernels.ffn_fused.ffn_fused import ffn_fused_npu
import kernel_format  # tools/, the script's own directory (no NPU imports)

M = 32          # kernel row tile (fixed in the IRON designs)
K_TILE = 256    # kernel K tile (fixed in the IRON designs)

# The standard GEMV/GEMM projections. FFN is handled separately as a fused block.
PROJECTIONS = ["attn_q", "attn_k", "attn_v", "attn_output"]


def n_cores_for(N: int) -> int:
    """Mirror the core-count heuristic in gemv_q.py / gemm_q.py."""
    if N % (8 * M) == 0:
        return 8
    if N % (4 * M) == 0:
        return 4
    if N % (2 * M) == 0:
        return 2
    return 1


def ffn_n_cores_for(I: int, m_I: int = M) -> int:
    """Mirror the core-count heuristic in ffn_fused.py."""
    for n in (32, 16, 8, 4, 2):
        if I % (n * m_I) == 0:
            return n
    return 1


def ffn_m_I(I: int) -> int:
    """Row tile of the fused FFN. m_I=64 gives every `down` row 2 Q4 blocks, so
    the v4 core loop amortizes its per-row reduce (4096x16384: 5.07 -> 4.10 ms,
    2560x10240: 2.27 -> 1.73 ms, same error); 128 does not fit L1. The runtime
    reads m_I from the manifest and packs the weights accordingly.

    Opt-in (ALVEARE_FFN_MI=64): in the real 12B decode the v4 FFN already runs at
    ~40 GB/s (DMA-bound), so m_I=64 measured no end-to-end gain (151 vs 152 ms)."""
    want = int(os.environ.get("ALVEARE_FFN_MI", M))
    return want if want != M and I % (32 * want) == 0 else M


def kernel_key(e: dict) -> tuple:
    kind = e.get("kind")
    if kind == "gemv":
        return ("gemv", e.get("N"), e.get("K"))
    elif kind == "gemm":
        return ("gemm", e.get("B"), e.get("N"), e.get("K"))
    elif kind == "ffn_fused":
        return ("ffn_fused", e.get("H"), e.get("I"), e.get("activation"))
    return (kind, e.get("xclbin"))


def parse_xclbin_filename(xclbin_path: Path) -> dict | None:
    fname = xclbin_path.name
    insts_path = xclbin_path.with_suffix(".insts")
    if not insts_path.exists():
        return None

    m = re.match(r"^gemv_(\d+)x(\d+)\.xclbin$", fname)
    if m:
        N, K = int(m.group(1)), int(m.group(2))
        return {
            "kind": "gemv", "N": N, "K": K, "m": M, "k_tile": K_TILE,
            "n_cores": n_cores_for(N),
            "xclbin": fname, "insts": insts_path.name
        }
    m = re.match(r"^gemm_(\d+)x(\d+)_b(\d+)\.xclbin$", fname)
    if m:
        N, K, B = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return {
            "kind": "gemm", "B": B, "N": N, "K": K, "m": M, "k_tile": K_TILE,
            "n_cores": n_cores_for(N),
            "xclbin": fname, "insts": insts_path.name
        }
    # m_I != 32 is encoded in the filename ("_m64") because the runtime packs the
    # FFN weights by it: recovering a manifest with the wrong m_I gives garbage.
    m = re.match(r"^ffn_fused_(\d+)x(\d+)_([a-zA-Z]+)(?:_m(\d+))?\.xclbin$", fname)
    if m:
        H, I, act = int(m.group(1)), int(m.group(2)), m.group(3)
        m_I = int(m.group(4)) if m.group(4) else M
        return {
            "kind": "ffn_fused", "H": H, "I": I, "m_I": m_I, "k_tile": K_TILE,
            "activation": act, "n_cores": ffn_n_cores_for(I, m_I),
            "xclbin": fname, "insts": insts_path.name
        }
    return None


def packed_shape_to_logical(path: Path) -> tuple[int, int]:
    """(N, K/32*20) uint8 on disk -> logical (N, K)."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, _fortran, _dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, _fortran, _dtype = np.lib.format.read_array_header_2_0(f)
        else:
            raise ValueError(f"{path}: unsupported .npy version {version}")
    N, packed = shape
    assert packed % 20 == 0, f"{path}: packed dim {packed} not a multiple of 20"
    K = (packed // 20) * 32
    return int(N), int(K)


def enumerate_shapes(weights_dir: Path, num_layers: int, model_type: str = "") -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    gemv_shapes: set[tuple[int, int]] = set()
    ffn_shapes: set[tuple[int, int]] = set()
    
    if "whisper" in model_type.lower() or "whisper" in str(weights_dir).lower():
        # Whisper Base architecture shapes:
        # Hidden dimension: 512, FFN intermediate: 2048
        gemv_shapes.add((512, 512))    # Attention Q, K, V, Out
        gemv_shapes.add((1536, 512))   # Fused QKV (512*3, 512)
        gemv_shapes.add((2048, 512))   # FFN Up
        gemv_shapes.add((512, 2048))   # FFN Down
        ffn_shapes.add((512, 2048))    # FFN fused
        return gemv_shapes, ffn_shapes

    for l in range(num_layers):
        for proj in PROJECTIONS:
            p = weights_dir / f"blk.{l}.{proj}.weight_packed.npy"
            if p.exists():
                gemv_shapes.add(packed_shape_to_logical(p))

        # gemma4 fuses Q/K/V into one gemv at runtime, so the concatenated
        # output shape (N_q + N_k + N_v, K) also needs a kernel.
        pq = weights_dir / f"blk.{l}.attn_q.weight_packed.npy"
        pk = weights_dir / f"blk.{l}.attn_k.weight_packed.npy"
        pv = weights_dir / f"blk.{l}.attn_v.weight_packed.npy"
        is_g4 = ("gemma4" in model_type or "gemma-4" in model_type or model_type == "e4b")
        if is_g4 and pq.exists():
            nq, K = packed_shape_to_logical(pq)
            if pk.exists():
                nk, _ = packed_shape_to_logical(pk)
                is_sliding = (l + 1) % 6 != 0
                if is_sliding and pv.exists():
                    nv, _ = packed_shape_to_logical(pv)
                    gemv_shapes.add((nq + nk + nv, K))
                else:
                    gemv_shapes.add((nq + nk, K))
            else:
                # Shared-KV layers (layers 24-41 in 12B) only have Q projection
                gemv_shapes.add((nq, K))

        # Handle FFN shapes for fusion. We read the gate projection to get (I, H).
        p_gate = weights_dir / f"blk.{l}.ffn_gate.weight_packed.npy"
        if p_gate.exists():
            I, H = packed_shape_to_logical(p_gate)
            ffn_shapes.add((H, I))
            
    lm = weights_dir / "lm_head_packed.npy"
    if lm.exists():
        # LM head is chunked to MAX_N=16384 along N in run_gemv_npu
        _, K = packed_shape_to_logical(lm)
        gemv_shapes.add((16384, K))
        
    return gemv_shapes, ffn_shapes


def gemv_tiling(N: int, K: int) -> tuple[int, int, int]:
    """(m, k_tile, n_cores) for the v4 gemv core loop.

    The v4 kernel (kernels/gemv_q/gemv_q_v4.cc) is ~15 bundles per 32 weights, so
    per-call/per-row overheads now matter: a bigger k_tile amortizes them
    (16384x4096: k256 1852 us -> k1024 1032 us). m=16 keeps the 4-row memtile
    split and the L1 double-buffers small (16 x 1280 x 20/32 = 12.8 KB). The host
    weight layout is row-major regardless of (m, k_tile), so this is xclbin-only.
    """
    for m in (16, 32):
        if N % (32 * m) == 0:
            for kt in (1280, 1024, 512, 256):
                if K % kt == 0:
                    return m, kt, 32
    return M, K_TILE, n_cores_for(N)   # legacy fallback (<=8 cores)


def gemv_qblk() -> int:
    """Bytes per 32-weight Q4 block in the device weight buffers (gemv + gemm).

    18 (no pad) with the v4 kernels: -10% DMA traffic on a bandwidth-bound
    decode; the runtime drops the pad on upload. Legacy gemv source -> 20.
    Override with ALVEARE_GEMV_QBLK."""
    if os.environ.get("ALVEARE_GEMV_SRC", "gemv_q_v4.cc") != "gemv_q_v4.cc":
        return 20
    return int(os.environ.get("ALVEARE_GEMV_QBLK", "18"))


def gemv_format() -> dict:
    """Weight format of the gemv kernels this run builds (recorded per artifact)."""
    legacy = os.environ.get("ALVEARE_GEMV_SRC", "gemv_q_v4.cc") != "gemv_q_v4.cc"
    return {"qblk": gemv_qblk(), "core": "legacy" if legacy else "v4"}


GEMM_V2_M = 16   # row tile of the 32-core v2 gemm (kernels/gemm_q/gemm_q_v2.cc)


def gemm_layout(N: int, B: int) -> str:
    """"v2" (32 cores, host-tiled x/y, kernels/gemm_q/gemm_q_v2.cc) when the shape
    allows it, else "legacy" (8 cores). Override with ALVEARE_GEMM_LAYOUT=legacy."""
    if os.environ.get("ALVEARE_GEMM_LAYOUT", "v2") == "legacy":
        return "legacy"
    return "v2" if (N % (32 * GEMM_V2_M) == 0 and B % 8 == 0) else "legacy"


def gemm_format(N: int = 0, B: int = 16) -> dict:
    """Weight format + x/y layout of the gemm this run builds for (N, B)."""
    fmt = {"qblk": gemv_qblk()}
    if N and gemm_layout(N, B) == "v2":
        fmt["layout"] = "v2"
    return fmt


def _fresh_prj(xclbin: Path) -> None:
    """Drop the `<name>.prj` scratch dir before an explicit-path compile.

    IRON reuses any `.o` it finds there (compile_external_kernel skips the
    compile when the object exists), so a rebuild after a kernel-source change
    would silently link the OLD core program into the new dataflow."""
    shutil.rmtree(xclbin.with_suffix(".prj"), ignore_errors=True)


def compile_gemv(N: int, K: int, out: Path, build: bool) -> dict:
    """Entry for gemv (N, K); compiles it when `build` (decided per gemv/gemm pair)."""
    name = f"gemv_{N}x{K}"
    xclbin = out / f"{name}.xclbin"
    insts = out / f"{name}.insts"
    m, kt, nc = gemv_tiling(N, K)
    # v4 reads 18-byte Q4 blocks (the runtime drops the 2 pad bytes on upload):
    # -10% DMA traffic for a bandwidth-bound kernel. Legacy source -> 20.
    legacy = os.environ.get("ALVEARE_GEMV_SRC", "gemv_q_v4.cc") != "gemv_q_v4.cc"
    qblk = gemv_qblk()
    os.environ["ALVEARE_GEMV_QBLK"] = str(qblk)   # read by gemv_q_npu at compile time
    entry = {"kind": "gemv", "N": N, "K": K, "m": m, "k_tile": kt,
             "n_cores": nc, "core": "legacy" if legacy else "v4", "qblk": qblk,
             "xclbin": xclbin.name, "insts": insts.name}
    # Runtime-N (32-core v4 path): the core programs no longer depend on N, so
    # every gemv with the same (K, m, k_tile, qblk) has an identical device config
    # and can share ONE xclbin / hardware context; only the insts differ. The
    # runtime then switches between those shapes with no ~2.5-3.5 ms context swap.
    runtime_n = (not legacy and nc == 32
                 and os.environ.get("ALVEARE_GEMV_RUNTIME_N", "1") == "1")
    if runtime_n:
        os.environ["ALVEARE_GEMV_RUNTIME_N"] = "1"
    if not build:
        print(f"Reusing {name} (built with {gemv_format()})")
    else:
        kernel_format.write_format(out, name, {})   # unknown until the compile succeeds
        _fresh_prj(xclbin)
        gemv_q_npu.specialize(N=N, K=K, m=m, k_tile=kt).compile(
            xclbin_path=str(xclbin), inst_path=str(insts))
        kernel_format.write_format(out, name, gemv_format())
    if runtime_n:
        _share_gemv_context(entry, xclbin, out, f"gemv_ctx_k{K}_m{m}_kt{kt}_q{qblk}.xclbin")
    return entry


def _device_config_signature(xclbin: Path) -> str | None:
    """Hash of everything that configures the array (PDI + CDOs), or None."""
    import hashlib
    prj = xclbin.with_suffix(".prj")
    parts = ["main.pdi", "main_aie_cdo_elfs.bin", "main_aie_cdo_init.bin",
             "main_aie_cdo_enable.bin"]
    h = hashlib.sha256()
    for f in parts:
        fp = prj / f
        if not fp.exists():
            return None
        h.update(fp.read_bytes())
    return h.hexdigest()


def _share_gemv_context(entry: dict, xclbin: Path, out: Path, canon_name: str) -> None:
    """Point `entry` at a shared xclbin when its device config is identical.

    Verified, not assumed: the PDI/CDO hash of this build must equal the one
    recorded for the shared xclbin (gemv_ctx.json); otherwise the entry keeps
    its own xclbin (and its own hardware context)."""
    reg_path = out / "gemv_ctx.json"
    reg = json.loads(reg_path.read_text()) if reg_path.exists() else {}
    sig = _device_config_signature(xclbin)
    canon = out / canon_name
    if sig is None:
        # Reused insts (nothing compiled now): they were verified against the
        # shared xclbin when they were built.
        if not xclbin.exists() and canon.exists() and canon_name in reg:
            entry["xclbin"] = canon_name
        return
    if canon_name not in reg or not canon.exists():
        shutil.copy(xclbin, canon)
        reg[canon_name] = sig
        reg_path.write_text(json.dumps(reg, indent=1))
    if reg[canon_name] == sig:
        entry["xclbin"] = canon_name
    else:
        print(f"[runtime-N] {xclbin.name}: device config differs from {canon_name}; not shared")


# --- MoE models (gemma-4-26B-A4B): one "flex" gemv for every shape ----------
# The flex gemv (kernels/gemv_q/gemv_q.py, ALVEARE_GEMV_FLEX) takes N and K at
# runtime: the core computes one (m-tile, k_tile chunk) partial per pass and the
# host sums the K/k_tile partials. Every shape then shares ONE xclbin / hardware
# context (a switch costs ~3.5 ms and a MoE layer would need several). The
# runtime pads each logical (N, K) up to the (32*m, k_tile) grid.
FLEX_M = 16
FLEX_K_TILE = 704      # divides 704, 2112, 2816 (26B-A4B); attn-out 4096/8192 pad by ~3%
FLEX_LM_HEAD_N = 16384  # LM head row-tile (runtime/cpp/src/weights.cpp)


def flex_pad(N: int, K: int, m: int = FLEX_M, k_tile: int = FLEX_K_TILE) -> tuple[int, int]:
    gn = 32 * m
    return (-(-N // gn) * gn, -(-K // k_tile) * k_tile)


def moe_flex_shapes(cfg: dict) -> list[tuple[int, int]]:
    """Padded (N, K) of every gemv a gemma-4 MoE model runs (decode path)."""
    H = cfg["hidden_size"]
    I = cfg["intermediate_size"]
    Ie = cfg["moe_intermediate_size"]
    nh, hd, hdg = cfg["num_attention_heads"], cfg["head_dim"], cfg.get("head_dim_global", cfg["head_dim"])
    kv, kvg = cfg["num_key_value_heads"], cfg.get("num_key_value_heads_global", 1)
    logical = {
        (nh * hd + 2 * kv * hd, H),           # fused q+k+v (sliding)
        (nh * hdg + kvg * hdg, H),            # fused q+k (global: V = K)
        (nh * hd, H), (nh * hdg, H),          # q (sliding, global)
        (kv * hd, H), (kvg * hdg, H),         # k / v
        (H, nh * hd), (H, nh * hdg),          # attn out
        (I, H), (H, I),                       # shared expert gate/up, down
        (2 * Ie, H), (H, Ie),                 # routed experts gate_up, down
        (FLEX_LM_HEAD_N, H),                  # LM head tiles
    }
    return sorted({flex_pad(N, K) for N, K in logical})


def compile_gemv_flex(N: int, K: int, out: Path, build: bool) -> dict:
    name = f"gemvflex_{N}x{K}"
    xclbin = out / f"{name}.xclbin"
    insts = out / f"{name}.insts"
    entry = {"kind": "gemv", "N": N, "K": K, "m": FLEX_M, "k_tile": FLEX_K_TILE,
             "n_cores": 32, "core": "v4", "qblk": 18, "flex": True, "wlayout": "unit",
             "xclbin": xclbin.name, "insts": insts.name}
    os.environ.update(ALVEARE_GEMV_FLEX="1", ALVEARE_GEMV_RUNTIME_N="1", ALVEARE_GEMV_QBLK="18")
    try:
        if build:
            _fresh_prj(xclbin)
            gemv_q_npu.specialize(N=N, K=K, m=FLEX_M, k_tile=FLEX_K_TILE).compile(
                xclbin_path=str(xclbin), inst_path=str(insts))
        _share_gemv_context(entry, xclbin, out, f"gemv_flex_m{FLEX_M}_kt{FLEX_K_TILE}_q18.xclbin")
    finally:
        os.environ.pop("ALVEARE_GEMV_FLEX", None)
    if entry["xclbin"] == xclbin.name:
        raise SystemExit(f"{name}: device config differs from the shared flex xclbin")
    xclbin.unlink(missing_ok=True)   # the entry points at the shared one
    return entry


FLEX_GEMM_B = 16   # rows per flex gemm run (prefill); the runtime pads a job's rows to it
# Decode MoE: up to FLEX_SEGS experts of a token in one launch ("gemv_segs"). 6 or
# more compiled, but the 6-segment run never completed on the NPU (shim BDs).
FLEX_SEGS = 5


def moe_expert_shapes(cfg: dict) -> list[tuple[int, int]]:
    """Padded (N, K) of the routed experts' gate_up and down (the shared expert
    runs as tiles of these shapes in the same calls)."""
    H, Ie = cfg["hidden_size"], cfg["moe_intermediate_size"]
    return sorted({flex_pad(2 * Ie, H), flex_pad(H, Ie)})


def compile_gemv_segs(N: int, K: int, segs: int, out: Path, build: bool) -> dict:
    """Insts that run `segs` pooled weights of a flex shape in one launch; the
    runtime rewrites their weight offsets per launch. Same xclbin as the flex gemv."""
    name = f"gemvflexs{segs}_{N}x{K}"
    xclbin = out / f"{name}.xclbin"
    insts = out / f"{name}.insts"
    entry = {"kind": "gemv_segs", "B": segs, "N": N, "K": K, "m": FLEX_M, "k_tile": FLEX_K_TILE,
             "n_cores": 32, "core": "v4", "qblk": 18, "flex": True, "wlayout": "unit",
             "xclbin": xclbin.name, "insts": insts.name}
    env = dict(ALVEARE_GEMV_FLEX="1", ALVEARE_GEMV_RUNTIME_N="1", ALVEARE_GEMV_QBLK="18",
               ALVEARE_GEMV_FLEX_SEGS=str(segs))
    os.environ.update(env)
    try:
        if build:
            _fresh_prj(xclbin)
            gemv_q_npu.specialize(N=N, K=K, m=FLEX_M, k_tile=FLEX_K_TILE).compile(
                xclbin_path=str(xclbin), inst_path=str(insts))
        _share_gemv_context(entry, xclbin, out, f"gemv_flex_m{FLEX_M}_kt{FLEX_K_TILE}_q18.xclbin")
    finally:
        for k in env:
            os.environ.pop(k, None)
    if entry["xclbin"] == xclbin.name:
        raise SystemExit(f"{name}: device config differs from the shared flex xclbin")
    xclbin.unlink(missing_ok=True)
    return entry


def compile_gemm_flex(N: int, K: int, out: Path, build: bool) -> dict:
    """Prefill twin of compile_gemv_flex: the 32-core v2 gemm in flex mode
    (kernels/gemm_q/gemm_q.py, ALVEARE_GEMM_FLEX) on the same padded flex weights."""
    name = f"gemmflex_{N}x{K}_b{FLEX_GEMM_B}"
    xclbin = out / f"{name}.xclbin"
    insts = out / f"{name}.insts"
    canon_name = f"gemm_flex_m{FLEX_M}_b{FLEX_GEMM_B}_kt{FLEX_K_TILE}_q18.xclbin"
    entry = {"kind": "gemm", "B": FLEX_GEMM_B, "N": N, "K": K, "m": FLEX_M, "k_tile": FLEX_K_TILE,
             "n_cores": 32, "qblk": 18, "layout": "v2", "flex": True, "wlayout": "unit",
             "xclbin": xclbin.name, "insts": insts.name}
    env = dict(ALVEARE_GEMM_FLEX="1", ALVEARE_GEMM_V2="1", ALVEARE_GEMM_QBLK="18")
    os.environ.update(env)
    try:
        if build:
            _fresh_prj(xclbin)
            gemm_q_npu.specialize(B=FLEX_GEMM_B, N=N, K=K, m=FLEX_M, k_tile=FLEX_K_TILE).compile(
                xclbin_path=str(xclbin), inst_path=str(insts))
        _share_gemv_context(entry, xclbin, out, canon_name)
    finally:
        for k in env:
            os.environ.pop(k, None)
    if entry["xclbin"] == xclbin.name:
        raise SystemExit(f"{name}: device config differs from the shared flex gemm xclbin")
    xclbin.unlink(missing_ok=True)
    return entry


GEMM_WS_NRB = 4    # 16-row blocks per weight-stationary launch (64 rows; 8 overflows L1)


def compile_gemm_ws(N: int, K: int, out: Path, build: bool) -> dict:
    """Weight-stationary gemm for many rows (kernels/gemm_q/gemm_ws.py) on the flex
    weights: each core dequantizes its weight tile once per 64 rows and sums K
    itself. kt comes at runtime, so every shape shares one xclbin."""
    name = f"gemmws_{N}x{K}_r{GEMM_WS_NRB}"
    xclbin = out / f"{name}.xclbin"
    insts = out / f"{name}.insts"
    canon_name = f"gemm_ws_m{FLEX_M}_r{16 * GEMM_WS_NRB}_q18.xclbin"
    entry = {"kind": "gemm_ws", "B": 16 * GEMM_WS_NRB, "N": N, "K": K, "m": FLEX_M, "k_tile": FLEX_K_TILE,
             "n_cores": 32, "qblk": 18, "flex": True, "wlayout": "unit",
             "xclbin": xclbin.name, "insts": insts.name}
    if build:
        _fresh_prj(xclbin)
        gemm_ws_npu.specialize(N=N, K=K, m=FLEX_M, k_tile=FLEX_K_TILE, nrb=GEMM_WS_NRB).compile(
            xclbin_path=str(xclbin), inst_path=str(insts))
    _share_gemv_context(entry, xclbin, out, canon_name)
    if entry["xclbin"] == xclbin.name:
        raise SystemExit(f"{name}: device config differs from the shared gemm_ws xclbin")
    xclbin.unlink(missing_ok=True)
    return entry


def build_moe(cfg: dict, args) -> None:
    shapes = moe_flex_shapes(cfg)
    print(f"MoE model: {len(shapes)} flex gemv shapes (m={FLEX_M}, k_tile={FLEX_K_TILE}), one context")
    entries = []
    for N, K in shapes:
        insts = args.out / f"gemvflex_{N}x{K}.insts"
        canon = args.out / f"gemv_flex_m{FLEX_M}_kt{FLEX_K_TILE}_q18.xclbin"
        build = args.force or not insts.exists() or not canon.exists()
        print(f"{'Compiling' if build else 'Reusing'} flex gemv {N}x{K} ...")
        entries.append(compile_gemv_flex(N, K, args.out, build))
    for N, K in shapes:
        if N == flex_pad(FLEX_LM_HEAD_N, K)[0]:
            continue   # the LM head runs once per prompt (last row): gemv only
        insts = args.out / f"gemmflex_{N}x{K}_b{FLEX_GEMM_B}.insts"
        canon = args.out / f"gemm_flex_m{FLEX_M}_b{FLEX_GEMM_B}_kt{FLEX_K_TILE}_q18.xclbin"
        build = args.force or not insts.exists() or not canon.exists()
        print(f"{'Compiling' if build else 'Reusing'} flex gemm {N}x{K} ...")
        entries.append(compile_gemm_flex(N, K, args.out, build))
    for N, K in shapes:
        if N == flex_pad(FLEX_LM_HEAD_N, K)[0]:
            continue
        # Weight-stationary gemm (64 rows per launch, K summed on the cores): the
        # prefill uses it when a call has enough rows; the flex gemm stays as the
        # fallback. 1423-token prefill: 40 -> 28 s.
        insts = args.out / f"gemmws_{N}x{K}_r{GEMM_WS_NRB}.insts"
        canon = args.out / f"gemm_ws_m{FLEX_M}_r{16 * GEMM_WS_NRB}_q18.xclbin"
        build = args.force or not insts.exists() or not canon.exists()
        print(f"{'Compiling' if build else 'Reusing'} weight-stationary gemm {N}x{K} ...")
        entries.append(compile_gemm_ws(N, K, args.out, build))
    for N, K in moe_expert_shapes(cfg):
        for segs in range(2, FLEX_SEGS + 1):
            insts = args.out / f"gemvflexs{segs}_{N}x{K}.insts"
            canon = args.out / f"gemv_flex_m{FLEX_M}_kt{FLEX_K_TILE}_q18.xclbin"
            build = args.force or not insts.exists() or not canon.exists()
            print(f"{'Compiling' if build else 'Reusing'} flex gemv {N}x{K}, {segs} experts per launch ...")
            entries.append(compile_gemv_segs(N, K, segs, args.out, build))
    manifest = {"model_type": cfg.get("model_type"), "num_hidden_layers": cfg["num_hidden_layers"],
                "kernel_name": "MLIR_AIE", "opcode": 3, "kernels": entries}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote {args.out / 'manifest.json'} with {len(entries)} flex kernels (gemv, gemv_segs, gemm, gemm_ws).")


# Whisper output projection: the vocabulary runs as WHISPER_VOCAB_TILES equal row
# tiles (one flex gemv call with the tiles as separate weights; a single 52k-row
# kernel does not lower).
WHISPER_VOCAB_TILES = 4


def whisper_flex_shapes(d_model: int, ffn: int, vocab: int) -> tuple[list, list]:
    """(gemv shapes, gemm shapes), padded, of a Whisper model on the flex kernels
    (runtime/py/whisper_npu.py): attention projections, fc1, fc2 (gemv + gemm:
    the encoder runs 1500 rows), and the vocabulary tiles (gemv only)."""
    layer = sorted({flex_pad(d_model, d_model), flex_pad(ffn, d_model), flex_pad(d_model, ffn)})
    tile = -(-vocab // WHISPER_VOCAB_TILES)
    return sorted(set(layer) | {flex_pad(tile, d_model)}), layer


def build_whisper_flex(spec: str, out: Path, force: bool) -> None:
    d_model, ffn, vocab = (int(v) for v in spec.split(":"))
    gemv, gemm = whisper_flex_shapes(d_model, ffn, vocab)
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for N, K in gemv:
        insts = out / f"gemvflex_{N}x{K}.insts"
        canon = out / f"gemv_flex_m{FLEX_M}_kt{FLEX_K_TILE}_q18.xclbin"
        build = force or not insts.exists() or not canon.exists()
        print(f"{'Compiling' if build else 'Reusing'} flex gemv {N}x{K} ...")
        entries.append(compile_gemv_flex(N, K, out, build))
    for N, K in gemm:
        insts = out / f"gemmflex_{N}x{K}_b{FLEX_GEMM_B}.insts"
        canon = out / f"gemm_flex_m{FLEX_M}_b{FLEX_GEMM_B}_kt{FLEX_K_TILE}_q18.xclbin"
        build = force or not insts.exists() or not canon.exists()
        print(f"{'Compiling' if build else 'Reusing'} flex gemm {N}x{K} ...")
        entries.append(compile_gemm_flex(N, K, out, build))
    for N, K in gemm:
        insts = out / f"gemmws_{N}x{K}_r{GEMM_WS_NRB}.insts"
        canon = out / f"gemm_ws_m{FLEX_M}_r{16 * GEMM_WS_NRB}_q18.xclbin"
        build = force or not insts.exists() or not canon.exists()
        print(f"{'Compiling' if build else 'Reusing'} weight-stationary gemm {N}x{K} ...")
        entries.append(compile_gemm_ws(N, K, out, build))
    manifest = {"model_type": "whisper", "kernel_name": "MLIR_AIE", "opcode": 3,
                "vocab_tiles": WHISPER_VOCAB_TILES, "kernels": entries}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote {out / 'manifest.json'} with {len(entries)} flex kernels for Whisper.")


def compile_gemm(B: int, N: int, K: int, out: Path, build: bool) -> dict:
    """Entry for gemm (B, N, K); compiled together with its gemv (same `build`)."""
    name = f"gemm_{N}x{K}_b{B}"
    xclbin = out / f"{name}.xclbin"
    insts = out / f"{name}.insts"
    # The batched gemm reads the SAME resident weight buffers as the gemv of its
    # shape, so it must use the same Q4 block size (the runtime refuses a mismatch).
    qblk = gemv_qblk()
    v2 = gemm_layout(N, B) == "v2"
    m = GEMM_V2_M if v2 else M
    entry = {"kind": "gemm", "B": B, "N": N, "K": K, "m": m, "k_tile": K_TILE,
             "n_cores": 32 if v2 else n_cores_for(N), "qblk": qblk,
             "xclbin": xclbin.name, "insts": insts.name}
    if v2:
        entry["layout"] = "v2"
    if not build:
        print(f"Reusing {name} (built with {gemm_format(N, B)})")
        return entry

    kernel_format.write_format(out, name, {})   # unknown until the compile succeeds
    _fresh_prj(xclbin)
    with tempfile.TemporaryDirectory(prefix=f"gc_{N}x{K}_b{B}_") as tmpdir:
        env = os.environ.copy()
        env["NPU_CACHE_HOME"] = tmpdir
        env["ALVEARE_GEMM_QBLK"] = str(qblk)
        if v2:
            env["ALVEARE_GEMM_V2"] = "1"
        cmd = [
            sys.executable,
            str(ROOT / "kernels" / "gemm_q" / "gemm_q.py"),
            "-N", str(N),
            "-K", str(K),
            "-B", str(B),
            "-m", str(m),
            "-k", str(K_TILE),
            "--xclbin-path", str(xclbin),
            "--insts-path", str(insts),
        ]
        res = subprocess.run(
            cmd,
            env=env,
            timeout=300,
            capture_output=True,
            text=True,
        )

        if res.returncode != 0 or not xclbin.exists() or not insts.exists():
            raise RuntimeError(
                f"Failed to compile GEMM for shape N={N}, K={K}, B={B}.\n"
                f"Exit code: {res.returncode}\n"
                f"Stdout:\n{res.stdout}\n"
                f"Stderr:\n{res.stderr}"
            )

    kernel_format.write_format(out, name, gemm_format(N, B))
    return entry


def compile_ffn_fused(H: int, I: int, activation: str, out: Path, force: bool = False) -> dict:
    m_I = ffn_m_I(I)
    name = f"ffn_fused_{H}x{I}_{activation}" + (f"_m{m_I}" if m_I != M else "")
    xclbin = out / f"{name}.xclbin"
    insts = out / f"{name}.insts"
    n_cores = ffn_n_cores_for(I, m_I)
    entry = {"kind": "ffn_fused", "H": H, "I": I, "m_I": m_I, "k_tile": K_TILE, "activation": activation,
             "n_cores": n_cores,
             "xclbin": xclbin.name, "insts": insts.name}
    if not force and xclbin.exists() and insts.exists():
        print(f"Skipping compile of {name} ({xclbin.name} exists)")
        return entry

    # IMPORTANT: the direct xclbin_path/inst_path compile BYPASSES the jit on-disk
    # cache and, for the fused-FFN design, produces a BROKEN kernel on some shapes —
    # e.g. H=2048 came out ~65KB smaller and yielded NaN logits at runtime, while the
    # cache path (same source/flags/device) self-verifies and runs correctly. So warm
    # the cache with a no-arg compile() and copy the correct artifacts into out/.
    cached_xclbin, cached_insts = ffn_fused_npu.specialize(
        H=H, I=I, m_I=m_I, k_tile=K_TILE, activation=activation).compile()
    shutil.copy(cached_xclbin, xclbin)
    shutil.copy(cached_insts, insts)
    return entry


def main():
    ap = argparse.ArgumentParser(description="AOT-harvest NPU kernels for the C++ runtime")
    ap.add_argument("--weights-dir", type=Path, help="model weights (config.json); not with --whisper-flex")
    ap.add_argument("--whisper-flex", metavar="D_MODEL:FFN:VOCAB",
                    help="build the flex kernels of a Whisper model (e.g. 1280:5120:51866 for "
                         "large-v3-turbo) into --out, for runtime/py/whisper_npu.py")
    ap.add_argument("--out", type=Path, default=ROOT / "kernels" / "build")
    ap.add_argument("--max-batch", type=int, default=16, help="prefill GEMM batch B")
    ap.add_argument("--no-gemm", action="store_true",
                    help="skip prefill GEMM shapes (gemm left in another weight format is "
                         "dropped from the manifest)")
    ap.add_argument("--device", type=str, default="npu", choices=["npu", "cpu"], help="target hardware device (default: npu)")
    ap.add_argument("--force", action="store_true",
                    help="recompile every kernel even if present (gemv and gemm always together)")
    args = ap.parse_args()

    # Initialize the IRON NPU device context for npu2
    import aie.iron as iron
    from aie.iron.device import from_name
    iron.set_current_device(from_name("npu2", n_cols=None))

    if args.whisper_flex:
        build_whisper_flex(args.whisper_flex, args.out, args.force)
        return
    if args.weights_dir is None:
        ap.error("--weights-dir is required")

    cfg = json.loads((args.weights_dir / "config.json").read_text())
    num_layers = cfg.get("num_hidden_layers", 48)
    activation = cfg.get("hidden_act", "gelu") 
    
    args.out.mkdir(parents=True, exist_ok=True)

    if cfg.get("num_experts", 0) > 0:
        build_moe(cfg, args)
        return

    model_type = cfg.get("model_type", "")
    gemv_shapes, ffn_shapes = enumerate_shapes(args.weights_dir, num_layers, model_type)
    gemv_shapes = sorted(gemv_shapes)
    ffn_shapes = sorted(ffn_shapes)
    
    total_shapes = len(gemv_shapes) + len(ffn_shapes)
    print(f"Model '{cfg.get('model_type')}' — {total_shapes} distinct matmul shapes:")
    for N, K in gemv_shapes:
        print(f"  GEMV N={N:6d} K={K:6d}  n_cores={n_cores_for(N)}")
    for H, I in ffn_shapes:
        print(f"  FFN  H={H:6d} I={I:6d}  activation={activation}")

    # 1. Collect existing manifest entries and xclbins on disk to form a superset
    kernel_map = {}
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists():
        try:
            m_old = json.loads(manifest_path.read_text())
            for e in m_old.get("kernels", []):
                xcl = args.out / e.get("xclbin", "")
                inst = args.out / e.get("insts", "")
                if xcl.exists() and inst.exists():
                    kernel_map[kernel_key(e)] = e
        except Exception as err:
            print(f"Warning: could not parse existing manifest.json: {err}")

    # 2. Scan all .xclbin files in args.out to recover any unlisted kernels
    for xclbin_file in args.out.glob("*.xclbin"):
        parsed = parse_xclbin_filename(xclbin_file)
        if parsed:
            k_key = kernel_key(parsed)
            if k_key not in kernel_map:
                kernel_map[k_key] = parsed

    # Recovered entries must describe the artifacts as they were compiled.
    kernel_format.apply_recorded_formats(list(kernel_map.values()), args.out)

    # 3. Compile or reuse shapes for the current model. gemv and gemm of a shape
    # read the same weight buffers: one decision for the pair, never one alone.
    with_gemm = not args.no_gemm
    for N, K in gemv_shapes:
        build = kernel_format.plan_pair(args.out, N, K, args.max_batch, gemv_format(),
                                        gemm_format(N, args.max_batch), args.force, with_gemm)
        what = "gemv+gemm" if with_gemm else "gemv"
        print(f"{'Compiling' if build else 'Checking'} {what} {N}x{K} ...")
        entry = compile_gemv(N, K, args.out, build=build)
        kernel_map[kernel_key(entry)] = entry
        if with_gemm:
            entry_gemm = compile_gemm(args.max_batch, N, K, args.out, build=build)
            kernel_map[kernel_key(entry_gemm)] = entry_gemm
            
    for H, I in ffn_shapes:
        print(f"Checking/compiling ffn_fused {H}x{I} ({activation}) ...")
        entry_ffn = compile_ffn_fused(H, I, activation, args.out, force=args.force)
        kernel_map[kernel_key(entry_ffn)] = entry_ffn

    sorted_entries = sorted(kernel_map.values(), key=lambda e: (
        e.get("kind", ""), e.get("N", e.get("H", 0)), e.get("K", e.get("I", 0)), e.get("B", 0)
    ))
    if args.no_gemm:
        for name in kernel_format.drop_unpaired_gemm(sorted_entries):
            print(f"Dropped {name} from the manifest: built for another weight format "
                  f"than its gemv (rebuild without --no-gemm to restore it)")

    manifest = {
        "model_type": cfg.get("model_type"),
        "num_hidden_layers": num_layers,
        "m": M, "k_tile": K_TILE, "max_batch": args.max_batch,
        "kernel_name": "MLIR_AIE",   # xrt::kernel entry (see meta.json ABI)
        "opcode": 3,
        "kernels": sorted_entries,
    }
    errors = kernel_format.check_manifest(manifest, args.out)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(f"\n{manifest_path} NOT written: gemv and gemm must share one weight format. "
              "Rebuild with --force (gemv and gemm of a shape are rebuilt together).",
              file=sys.stderr)
        sys.exit(1)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote {manifest_path} with {len(sorted_entries)} total kernels (superset).")


if __name__ == "__main__":
    main()

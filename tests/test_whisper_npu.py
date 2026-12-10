"""Whisper on the flex NPU kernels: the Q4 packer and the kernel build plan.

Runs without NPU or IRON (build_kernels is imported with fake compilers, see
tests/test_kernel_format.py)."""
import json
import sys
from pathlib import Path

import numpy as np

from test_kernel_format import bk, _run  # noqa: F401  (fixture + helper)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime" / "py"))
import whisper_npu  # noqa: E402


def _unpack(packed: np.ndarray, K: int) -> np.ndarray:
    """Reference dequant of the 20-byte blocks (int4 pairs + bf16 scale)."""
    N = packed.shape[0]
    b = packed.reshape(N, K // 32, 20)
    lo = (b[..., :16] & 0x0F).astype(np.int8)
    hi = (b[..., :16] >> 4).astype(np.int8)
    lo[lo > 7] -= 16
    hi[hi > 7] -= 16
    q = np.stack([lo, hi], axis=-1).reshape(N, K // 32, 32).astype(np.float32)
    sc = ((b[..., 16].astype(np.uint32) | (b[..., 17].astype(np.uint32) << 8)) << 16).view(np.float32)
    return (q * sc[..., None]).reshape(N, K)


def test_pack_q4_round_trip_is_close():
    rng = np.random.default_rng(0)
    W = rng.standard_normal((48, 128)).astype(np.float32)
    W[3] = 0.0   # an all-zero row must not divide by zero
    packed = whisper_npu.pack_weight_q4(W)
    assert packed.shape == (48, 128 // 32 * 20) and packed.dtype == np.uint8
    assert not packed[:, 18::20].any() and not packed[:, 19::20].any()   # padding bytes
    D = _unpack(packed, 128)
    assert np.all(D[3] == 0.0)
    # symmetric Q4 with max|w|/7 scales: error at most half a step per weight
    step = np.abs(W.reshape(48, 4, 32)).max(axis=2) / 7.0
    err = np.abs(D - W).reshape(48, 4, 32)
    assert np.all(err <= step[..., None] * 0.5 * 1.02 + 1e-6)


def test_whisper_turbo_flex_shapes(bk):
    gemv, gemm = bk.whisper_flex_shapes(1280, 5120, 51866)
    assert gemm == [(1536, 1408), (1536, 5632), (5120, 1408)]
    assert gemv == sorted(gemm + [(13312, 1408)])   # + the vocabulary tile (12967 rows)
    for N, K in gemv:
        assert N % (32 * bk.FLEX_M) == 0 and K % bk.FLEX_K_TILE == 0


def test_whisper_flex_build_writes_one_context_manifest(bk, monkeypatch, tmp_path):
    out = tmp_path / "wf"
    monkeypatch.setattr(bk, "_device_config_signature", lambda _x: "same")
    _run(bk, monkeypatch, "--whisper-flex", "1280:5120:51866", "--out", str(out))
    m = json.loads((out / "manifest.json").read_text())
    assert m["model_type"] == "whisper" and m["vocab_tiles"] == bk.WHISPER_VOCAB_TILES
    kinds = [(e["kind"], e["N"], e["K"]) for e in m["kernels"]]
    assert ("gemv", 13312, 1408) in kinds and ("gemm", 13312, 1408) not in kinds
    assert {e["xclbin"] for e in m["kernels"] if e["kind"] == "gemv"} == {"gemv_flex_m16_kt704_q18.xclbin"}
    assert {e["xclbin"] for e in m["kernels"] if e["kind"] == "gemm"} == {"gemm_flex_m16_b16_kt704_q18.xclbin"}
    # weight-stationary gemm for the encoder's 1500 rows: every shape, one xclbin
    ws = [e for e in m["kernels"] if e["kind"] == "gemm_ws"]
    assert sorted((e["N"], e["K"]) for e in ws) == [(1536, 1408), (1536, 5632), (5120, 1408)]
    assert {e["xclbin"] for e in ws} == {"gemm_ws_m16_r64_q18.xclbin"}
    assert all(e["B"] == 16 * bk.GEMM_WS_NRB and e["flex"] and e["wlayout"] == "unit" for e in ws)
    assert not list(out.glob("gemmws_*.xclbin"))   # only the shared one is kept
    bk.compiled.clear()
    # second run: everything reused, nothing compiled, same manifest
    _run(bk, monkeypatch, "--whisper-flex", "1280:5120:51866", "--out", str(out))
    assert bk.compiled == []
    assert json.loads((out / "manifest.json").read_text()) == m

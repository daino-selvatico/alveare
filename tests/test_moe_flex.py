"""gemma-4-26B-A4B on the NPU: flex gemv shapes and the Q4 converter.

Runs without NPU or IRON (build_kernels is imported with fake compilers, see
tests/test_kernel_format.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from test_kernel_format import bk, _manifest, _run  # noqa: F401  (fixture + helpers)

ROOT = Path(__file__).resolve().parents[1]

CFG_26B = {
    "model_type": "gemma4", "hidden_size": 2816, "intermediate_size": 2112,
    "num_attention_heads": 16, "num_key_value_heads": 8, "num_key_value_heads_global": 2,
    "head_dim": 256, "head_dim_global": 512, "num_hidden_layers": 30,
    "num_experts": 128, "num_experts_per_tok": 8, "moe_intermediate_size": 704,
}


def test_flex_pad_rounds_up_to_the_grid(bk):
    assert bk.flex_pad(1408, 2816) == (1536, 2816)
    assert bk.flex_pad(2816, 704) == (3072, 704)
    assert bk.flex_pad(2816, 4096) == (3072, 4224)
    assert bk.flex_pad(2816, 8192) == (3072, 8448)
    assert bk.flex_pad(4096, 2816) == (4096, 2816)


def test_moe_shapes_cover_every_26b_gemv(bk):
    shapes = set(bk.moe_flex_shapes(CFG_26B))
    for need in [(4096, 2816), (8192, 2816), (2048, 2816), (1024, 2816), (3072, 4224),
                 (3072, 8448), (2560, 2816), (3072, 2112), (1536, 2816), (3072, 704),
                 (16384, 2816), (9216, 2816)]:
        assert need in shapes
    for N, K in shapes:
        assert N % (32 * bk.FLEX_M) == 0 and K % bk.FLEX_K_TILE == 0


def test_moe_build_shares_one_context_and_reuses(bk, monkeypatch, tmp_path):
    w, out = tmp_path / "w", tmp_path / "build"
    w.mkdir(); out.mkdir()
    (w / "config.json").write_text(json.dumps(CFG_26B))
    monkeypatch.setattr(bk, "_device_config_signature", lambda _x: "same")
    _run(bk, monkeypatch, "--weights-dir", str(w), "--out", str(out))
    m = list(json.loads((out / "manifest.json").read_text())["kernels"])
    shapes = bk.moe_flex_shapes(CFG_26B)
    gemv = [e for e in m if e["kind"] == "gemv"]
    gemm = [e for e in m if e["kind"] == "gemm"]
    assert len(gemv) == len(shapes)
    # prefill: a flex gemm for every shape but the LM head, on the same padded weights
    assert {(e["N"], e["K"]) for e in gemm} == {s for s in shapes if s[0] != 16384}
    assert {e["xclbin"] for e in gemv} == {"gemv_flex_m16_kt704_q18.xclbin"}
    assert {e["xclbin"] for e in gemm} == {"gemm_flex_m16_b16_kt704_q18.xclbin"}
    assert all(e["flex"] and e["qblk"] == 18 and e["k_tile"] == 704 and e["wlayout"] == "unit" for e in m)
    assert all(e["B"] == 16 and e["layout"] == "v2" for e in gemm)
    # decode: 2..FLEX_SEGS experts per launch for the routed experts' two shapes
    segs = [e for e in m if e["kind"] == "gemv_segs"]
    assert {(e["N"], e["K"]) for e in segs} == {(1536, 2816), (3072, 704)}
    assert sorted({e["B"] for e in segs}) == list(range(2, bk.FLEX_SEGS + 1))
    assert {e["xclbin"] for e in segs} == {"gemv_flex_m16_kt704_q18.xclbin"}
    # prefill with many rows: weight-stationary gemm, same shapes, one more context
    ws = [e for e in m if e["kind"] == "gemm_ws"]
    assert {(e["N"], e["K"]) for e in ws} == {(e["N"], e["K"]) for e in gemm}
    assert {e["xclbin"] for e in ws} == {"gemm_ws_m16_r64_q18.xclbin"}
    assert not list(out.glob("gemvflex_*.xclbin")) and not list(out.glob("gemmflex_*.xclbin"))
    assert not list(out.glob("gemmws_*.xclbin"))
    bk.compiled.clear()
    _run(bk, monkeypatch, "--weights-dir", str(w), "--out", str(out))
    assert bk.compiled == []


def test_quantize_q4_roundtrip():
    pytest.importorskip("gguf")
    sys.path.insert(0, str(ROOT / "tools"))
    from quantize_gemma4_moe import quantize_q4
    from ml_dtypes import bfloat16
    rng = np.random.default_rng(0)
    W = rng.standard_normal((8, 64)).astype(np.float32)
    P = quantize_q4(W)
    assert P.shape == (8, 64 // 32 * 20) and P.dtype == np.uint8
    b = P.reshape(8, 2, 20)
    d = b[..., 16:18].copy().view(np.uint16).view(bfloat16).astype(np.float32)[..., 0]
    lo = (b[..., :16] & 15).astype(np.int8); hi = (b[..., :16] >> 4).astype(np.int8)
    lo = np.where(lo > 7, lo - 16, lo); hi = np.where(hi > 7, hi - 16, hi)
    q = np.stack([lo, hi], -1).reshape(8, 2, 32)
    R = (q * d[..., None]).reshape(8, 64)
    assert np.abs(R - W).max() <= np.abs(d).max() + 1e-6   # one step at most (clip at +7)
    assert (b[..., 18:] == 0).all()

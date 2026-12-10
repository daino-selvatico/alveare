"""Whisper linears on the NPU through the flex kernels (libalveare_npu_c).

Every nn.Linear of the encoder and decoder layers whose shape the kernels cover
becomes an NpuLinear: one row (decoder step) runs the gemv, more rows (the
encoder's 1500 frames, the cross-attention keys) run the batched gemm in one
call. The weights are packed once to Q4 (32-weight blocks, bf16 scale) and stay
resident on the device; the bias is added on the host in fp32.

Kept apart from stt_worker.py so it can be tested without loading a model.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
LIB_PATH = Path(os.environ.get("ALVEARE_NPU_LIB", ROOT_DIR / "runtime" / "cpp" / "build" / "libalveare_npu_c.so"))
FLEX_MANIFEST = Path(os.environ.get("ALVEARE_WHISPER_MANIFEST", ROOT_DIR / "kernels" / "build" / "whisper-flex" / "manifest.json"))


def pack_weight_q4(W: np.ndarray) -> np.ndarray:
    """(N, K) float -> (N, K/32*20) uint8: per 32 weights 16 bytes of int4 pairs
    (low nibble = even k) and a bf16 scale (max|w|/7), then 2 padding bytes."""
    N, K = W.shape
    assert K % 32 == 0, "K must be a multiple of 32"
    blocks = W.astype(np.float32).reshape(N, K // 32, 32)
    scales = np.abs(blocks).max(axis=2) / 7.0
    scales[scales == 0.0] = 1.0
    # round the scale to bf16 first, so the quantization uses the scale the NPU sees
    sc_u16 = (scales.astype(np.float32).view(np.uint32) + 0x8000 >> 16).astype(np.uint16)
    sc_bf = (sc_u16.astype(np.uint32) << 16).view(np.float32)
    q = np.clip(np.round(blocks / sc_bf[..., None]), -8, 7).astype(np.int8)
    nib = (q[..., 0::2] & 0x0F) | ((q[..., 1::2] & 0x0F) << 4)
    packed = np.zeros((N, K // 32, 20), dtype=np.uint8)
    packed[..., :16] = nib.astype(np.uint8)
    packed[..., 16] = (sc_u16 & 0xFF).astype(np.uint8)
    packed[..., 17] = (sc_u16 >> 8).astype(np.uint8)
    return packed.reshape(N, (K // 32) * 20)


def load_lib(path: Path = LIB_PATH):
    lib = ctypes.CDLL(str(path))
    lib.alveare_device_create.restype = ctypes.c_void_p
    lib.alveare_device_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.alveare_device_create_gemv_weight.restype = ctypes.c_uint32
    lib.alveare_device_create_gemv_weight.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                                      ctypes.c_void_p, ctypes.c_size_t]
    lib.alveare_device_has_shape.restype = ctypes.c_int
    lib.alveare_device_has_shape.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    if not hasattr(lib, "alveare_device_run_linear"):
        raise RuntimeError(f"{path} has no alveare_device_run_linear (old build)")
    lib.alveare_device_run_linear.restype = ctypes.c_int
    lib.alveare_device_run_linear.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                              ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.c_int,
                                              ctypes.POINTER(ctypes.c_void_p)]
    if hasattr(lib, "alveare_device_run_linear_f32"):
        lib.alveare_device_run_linear_f32.restype = ctypes.c_int
        lib.alveare_device_run_linear_f32.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
                                                      ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    return lib


def offload_whisper(model, manifest: Path = FLEX_MANIFEST, log=print) -> int:
    """Replace the layer linears of a HF Whisper model with NPU ones. Returns how
    many were moved (0 when the library or the kernels are missing)."""
    import torch
    import torch.nn as nn

    if not manifest.exists() or not LIB_PATH.exists():
        log(f"[WhisperNPU] kernels ({manifest}) or library ({LIB_PATH}) missing: CPU only")
        return 0
    lib = load_lib()
    dev = lib.alveare_device_create(b"npu", str(manifest).encode())
    if not dev:
        log("[WhisperNPU] NPU device not available: CPU only")
        return 0

    HAS_F32 = hasattr(lib, "alveare_device_run_linear_f32")
    F32_MIN_ROWS = int(os.environ.get("ALVEARE_WHISPER_F32_MIN_ROWS", "48"))

    class NpuLinear(nn.Module):
        def __init__(self, lin: nn.Linear):
            super().__init__()
            self.N, self.K = lin.out_features, lin.in_features
            self.bias = None if lin.bias is None else nn.Parameter(lin.bias.detach().float(), requires_grad=False)
            packed = pack_weight_q4(lin.weight.detach().float().numpy())
            wh = lib.alveare_device_create_gemv_weight(dev, self.N, self.K,
                                                       packed.ctypes.data_as(ctypes.c_void_p), packed.nbytes)
            if wh == 0xFFFFFFFF:
                raise RuntimeError(f"NPU weight {self.N}x{self.K} not created")
            self.wh = (ctypes.c_uint32 * 1)(wh)

        def forward(self, x):
            shape = x.shape
            if HAS_F32 and x.dtype == torch.float32 and x.numel() // self.K >= F32_MIN_ROWS:
                # Many rows (encoder): fp32 in, fp32 + bias out, converted in the C++ path.
                x2 = x.reshape(-1, self.K).contiguous()
                rows = x2.shape[0]
                y = torch.empty(rows, self.N, dtype=torch.float32)
                bias = ctypes.c_void_p(self.bias.data_ptr()) if self.bias is not None else None
                if lib.alveare_device_run_linear_f32(dev, self.N, self.K, self.wh[0], ctypes.c_void_p(x2.data_ptr()),
                                                     rows, ctypes.c_void_p(y.data_ptr()), bias) != 0:
                    raise RuntimeError(f"NPU linear {self.N}x{self.K} failed")
                return y.reshape(*shape[:-1], self.N)
            x2 = x.reshape(-1, self.K).to(torch.bfloat16).contiguous()
            rows = x2.shape[0]
            y = torch.empty(rows, self.N, dtype=torch.bfloat16)
            ys = (ctypes.c_void_p * 1)(y.data_ptr())
            if lib.alveare_device_run_linear(dev, self.N, self.K, 1, self.wh, x2.data_ptr(), rows, ys) != 0:
                raise RuntimeError(f"NPU linear {self.N}x{self.K} failed")
            out = y.float()
            if self.bias is not None:
                out += self.bias
            return out.to(x.dtype).reshape(*shape[:-1], self.N)

    def swap(parent, name) -> int:
        lin = getattr(parent, name, None)
        if not isinstance(lin, nn.Linear) or not lib.alveare_device_has_shape(dev, lin.out_features, lin.in_features):
            return 0
        setattr(parent, name, NpuLinear(lin))
        return 1

    class NpuVocab(nn.Module):
        """proj_out (vocabulary x d_model, no bias) as `tiles` equal row tiles, run
        as separate weights of one gemv call (decode: one row per step)."""
        def __init__(self, lin: nn.Linear, tiles: int):
            super().__init__()
            self.V, self.K = lin.out_features, lin.in_features
            self.T = -(-self.V // tiles)
            W = lin.weight.detach().float().numpy()
            Wp = np.zeros((self.T * tiles, self.K), dtype=np.float32)
            Wp[:self.V] = W
            hs = []
            for t in range(tiles):
                pk = pack_weight_q4(Wp[t * self.T:(t + 1) * self.T])
                hs.append(lib.alveare_device_create_gemv_weight(dev, self.T, self.K,
                                                                pk.ctypes.data_as(ctypes.c_void_p), pk.nbytes))
            if 0xFFFFFFFF in hs:
                raise RuntimeError("NPU vocabulary tile not created")
            self.tiles = tiles
            self.wh = (ctypes.c_uint32 * tiles)(*hs)
            self.host = lin  # more than one row (prompt) stays on the CPU

        def forward(self, x):
            shape = x.shape
            x2 = x.reshape(-1, self.K)
            if x2.shape[0] != 1:
                return self.host(x)
            xb = x2.to(torch.bfloat16).contiguous()
            y = torch.empty(self.tiles, self.T, dtype=torch.bfloat16)
            ys = (ctypes.c_void_p * self.tiles)(*[y[t].data_ptr() for t in range(self.tiles)])
            if lib.alveare_device_run_linear(dev, self.T, self.K, self.tiles, self.wh, xb.data_ptr(), 1, ys) != 0:
                raise RuntimeError("NPU vocabulary projection failed")
            return y.reshape(-1)[:self.V].to(x.dtype).reshape(*shape[:-1], self.V)

    moved = 0
    tiles = int(json.loads(manifest.read_text()).get("vocab_tiles", 0))
    po = getattr(model, "proj_out", None)
    if tiles and isinstance(po, nn.Linear):
        T = -(-po.out_features // tiles)
        if lib.alveare_device_has_shape(dev, T, po.in_features):
            model.proj_out = NpuVocab(po, tiles)
            moved += 1
    for layer in list(model.model.encoder.layers) + list(model.model.decoder.layers):
        for att in ("self_attn", "encoder_attn"):
            a = getattr(layer, att, None)
            if a is not None:
                for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    moved += swap(a, n)
        moved += swap(layer, "fc1") + swap(layer, "fc2")
    model._alveare_npu = (lib, dev)   # keep the device alive with the model
    log(f"[WhisperNPU] {moved} linears on the NPU")
    return moved

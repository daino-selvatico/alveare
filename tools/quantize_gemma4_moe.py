#!/usr/bin/env python3
"""Convert a Gemma-4 MoE GGUF (gemma-4-26B-A4B) into Alveare's Q4 weight layout.

Every matrix is stored at its natural shape (no padding to a kernel grid: the
runtime pads at load time for the device it runs on), in the usual 20-byte Q4
block format of tools/convert/gemv_q_convert.py.

Per layer, besides the dense Gemma-4 tensors:
  blk.L.ffn_gate_inp.weight.npy        (128, H)  f32   router
  blk.L.ffn_gate_inp.scale.npy         (H,)      f32   router input scale
  blk.L.ffn_gate_up_exps.weight_packed.npy  (E, 2*I_e, H/32*20) u8  gate rows, then up rows
  blk.L.ffn_down_exps.weight_packed.npy     (E, H, I_e/32*20)   u8
  blk.L.ffn_down_exps.scale.npy        (E,)      f32   per-expert output scale
  blk.L.pre_ffw_norm_2 / post_ffw_norm_1 / post_ffw_norm_2 .weight.npy

Usage:
  python tools/quantize_gemma4_moe.py <gguf> -o <out_dir> [-j 4] [--layers 0,1]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

sys.path.append(str(Path(__file__).resolve().parents[1]))

from gguf import GGUFReader  # noqa: E402
from gguf.constants import GGMLQuantizationType  # noqa: E402
from gguf.quants import dequantize  # noqa: E402


def quantize_q4(W: np.ndarray) -> np.ndarray:
    """(N, K) float -> (N, K/32*20) u8 in Alveare's 20-byte Q4 block layout.

    Scale per 32-weight block = (signed value of largest magnitude) / -8, as in
    llama.cpp's Q4_0, so the full int4 range [-8, 7] is used; stored as bf16
    and the codes are rounded against the bf16-rounded scale.
    """
    N, K = W.shape
    assert K % 32 == 0, K
    blk = W.astype(np.float32).reshape(N, K // 32, 32)
    idx = np.abs(blk).argmax(axis=2)
    vmax = np.take_along_axis(blk, idx[..., None], axis=2)[..., 0]
    d = (vmax / -8.0).astype(bfloat16)
    d32 = d.astype(np.float32)
    inv = np.where(d32 != 0, 1.0 / np.where(d32 != 0, d32, 1.0), 0.0)
    q = np.clip(np.rint(blk * inv[..., None]), -8, 7).astype(np.int8)
    lo = (q[..., 0::2] & 0x0F).astype(np.uint8)
    hi = (q[..., 1::2] & 0x0F).astype(np.uint8)
    out = np.zeros((N, K // 32, 20), dtype=np.uint8)
    out[..., :16] = lo | (hi << 4)
    out[..., 16:18] = d.view(np.uint16)[..., None].view(np.uint8).reshape(N, K // 32, 2)
    return out.reshape(N, K // 32 * 20)


def _deq(t, rows=None) -> np.ndarray:
    qtype = GGMLQuantizationType(t.tensor_type)
    data = t.data if rows is None else t.data[rows]
    return dequantize(data, qtype).astype(np.float32)


def _field(reader: GGUFReader, key: str):
    f = reader.fields[key]
    vals = [f.parts[i] for i in f.data]
    vals = [v.item() if hasattr(v, "item") and np.size(v) == 1 else v for v in vals]
    return vals[0] if len(vals) == 1 else vals


def write_config(reader: GGUFReader, out: Path) -> dict:
    kv = _field(reader, "gemma4.attention.head_count_kv")
    pattern = _field(reader, "gemma4.attention.sliding_window_pattern")
    period = pattern.index(False) + 1 if False in pattern else len(pattern)
    kv = kv if isinstance(kv, list) else [kv]
    global_kv = [h for h, s in zip(kv, pattern) if not s]
    local_kv = [h for h, s in zip(kv, pattern) if s]
    cfg = {
        "model_type": "gemma4",
        "hidden_size": int(_field(reader, "gemma4.embedding_length")),
        "intermediate_size": int(_field(reader, "gemma4.feed_forward_length")),
        "num_attention_heads": int(_field(reader, "gemma4.attention.head_count")),
        "num_key_value_heads": int(local_kv[0]),
        "num_key_value_heads_global": int(global_kv[0]) if global_kv else 1,
        "head_dim": int(_field(reader, "gemma4.attention.key_length_swa")),
        "head_dim_global": int(_field(reader, "gemma4.attention.key_length")),
        "num_hidden_layers": int(_field(reader, "gemma4.block_count")),
        "sliding_window": int(_field(reader, "gemma4.attention.sliding_window")),
        "sliding_pattern_period": period,
        "num_experts": int(_field(reader, "gemma4.expert_count")),
        "num_experts_per_tok": int(_field(reader, "gemma4.expert_used_count")),
        "moe_intermediate_size": int(_field(reader, "gemma4.expert_feed_forward_length")),
        "rms_norm_eps": float(_field(reader, "gemma4.attention.layer_norm_rms_epsilon")),
        "final_logit_softcapping": float(_field(reader, "gemma4.final_logit_softcapping")),
        "max_seq_len": 8192,
        "vocab_size": int(reader.get_tensor(
            [t.name for t in reader.tensors].index("token_embd.weight")).shape[-1]),
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    return cfg


def convert_global(gguf_path: str, out: Path) -> None:
    reader = GGUFReader(gguf_path)
    cfg = write_config(reader, out)
    print("config:", cfg, flush=True)
    from tools.convert.gguf_tokenizer import write_tokenizer_json
    write_tokenizer_json(reader, out)
    for t in reader.tensors:
        if t.name.startswith("blk."):
            continue
        if t.name == "token_embd.weight":
            W = _deq(t)
            np.save(out / "token_embd.npy", W.astype(np.float16))
            np.save(out / "lm_head_packed.npy", quantize_q4(W))  # tied embeddings
        elif t.name in ("output_norm.weight", "rope_freqs.weight"):
            np.save(out / f"{t.name}.npy", _deq(t))
        print("saved", t.name, flush=True)


def convert_layer(gguf_path: str, out: Path, layer: int) -> str:
    t0 = time.time()
    reader = GGUFReader(gguf_path)
    pre = f"blk.{layer}."
    for t in reader.tensors:
        if not t.name.startswith(pre):
            continue
        name = t.name
        short = name[len(pre):]
        if short in ("ffn_gate_up_exps.weight", "ffn_down_exps.weight"):
            n_exp = t.data.shape[0]
            parts = [quantize_q4(_deq(t, e)) for e in range(n_exp)]
            np.save(out / f"{name}_packed.npy", np.stack(parts))
        elif short.endswith(".weight") and t.data.ndim >= 2 and short != "ffn_gate_inp.weight":
            np.save(out / f"{name}_packed.npy", quantize_q4(_deq(t)))
        else:
            # norms, scales, router (f32): keep as f32
            np.save(out / f"{name}.npy", _deq(t))
    return f"layer {layer} done in {time.time() - t0:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("-j", "--jobs", type=int, default=4)
    ap.add_argument("--layers", help="comma list (default: all) ")
    ap.add_argument("--skip-global", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.skip_global:
        convert_global(a.gguf, out)
    n_layers = json.loads((out / "config.json").read_text())["num_hidden_layers"]
    layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(n_layers))
    with ProcessPoolExecutor(a.jobs) as ex:
        for msg in ex.map(convert_layer, [a.gguf] * len(layers), [out] * len(layers), layers):
            print(msg, flush=True)


if __name__ == "__main__":
    main()

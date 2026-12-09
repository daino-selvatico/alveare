# Kernel Architecture & Roadmap

Overview of the open AIE hardware kernels compiled and used by Alveare on the AMD XDNA2 NPU.

---

## 🎯 Hardware Kernel Inventory

LLM decode latency is dominated by quantized matrix-vector multiplications (where weights are quantized int4, activations are bf16/fp32, and batch size is 1). Alveare compiles and utilizes the following AIE hardware kernels:

1. **`gemv_q`**: Vectorized quantized matrix-vector multiplication kernel. Tiles weight matrices across all 32 AIE cores on the XDNA2 array.
2. **`ffn_fused`**: Fused feed-forward network kernel performing Gate Projection, Up Projection, GeGLU activation, and Down Projection directly on-chip with FP32 accumulation.
3. **`rmsnorm`**: Optimized root-mean-square normalization kernel.
4. **`rope`**: Rotary position embedding kernel for Query/Key states.
5. **`attn`**: Multi-head attention (QKᵀ softmax V) kernel with sliding window and global attention support.

---

## 📐 Quantization Layout & Tiling

Alveare uses a dedicated `Q4_0` block-quantized format:
- **Block Size**: 32 weights per block.
- **Scale Factor**: 16-bit float/bf16 scale per block.
- **Memory Alignment**: Weights are pre-tiled into block-column major order in `tools/convert/` so that DMA streams align directly with AIE core memory banks without host-side runtime transposition.

---

## 🔗 gemv and gemm are built together

The batched `gemm_q` (prefill) does not get its own copy of the weights: it reads the
**resident buffers the runtime creates for the `gemv_q` of the same (N, K) shape**
(`runtime/cpp/src/npu.cpp`, `create_gemv_weight` / `run_gemm`). Those buffers use the
gemv's Q4 block size, `qblk`: 20 bytes (padded, legacy) or 18 bytes (v4 default, the
runtime drops the 2 pad bytes on upload). A gemm compiled for another `qblk` reads the
weights with the wrong stride, so:

- `tools/build_kernels.py` decides **per shape, for the pair**: if the gemv or the gemm
  is missing, was built for another format, or its format is unknown, **both** are
  recompiled. `--force` recompiles everything. There is no way to rebuild only one.
- Each gemv/gemm artifact gets a `<name>.format.json` sidecar with the format it was
  compiled with (`{"qblk": 18, "core": "v4"}`). Artifacts without it (builds from before
  this rule) count as unknown and are recompiled on the next run.
- `--no-gemm` builds only gemv; a gemm left in another format than its gemv is
  **dropped from the manifest** (the runtime then uses the per-token path for it).
- The manifest is written only if `tools/kernel_format.py` finds every gemm paired with a
  gemv of the same `qblk`, and every entry matching its sidecar. Different shapes (another
  model in the superset manifest) may use different formats.

Check an existing build, no NPU or toolchain needed:

```bash
python tools/kernel_format.py kernels/build/manifest.json
```

CI runs `tests/test_kernel_format.py`, which drives `build_kernels.py` with fake compilers.

---

## 🔬 Hardware Kernel ABI Contract

Every open kernel in `kernels/` documents:
- Buffer input/output descriptors, data types, and device layout.
- Tiling parameters ($M, K, N$) and active AIE core tile assignments.
- Tolerance thresholds compared against CPU reference implementations.

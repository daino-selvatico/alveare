# kernels/

AIE NPU kernels (IRON / MLIR-AIE sources) compiled to `.xclbin`. The hard 30% — see `../docs/kernels.md` for the plan and `../docs/decisions/0002-kernel-strategy.md` for the hand-written-vs-iree-amd-aie question.

Each kernel gets its own subdirectory:

```
kernels/<name>/
  README.md        host ABI: input/output shapes, dtypes, on-device layout, tolerance
  <design>.py      IRON design (or .mlir)
  <core>.cc        per-core compute (if hand-written)
```

Build order (from `docs/kernels.md`): `dequant` → `gemv_q` → `rmsnorm` → `rope` → `attn`/`softmax` → `gemm_q` → `lm_head`.

Compiled kernels go to `kernels/build/` (git-ignored) via `tools/build_kernels.py`.
**`gemv_q` and `gemm_q` are always rebuilt together**: the gemm reads the gemv's resident
weight buffers, so both must use the same Q4 block size. See "gemv and gemm are built
together" in `../docs/kernels.md`; check a build with
`python tools/kernel_format.py kernels/build/manifest.json`.

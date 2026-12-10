"""Weight-stationary Q4 GEMM for many rows (kernels/gemm_q/gemm_ws.cc).

Same 32-core topology and "unit" weight layout as the flex gemm (gemm_q.py,
ALVEARE_GEMM_FLEX): N is split over 4 rows x 8 columns of cores, each column's
memtile streams one (4*m, k_tile) weight block per step and splits it to its 4
cores. What changes:

  * one launch covers NRB blocks of B rows (128 by default): every core
    dequantizes its weight block once and multiplies it by all NRB row blocks;
  * K is accumulated on the core (fp32) over the kt = K / k_tile chunks, which
    makes kt a compile-time constant (one xclbin per padded K), and the core
    writes bf16, so the host gets final values, no K partials;
  * N stays a runtime value (tiles per column, from the runtime sequence).

Host layouts (runtime/cpp/src/npu.cpp, run_gemm_ws):
  X  [kt][xsplit][NRB][k_call/8][B/8][8 k][8 b]   bf16 (mmul B operands)
  Y  [col][tile][NRB][4 cores][m/8][B/8][8 n][8 b] bf16 (mmul C tiles)
"""
import os
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.iron import Buffer, CompileTime, ExternalFunction, In, Kernel, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.helpers.taplib import TensorAccessPattern
from aie.utils.config import cxx_header_path
from aie.extras.dialects import arith
from aie.dialects.aie import T


@iron.jit(aiecc_flags=["--dynamic-objFifos"])
def gemm_ws_npu(
    W_combined: In,
    X: In,
    Y: Out,
    *,
    N: CompileTime[int],
    K: CompileTime[int],
    m: CompileTime[int],
    k_tile: CompileTime[int],
    nrb: CompileTime[int],
):
    B = 16
    qblk = 18
    # L1 budget: one weight block per core when NRB is large (the next block then
    # loads after the current one's NRB row blocks, a small share of the step).
    w_depth = int(os.environ.get("ALVEARE_GEMM_WS_WDEPTH", "1"))
    xsplit = 2
    k_call = k_tile // xsplit
    ktb = (k_tile // 32) * qblk
    n_rows, n_cols = 4, 8
    kt = K // k_tile
    tpc = N // (n_rows * n_cols * m)
    assert N % (n_rows * n_cols * m) == 0 and K % k_tile == 0

    w_ty = np.ndarray[(m * ktb,), np.dtype[np.uint8]]
    x_ty = np.ndarray[(B * k_call,), np.dtype[bfloat16]]
    y_ty = np.ndarray[(m * B,), np.dtype[bfloat16]]
    w_l2_ty = np.ndarray[(n_rows * m * ktb,), np.dtype[np.uint8]]
    y_l2_ty = np.ndarray[(n_rows * m * B,), np.dtype[bfloat16]]
    flags = [f"-DDIM_M={m}", f"-DDIM_K={k_call}", f"-DW_ROW_BLOCKS={k_tile // 32}", f"-DDIM_B={B}",
             f"-DNRB={nrb}", f"-DQBLK={qblk}", "-O3"]
    src = str(Path(__file__).parent / "gemm_ws.cc")
    # One object for the three functions: they share the core's static buffers.
    kd = ExternalFunction("gemm_ws_dequant", object_file_name="gemm_ws.o", source_file=src,
                          arg_types=[w_ty, np.int32], compile_flags=flags, include_dirs=[cxx_header_path()])
    km = Kernel("gemm_ws_mac", "gemm_ws.o", arg_types=[x_ty, np.int32])
    ks = Kernel("gemm_ws_store", "gemm_ws.o", arg_types=[y_ty, np.int32])

    # One step = one weight tile (4m rows of the column) over all kt chunks and
    # NRB row blocks, then NRB bf16 output tiles.
    #
    # kt comes at runtime from an RTP that the runtime sequence writes before it
    # starts the transfers, so one xclbin (one hardware context) serves every K.
    # The core reads it after the step's first weight block has arrived: by then
    # this launch's value is in place (it precedes the transfers in the insts).
    def chunk(ew, of_x, kd, km):
        for h in range(xsplit):
            kd(ew, h * (k_call // 32))
            for rb in range(nrb):
                ex = of_x.acquire(1)
                km(ex, rb)
                of_x.release(1)

    def core(of_w, of_x, of_y, kd, km, ks, rtp):
        ew = of_w.acquire(1)
        n_more = arith.index_cast(rtp[0], to=T.index())
        chunk(ew, of_x, kd, km)
        of_w.release(1)
        for _ in range_(n_more):
            ew = of_w.acquire(1)
            chunk(ew, of_x, kd, km)
            of_w.release(1)
        for rb in range(nrb):
            ey = of_y.acquire(1)
            ks(ey, rb)
            of_y.release(1)

    rtps = [[Buffer(np.ndarray[(1,), np.dtype[np.int32]], name=f"kt_{r}_{c}", initial_value=np.array([0], dtype=np.int32),
                    use_write_rtp=True) for c in range(n_cols)] for r in range(n_rows)]

    # One x stream broadcast to all 32 cores (two per-column streams measured the
    # same device time; four or more do not route).
    of_x = ObjectFifo(x_ty, name="of_x", depth=2)
    W_l2l1 = [[None] * n_cols for _ in range(n_rows)]
    Y_l1l2 = [[None] * n_cols for _ in range(n_rows)]
    W_l3l2, Y_l2l3 = [None] * n_cols, [None] * n_cols
    for col in range(n_cols):
        W_l3l2[col] = ObjectFifo(w_l2_ty, name=f"W_L3L2_{col}", depth=2)
        wsub = W_l3l2[col].cons().split(
            [m * ktb * r for r in range(n_rows)], obj_types=[w_ty] * n_rows,
            names=[f"W_L2L1_{col}_{r}" for r in range(n_rows)], depths=[w_depth] * n_rows)
        Y_l2l3[col] = ObjectFifo(y_l2_ty, name=f"Y_L2L3_{col}", depth=2)
        ysub = Y_l2l3[col].prod().join(
            [m * B * r for r in range(n_rows)], obj_types=[y_ty] * n_rows,
            names=[f"Y_L1L2_{col}_{r}" for r in range(n_rows)], depths=[2] * n_rows)
        for r in range(n_rows):
            W_l2l1[r][col] = wsub[r]
            Y_l1l2[r][col] = ysub[r]

    workers = Worker.grid(n_rows, n_cols, lambda row, col: Worker(
        core, [W_l2l1[row][col].cons(), of_x.cons(), Y_l1l2[row][col].prod(), kd, km, ks, rtps[row][col]],
        stack_size=0xF00))

    KB = (K // 32) * qblk
    rows = nrb * B
    W_ty = np.ndarray[(N, KB), np.dtype[np.uint8]]
    X_ty = np.ndarray[(rows * K,), np.dtype[bfloat16]]
    Y_ty = np.ndarray[(rows * N,), np.dtype[bfloat16]]
    # x: the whole launch's x, once per weight tile (repeat = outermost dim).
    xi = 128
    xn = rows * K
    assert xn % (xi * kt * xsplit) == 0
    x_tap = TensorAccessPattern((1, xn), 0, [tpc, kt * xsplit, xn // (xi * kt * xsplit), xi],
                                [0, xn // (kt * xsplit), xi, 1])
    ub = n_rows * m * ktb   # one (tile, chunk) unit block of the weight
    w_col_taps = [TensorAccessPattern((N, KB), col * tpc * kt * ub, [tpc, kt, n_rows * m, ktb],
                                      [kt * ub, ub, ktb, 1]) for col in range(n_cols)]
    yt = n_rows * m * B     # one (tile, row block) output of a column
    y_col_taps = [TensorAccessPattern((1, rows * N), col * tpc * nrb * yt, [tpc, nrb, yt // 128, 128],
                                      [nrb * yt, yt, 128, 1]) for col in range(n_cols)]

    rt = Runtime()
    with rt.sequence(W_ty, X_ty, Y_ty) as (w_in, x_in, y_out):
        def set_kt(*bufs):
            for b in bufs:
                b[0] = kt - 1   # chunks after the first
        rt.inline_ops(set_kt, [b for row in rtps for b in row])
        rt.start(*[w for row in workers for w in row])
        tg = rt.task_group()
        rt.fill(of_x.prod(), x_in, x_tap, task_group=tg)
        for col in range(n_cols):
            rt.fill(W_l3l2[col].prod(), w_in, w_col_taps[col], task_group=tg)
            rt.drain(Y_l2l3[col].cons(), y_out, y_col_taps[col], wait=True, task_group=tg)
        rt.finish_task_group(tg)
    return Program(iron.get_current_device(), rt).resolve_program()

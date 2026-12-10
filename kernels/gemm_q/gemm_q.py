import argparse
import os
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.iron import (
    CompileTime,
    ExternalFunction,
    In,
    ObjectFifo,
    Out,
    Program,
    Runtime,
    Worker,
)
from aie.iron.controlflow import range_
from aie.helpers.taplib import TensorTiler2D, TensorAccessPattern
from aie.utils.benchmark import run_iters
from aie.utils.hostruntime.argparse import add_benchmark_args, add_compile_args
from aie.utils.hostruntime.cli import run_design_cli
from aie.utils.config import cxx_header_path

import sys
sys.path.append(str(Path(__file__).resolve().parents[2]))
from tools.convert.gemv_q_convert import quantize_to_q4_0, pack_to_combined

@iron.jit(aiecc_flags=["--dynamic-objFifos"])
def gemm_q_npu(
    W_combined: In,
    X: In,
    Y: Out,
    *,
    B: CompileTime[int],
    N: CompileTime[int],
    K: CompileTime[int],
    m: CompileTime[int],
    k_tile: CompileTime[int],
):
    # bytes per 32-weight Q4 block on the device: 20 (padded) or 18 (no pad)
    qblk = int(os.environ.get("ALVEARE_GEMM_QBLK", "20"))
    ktb = (k_tile // 32) * qblk

    # --- v2: 32-core dataflow (ALVEARE_GEMM_V2=1), same topology as gemv_q.py ---
    # N is split across all 32 cores (4 rows x 8 columns). Each column's memtile
    # streams one (4*m, ktb) weight block and splits it to its 4 cores, and joins
    # their y tiles back. x (B x k_tile per k-chunk) is broadcast to every core.
    # x arrives host-tiled as mmul B operands and y leaves as mmul C tiles (see
    # gemm_q_v2.cc, tile_x_v2 / untile_y_v2 below, runtime alveare/gemm_layout.h).
    if os.environ.get("ALVEARE_GEMM_V2") == "1" and N % (32 * m) == 0 and B % 8 == 0:
        n_aie_rows, n_aie_cols = 4, 8
        n_cores = n_aie_rows * n_aie_cols
        kt = K // k_tile
        tpc = N // n_cores // m          # m-tiles per core
        w_ty = np.ndarray[(m * ktb,), np.dtype[np.uint8]]
        # flex x-split: each k_tile chunk of x arrives as `xsplit` pieces. One
        # B x k_tile x buffer only fits L1 single-buffered (the next unit's x then
        # waits for the current compute); two halves fit double-buffered and load
        # while the core computes. The core takes the same w block half by half
        # (gemm_q_part, kofs). Measured on the 26B: -20..30% device time.
        xsplit = int(os.environ.get("ALVEARE_GEMM_FLEX_XSPLIT", "2")) if os.environ.get("ALVEARE_GEMM_FLEX") == "1" else 1
        k_call = k_tile // xsplit
        x_ty = np.ndarray[(B * k_call,), np.dtype[bfloat16]]
        y_ty = np.ndarray[(m * B,), np.dtype[np.float32]]
        w_l2_ty = np.ndarray[(n_aie_rows * m * ktb,), np.dtype[np.uint8]]
        y_l2_ty = np.ndarray[(n_aie_rows * m * B,), np.dtype[np.float32]]
        flags = [f"-DDIM_M={m}", f"-DDIM_K={k_call}", f"-DW_ROW_BLOCKS={k_tile // 32}", f"-DDIM_B={B}",
                 f"-DQBLK={qblk}", "-O3"]
        if xsplit > 1:
            gemm_k = ExternalFunction("gemm_q_part", source_file=str(Path(__file__).parent / "gemm_q_v2.cc"),
                                      arg_types=[w_ty, x_ty, y_ty, np.int32], compile_flags=flags,
                                      include_dirs=[cxx_header_path()])
        else:
            gemm_k = ExternalFunction("gemm_q", source_file=str(Path(__file__).parent / "gemm_q_v2.cc"),
                                      arg_types=[w_ty, x_ty, y_ty], compile_flags=flags,
                                      include_dirs=[cxx_header_path()])
        zero_k = ExternalFunction("zero_kernel_bf16", source_file=str(Path(__file__).parent / "zero_kernel.cc"),
                                  arg_types=[y_ty], compile_flags=flags,
                                  include_dirs=[cxx_header_path()])

        # flex (ALVEARE_GEMM_FLEX=1): N and K are runtime. Every core step makes one
        # partial y tile for one (m-tile, k-chunk): zero, one gemm_q call, release;
        # the runtime sequence streams tpc x kt such steps per column and writes
        # Y[kt][N*B] (v2 C-tile layout per chunk), and the host sums the kt partials.
        # The device config depends only on (m, B, k_tile), so every shape shares
        # one xclbin / hardware context, and the weights are the flex gemv ones.
        flex = os.environ.get("ALVEARE_GEMM_FLEX") == "1"
        if flex:
            def core32(of_w, of_x, of_y, zk, gk):
                ey = of_y.acquire(1)
                zk(ey)
                ew = of_w.acquire(1)
                if xsplit > 1:
                    for h in range(xsplit):
                        ex = of_x.acquire(1)
                        gk(ew, ex, ey, h * (k_call // 32))
                        of_x.release(1)
                else:
                    ex = of_x.acquire(1)
                    gk(ew, ex, ey)
                    of_x.release(1)
                of_w.release(1)
                of_y.release(1)
        else:
          def core32(of_w, of_x, of_y, zk, gk):
            for _ in range_(tpc):
                ey = of_y.acquire(1)
                zk(ey)
                for _ in range_(kt):
                    ew = of_w.acquire(1)
                    ex = of_x.acquire(1)
                    gk(ew, ex, ey)
                    of_w.release(1)
                    of_x.release(1)
                of_y.release(1)

        # flex runs k_tile 704 (it must divide the flex weights' padded K): two x
        # buffers of B*704 bf16 would not fit L1 next to the weights, so one.
        x_depth = 1 if os.environ.get("ALVEARE_GEMM_FLEX") == "1" and B * k_call * 2 > 16384 else 2
        of_x = ObjectFifo(x_ty, name="of_x", depth=x_depth)
        W_l2l1 = [[None] * n_aie_cols for _ in range(n_aie_rows)]
        Y_l1l2 = [[None] * n_aie_cols for _ in range(n_aie_rows)]
        W_l3l2, Y_l2l3 = [None] * n_aie_cols, [None] * n_aie_cols
        for col in range(n_aie_cols):
            W_l3l2[col] = ObjectFifo(w_l2_ty, name=f"W_L3L2_{col}", depth=2)
            wsub = W_l3l2[col].cons().split(
                [m * ktb * r for r in range(n_aie_rows)], obj_types=[w_ty] * n_aie_rows,
                names=[f"W_L2L1_{col}_{r}" for r in range(n_aie_rows)], depths=[2] * n_aie_rows)
            Y_l2l3[col] = ObjectFifo(y_l2_ty, name=f"Y_L2L3_{col}", depth=2)
            ysub = Y_l2l3[col].prod().join(
                [m * B * r for r in range(n_aie_rows)], obj_types=[y_ty] * n_aie_rows,
                names=[f"Y_L1L2_{col}_{r}" for r in range(n_aie_rows)], depths=[2] * n_aie_rows)
            for r in range(n_aie_rows):
                W_l2l1[r][col] = wsub[r]
                Y_l1l2[r][col] = ysub[r]

        workers = Worker.grid(n_aie_rows, n_aie_cols, lambda row, col: Worker(
            core32, [W_l2l1[row][col].cons(), of_x.cons(), Y_l1l2[row][col].prod(), zero_k, gemm_k],
            stack_size=0xF00))

        W_ty = np.ndarray[(N, (K // 32) * qblk), np.dtype[np.uint8]]
        Y_ty = np.ndarray[(N * B,), np.dtype[np.float32]]
        w_col_taps = TensorTiler2D.group_tiler(
            (N, (K // 32) * qblk), (n_aie_rows * m, ktb), (tpc, kt), prune_step=False)
        # x is tiled per k-chunk on the host: each chunk is contiguous
        X_ty = np.ndarray[(B * K,), np.dtype[bfloat16]]
        x_tap = TensorTiler2D.group_tiler(
            (1, B * K), (1, B * k_tile), (1, kt), pattern_repeat=tpc, prune_step=False)[0]
        y_col_taps = TensorTiler2D.group_tiler(
            (1, N * B), (1, n_aie_rows * m * B), (1, tpc), prune_step=False)

        if flex:
            KB = (K // 32) * qblk
            Y_ty = np.ndarray[(kt * N * B,), np.dtype[np.float32]]
            # x chunk kc for every (m-tile, kc) step; inner dims split to stay
            # under the 10-bit DMA wrap.
            xc = B * k_tile
            xi = 128 if xc % 128 == 0 else 64
            x_tap = TensorAccessPattern((1, B * K), 0, [tpc, kt, xc // xi, xi], [0, xc, xi, 1])
            ub = n_aie_rows * m * ktb    # "unit" weight layout, as the flex gemv
            w_col_taps = [TensorAccessPattern((N, KB), col * tpc * kt * ub,
                                              [tpc, kt, n_aie_rows * m, ktb],
                                              [kt * ub, ub, ktb, 1])
                          for col in range(n_aie_cols)]
            yt = n_aie_rows * m * B
            y_col_taps = [TensorAccessPattern((1, kt * N * B), col * tpc * yt,
                                              [tpc, kt, yt // 128, 128], [yt, N * B, 128, 1])
                          for col in range(n_aie_cols)]

        rt = Runtime()
        with rt.sequence(W_ty, X_ty, Y_ty) as (w_in, x_in, y_out):
            rt.start(*[w for row in workers for w in row])
            tg = rt.task_group()
            rt.fill(of_x.prod(), x_in, x_tap, task_group=tg)
            for col in range(n_aie_cols):
                rt.fill(W_l3l2[col].prod(), w_in, w_col_taps[col], task_group=tg)
                rt.drain(Y_l2l3[col].cons(), y_out, y_col_taps[col], wait=True, task_group=tg)
            rt.finish_task_group(tg)
        return Program(iron.get_current_device(), rt).resolve_program()

    if N % (8 * m) == 0:
        n_cores = 8
    elif N % (4 * m) == 0:
        n_cores = 4
    elif N % (2 * m) == 0:
        n_cores = 2
    else:
        n_cores = 1

    N_div_n_cores = N // n_cores

    w_ty = np.ndarray[(m * (k_tile // 32) * qblk,), np.dtype[np.uint8]]
    x_ty = np.ndarray[(B * k_tile,), np.dtype[bfloat16]]
    # y accumulates in fp32 across the K//k_tile kernel calls (the fp32 mmul
    # accumulator must persist between calls; full-K per call would not fit L1).
    y_ty = np.ndarray[(B * m,), np.dtype[np.float32]]

    kernel_flags = [f"-DDIM_M={m}", f"-DDIM_K={k_tile}", f"-DDIM_B={B}", f"-DQBLK={qblk}", "-O3"]

    gemm_kernel = ExternalFunction(
        "gemm_q",
        source_file=str(Path(__file__).parent / "gemm_q.cc"),
        arg_types=[w_ty, x_ty, y_ty],
        compile_flags=kernel_flags,
        include_dirs=[cxx_header_path()],
    )

    zero_kernel = ExternalFunction(
        "zero_kernel_bf16",
        source_file=str(Path(__file__).parent / "zero_kernel.cc"),
        arg_types=[y_ty],
        compile_flags=kernel_flags,
        include_dirs=[cxx_header_path()],
    )

    of_x = ObjectFifo(x_ty, name="of_x")
    
    memW_fifos = []
    outY_fifos = []
    workers = []

    def core_fn(of_w, of_x, of_y, zero_k, gemm_k):
        for _ in range_(N_div_n_cores // m):
            elem_y = of_y.acquire(1)
            zero_k(elem_y)
            for _ in range_(K // k_tile):
                elem_w = of_w.acquire(1)
                elem_x = of_x.acquire(1)
                gemm_k(elem_w, elem_x, elem_y)
                of_w.release(1)
                of_x.release(1)
            of_y.release(1)

    for i in range(n_cores):
        w_fifo = ObjectFifo(w_ty, name=f"of_w_{i}")
        y_fifo = ObjectFifo(y_ty, name=f"of_y_{i}")
        memW_fifos.append(w_fifo)
        outY_fifos.append(y_fifo)
        
        workers.append(
            Worker(
                core_fn,
                fn_args=[
                    w_fifo.cons(),
                    of_x.cons(),
                    y_fifo.prod(),
                    zero_kernel,
                    gemm_kernel,
                ],
                stack_size=0xF00,
            )
        )

    W_ty = np.ndarray[(N, (K // 32) * qblk), np.dtype[np.uint8]]
    X_ty = np.ndarray[(B, K), np.dtype[bfloat16]]
    Y_ty = np.ndarray[(B, N), np.dtype[np.float32]]

    w_taps = TensorTiler2D.group_tiler(
        (N, (K // 32) * qblk),
        (m, (k_tile // 32) * qblk),
        (N_div_n_cores // m, K // k_tile),
        prune_step=False
    )
    
    x_tap = TensorTiler2D.group_tiler(
        (B, K), (B, k_tile), (1, K // k_tile), pattern_repeat=N_div_n_cores // m, prune_step=False
    )[0]
    
    y_taps = TensorTiler2D.group_tiler(
        (B, N), (B, m), (1, N_div_n_cores // m), prune_step=False
    )

    rt = Runtime()
    with rt.sequence(W_ty, X_ty, Y_ty) as (w_in, x_in, y_out):
        rt.start(*workers)
        
        tg = rt.task_group()
        rt.fill(of_x.prod(), x_in, x_tap, task_group=tg)
        for i in range(n_cores):
            rt.fill(memW_fifos[i].prod(), w_in, w_taps[i], task_group=tg)
        
        for i in range(n_cores):
            rt.drain(outY_fifos[i].cons(), y_out, y_taps[i], wait=True, task_group=tg)
        rt.finish_task_group(tg)

    return Program(iron.get_current_device(), rt).resolve_program()

def tile_x_v2(x, k_tile):
    """(B, K) -> flat [K/k_tile][k_tile/8][B/8][8 k][8 b] (gemm_q_v2.cc B operand)."""
    B, K = x.shape
    t = x.reshape(B // 8, 8, K // k_tile, k_tile // 8, 8)      # [bb][b][c][ki][s]
    return np.ascontiguousarray(t.transpose(2, 3, 0, 4, 1)).reshape(-1)


def untile_y_v2(y, N, B, m):
    """flat [N/m][m/8][B/8][8 n][8 b] (gemm_q_v2.cc C tiles) -> (B, N)."""
    t = y.reshape(N // m, m // 8, B // 8, 8, 8)                 # [g][mi][bb][t][b]
    return np.ascontiguousarray(t.transpose(2, 4, 0, 1, 3)).reshape(B, N)


def _make_argparser():
    p = argparse.ArgumentParser(prog="AIE Quantized GEMM")
    add_compile_args(p, default_dev="npu2")
    p.add_argument("-B", type=int, default=16)
    p.add_argument("-N", type=int, default=1024)
    p.add_argument("-K", type=int, default=1024)
    p.add_argument("-m", type=int, default=32)
    p.add_argument("-k", type=int, default=256)
    add_benchmark_args(p)
    return p

def _run_and_verify(opts):
    print(f"Verifying shape: B={opts.B}, N={opts.N}, K={opts.K} with tiling: m={opts.m}, k={opts.k}")
    
    rng = np.random.default_rng(1726250518)
    W_fp32 = rng.uniform(-1.0, 1.0, size=(opts.N, opts.K)).astype(np.float32)
    X_np = rng.uniform(-1.0, 1.0, size=(opts.B, opts.K)).astype(np.float32)
    
    from tools.convert.gemv_q_convert import quantize_to_q4_0, pack_to_combined
    w_q4_np, scales_np = quantize_to_q4_0(W_fp32)
    w_combined_np = pack_to_combined(w_q4_np, scales_np)
    
    w_dev = w_combined_np
    if int(os.environ.get("ALVEARE_GEMM_QBLK", "20")) == 18:
        w_dev = w_combined_np.reshape(opts.N, opts.K // 32, 20)[:, :, :18].copy()
    w_combined_t = iron.tensor(w_dev.reshape(-1), dtype=np.uint8, device="npu")
    v2 = (os.environ.get("ALVEARE_GEMM_V2") == "1" and opts.N % (32 * opts.m) == 0
          and opts.B % 8 == 0)
    x_host = X_np.astype(bfloat16)
    if v2:
        x_host = tile_x_v2(x_host, opts.k)
    X_t = iron.tensor(x_host.reshape(-1), dtype=bfloat16, device="npu")
    Y_t = iron.zeros(opts.B * opts.N, dtype=np.float32, device="npu")
    
    bench = run_iters(
        gemm_q_npu,
        w_combined_t,
        X_t,
        Y_t,
        B=opts.B,
        N=opts.N,
        K=opts.K,
        m=opts.m,
        k_tile=opts.k,
        warmup=opts.warmup,
        iters=opts.iters,
    )
    
    from tools.ref.gemv_q import dequantize_combined
    w_fp32_deq = dequantize_combined(w_combined_np)

    expected = (X_np @ w_fp32_deq.T).astype(bfloat16)
    if v2:
        actual = untile_y_v2(Y_t.numpy(), opts.N, opts.B, opts.m)
    else:
        actual = Y_t.numpy().reshape(opts.B, opts.N)
    
    rtol = 0.05
    atol = 1.0
    diff = np.abs(actual.astype(np.float32) - expected.astype(np.float32))
    print(f"CHECK max_diff_vs_cpu_ref={float(np.max(diff)):.4f} (expect ~2-4 if correct; huge = broken)")
    print(f"  actual[0,:6]={actual[0,:6]}  expected[0,:6]={expected[0,:6]}")
    if bench:
        print(bench)

def _compile_kwargs(opts):
    return dict(
        B=opts.B,
        N=opts.N,
        K=opts.K,
        m=opts.m,
        k_tile=opts.k,
    )

def _resolve_full_device(opts):
    """Resolve ``--dev`` to the max-column variant (n_cols=None), else
    ``from_name`` defaults to n_cols=1 and placement fails with "no available
    compute tiles". Mirrors gemv_q.py."""
    from aie.iron.device import from_name
    return from_name(opts.dev, n_cols=None)

def main():
    opts = _make_argparser().parse_args()
    run_design_cli(
        gemm_q_npu,
        opts,
        compile_kwargs=_compile_kwargs,
        run_and_verify=_run_and_verify,
        device=_resolve_full_device,
    )

if __name__ == "__main__":
    main()

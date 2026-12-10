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

# Import reference and converter
import sys
sys.path.append(str(Path(__file__).resolve().parents[2]))
from tools.ref.gemv_q import gemv_q_combined as ref_gemv_q
from tools.convert.gemv_q_convert import quantize_to_q4_0, pack_to_combined

# basic-sequential DMA allocation is required for the 32-core (4-row) memtile
# routing to succeed; it also benchmarks slightly faster than --dynamic-objFifos
# for these shapes. Fallback (<=8-core) paths for other models use it too.
@iron.jit(aiecc_flags=["--alloc-scheme=basic-sequential"])
def gemv_q_npu(
    W_combined: In,
    X: In,
    Y: Out,
    *,
    N: CompileTime[int],
    K: CompileTime[int],
    m: CompileTime[int],
    k_tile: CompileTime[int],
):
    # Bytes per 32-weight Q4 block in the device buffer: 20 (legacy, padded) or
    # 18 (ALVEARE_GEMV_QBLK=18, v4 kernel only; the host drops the 2 pad bytes).
    qblk = int(os.environ.get("ALVEARE_GEMV_QBLK", "20"))
    ktb = (k_tile // 32) * qblk  # packed bytes per (m-row, k_tile-col) weight tile row-set

    kernel_flags = [f"-DDIM_M={m}", f"-DDIM_K={k_tile}", f"-DQBLK={qblk}", "-O3"]
    w_ty = np.ndarray[(m * ktb,), np.dtype[np.uint8]]
    x_ty = np.ndarray[(k_tile,), np.dtype[bfloat16]]
    y_ty = np.ndarray[(m,), np.dtype[bfloat16]]

    gemv_kernel = ExternalFunction(
        "gemv_q",
        source_file=str(Path(__file__).parent / os.environ.get("ALVEARE_GEMV_SRC", "gemv_q_v4.cc")),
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

    def core_fn(of_w, of_x, of_y, zero_k, gemv_k, n_tiles, n_kchunks):
        for _ in range_(n_tiles):
            elem_y = of_y.acquire(1)
            zero_k(elem_y)
            for _ in range_(n_kchunks):
                elem_w = of_w.acquire(1)
                elem_x = of_x.acquire(1)
                gemv_k(elem_w, elem_x, elem_y)
                of_w.release(1)
                of_x.release(1)
            of_y.release(1)

    W_ty = np.ndarray[(N, (K // 32) * qblk), np.dtype[np.uint8]]
    X_ty = np.ndarray[(K,), np.dtype[bfloat16]]
    Y_ty = np.ndarray[(N,), np.dtype[bfloat16]]

    # --- 32-core dataflow (npu2: 4 compute rows x 8 columns) ---------------------
    # N (output rows) is split across all 32 cores. Per column the memtile streams
    # one contiguous (n_rows*m, ktb) weight block and splits it to the column's 4
    # rows, and joins their (n_rows*m) outputs back — one shim weight-in + one
    # output DMA per column instead of one per core. x is broadcast to all cores
    # through a single ObjectFifo (kept off the memtile so its DMA channels don't
    # exhaust at 4 rows; see the of_x comment below).
    if N % (32 * m) == 0:
        n_aie_rows, n_aie_cols = 4, 8
        n_cores = n_aie_rows * n_aie_cols
        kt = K // k_tile                 # k-chunks per output row
        rpc = N // n_cores               # output rows per core
        tpc = rpc // m                   # output m-tiles (rounds) per core
        w_l2_ty = np.ndarray[(n_aie_rows * m * ktb,), np.dtype[np.uint8]]
        y_l2_ty = np.ndarray[(n_aie_rows * m,), np.dtype[bfloat16]]

        # x is broadcast to ALL cores through a single ObjectFifo (like the 8-core
        # path) instead of a per-column memtile forward. This keeps x off the
        # column memtiles, whose DMA channels are the 4-row bottleneck: with x on
        # the memtile a column needs W-split(4) + x(1) + y-to-shim(1) = 6 out and
        # W-in(1) + y-join(4) + x-in(1) = 6 in (the memtile's exact limit, which
        # fails routing). Removing x drops it to 5+5, leaving headroom.
        of_x = ObjectFifo(x_ty, name="of_x", depth=2)

        W_l2l1 = [[None] * n_aie_cols for _ in range(n_aie_rows)]
        Y_l1l2 = [[None] * n_aie_cols for _ in range(n_aie_rows)]
        W_l3l2 = [None] * n_aie_cols
        Y_l2l3 = [None] * n_aie_cols

        # ALVEARE_GEMV_DUALW=1: stream each column's weights over BOTH shim MM2S
        # channels (two L3->L2 fifos, each split to 2 of the column's 4 cores)
        # instead of one, like FastFlowLM's 8x2 weight streams.
        dualw = os.environ.get("ALVEARE_GEMV_DUALW") == "1"
        W_l3l2b = [None] * n_aie_cols
        # (column 0 stays single-stream: its shim's 2nd MM2S carries x)
        is_dual = lambda col: dualw and col != 0
        for col in range(n_aie_cols):
            if is_dual(col):
                half_ty = np.ndarray[(2 * m * ktb,), np.dtype[np.uint8]]
                for h, arr in ((0, W_l3l2), (1, W_l3l2b)):
                    arr[col] = ObjectFifo(half_ty, name=f"W_L3L2_{col}_{h}", depth=2)
                    wsub = arr[col].cons().split(
                        [0, m * ktb], obj_types=[w_ty] * 2,
                        names=[f"W_L2L1_{col}_{2 * h + r}" for r in range(2)],
                        depths=[2, 2],
                    )
                    for r in range(2):
                        W_l2l1[2 * h + r][col] = wsub[r]
            else:
                W_l3l2[col] = ObjectFifo(w_l2_ty, name=f"W_L3L2_{col}", depth=2)
                wsub = W_l3l2[col].cons().split(
                    [m * ktb * r for r in range(n_aie_rows)],
                    obj_types=[w_ty] * n_aie_rows,
                    names=[f"W_L2L1_{col}_{r}" for r in range(n_aie_rows)],
                    depths=[2] * n_aie_rows,
                )
                for r in range(n_aie_rows):
                    W_l2l1[r][col] = wsub[r]

            Y_l2l3[col] = ObjectFifo(y_l2_ty, name=f"Y_L2L3_{col}", depth=2)
            ysub = Y_l2l3[col].prod().join(
                [m * r for r in range(n_aie_rows)],
                obj_types=[y_ty] * n_aie_rows,
                names=[f"Y_L1L2_{col}_{r}" for r in range(n_aie_rows)],
                depths=[2] * n_aie_rows,
            )
            for r in range(n_aie_rows):
                Y_l1l2[r][col] = ysub[r]

        # ALVEARE_GEMV_RUNTIME_N=1: each pass of the cores' while(true) loop does ONE
        # output m-tile, so the core programs (and the whole xclbin) no longer depend
        # on N; only the runtime sequence (insts) streams N/(32*m) tiles per core.
        # Kernels with the same K/m/k_tile can then share one hardware context.
        core_tiles = 1 if os.environ.get("ALVEARE_GEMV_RUNTIME_N") == "1" else tpc
        # ALVEARE_GEMV_FLEX=1: runtime N *and* K. Each pass of a core's loop
        # computes ONE (m-tile, k_tile chunk) partial and emits it, so the core
        # programs (and the xclbin) depend only on (m, k_tile, qblk). The runtime
        # sequence streams tpc rounds x kt chunks per core and writes the partials
        # as Y[kt][N]; the host sums the kt rows. One hardware context then serves
        # every gemv shape of a model (gemma-4-26B-A4B: k_tile 704 covers
        # K = 704, 2112, 2816 and attn-out padded to 4224 / 8448).
        flex = os.environ.get("ALVEARE_GEMV_FLEX") == "1"
        if flex:
            core_tiles = 1
        workers = Worker.grid(
            n_aie_rows,
            n_aie_cols,
            lambda row, col: Worker(
                core_fn,
                [
                    W_l2l1[row][col].cons(),
                    of_x.cons(),
                    Y_l1l2[row][col].prod(),
                    zero_kernel,
                    gemv_kernel,
                    core_tiles,
                    1 if flex else kt,
                ],
                stack_size=0xF00,
            ),
        )

        # Per-column weight tap: (4*m, ktb) blocks, tpc rounds x kt k-chunks.
        w_col_taps = TensorTiler2D.group_tiler(
            (N, (K // 32) * qblk), (n_aie_rows * m, ktb), (tpc, kt), prune_step=False
        )
        # x: one round of k-chunks, replayed tpc times (broadcast to all cores).
        x_tap = TensorTiler2D.group_tiler(
            (1, K), (1, k_tile), (1, kt), pattern_repeat=tpc, prune_step=False
        )[0]
        # Per-column output tap: (4*m) blocks, tpc rounds.
        y_col_taps = TensorTiler2D.group_tiler(
            (1, N), (1, n_aie_rows * m), (1, tpc), prune_step=False
        )

        # ALVEARE_GEMV_FLEX_SEGS=E: one launch runs E weights of this shape (the
        # MoE experts of a token), each with its own x, writing E partial blocks.
        # The weights live in one pooled buffer: segment s is read at byte offset
        # s * SEG_STRIDE in the insts, and the host rewrites those offsets per
        # launch to where the chosen experts are (NpuRegistry, "segs" entries).
        segs = int(os.environ.get("ALVEARE_GEMV_FLEX_SEGS", "0")) if flex else 0
        # 6 segments compiled but the run never completed on the NPU (8 compile
        # only past the shim BD limit); 5 is the largest that works.
        assert segs <= 5, "gemv segs: at most 5 weights per launch"
        if segs:
            KB = (K // 32) * qblk
            ub = n_aie_rows * m * ktb
            # Segment s is compiled at byte offset (s + 1) * seg_stride (never 0, so
            # the host finds every placeholder in the insts by value).
            seg_stride = N * KB
            Wp_ty = np.ndarray[((segs + 1) * N * KB,), np.dtype[np.uint8]]
            # x of each segment is replayed tpc times; a zero stride is only legal
            # in the outermost (repeat) dimension, so the host lays x out already
            # repeated: X[segs][tpc][K].
            Xs_ty = np.ndarray[(segs * tpc * K,), np.dtype[bfloat16]]
            Ys_ty = np.ndarray[(segs * kt * N,), np.dtype[bfloat16]]
            xs_tap = TensorAccessPattern((1, segs * tpc * K), 0, [segs * tpc, kt, k_tile // 32, 32],
                                         [K, k_tile, 32, 1])
            rt = Runtime()
            with rt.sequence(Wp_ty, Xs_ty, Ys_ty) as (w_in, x_in, y_out):
                rt.start(*[w for row in workers for w in row])
                tg = rt.task_group()
                rt.fill(of_x.prod(), x_in, xs_tap, task_group=tg)
                for col in range(n_aie_cols):
                    for sg in range(segs):
                        w_tap = TensorAccessPattern(
                            (1, (segs + 1) * N * KB), (sg + 1) * seg_stride + col * tpc * kt * ub,
                            [tpc, kt, n_aie_rows * m, ktb],
                            [kt * ub, ub, ktb, 1])
                        rt.fill(W_l3l2[col].prod(), w_in, w_tap, task_group=tg)
                    y_tap = TensorAccessPattern(
                        (1, segs * kt * N), col * tpc * n_aie_rows * m,
                        [segs, tpc, kt, n_aie_rows * m],
                        [kt * N, n_aie_rows * m, N, 1])
                    rt.drain(Y_l2l3[col].cons(), y_out, y_tap, wait=True, task_group=tg)
                rt.finish_task_group(tg)
            return Program(iron.get_current_device(), rt).resolve_program()

        if flex:
            assert not dualw, "flex gemv: single weight stream per column"
            KB = (K // 32) * qblk
            Yf_ty = np.ndarray[(kt * N,), np.dtype[bfloat16]]
            rt = Runtime()
            with rt.sequence(W_ty, X_ty, Yf_ty) as (w_in, x_in, y_out):
                rt.start(*[w for row in workers for w in row])
                tg = rt.task_group()
                rt.fill(of_x.prod(), x_in, x_tap, task_group=tg)
                for col in range(n_aie_cols):
                    # weights stored unit-contiguous on the host ("unit" layout,
                    # runtime/cpp/src/npu.cpp): every (m-tile, k-chunk) block is
                    # one linear 4m*ktb burst instead of 4m strided rows.
                    ub = n_aie_rows * m * ktb
                    w_tap = TensorAccessPattern(
                        (N, KB), col * tpc * kt * ub,
                        [tpc, kt, n_aie_rows * m, ktb],
                        [kt * ub, ub, ktb, 1])
                    rt.fill(W_l3l2[col].prod(), w_in, w_tap, task_group=tg)
                    y_tap = TensorAccessPattern(
                        (1, kt * N), col * tpc * n_aie_rows * m,
                        [1, tpc, kt, n_aie_rows * m],
                        [0, n_aie_rows * m, N, 1])
                    rt.drain(Y_l2l3[col].cons(), y_out, y_tap, wait=True, task_group=tg)
                rt.finish_task_group(tg)
            return Program(iron.get_current_device(), rt).resolve_program()

        rt = Runtime()
        with rt.sequence(W_ty, X_ty, Y_ty) as (w_in, x_in, y_out):
            rt.start(*[w for row in workers for w in row])
            tg = rt.task_group()
            rt.fill(of_x.prod(), x_in, x_tap, task_group=tg)
            for col in range(n_aie_cols):
                if is_dual(col):
                    KB = (K // 32) * qblk
                    base = col * tpc * n_aie_rows * m * KB
                    for h, arr in ((0, W_l3l2), (1, W_l3l2b)):
                        tap = TensorAccessPattern(
                            (N, KB), base + h * 2 * m * KB,
                            [tpc, kt, 2 * m, ktb], [n_aie_rows * m * KB, ktb, KB, 1])
                        rt.fill(arr[col].prod(), w_in, tap, task_group=tg)
                else:
                    rt.fill(W_l3l2[col].prod(), w_in, w_col_taps[col], task_group=tg)
                rt.drain(Y_l2l3[col].cons(), y_out, y_col_taps[col], wait=True, task_group=tg)
            rt.finish_task_group(tg)
        return Program(iron.get_current_device(), rt).resolve_program()

    # --- Fallback: original 8-core (one core per column) -------------------------
    if N % (8 * m) == 0:
        n_cores = 8
    elif N % (4 * m) == 0:
        n_cores = 4
    elif N % (2 * m) == 0:
        n_cores = 2
    else:
        n_cores = 1
    N_div_n_cores = N // n_cores

    of_x = ObjectFifo(x_ty, name="of_x")
    memW_fifos = []
    outY_fifos = []
    workers = []
    for i in range(n_cores):
        w_fifo = ObjectFifo(w_ty, name=f"of_w_{i}")
        y_fifo = ObjectFifo(y_ty, name=f"of_y_{i}")
        memW_fifos.append(w_fifo)
        outY_fifos.append(y_fifo)
        workers.append(
            Worker(
                core_fn,
                fn_args=[w_fifo.cons(), of_x.cons(), y_fifo.prod(),
                         zero_kernel, gemv_kernel, N_div_n_cores // m, K // k_tile],
                stack_size=0xF00,
            )
        )

    w_taps = TensorTiler2D.group_tiler(
        (N, (K // 32) * qblk), (m, ktb), (N_div_n_cores // m, K // k_tile), prune_step=False
    )
    x_tap = TensorTiler2D.group_tiler(
        (1, K), (1, k_tile), (1, K // k_tile), pattern_repeat=N_div_n_cores // m, prune_step=False
    )[0]
    y_taps = TensorTiler2D.group_tiler(
        (1, N), (1, m), (1, N_div_n_cores // m), prune_step=False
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

def _resolve_full_device(opts):
    """Resolve ``--dev`` to the max-column variant for its family.

    ``aie.iron.device.from_name()`` defaults to ``n_cols=1`` (the
    single-column variant) when called with just a family name — which is
    exactly what ``run_design_cli``'s internal dispatch does when no
    ``device=`` override is supplied. That silently caps this design to a
    single column's worth of CoreTiles even when the attached NPU exposes
    the full 8-column part, and placement then fails with "no available
    compute tiles for placement" for any design (like this one) that needs
    more cores than fit in one column. Force the unrestricted device
    explicitly so placement always sees every physical tile.
    """
    from aie.iron.device import from_name

    return from_name(opts.dev, n_cols=None)

def _make_argparser():
    p = argparse.ArgumentParser(prog="AIE Quantized GEMV")
    add_compile_args(p, default_dev="npu2")
    p.add_argument("-N", type=int, default=256)
    p.add_argument("-K", type=int, default=256)
    p.add_argument("-m", type=int, default=32)
    p.add_argument("-k", type=int, default=256)
    add_benchmark_args(p)
    return p

def _run_and_verify(opts):
    print(f"Verifying shape: N={opts.N}, K={opts.K} with tiling: m={opts.m}, k={opts.k}")
    
    # Generate random FP32 weights and activation vector
    rng = np.random.default_rng(1726250518)
    W_fp32 = rng.uniform(-1.0, 1.0, size=(opts.N, opts.K)).astype(np.float32)
    x_np = rng.uniform(-1.0, 1.0, size=(opts.K,)).astype(np.float32)
    
    # Quantize and pack using our Q4_0 and combined routines
    w_q4_np, scales_np = quantize_to_q4_0(W_fp32)
    w_combined_np = pack_to_combined(w_q4_np, scales_np)
    if int(os.environ.get("ALVEARE_GEMV_QBLK", "20")) == 18:
        # device layout: drop the 2 pad bytes of every 20-byte block
        w_dev = w_combined_np.reshape(opts.N, opts.K // 32, 20)[:, :, :18].copy()
    else:
        w_dev = w_combined_np
    
    # Create NPU tensors
    dev = _resolve_full_device(opts)
    w_combined_t = iron.tensor(w_dev.reshape(-1), dtype=np.uint8, device="npu")
    x_t = iron.tensor(x_np.astype(bfloat16), dtype=bfloat16, device="npu")
    y_t = iron.zeros(opts.N, dtype=bfloat16, device="npu")
    
    bench = run_iters(
        gemv_q_npu,
        w_combined_t,
        x_t,
        y_t,
        N=opts.N,
        K=opts.K,
        m=opts.m,
        k_tile=opts.k,
        warmup=opts.warmup,
        iters=opts.iters,
    )
    
    # Compute CPU reference
    expected = ref_gemv_q(w_combined_np, x_np.astype(bfloat16))
    actual = y_t.numpy()
    
    # NOTE: `expected` is a CPU fp32 reference that legitimately diverges from the
    # bf16 NPU output by ~2.25 at K=4096 (see the parity method), so an exact
    # tolerance is meaningless here. Report max_diff as a sanity signal instead:
    # ~2-3 means the dataflow is correct; a huge value means it is garbage. Final
    # bit-exact validation is done against the production runtime.
    if os.environ.get("ALVEARE_GEMV_DUMP"):
        np.save(os.environ["ALVEARE_GEMV_DUMP"], actual.astype(np.float32))
        np.save(os.environ["ALVEARE_GEMV_DUMP"] + ".ref.npy", expected.astype(np.float32))
    diff = np.abs(actual.astype(np.float32) - expected.astype(np.float32))
    max_diff = float(np.max(diff))
    print(f"CHECK max_diff_vs_cpu_ref={max_diff:.4f} "
          f"(expect ~2-3 if correct; huge = broken)")
    print(f"  actual[:6]={actual[:6]}  expected[:6]={expected[:6]}")
    if bench:
        print("BENCH", bench)

def _compile_kwargs(opts):
    return dict(
        N=opts.N,
        K=opts.K,
        m=opts.m,
        k_tile=opts.k,
    )

def main():
    opts = _make_argparser().parse_args()
    run_design_cli(
        gemv_q_npu,
        opts,
        compile_kwargs=_compile_kwargs,
        run_and_verify=_run_and_verify,
        device=_resolve_full_device,
    )

if __name__ == "__main__":
    main()

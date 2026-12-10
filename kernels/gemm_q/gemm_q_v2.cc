// Batched Q4 GEMM, v2 core for the 32-core design (ALVEARE_GEMM_V2=1).
//   y[n, b] += sum_k dequant(w)[n, k] * x[b, k]
// with aie::mmul<8, 8, 8> (C[8 rows][8 batch] += A[8 rows][8 k] * B[8 k][8 batch]).
//
// Differences from gemm_q.cc (v1):
//   * the weights are the A operand: each dequantized 32-weight block is stored as
//     four 8-wide chunks straight into the [ki][row][8] layout mmul reads, so the
//     per-tile transpose pass is gone;
//   * x arrives pre-tiled by the host as [k/8][batch/8][8 k][8 batch] (the mmul B
//     layout), y leaves as [row/8][batch/8][8 row][8 batch]: every operand is one
//     aligned contiguous vector load/store, no gathers.
// The host (NpuRegistry::run_gemm, manifest "layout": "v2") does the x tiling and
// y un-tiling; tools/ref and gemm_q.py's verify do the same.
#include <stdint.h>
#include <aie_api/aie.hpp>

#ifndef DIM_M
#define DIM_M 16
#endif
#ifndef DIM_K
#define DIM_K 256
#endif
#ifndef DIM_B
#define DIM_B 16
#endif
#ifndef QBLK
#define QBLK 18
#endif

static constexpr int R = 8;            // rows per mmul (output rows)
static constexpr int S = 8;            // k per mmul
static constexpr int T = 8;            // batch per mmul
static constexpr int NBB = DIM_B / T;  // batch blocks
static constexpr int NKI = DIM_K / S;  // k steps per call
static_assert(DIM_B % T == 0, "DIM_B must be a multiple of 8");
static_assert(DIM_M % R == 0, "DIM_M must be a multiple of 8");

// One 8-row tile of dequantized weights, mmul A layout: wa[ki][row][8].
alignas(64) static bfloat16 wa[NKI * R * S];

extern "C" {

// W_ROW_BLOCKS: Q4 blocks per weight row in the w buffer (default: one call's
// DIM_K). Larger when a call covers only part of each row (flex x-split: w holds
// k_tile columns and each call takes DIM_K of them, from block kofs).
#ifndef W_ROW_BLOCKS
#define W_ROW_BLOCKS (DIM_K / 32)
#endif

static inline void gemm_q_impl(const uint8_t *restrict w, const bfloat16 *restrict x, float *restrict y,
                               int kofs) {
  using MMUL = aie::mmul<R, S, T, bfloat16, bfloat16, accfloat>;
  constexpr int NB = DIM_K / 32;  // Q4 blocks per row per call

  for (int mi = 0; mi < DIM_M / R; ++mi) {
    // Dequantize 8 rows into wa: one flat loop over the R*NB blocks so the
    // compiler can software-pipeline it (an 8-iteration inner loop is too short).
    // No i / NB, i % NB per block: NB is 22 for k_tile 704 and the core has no
    // divider (a software division per block). Row and block advance by counters.
    const uint8_t *blk = &w[(mi * R * W_ROW_BLOCKS + kofs) * QBLK];
    int r = 0, b = 0;
    for (int i = 0; i < R * NB; ++i)
      chess_prepare_for_pipelining chess_loop_range(R * NB, R * NB) {
        // Same dequant as gemv_q_v4.cc: one unaligned 32-byte load covers the
        // nibbles and the bf16 scale (a separate scalar load is miscompiled).
        aie::vector<int8_t, 32> raw = aie::load_unaligned_v<32>((const int8_t *)blk);
        aie::vector<int16_t, 32> qi = raw.extract<16>(0).cast_to<int4>().unpack().unpack();
        aie::vector<bfloat16, 32> wq = aie::concat(aie::to_float<bfloat16>(qi.extract<16>(0)),
                                                   aie::to_float<bfloat16>(qi.extract<16>(1)));
        bfloat16 s = raw.cast_to<bfloat16>()[8];
        aie::vector<bfloat16, 32> wd = aie::mul(wq, s).to_vector<bfloat16>();
        bfloat16 *dst = &wa[(b * 4) * R * S + r * S];
        aie::store_v(dst + 0 * R * S, wd.extract<8>(0));
        aie::store_v(dst + 1 * R * S, wd.extract<8>(1));
        aie::store_v(dst + 2 * R * S, wd.extract<8>(2));
        aie::store_v(dst + 3 * R * S, wd.extract<8>(3));
        blk += QBLK;
        if (++b == NB) { b = 0; ++r; blk += (W_ROW_BLOCKS - NB) * QBLK; }
      }

    float *yt = &y[mi * NBB * R * T];
    if constexpr (NBB == 2) {
      MMUL C0(aie::load_v<R * T>(yt));
      MMUL C1(aie::load_v<R * T>(yt + R * T));
      for (int ki = 0; ki < NKI; ++ki)
        chess_prepare_for_pipelining {
          aie::vector<bfloat16, R * S> a = aie::load_v<R * S>(&wa[ki * R * S]);
          C0.mac(a, aie::load_v<S * T>(&x[(ki * NBB + 0) * S * T]));
          C1.mac(a, aie::load_v<S * T>(&x[(ki * NBB + 1) * S * T]));
        }
      aie::store_v(yt, C0.template to_vector<float>());
      aie::store_v(yt + R * T, C1.template to_vector<float>());
    } else {
      for (int bb = 0; bb < NBB; ++bb) {
        MMUL C(aie::load_v<R * T>(yt + bb * R * T));
        for (int ki = 0; ki < NKI; ++ki)
          chess_prepare_for_pipelining {
            C.mac(aie::load_v<R * S>(&wa[ki * R * S]),
                  aie::load_v<S * T>(&x[(ki * NBB + bb) * S * T]));
          }
        aie::store_v(yt + bb * R * T, C.template to_vector<float>());
      }
    }
  }
}


void gemm_q(const uint8_t *restrict w, const bfloat16 *restrict x, float *restrict y) {
  gemm_q_impl(w, x, y, 0);
}

void gemm_q_part(const uint8_t *restrict w, const bfloat16 *restrict x, float *restrict y, int32_t kofs) {
  gemm_q_impl(w, x, y, kofs);
}

}

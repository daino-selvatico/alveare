// v4 core loop for the fused-FFN gate/up projections (same ABI and weight layout
// as ffn_compute_gate_up.cc). Native int4 unpack, natural-order x, one vector
// accumulator per row, pipelined. See kernels/gemv_q/gemv_q_v4.cc.
#include <stdint.h>
#include <aie_api/aie.hpp>
// Bytes per 32-weight Q4 block: 20 (legacy, padded) or 18 (no pad; scale at 16).
#ifndef QBLK
#define QBLK 20
#endif
#ifndef DIM_M
#define DIM_M 32
#endif
#ifndef DIM_K
#define DIM_K 256
#endif
extern float gate_accum[DIM_M];
extern float up_accum[DIM_M];
extern "C" {
static inline __attribute__((always_inline)) void
dq(const uint8_t *blk, aie::vector<bfloat16, 32> &w) {
    // One 32-byte unaligned load covers nibbles + scale (a separate scalar scale
    // load next to it is miscompiled by Peano, see gemv_q_v4.cc).
    aie::vector<int8_t, 32> raw = aie::load_unaligned_v<32>((const int8_t *)blk);
    aie::vector<int16_t, 32> qi = raw.extract<16>(0).cast_to<int4>().unpack().unpack();
    aie::vector<bfloat16, 32> wq = aie::concat(aie::to_float<bfloat16>(qi.extract<16>(0)),
                                               aie::to_float<bfloat16>(qi.extract<16>(1)));
    bfloat16 s = raw.cast_to<bfloat16>()[8];
    w = aie::mul(wq, s).to_vector<bfloat16>();
}
void ffn_compute_gate_up(const uint8_t *restrict w_gate, const uint8_t *restrict w_up,
                         const bfloat16 *restrict x, int h_offset) {
    constexpr int NB = DIM_K / 32;
    for (int r = 0; r < DIM_M; ++r)
        chess_prepare_for_pipelining {
        aie::accum<accfloat, 32> ag = aie::zeros<accfloat, 32>();
        aie::accum<accfloat, 32> au = aie::zeros<accfloat, 32>();
        const uint8_t *rg = &w_gate[r * NB * QBLK];
        const uint8_t *ru = &w_up[r * NB * QBLK];
        for (int b = 0; b < NB; ++b) {
            aie::vector<bfloat16, 32> wg, wu;
            dq(rg + b * QBLK, wg);
            dq(ru + b * QBLK, wu);
            aie::vector<bfloat16, 32> xv = aie::load_unaligned_v<32>(&x[h_offset + b * 32]);
            ag = aie::mac(ag, wg, xv);
            au = aie::mac(au, wu, xv);
        }
        gate_accum[r] = gate_accum[r] + aie::reduce_add(ag.to_vector<float>());
        up_accum[r] = up_accum[r] + aie::reduce_add(au.to_vector<float>());
    }
}
}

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

#ifndef DIM_H
#define DIM_H 2048
#endif

#ifndef DIM_HOUT
#define DIM_HOUT DIM_H
#endif

#ifndef DIM_IC
#define DIM_IC 2048
#endif


extern float y_accum[DIM_HOUT];
extern bfloat16 act_all[DIM_IC];

extern "C" {
// v4 core loop (same ABI/layout as ffn_accumulate_down.cc): native int4 unpack,
// natural-order activations, rows pipelined.
void ffn_accumulate_down(const uint8_t *restrict w_down, int h_offset, int ic_offset) {
    constexpr int NB = DIM_M / 32;
    for (int r = 0; r < DIM_K; ++r)
        chess_prepare_for_pipelining {
        aie::accum<accfloat, 32> acc = aie::zeros<accfloat, 32>();
        const uint8_t *row = &w_down[r * NB * QBLK];
        for (int b = 0; b < NB; ++b) {
            aie::vector<int8_t, 32> raw = aie::load_unaligned_v<32>((const int8_t *)(row + b * QBLK));
            aie::vector<int16_t, 32> qi = raw.extract<16>(0).cast_to<int4>().unpack().unpack();
            aie::vector<bfloat16, 32> wq = aie::concat(aie::to_float<bfloat16>(qi.extract<16>(0)),
                                                       aie::to_float<bfloat16>(qi.extract<16>(1)));
            bfloat16 s = raw.cast_to<bfloat16>()[8];
            acc = aie::mac(acc, aie::mul(wq, s).to_vector<bfloat16>(),
                           aie::load_v<32>(&act_all[ic_offset + b * 32]));
        }
        y_accum[h_offset + r] = y_accum[h_offset + r] + aie::reduce_add(acc.to_vector<float>());
    }
}
}

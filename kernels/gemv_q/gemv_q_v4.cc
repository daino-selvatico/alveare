// Variant v4: DROP-IN for production gemv_q.cc. Same 20-byte block layout
// (16 B signed int4 nibbles in native order + bf16 scale @16 + 2 pad), same
// bf16 y ABI and same per-call y += sum rounding. Changes: native int4 unpack
// (no shift-through-accumulator), x in natural order (no filter_even/odd),
// one vector accumulator per row (one reduce per row per call).
#include <stdint.h>
#include <aie_api/aie.hpp>
#ifndef DIM_M
#define DIM_M 32
#endif
#ifndef DIM_K
#define DIM_K 256
#endif
// Bytes per Q4 block of 32 weights: 20 = legacy (16 nibbles + bf16 scale + 2 pad),
// 18 = packed (no pad; -10% DMA traffic). The scale is at byte 16 in both.
#ifndef QBLK
#define QBLK 20
#endif
extern "C" {
void gemv_q(const uint8_t *restrict w_combined, const bfloat16 *restrict x, bfloat16 *restrict y) {
  constexpr int NB = DIM_K / 32;
  for (int r = 0; r < DIM_M; ++r)
    chess_prepare_for_pipelining {
    aie::accum<accfloat, 32> acc = aie::zeros<accfloat, 32>();
    const uint8_t *row = &w_combined[r * NB * QBLK];
    for (int b = 0; b < NB; ++b) {
      const uint8_t *blk = row + b * QBLK;
      // One 32-byte unaligned load covers nibbles (bytes 0..15) and the scale (16..17).
      // NOTE: a separate scalar `*(bfloat16*)&blk[16]` is MISCOMPILED by Peano here
      // (it extracts lane 8 of the raw aligned load, before the vshift realignment).
      aie::vector<int8_t, 32> raw = aie::load_unaligned_v<32>((const int8_t *)blk);
      aie::vector<int4, 32> q4 = raw.extract<16>(0).cast_to<int4>();
      aie::vector<int16_t, 32> qi = q4.unpack().unpack();
      aie::vector<bfloat16, 32> wq = aie::concat(aie::to_float<bfloat16>(qi.extract<16>(0)), aie::to_float<bfloat16>(qi.extract<16>(1)));
      bfloat16 s = raw.cast_to<bfloat16>()[8];
      acc = aie::mac(acc, aie::mul(wq, s).to_vector<bfloat16>(), aie::load_v<32>(x + b * 32));
    }
    y[r] = (bfloat16)((float)y[r] + aie::reduce_add(acc.to_vector<float>()));
  }
}
}

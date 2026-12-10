// Weight-stationary Q4 GEMM core for many rows (prefill, Whisper encoder).
//
// One core step covers one m-row weight tile across NRB blocks of DIM_B rows:
//   gemm_ws_dequant(w, kofs)  dequantize DIM_M rows x DIM_K columns of the Q4
//                             block (from Q4 block kofs) into wa, once;
//   gemm_ws_mac(x, rb)        acc[rb] += wa * x  for row block rb (x: DIM_B rows
//                             x DIM_K, mmul B layout [k/8][b/8][8 k][8 b]);
//   gemm_ws_store(y, rb)      acc[rb] -> bf16 y (C layout [m/8][b/8][8 n][8 b])
//                             and zero it for the next tile.
// The weight is read and dequantized once per NRB row blocks (the v2 core,
// gemm_q_v2.cc, does it once per DIM_B rows), and the K accumulation stays on
// the core (fp32), so the host gets the final bf16 tile, no K partials.
#include <stdint.h>
#include <aie_api/aie.hpp>

#ifndef DIM_M
#define DIM_M 16
#endif
#ifndef DIM_K
#define DIM_K 352
#endif
#ifndef DIM_B
#define DIM_B 16
#endif
#ifndef NRB
#define NRB 8
#endif
#ifndef QBLK
#define QBLK 18
#endif
#ifndef W_ROW_BLOCKS
#define W_ROW_BLOCKS (DIM_K / 32)
#endif

static constexpr int R = 8, S = 8, T = 8;
static constexpr int NMI = DIM_M / R;    // 8-row tiles
static constexpr int NBB = DIM_B / T;    // 8-row batch blocks
static constexpr int NKI = DIM_K / S;    // k steps
static constexpr int NB = DIM_K / 32;    // Q4 blocks per row per call
static_assert(DIM_M % R == 0 && DIM_B % T == 0 && DIM_K % 32 == 0, "tile sizes");

// wa[mi][ki][8 rows][8 k]: mmul A operands of the dequantized tile.
alignas(64) static bfloat16 wa[NMI * NKI * R * S];
// acc[rb][mi][bb][8 n][8 b]: fp32 accumulators, zeroed by gemm_ws_store.
alignas(64) static float acc[NRB * NMI * NBB * R * T];
static bool acc_ready = false;

extern "C" {

void gemm_ws_dequant(const uint8_t *restrict w, int32_t kofs) {
  if (!acc_ready) {   // first call of this core: zero the accumulators
    for (int i = 0; i < NRB * NMI * NBB * R * T; i += 16)
      aie::store_v(acc + i, aie::zeros<float, 16>());
    acc_ready = true;
  }
  const uint8_t *blk = w + kofs * QBLK;
  int r = 0, b = 0;
  for (int i = 0; i < DIM_M * NB; ++i)
    chess_prepare_for_pipelining chess_loop_range(DIM_M * NB, DIM_M * NB) {
      aie::vector<int8_t, 32> raw = aie::load_unaligned_v<32>((const int8_t *)blk);
      aie::vector<int16_t, 32> qi = raw.extract<16>(0).cast_to<int4>().unpack().unpack();
      aie::vector<bfloat16, 32> wq = aie::concat(aie::to_float<bfloat16>(qi.extract<16>(0)),
                                                 aie::to_float<bfloat16>(qi.extract<16>(1)));
      bfloat16 s = raw.cast_to<bfloat16>()[8];
      aie::vector<bfloat16, 32> wd = aie::mul(wq, s).to_vector<bfloat16>();
      // row r = mi * 8 + rl; block b covers k steps 4b .. 4b+3
      bfloat16 *dst = &wa[((r >> 3) * NKI + b * 4) * R * S + (r & 7) * S];
      aie::store_v(dst + 0 * R * S, wd.extract<8>(0));
      aie::store_v(dst + 1 * R * S, wd.extract<8>(1));
      aie::store_v(dst + 2 * R * S, wd.extract<8>(2));
      aie::store_v(dst + 3 * R * S, wd.extract<8>(3));
      blk += QBLK;
      if (++b == NB) { b = 0; ++r; blk += (W_ROW_BLOCKS - NB) * QBLK; }
    }
}

void gemm_ws_mac(const bfloat16 *restrict x, int32_t rb) {
  using MMUL = aie::mmul<R, S, T, bfloat16, bfloat16, accfloat>;
  float *a = acc + rb * (NMI * NBB * R * T);
  for (int mi = 0; mi < NMI; ++mi) {
    const bfloat16 *wm = wa + mi * NKI * R * S;
    float *am = a + mi * NBB * R * T;
    static_assert(NBB == 2, "DIM_B 16");
    MMUL C0(aie::load_v<R * T>(am));
    MMUL C1(aie::load_v<R * T>(am + R * T));
    for (int ki = 0; ki < NKI; ++ki)
      chess_prepare_for_pipelining chess_loop_range(NKI, NKI) {
        aie::vector<bfloat16, R * S> av = aie::load_v<R * S>(wm + ki * R * S);
        C0.mac(av, aie::load_v<S * T>(x + (ki * NBB + 0) * S * T));
        C1.mac(av, aie::load_v<S * T>(x + (ki * NBB + 1) * S * T));
      }
    aie::store_v(am, C0.template to_vector<float>());
    aie::store_v(am + R * T, C1.template to_vector<float>());
  }
}

void gemm_ws_store(bfloat16 *restrict y, int32_t rb) {
  float *a = acc + rb * (NMI * NBB * R * T);
  for (int i = 0; i < NMI * NBB * R * T; i += 16) {
    aie::accum<accfloat, 16> v;
    v.from_vector(aie::load_v<16>(a + i));
    aie::store_v(y + i, v.template to_vector<bfloat16>());
    aie::store_v(a + i, aie::zeros<float, 16>());
  }
}

}

#pragma once
// Host side of the "v2" gemm layout (kernels/gemm_q/gemm_q_v2.cc): the 32-core
// gemm takes x pre-tiled as mmul B operands and returns y as mmul C tiles, so
// that every load/store on the NPU core is one contiguous vector. Header-only and
// free of XRT so it can be unit-tested without hardware.
//
//   x (B, K) row-major  ->  [K/k_tile][k_tile/8][B/8][8 k][8 b]
//   y [N/m][m/8][B/8][8 n][8 b] fp32  ->  (B, N) row-major
#include <cstddef>
#include <cstdint>

namespace alveare {

inline void gemm_v2_tile_x(const uint16_t* x, int B, int K, int k_tile, uint16_t* out) {
    const int NBB = B / 8;
    for (int b = 0; b < B; ++b) {
        const uint16_t* row = x + size_t(b) * K;
        const int bb = b / 8, bl = b % 8;
        for (int k = 0; k < K; ++k) {
            const int c = k / k_tile, kl = k % k_tile;
            const size_t idx = size_t(c) * B * k_tile + size_t(kl / 8) * NBB * 64 +
                               size_t(bb) * 64 + size_t(kl % 8) * 8 + bl;
            out[idx] = row[k];
        }
    }
}

// Calls emit(b, n, value) for every output element.
template <typename F>
inline void gemm_v2_untile_y(const float* y, int N, int B, int m, F&& emit) {
    const int NBB = B / 8;
    size_t idx = 0;
    for (int g = 0; g < N / m; ++g)
        for (int mi = 0; mi < m / 8; ++mi)
            for (int bb = 0; bb < NBB; ++bb)
                for (int t = 0; t < 8; ++t)
                    for (int bl = 0; bl < 8; ++bl)
                        emit(bb * 8 + bl, g * m + mi * 8 + t, y[idx++]);
}

}  // namespace alveare

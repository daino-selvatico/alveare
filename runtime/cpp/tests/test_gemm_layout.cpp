// Host tiling of the v2 gemm (no NPU): checks gemm_layout.h against the index
// formulas of kernels/gemm_q/gemm_q.py (tile_x_v2 / untile_y_v2), and that a
// CPU emulation of the kernel's tiles reproduces a plain matmul.
#include "alveare/gemm_layout.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

int main() {
    const int B = 16, K = 512, k_tile = 256, N = 64, m = 16, NBB = B / 8;
    std::vector<uint16_t> x(size_t(B) * K), xt(x.size(), 0xFFFF);
    for (size_t i = 0; i < x.size(); ++i) x[i] = uint16_t(i);
    alveare::gemm_v2_tile_x(x.data(), B, K, k_tile, xt.data());
    for (int b = 0; b < B; ++b)
        for (int k = 0; k < K; ++k) {
            int c = k / k_tile, kl = k % k_tile;
            size_t idx = size_t(c) * B * k_tile + (kl / 8) * NBB * 64 + (b / 8) * 64 + (kl % 8) * 8 + b % 8;
            CHECK(xt[idx] == x[size_t(b) * K + k]);
        }

    // Emulate the kernel: C tile [8 n][8 b] += A[8 n][8 k] * B[8 k][8 b] with the
    // device y order; untile must give W x^T.
    std::vector<float> W(size_t(N) * K), xf(size_t(B) * K);
    for (size_t i = 0; i < W.size(); ++i) W[i] = float(int(i * 7 % 13) - 6);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = float(int(i * 5 % 11) - 5);
    std::vector<float> ydev(size_t(N) * B, 0.0f);
    for (int g = 0; g < N / m; ++g)
        for (int c = 0; c < K / k_tile; ++c)
            for (int mi = 0; mi < m / 8; ++mi)
                for (int bb = 0; bb < NBB; ++bb)
                    for (int ki = 0; ki < k_tile / 8; ++ki)
                        for (int t = 0; t < 8; ++t)
                            for (int bl = 0; bl < 8; ++bl) {
                                float acc = 0;
                                for (int s = 0; s < 8; ++s) {
                                    int n = g * m + mi * 8 + t, k = c * k_tile + ki * 8 + s;
                                    acc += W[size_t(n) * K + k] * xf[size_t(bb * 8 + bl) * K + k];
                                }
                                ydev[size_t(g) * m * B + mi * NBB * 64 + bb * 64 + t * 8 + bl] += acc;
                            }
    int seen = 0;
    alveare::gemm_v2_untile_y(ydev.data(), N, B, m, [&](int b, int n, float v) {
        float ref = 0;
        for (int k = 0; k < K; ++k) ref += W[size_t(n) * K + k] * xf[size_t(b) * K + k];
        CHECK(std::fabs(ref - v) < 1e-3f);
        ++seen;
    });
    CHECK(seen == N * B);
    std::puts("gemm_layout OK");
    return 0;
}

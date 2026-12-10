// Mixture-of-experts FFN for gemma-4-26B-A4B (llama.cpp src/models/gemma4.cpp):
//   shared = post_ffw_norm_1( down( gelu(gate(x2)) * up(x2) ) ),  x2 = ffn_norm(h)
//   router = softmax( W_r · (rmsnorm(h) / sqrt(H) * s_r) ) -> top-k, renormalized
//   moe    = post_ffw_norm_2( sum_k w_k * s_down[e_k] * down_e( gelu(g_e) * u_e ) ),
//            with the experts reading pre_ffw_norm_2(h)
//   out    = shared + moe   (run_layer then applies post_ffw_norm and the residual)
// h is the post-attention residual stream (scratch_.x_post_attn).
#include "alveare/model.h"
#include "alveare/fused_ops.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <numeric>

namespace alveare {

static void rmsnorm_f(const float* x, const float* w, float* out, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const float r = 1.0f / std::sqrt(float(ss / n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * r * (w ? w[i] : 1.0f);
}

void Model::run_moe_ffn(const LayerWeights& lw, int layer, bf16* out) {
    const int H = config_.hidden_size;
    const int I = config_.intermediate_size;
    const int E = config_.num_experts;
    const int TOPK = config_.num_experts_per_tok;
    const int Ie = config_.moe_intermediate_size;
    const float eps = config_.rms_norm_eps;
    auto& m = moe_;
    m.gu.resize(size_t(std::max(2 * I, TOPK * 2 * Ie)));
    m.act.resize(size_t(std::max(I, TOPK * Ie)));
    m.y.resize(size_t(TOPK) * H);
    m.hf.resize(H); m.tmp.resize(H); m.acc.resize(H); m.shared.resize(H);
    m.logits.resize(E);
    m.xe.resize(H);

    const bool fused = !lw.shared_gu_tiles.empty();
    if (!fused) {
        // Shared expert (dense FFN) on x_norm2 = ffn_norm(h), as separate gemvs.
        reg_.run_gemv(I, H, lw.w_gate, scratch_.x_norm2.data(), m.gu.data());
        reg_.run_gemv(I, H, lw.w_up, scratch_.x_norm2.data(), m.gu.data() + I);
        run_fast_geglu_avx2(m.gu.data(), m.act.data(), I);
        reg_.run_gemv(H, I, lw.w_down, m.act.data(), m.y.data());
        for (int i = 0; i < H; ++i) m.tmp[i] = m.y[i].to_float();
        rmsnorm_f(m.tmp.data(), lw.post_ffw_norm_1.data(), m.shared.data(), H, eps);
    }

    // 2. Router (CPU, f32).
    for (int i = 0; i < H; ++i) m.hf[i] = scratch_.x_post_attn[i].to_float();
    rmsnorm_f(m.hf.data(), nullptr, m.tmp.data(), H, eps);
    const float inv_sqrt_h = 1.0f / std::sqrt(float(H));
    for (int i = 0; i < H; ++i) m.tmp[i] *= inv_sqrt_h * lw.router_scale[i];
    for (int e = 0; e < E; ++e) {
        const float* w = &lw.router_w[size_t(e) * H];
        float s = 0.0f;
        for (int i = 0; i < H; ++i) s += w[i] * m.tmp[i];
        m.logits[e] = s;
    }
    const float mx = *std::max_element(m.logits.begin(), m.logits.end());
    float z = 0.0f;
    for (int e = 0; e < E; ++e) { m.logits[e] = std::exp(m.logits[e] - mx); z += m.logits[e]; }
    for (int e = 0; e < E; ++e) m.logits[e] /= z;
    m.order.resize(E);
    std::iota(m.order.begin(), m.order.end(), 0);
    std::partial_sort(m.order.begin(), m.order.begin() + TOPK, m.order.end(),
                      [&](int a, int b) { return m.logits[a] > m.logits[b]; });
    float wsum = 0.0f;
    for (int k = 0; k < TOPK; ++k) wsum += m.logits[m.order[k]];
    wsum = std::max(wsum, 6.103515625e-5f);
    last_experts_.assign(m.order.begin(), m.order.begin() + TOPK);

    // 3. Routed experts on pre_ffw_norm_2(h).
    rmsnorm_f(m.hf.data(), lw.pre_ffw_norm_2.data(), m.tmp.data(), H, eps);
    for (int i = 0; i < H; ++i) m.xe[i] = bf16(m.tmp[i]);
    // One device batch for the routed experts AND (when fused) the shared
    // expert: its gate++up rows are tiles of the experts' (2*Ie, H) shape and its
    // down is K-chunks of the experts' (H, Ie) shape.
    const int ns_gu = fused ? int(lw.shared_gu_tiles.size()) : 0;
    const int ns_dn = fused ? int(lw.shared_down_chunks.size()) : 0;
    m.sel_gu.clear(); m.sel_down.clear(); m.act_in.clear();
    std::vector<const void*> x_in;
    for (int k = 0; k < TOPK; ++k) {
        m.sel_gu.push_back(lw.exp_gate_up[m.order[k]]);
        m.sel_down.push_back(lw.exp_down[m.order[k]]);
        x_in.push_back(m.xe.data());
    }
    for (int t = 0; t < ns_gu; ++t) { m.sel_gu.push_back(lw.shared_gu_tiles[t]); x_in.push_back(scratch_.x_norm2.data()); }
    for (int c = 0; c < ns_dn; ++c) m.sel_down.push_back(lw.shared_down_chunks[c]);
    m.gu.resize(m.sel_gu.size() * size_t(2 * Ie));
    m.act.resize(size_t(TOPK) * Ie + size_t(I));
    m.y.resize(m.sel_down.size() * size_t(H));
    reg_.run_gemv_multi_in_batch(2 * Ie, H, m.sel_gu, x_in, m.gu.data());
    for (int k = 0; k < TOPK; ++k) {
        run_fast_geglu_avx2(m.gu.data() + size_t(k) * 2 * Ie, m.act.data() + size_t(k) * Ie, Ie);
        m.act_in.push_back(m.act.data() + size_t(k) * Ie);
    }
    if (fused) {
        bf16* sact = m.act.data() + size_t(TOPK) * Ie;   // shared act (I), gate++up at gu[TOPK*2Ie]
        run_fast_geglu_avx2(m.gu.data() + size_t(TOPK) * 2 * Ie, sact, I);
        for (int c = 0; c < ns_dn; ++c) m.act_in.push_back(sact + size_t(c) * Ie);
    }
    reg_.run_gemv_multi_in_batch(H, Ie, m.sel_down, m.act_in, m.y.data());
    if (fused) {
        std::fill(m.tmp.begin(), m.tmp.end(), 0.0f);
        for (int c = 0; c < ns_dn; ++c) {
            const bf16* y = m.y.data() + size_t(TOPK + c) * H;
            for (int i = 0; i < H; ++i) m.tmp[i] += y[i].to_float();
        }
        rmsnorm_f(m.tmp.data(), lw.post_ffw_norm_1.data(), m.shared.data(), H, eps);
    }
    std::fill(m.acc.begin(), m.acc.end(), 0.0f);
    for (int k = 0; k < TOPK; ++k) {
        const int e = m.order[k];
        const float w = m.logits[e] / wsum * lw.exp_down_scale[e];
        const bf16* y = m.y.data() + size_t(k) * H;
        for (int i = 0; i < H; ++i) m.acc[i] += w * y[i].to_float();
    }
    rmsnorm_f(m.acc.data(), lw.post_ffw_norm_2.data(), m.tmp.data(), H, eps);

    // 4. shared + moe
    for (int i = 0; i < H; ++i) out[i] = bf16(m.shared[i] + m.tmp[i]);

    // ALVEARE_DEBUG_MOE=1: per-layer values to diff against llama-eval-callback
    // (attn_out-L, ffn_moe_topk-L, ffn_mlp-L, ffn_moe-L, ffn_moe_combined-L).
    static const bool dbg = std::getenv("ALVEARE_DEBUG_MOE") != nullptr;
    if (dbg) {
        auto p3 = [&](const char* name, auto get) {
            std::fprintf(stderr, "MOEDBG L%d %s: %.4f %.4f %.4f ... %.4f %.4f %.4f\n", layer, name,
                         get(0), get(1), get(2), get(H - 3), get(H - 2), get(H - 1));
        };
        p3("attn_out", [&](int i) { return double(m.hf[i]); });
        std::fprintf(stderr, "MOEDBG L%d topk:", layer);
        for (int k = 0; k < TOPK; ++k) std::fprintf(stderr, " %d(%.3f)", m.order[k], m.logits[m.order[k]] / wsum);
        std::fprintf(stderr, "\n");
        p3("ffn_mlp", [&](int i) { return double(m.shared[i]); });
        p3("ffn_moe", [&](int i) { return double(m.tmp[i]); });
    }
}

}  // namespace alveare

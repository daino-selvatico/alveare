// Mixture-of-experts FFN for gemma-4-26B-A4B (llama.cpp src/models/gemma4.cpp):
//   shared = post_ffw_norm_1( down( gelu(gate(x2)) * up(x2) ) ),  x2 = ffn_norm(h)
//   router = softmax( W_r · (rmsnorm(h) / sqrt(H) * s_r) ) -> top-k, renormalized
//   moe    = post_ffw_norm_2( sum_k w_k * s_down[e_k] * down_e( gelu(g_e) * u_e ) ),
//            with the experts reading pre_ffw_norm_2(h)
//   out    = shared + moe   (run_layer then applies post_ffw_norm and the residual)
// h is the post-attention residual stream (scratch_.x_post_attn).
#include "alveare/model.h"
#include "alveare/npu.h"
#include "alveare/fused_ops.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <chrono>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace {
// Dot product of two float rows (router logits).
inline float dot_f32(const float* a, const float* b, int n) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    h = _mm_hadd_ps(h, h); h = _mm_hadd_ps(h, h);
    float r = _mm_cvtss_f32(h);
    for (; i < n; ++i) r += a[i] * b[i];
    return r;
#else
    float r = 0.0f;
    for (int i = 0; i < n; ++i) r += a[i] * b[i];
    return r;
#endif
}
// Scratch that keeps its storage between layers (no reallocation / zeroing:
// every user writes all the elements it reads).
template <class T> T* scratch(std::vector<T>& v, size_t n) {
    if (v.size() < n) v.resize(n);
    return v.data();
}
}  // namespace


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
        m.logits[e] = dot_f32(&lw.router_w[size_t(e) * H], m.tmp.data(), H);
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


bool Model::run_moe_layer_batch(const bf16* x, int T, int pos0, int layer, bf16* out) {
    const LayerWeights& lw = weights_.layers[layer];
    if (T <= 0 || lw.shared_gu_tiles.empty() || lw.w_qkv == kInvalidWeight ||
        config_.shared_kv_layers != 0 || config_.per_layer_input > 0)
        return false;
    const int H = config_.hidden_size;
    const int I = config_.intermediate_size;
    const int E = config_.num_experts;
    const int TOPK = config_.num_experts_per_tok;
    const int Ie = config_.moe_intermediate_size;
    const float eps = config_.rms_norm_eps;
    const bool is_sliding = (layer + 1) % config_.sliding_pattern_period != 0;
    const int hd = is_sliding ? config_.head_dim : config_.head_dim_global;
    const int nh = config_.num_attention_heads;
    const int nkv = is_sliding ? config_.num_key_value_heads : config_.num_key_value_heads_global;
    const int Nq = nh * hd, Nkv = nkv * hd;
    const int nqkv = lw.n_qkv;
    const size_t TH = size_t(T) * H;

    static const bool prof = std::getenv("ALVEARE_MOE_PROF") != nullptr;
    static double acc_ms[16] = {0};
    static const char* names[] = {"qkv","rope","attn","o","router","group","gu","geglu","down","combine"};
    auto tp = std::chrono::steady_clock::now();
    int stage = 0;
    auto mark = [&] {
        if (!prof) return;
        auto n = std::chrono::steady_clock::now();
        acc_ms[stage++] += std::chrono::duration<double, std::milli>(n - tp).count();
        tp = n;
    };
    // 1-2. Input norm, fused QKV.
    std::vector<bf16> xn(TH), qkv(size_t(T) * nqkv);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t)
        run_rmsnorm_avx2(x + size_t(t) * H, lw.attn_norm.empty() ? nullptr : lw.attn_norm.data(),
                         &xn[size_t(t) * H], H, eps);
    reg_.run_gemm_jobs(nqkv, H, {{lw.w_qkv, xn.data(), T, qkv.data()}});

    mark();
    // 3-5. q/k/v norms, RoPE, KV cache (global layers: V = K before its norm).
    std::vector<bf16> q(size_t(T) * Nq), k(size_t(T) * Nkv), v(size_t(T) * Nkv);
    std::vector<bf16> qr(size_t(T) * Nq), kr(size_t(T) * Nkv);
    const float base = is_sliding ? 10000.0f : 1000000.0f;
    const int max_seq = config_.max_position_embeddings;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        const bf16* row = &qkv[size_t(t) * nqkv];
        bf16* qt = &q[size_t(t) * Nq]; bf16* kt = &k[size_t(t) * Nkv]; bf16* vt = &v[size_t(t) * Nkv];
        std::memcpy(qt, row, size_t(Nq) * 2);
        std::memcpy(kt, row + Nq, size_t(Nkv) * 2);
        std::memcpy(vt, is_sliding ? row + Nq + Nkv : row + Nq, size_t(Nkv) * 2);
        run_multihead_rmsnorm_avx2(qt, lw.q_norm.empty() ? nullptr : lw.q_norm.data(), nh, hd, eps);
        run_multihead_rmsnorm_avx2(kt, lw.k_norm.empty() ? nullptr : lw.k_norm.data(), nkv, hd, eps);
        run_multihead_rmsnorm_avx2(vt, nullptr, nkv, hd, eps);
        run_rope_cpu_gemma(qt, pos0 + t, base, nh, &qr[size_t(t) * Nq]);
        run_rope_cpu_gemma(kt, pos0 + t, base, nkv, &kr[size_t(t) * Nkv]);
        for (int h = 0; h < nkv; ++h) {
            const size_t idx = (size_t(h) * max_seq + pos0 + t) * hd;
            std::memcpy(&k_caches_[layer][idx], &kr[size_t(t) * Nkv + size_t(h) * hd], size_t(hd) * 2);
            std::memcpy(&v_caches_[layer][idx], &vt[size_t(h) * hd], size_t(hd) * 2);
        }
    }

    mark();
    // 6-7. Attention (per row, causal on the cache), output projection.
    std::vector<bf16> ao(size_t(T) * Nq), proj(TH);
    #pragma omp parallel
    {
        std::vector<float> sc(size_t(pos0 + T) + 1), of(2 * size_t(std::max(config_.head_dim, config_.head_dim_global)));
        #pragma omp for schedule(dynamic, 4)
        for (int t = 0; t < T; ++t)
            run_attention_host(&qr[size_t(t) * Nq], pos0 + t, layer, &ao[size_t(t) * Nq], sc.data(), of.data());
    }
    mark();
    reg_.run_gemm_jobs(H, Nq, {{lw.w_o, ao.data(), T, proj.data()}});

    mark();
    // 8-9. Post-attention norm + residual (h), pre-FFN norm (x2, shared expert input).
    std::vector<bf16> h(TH), x2(TH), xe(TH);
    std::vector<int> top(size_t(T) * TOPK);
    std::vector<float> topw(size_t(T) * TOPK);
    const float inv_sqrt_h = 1.0f / std::sqrt(float(H));
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        run_fused_residual_and_norm_avx2(x + size_t(t) * H, &proj[size_t(t) * H],
            lw.post_attention_norm.empty() ? nullptr : lw.post_attention_norm.data(),
            lw.ffn_norm.empty() ? nullptr : lw.ffn_norm.data(),
            &h[size_t(t) * H], &x2[size_t(t) * H], H, eps);
        // Router (as run_moe_ffn) and the experts' input pre_ffw_norm_2(h).
        std::vector<float> hf(H), tmp(H), logits(E);
        std::vector<int> order(E);
        for (int i = 0; i < H; ++i) hf[i] = h[size_t(t) * H + i].to_float();
        rmsnorm_f(hf.data(), nullptr, tmp.data(), H, eps);
        for (int i = 0; i < H; ++i) tmp[i] *= inv_sqrt_h * lw.router_scale[i];
        for (int e = 0; e < E; ++e) logits[e] = dot_f32(&lw.router_w[size_t(e) * H], tmp.data(), H);
        const float mx = *std::max_element(logits.begin(), logits.end());
        float z = 0.0f;
        for (int e = 0; e < E; ++e) { logits[e] = std::exp(logits[e] - mx); z += logits[e]; }
        for (int e = 0; e < E; ++e) logits[e] /= z;
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + TOPK, order.end(),
                          [&](int a, int b) { return logits[a] > logits[b]; });
        float wsum = 0.0f;
        for (int j = 0; j < TOPK; ++j) wsum += logits[order[j]];
        wsum = std::max(wsum, 6.103515625e-5f);
        for (int j = 0; j < TOPK; ++j) {
            top[size_t(t) * TOPK + j] = order[j];
            topw[size_t(t) * TOPK + j] = logits[order[j]] / wsum * lw.exp_down_scale[order[j]];
        }
        rmsnorm_f(hf.data(), lw.pre_ffw_norm_2.data(), tmp.data(), H, eps);
        for (int i = 0; i < H; ++i) xe[size_t(t) * H + i] = bf16(tmp[i]);
    }

    mark();
    // 10. Experts grouped by expert: slot (t, j) -> row of its expert's job.
    std::vector<std::vector<int>> rows_of(E);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < TOPK; ++j) rows_of[top[size_t(t) * TOPK + j]].push_back(t * TOPK + j);
    const int ns_gu = int(lw.shared_gu_tiles.size()), ns_dn = int(lw.shared_down_chunks.size());
    const size_t NS = size_t(T) * TOPK;              // routed (token, expert) pairs
    static std::vector<bf16> s_xg, s_gu, s_act, s_yd, s_sgu, s_sact, s_sactc, s_sy;
    bf16* xg = scratch(s_xg, NS * H);
    bf16* gu = scratch(s_gu, NS * 2 * Ie);
    bf16* act = scratch(s_act, NS * Ie);
    bf16* yd = scratch(s_yd, NS * H);
    bf16* sgu = scratch(s_sgu, size_t(ns_gu) * T * 2 * Ie);
    bf16* sact = scratch(s_sact, size_t(T) * I);
    bf16* sact_c = scratch(s_sactc, size_t(ns_dn) * T * Ie);
    bf16* sy = scratch(s_sy, size_t(ns_dn) * TH);
    std::vector<int> slot_row(NS);                   // (t*TOPK+j) -> packed row
    std::vector<size_t> row0_of(E + 1, 0);
    for (int e = 0; e < E; ++e) row0_of[e + 1] = row0_of[e] + rows_of[e].size();
    std::vector<GemmJob> jgu, jdn;
    for (int e = 0; e < E; ++e) {
        const int n = int(rows_of[e].size());
        if (n == 0) continue;
        const size_t r0 = row0_of[e];
        for (int i = 0; i < n; ++i) slot_row[rows_of[e][i]] = int(r0 + i);
        jgu.push_back({lw.exp_gate_up[e], &xg[r0 * H], n, &gu[r0 * 2 * Ie]});
        jdn.push_back({lw.exp_down[e], &act[r0 * Ie], n, &yd[r0 * H]});
    }
    #pragma omp parallel for schedule(static)
    for (long sl = 0; sl < long(NS); ++sl)
        std::memcpy(&xg[size_t(slot_row[sl]) * H], &xe[size_t(sl / TOPK) * H], size_t(H) * 2);
    for (int c = 0; c < ns_gu; ++c)
        jgu.push_back({lw.shared_gu_tiles[c], x2.data(), T, &sgu[size_t(c) * T * 2 * Ie]});
    for (int c = 0; c < ns_dn; ++c)
        jdn.push_back({lw.shared_down_chunks[c], &sact_c[size_t(c) * T * Ie], T, &sy[size_t(c) * TH]});

    mark();
    reg_.run_gemm_jobs(2 * Ie, H, jgu);
    mark();
    #pragma omp parallel for schedule(static)
    for (long r = 0; r < long(NS); ++r)
        run_fast_geglu_avx2(&gu[size_t(r) * 2 * Ie], &act[size_t(r) * Ie], Ie);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        // shared gate++up of row t is the concatenation of its tile outputs
        std::vector<bf16> g2(size_t(2) * I);
        for (int c = 0; c < ns_gu; ++c)
            std::memcpy(&g2[size_t(c) * 2 * Ie], &sgu[(size_t(c) * T + t) * 2 * Ie], size_t(2 * Ie) * 2);
        run_fast_geglu_avx2(g2.data(), &sact[size_t(t) * I], I);
        for (int c = 0; c < ns_dn; ++c)
            std::memcpy(&sact_c[(size_t(c) * T + t) * Ie], &sact[size_t(t) * I + size_t(c) * Ie], size_t(Ie) * 2);
    }
    mark();
    reg_.run_gemm_jobs(H, Ie, jdn);

    mark();
    // 11-13. shared + moe, post_ffw_norm, residual, layer output scale.
    const float oscale = lw.output_scale;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        std::vector<float> acc(H, 0.0f), mo(H), sh(H), shs(H, 0.0f);
        std::vector<bf16> ffn(H), dn(H);
        for (int j = 0; j < TOPK; ++j) {
            const float w = topw[size_t(t) * TOPK + j];
            const bf16* y = &yd[size_t(slot_row[t * TOPK + j]) * H];
            for (int i = 0; i < H; ++i) acc[i] += w * y[i].to_float();
        }
        rmsnorm_f(acc.data(), lw.post_ffw_norm_2.data(), mo.data(), H, eps);
        for (int c = 0; c < ns_dn; ++c) {
            const bf16* y = &sy[size_t(c) * TH + size_t(t) * H];
            for (int i = 0; i < H; ++i) shs[i] += y[i].to_float();
        }
        rmsnorm_f(shs.data(), lw.post_ffw_norm_1.data(), sh.data(), H, eps);
        for (int i = 0; i < H; ++i) ffn[i] = bf16(sh[i] + mo[i]);
        run_rmsnorm_avx2(ffn.data(), lw.post_ffw_norm.empty() ? nullptr : lw.post_ffw_norm.data(), dn.data(), H, eps);
        for (int i = 0; i < H; ++i) {
            const bf16 xp = bf16(h[size_t(t) * H + i].to_float() + dn[i].to_float());
            out[size_t(t) * H + i] = bf16(xp.to_float() * oscale);
        }
    }
    mark();
    if (prof && layer == config_.num_hidden_layers - 1) {
        std::fprintf(stderr, "[moe-prefill-prof] T=%d", T);
        for (int i = 0; i < 10; ++i) { std::fprintf(stderr, " %s=%.0f", names[i], acc_ms[i]); acc_ms[i] = 0; }
        double gp, gd, go;
        npu_gemm_prof_take(gp, gd, go);
        std::fprintf(stderr, " ms | gemm host-prep=%.0f device=%.0f host-post=%.0f\n", gp, gd, go);
    }
    return true;
}

}  // namespace alveare

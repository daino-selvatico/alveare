#include "alveare/npu.h"

#include <atomic>
#include <chrono>
#include <array>
#include <iostream>
#include <string>
#include <cstring>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <tuple>
#include <stdexcept>
#include <utility>

#include "nlohmann/json.hpp"

#include "alveare/bf16.h"
#include "alveare/gemm_layout.h"

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

namespace alveare {

// --- gated gemv sub-profiler (ALVEARE_PROFILE_GEMV=1) ---------------------------
namespace {
struct GemvProf { double up = 0, run = 0, down = 0; long n = 0; };
GemvProf g_gemv_prof;
// Real hw-context switches: a dispatch whose shape differs from the previous one
// pays a ~2.5 ms reconfiguration. Counted here to see how many decode really does.
std::string g_last_key;
long g_switches = 0;
}
bool npu_gemv_prof_on() {
    static const bool on = (std::getenv("ALVEARE_PROFILE_GEMV") != nullptr);
    return on;
}
void npu_gemv_prof_add(double up, double run, double down) {
    g_gemv_prof.up += up; g_gemv_prof.run += run; g_gemv_prof.down += down; ++g_gemv_prof.n;
}
void npu_gemv_prof_report() {
    if (!g_gemv_prof.n) return;
    std::cerr << "[gemv-prof] switches=" << g_switches << " calls=" << g_gemv_prof.n
              << " upload=" << g_gemv_prof.up << "ms"
              << " dispatch+wait=" << g_gemv_prof.run << "ms"
              << " download=" << g_gemv_prof.down << "ms"
              << "  (per call: " << (g_gemv_prof.up + g_gemv_prof.run + g_gemv_prof.down) / g_gemv_prof.n
              << "ms)\n" << std::flush;
    g_gemv_prof = GemvProf();
    g_switches = 0;
}


// Lightweight profiling counters (single decode thread): wall time and call
// count spent inside NPU kernel launches. Read via NpuRegistry::npu_seconds().
namespace prof {
double npu_seconds = 0.0;
double ffn_seconds = 0.0;
long npu_calls = 0;
struct ScopedTimer {
    double* target;
    std::chrono::steady_clock::time_point t0{std::chrono::steady_clock::now()};
    explicit ScopedTimer(double* t) : target(t) {}
    ~ScopedTimer() {
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        npu_seconds += dt;
        if (target) *target += dt;
        ++npu_calls;
    }
};
}  // namespace prof

double NpuRegistry::npu_seconds() const { return prof::npu_seconds; }
double NpuRegistry::ffn_seconds() const { return prof::ffn_seconds; }
long NpuRegistry::npu_calls() const { return prof::npu_calls; }
void NpuRegistry::reset_profile() { prof::npu_seconds = 0.0; prof::ffn_seconds = 0.0; prof::npu_calls = 0; }

namespace {

std::string shape_key(const std::string& kind, int N, int K, int B, int H = 0, int I = 0, const std::string& act = "") {
    return kind + ':' + std::to_string(N) + ':' + std::to_string(K) + ':' +
           std::to_string(B) + ':' + std::to_string(H) + ':' + std::to_string(I) + ':' + act;
}

std::string dirname_of(const std::string& path) {
    auto p = path.find_last_of('/');
    return p == std::string::npos ? std::string(".") : path.substr(0, p);
}

// One AOT xclbin resolved to a live hardware context + cached kernel/instr BO,
// plus its pinned activation/output BOs.
struct LoadedKernel {
    KernelSpec spec;
    xrt::xclbin xclbin;
    xrt::hw_context ctx;
    xrt::kernel kernel;
    xrt::bo instr;
    uint32_t ninstr = 0;
    xrt::bo x_bo;   // pinned bf16 activation buffer
    std::vector<xrt::bo> x_bos; // pool of pinned input buffers for async multi-input batching
    xrt::bo y_bo;   // pinned bf16 output buffer
    std::vector<xrt::bo> y_bos; // pool of pinned output buffers for async batching
    xrt::bo w_scratch;          // streamed (non-resident) weight, for run_gemm_streamed
    size_t w_scratch_bytes = 0; // current allocation of w_scratch
    bool pinned = false;
    uint64_t last_used = 0;
    // "gemv_segs" (B = segments per launch): the weight offsets in the insts are
    // rewritten per launch. instr_host = the insts as built; seg_patch = (word,
    // segment, column) of every offset; instr_bos = one insts copy per launch in flight.
    std::vector<uint32_t> instr_host;
    std::vector<std::array<uint32_t, 3>> seg_patch;
    std::vector<xrt::bo> instr_bos;
    size_t seg_col_stride = 0;
    bool seg_ok = false;
};

struct ResidentWeight {
    int N = 0;
    int K = 0;
    int qblk = 20;  // bytes per 32-weight Q4 block in `bo` (20 or 18)
    xrt::bo bo;     // resident packed-weight BO, synced once
    // flex gemv: the weight is stored zero-padded to the kernel's (Np, Kp).
    bool flex = false;
    int Np = 0;
    int Kp = 0;
    std::string wlayout;   // flex: "unit" or "" (row-major), as the kernel's manifest entry
    // Pooled (flex shapes that have "gemv_segs" kernels): `bo` is a sub-buffer of
    // pools[pool] at byte pool_off, so several experts can go in one launch.
    int pool = -1;
    size_t pool_off = 0;
};

// One big weight buffer per flex shape, filled weight after weight.
struct WeightPool {
    xrt::bo bo;
    size_t cap = 0, used = 0;
    int Np = 0, Kp = 0;
};

} // namespace

struct NpuRegistry::Impl {
    xrt::device device;
    std::string manifest_dir;
    std::string model_type;
    std::string kernel_name = "MLIR_AIE";
    uint32_t opcode = 3;
    int max_contexts = 8;
    uint64_t tick = 0;

    std::vector<KernelSpec> specs;
    std::map<std::string, LoadedKernel> loaded;
    std::vector<ResidentWeight> weights;
    std::vector<WeightPool> pools;

    // Segment counts of the "gemv_segs" kernels for a flex (Np, Kp), largest first.
    std::vector<int> seg_sizes(int Np, int Kp, bool for_pool = false) const {
        static const bool off = std::getenv("ALVEARE_NO_GEMV_SEGS") != nullptr;
        static const bool no_pool = std::getenv("ALVEARE_NO_WPOOL") != nullptr;
        std::vector<int> v;
        if (for_pool ? no_pool : off) return v;
        for (const auto& s : specs)
            if (s.kind == "gemv_segs" && s.N == Np && s.K == Kp && s.B > 1) v.push_back(s.B);
        std::sort(v.rbegin(), v.rend());
        return v;
    }

    const KernelSpec* find_spec(const std::string& kind, int N, int K,
                                int B, int H = 0, int I = 0, const std::string& act = "") const {
        for (const auto& s : specs)
            if (s.kind == kind && s.N == N && s.K == K && s.B == B &&
                s.H == H && s.I == I && s.activation == act) return &s;
        return nullptr;
    }

    // gemv kernel for a logical (N, K): an exact manifest entry, else a flex
    // entry whose (N, K) is the logical shape rounded up to its grid.
    const KernelSpec* resolve_gemv(int N, int K) const {
        if (const KernelSpec* s = find_spec("gemv", N, K, 0)) return s;
        for (const auto& s : specs) {
            if (s.kind != "gemv" || !s.flex || s.m <= 0 || s.k_tile <= 0) continue;
            const int gn = 32 * s.m;
            if (s.N == (N + gn - 1) / gn * gn && s.K == (K + s.k_tile - 1) / s.k_tile * s.k_tile)
                return &s;
        }
        return nullptr;
    }

    std::vector<uint32_t> load_instrs(const std::string& fname) {
        std::string path = manifest_dir + '/' + fname;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("npu: cannot open insts " + path);
        std::streamsize sz = f.tellg();
        f.seekg(0);
        std::vector<uint32_t> buf(static_cast<size_t>(sz) / sizeof(uint32_t));
        if (!f.read(reinterpret_cast<char*>(buf.data()), sz))
            throw std::runtime_error("npu: failed reading insts " + path);
        return buf;
    }

    // Free the least-recently-used non-pinned context. Throws if none exists.
    void evict_one_lru() {
        auto victim = loaded.end();
        for (auto it = loaded.begin(); it != loaded.end(); ++it) {
            if (it->second.pinned) continue;
            if (victim == loaded.end() ||
                it->second.last_used < victim->second.last_used)
                victim = it;
        }
        if (victim == loaded.end())
            throw std::runtime_error(
                "npu: all loaded contexts are pinned; cannot free a slot");
        loaded.erase(victim);
    }

    LoadedKernel& ensure_loaded(const std::string& kind, int N, int K, int B, int H = 0, int I = 0, const std::string& act = "") {
        const std::string key = shape_key(kind, N, K, B, H, I, act);
        // Count a switch only when the hardware context (xclbin) changes.
        const KernelSpec* sw_spec = find_spec(kind, N, K, B, H, I, act);
        const std::string ctx_key = sw_spec ? sw_spec->xclbin : key;
        if (ctx_key != g_last_key) {
            ++g_switches;
            if (npu_gemv_prof_on() && g_switches < 30)
                std::cerr << "[switch " << g_switches << "] " << g_last_key << " -> " << ctx_key << "\n";
            g_last_key = ctx_key;
        }
        auto it = loaded.find(key);
        if (it != loaded.end()) {
            it->second.last_used = ++tick;
            return it->second;
        }

        const KernelSpec* spec = find_spec(kind, N, K, B, H, I, act);
        if (!spec) throw std::runtime_error("npu: no kernel for " + key);

        // Load, evicting on context exhaustion (XRT errno 22) and retrying.
        for (int guard = 0; guard <= max_contexts; ++guard) {
            // The budget is in hardware contexts: entries that share an xclbin
            // (runtime-N / flex gemv shapes) cost one context together.
            auto n_ctx = [&] {
                std::set<std::string> x;
                for (const auto& kv : loaded) x.insert(kv.second.spec.xclbin);
                return static_cast<int>(x.size());
            };
            bool shares = false;
            for (const auto& kv : loaded) shares = shares || kv.second.spec.xclbin == spec->xclbin;
            while (!shares && !loaded.empty() && n_ctx() >= max_contexts) evict_one_lru();
            try {
                LoadedKernel lk;
                lk.spec = *spec;
                // Manifest entries that name the SAME xclbin (e.g. runtime-N gemv
                // kernels whose device config is identical and only the insts
                // differ) share one hardware context: alternating them costs no
                // ~2.5 ms context switch. xrt handles are reference-counted, so
                // evicting one entry keeps the shared context alive for the others.
                const LoadedKernel* sib = nullptr;
                for (const auto& kv : loaded)
                    if (kv.second.spec.xclbin == spec->xclbin) { sib = &kv.second; break; }
                if (sib) {
                    lk.xclbin = sib->xclbin;
                    lk.ctx = sib->ctx;
                    lk.kernel = sib->kernel;
                } else {
                    lk.xclbin = xrt::xclbin(manifest_dir + '/' + spec->xclbin);
                    device.register_xclbin(lk.xclbin);
                    lk.ctx = xrt::hw_context(device, lk.xclbin.get_uuid());
                    lk.kernel = xrt::kernel(lk.ctx, kernel_name);
                }

                const auto instrs = load_instrs(spec->insts);
                lk.ninstr = static_cast<uint32_t>(instrs.size());
                lk.instr = xrt::bo(device, instrs.size() * sizeof(uint32_t),
                                   XCL_BO_FLAGS_CACHEABLE, lk.kernel.group_id(1));
                std::memcpy(lk.instr.map<void*>(), instrs.data(),
                            instrs.size() * sizeof(uint32_t));
                lk.instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
                if (spec->kind == "gemv_segs") {
                    // Find every weight offset by its compiled value: segment s,
                    // column c is at (s + 1) * seg_stride + c * col_stride.
                    lk.instr_host = instrs;
                    const size_t ktb = size_t(spec->k_tile / 32) * 18;
                    const size_t tpc = size_t(spec->N) / (32 * spec->m), kt = size_t(spec->K / spec->k_tile);
                    const size_t seg_stride = size_t(spec->N) * (spec->K / 32) * 18;
                    lk.seg_col_stride = tpc * kt * 4 * spec->m * ktb;
                    lk.seg_ok = true;
                    for (uint32_t sg = 0; sg < uint32_t(spec->B) && lk.seg_ok; ++sg)
                        for (uint32_t c = 0; c < 8; ++c) {
                            const uint64_t v = (sg + 1) * seg_stride + c * lk.seg_col_stride;
                            int hits = 0;
                            for (size_t i = 0; i < instrs.size(); ++i)
                                if (instrs[i] == v) { lk.seg_patch.push_back({uint32_t(i), sg, c}); ++hits; }
                            if (hits == 0) { lk.seg_ok = false; break; }
                        }
                    if (!lk.seg_ok)
                        std::fprintf(stderr, "[npu] %s: weight offsets not found in the insts, segments off\n",
                                     spec->insts.c_str());
                }

                size_t x_bytes = 0, y_bytes = 0;
                if (kind == "ffn_fused") {
                    x_bytes = size_t(H) * sizeof(uint16_t);
                    y_bytes = size_t(spec->n_cores) * size_t(H) * sizeof(uint16_t);
                } else {
                    const size_t rows = (kind == "gemm") ? size_t(B) : 1;
                    x_bytes = rows * size_t(K) * sizeof(uint16_t);
                    // gemm (mmul kernel) outputs fp32; gemv outputs bf16.
                    const size_t y_elt = (kind == "gemm") ? sizeof(float) : sizeof(uint16_t);
                    y_bytes = rows * size_t(N) * y_elt;
                    if (spec->flex) y_bytes *= size_t(K / spec->k_tile);   // y[K/k_tile][N]
                }
                lk.x_bo = xrt::bo(device, x_bytes, XRT_BO_FLAGS_HOST_ONLY,
                                  lk.kernel.group_id(4));
                lk.y_bo = xrt::bo(device, y_bytes, XRT_BO_FLAGS_HOST_ONLY,
                                  lk.kernel.group_id(5));
                lk.last_used = ++tick;

                auto res = loaded.emplace(key, std::move(lk));
                return res.first->second;
            } catch (const std::exception&) {
                // If nothing is loaded, this is not a capacity failure -> rethrow.
                if (loaded.empty() || guard == max_contexts) throw;
                evict_one_lru();
            }
        }
        throw std::runtime_error("npu: failed to load context for " + key);
    }
};

NpuRegistry::NpuRegistry(const std::string& manifest_path, unsigned device_index,
                         int max_contexts)
    : impl_(new Impl) {
    impl_->device = xrt::device(device_index);
    impl_->manifest_dir = dirname_of(manifest_path);
    impl_->max_contexts = max_contexts;

    std::ifstream f(manifest_path);
    if (!f) throw std::runtime_error("npu: cannot open manifest " + manifest_path);
    nlohmann::json j;
    f >> j;

    impl_->model_type = j.value("model_type", std::string{});
    impl_->kernel_name = j.value("kernel_name", std::string{"MLIR_AIE"});
    impl_->opcode = j.value("opcode", 3u);

    for (const auto& e : j.at("kernels")) {
        KernelSpec s;
        s.kind = e.value("kind", std::string{});
        s.N = e.value("N", 0);
        s.K = e.value("K", 0);
        s.B = e.value("B", 0);
        s.H = e.value("H", 0);
        s.I = e.value("I", 0);
        s.activation = e.value("activation", std::string{});
        s.m = e.value("m", 0);
        if (s.kind == "ffn_fused") s.m = e.value("m_I", s.m);   // ffn row tile
        s.k_tile = e.value("k_tile", 0);
        s.n_cores = e.value("n_cores", 0);
        s.qblk = e.value("qblk", 20);
        s.layout = e.value("layout", std::string{});
        s.flex = e.value("flex", false);
        s.wlayout = e.value("wlayout", std::string{});
        s.xclbin = e.value("xclbin", std::string{});
        s.insts = e.value("insts", std::string{});
        impl_->specs.push_back(std::move(s));
    }
}

NpuRegistry::~NpuRegistry() = default;

const std::vector<KernelSpec>& NpuRegistry::kernels() const {
    return impl_->specs;
}

const std::string& NpuRegistry::model_type() const { return impl_->model_type; }

bool NpuRegistry::has_gemv(int N, int K) const {
    return impl_->resolve_gemv(N, K) != nullptr;
}

bool NpuRegistry::has_gemm(int B, int N, int K) const {
    const KernelSpec* g = impl_->find_spec("gemm", N, K, B);
    if (!g) return false;
    // A batched gemm reads the RESIDENT weights created for the gemv of the same
    // shape: if those are stored with a different Q4 block size (e.g. 18-byte
    // gemv vs 20-byte gemm kernel), report no gemm so callers fall back to the
    // per-token path instead of reading the buffer with the wrong stride.
    const KernelSpec* v = impl_->find_spec("gemv", N, K, 0);
    if (v && v->qblk != g->qblk) return false;
    return true;
}

void NpuRegistry::ffn_fused_tiling(int H, int I, const std::string& activation,
                                   int& m_I, int& k_tile) const {
    m_I = 32; k_tile = 256;
    for (const auto& ks : impl_->specs)
        if (ks.kind == "ffn_fused" && ks.H == H && ks.I == I && ks.activation == activation) {
            if (ks.m > 0) m_I = ks.m;
            if (ks.k_tile > 0) k_tile = ks.k_tile;
            return;
        }
}

bool NpuRegistry::has_ffn_fused(int H, int I, const std::string& activation) const {
    return impl_->find_spec("ffn_fused", 0, 0, 0, H, I, activation) != nullptr;
}

WeightHandle NpuRegistry::create_gemv_weight(int N, int K, const void* packed,
                                             size_t nbytes) {
    const KernelSpec* fs = impl_->resolve_gemv(N, K);
    if (fs && fs->flex) {
        // Flex kernel: store the weight zero-padded to (Np, Kp) in 18-byte
        // blocks (padding blocks have scale 0, so they add nothing).
        LoadedKernel& lk = impl_->ensure_loaded("gemv", fs->N, fs->K, 0);
        const size_t kb = size_t(K / 32), kbp = size_t(fs->K / 32);
        const size_t src_blk = nbytes / (size_t(N) * kb);
        if ((src_blk != 20 && src_blk != 18) || nbytes != size_t(N) * kb * src_blk || fs->qblk != 18)
            throw std::runtime_error("npu: flex gemv weight must be 18/20-byte Q4 blocks for an 18-byte kernel");
        ResidentWeight rw;
        rw.N = N; rw.K = K; rw.Np = fs->N; rw.Kp = fs->K; rw.flex = true; rw.qblk = 18;
        const size_t dev_bytes = size_t(fs->N) * kbp * 18;
        if (!impl_->seg_sizes(fs->N, fs->K, true).empty()) {
            // Pooled: one buffer per shape, 4 KB-aligned slots (sub-buffers).
            static const size_t cap_mb = [] { const char* e = std::getenv("ALVEARE_WPOOL_MB"); return e ? size_t(std::atoll(e)) : size_t(1024); }();
            const size_t slot = (dev_bytes + 4095) / 4096 * 4096;
            int pi = -1;
            for (int i = int(impl_->pools.size()) - 1; i >= 0; --i) {
                const WeightPool& p = impl_->pools[i];
                if (p.Np == fs->N && p.Kp == fs->K && p.used + slot <= p.cap) { pi = i; break; }
                if (p.Np == fs->N && p.Kp == fs->K) break;   // only the newest pool of a shape fills
            }
            if (pi < 0) {
                WeightPool p;
                p.cap = std::max(slot, cap_mb << 20) / slot * slot;
                p.Np = fs->N; p.Kp = fs->K;
                p.bo = xrt::bo(impl_->device, p.cap, XRT_BO_FLAGS_HOST_ONLY, lk.kernel.group_id(3));
                impl_->pools.push_back(std::move(p));
                pi = int(impl_->pools.size()) - 1;
            }
            WeightPool& p = impl_->pools[pi];
            rw.pool = pi;
            rw.pool_off = p.used;
            rw.bo = xrt::bo(p.bo, dev_bytes, p.used);
            p.used += slot;
        } else {
            rw.bo = xrt::bo(impl_->device, dev_bytes, XRT_BO_FLAGS_HOST_ONLY, lk.kernel.group_id(3));
        }
        auto* dst = rw.bo.map<uint8_t*>();
        std::memset(dst, 0, dev_bytes);
        const auto* src = static_cast<const uint8_t*>(packed);
        rw.wlayout = fs->wlayout;
        if (fs->wlayout == "unit") {
            // Unit layout: block (4m rows, k_tile) of every (m-tile group, k-chunk)
            // contiguous, in the order the kernel streams them (one linear DMA
            // burst per block instead of 4m strided row pieces).
            const size_t U = size_t(4 * fs->m), kbc = size_t(fs->k_tile / 32), kt = kbp / kbc;
            const size_t ub = U * kbc * 18;
            for (size_t r = 0; r < size_t(N); ++r)
                for (size_t b = 0; b < kb; ++b) {
                    const size_t off = ((r / U) * kt + b / kbc) * ub + (r % U) * kbc * 18 + (b % kbc) * 18;
                    std::memcpy(dst + off, src + (r * kb + b) * src_blk, 18);
                }
        } else {
            for (size_t r = 0; r < size_t(N); ++r)
                for (size_t b = 0; b < kb; ++b)
                    std::memcpy(dst + (r * kbp + b) * 18, src + (r * kb + b) * src_blk, 18);
        }
        rw.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        impl_->weights.push_back(std::move(rw));
        return static_cast<WeightHandle>(impl_->weights.size() - 1);
    }
    LoadedKernel& lk = impl_->ensure_loaded("gemv", N, K, 0);
    ResidentWeight rw;
    rw.N = N;
    rw.K = K;
    const size_t nblk = size_t(N) * size_t(K / 32);
    if (lk.spec.qblk == 18 && nbytes == nblk * 20) {
        // Kernel reads 18-byte blocks: drop the 2 pad bytes of each 20-byte block
        // (scale stays at byte 16), -10% DMA traffic for a bandwidth-bound gemv.
        rw.bo = xrt::bo(impl_->device, nblk * 18, XRT_BO_FLAGS_HOST_ONLY,
                        lk.kernel.group_id(3));
        auto* dst = rw.bo.map<uint8_t*>();
        const auto* src = static_cast<const uint8_t*>(packed);
        for (size_t b = 0; b < nblk; ++b) std::memcpy(dst + b * 18, src + b * 20, 18);
        rw.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        rw.qblk = 18;
        impl_->weights.push_back(std::move(rw));
        return static_cast<WeightHandle>(impl_->weights.size() - 1);
    }
    if (lk.spec.qblk != 20)
        throw std::runtime_error("npu: gemv weight size does not match the kernel's qblk");
    rw.bo = xrt::bo(impl_->device, nbytes, XRT_BO_FLAGS_HOST_ONLY,
                    lk.kernel.group_id(3));
    std::memcpy(rw.bo.map<void*>(), packed, nbytes);
    rw.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    impl_->weights.push_back(std::move(rw));
    return static_cast<WeightHandle>(impl_->weights.size() - 1);
}

WeightHandle NpuRegistry::create_ffn_fused_weight(int H, int I, const std::string& activation,
                                                  const void* packed, size_t nbytes) {
    LoadedKernel& lk = impl_->ensure_loaded("ffn_fused", 0, 0, 0, H, I, activation);
    ResidentWeight rw;
    rw.N = H; // Abuse N,K for H,I to avoid changing struct
    rw.K = I;
    rw.bo = xrt::bo(impl_->device, nbytes, XRT_BO_FLAGS_HOST_ONLY,
                    lk.kernel.group_id(3));
    std::memcpy(rw.bo.map<void*>(), packed, nbytes);
    rw.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    impl_->weights.push_back(std::move(rw));
    return static_cast<WeightHandle>(impl_->weights.size() - 1);
}

// --- NPU output read-back ------------------------------------------------------
// The output BOs are host memory the NPU writes by DMA. Reading y straight after
// run.wait() + sync(FROM_DEVICE) sometimes returned STALE cache lines: the tail of
// y (64-byte blocks written by the last core of the last column) still held the
// previous call's values. That corrupted ~1% of gemv calls on the 12B (wrong FFN
// tiles -> incoherent and non-deterministic answers). Writing the buffer and
// flushing it to the device BEFORE the launch leaves no stale line behind
// (measured: dozens of corrupted calls in 8000 without, none with). The fill is
// also a sentinel no kernel writes (bf16 / fp32 NaN with every bit set): if any
// survives the wait, re-sync until the data is there.
// ALVEARE_NO_OUTPUT_GUARD=1 restores the old behaviour (for measurements only).
static bool output_guard_on() {
    static const bool on = std::getenv("ALVEARE_NO_OUTPUT_GUARD") == nullptr;
    return on;
}

static void arm_output(xrt::bo& bo, size_t bytes) {
    if (!output_guard_on()) return;
    std::memset(bo.map<void*>(), 0xFF, bytes);
    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, 0);
}

template <typename Word>
static size_t count_sentinels(const xrt::bo& bo, size_t bytes) {
    const Word* y = const_cast<xrt::bo&>(bo).map<const Word*>();
    const Word s = static_cast<Word>(~Word(0));
    size_t c = 0;
    for (size_t i = 0, n = bytes / sizeof(Word); i < n; ++i) c += (y[i] == s);
    return c;
}

// word = bytes per output value (2 for bf16, 4 for fp32).
static void collect_output(xrt::bo& bo, size_t bytes, size_t word, const char* what) {
    bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, 0);
    if (!output_guard_on()) return;
    auto pending = [&] {
        return word == 4 ? count_sentinels<uint32_t>(bo, bytes) : count_sentinels<uint16_t>(bo, bytes);
    };
    size_t left = pending();
    if (left == 0) return;
    static std::atomic<uint64_t> events{0};
    const uint64_t k = ++events;
    const size_t late = left;
    const auto t0 = std::chrono::steady_clock::now();
    while (left && std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(20)) {
        bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, 0);
        left = pending();
    }
    if (k <= 20 || left)
        std::fprintf(stderr, "[npu] %s: %zu of %zu output values not written at run end, %s after %.3f ms\n",
                     what, late, bytes / word, left ? "STILL MISSING" : "arrived",
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

// Flex gemv: every weight is (N, K) padded to the same (Np, Kp); xs holds one
// shared x or one x per weight. Launches all, then sums each weight's kt
// partials y[c][n] into y_concat[i*N + n] (bf16).
bool NpuRegistry::run_gemv_segs(int N, int K, const std::vector<WeightHandle>& ws,
                                const std::vector<const void*>& xs, void* y_concat) {
    const size_t n = ws.size();
    const ResidentWeight& r0 = impl_->weights[ws[0]];
    const int Np = r0.Np, Kp = r0.Kp;
    const std::vector<int> sizes = impl_->seg_sizes(Np, Kp);
    if (sizes.empty()) return false;
    // Groups: runs of weights in the same pool, cut greedily into launch sizes.
    struct Group { size_t start; int g; int pool; LoadedKernel* lk; size_t use; };
    std::vector<Group> groups;
    for (size_t i = 0; i < n;) {
        const int pool = impl_->weights[ws[i]].pool;
        if (pool < 0) return false;
        size_t j = i;
        while (j < n && impl_->weights[ws[j]].pool == pool) ++j;
        size_t left = j - i;
        while (left > 0) {
            int g = 1;   // a leftover single weight goes on the plain flex gemv
            for (int sz : sizes) if (size_t(sz) <= left) { g = sz; break; }
            groups.push_back({i, g, pool, nullptr, 0});
            i += g; left -= g;
        }
    }
    std::map<LoadedKernel*, size_t> uses;
    for (Group& gr : groups) {
        gr.lk = gr.g == 1 ? &impl_->ensure_loaded("gemv", Np, Kp, 0) : &impl_->ensure_loaded("gemv_segs", Np, Kp, gr.g);
        if (gr.g > 1 && !gr.lk->seg_ok) return false;
        gr.use = uses[gr.lk]++;
    }
    const int k_tile = groups[0].lk->spec.k_tile;
    const size_t kt = size_t(Kp / k_tile), tpc = size_t(Np) / (32 * groups[0].lk->spec.m);
    const bool shared_x = xs.size() == 1;
    std::vector<xrt::run> runs;
    runs.reserve(groups.size());
    for (Group& gr : groups) {
        LoadedKernel& lk = *gr.lk;
        const size_t in_bytes = size_t(gr.g) * tpc * Kp * 2, out_bytes = size_t(gr.g) * kt * Np * 2;
        while (lk.x_bos.size() <= gr.use)
            lk.x_bos.emplace_back(impl_->device, in_bytes, XRT_BO_FLAGS_HOST_ONLY, lk.kernel.group_id(4));
        while (lk.y_bos.size() <= gr.use)
            lk.y_bos.emplace_back(impl_->device, out_bytes, XRT_BO_FLAGS_HOST_ONLY, lk.kernel.group_id(5));
        if (gr.g > 1)
            while (lk.instr_bos.size() <= gr.use)
                lk.instr_bos.emplace_back(impl_->device, lk.instr_host.size() * 4, XCL_BO_FLAGS_CACHEABLE,
                                          lk.kernel.group_id(1));
        // x of each segment, repeated tpc times (the insts read X[seg][tpc][Kp];
        // the plain flex gemv reads X[Kp] tpc times by itself).
        auto* xd = lk.x_bos[gr.use].map<uint8_t*>();
        const size_t reps = gr.g > 1 ? tpc : 1;
        for (int sg = 0; sg < gr.g; ++sg) {
            const void* x = xs[shared_x ? 0 : gr.start + sg];
            for (size_t t = 0; t < reps; ++t) {
                uint8_t* d = xd + (size_t(sg) * tpc + t) * Kp * 2;
                std::memcpy(d, x, size_t(K) * 2);
                std::memset(d + size_t(K) * 2, 0, size_t(Kp - K) * 2);
            }
        }
        lk.x_bos[gr.use].sync(XCL_BO_SYNC_BO_TO_DEVICE, gr.g > 1 ? in_bytes : size_t(Kp) * 2, 0);
        if (gr.g == 1) {
            arm_output(lk.y_bos[gr.use], out_bytes);
            runs.push_back(lk.kernel(impl_->opcode, lk.instr, lk.ninstr, impl_->weights[ws[gr.start]].bo,
                                     lk.x_bos[gr.use], lk.y_bos[gr.use]));
            continue;
        }
        // Insts with this launch's weight offsets.
        auto* ins = lk.instr_bos[gr.use].map<uint32_t*>();
        std::memcpy(ins, lk.instr_host.data(), lk.instr_host.size() * 4);
        for (const auto& pt : lk.seg_patch) {
            const uint64_t off = impl_->weights[ws[gr.start + pt[1]]].pool_off + size_t(pt[2]) * lk.seg_col_stride;
            ins[pt[0]] = uint32_t(off);
        }
        lk.instr_bos[gr.use].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        arm_output(lk.y_bos[gr.use], out_bytes);
        runs.push_back(lk.kernel(impl_->opcode, lk.instr_bos[gr.use], lk.ninstr, impl_->pools[gr.pool].bo,
                                 lk.x_bos[gr.use], lk.y_bos[gr.use]));
    }
    for (auto& r : runs) {
        const auto st = r.wait(std::chrono::milliseconds(3000));
        if (st != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error("npu: gemv segs launch did not complete (state " + std::to_string(int(st)) + ")");
    }
    uint16_t* dst = static_cast<uint16_t*>(y_concat);
    for (const Group& gr : groups) {
        LoadedKernel& lk = *gr.lk;
        const size_t out_bytes = size_t(gr.g) * kt * Np * 2;
        collect_output(lk.y_bos[gr.use], out_bytes, 2, "gemv segs");
        const uint16_t* yp = lk.y_bos[gr.use].map<const uint16_t*>();
        for (int sg = 0; sg < gr.g; ++sg) {
            const uint16_t* ys = yp + size_t(sg) * kt * Np;
            for (int r = 0; r < N; ++r) {
                float acc = 0.0f;
                for (size_t c = 0; c < kt; ++c) { bf16 v; v.v = ys[c * Np + r]; acc += v.to_float(); }
                dst[(gr.start + sg) * size_t(N) + r] = bf16(acc).v;
            }
        }
    }
    return true;
}

void NpuRegistry::run_gemv_flex(int N, int K, const std::vector<WeightHandle>& ws,
                                const std::vector<const void*>& xs, void* y_concat) {
    prof::ScopedTimer _prof_timer(nullptr);
    const size_t n = ws.size();
    for (WeightHandle w : ws)
        if (w >= impl_->weights.size()) throw std::runtime_error("npu: invalid weight handle");
    const ResidentWeight& r0 = impl_->weights[ws[0]];
    const int Np = r0.Np, Kp = r0.Kp;
    for (WeightHandle w : ws) {
        const ResidentWeight& rw = impl_->weights[w];
        if (!rw.flex || rw.N != N || rw.K != K || rw.Np != Np || rw.Kp != Kp)
            throw std::runtime_error("npu: flex gemv weight/shape mismatch");
    }
    if (n >= 2 && r0.pool >= 0 && run_gemv_segs(N, K, ws, xs, y_concat)) return;
    LoadedKernel& lk = impl_->ensure_loaded("gemv", Np, Kp, 0);
    const int kt = Kp / lk.spec.k_tile;
    const size_t in_bytes = size_t(Kp) * 2, out_bytes = size_t(kt) * Np * 2;
    const bool shared_x = xs.size() == 1;
    while (lk.y_bos.size() < n)
        lk.y_bos.emplace_back(impl_->device, out_bytes, XRT_BO_FLAGS_HOST_ONLY, lk.kernel.group_id(5));
    if (!shared_x)
        while (lk.x_bos.size() < n)
            lk.x_bos.emplace_back(impl_->device, in_bytes, XRT_BO_FLAGS_HOST_ONLY, lk.kernel.group_id(4));
    auto put_x = [&](xrt::bo& bo, const void* x) {
        auto* d = bo.map<uint8_t*>();
        std::memcpy(d, x, size_t(K) * 2);
        std::memset(d + size_t(K) * 2, 0, in_bytes - size_t(K) * 2);
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, in_bytes, 0);
    };
    if (shared_x) put_x(lk.x_bo, xs[0]);
    else for (size_t i = 0; i < n; ++i) put_x(lk.x_bos[i], xs[i]);
    for (size_t i = 0; i < n; ++i) arm_output(lk.y_bos[i], out_bytes);
    std::vector<xrt::run> runs;
    runs.reserve(n);
    for (size_t i = 0; i < n; ++i)
        runs.push_back(lk.kernel(impl_->opcode, lk.instr, lk.ninstr, impl_->weights[ws[i]].bo,
                                 shared_x ? lk.x_bo : lk.x_bos[i], lk.y_bos[i]));
    for (auto& r : runs) r.wait();
    uint16_t* dst = static_cast<uint16_t*>(y_concat);
    for (size_t i = 0; i < n; ++i) {
        collect_output(lk.y_bos[i], out_bytes, 2, "gemv flex");
        const uint16_t* yp = lk.y_bos[i].map<const uint16_t*>();
        for (int r = 0; r < N; ++r) {
            float acc = 0.0f;
            for (int c = 0; c < kt; ++c) {
                bf16 v; v.v = yp[size_t(c) * Np + r];
                acc += v.to_float();
            }
            dst[i * size_t(N) + r] = bf16(acc).v;
        }
    }
}

// Host threads for the flex gemm pre/post-processing. More is slower: with all
// 24 hardware threads a 3-run call took 18 ms instead of 1.5 (ALVEARE_GEMM_THREADS).
static double g_gp_prep = 0, g_gp_dev = 0, g_gp_post = 0;
void npu_gemm_prof_take(double& prep_ms, double& dev_ms, double& post_ms) {
    prep_ms = g_gp_prep; dev_ms = g_gp_dev; post_ms = g_gp_post;
    g_gp_prep = g_gp_dev = g_gp_post = 0;
}
static int gemm_host_threads() {
    static const int n = [] { const char* e = std::getenv("ALVEARE_GEMM_THREADS"); return e ? std::max(1, std::atoi(e)) : 6; }();
    return n;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);   // round to nearest even (no NaN inputs here)
    return uint16_t(u >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f;
}

bool NpuRegistry::run_gemm_ws(int N, int K, const std::vector<GemmJob>& jobs) {
    static const bool off = std::getenv("ALVEARE_NO_GEMM_WS") != nullptr;
    static const int min_rows = [] { const char* e = std::getenv("ALVEARE_GEMM_WS_MIN_ROWS"); return e ? std::atoi(e) : 48; }();
    if (off) return false;
    const ResidentWeight& r0 = impl_->weights[jobs[0].w];
    const KernelSpec* g = nullptr;
    for (const auto& s : impl_->specs)
        if (s.kind == "gemm_ws" && s.N == r0.Np && s.K == r0.Kp && s.wlayout == r0.wlayout) { g = &s; break; }
    if (!g) return false;
    long total = 0;
    for (const GemmJob& j : jobs) total += j.rows;
    if (total < min_rows) return false;
    for (const GemmJob& j : jobs) {
        const ResidentWeight& rw = impl_->weights[j.w];
        if (!rw.flex || rw.N != N || rw.K != K || rw.Np != r0.Np || rw.Kp != r0.Kp || rw.qblk != g->qblk)
            throw std::runtime_error("npu: gemm_ws weight/shape mismatch");
    }
    prof::ScopedTimer _prof_timer(nullptr);
    const int Np = r0.Np, Kp = r0.Kp, R = g->B, m = g->m, kt = Kp / g->k_tile;
    const int xsplit = 2, k_call = g->k_tile / xsplit, nrb = R / 16;
    const int tpc = Np / (32 * m);
    LoadedKernel& lk = impl_->ensure_loaded("gemm_ws", Np, Kp, R);
    const size_t in_bytes = size_t(R) * Kp * 2, out_bytes = size_t(R) * Np * 2;
    struct Run { size_t job; int row0, nrows; };
    std::vector<Run> plan;
    for (size_t i = 0; i < jobs.size(); ++i)
        for (int r = 0; r < jobs[i].rows; r += R) plan.push_back({i, r, std::min(R, jobs[i].rows - r)});
    const size_t wave = 16;
    const size_t nbuf = std::min(plan.size(), 2 * wave);
    while (lk.x_bos.size() < nbuf)
        lk.x_bos.emplace_back(impl_->device, in_bytes, XRT_BO_FLAGS_HOST_ONLY, lk.kernel.group_id(4));
    while (lk.y_bos.size() < nbuf)
        lk.y_bos.emplace_back(impl_->device, out_bytes, XRT_BO_FLAGS_HOST_ONLY, lk.kernel.group_id(5));
    const int hthreads = gemm_host_threads();
    using msd = std::chrono::duration<double, std::milli>;
    const size_t nwaves = (plan.size() + wave - 1) / wave;
    auto wave_n = [&](size_t k) { return std::min(wave, plan.size() - k * wave); };
    auto slot = [&](size_t k, size_t q) { return (k % 2) * wave + q; };
    // x: [kt][xsplit][nrb][k_call/8][2][8 k][8 b], rows past the job's end are 0.
    // One parallel region per wave over (launch, part): the 64-row launches of
    // a MoE prefill carry ~16 real rows each, so per-launch regions were mostly
    // fork/join overhead.
    const int nparts = kt * xsplit * nrb;
    const bool guard = output_guard_on();
    auto prep = [&](size_t k) {
        auto t0 = std::chrono::steady_clock::now();
        const size_t w0 = k * wave, nw = wave_n(k);
        #pragma omp parallel num_threads(hthreads)
        {
            #pragma omp for schedule(static)
            for (long idx = 0; idx < long(nw) * nparts; ++idx) {
                const size_t q = size_t(idx / nparts);
                const int part = int(idx % nparts);
                const Run& p = plan[w0 + q];
                const GemmJob& j = jobs[p.job];
                uint16_t* xd = lk.x_bos[slot(k, q)].map<uint16_t*>();
                const uint16_t* xs = static_cast<const uint16_t*>(j.x) + size_t(p.row0) * K;
                const float* xf = static_cast<const float*>(j.x) + size_t(p.row0) * K;
                const bool f32 = j.f32;
                const int nkk = k_call / 8;
                const int rb = part % nrb, ch = part / nrb;          // ch = c * xsplit + h
                const int k0 = ch * k_call;
                uint16_t* d = xd + size_t(part) * 16 * k_call;
                if (rb * 16 >= p.nrows) { std::memset(d, 0, size_t(16) * k_call * 2); continue; }
                for (int bb = 0; bb < 2; ++bb) {
                    const uint16_t* src[8];
                    const float* srcf[8];
                    for (int bl = 0; bl < 8; ++bl) {
                        const int row = rb * 16 + bb * 8 + bl;
                        src[bl] = row < p.nrows ? xs + size_t(row) * K : nullptr;
                        srcf[bl] = row < p.nrows ? xf + size_t(row) * K : nullptr;
                    }
                    for (int kk = 0; kk < nkk; ++kk) {
                        uint16_t* blk = d + kk * 128 + bb * 64;   // [8 k][8 b]
                        const int kb = k0 + kk * 8;
                        if (kb + 8 <= K) {
                            for (int bl = 0; bl < 8; ++bl) {
                                if (!src[bl]) { for (int kl = 0; kl < 8; ++kl) blk[kl * 8 + bl] = 0; continue; }
                                if (f32) {
                                    const float* sp = srcf[bl] + kb;
                                    for (int kl = 0; kl < 8; ++kl) blk[kl * 8 + bl] = f32_to_bf16(sp[kl]);
                                } else {
                                    const uint16_t* sp = src[bl] + kb;
                                    for (int kl = 0; kl < 8; ++kl) blk[kl * 8 + bl] = sp[kl];
                                }
                            }
                        } else {
                            for (int bl = 0; bl < 8; ++bl)
                                for (int kl = 0; kl < 8; ++kl)
                                    blk[kl * 8 + bl] = !(src[bl] && kb + kl < K) ? uint16_t(0)
                                                     : f32 ? f32_to_bf16(srcf[bl][kb + kl]) : src[bl][kb + kl];
                        }
                    }
                }
            }
            if (guard) {
                #pragma omp for schedule(static)
                for (long q = 0; q < long(nw); ++q)
                    std::memset(lk.y_bos[slot(k, size_t(q))].map<void*>(), 0xFF, out_bytes);
            }
        }
        for (size_t q = 0; q < nw; ++q) {
            lk.x_bos[slot(k, q)].sync(XCL_BO_SYNC_BO_TO_DEVICE, in_bytes, 0);
            if (guard) lk.y_bos[slot(k, q)].sync(XCL_BO_SYNC_BO_TO_DEVICE, out_bytes, 0);
        }
        g_gp_prep += msd(std::chrono::steady_clock::now() - t0).count();
    };
    auto launch = [&](size_t k) {
        const size_t w0 = k * wave, nw = wave_n(k);
        std::vector<xrt::run> runs;
        for (size_t q = 0; q < nw; ++q)
            runs.push_back(lk.kernel(impl_->opcode, lk.instr, lk.ninstr, impl_->weights[jobs[plan[w0 + q].job].w].bo,
                                     lk.x_bos[slot(k, q)], lk.y_bos[slot(k, q)]));
        return runs;
    };
    auto wait_all = [&](std::vector<xrt::run>& runs) {
        auto t0 = std::chrono::steady_clock::now();
        for (auto& r : runs) r.wait();
        g_gp_dev += msd(std::chrono::steady_clock::now() - t0).count();
    };
    // y: [col][tile][nrb][4 cores][m/8][2][8 n][8 b] bf16 -> the job's rows.
    const int ntile = 8 * tpc;   // (col, tile) pairs: 4m rows of N each
    auto untile = [&](size_t k, size_t q, int ct) -> bool {   // true: a sentinel was read
        const Run& p = plan[k * wave + q];
        const GemmJob& j = jobs[p.job];
        const uint16_t* yp = lk.y_bos[slot(k, q)].map<const uint16_t*>();
        uint16_t* dst = static_cast<uint16_t*>(j.y) + size_t(p.row0) * N;
        float* dstf = static_cast<float*>(j.y) + size_t(p.row0) * N;
        const bool f32 = j.f32;
        const float* bias = j.bias;
        uint16_t miss = 0;
        for (int rb = 0; rb < nrb && rb * 16 < p.nrows; ++rb) {
            const uint16_t* yt = yp + (size_t(ct) * nrb + rb) * 4 * m * 16;
            for (int r = 0; r < 4; ++r)
                for (int mi = 0; mi < m / 8; ++mi)
                    for (int bb = 0; bb < 2; ++bb) {
                        const uint16_t* t8 = yt + ((r * (m / 8) + mi) * 2 + bb) * 64;   // [8 n][8 b]
                        const int n0 = (ct * 4 + r) * m + mi * 8;
                        if (n0 >= N) continue;
                        const int nn = std::min(8, N - n0);
                        for (int bl = 0; bl < 8; ++bl) {
                            const int row = rb * 16 + bb * 8 + bl;
                            if (row >= p.nrows) break;
                            if (f32) {
                                float* dr = dstf + size_t(row) * N + n0;
                                for (int nl = 0; nl < nn; ++nl) {
                                    const uint16_t v = t8[nl * 8 + bl];
                                    miss |= uint16_t(v == 0xFFFF);
                                    dr[nl] = bf16_to_f32(v) + (bias ? bias[n0 + nl] : 0.f);
                                }
                            } else {
                                uint16_t* dr = dst + size_t(row) * N + n0;   // 8 contiguous n
                                for (int nl = 0; nl < nn; ++nl) {
                                    const uint16_t v = t8[nl * 8 + bl];
                                    miss |= uint16_t(v == 0xFFFF);
                                    dr[nl] = v;
                                }
                            }
                        }
                    }
        }
        return miss != 0;
    };
    auto post = [&](size_t k) {
        auto t0 = std::chrono::steady_clock::now();
        const size_t nw = wave_n(k);
        for (size_t q = 0; q < nw; ++q) lk.y_bos[slot(k, q)].sync(XCL_BO_SYNC_BO_FROM_DEVICE, out_bytes, 0);
        // The guard's sentinel (0xFFFF, a NaN no kernel writes) is checked on the
        // values actually used; a launch that still has one takes the slow path.
        std::vector<unsigned char> late(nw, 0);
        #pragma omp parallel for num_threads(hthreads) schedule(static)
        for (long idx = 0; idx < long(nw) * ntile; ++idx)
            if (untile(k, size_t(idx / ntile), int(idx % ntile))) late[size_t(idx / ntile)] = 1;
        if (guard)
            for (size_t q = 0; q < nw; ++q)
                if (late[q]) {
                    collect_output(lk.y_bos[slot(k, q)], out_bytes, 2, "gemm ws");
                    for (int ct = 0; ct < ntile; ++ct) untile(k, q, ct);
                }
        g_gp_post += msd(std::chrono::steady_clock::now() - t0).count();
    };
    prep(0);
    if (static const int bench = [] { const char* e = std::getenv("ALVEARE_GEMM_WS_BENCH"); return e ? std::atoi(e) : 0; }(); bench > 0) {
        // Device-only time: the first wave's launches again on the same buffers.
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < bench; ++it) { auto rr = launch(0); for (auto& r : rr) r.wait(); }
        const double ms = msd(std::chrono::steady_clock::now() - t0).count() / bench / wave_n(0);
        std::fprintf(stderr, "[gemm_ws] %dx%d: %.3f ms per %d-row launch (device), %.0f GMAC/s\n",
                     Np, Kp, ms, R, double(R) * Np * Kp / ms / 1e6);
    }
    std::vector<xrt::run> cur = launch(0);
    for (size_t k = 0; k < nwaves; ++k) {
        if (k + 1 < nwaves) prep(k + 1);
        wait_all(cur);
        std::vector<xrt::run> next;
        if (k + 1 < nwaves) next = launch(k + 1);
        post(k);
        cur = std::move(next);
    }
    return true;
}

void NpuRegistry::run_gemm_jobs(int N, int K, const std::vector<GemmJob>& jobs) {
    if (jobs.empty()) return;
    for (const GemmJob& j : jobs)
        if (j.w >= impl_->weights.size()) throw std::runtime_error("npu: invalid weight handle");
    if (std::any_of(jobs.begin(), jobs.end(), [](const GemmJob& g) { return g.f32; })) {
        if (impl_->weights[jobs[0].w].flex && run_gemm_ws(N, K, jobs)) return;
        // Other kernels take bf16: convert around them.
        std::vector<std::vector<uint16_t>> xb(jobs.size()), yb(jobs.size());
        std::vector<GemmJob> bj(jobs);
        for (size_t q = 0; q < jobs.size(); ++q) {
            if (!jobs[q].f32) continue;
            const float* xf = static_cast<const float*>(jobs[q].x);
            xb[q].resize(size_t(jobs[q].rows) * K);
            yb[q].resize(size_t(jobs[q].rows) * N);
            for (size_t e = 0; e < xb[q].size(); ++e) xb[q][e] = f32_to_bf16(xf[e]);
            bj[q].x = xb[q].data(); bj[q].y = yb[q].data(); bj[q].f32 = false; bj[q].bias = nullptr;
        }
        run_gemm_jobs(N, K, bj);
        for (size_t q = 0; q < jobs.size(); ++q) {
            if (!jobs[q].f32) continue;
            float* yf = static_cast<float*>(jobs[q].y);
            for (int r = 0; r < jobs[q].rows; ++r)
                for (int n = 0; n < N; ++n)
                    yf[size_t(r) * N + n] = bf16_to_f32(yb[q][size_t(r) * N + n]) + (jobs[q].bias ? jobs[q].bias[n] : 0.f);
        }
        return;
    }
    const ResidentWeight& r0 = impl_->weights[jobs[0].w];
    const KernelSpec* g = nullptr;
    if (r0.flex)
        for (const auto& s : impl_->specs)
            if (s.kind == "gemm" && s.flex && s.N == r0.Np && s.K == r0.Kp && s.wlayout == r0.wlayout) { g = &s; break; }
    static const bool off = std::getenv("ALVEARE_NO_GEMM_FLEX") != nullptr;
    if (r0.flex && run_gemm_ws(N, K, jobs)) return;
    if (!g || off) { ComputeDevice::run_gemm_jobs(N, K, jobs); return; }
    prof::ScopedTimer _prof_timer(nullptr);
    const int Np = r0.Np, Kp = r0.Kp, B = g->B;
    for (const GemmJob& j : jobs) {
        const ResidentWeight& rw = impl_->weights[j.w];
        if (!rw.flex || rw.N != N || rw.K != K || rw.Np != Np || rw.Kp != Kp || rw.qblk != g->qblk)
            throw std::runtime_error("npu: flex gemm weight/shape mismatch");
    }
    LoadedKernel& lk = impl_->ensure_loaded("gemm", Np, Kp, B);
    const int kt = Kp / g->k_tile;
    const size_t in_bytes = size_t(B) * Kp * 2, out_bytes = size_t(kt) * Np * B * sizeof(float);

    struct Run { size_t job; int row0, nrows; };
    std::vector<Run> plan;
    for (size_t i = 0; i < jobs.size(); ++i)
        for (int r = 0; r < jobs[i].rows; r += B)
            plan.push_back({i, r, std::min(B, jobs[i].rows - r)});
    // Runs go out in waves (bounded host buffers and command queue), double
    // buffered: the host prepares wave k+1 and post-processes wave k-1 while the
    // NPU runs wave k.
    const size_t wave = 32;
    const size_t nwaves = (plan.size() + wave - 1) / wave;
    const size_t nbuf = std::min(nwaves > 1 ? 2 * wave : wave, plan.size());
    while (lk.x_bos.size() < nbuf)
        lk.x_bos.emplace_back(impl_->device, in_bytes, XRT_BO_FLAGS_HOST_ONLY, lk.kernel.group_id(4));
    while (lk.y_bos.size() < nbuf)
        lk.y_bos.emplace_back(impl_->device, out_bytes, XRT_BO_FLAGS_HOST_ONLY, lk.kernel.group_id(5));
    const int hthreads = gemm_host_threads();
    using msd = std::chrono::duration<double, std::milli>;
    auto wave_n = [&](size_t k) { return std::min(wave, plan.size() - k * wave); };
    auto slot = [&](size_t k, size_t q) { return (k % 2) * wave + q; };

    // Pad + tile x of every run of wave k.
    auto prep = [&](size_t k) {
        const size_t w0 = k * wave, nw = wave_n(k);
        auto t0 = std::chrono::steady_clock::now();
        #pragma omp parallel num_threads(int(std::min<size_t>(nw, hthreads)))
        {
            std::vector<uint16_t> xpad(size_t(B) * Kp);
            #pragma omp for schedule(static)
            for (long q = 0; q < long(nw); ++q) {
                const Run& p = plan[w0 + q];
                const GemmJob& j = jobs[p.job];
                std::fill(xpad.begin(), xpad.end(), uint16_t(0));
                for (int r = 0; r < p.nrows; ++r)
                    std::memcpy(&xpad[size_t(r) * Kp],
                                static_cast<const uint16_t*>(j.x) + size_t(p.row0 + r) * K, size_t(K) * 2);
                xrt::bo& xb = lk.x_bos[slot(k, q)];
                gemm_v2_tile_x(xpad.data(), B, Kp, g->k_tile, xb.map<uint16_t*>());
                xb.sync(XCL_BO_SYNC_BO_TO_DEVICE, in_bytes, 0);
                arm_output(lk.y_bos[slot(k, q)], out_bytes);
            }
        }
        g_gp_prep += msd(std::chrono::steady_clock::now() - t0).count();
    };
    auto launch = [&](size_t k) {
        const size_t w0 = k * wave, nw = wave_n(k);
        std::vector<xrt::run> runs;
        runs.reserve(nw);
        for (size_t q = 0; q < nw; ++q)
            runs.push_back(lk.kernel(impl_->opcode, lk.instr, lk.ninstr, impl_->weights[jobs[plan[w0 + q].job].w].bo,
                                     lk.x_bos[slot(k, q)], lk.y_bos[slot(k, q)]));
        return runs;
    };
    auto wait_all = [&](std::vector<xrt::run>& runs) {
        auto t0 = std::chrono::steady_clock::now();
        for (auto& r : runs) r.wait();
        g_gp_dev += msd(std::chrono::steady_clock::now() - t0).count();
    };
    // Sum the kt partials (same C-tile layout per chunk: a contiguous add),
    // then untile into the job's bf16 rows.
    auto post = [&](size_t k) {
        const size_t w0 = k * wave, nw = wave_n(k);
        auto t0 = std::chrono::steady_clock::now();
        const int m = g->m, NBB = B / 8;
        #pragma omp parallel num_threads(int(std::min<size_t>(nw, hthreads)))
        {
            std::vector<float> acc(size_t(Np) * B);
            #pragma omp for schedule(static)
            for (long q = 0; q < long(nw); ++q) {
                const Run& p = plan[w0 + q];
                const GemmJob& j = jobs[p.job];
                xrt::bo& yb = lk.y_bos[slot(k, q)];
                const float* yp = yb.map<const float*>();
                const size_t cs = size_t(Np) * B;
                // One pass: sum the kt partials and look for the guard's sentinel
                // (a value no kernel writes); only if one is left, take the slow
                // path (re-sync until the data is there) and sum again.
                auto sum_partials = [&] {
                    const uint32_t* yu = reinterpret_cast<const uint32_t*>(yp);
                    uint32_t miss = 0;
                    for (size_t i = 0; i < cs; ++i) { acc[i] = yp[i]; miss |= (yu[i] == ~0u); }
                    for (int c = 1; c < kt; ++c) {
                        const float* yc = yp + size_t(c) * cs;
                        const uint32_t* yuc = yu + size_t(c) * cs;
                        for (size_t i = 0; i < cs; ++i) { acc[i] += yc[i]; miss |= (yuc[i] == ~0u); }
                    }
                    return miss != 0;
                };
                yb.sync(XCL_BO_SYNC_BO_FROM_DEVICE, out_bytes, 0);
                if (sum_partials() && output_guard_on()) {
                    collect_output(yb, out_bytes, 4, "gemm flex");
                    sum_partials();
                }
                uint16_t* dst = static_cast<uint16_t*>(j.y);
                size_t idx = 0;
                for (int gi = 0; gi < Np / m; ++gi)
                    for (int mi = 0; mi < m / 8; ++mi)
                        for (int bb = 0; bb < NBB; ++bb)
                            for (int t = 0; t < 8; ++t) {
                                const int n = gi * m + mi * 8 + t;
                                for (int bl = 0; bl < 8; ++bl, ++idx) {
                                    const int b = bb * 8 + bl;
                                    if (n < N && b < p.nrows)
                                        dst[size_t(p.row0 + b) * N + n] = bf16(acc[idx]).v;
                                }
                            }
            }
        }
        g_gp_post += msd(std::chrono::steady_clock::now() - t0).count();
    };

    prep(0);
    std::vector<xrt::run> cur = launch(0);
    for (size_t k = 0; k < nwaves; ++k) {
        if (k + 1 < nwaves) prep(k + 1);         // overlaps wave k on the NPU
        wait_all(cur);
        if (k + 1 < nwaves) cur = launch(k + 1);
        post(k);                                  // overlaps wave k+1 on the NPU
    }
}

void NpuRegistry::run_gemv(int N, int K, WeightHandle w, const void* x_bf16,
                           void* y_bf16) {
    if (w < impl_->weights.size() && impl_->weights[w].flex) {
        run_gemv_flex(N, K, {w}, {x_bf16}, y_bf16);
        return;
    }
    prof::ScopedTimer _prof_timer(nullptr);
    if (w >= impl_->weights.size())
        throw std::runtime_error("npu: invalid weight handle");
    const ResidentWeight& rw = impl_->weights[w];
    if (rw.N != N || rw.K != K)
        throw std::runtime_error("npu: weight/shape mismatch in run_gemv: expected (" + std::to_string(rw.N) + ", " + std::to_string(rw.K) + "), got (" + std::to_string(N) + ", " + std::to_string(K) + ")");

    LoadedKernel& lk = impl_->ensure_loaded("gemv", N, K, 0);

    // Gated sub-timers: a gemv that measures 0.467 ms in bench_stat effectively costs
    // ~0.8 ms inside decode, and the gap is INSIDE this function (the profiler's host
    // buckets only account for ~30 ms/token). Split upload / dispatch+wait / download to
    // find out which part it is.
    using gclk = std::chrono::steady_clock;
    const bool gp = npu_gemv_prof_on();
    auto t0 = gp ? gclk::now() : gclk::time_point{};

    std::memcpy(lk.x_bo.map<void*>(), x_bf16, size_t(K) * sizeof(uint16_t));
    lk.x_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    arm_output(lk.y_bo, size_t(N) * sizeof(uint16_t));
    auto t1 = gp ? gclk::now() : gclk::time_point{};
    auto run = lk.kernel(impl_->opcode, lk.instr, lk.ninstr, rw.bo, lk.x_bo,
                         lk.y_bo);
    run.wait();
    auto t2 = gp ? gclk::now() : gclk::time_point{};

    collect_output(lk.y_bo, size_t(N) * sizeof(uint16_t), 2, "gemv");
    std::memcpy(y_bf16, lk.y_bo.map<void*>(), size_t(N) * sizeof(uint16_t));

    if (gp) {
        auto t3 = gclk::now();
        auto ms = [](gclk::time_point a, gclk::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        npu_gemv_prof_add(ms(t0, t1), ms(t1, t2), ms(t2, t3));
    }
}

void NpuRegistry::run_gemv_batch(int N, int K, const std::vector<WeightHandle>& weights,
                                 const void* x_bf16, void* y_bf16_concat) {
    if (weights.empty()) return;
    if (weights[0] < impl_->weights.size() && impl_->weights[weights[0]].flex) {
        run_gemv_flex(N, K, weights, {x_bf16}, y_bf16_concat);
        return;
    }
    if (weights.size() == 1) {
        run_gemv(N, K, weights[0], x_bf16, y_bf16_concat);
        return;
    }

    LoadedKernel& lk = impl_->ensure_loaded("gemv", N, K, 0);
    const size_t num_tiles = weights.size();
    const size_t out_bytes = size_t(N) * sizeof(uint16_t);

    if (lk.y_bos.size() < num_tiles) {
        while (lk.y_bos.size() < num_tiles) {
            lk.y_bos.emplace_back(impl_->device, out_bytes, XRT_BO_FLAGS_HOST_ONLY, lk.kernel.group_id(5));
        }
    }

    // 1. Upload activation ONCE for all tiles
    void* x_map = lk.x_bo.map<void*>();
    std::memcpy(x_map, x_bf16, size_t(K) * sizeof(uint16_t));
    lk.x_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    for (size_t i = 0; i < num_tiles; ++i) arm_output(lk.y_bos[i], out_bytes);

    // 2. One-shot asynchronous launch of all tiles
    std::vector<xrt::run> runs;
    runs.reserve(num_tiles);
    for (size_t i = 0; i < num_tiles; ++i) {
        WeightHandle w = weights[i];
        if (w >= impl_->weights.size())
            throw std::runtime_error("npu: invalid weight handle in run_gemv_batch");
        const ResidentWeight& rw = impl_->weights[w];
        runs.push_back(lk.kernel(impl_->opcode, lk.instr, lk.ninstr, rw.bo, lk.x_bo, lk.y_bos[i]));
    }

    // 3. Wait for all tiles to complete
    for (size_t i = 0; i < num_tiles; ++i) {
        runs[i].wait();
    }

    // 4. Download and concatenate outputs
    uint16_t* dst = static_cast<uint16_t*>(y_bf16_concat);
    for (size_t i = 0; i < num_tiles; ++i) {
        collect_output(lk.y_bos[i], out_bytes, 2, "gemv batch");
        std::memcpy(dst + i * N, lk.y_bos[i].map<void*>(), out_bytes);
    }
}

void NpuRegistry::run_gemv_multi_in_batch(int N, int K, const std::vector<WeightHandle>& weights,
                                         const std::vector<const void*>& x_ptrs, void* y_bf16_concat) {
    if (weights.empty()) return;
    if (weights[0] < impl_->weights.size() && impl_->weights[weights[0]].flex) {
        run_gemv_flex(N, K, weights, x_ptrs, y_bf16_concat);
        return;
    }
    if (weights.size() == 1) {
        run_gemv(N, K, weights[0], x_ptrs[0], y_bf16_concat);
        return;
    }

    LoadedKernel& lk = impl_->ensure_loaded("gemv", N, K, 0);
    const size_t num_tiles = weights.size();
    const size_t in_bytes = size_t(K) * sizeof(uint16_t);
    const size_t out_bytes = size_t(N) * sizeof(uint16_t);

    if (lk.x_bos.size() < num_tiles) {
        while (lk.x_bos.size() < num_tiles) {
            lk.x_bos.emplace_back(impl_->device, in_bytes, XRT_BO_FLAGS_HOST_ONLY, lk.kernel.group_id(4));
        }
    }
    if (lk.y_bos.size() < num_tiles) {
        while (lk.y_bos.size() < num_tiles) {
            lk.y_bos.emplace_back(impl_->device, out_bytes, XRT_BO_FLAGS_HOST_ONLY, lk.kernel.group_id(5));
        }
    }

    // 1. Upload all input chunks
    for (size_t i = 0; i < num_tiles; ++i) {
        std::memcpy(lk.x_bos[i].map<void*>(), x_ptrs[i], in_bytes);
        lk.x_bos[i].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }

    for (size_t i = 0; i < num_tiles; ++i) arm_output(lk.y_bos[i], out_bytes);

    // 2. One-shot asynchronous launch of all tiles
    std::vector<xrt::run> runs;
    runs.reserve(num_tiles);
    for (size_t i = 0; i < num_tiles; ++i) {
        WeightHandle w = weights[i];
        if (w >= impl_->weights.size())
            throw std::runtime_error("npu: invalid weight handle in run_gemv_multi_in_batch");
        const ResidentWeight& rw = impl_->weights[w];
        runs.push_back(lk.kernel(impl_->opcode, lk.instr, lk.ninstr, rw.bo, lk.x_bos[i], lk.y_bos[i]));
    }

    // 3. Wait for all tiles to complete
    for (size_t i = 0; i < num_tiles; ++i) {
        runs[i].wait();
    }

    // 4. Download and concatenate outputs
    uint16_t* dst = static_cast<uint16_t*>(y_bf16_concat);
    for (size_t i = 0; i < num_tiles; ++i) {
        collect_output(lk.y_bos[i], out_bytes, 2, "gemv batch");
        std::memcpy(dst + i * N, lk.y_bos[i].map<void*>(), out_bytes);
    }
}

// gemm activations in / results out, in the layout the kernel was built for.
static void gemm_put_x(LoadedKernel& lk, int B, int K, const void* x_bf16) {
    if (lk.spec.layout == "v2") {
        gemm_v2_tile_x(static_cast<const uint16_t*>(x_bf16), B, K, lk.spec.k_tile,
                       lk.x_bo.map<uint16_t*>());
    } else {
        std::memcpy(lk.x_bo.map<void*>(), x_bf16, size_t(B) * K * sizeof(uint16_t));
    }
    lk.x_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
}

static void gemm_get_y(LoadedKernel& lk, int B, int N, void* y_bf16, const char* what) {
    collect_output(lk.y_bo, size_t(B) * N * sizeof(float), 4, what);
    // The mmul gemm kernel outputs fp32; convert to bf16 for the caller.
    const float* yf = lk.y_bo.map<const float*>();
    uint16_t* yout = static_cast<uint16_t*>(y_bf16);
    if (lk.spec.layout == "v2") {
        gemm_v2_untile_y(yf, N, B, lk.spec.m, [&](int b, int n, float v) {
            yout[size_t(b) * N + n] = bf16(v).v;
        });
        return;
    }
    for (size_t i = 0; i < size_t(B) * N; ++i) yout[i] = bf16(yf[i]).v;
}

void NpuRegistry::run_gemm(int B, int N, int K, WeightHandle w, const void* x_bf16,
                           void* y_bf16) {
    prof::ScopedTimer _prof_timer(nullptr);
    if (w >= impl_->weights.size())
        throw std::runtime_error("npu: invalid weight handle");
    const ResidentWeight& rw = impl_->weights[w];
    if (const KernelSpec* g = impl_->find_spec("gemm", N, K, B); g && g->qblk != rw.qblk)
        throw std::runtime_error("npu: run_gemm weight stored with " + std::to_string(rw.qblk) +
                                 "-byte Q4 blocks but the gemm kernel reads " +
                                 std::to_string(g->qblk));
    if (rw.N != N || rw.K != K)
        throw std::runtime_error("npu: weight/shape mismatch in run_gemm: expected (" +
            std::to_string(rw.N) + ", " + std::to_string(rw.K) + "), got (" +
            std::to_string(N) + ", " + std::to_string(K) + ")");

    LoadedKernel& lk = impl_->ensure_loaded("gemm", N, K, B);

    gemm_put_x(lk, B, K, x_bf16);

    const size_t y_bytes = size_t(B) * N * sizeof(float);
    arm_output(lk.y_bo, y_bytes);
    auto run = lk.kernel(impl_->opcode, lk.instr, lk.ninstr, rw.bo, lk.x_bo, lk.y_bo);
    run.wait();

    if (std::getenv("ALVEARE_DUMP_Y")) {
        lk.y_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        const float* yf = lk.y_bo.map<const float*>();
        std::fprintf(stderr, "[dump] B=%d N=%d K=%d y_bytes=%zu\n", B, N, K, size_t(B)*N*4);
        std::fprintf(stderr, "[dump] yf fp32 [0..11]:");
        for (int i = 0; i < 12; ++i) std::fprintf(stderr, " %.5f", yf[i]);
        std::fprintf(stderr, "\n[dump] yf fp32 [N..N+5] (row1):");
        for (int i = 0; i < 6; ++i) std::fprintf(stderr, " %.5f", yf[size_t(N)+i]);
        const uint16_t* yb16 = reinterpret_cast<const uint16_t*>(yf);
        std::fprintf(stderr, "\n[dump] raw as bf16 [0..15]:");
        for (int i = 0; i < 16; ++i) { bf16 v; v.v = yb16[i]; std::fprintf(stderr, " %.5f", v.to_float()); }
        std::fprintf(stderr, "\n");
    }
    gemm_get_y(lk, B, N, y_bf16, "gemm");
}

void NpuRegistry::run_gemm_streamed(int B, int N, int K, const void* packed,
                                    size_t nbytes, const void* x_bf16, void* y_bf16) {
    prof::ScopedTimer _prof_timer(nullptr);
    LoadedKernel& lk = impl_->ensure_loaded("gemm", N, K, B);

    // The weight arrives as packed on disk (20-byte Q4 blocks). A gemm built for
    // 18-byte blocks (v4, qblk=18) must get the 2 pad bytes of each block dropped,
    // like create_gemv_weight does for resident weights; otherwise it reads the
    // buffer with the wrong stride and returns garbage.
    const bool drop_pad = (lk.spec.qblk == 18 && nbytes % 20 == 0);
    const size_t nblk = nbytes / 20;
    const size_t dev_bytes = drop_pad ? nblk * 18 : nbytes;

    // Upload the (non-resident) weight into a per-kernel scratch BO. Grown on
    // demand and reused across calls of the same gemm shape; this is the prefill
    // path only, so the per-chunk re-upload cost is acceptable.
    if (lk.w_scratch_bytes < dev_bytes) {
        lk.w_scratch = xrt::bo(impl_->device, dev_bytes, XRT_BO_FLAGS_HOST_ONLY,
                               lk.kernel.group_id(3));
        lk.w_scratch_bytes = dev_bytes;
    }
    // Measurement scaffold: separate weight-upload cost (what a resident weight
    // would eliminate) from kernel compute. Prints once per (N,K,B) shape.
    static const bool kProfStream = std::getenv("ALVEARE_PROFILE_STREAM") != nullptr;
    using _pc = std::chrono::steady_clock;
    auto _t0 = kProfStream ? _pc::now() : _pc::time_point{};

    if (drop_pad) {
        auto* dst = lk.w_scratch.map<uint8_t*>();
        const auto* src = static_cast<const uint8_t*>(packed);
        for (size_t b = 0; b < nblk; ++b) std::memcpy(dst + b * 18, src + b * 20, 18);
    } else {
        std::memcpy(lk.w_scratch.map<void*>(), packed, nbytes);
    }
    lk.w_scratch.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    auto _t1 = kProfStream ? _pc::now() : _pc::time_point{};

    gemm_put_x(lk, B, K, x_bf16);

    const size_t y_bytes = size_t(B) * N * sizeof(float);
    arm_output(lk.y_bo, y_bytes);
    auto run = lk.kernel(impl_->opcode, lk.instr, lk.ninstr, lk.w_scratch, lk.x_bo, lk.y_bo);
    run.wait();

    if (kProfStream) {
        auto _t2 = _pc::now();
        double up_ms = std::chrono::duration<double, std::milli>(_t1 - _t0).count();
        double cp_ms = std::chrono::duration<double, std::milli>(_t2 - _t1).count();
        static std::set<std::tuple<int,int,int>> seen;
        auto key = std::make_tuple(N, K, B);
        if (seen.insert(key).second)
            std::fprintf(stderr, "[stream] gemm N=%d K=%d B=%d  w_upload=%.1fms (%.1fMB)  compute+x+out=%.1fms\n",
                         N, K, B, up_ms, nbytes / 1e6, cp_ms);
    }

    gemm_get_y(lk, B, N, y_bf16, "gemm streamed");
}

void NpuRegistry::run_ffn_fused(int H, int I, const std::string& activation, WeightHandle w,
                                const void* x_bf16, void* y_bf16) {
    prof::ScopedTimer _prof_timer(&prof::ffn_seconds);
    if (w >= impl_->weights.size())
        throw std::runtime_error("npu: invalid weight handle");
    const ResidentWeight& rw = impl_->weights[w];
    if (rw.N != H || rw.K != I)
        throw std::runtime_error("npu: weight/shape mismatch in run_ffn_fused");

    LoadedKernel& lk = impl_->ensure_loaded("ffn_fused", 0, 0, 0, H, I, activation);

    std::memcpy(lk.x_bo.map<void*>(), x_bf16, size_t(H) * sizeof(uint16_t));
    lk.x_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    const size_t y_bytes = size_t(lk.spec.n_cores) * size_t(H) * sizeof(uint16_t);
    arm_output(lk.y_bo, y_bytes);
    auto run = lk.kernel(impl_->opcode, lk.instr, lk.ninstr, rw.bo, lk.x_bo,
                         lk.y_bo);
    run.wait();

    collect_output(lk.y_bo, y_bytes, 2, "ffn_fused");
    
    // CPU reduction: sum the n_cores partial results into y_bf16
    const uint16_t* y_partial = lk.y_bo.map<const uint16_t*>();
    uint16_t* y_out = static_cast<uint16_t*>(y_bf16);
    int n_cores = lk.spec.n_cores;
    
    // Convert to fp32, sum, convert back to bf16
    std::vector<float> y_fp32(H, 0.0f);
    for (int c = 0; c < n_cores; ++c) {
        for (int h = 0; h < H; ++h) {
            bf16 val;
            val.v = y_partial[c * H + h];
            y_fp32[h] += val.to_float();
        }
    }
    for (int h = 0; h < H; ++h) {
        bf16 val(y_fp32[h]);
        y_out[h] = val.v;
    }
}

void NpuRegistry::pin_gemv(int N, int K) {
    impl_->ensure_loaded("gemv", N, K, 0).pinned = true;
}

void NpuRegistry::pin_ffn_fused(int H, int I, const std::string& activation) {
    impl_->ensure_loaded("ffn_fused", 0, 0, 0, H, I, activation).pinned = true;
}

int NpuRegistry::loaded_contexts() const {
    return static_cast<int>(impl_->loaded.size());
}

} // namespace alveare

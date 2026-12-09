#include <iostream>
#include <string>
#include <memory>
#include <vector>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <chrono>
#include "alveare/config.h"
#include "alveare/bf16.h"
#include "alveare/weights.h"
#include "alveare/npu.h"
#include "alveare/model.h"
#include "alveare/tokenizer.h"
#include "alveare/generator.h"
#include "alveare/vision_embedder.h"
#include "alveare/audio_embedder.h"
#include "alveare/server.h"
#include "alveare/cpu_backend.h"
#include "alveare/gpu_backend.h"

using namespace alveare;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: alveare_runtime <model_dir> <manifest.json> [port] [--device npu|cpu|gpu] [--host ADDR]\n";
        return 1;
    }

    std::string model_dir = argv[1];
    std::string manifest_path = argv[2];
    int port = 8080;
    // No authentication here: the control server is the only entry point from the network.
    std::string host = "127.0.0.1";
    std::string device_str = "npu";

    for (int i = 3; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--device" && i + 1 < argc) {
            device_str = argv[++i];
        } else if (arg == "--host" && i + 1 < argc) {
            host = argv[++i];
        } else if (arg.rfind("--device=", 0) == 0) {
            device_str = arg.substr(9);
        } else if (arg[0] != '-') {
            try {
                port = std::stoi(arg);
            } catch (...) {}
        }
    }
    if (const char* env_dev = std::getenv("ALVEARE_DEVICE")) {
        device_str = env_dev;
    }
    std::transform(device_str.begin(), device_str.end(), device_str.begin(), ::tolower);

    try {
        std::cout << "Loading config from " << model_dir << "/config.json\n";
        ModelConfig config = load_config(model_dir + "/config.json");
        
        std::unique_ptr<ComputeDevice> dev;
        if (device_str == "cpu") {
            std::cout << "Initializing CPU Compute Backend (OpenMP + AVX2/AVX-512)...\n";
            dev = std::make_unique<CpuBackend>();
        } else if (device_str == "gpu" || device_str == "vulkan") {
            std::cout << "Initializing GPU Compute Backend (AMD Radeon 890M / Vulkan 1.4)...\n";
            dev = std::make_unique<GpuBackend>();
        } else {
            std::cout << "Initializing NPU Registry with manifest: " << manifest_path << "\n";
            dev = std::make_unique<NpuRegistry>(manifest_path);
        }

        std::cout << "Loading model weights...\n";
        ModelWeights mw = load_weights(model_dir, config, *dev);
        
        Model model(config, mw, *dev);

        // Launch-overhead probe: time gemv calls that stay on ONE shape vs calls
        // that ALTERNATE between two resident shapes. If alternating is much
        // slower, per-launch cost is dominated by kernel context switching (the
        // decode attention gemvs cycle Q/K/V/O shapes every call).
        // Determinism probe (NPU, ONESHAPE models): the same gemv tiles on the
        // same x must give bit-identical outputs on every call. Exit code 1 if
        // any call differs. ALVEARE_TEST_DET_IT sets the iterations (default 200).
        if (std::getenv("ALVEARE_TEST_DET")) {
            const auto& L0 = mw.layers[0];
            const int TN = L0.os_n, TK = L0.os_k;
            const auto& tiles = L0.os_gateup;
            const int T = int(tiles.size());
            if (T == 0 || TN <= 0 || TK <= 0) {
                std::cerr << "ALVEARE_TEST_DET: layer 0 has no oneshape tiles\n";
                return 2;
            }
            const char* it_env = std::getenv("ALVEARE_TEST_DET_IT");
            const int IT = it_env ? std::atoi(it_env) : 200;
            std::vector<bf16> x(TK, bf16(0.0f));
            uint32_t seed = 7;
            for (int i = 0; i < std::min(TK, config.hidden_size); ++i) {
                seed = seed * 1664525u + 1013904223u;
                x[i] = bf16(((seed >> 8) & 0xFFFF) / 65536.0f * 2.0f - 1.0f);
            }
            std::vector<uint16_t> ref(size_t(T) * TN), y(size_t(T) * TN);
            int total_bad = 0;
            auto probe = [&](const char* name, auto&& call) {
                call(ref.data());
                std::vector<int> bad(T, 0);
                for (int it = 0; it < IT; ++it) {
                    call(y.data());
                    for (int t = 0; t < T; ++t)
                        if (std::memcmp(&y[size_t(t) * TN], &ref[size_t(t) * TN], size_t(TN) * 2) != 0)
                            ++bad[t];
                }
                std::cout << "DET " << name << " (" << IT << " iterations) differing calls per tile:";
                for (int t = 0; t < T; ++t) { std::cout << " " << bad[t]; total_bad += bad[t]; }
                std::cout << "\n" << std::flush;
            };
            probe("one at a time", [&](uint16_t* out) {
                for (int t = 0; t < T; ++t)
                    dev->run_gemv(TN, TK, tiles[t], x.data(), out + size_t(t) * TN);
            });
            probe("batch", [&](uint16_t* out) { dev->run_gemv_batch(TN, TK, tiles, x.data(), out); });
            std::cout << (total_bad ? "DET FAIL\n" : "DET OK\n") << std::flush;
            return total_bad ? 1 : 0;
        }

        if (std::getenv("ALVEARE_TEST_LAUNCH")) {
            using clk = std::chrono::steady_clock;
            const int IT = 200;
            const auto& L0 = mw.layers[0];   // sliding: w_q 4096x4096, w_k 2048x4096
            std::vector<bf16> x4(4096, bf16(0.02f)), yq(4096), yk(2048);
            dev->run_gemv(4096, 4096, L0.w_q, x4.data(), yq.data());
            dev->run_gemv(2048, 4096, L0.w_k, x4.data(), yk.data());
            auto t0 = clk::now();
            for (int i = 0; i < IT; ++i) dev->run_gemv(4096, 4096, L0.w_q, x4.data(), yq.data());
            double same_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / IT;
            t0 = clk::now();
            for (int i = 0; i < IT; ++i) {
                dev->run_gemv(4096, 4096, L0.w_q, x4.data(), yq.data());
                dev->run_gemv(2048, 4096, L0.w_k, x4.data(), yk.data());
            }
            double alt_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / IT;
            std::cout << "\nLAUNCH probe (per gemv call):\n"
                      << "  same-shape (4096x4096 x" << IT << ")   = " << same_ms << " ms\n"
                      << "  alternating (q4096 + k2048)/2      = " << alt_ms / 2.0 << " ms\n"
                      << "  => switch penalty ~ " << (alt_ms / 2.0 - same_ms) << " ms/call\n" << std::flush;
            return 0;
        }

        // Benchmark hook: is a gemm(B=16) bandwidth-bound (~= one gemv, so
        // batching wins) or compute-bound (~= 16 gemv, so batching is futile)?
        // Times the big FFN gate shape (16384x4096) with a RESIDENT weight, plus
        // the streamed variant to isolate the host->device upload cost.
        if (std::getenv("ALVEARE_TEST_GEMM")) {
            using clk = std::chrono::steady_clock;
            const int N = 16384, K = 4096, B = 16;  // FFN gate
            auto& gate = mw.layers[0].ffn_gate_bytes;
            WeightHandle wg = dev->create_gemv_weight(N, K, gate.data(), gate.size());
            std::vector<bf16> x(K, bf16(0.02f)), y_gemv(N);
            std::vector<bf16> xb(static_cast<size_t>(B) * K, bf16(0.02f));
            std::vector<bf16> yb(static_cast<size_t>(B) * N);
            auto ms = [](clk::time_point a, clk::time_point b, int n) {
                return std::chrono::duration<double, std::milli>(b - a).count() / n;
            };
            const int IT = 20;
            dev->run_gemv(N, K, wg, x.data(), y_gemv.data());        // warmup
            auto t0 = clk::now();
            for (int i = 0; i < IT; ++i) dev->run_gemv(N, K, wg, x.data(), y_gemv.data());
            double gemv_ms = ms(t0, clk::now(), IT);

            dev->run_gemm(B, N, K, wg, xb.data(), yb.data());        // warmup
            t0 = clk::now();
            for (int i = 0; i < IT; ++i) dev->run_gemm(B, N, K, wg, xb.data(), yb.data());
            double gemm_ms = ms(t0, clk::now(), IT);
            std::cout << "TIMING gemv(" << N << "x" << K << ")=" << gemv_ms
                      << " ms, gemm B=" << B << " resident=" << gemm_ms << " ms\n" << std::flush;

            // Correctness: every row of xb is different, so a wrong row/column
            // order in the batched layout shows up. Row r of the gemm must match
            // a gemv on row r of xb.
            uint32_t seed = 12345;
            for (auto& v : xb) {
                seed = seed * 1664525u + 1013904223u;
                v = bf16(((seed >> 8) & 0xFFFF) / 65536.0f * 0.2f - 0.1f);
            }
            dev->run_gemm(B, N, K, wg, xb.data(), yb.data());
            float worst = 0.0f;
            for (int r = 0; r < B; ++r) {
                dev->run_gemv(N, K, wg, xb.data() + size_t(r) * K, y_gemv.data());
                float dr = 0.0f, ymax = 0.0f;
                for (int i = 0; i < N; ++i) {
                    ymax = std::max(ymax, std::fabs(y_gemv[i].to_float()));
                    dr = std::max(dr, std::fabs(yb[size_t(r) * N + i].to_float() - y_gemv[i].to_float()));
                }
                worst = std::max(worst, dr / std::max(ymax, 1e-6f));
                if (r == 0 || r == 7 || r == 8 || r == 15)
                    std::cout << "GEMM(resident) row" << r << " maxdiff=" << dr
                              << " (max|y|=" << ymax << ")\n";
            }
            std::cout << "GEMM(resident) worst relative diff over " << B
                      << " distinct rows: " << worst << "\n" << std::flush;
            dev->run_gemv(N, K, wg, xb.data(), y_gemv.data());   // row 0 for the streamed check
            // Streamed variant: fresh weight upload (like the standalone verify).
            std::vector<bf16> ybs(static_cast<size_t>(B) * N);
            dev->run_gemm_streamed(B, N, K, gate.data(), gate.size(), xb.data(), ybs.data());
            for (int r : {0}) {
                float dr = 0.0f;
                for (int i = 0; i < N; ++i)
                    dr = std::max(dr, std::fabs(ybs[size_t(r) * N + i].to_float() - y_gemv[i].to_float()));
                std::cout << "GEMM(streamed) row" << r << " maxdiff=" << dr << "  y[0..3]: ";
                for (int i = 0; i < 4; ++i) std::cout << ybs[size_t(r) * N + i].to_float() << " ";
                std::cout << "\n" << std::flush;
            }

            dev->run_gemm_streamed(B, N, K, gate.data(), gate.size(), xb.data(), yb.data());
            t0 = clk::now();
            for (int i = 0; i < IT; ++i)
                dev->run_gemm_streamed(B, N, K, gate.data(), gate.size(), xb.data(), yb.data());
            double gemm_str_ms = ms(t0, clk::now(), IT);

            // Fused FFN (whole gate+up+gelu+down) in isolation, vs the isolated
            // gemvs it replaces. If fused >> ~3x gemv, decode should switch to
            // separate gemvs.
            const int H = 4096, I = 16384;
            std::vector<bf16> xh(H, bf16(0.02f)), yh(H);
            dev->run_ffn_fused(H, I, "gelu", mw.layers[0].w_ffn_fused, xh.data(), yh.data());
            t0 = clk::now();
            for (int i = 0; i < IT; ++i)
                dev->run_ffn_fused(H, I, "gelu", mw.layers[0].w_ffn_fused, xh.data(), yh.data());
            double fused_ms = ms(t0, clk::now(), IT);

            // up gemv (same 16384x4096 shape as gate) for the separate estimate.
            auto& up = mw.layers[0].ffn_up_bytes;
            WeightHandle wu = dev->create_gemv_weight(N, K, up.data(), up.size());
            dev->run_gemv(N, K, wu, x.data(), y_gemv.data());
            t0 = clk::now();
            for (int i = 0; i < IT; ++i) dev->run_gemv(N, K, wu, x.data(), y_gemv.data());
            double up_ms = ms(t0, clk::now(), IT);

            std::cout << "\nFFN gate 16384x4096 timing (avg over " << IT << "):\n"
                      << "  gemv(1 tok)         = " << gemv_ms << " ms\n"
                      << "  gemm(16) resident   = " << gemm_ms << " ms  (per-tok "
                      << gemm_ms / B << " ms)\n"
                      << "  gemm(16) streamed   = " << gemm_str_ms << " ms  (per-tok "
                      << gemm_str_ms / B << " ms)\n"
                      << "  => batch speedup vs gemv (resident): "
                      << (gemv_ms * B) / gemm_ms << "x\n\n"
                      << "Decode FFN, fused vs separate (per token):\n"
                      << "  fused (gate+up+gelu+down) = " << fused_ms << " ms\n"
                      << "  gate gemv                 = " << gemv_ms << " ms\n"
                      << "  up gemv                   = " << up_ms << " ms\n"
                      << "  (down gemv ~ gate; +CPU gelu) est separate ~ "
                      << (gemv_ms + up_ms + gemv_ms) << " ms\n"
                      << "  => fused / separate est   = "
                      << fused_ms / (gemv_ms + up_ms + gemv_ms) << "x\n" << std::flush;
            return 0;
        }

        std::unique_ptr<Tokenizer> tokenizer;
        std::string tok_path = model_dir + "/tokenizer.json";
        try {
            tokenizer = std::make_unique<GemmaTokenizer>(tok_path);
            std::cout << "Loaded tokenizer from " << tok_path << "\n";
        } catch (const std::exception& e) {
            std::cerr << "Warning: no usable tokenizer (" << e.what()
                      << "), falling back to byte StubTokenizer.\n";
            tokenizer = std::make_unique<StubTokenizer>();
        }

        Generator generator(model, mw, *tokenizer);
        std::cout << "Model ready.\n";

        // In-process self-test: run generate() on a fixed prompt and print the
        // decoded text, then exit. Lets us validate the batched prefill in a
        // single foreground process (no server/curl). ALVEARE_SELFTEST may hold
        // the user message; defaults to a short greeting.
        if (const char* st = std::getenv("ALVEARE_SELFTEST")) {
            std::string u1 = (st[0] != '\0') ? st : "Ciao! Come stai?";
            bool is_gemma = (config.model_type == "gemma3" || config.is_gemma4());
            GenerationParams gp;
            gp.max_tokens = 16;
            auto run = [&](const std::string& prompt, std::string* capture) {
                std::cout << std::flush;
                generator.generate(prompt, gp, [&](const std::string& tok) {
                    if (capture) *capture += tok;
                    std::cout << tok << std::flush;
                    return true;
                });
            };

            if (!is_gemma) {
                std::cout << "\n=== SELFTEST: " << u1 << " ===\nOUTPUT: " << std::flush;
                run(u1, nullptr);
                std::cout << "\n=== SELFTEST done ===\n" << std::flush;
                return 0;
            }

            // Turn 1.
            std::string p1 = "<bos><|turn>user\n" + u1 + "<turn|>\n"
                             "<|turn>model\n<|channel>thought\n<channel|>";
            std::string resp1;
            std::cout << "\n=== TURN 1: " << u1 << " ===\nOUTPUT: " << std::flush;
            run(p1, &resp1);

            // Rerun the identical prompt: KV reuse must skip the whole prefill and
            // reproduce resp1 exactly (correctness oracle for the cache reuse).
            std::string resp1b;
            std::cout << "\n=== RERUN (identical, expect full KV reuse) ===\nOUTPUT: " << std::flush;
            run(p1, &resp1b);
            std::cout << "\n[rerun matches turn 1: " << (resp1b == resp1 ? "YES" : "NO") << "]\n" << std::flush;

            // Turn 2: real multi-turn follow-up. Replay the assistant turn WITH
            // the generation-prompt suffix (<|channel>thought<channel|>) so the
            // history tokens match what is already in the KV cache and the whole
            // conversation prefix (through response 1) is reused.
            std::string u2 = "E qual e' la capitale d'Italia?";
            std::string p2 = "<bos><|turn>user\n" + u1 + "<turn|>\n"
                             "<|turn>model\n<|channel>thought\n<channel|>" + resp1 + "<turn|>\n"
                             "<|turn>user\n" + u2 + "<turn|>\n"
                             "<|turn>model\n<|channel>thought\n<channel|>";
            std::cout << "\n=== TURN 2: " << u2 << " ===\nOUTPUT: " << std::flush;
            run(p2, nullptr);
            std::cout << "\n=== SELFTEST done ===\n" << std::flush;
            return 0;
        }

        // Benchmark mode: time each distinct kernel shape (ms + GMAC/s, the
        // roofline data) then run a real generation for end-to-end prefill/decode
        // timing via the existing per-token log. Emits machine-parseable lines
        // for tests/bench/run_bench.py. gemma4-focused.
        if (std::getenv("ALVEARE_BENCH")) {
            using clk = std::chrono::steady_clock;
            const int IT = 20;
            auto avg_ms = [](clk::time_point a, clk::time_point b, int n) {
                return std::chrono::duration<double, std::milli>(b - a).count() / n;
            };
            std::cout << "=== ALVEARE BENCH START ===\n"
                      << "BENCH_META model_type=" << config.model_type
                      << " layers=" << config.num_hidden_layers << "\n" << std::flush;

            auto bench_gemv = [&](const char* label, int N, int K, WeightHandle w) {
                std::vector<bf16> x(K, bf16(0.02f)), y(N);
                dev->run_gemv(N, K, w, x.data(), y.data());  // warmup
                auto t0 = clk::now();
                for (int i = 0; i < IT; ++i) dev->run_gemv(N, K, w, x.data(), y.data());
                double ms = avg_ms(t0, clk::now(), IT);
                double gmacs = double(N) * K / (ms / 1000.0) / 1e9;
                std::cout << "KERNEL gemv " << label << " " << N << " " << K << " "
                          << ms << " " << gmacs << "\n" << std::flush;
            };
            int K_padded = config.get_padded_hidden_size();
            if (!mw.layers.empty()) {
                const auto& l0 = mw.layers[0];
                if (l0.os_n > 0 && !l0.os_qkv_tiles.empty()) {
                    bench_gemv("qkv_tile", l0.os_n, l0.os_k, l0.os_qkv_tiles[0]);
                } else if (l0.w_qkv != kInvalidWeight) {
                    bench_gemv("qkv_fused", l0.n_qkv, K_padded, l0.w_qkv);
                } else if (l0.w_q != kInvalidWeight) {
                    bench_gemv("q", config.model_type == "gemma3" ? 2048 : (config.num_attention_heads * config.head_dim), K_padded, l0.w_q);
                }
                if (l0.os_n > 0 && !l0.os_o_tiles.empty()) {
                    bench_gemv("o_tile", l0.os_n, l0.os_k, l0.os_o_tiles[0]);
                } else if (l0.w_o != kInvalidWeight) {
                    int o_n = l0.o_gemv_n > 0 ? l0.o_gemv_n : K_padded;
                    int o_k = l0.o_gemv_k > 0 ? l0.o_gemv_k : (config.model_type == "gemma3" ? 2048 : (config.num_attention_heads * config.head_dim));
                    bench_gemv("o", o_n, o_k, l0.w_o);
                }
            }
            if (!mw.lm_head_chunks.empty())
                bench_gemv("lm_head", mw.lm_head_chunk_N, mw.lm_head_K, mw.lm_head_chunks[0]);

            if (!mw.layers.empty() && mw.layers[0].w_ffn_fused != kInvalidWeight) {
                int H = config.get_padded_hidden_size();
                int I = config.get_padded_intermediate_size();
                std::string act = (config.model_type == "gemma3" || config.is_gemma4()) ? "gelu" : "silu";
                std::vector<bf16> xh(H, bf16(0.02f)), yh(H);
                dev->run_ffn_fused(H, I, act, mw.layers[0].w_ffn_fused, xh.data(), yh.data());
                auto t0 = clk::now();
                for (int i = 0; i < IT; ++i)
                    dev->run_ffn_fused(H, I, act, mw.layers[0].w_ffn_fused, xh.data(), yh.data());
                double ms = avg_ms(t0, clk::now(), IT);
                double gmacs = 3.0 * H * I / (ms / 1000.0) / 1e9;
                std::cout << "KERNEL ffn_fused ffn " << H << " " << I << " " << ms
                          << " " << gmacs << "\n" << std::flush;
            }
            {   // batched gemm on the FFN gate shape (for the batch-vs-gemv record)
                int N = 16384, K = 4096, B = 16;
                auto& gate = mw.layers[0].ffn_gate_bytes;
                WeightHandle wg = dev->create_gemv_weight(N, K, gate.data(), gate.size());
                std::vector<bf16> xb(size_t(B) * K, bf16(0.02f)), yb(size_t(B) * N);
                dev->run_gemm(B, N, K, wg, xb.data(), yb.data());
                auto t0 = clk::now();
                for (int i = 0; i < IT; ++i) dev->run_gemm(B, N, K, wg, xb.data(), yb.data());
                double ms = avg_ms(t0, clk::now(), IT);
                double gmacs = double(B) * N * K / (ms / 1000.0) / 1e9;
                std::cout << "KERNEL gemm16 gate " << N << " " << K << " " << ms
                          << " " << gmacs << "\n" << std::flush;
            }
            std::cout << "=== ALVEARE BENCH KERNELS DONE ===\n" << std::flush;

            // End-to-end: a real generation. generate() logs "Prefill completed
            // in Xs" and per-token "Token n/m in Xms [ffn=.. gemv=.. lm_head=..
            // cpu=..]" which the driver parses.
            std::string prompt =
                "<bos><|turn>user\nCiao! Come stai?<turn|>\n"
                "<|turn>model\n<|channel>thought\n<channel|>";
            GenerationParams gp;
            gp.max_tokens = 8;
            generator.generate(prompt, gp, [](const std::string&) { return true; });
            std::cout << "=== ALVEARE BENCH END ===\n" << std::flush;
            return 0;
        }

        VisionEmbedder vision_embedder;
        std::string vision_dir = model_dir + "/vision";
        if (vision_embedder.load(vision_dir)) {
            std::cout << "[alveare_runtime] VisionEmbedder active for multimodal vision input\n" << std::flush;
        }

        AudioEmbedder audio_embedder;
        std::string audio_dir = model_dir + "/audio";
        if (audio_embedder.load(audio_dir)) {
            std::cout << "[alveare_runtime] AudioEmbedder active for multimodal audio input\n" << std::flush;
        }

        ApiServer server(generator,
                         vision_embedder.is_loaded() ? &vision_embedder : nullptr,
                         audio_embedder.is_loaded() ? &audio_embedder : nullptr);
        server.start(port, host);
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}

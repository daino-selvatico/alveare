#pragma once
#include <vector>
// Cost model that decides, from measured timings, when the batched (B=16 GEMM)
// path pays off against the single-token path:
//   * prefill: a chunk of n prompt rows goes batched only if n single-token
//     forwards would cost more than one batched pass;
//   * speculative decode: a draft is verified only if the expected tokens per
//     verify (accepted + the correction) are worth more than one batched pass.
// With a slow GEMM (one batched pass ~ 11 single tokens on the 12B) speculation
// switches itself off; with a fast GEMM it switches back on. Header-only and
// free of NPU types so it can be unit-tested without hardware.

namespace alveare {

class SpecPolicy {
public:
    // Without measurements, a prefill chunk this small runs token by token.
    static constexpr int kDefaultMinBatchRows = 8;

    void observe_single(double ms) { ema(single_ms_, ms); }
    void observe_batch(double ms) { ema(batch_ms_, ms); }
    void observe_accept(int accepted) { ema(accept_, double(accepted)); }

    double single_ms() const { return single_ms_; }
    double batch_ms() const { return batch_ms_; }
    double expected_accept() const { return accept_; }

    // True if a prefill chunk of `rows` prompt tokens should use the batched pass.
    bool batch_prefill(int rows) const {
        if (rows <= 1) return false;
        if (single_ms_ > 0.0 && batch_ms_ > 0.0) return rows * single_ms_ >= batch_ms_;
        return rows >= kDefaultMinBatchRows;
    }

    // True if a draft of `draft_len` tokens is worth one batched verify. Until a
    // batched pass has been timed, verify (that first verify is the measurement).
    bool verify(int draft_len) const {
        if (draft_len <= 0) return false;
        if (batch_ms_ <= 0.0 || single_ms_ <= 0.0) return true;
        double acc = accept_ < 0.0 ? double(draft_len) : accept_;
        if (acc > draft_len) acc = draft_len;
        return (acc + 1.0) * single_ms_ >= batch_ms_;
    }

private:
    static void ema(double& slot, double v) {
        constexpr double a = 0.3;
        slot = (slot < 0.0) ? v : (1.0 - a) * slot + a * v;
    }
    double single_ms_ = -1.0;
    double batch_ms_ = -1.0;
    double accept_ = -1.0;
};

// Shadow bookkeeping for a draft that was NOT verified: counts how many of its
// tokens the model goes on to produce anyway, so the acceptance estimate keeps
// tracking the text even while speculation is switched off.
class ShadowDraft {
public:
    bool active() const { return !draft_.empty(); }
    void start(const std::vector<int>& draft) { draft_ = draft; matched_ = 0; }
    // Feed the next produced token. Returns the accepted count once the shadow
    // draft is resolved (first mismatch or fully matched), else -1.
    int feed(int token) {
        if (draft_.empty()) return -1;
        if (token == draft_[matched_]) {
            ++matched_;
            if (matched_ < static_cast<int>(draft_.size())) return -1;
        }
        int r = matched_;
        draft_.clear();
        matched_ = 0;
        return r;
    }

private:
    std::vector<int> draft_;
    int matched_ = 0;
};

}  // namespace alveare

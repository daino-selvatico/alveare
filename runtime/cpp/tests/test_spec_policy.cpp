// Unit test for SpecPolicy / ShadowDraft (no NPU). Built and run by
// tests/test_spec_policy.py.
#include "alveare/spec_policy.h"
#include <cstdio>
#include <cstdlib>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

int main() {
    using alveare::SpecPolicy;
    using alveare::ShadowDraft;

    // No measurements: small prefill chunks go token by token, verify is allowed (probe).
    SpecPolicy p;
    CHECK(!p.batch_prefill(1));
    CHECK(!p.batch_prefill(SpecPolicy::kDefaultMinBatchRows - 1));
    CHECK(p.batch_prefill(16));
    CHECK(p.verify(7));
    CHECK(!p.verify(0));

    // 12B with today's slow GEMM: 178 ms per token, ~1900 ms per batched pass.
    p.observe_single(178.0);
    p.observe_batch(1900.0);
    CHECK(!p.batch_prefill(1));
    CHECK(!p.batch_prefill(10));   // 10 x 178 = 1780 < 1900
    CHECK(p.batch_prefill(11));    // 11 x 178 = 1958 >= 1900
    CHECK(!p.verify(7));           // even 7 accepted + 1 = 8 tokens < 10.7
    p.observe_accept(7);
    CHECK(!p.verify(7));

    // Fast GEMM: one batched pass ~ 2 tokens. Verify pays off with >= 1 accepted.
    SpecPolicy q;
    q.observe_single(178.0);
    q.observe_batch(350.0);
    CHECK(q.verify(3));            // no acceptance history: optimistic
    q.observe_accept(0);
    CHECK(!q.verify(3));           // 1 x 178 < 350
    for (int i = 0; i < 10; ++i) q.observe_accept(3);
    CHECK(q.verify(3));            // ~4 x 178 >= 350

    // Shadow draft: counts the matched prefix, resolves on mismatch or full match.
    ShadowDraft s;
    CHECK(!s.active());
    s.start({10, 11, 12});
    CHECK(s.feed(10) == -1);
    CHECK(s.feed(99) == 1);
    CHECK(!s.active());
    s.start({5, 6});
    CHECK(s.feed(5) == -1);
    CHECK(s.feed(6) == 2);
    CHECK(!s.active());
    s.start({7});
    CHECK(s.feed(8) == 0);
    CHECK(s.feed(7) == -1);        // inactive: ignored

    std::puts("spec_policy OK");
    return 0;
}

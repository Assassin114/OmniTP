#include "rolling_suffix.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>

using fnx::RollingSuffix;
using Tokens = std::vector<int>;

static void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
static void add(RollingSuffix& r, Tokens seq) {
    r.append_boundary();
    r.append_tokens(seq.data(), seq.size());
}
static void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if (*value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}
static void toggle(const char* value) { set_env("FNX_ROLLING_SUFFIX", value); }

// Small histories stay within the tables' associativity. Compare selection
// and truncation with a linear scan that knows nothing about either hash.
static void check_reference(size_t min_match) {
    set_env("FNX_SUFFIX_MIN_MATCH", std::to_string(min_match).c_str());
    set_env("FNX_SUFFIX_COLD_CAP", "1");
    std::mt19937 rng(8651);
    RollingSuffix index;
    for (int trial = 0; trial < 100; ++trial) {
        Tokens history;
        const int base = 1000 + trial * 20;
        for (int i = 0; i < 96; ++i) {
            const int token = base + static_cast<int>(rng() % 12);
            history.push_back(i % 19 == 0 ? -1 : token);
        }
        add(index, history);
        for (size_t end = min_match; end <= history.size(); ++end) {
            Tokens ctx(history.begin(), history.begin() + end);
            const int lk = static_cast<int>(rng() % 16);
            const int d1 = rng() % 2 ? -1 : base + static_cast<int>(rng() % 12);
            size_t best = 0, pos = 0;
            for (size_t p = min_match; p < history.size(); ++p) {
                if (history[p] < 0 || (d1 >= 0 && history[p] != d1)) continue;
                size_t n = 0;
                while (n < std::min({end, p, size_t(64)}) && ctx[end-1-n] >= 0 && ctx[end-1-n] == history[p-1-n]) ++n;
                if (n >= min_match && n >= best) {
                    best = n;
                    pos = p;
                }
            }
            Tokens expected;
            for (size_t i = 0; i < std::min(best, static_cast<size_t>(lk)) && pos+i < history.size() && history[pos+i] >= 0; ++i)
                expected.push_back(history[pos+i]);
            check(index.query(ctx, lk, d1) == expected, "linear reference");
        }
    }
    set_env("FNX_SUFFIX_MIN_MATCH", "");
}

int main() {
    set_env("FNX_ROLLING_SUFFIX", "");
    set_env("FNX_SUFFIX_MIN_MATCH", "");
    set_env("FNX_SUFFIX_COLD_CAP", "");
    set_env("FNX_SUFFIX_CURSOR_HINT", "");
    check_reference(3);
    check_reference(4);
    toggle("");
    check(!RollingSuffix::enabled(15) && !RollingSuffix::enabled(0), "default rolling suffix is disabled");
    check(!RollingSuffix::should_use(1024) && !RollingSuffix::should_use(8192) && !RollingSuffix::should_use(8193),
          "default rolling suffix never activates");
    toggle("1");
    check(RollingSuffix::enabled(15) && !RollingSuffix::enabled(0) && RollingSuffix::should_use(16), "enabled toggle");
    toggle("0");
    check(!RollingSuffix::enabled(15) && !RollingSuffix::should_use(16384), "disabled toggle");
    toggle("");

    // Legacy 3-gram coverage with explicit FNX_SUFFIX_MIN_MATCH=3
    set_env("FNX_SUFFIX_MIN_MATCH", "3");
    RollingSuffix r;
    add(r, {1,2,3,4,5,6,7,8,9});
    add(r, {4,5,6,42});
    check(r.query({1,2,3,4,5,6}, 15, -1) == Tokens({7,8,9}), "longest");
    check(r.query({4,5,6}, 3, -1) == Tokens({42}), "recent");
    check(r.query({4,5,6}, 3, 7) == Tokens({7,8,9}), "d1");
    check(r.query({4,5,6}, 3, 99).empty(), "d1 miss");
    check(r.query({4,5,6}, 0, -1).empty(), "zero lookup");
    add(r, {51,52,53,54,RollingSuffix::image_token,55});
    check(r.query({51,52,53}, 15, -1) == Tokens({54}), "encoded image continuation");
    check(r.query({53,54,RollingSuffix::image_token}, 15, -1).empty(), "encoded image key");
    add(r, {8,8,8,81,-42,9,9});
    add(r, {10,11});
    check(r.query({8,8,8}, 15, -1) == Tokens({81}), "negative continuation");
    check(r.query({-42,9,9}, 15, -1).empty(), "negative key");
    check(r.query({9,9,10}, 15, -1).empty(), "request boundary");
    add(r, {8,8,8});
    check(r.query({8,8,8}, 15, -1) == Tokens({81}), "persistent");
    // Two keys deliberately fold to the same hash. Expanded 16-way bucket absorbs 10 collisions,
    // while 20 insertions evict the 3-gram entry, leaving the earlier exact 6-gram discoverable.
    for (int i = 0; i < 10; ++i) add(r, {4,5,6 ^ 65537,92});
    check(r.query({4,5,6}, 15, -1) == Tokens({42}), "16-way bucket survives 10 collisions");
    for (int i = 0; i < 10; ++i) add(r, {4,5,6 ^ 65537,92});
    check(r.query({4,5,6}, 15, -1).empty(), "collision");
    check(r.query({1,2,3,4,5,6}, 15, -1) == Tokens({7,8,9}), "six ways");
    for (size_t i = 0; i < RollingSuffix::capacity; ++i) r.append_token(-1);
    check(r.query({1,2,3,4,5,6}, 15, -1).empty(), "expired");
    add(r, {13,14,15,16});
    for (size_t i = 0; i < RollingSuffix::capacity - 4; ++i) r.append_token(-1);
    check(r.query({13,14,15}, 15, -1) == Tokens({16}), "oldest live key");
    r.append_token(-1);
    check(r.query({13,14,15}, 15, -1).empty(), "partly overwritten key");
    Tokens seq(40);
    std::iota(seq.begin(), seq.end(), 100);
    add(r, seq);
    Tokens ctx(seq.begin(), seq.begin() + 20);
    check(r.query(ctx, 15, -1) == Tokens(seq.begin()+20, seq.begin()+35), "15-token window");
    Tokens a{21,22,23}, b{31,32,33};
    int next = 24;
    r.record(0, a, 0, a.data(), a.size(), true);
    r.record(1, b, 0, b.data(), b.size(), true);
    r.record(0, a, a.size(), &next, 1);
    check(r.query(a, 15, -1) == Tokens({24}) && r.query(b, 15, -1).empty(), "interleaved lanes");

    // V3-10 (F-13): Explicitly enable the legacy suffix options for coverage,
    // then verify their defaults are closed.
    set_env("FNX_SUFFIX_MIN_MATCH", "");
    set_env("FNX_SUFFIX_COLD_CAP", "");
    set_env("FNX_SUFFIX_CURSOR_HINT", "");
    check(RollingSuffix::default_min_match() == 4, "default min_match is 4");
    check(!RollingSuffix::cold_cap_enabled(), "default cold_cap is disabled");
    check(!RollingSuffix::cursor_hint_enabled(), "default cursor_hint is disabled");
    set_env("FNX_SUFFIX_MIN_MATCH", "3");
    set_env("FNX_SUFFIX_COLD_CAP", "1");
    set_env("FNX_SUFFIX_CURSOR_HINT", "1");
    RollingSuffix rf;
    add(rf, {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35});
    // Explicit FNX_SUFFIX_MIN_MATCH=3 accepts 3-gram matches; 4 still rejects them.
    check(rf.query({10, 11, 12}, 15, -1, 1.0) == Tokens({13, 14, 15}), "explicit min_match=3 accepts 3-gram");
    check(rf.query({10, 11, 12, 13}, 15, -1, 1.0) == Tokens({14, 15, 16, 17}), "min_match=3 accepts 4-gram");
    set_env("FNX_SUFFIX_MIN_MATCH", "4");
    rf.refresh_env();
    check(rf.query({10, 11, 12}, 15, -1, 1.0).empty(), "explicit min_match=4 rejects 3-gram");
    set_env("FNX_SUFFIX_MIN_MATCH", "3");
    rf.refresh_env();
    // Cursor hint test: after matching {200,201,202}, flood hash bucket for {201,202,203} with 24 collisions;
    // advancing context by 1 token still finds {204,205,206} via cursor hint.
    {
        RollingSuffix ch;
        add(ch, {200, 201, 202, 203, 204, 205, 206, 207});
        check(ch.query({200, 201, 202}, 15, -1, 1.0) == Tokens({203, 204, 205}), "cursor hint seed query");
        for (int i = 0; i < 24; ++i) add(ch, {201, 202, 203 ^ 65537, 999});
        check(ch.query({200, 201, 202, 203}, 15, -1, 1.0) == Tokens({204, 205, 206, 207}),
              "cursor hint rescues advancing verbatim copy after bucket eviction");
    }
    // Direct cold_cap injection in lookup_drafts_capped (linear scan for ctx <= 8192).
    {
        Tokens linear_ctx = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32};
        // Append 3-gram repeat [10,11,12]
        Tokens c3 = linear_ctx;
        c3.insert(c3.end(), {10, 11, 12});
        check(fnx::lookup_drafts_capped(c3, 15, -1, 1.0, true) == Tokens({13, 14, 15}), "linear capped accepts 3-gram at high res");
        check(fnx::lookup_drafts_capped(c3, 15, -1, 0.42, true).empty(), "linear capped rejects 3-gram at low res");
        // Append 10-gram repeat [10..19]
        Tokens c10 = linear_ctx;
        c10.insert(c10.end(), {10, 11, 12, 13, 14, 15, 16, 17, 18, 19});
        check(fnx::lookup_drafts_capped(c10, 15, 20, 1.0, true).size() == 10, "linear capped allows wide match at high res");
        check(fnx::lookup_drafts_capped(c10, 15, 20, 0.75, true).size() == 6, "linear capped caps at 6 at mid res");
        check(fnx::lookup_drafts_capped(c10, 15, 20, 0.42, true) == Tokens({20, 21, 22, 23}), "linear capped caps >=6 match at 4 at low res");
        check(fnx::lookup_drafts_capped(c10, 15, 20, 0.42, false).size() == 10, "linear cold_cap=false restores full width");
    }
    // Full 15-token wide window at high residency (>= 0.85) with d1 consensus gate.
    Tokens long_ctx{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
    check(rf.query(long_ctx, 15, 26, 1.0).size() == 10, "high residency allows wide window up to available/15");
    check(rf.query(long_ctx, 15, 999, 1.0).empty(), "d1 consensus gate blocks mismatch on wide window");
    // Exact 15-token cap test using 40-token sequence.
    add(rf, seq);
    check(rf.query(ctx, 15, 120, 0.90) == Tokens(seq.begin() + 20, seq.begin() + 35), "residency >=0.85 allows 15");
    check(rf.query(ctx, 15, 120, 0.75) == Tokens(seq.begin() + 20, seq.begin() + 26), "mid residency [0.65,0.85) caps at 6");
    check(rf.query(ctx, 5, 120, 0.75) == Tokens(seq.begin() + 20, seq.begin() + 25), "mid residency respects min(lk, 6)");
    check(rf.query(ctx, 15, 120, 0.42) == Tokens(seq.begin() + 20, seq.begin() + 24), "low residency <0.55 caps >=6 match at 4");
    check(rf.query(ctx, 3, 120, 0.42) == Tokens(seq.begin() + 20, seq.begin() + 23), "low residency respects min(lk, 4)");
    // Low residency (< 0.55) requires match >= 6: 4-gram and 5-gram matches must be rejected.
    check(rf.query({10, 11, 12, 13}, 15, 14, 0.42).empty(), "low residency rejects 4-gram match");
    check(rf.query({10, 11, 12, 13, 14}, 15, 15, 0.42).empty(), "low residency rejects 5-gram match");
    check(rf.query({10, 11, 12, 13, 14, 15}, 15, 16, 0.42) == Tokens({16, 17, 18, 19}), "low residency accepts 6-gram up to 4");
    // Disabling FNX_SUFFIX_COLD_CAP restores full 15-token wide window even at low residency.
    set_env("FNX_SUFFIX_COLD_CAP", "0");
    rf.refresh_env();
    check(rf.query(ctx, 15, 120, 0.42) == Tokens(seq.begin() + 20, seq.begin() + 35), "FNX_SUFFIX_COLD_CAP=0 disables cap");
    set_env("FNX_SUFFIX_COLD_CAP", "");
    rf.refresh_env();

    constexpr int samples = 100000;
    volatile int checksum = 0;
    RollingSuffix::Draft draft;
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < samples; ++i) {
        auto n = rf.query(ctx, 15, (i & 1) ? -1 : 120, draft, 1.0);
        checksum += draft[n - 1];
    }
    double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / samples;
    check(checksum == 134 * samples, "timed result");
    std::printf("rolling_suffix_test PASS | %d warm lookups | %.1f ns/lookup\n", samples, ns);
    set_env("FNX_ROLLING_SUFFIX", "");
    set_env("FNX_SUFFIX_MIN_MATCH", "");
    set_env("FNX_SUFFIX_COLD_CAP", "");
    set_env("FNX_SUFFIX_CURSOR_HINT", "");
}

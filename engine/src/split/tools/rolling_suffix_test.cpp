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
static void toggle(const char* value) {
#ifdef _WIN32
    _putenv_s("FNX_ROLLING_SUFFIX", value);
#else
    if (*value) setenv("FNX_ROLLING_SUFFIX", value, 1);
    else unsetenv("FNX_ROLLING_SUFFIX");
#endif
}

// Small histories stay within the tables' associativity. Compare selection
// and truncation with a linear scan that knows nothing about either hash.
static void check_reference() {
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
        for (size_t end = 3; end <= history.size(); ++end) {
            Tokens ctx(history.begin(), history.begin() + end);
            const int lk = static_cast<int>(rng() % 16);
            const int d1 = rng() % 2 ? -1 : base + static_cast<int>(rng() % 12);
            size_t best = 0, pos = 0;
            for (size_t p = 3; p < history.size(); ++p) {
                if (history[p] < 0 || (d1 >= 0 && history[p] != d1)) continue;
                size_t n = 0;
                while (n < std::min({end, p, size_t(64)}) && ctx[end-1-n] >= 0 && ctx[end-1-n] == history[p-1-n]) ++n;
                if (n >= 3 && n >= best) {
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
}

int main() {
    check_reference();
    toggle("");
    check(!RollingSuffix::enabled(15), "default toggle");
    toggle("1");
    check(RollingSuffix::enabled(15) && !RollingSuffix::enabled(0), "enabled toggle");
    toggle("0");
    check(!RollingSuffix::enabled(15), "disabled toggle");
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
    // Two keys deliberately fold to the same hash. Repeated insertions
    // evict the 3-gram entry, leaving the earlier exact 6-gram discoverable.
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

    constexpr int samples = 100000;
    volatile int checksum = 0;
    RollingSuffix::Draft draft;
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < samples; ++i) {
        auto n = r.query(ctx, 15, (i & 1) ? -1 : 120, draft);
        checksum += draft[n - 1];
    }
    double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / samples;
    check(checksum == 134 * samples, "timed result");
    std::printf("rolling_suffix_test PASS | %d warm lookups | %.1f ns/lookup\n", samples, ns);
}

#pragma once

#include "env.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fnx {

// Owned by the engine's decode thread. Its input thread only queues commands.
// Every operation (including a complete query) must run on that owner thread.
class RollingSuffix {
public:
    static constexpr size_t capacity = 262144;
    static constexpr size_t lookbehind = 64;
    static constexpr int max_drafts = 15;
    static constexpr int image_token = 1 << 30;

    RollingSuffix() : ring_(capacity), three_(buckets), six_(buckets) {}

    static bool enabled(int lk) { return lk > 0 && env_int("FNX_ROLLING_SUFFIX", 0) != 0; }

    void append_token(int tok) {
        if (tok >= image_token) tok = -1;
        if (tok >= 0) {
            if (valid_ >= 3) index(three_, 3);
            if (valid_ >= 6) index(six_, 6);
        }
        ring_[total_written_++ & (capacity - 1)] = tok;
        valid_ = tok < 0 ? 0 : std::min(6, valid_ + 1);
    }
    void append_boundary() { append_token(-1); }
    void append_tokens(const int* toks, size_t n) {
        for (size_t i = 0; i < n; ++i) append_token(toks[i]);
    }

    // A fresh request or an interleaved lane resumes with a bounded copy of its
    // actual prefix. Never join two unrelated lanes in the physical ring.
    void record(int lane, const std::vector<int>& ctx, size_t prefix, const int* added, size_t n, bool fresh = false) {
        if (fresh || lane != lane_) {
            append_boundary();
            const size_t count = std::min(prefix, lookbehind);
            if (count) append_tokens(ctx.data() + prefix - count, count);
        }
        lane_ = lane;
        append_tokens(added, n);
    }

    using Draft = std::array<int, max_drafts>;
    size_t query(const std::vector<int>& ctx, int lk, int d1, Draft& out) const {
        if (lk <= 0 || ctx.size() < 3) return 0;
        const size_t cap = std::min(ctx.size(), lookbehind);
        const uint64_t oldest = total_written_ > capacity ? total_written_ - capacity : 0;
        size_t best = 0;
        uint64_t newest = 0;
        auto search = [&](const auto& table, size_t k) {
            if (cap < k) return;
            uint32_t h = 0;
            for (size_t i = ctx.size() - k; i < ctx.size(); ++i) {
                if (ctx[i] < 0) return;
                h = mix(h, ctx[i]);
            }
            for (uint64_t pos : table[h & (buckets - 1)]) {
                // pos is the first continuation position; zero is never indexed.
                if (pos < oldest + k || (d1 >= 0 && get(pos) != d1)) continue;
                const size_t limit = static_cast<size_t>(std::min<uint64_t>(cap, pos - oldest));
                size_t len = 0;
                while (len < limit) {
                    int tok = get(pos - len - 1);
                    if (tok < 0 || tok != ctx[ctx.size() - len - 1]) break;
                    ++len;
                }
                if (len >= k && (len > best || (len == best && pos > newest))) {
                    best = len;
                    newest = pos;
                }
            }
        };
        search(six_, 6);
        search(three_, 3);
        size_t n = 0;
        const size_t limit = std::min(best, static_cast<size_t>(std::min(lk, max_drafts)));
        while (n < limit && newest + n < total_written_ && get(newest + n) >= 0) {
            out[n] = get(newest + n);
            ++n;
        }
        return n;
    }
    void query(const std::vector<int>& ctx, int lk, int d1, std::vector<int>& result) const {
        Draft out;
        const size_t n = query(ctx, lk, d1, out);
        result.assign(out.begin(), out.begin() + n);
    }
    std::vector<int> query(const std::vector<int>& ctx, int lk, int d1) const {
        Draft out;
        const size_t n = query(ctx, lk, d1, out);
        return {out.begin(), out.begin() + n};
    }

private:
    static constexpr size_t buckets = 65536;
    std::vector<int32_t> ring_;
    template<size_t ways> using Table = std::vector<std::array<uint64_t, ways>>;
    Table<8> three_;
    Table<6> six_;
    uint64_t total_written_ = 0;
    int valid_ = 0, lane_ = -1;

    int get(uint64_t pos) const { return ring_[pos & (capacity - 1)]; }
    static uint32_t mix(uint32_t h, uint32_t tok) { return (h * 16777619u) ^ (tok ^ (tok >> 16)); }

    template<size_t ways> void index(Table<ways>& table, int k) {
        uint32_t h = 0;
        for (int i = k; i > 0; --i) h = mix(h, get(total_written_ - i));
        auto& bucket = table[h & (buckets - 1)];
        std::move_backward(bucket.begin(), bucket.end() - 1, bucket.end());
        bucket.front() = total_written_;
    }
};

}  // namespace fnx

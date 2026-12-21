// sfnx's stdin (tools/sfnx.cpp): the control lines that act at once and the queue of the rest, with the request numbers
// that tie each flag to the request it is for. Plain C++ (tools/sfnx_input_test.cpp tests it without a GPU)
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <iostream>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace sfnx {

constexpr int MAX_SLOTS = 16;
constexpr size_t BIN_PROMPT_MAX_TOKENS = 4u * 1024u * 1024u;

constexpr bool use_batch_drafts(int rows, int cutoff, int max_rows, bool mtp_synced) {
    return rows > 0 && rows <= cutoff && rows < max_rows && mtp_synced;
}

// O-13.2: Effective DFlash2 max drafts for the configured batch size and MAXT window.
inline int compute_df2_max_drafts(int K, int batch, int max_t, int k_drafts) {
    const int per_batch = batch > 1 ? std::max(1, (max_t - batch) / batch + 1) : k_drafts;
    return std::max(1, std::min({K, k_drafts, per_batch}));
}

// O-14.2 / F-10: Adaptive concurrent prefill chunking policy (FNX_CONC_ADAPT, default on for sm_75 TP2 Flash-Next arena spills).
// Spilled / low-residency models raise pass rows to pf_rows (4096/8192) to avoid cold-expert thrashing;
// resident models keep base_pass_rows unless resident_adapt is explicitly enabled (e.g., explicit FNX_CONC_ADAPT=1),
// in which case they tier by incoming prompt length (512 / 1024 / 2048).
// A pass includes all its overlapped chunks. Exclude interleaved decode time.
struct PassBudget {
    double ms_per_row = 0;
    void observe(int rows, double ms) {
        if (rows < 512 || !(ms > 0)) return;
        const double sample = ms / rows;
        ms_per_row = ms_per_row > 0 ? (ms_per_row + sample) / 2 : sample;
    }
    int pick(int remaining, int cap, int budget_ms) const {
        int rows = 512;
        const int limit = std::min(remaining, cap > 0 ? cap : 4096);
        while (rows < 4096 && 2 * rows <= limit &&
               (ms_per_row > 0 ? 2 * rows * ms_per_row <= budget_ms : rows < 2048))
            rows *= 2;
        return rows;
    }
};

inline int adaptive_conc_pass_rows(int prompt_len, bool spilled, int pf_rows, int base_pass_rows,
                                   bool adapt_on, bool explicit_override, bool resident_adapt = true) {
    if (explicit_override || !adapt_on) return base_pass_rows;
    const int target_pf = pf_rows > 0 ? pf_rows : 4096;
    if (spilled) return std::max(base_pass_rows, target_pf);
    if (!resident_adapt) return base_pass_rows;
    int tier = 512;
    if (prompt_len > 8192) tier = 2048;
    else if (prompt_len > 2048) tier = 1024;
    if (pf_rows >= 512) tier = std::min(tier, pf_rows);
    return tier;
}

// Only the measured v0.2.0 four-slot, spec-4, lookup-free MTP configuration may opt out by default.
constexpr bool auto_skip_mtp(bool mixed_q4, int batch, int spec, int lookup, bool explicit_vocab) {
    return mixed_q4 && batch == 4 && spec == 4 && lookup == 0 && !explicit_vocab;
}

// F-11 / V3-10: Tiered residency-aware concurrent draft slot limit (FNX_RESIDENCY_DRAFT_GATE).
// - residency < min_residency (0.55): tightens to min(base_max, low_res_slots) (default 1)
// - min_residency <= residency < mid_residency (0.82): drops to 0 when active_slots >= mid_cutoff_slots (6), else min(base_max, 4)
// - residency >= mid_residency (0.82): preserves base_max (Qwen4 / Q2_0 unchanged)
inline int residency_draft_max_slots(int base_max, double residency, bool gate_on,
                                     double min_residency = 0.55, int low_res_slots = 1,
                                     int active_slots = 0, double mid_residency = 0.82, int mid_cutoff_slots = 6) {
    if (!gate_on || base_max <= 0) return base_max;
    if (residency < min_residency) return std::min(base_max, std::max(0, low_res_slots));
    if (residency < mid_residency) return active_slots >= mid_cutoff_slots ? 0 : std::min(base_max, 4);
    return base_max;
}

// O-14.3: Binary prompt framing marker "@bin:<count>" (followed immediately by count * 4 little-endian int32 bytes).
inline bool parse_bin_marker(const std::string& word, size_t& count) {
    if (word.size() <= 5 || word.compare(0, 5, "@bin:") != 0) return false;
    size_t v = 0;
    for (size_t i = 5; i < word.size(); ++i) {
        const char c = word[i];
        if (c < '0' || c > '9') return false;
        const size_t d = (size_t) (c - '0');
        if (v > (BIN_PROMPT_MAX_TOKENS - d) / 10u) return false;
        v = v * 10u + d;
    }
    if (v == 0 || v > BIN_PROMPT_MAX_TOKENS) return false;
    count = v;
    return true;
}

inline bool extract_bin_suffix(const std::string& line, size_t& count) {
    size_t end = line.size();
    while (end > 0 && (line[end - 1] == ' ' || line[end - 1] == '\t')) --end;
    if (end == 0) return false;
    size_t pos = line.find_last_of(" \t", end - 1);
    const size_t start = pos == std::string::npos ? 0 : pos + 1;
    return parse_bin_marker(line.substr(start, end - start), count);
}

// stdin: STOP, BSTOP <slot> and BYIELD <slot> act the moment they arrive; every other line is queued with its number
// (request lines are counted in arrival order). A flag holds the number of the latest request it is for, so nothing ever
// clears it and one sent before a request's line never acts on that request, while one sent after does however long
// the request waits in the queue: STOP is for the latest request line in and no other (the front end sends a request's
// line and its STOP under one control lock, so the latest line is the request it means; an older one still queued is
// another client's), BSTOP <slot> and BYIELD <slot> for that slot's latest BGEN / BGENI, and BYIELD also for the latest
// GEN / GENI (a solo read gives way, its part read waiting in the slot named).
// Long prompts may carry an "@bin:<count>" marker at the end of the line followed immediately by count little-endian int32
// token ids on the same binary stream (read atomically here before the next control line).
struct Input {
    struct Item {
        std::string line;
        long seq = 0;
        std::vector<int> bin_ids;
    };
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Item> lines;
    bool eof = false;
    long seq = 0;       // request lines queued (under mu)
    long running = 0;   // the request the engine is on (begin / end; under mu), 0: none
    // the reader's own: the numbers of the latest GEN / GENI and of each slot's latest BGEN / BGENI
    long solo_seq = 0, slot_seq[MAX_SLOTS] = {};
    std::atomic<long> stop_upto{0}, solo_yield_upto{0}, bstop_upto[MAX_SLOTS], yield_upto[MAX_SLOTS];
    std::atomic<int> solo_yield_slot{-1};
    // STOP for the running request, as Session::generate takes it: set by begin() and by a STOP while it runs
    std::atomic<bool> stop_now{false};
    Input() {
        for (int i = 0; i < MAX_SLOTS; ++i) {
            bstop_upto[i] = 0;
            yield_upto[i] = 0;
        }
    }
    void run(std::istream& is = std::cin) {
        std::string line;
        while (std::getline(is, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "STOP") {
                std::lock_guard<std::mutex> lk(mu);
                stop_upto = seq;
                if (running > 0 && running == seq) stop_now = true;
                continue;
            }
            int slot = -1;
            if (std::sscanf(line.c_str(), "BSTOP %d", &slot) == 1) {
                if (slot >= 0 && slot < MAX_SLOTS) bstop_upto[slot] = slot_seq[slot];
                else std::fprintf(stderr, "sfnx: '%s': no slot %d (0..%d): nothing stopped\n", line.c_str(), slot, MAX_SLOTS - 1);
                continue;
            }
            if (std::sscanf(line.c_str(), "BYIELD %d", &slot) == 1) {
                if (slot >= 0 && slot < MAX_SLOTS) {
                    yield_upto[slot] = slot_seq[slot];
                    solo_yield_slot = slot;   // before the number: whoever sees the number sees this slot or a later one
                    solo_yield_upto = solo_seq;
                } else {
                    std::fprintf(stderr, "sfnx: '%s': no slot %d (0..%d): nothing yields\n", line.c_str(), slot, MAX_SLOTS - 1);
                }
                continue;
            }
            const std::string cmd = line.substr(0, line.find(' '));
            const bool request = cmd == "GEN" || cmd == "GENI" || cmd == "BGEN" || cmd == "BGENI";
            const bool bin_cmd = request || cmd == "BCO";
            std::vector<int> bin_ids;
            size_t bin_count = 0;
            if (bin_cmd && extract_bin_suffix(line, bin_count)) {
                const size_t nbytes = bin_count * 4u;
                std::vector<uint8_t> raw(nbytes);
                is.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
                if ((size_t) is.gcount() != nbytes) {
                    std::fprintf(stderr, "sfnx: truncated binary prompt (%zu of %zu bytes)\n", (size_t) is.gcount(), nbytes);
                    break;
                }
                bin_ids.resize(bin_count);
                for (size_t idx = 0; idx < bin_count; ++idx) {
                    const uint32_t u = (uint32_t) raw[idx * 4u] |
                                       ((uint32_t) raw[idx * 4u + 1u] << 8) |
                                       ((uint32_t) raw[idx * 4u + 2u] << 16) |
                                       ((uint32_t) raw[idx * 4u + 3u] << 24);
                    bin_ids[idx] = (int) (int32_t) u;
                }
            }
            const bool has_slot = request && cmd[0] == 'B' && std::sscanf(line.c_str() + cmd.size(), " %d", &slot) == 1;
            if (has_slot && (slot < 0 || slot >= MAX_SLOTS)) {
                std::fprintf(stderr, "sfnx: '%s': no slot %d (0..%d)\n", cmd.c_str(), slot, MAX_SLOTS - 1);
                continue;
            }
            std::lock_guard<std::mutex> lk(mu);
            long n = 0;
            if (request) {
                n = ++seq;
                if (cmd == "GEN" || cmd == "GENI") solo_seq = n;
                else if (has_slot)
                    slot_seq[slot] = n;
            }
            lines.push_back(Item{std::move(line), n, std::move(bin_ids)});
            cv.notify_one();
        }
        std::lock_guard<std::mutex> lk(mu);
        eof = true;
        cv.notify_one();
    }
    // the next queued line, its optional binary prompt tokens, and its request number (0: not a request)
    bool next(std::string& line, std::vector<int>& bin_ids, long& n, bool wait,
              std::chrono::milliseconds most = std::chrono::milliseconds::max()) {
        std::unique_lock<std::mutex> lk(mu);
        if (wait && most == std::chrono::milliseconds::max()) cv.wait(lk, [&] { return !lines.empty() || eof; });
        else if (wait) cv.wait_for(lk, most, [&] { return !lines.empty() || eof; });
        if (lines.empty()) return false;
        line = std::move(lines.front().line);
        bin_ids = std::move(lines.front().bin_ids);
        n = lines.front().seq;
        lines.pop_front();
        return true;
    }
    bool next(std::string& line, long& n, bool wait, std::chrono::milliseconds most = std::chrono::milliseconds::max()) {
        std::vector<int> ignored;
        return next(line, ignored, n, wait, most);
    }
    bool closed() {
        std::lock_guard<std::mutex> lk(mu);
        return eof && lines.empty();
    }
    // the engine starts on request n / is done with it (stop_now follows STOP for it in between)
    void begin(long n) {
        std::lock_guard<std::mutex> lk(mu);
        running = n;
        stop_now = stop_upto == n;
    }
    void end() {
        std::lock_guard<std::mutex> lk(mu);
        running = 0;
        stop_now = false;
    }
    bool bstopped(int slot, long n) const { return bstop_upto[slot] >= n; }
    bool yielded(int slot, long n) const { return yield_upto[slot] >= n; }
    // the slot a BYIELD named for solo request n, -1: none came for it
    int solo_yield(long n) const { return solo_yield_upto >= n ? solo_yield_slot.load() : -1; }
};

// begin() for a request, end() however its handling returns
struct Running {
    Input& in;
    Running(Input& i, long n) : in(i) { in.begin(n); }
    ~Running() { in.end(); }
};

}  // namespace sfnx

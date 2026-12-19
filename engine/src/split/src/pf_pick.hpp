// The prompt path's rows and chunks a pass on NVIDIA (Engine::Engine): the largest of 8192 x 4, 8192 x 2, 4096 x 4,
// 4096 x 2 whose buffers fit in the smallest card's free VRAM beside the K/V pool and the rest. Plain C++ (no CUDA), so
// tools/pf_pick_test.cpp checks it on the CPU.
//
// #5496 / PR #5667: with FNX_ARENA the largest expert pool's slots are allocated AFTER this pick (Engine::arena_fill), so
// cudaMemGetInfo still counts them as free; on cards where they are GiBs the pick took 8192 x 4 and the arena then moved
// experts to RAM to make room (3x RTX 3090: a pool fell under the window's 320 slots and the engine did not start). The
// pick now sees each card's free VRAM less those slots. Without the arena (FNX_ARENA=0, which the launcher sets) the
// card has no arena pool (arena_pool -1) and nothing is taken off.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace fnx {

struct PfPick {
    int rows, pass;
    size_t mib;   // the prompt path's buffers on a card, measured (FNX_PF_TIMING "prefill buffers on card")
};

// largest first
inline constexpr PfPick kPfPicks[] = {{8192, 4, 4148}, {8192, 2, 3028}, {4096, 4, 1673}, {4096, 2, 1112}};

// the largest pick whose buffers fit beside `margin` in `free_min` bytes; the smallest when none does
inline PfPick pf_pick(size_t free_min, size_t margin) {
    for (const PfPick& p : kPfPicks)
        if ((p.mib << 20) + margin <= free_min) return p;
    return kPfPicks[sizeof kPfPicks / sizeof kPfPicks[0] - 1];
}

// Qwen4 TP2 Q8_0, sm_75, 512K, baseline NVLink with both DMA shadows enabled.
// FNX_PF_TIMING measurements rounded UP by one MiB. These are conservative at
// lower contexts.
inline constexpr PfPick kQ4PfPicks[] = {
    {4096,4,1750}, {4096,2,1302}, {2048,4,747}, {2048,2,523},
    {1024,4,390}, {1024,2,278}, {512,4,212}, {512,2,155}, {256,4,122}, {256,2,94}
};
inline PfPick pf_pick_q4(size_t free_min, size_t margin, size_t saved_bytes_per_row) {
    PfPick last=kQ4PfPicks[sizeof kQ4PfPicks / sizeof kQ4PfPicks[0]-1];
    for (PfPick p:kQ4PfPicks) {
        const size_t original=p.mib<<20, saved=saved_bytes_per_row*(size_t)p.rows;
        const size_t bytes=original>saved ? original-saved : 0;
        p.mib=(bytes+((1ull<<20)-1))>>20;
        last=p;
        if (margin<=free_min && bytes<=free_min-margin) return p;
    }
    return last;
}

// Allow cold expert eviction on Qwen4 only to reach a single 4096-token pass (2048 x 2 or 1024 x 4).
inline PfPick pf_pick_q4_arena(size_t free_min, size_t evict_budget, size_t saved_bytes_per_row = 0) {
    const PfPick base = pf_pick_q4(free_min, 0, saved_bytes_per_row);
    if (base.rows * base.pass >= 4096 || evict_budget == 0) return base;
    for (PfPick p : kQ4PfPicks) {
        if (p.rows * p.pass != 4096) continue;
        const size_t original = p.mib << 20, saved = saved_bytes_per_row * (size_t) p.rows;
        const size_t bytes = original > saved ? original - saved : 0;
        p.mib = (bytes + ((1ull << 20) - 1)) >> 20;
        if (bytes <= evict_budget) return p;
    }
    return base;
}

// Flash-Next Q2_0 TP2, sm_75 NVLink, int8 KV, 64K, Arena and MTP.
// Round each FNX_PF_TIMING reading up by one MiB. The raw-key ring and
// the two expert transfer stages are budgeted separately by Engine.
inline constexpr PfPick kFnxPfSingle4k = {4096, 1, 1034};
inline constexpr PfPick kFnxPfPick16k = {2048, 8, 1994};
inline constexpr PfPick kFnxPfPicks[] = {
    {4096, 4, 1874}, {4096, 2, 1314}, kFnxPfSingle4k, {2048, 4, 874}, {2048, 2, 594},
    {1024, 4, 454},  {1024, 2, 313},  {512, 4, 243},   {512, 2, 173},
};

inline PfPick pf_pick_fnx(size_t free_min, size_t margin, bool single_4k = true) {
    if (margin <= free_min) {
        for (const PfPick& p : kFnxPfPicks) {
            if (!single_4k && p.pass == 1) continue;
            if ((p.mib << 20) <= free_min - margin) return p;
        }
    }
    return kFnxPfPicks[sizeof kFnxPfPicks / sizeof kFnxPfPicks[0] - 1];
}

// Allow cold expert eviction to reach a 4096-token pass, or 8192 / 16384 rows/pass on heavy-overflow pools (>= 8 GiB evictable).
inline PfPick pf_pick_fnx_arena(size_t budget, size_t evict_budget, int target_rows = 4096, bool single_4k = true) {
    const PfPick base = pf_pick_fnx(budget, 0, single_4k);
    if (evict_budget == 0) return base;
    constexpr size_t kHeavyOverflowBytes = 8ull << 30;
    if (evict_budget >= kHeavyOverflowBytes) {
        if (target_rows >= 16384) {
            if (base.rows * base.pass >= 16384) return base;
            if ((kFnxPfPick16k.mib << 20) <= evict_budget) return kFnxPfPick16k;
        }
        if (target_rows >= 8192) {
            if (base.rows * base.pass >= 8192 || (target_rows == 8192 && base.rows >= 4096)) return base;
            for (const PfPick& p : kFnxPfPicks)
                if (p.rows == 2048 && p.pass == 4 && (p.mib << 20) <= evict_budget) return p;
        }
    }
    if (base.rows * base.pass >= 4096) return base;
    for (const PfPick& p : kFnxPfPicks)
        if (p.pass >= 2 && p.rows * p.pass == 4096 && (p.mib << 20) <= evict_budget) return p;
    return base;
}

// A Q2 single-pass load can free slots before the first upload. Keep the
// working set and the complete KV allowance even for this explicit opt-in.
inline PfPick pf_q2_single_floor(PfPick pick, size_t full_evict_budget) {
    return pick.rows < 4096 && (kFnxPfSingle4k.mib << 20) <= full_evict_budget ? kFnxPfSingle4k : pick;
}

// Dynamic host expert budget (GiB across all cards) for Q2_0 so pf_c_ = 4096 + KV + reserve fit while maximizing VRAM residency.
inline double pf_q2_dynamic_ram_gib(size_t free_per_card, size_t expert_per_card, size_t non_expert_need_per_card, int ncard) {
    if (ncard <= 0 || expert_per_card == 0) return 0.0;
    const size_t avail_for_experts = free_per_card > non_expert_need_per_card ? free_per_card - non_expert_need_per_card : 0;
    if (avail_for_experts >= expert_per_card) return 0.0;
    const size_t spill_per_card = expert_per_card - avail_for_experts;
    return (double) spill_per_card * (double) ncard / (double) (1ull << 30);
}

// the bytes the arena's pool will still take on a card: 0 without the arena or without an arena pool
template <class EC>
size_t pf_arena_unallocated(const EC& ec, bool arena) {
    constexpr int pools = (int) (sizeof ec.n / sizeof ec.n[0]);
    if (!arena || ec.arena_pool < 0 || ec.arena_pool >= pools || ec.n[ec.arena_pool] <= 0) return 0;
    return ec.slot_bytes[ec.arena_pool] * (size_t) ec.n[ec.arena_pool];
}

// a card's free VRAM as the pick sees it: what is free now less what the arena will take (0 when it takes more)
inline size_t pf_free_after_arena(size_t free_now, size_t arena_bytes) { return free_now > arena_bytes ? free_now - arena_bytes : 0; }

// Tightened default FNX_ARENA_RESERVE_MIB when unset: sm_75 22 GB keeps 512 MiB on Qwen4,
// 320 MiB on single-lane Flash-Next, and 384 MiB on multi-lane Flash-Next; other cards keep 512 MiB.
inline long long pf_default_arena_reserve_mib(int arch, size_t min_total_bytes, bool is_q4, int lanes) {
    const size_t tot_mib = min_total_bytes >> 20;
    if (arch == 75 && tot_mib >= 20480 && tot_mib <= 23552 && !is_q4)
        return lanes <= 1 ? 320 : 384;
    return 512;
}

struct PfCopySlice {
    const char* src;
    char* dst;
    size_t n;
};

// Coalesce adjacent H2D stage copies while capping each slice at max_slice_bytes (0 = unlimited).
template <class CopyVec>
inline void pf_add_sliced_copy(CopyVec& cp, const char* src, char* dst, size_t n, size_t max_slice_bytes) {
    if (n == 0) return;
    if (max_slice_bytes == 0) {
        if (!cp.empty() && cp.back().src + cp.back().n == src && cp.back().dst + cp.back().n == dst)
            cp.back().n += n;
        else
            cp.push_back({src, dst, n});
        return;
    }
    if (!cp.empty() && cp.back().src + cp.back().n == src && cp.back().dst + cp.back().n == dst &&
        cp.back().n < max_slice_bytes) {
        const size_t take = std::min(n, max_slice_bytes - cp.back().n);
        cp.back().n += take;
        src += take;
        dst += take;
        n -= take;
    }
    while (n > 0) {
        const size_t chunk = std::min(n, max_slice_bytes);
        cp.push_back({src, dst, chunk});
        src += chunk;
        dst += chunk;
        n -= chunk;
    }
}

// Byte-balanced midpoint for splitting stage_in copies into two staggered halves [0, mid) and [mid, size).
template <class CopyVec>
inline size_t pf_split_copies_half(const CopyVec& cp) {
    if (cp.size() <= 1) return cp.size();
    size_t total = 0;
    for (const auto& c : cp) total += c.n;
    const size_t half = total / 2;
    size_t acc = 0;
    for (size_t i = 0; i < cp.size(); ++i) {
        acc += cp[i].n;
        if (acc >= half) return std::min(i + 1, cp.size() - 1);
    }
    return cp.size() / 2;
}

struct PfStageBorrowPlan {
    int from = 0;
    int to = 0;
    size_t stage_bytes = 0;
    size_t max_cold_bytes = 0;
};

// Fixed-point contiguous cold-slot borrow plan from ec.pool[arena_pool] starting right above K/V's lent slots [0, kv_lent_slots).
// When auto_hi_cap_bytes > stage_cap_bytes (FNX_PF_STAGE_MIB=auto), widen the single-stage cap to auto_hi_cap_bytes (1024 MiB)
// if avail_bytes >= 4 * max_layer_cold_bytes so at least half of the remaining arena slots stay resident after borrowing two stages.
inline PfStageBorrowPlan pf_plan_stage_borrow(int n_layers, int n_exp, const int* slot_of, const int* pool_of,
                                              const size_t* layer_expert_bytes, int arena_pool, int arena_s0,
                                              int arena_n, size_t arena_slot_bytes, int kv_lent_slots,
                                              size_t stage_cap_bytes, size_t auto_hi_cap_bytes = 0) {
    PfStageBorrowPlan empty{kv_lent_slots, kv_lent_slots, 0, 0};
    if (n_layers <= 0 || n_exp <= 0 || !slot_of || !pool_of || !layer_expert_bytes || arena_pool < 0 ||
        arena_slot_bytes == 0 || stage_cap_bytes == 0 || kv_lent_slots < 0 || kv_lent_slots >= arena_n)
        return empty;
    auto cold_max_at = [&](int cand_to) -> size_t {
        size_t most = 0;
        for (int l = 0; l < n_layers; ++l) {
            const bool in_arena = pool_of[l] == arena_pool;
            size_t n_cold = 0;
            for (int e = 0; e < n_exp; ++e) {
                const int s = slot_of[(size_t) l * (size_t) n_exp + (size_t) e];
                if (s < 0 || (in_arena && s >= arena_s0 + kv_lent_slots && s < arena_s0 + cand_to)) ++n_cold;
            }
            most = std::max(most, n_cold * layer_expert_bytes[l]);
        }
        return most;
    };
    const size_t init_cold = cold_max_at(kv_lent_slots);
    if (init_cold == 0) return empty;
    const size_t avail_slots = (size_t) (arena_n - kv_lent_slots);
    const size_t avail_bytes = avail_slots > SIZE_MAX / arena_slot_bytes ? SIZE_MAX : avail_slots * arena_slot_bytes;
    auto solve_for_cap = [&](size_t cap_bytes) -> PfStageBorrowPlan {
        PfStageBorrowPlan plan{kv_lent_slots, kv_lent_slots, 0, 0};
        size_t max_cold = init_cold;
        int to = kv_lent_slots;
        for (int iter = 0; iter < 16; ++iter) {
            const size_t want_one = (std::min(max_cold, cap_bytes) + 255) & ~(size_t) 255;
            const size_t want_two = want_one * 2;
            const size_t need_slots = (want_two + arena_slot_bytes - 1) / arena_slot_bytes;
            const int next_to = kv_lent_slots + (int) std::min(need_slots, avail_slots);
            const size_t next_cold = cold_max_at(next_to);
            if (next_to <= to) {
                max_cold = next_cold;
                break;
            }
            to = next_to;
            max_cold = next_cold;
        }
        const size_t borrowed_bytes = (size_t) (to - kv_lent_slots) * arena_slot_bytes;
        const size_t half_aligned = (borrowed_bytes / 2) & ~(size_t) 255;
        const size_t want_aligned = (std::min(max_cold, cap_bytes) + 255) & ~(size_t) 255;
        plan.to = to;
        plan.stage_bytes = std::min(want_aligned, half_aligned);
        plan.max_cold_bytes = max_cold;
        if (plan.stage_bytes == 0) plan.to = kv_lent_slots;
        return plan;
    };
    if (auto_hi_cap_bytes > stage_cap_bytes) {
        const PfStageBorrowPlan hi = solve_for_cap(auto_hi_cap_bytes);
        if (hi.stage_bytes > 0 && hi.max_cold_bytes <= avail_bytes / 4 &&
            (size_t) (arena_n - hi.to) * 2 >= avail_slots)
            return hi;
    }
    return solve_for_cap(stage_cap_bytes);
}

// Clear slot_of entries falling in global slot range [s_begin, s_end) so borrowed slots are treated as RAM-resident.
inline void pf_invalidate_borrowed_slots(int* slot_of, int total_experts, int s_begin, int s_end) {
    if (!slot_of || s_end <= s_begin) return;
    for (int i = 0; i < total_experts; ++i)
        if (slot_of[i] >= s_begin && slot_of[i] < s_end) slot_of[i] = -1;
}

// Host-side mirror of ExpertCache contiguous cold-slot borrow [from, to) and return [from, to) -> from.
template <class EC>
inline void pf_borrow_slots_host(EC& ec, int from, int to) {
    if (ec.arena_pool < 0 || to <= from) return;
    const int p = ec.arena_pool, s0 = ec.s0[p];
    for (int i = from; i < to; ++i) {
        const int s = s0 + i;
        if (const int o = ec.owner[s]; o >= 0) {
            ec.slot_of[o] = -1;
            ec.ep_gu[o] = ec.host_gu[o];
            ec.ep_dn[o] = ec.host_dn[o];
        }
        ec.owner[s] = -1;
        ec.ref[s] = 3;
    }
    ec.lent[p] = to;
    if (ec.hand[p] < s0 + to) ec.hand[p] = s0 + to;
}

template <class EC>
inline void pf_return_slots_host(EC& ec, int from, int to) {
    if (ec.arena_pool < 0 || to <= from) return;
    const int p = ec.arena_pool, s0 = ec.s0[p];
    for (int i = from; i < to; ++i) {
        const int s = s0 + i;
        if (const int o = ec.owner[s]; o >= 0) {
            ec.slot_of[o] = -1;
            ec.ep_gu[o] = ec.host_gu[o];
            ec.ep_dn[o] = ec.host_dn[o];
        }
        ec.owner[s] = -1;
        ec.ref[s] = 0;
    }
    ec.lent[p] = from;
    ec.hand[p] = s0 + from;
}

// ---------------------------------------------------------------------------
// V3-01: snap_block trimming & Q2_0 full-residency prompt budget helpers
// ---------------------------------------------------------------------------

inline size_t pf_align256(size_t b) { return (b + 255) & ~(size_t) 255; }

inline void pf_tokenize_cmdline(const char* cl, std::vector<std::string>& out) {
    if (!cl) return;
    std::string cur;
    bool in_quotes = false, have = false;
    for (const char* p = cl; *p; ++p) {
        const char ch = *p;
        if (ch == '"') {
            in_quotes = !in_quotes;
            have = true;
        } else if (!in_quotes && (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n')) {
            if (have) {
                out.push_back(std::move(cur));
                cur.clear();
                have = false;
            }
        } else {
            cur.push_back(ch);
            have = true;
        }
    }
    if (have) out.push_back(std::move(cur));
}

struct PfCliSnapHints {
    int lanes = 1;
    int spec = -1;       // -1 when unset on CLI
    int lookup = -1;     // -1 when unset on CLI
    bool has_mtp = false;
    bool is_df2 = false;
    bool serve_mode = false;
};

inline PfCliSnapHints pf_parse_cli_snap_hints(const std::vector<std::string>& args, const char* env_draft) {
    PfCliSnapHints h;
    if (env_draft && std::string(env_draft) == "dflash2") h.is_df2 = true;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--serve") {
            h.serve_mode = true;
        } else if (a == "--batch" && i + 1 < args.size()) {
            h.lanes = std::max(1, std::atoi(args[++i].c_str()));
        } else if (a == "--spec" && i + 1 < args.size()) {
            h.spec = std::max(0, std::atoi(args[++i].c_str()));
        } else if (a == "--lookup" && i + 1 < args.size()) {
            h.lookup = std::max(0, std::atoi(args[++i].c_str()));
        } else if (a == "--mtp" && i + 1 < args.size()) {
            h.has_mtp = !args[++i].empty();
        } else if (a == "--draft" && i + 1 < args.size()) {
            h.is_df2 = (args[++i] == "dflash2");
        }
    }
    return h;
}

// Maximum speculative rollback snapshot rows needed by commit()/commit_rows().
// - Non-serve drivers without --spec (e.g. fnx_run) keep MAXT - 1 for arbitrary verify tests.
// - --spec 0 disables both draft chains and n-gram lookup speculation in Session/Server -> 0 rollback rows.
// - Multi-lane speculative decode (lanes > 1 with spec > 0) keeps MAXT - 1.
// - Single-lane MTP/DF2 with --lookup 0 (benchmark & service standard) bounds at max(spec, df2?7:0, 8) = 8 rows
//   (saves 7 * 54 = 378 MiB/card on Flash-Next TP2); larger --lookup widens automatically up to MAXT - 1.
inline int pf_max_rollback_rows(int lanes, int cli_spec, int cli_lookup, bool is_df2, bool serve_mode, int maxt = 16) {
    const int full = std::max(0, maxt - 1);
    if (!serve_mode && cli_spec < 0) return full;
    const int eff_spec = cli_spec < 0 ? 6 : cli_spec;
    if (eff_spec <= 0) return 0;
    if (lanes > 1) return full;
    const int draft_cap = std::max(eff_spec, is_df2 ? 7 : 0);
    const int eff_lookup = cli_lookup < 0 ? 15 : cli_lookup;
    if (std::max(draft_cap, eff_lookup) >= full) return full;
    return std::clamp(std::max({draft_cap + 1, eff_lookup > 0 ? eff_lookup + 1 : 0, 8}), 0, full);
}

struct PfBorrowGeom {
    int pf_c = 2048;
    int ncard = 2, maxt = 16;
    int n = 2560, hc = 4, d = 10240, topk = 10;
    int nqh = 24, nkvh = 2, hd = 256, hs = 128;
    int ffs = 320, nq = 12, nv = 24, conv_ch = 5120;
    int max_ctx = 65536, qsa_rows = 640, qsa_maxsel = 2048, attn_rows = 16, qsa_pf_rows = 256;
    size_t attn_blk_floats = 0, gdn_work_floats = 0;
};

// Exact mirror of prefill_alloc()'s Arena big (snap_block) borrow footprint: phase + up32 + xf + bo_a + widx.
inline size_t pf_prefill_borrow_bytes(const PfBorrowGeom& g, size_t cap_bytes = SIZE_MAX) {
    if (g.pf_c <= 0) return 0;
    const size_t C = (size_t) g.pf_c;
    const size_t rs_qkvz = (size_t) (g.conv_ch + g.nv * g.hs);
    const size_t att_blk = g.attn_blk_floats ? g.attn_blk_floats
                                             : C * (size_t) g.nq * (size_t) (g.hd + 2);
    auto add = [](size_t& off, size_t bytes) { off = pf_align256(off) + bytes; };

    size_t ffn = 0;
    add(ffn, C * (size_t) g.topk * 2 * (size_t) g.ffs * sizeof(float));
    add(ffn, (C * (size_t) g.topk + C) * (size_t) g.n * sizeof(float));
    add(ffn, C * 2 * (size_t) g.ffs * sizeof(float));
    add(ffn, C * (size_t) g.ffs * sizeof(uint16_t));
    add(ffn, C * (size_t) g.topk * (size_t) g.ffs * sizeof(uint16_t));

    size_t attn = 0;
    add(attn, C * (size_t) g.nqh * 2 * (size_t) g.hd * sizeof(float));
    add(attn, C * (size_t) g.nkvh * (size_t) g.hd * sizeof(float));
    add(attn, C * (size_t) g.nkvh * (size_t) g.hd * sizeof(float));
    add(attn, C * (size_t) g.nq * (size_t) g.hd * sizeof(float));
    add(attn, C * (size_t) g.qsa_rows * sizeof(float));
    add(attn, C * 512 * sizeof(float));
    add(attn, C * (size_t) g.qsa_maxsel * sizeof(int));
    add(attn, C * sizeof(int));
    add(attn, (size_t) std::max(g.attn_rows, g.qsa_pf_rows) * (size_t) std::max(1, g.max_ctx / 4) * sizeof(float));
    add(attn, (size_t) g.ncard * att_blk * sizeof(float));

    size_t rec = 0;
    add(rec, C * rs_qkvz * sizeof(float));
    add(rec, C * 2 * (size_t) g.nv * sizeof(float));
    add(rec, C * (size_t) g.nv * (size_t) g.hs * sizeof(float));
    add(rec, C * (size_t) g.conv_ch * sizeof(float));
    add(rec, C * (size_t) g.nv * 4 * sizeof(float));
    add(rec, g.gdn_work_floats * sizeof(float));

    size_t ple = 0;
    add(ple, C * (size_t) g.d * sizeof(float));
    add(ple, C * (size_t) g.n * sizeof(float));
    add(ple, 2 * (size_t) g.maxt * (size_t) g.d * sizeof(float));

    const size_t phase = std::max({ffn, attn, rec, ple});
    size_t used = 0;
    if (phase <= cap_bytes) used = phase;
    const size_t tail_floats[4] = {
        std::max<size_t>(C * (size_t) g.d, C * (size_t) g.nqh * 2 * (size_t) g.hd / 2 + 16),
        C * (size_t) g.d,
        C * (size_t) g.n,
        (size_t) g.qsa_rows * (size_t) g.n,
    };
    for (size_t nf : tail_floats) {
        const size_t nb = nf * sizeof(float);
        const size_t cand = pf_align256(used);
        if (cand <= cap_bytes && nb <= cap_bytes - cand) used = cand + nb;
    }
    return used;
}

inline PfBorrowGeom pf_default_borrow_geom(int pf_c, bool is_q4, int ncard, int max_ctx) {
    PfBorrowGeom g;
    g.pf_c = pf_c;
    g.ncard = std::max(1, ncard);
    g.max_ctx = std::max(4096, max_ctx);
    if (is_q4) {
        g.n = 2048; g.hc = 4; g.d = 8192; g.topk = 8;
        g.nqh = 16; g.nkvh = 2; g.hd = 256; g.hs = 128;
        const int ff_blocks = (512 / 32 + g.ncard - 1) / g.ncard;
        g.ffs = ff_blocks * 32;
        g.nq = (16 + g.ncard - 1) / g.ncard;
        const int nk = (16 + g.ncard - 1) / g.ncard;
        g.nv = 2 * nk;
        g.conv_ch = (2 * nk + g.nv) * 128;
    } else {
        g.n = 2560; g.hc = 4; g.d = 10240; g.topk = 10;
        g.nqh = 24; g.nkvh = 2; g.hd = 256; g.hs = 128;
        const int ff_blocks = (640 / 32 + g.ncard - 1) / g.ncard;
        g.ffs = ff_blocks * 32;
        g.nq = (24 + g.ncard - 1) / g.ncard;
        const int nk = (16 + g.ncard - 1) / g.ncard;
        g.nv = 3 * nk;
        g.conv_ch = (2 * nk + g.nv) * 128;
    }
    return g;
}

// Compute trimmed snap_block bytes = min(full_snap_bytes, max(prefill_phase_borrow_bytes, max_rollback_rows_bytes)),
// keeping at least 2 state rows when pointer rollback is enabled so warm_graphs() row-0 commit(1) and scratch writes
// stay disjoint.
inline size_t pf_snap_trim_bytes(size_t full_snap_bytes, size_t row_bytes, size_t prefill_borrow_bytes,
                                 int max_rollback_rows, bool trim_on, bool rotate_on) {
    if (!trim_on || !rotate_on || full_snap_bytes == 0 || row_bytes == 0) return full_snap_bytes;
    const size_t rb = (size_t) std::max(0, max_rollback_rows) * row_bytes;
    const size_t min_safe = std::min(full_snap_bytes, 2 * row_bytes);
    const size_t want = std::max({prefill_borrow_bytes, rb, min_safe});
    return std::min(full_snap_bytes, pf_align256(want));
}

// Converge resident Engine::Pf pick to at most max_rows x max_pass (default 2048 x 2 = 594 MiB on Flash-Next)
// so remaining VRAM goes 100% into resident expert slots and own K/V pages.
inline PfPick pf_cap_fnx_resident_pick(PfPick pick, int max_rows = 2048, int max_pass = 2, bool single_4k = false) {
    if (single_4k && max_rows >= 4096) return pick;
    const int max_total_rows = max_rows * max_pass;
    if (pick.rows <= max_rows && pick.rows * pick.pass <= max_total_rows) return pick;
    for (const PfPick& p : kFnxPfPicks) {
        if (!single_4k && p.pass == 1) continue;
        if (p.rows <= max_rows && p.rows * p.pass <= max_total_rows && p.mib <= pick.mib) return p;
    }
    return pick;
}

// ---------------------------------------------------------------------------
// V3-02: Micro stage-borrow guard, own-KV page guard, coldest-slot selection & prompt-hot refill
// ---------------------------------------------------------------------------

inline bool pf_skip_micro_stage_borrow(bool guard_on, bool arena_full, int total_cold, size_t max_layer_cold_bytes, int rows) {
    if (!guard_on || !arena_full) return false;
    return total_cold <= 256 || max_layer_cold_bytes <= (16ull << 20) || rows < 2048;
}

inline int pf_q8_kv_guard_own_pages(bool guard_on, bool arena_on, bool full_resident, int lanes,
                                    int extra_pages, int n_pages, int min_pos_per_lane = 4096, int kvp_pos = 192) {
    const int base_min = extra_pages + 1;
    if (!guard_on || !arena_on || !full_resident || lanes <= 1 || kvp_pos <= 0) return base_min;
    const int pages_per_lane = (std::max(1, min_pos_per_lane) + kvp_pos - 1) / kvp_pos + 1;
    const long long want = (long long) extra_pages + (long long) lanes * (long long) pages_per_lane;
    return (int) std::clamp(want, (long long) base_min, (long long) std::max(base_min, n_pages));
}

// Rank active arena slots [from, arena_n) from coldest to hottest:
// empty slots first (owner < 0), then unreferenced slots (ref == 0) before referenced ones, breaking ties by static score.
inline void pf_rank_arena_slots_coldest(int from, int arena_n, int arena_s0, const int* owner, const unsigned char* ref,
                                        const double* score, int total_experts, std::vector<int>& order_out) {
    order_out.clear();
    if (from < 0 || from >= arena_n) return;
    order_out.resize((size_t) (arena_n - from));
    std::iota(order_out.begin(), order_out.end(), from);
    auto slot_key = [&](int local_s) -> std::pair<int, double> {
        const int gs = arena_s0 + local_s;
        const int o = owner ? owner[gs] : -1;
        if (o < 0 || o >= total_experts) return {-1, -1.0};
        const int r = ref ? (ref[gs] != 0 ? 1 : 0) : 0;
        const double sc = score ? score[(size_t) o] : 0.0;
        return {r, sc};
    };
    std::stable_sort(order_out.begin(), order_out.end(), [&](int a, int b) {
        const auto ka = slot_key(a), kb = slot_key(b);
        return ka.first != kb.first ? ka.first < kb.first : ka.second < kb.second;
    });
}

// Build D2D relocation pairs (hot_src_local_slot in [from, to), cold_dst_local_slot in [to, arena_n))
// so borrowing physical prefix [from, to) evicts only the K = (to - from) coldest experts across [from, arena_n).
inline void pf_build_cold_relocations(int from, int to, int arena_n, int arena_s0, const int* owner,
                                      const unsigned char* ref, const double* score, int total_experts,
                                      std::vector<std::pair<int, int>>& moves_out) {
    moves_out.clear();
    if (to <= from || to >= arena_n || !owner) return;
    const int k = to - from;
    std::vector<int> coldest;
    pf_rank_arena_slots_coldest(from, arena_n, arena_s0, owner, ref, score, total_experts, coldest);
    if ((int) coldest.size() <= k) return;
    std::vector<unsigned char> is_victim((size_t) arena_n, 0);
    for (int i = 0; i < k; ++i) is_victim[(size_t) coldest[(size_t) i]] = 1;
    std::vector<int> hot_in_prefix, cold_in_tail;
    for (int s = from; s < to; ++s)
        if (!is_victim[(size_t) s] && owner[arena_s0 + s] >= 0) hot_in_prefix.push_back(s);
    for (int i = 0; i < k; ++i) {
        const int s = coldest[(size_t) i];
        if (s >= to) cold_in_tail.push_back(s);
    }
    const size_t n_mv = std::min(hot_in_prefix.size(), cold_in_tail.size());
    moves_out.reserve(n_mv);
    for (size_t i = 0; i < n_mv; ++i) moves_out.emplace_back(hot_in_prefix[i], cold_in_tail[i]);
}

// Select up to n_fill missing experts of arena_pool ranked by (w_prompt * normalized_prompt_share / expert_bytes + static_score),
// ordered coldest-to-hottest for placement into [to, from) so future prefix borrows hit colder slots first.
inline std::vector<int> pf_select_refill_experts(int n_layers, int n_exp, const int* slot_of, const int* pool_of,
                                                 int arena_pool, const size_t* layer_expert_bytes,
                                                 const double* static_score, const int* prompt_hits,
                                                 double w_prompt, int n_fill) {
    std::vector<int> picked;
    if (n_fill <= 0 || n_layers <= 0 || n_exp <= 0 || !slot_of || !pool_of || arena_pool < 0) return picked;
    double total_hits = 0.0;
    if (prompt_hits && w_prompt > 0.0) {
        for (int i = 0; i < n_layers * n_exp; ++i)
            if (prompt_hits[i] > 0) total_hits += (double) prompt_hits[i];
    }
    struct Cand {
        int id;
        double val;
    };
    std::vector<Cand> cands;
    for (int l = 0; l < n_layers; ++l) {
        if (pool_of[l] != arena_pool) continue;
        const double eb = (layer_expert_bytes && layer_expert_bytes[l] > 0) ? (double) layer_expert_bytes[l] : 1.0;
        const double hit_scale = (total_hits > 0.0 && w_prompt > 0.0) ? (w_prompt / (total_hits * eb)) : 0.0;
        for (int e = 0; e < n_exp; ++e) {
            const int id = l * n_exp + e;
            if (slot_of[id] >= 0) continue;
            const double st = static_score ? static_score[id] : 0.0;
            const double ph = (prompt_hits && prompt_hits[id] > 0) ? (double) prompt_hits[id] * hit_scale : 0.0;
            cands.push_back({id, ph + st});
        }
    }
    if (cands.empty()) return picked;
    const int take = std::min((int) cands.size(), n_fill);
    std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return a.val != b.val ? a.val > b.val : a.id < b.id;
    });
    picked.resize((size_t) take);
    // Place coldest of the top-`take` at lowest slot `to` and hottest at `from - 1`.
    for (int i = 0; i < take; ++i) picked[(size_t) (take - 1 - i)] = cands[(size_t) i].id;
    return picked;
}

// ---------------------------------------------------------------------------
// V3-03: Dynamic 8K/16K pass borrow planner (2 -> 4 / 6 / 8, 128K fallback to 2)
// ---------------------------------------------------------------------------

inline size_t pf_extra_pass_chunk_bytes(int pf_c, int d, int n, int hc, int maxt, bool hcs, bool hf16) {
    if (pf_c <= 0) return 0;
    const size_t C = (size_t) pf_c;
    size_t b = 0;
    b += pf_align256(C * (size_t) d * sizeof(float));                        // Rk
    b += pf_align256(C * (size_t) n * sizeof(float));                        // bofk
    b += pf_align256(C * (size_t) hc * sizeof(float));                       // injfk
    b += pf_align256((size_t) (1 + pf_c / std::max(1, maxt)) * 2 * sizeof(int)); // ctlk
    b += pf_align256(C * (size_t) n * sizeof(float));                        // boak
    b += pf_align256(C * (size_t) hc * sizeof(float));                       // injak
    if (hcs) {
        b += pf_align256(C * (size_t) n * sizeof(float));                    // mixedk
        if (hf16) b += pf_align256(C * (size_t) n * sizeof(uint16_t));       // mixhk
    }
    return b;
}

struct PfDynBorrowPlan {
    int pass_cur = 2;
    int from = 0;
    int stage_from = 0;
    int to = 0;
    size_t extra_chunk_bytes = 0;
    size_t stage_bytes = 0;
    size_t max_cold_bytes = 0;
};

// Jointly plan dynamic pass chunks (2 / 4 / 6 / 8) and double-buffered expert stages within [kv_lent_slots, arena_n).
// `future_kv_lent_slots` (>= kv_lent_slots) reserves room for K/V growth across the read so 128K extremes automatically
// fall back to `base_pass` (2) without colliding with K/V expansion or starving the resident expert working set.
inline PfDynBorrowPlan pf_plan_dyn_pass_borrow(
    size_t nt_rem, int base_pass, int max_pass, int pf_c, int pass_rows_limit, bool dyn_pass_on,
    int n_layers, int n_exp, const int* slot_of, const int* pool_of, const size_t* layer_expert_bytes,
    int arena_pool, int arena_s0, int arena_n, size_t arena_slot_bytes,
    int kv_lent_slots, int future_kv_lent_slots, size_t per_extra_chunk_bytes,
    size_t stage_cap_bytes, size_t auto_hi_cap_bytes = 0, int window_keep_slots = 320,
    const int* owner = nullptr, const unsigned char* ref = nullptr, const double* score = nullptr) {
    const int eff_base = std::max(1, base_pass);
    PfDynBorrowPlan best{eff_base, kv_lent_slots, kv_lent_slots, kv_lent_slots, 0, 0, 0};
    if (n_layers <= 0 || n_exp <= 0 || !slot_of || !pool_of || !layer_expert_bytes || arena_pool < 0 ||
        arena_slot_bytes == 0 || kv_lent_slots < 0 || kv_lent_slots >= arena_n)
        return best;

    const int eff_kv_floor = std::clamp(std::max(kv_lent_slots, future_kv_lent_slots), 0, arena_n);
    const int avail_after_kv = arena_n - eff_kv_floor;
    const int avail_now = arena_n - kv_lent_slots;

    // Rank active slots [kv_lent_slots, arena_n) coldest-first if owner/score provided; else contiguous order.
    std::vector<int> cold_order;
    if (owner && score) {
        pf_rank_arena_slots_coldest(kv_lent_slots, arena_n, arena_s0, owner, ref, score, n_layers * n_exp, cold_order);
    }

    auto cold_max_borrowing = [&](int borrow_count) -> size_t {
        std::vector<unsigned char> evicted;
        if (!cold_order.empty() && borrow_count > 0) {
            evicted.assign((size_t) arena_n, 0);
            const int lim = std::min(borrow_count, (int) cold_order.size());
            for (int i = 0; i < lim; ++i) evicted[(size_t) cold_order[(size_t) i]] = 1;
        }
        size_t most = 0;
        for (int l = 0; l < n_layers; ++l) {
            const bool in_arena = pool_of[l] == arena_pool;
            size_t n_cold = 0;
            for (int e = 0; e < n_exp; ++e) {
                const int s = slot_of[(size_t) l * (size_t) n_exp + (size_t) e];
                if (s < 0) {
                    ++n_cold;
                } else if (in_arena) {
                    const int ls = s - arena_s0;
                    if (ls >= kv_lent_slots) {
                        const bool out = !evicted.empty() ? (ls < arena_n && evicted[(size_t) ls] != 0)
                                                          : (ls < kv_lent_slots + borrow_count);
                        if (out) ++n_cold;
                    }
                }
            }
            most = std::max(most, n_cold * layer_expert_bytes[l]);
        }
        return most;
    };

    auto solve_candidate = [&](int cand_pass, size_t cap_bytes) -> PfDynBorrowPlan {
        PfDynBorrowPlan pl{cand_pass, kv_lent_slots, kv_lent_slots, kv_lent_slots, 0, 0, 0};
        const int extra_chunks = std::max(0, cand_pass - eff_base);
        const size_t extra_bytes = pf_align256((size_t) extra_chunks * per_extra_chunk_bytes);
        const int chunk_slots = extra_bytes > 0 ? (int) ((extra_bytes + arena_slot_bytes - 1) / arena_slot_bytes) : 0;
        const size_t chunk_slot_bytes = (size_t) chunk_slots * arena_slot_bytes;
        pl.extra_chunk_bytes = extra_bytes;
        const int max_borrow = extra_chunks > 0 ? std::max(0, avail_after_kv - window_keep_slots)
                                                : std::max(0, avail_now);
        if (chunk_slots > max_borrow) {
            pl.pass_cur = -1;
            return pl;
        }
        size_t max_cold = cold_max_borrowing(chunk_slots);
        int borrow_slots = chunk_slots;
        if (cap_bytes > 0 && max_cold > 0) {
            for (int iter = 0; iter < 16; ++iter) {
                const size_t want_one = pf_align256(std::min(max_cold, cap_bytes));
                const size_t total_want = chunk_slot_bytes + 2 * want_one;
                const int need_slots = (int) std::min<size_t>((total_want + arena_slot_bytes - 1) / arena_slot_bytes,
                                                              (size_t) max_borrow);
                const size_t next_cold = cold_max_borrowing(need_slots);
                if (need_slots <= borrow_slots && next_cold <= max_cold) {
                    max_cold = next_cold;
                    break;
                }
                borrow_slots = std::max(borrow_slots, need_slots);
                max_cold = next_cold;
            }
        }
        if (borrow_slots < chunk_slots) {
            pl.pass_cur = -1;
            return pl;
        }
        const size_t rem_for_stages = (size_t) (borrow_slots - chunk_slots) * arena_slot_bytes;
        const size_t half_aligned = (rem_for_stages / 2) & ~(size_t) 255;
        const size_t want_aligned = max_cold > 0 && cap_bytes > 0 ? pf_align256(std::min(max_cold, cap_bytes)) : 0;
        pl.stage_from = kv_lent_slots + chunk_slots;
        pl.to = kv_lent_slots + borrow_slots;
        pl.stage_bytes = std::min(want_aligned, half_aligned);
        pl.max_cold_bytes = max_cold;
        if (pl.stage_bytes == 0) pl.to = pl.stage_from;
        return pl;
    };

    auto solve_with_auto_cap = [&](int cand_pass) -> PfDynBorrowPlan {
        const size_t avail_bytes = (size_t) std::max(0, avail_after_kv) * arena_slot_bytes;
        if (auto_hi_cap_bytes > stage_cap_bytes) {
            const PfDynBorrowPlan hi = solve_candidate(cand_pass, auto_hi_cap_bytes);
            if (hi.pass_cur > 0 && hi.stage_bytes > 0 && hi.max_cold_bytes <= avail_bytes / 4 &&
                (arena_n - hi.to) * 2 >= avail_after_kv)
                return hi;
        }
        return solve_candidate(cand_pass, stage_cap_bytes);
    };

    // Determine candidate pass counts in descending preference order.
    std::vector<int> cands;
    if (dyn_pass_on && pf_c == 2048 && eff_base <= 2 && max_pass > eff_base && per_extra_chunk_bytes > 0) {
        int row_cap_pass = max_pass;
        if (pass_rows_limit > 0) row_cap_pass = std::max(1, std::min(max_pass, pass_rows_limit / pf_c));
        if (nt_rem > 8192) {
            if (nt_rem > 12288 && 8 <= row_cap_pass) cands.push_back(8);
            if (6 <= row_cap_pass) cands.push_back(6);
            if (4 <= row_cap_pass) cands.push_back(4);
        } else if (nt_rem > 4096) {
            if (4 <= row_cap_pass) cands.push_back(4);
        }
    }

    for (int cand : cands) {
        const PfDynBorrowPlan pl = solve_with_auto_cap(cand);
        if (pl.pass_cur < 0) continue;
        const int borrowed = pl.to - kv_lent_slots;
        const int remain_after_future_kv = avail_after_kv - borrowed;
        // Require generous slot headroom for dynamic expansion so 128K extremes fall back cleanly to 2.
        const int min_keep = cand >= 6 ? std::max(window_keep_slots + 256, avail_after_kv / 2)
                                       : std::max(window_keep_slots + 128, (avail_after_kv * 3) / 8);
        if (remain_after_future_kv < min_keep) continue;
        if (pl.max_cold_bytes > 0 && stage_cap_bytes > 0 &&
            pl.stage_bytes < pf_align256(std::min(pl.max_cold_bytes, stage_cap_bytes)))
            continue;
        return pl;
    }

    return solve_with_auto_cap(eff_base);
}

// ---------------------------------------------------------------------------
// V3-04: Two-stage lookahead cold-expert prefetch split (Top-70% static + 30% hit tail)
// ---------------------------------------------------------------------------

struct PfLookaheadSplit {
    int n_ram = 0;
    int n_pre = 0;
    int n_tail_cand = 0;
    int avail_tail = 0;
};

inline PfLookaheadSplit pf_plan_lookahead_split(int n_exp, const int* layer_slot_of, const double* layer_score,
                                                int max_fit, int lookahead_pct, bool* pre_mask_out,
                                                bool* tail_cand_out = nullptr) {
    PfLookaheadSplit res{};
    if (n_exp <= 0 || !layer_slot_of || !pre_mask_out) return res;
    std::fill_n(pre_mask_out, n_exp, false);
    if (tail_cand_out) std::fill_n(tail_cand_out, n_exp, false);
    std::vector<int> cold_ids;
    cold_ids.reserve((size_t) n_exp);
    for (int e = 0; e < n_exp; ++e)
        if (layer_slot_of[e] < 0) cold_ids.push_back(e);
    res.n_ram = (int) cold_ids.size();
    const int eff_fit = std::max(0, max_fit);
    if (res.n_ram == 0) {
        res.avail_tail = eff_fit;
        return res;
    }
    const int pct = std::clamp(lookahead_pct, 0, 100);
    const int want_pre = (int) (((long long) res.n_ram * (long long) pct + 99ll) / 100ll);
    res.n_pre = std::min({res.n_ram, eff_fit, want_pre});
    if (res.n_pre > 0 && layer_score && res.n_pre < res.n_ram) {
        std::partial_sort(cold_ids.begin(), cold_ids.begin() + res.n_pre, cold_ids.end(), [&](int a, int b) {
            const double sa = layer_score[a], sb = layer_score[b];
            return sa == sb ? a < b : sa > sb;
        });
    }
    for (int i = 0; i < res.n_pre; ++i) pre_mask_out[cold_ids[(size_t) i]] = true;
    for (int e = 0; e < n_exp; ++e) {
        if (layer_slot_of[e] < 0 && !pre_mask_out[e]) {
            if (tail_cand_out) tail_cand_out[e] = true;
            ++res.n_tail_cand;
        }
    }
    res.avail_tail = std::max(0, eff_fit - res.n_pre);
    return res;
}

}  // namespace fnx

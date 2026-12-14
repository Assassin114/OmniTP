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

}  // namespace fnx

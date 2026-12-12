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

// Flash-Next Q2_0 TP2, sm_75 NVLink, int8 KV, 64K, Arena and MTP.
// Round each FNX_PF_TIMING reading up by one MiB. The raw-key ring and
// the two expert transfer stages are budgeted separately by Engine.
inline constexpr PfPick kFnxPfPicks[] = {
    {4096, 4, 1874}, {4096, 2, 1314}, {2048, 4, 874}, {2048, 2, 594},
    {1024, 4, 454}, {1024, 2, 313}, {512, 4, 243}, {512, 2, 173},
};

inline PfPick pf_pick_fnx(size_t free_min, size_t margin) {
    if (margin <= free_min)
        for (const PfPick& p : kFnxPfPicks)
            if ((p.mib << 20) <= free_min - margin) return p;
    return kFnxPfPicks[sizeof kFnxPfPicks / sizeof kFnxPfPicks[0] - 1];
}

// Allow cold expert eviction only to reach a single 4096-token pass.
inline PfPick pf_pick_fnx_arena(size_t budget, size_t evict_budget) {
    const PfPick base = pf_pick_fnx(budget, 0);
    if (base.rows * base.pass >= 4096 || evict_budget == 0) return base;
    for (const PfPick& p : kFnxPfPicks)
        if (p.rows * p.pass == 4096 && (p.mib << 20) <= evict_budget) return p;
    return base;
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

}  // namespace fnx

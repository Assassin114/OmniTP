// The prompt path's NVIDIA pick (src/pf_pick.hpp), on the CPU alone:
//   1. pf_pick is the table the engine used before: the largest of 8192 x 4, 8192 x 2, 4096 x 4, 4096 x 2 that fits, else 4096 x 2;
//   2. without the arena (FNX_ARENA=0, the launcher's setting: arena_pool -1) nothing is taken off a card's free VRAM, and no pool
//      entry is read;
//   3. with the arena the largest pool's slots are taken off (#5496): a card that looked roomy picks a smaller path.
// Exit 0 when all pass; each failure printed.
#include <cstdio>
#include <string>
#include <vector>

#include "../src/model.hpp"
#include "../src/pf_pick.hpp"

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

int main() {
    constexpr size_t MiB = 1ull << 20, GiB = 1ull << 30;
    const size_t margin = 3 * GiB;
    // 1. the table
    check(fnx::pf_pick(margin + 4148 * MiB, margin).rows == 8192 && fnx::pf_pick(margin + 4148 * MiB, margin).pass == 4, "8192 x 4 fits exactly");
    check(fnx::pf_pick(margin + 4147 * MiB, margin).pass == 2 && fnx::pf_pick(margin + 4147 * MiB, margin).rows == 8192, "one MiB short: 8192 x 2");
    check(fnx::pf_pick(margin + 3028 * MiB - 1, margin).rows == 4096 && fnx::pf_pick(margin + 3028 * MiB - 1, margin).pass == 4, "4096 x 4");
    check(fnx::pf_pick(margin + 1673 * MiB - 1, margin).rows == 4096 && fnx::pf_pick(margin + 1673 * MiB - 1, margin).pass == 2, "4096 x 2");
    check(fnx::pf_pick(0, margin).rows == 4096 && fnx::pf_pick(0, margin).pass == 2, "nothing fits: the smallest");

    // 2. no arena: no pool, nothing off (the engine read slot_bytes[-1] / n[-1] here before the guard)
    fnx::ExpertCache off;
    off.arena_pool = -1;
    off.n[0] = 9000;
    off.slot_bytes[0] = 1382400;
    check(fnx::pf_arena_unallocated(off, false) == 0, "FNX_ARENA=0: 0 bytes");
    check(fnx::pf_arena_unallocated(off, true) == 0, "arena on but no arena pool: 0 bytes");
    fnx::ExpertCache bad;
    bad.arena_pool = 7;   // out of the pools: never read
    check(fnx::pf_arena_unallocated(bad, true) == 0, "an arena pool out of range: 0 bytes");

    // 3. the arena's pool taken off: a 24 GB card with 20 GiB free before the arena, 11,000 slots of 1.38 MB (14.2 GiB) in the arena pool
    fnx::ExpertCache on;
    on.arena_pool = 1;
    on.n[1] = 11000;
    on.slot_bytes[1] = 1382400;
    const size_t arena = fnx::pf_arena_unallocated(on, true);
    check(arena == 11000ull * 1382400ull, "the arena pool's slots");
    check(fnx::pf_arena_unallocated(on, false) == 0, "the same cache with FNX_ARENA=0: 0 bytes");
    const size_t free_now = 20 * GiB;
    const fnx::PfPick before = fnx::pf_pick(free_now, margin);
    const fnx::PfPick after = fnx::pf_pick(fnx::pf_free_after_arena(free_now, arena), margin);
    check(before.rows == 8192 && before.pass == 4, "without the reserve the card looks roomy: 8192 x 4");
    check(after.rows == 4096 && after.pass == 4, "with it: 4096 x 4 (2,906 MiB left beside the 3 GiB margin)");
    check(fnx::pf_free_after_arena(5 * GiB, 6 * GiB) == 0, "an arena larger than the free VRAM: 0, not a wrap");

    // Flash-Next sm75 tries all measured shapes, including those below 4096 rows.
    constexpr auto count = sizeof fnx::kFnxPfPicks / sizeof fnx::kFnxPfPicks[0];
    for (size_t i = 0; i < count; ++i) {
        const auto& p = fnx::kFnxPfPicks[i];
        const auto& next = i + 1 < count ? fnx::kFnxPfPicks[i + 1] : p;
        const size_t budget = margin + p.mib * MiB;
        const auto exact = fnx::pf_pick_fnx(budget, margin);
        const auto below = fnx::pf_pick_fnx(budget - 1, margin);
        check(exact.rows == p.rows && exact.pass == p.pass, "Flash-Next: exact fit");
        check(below.rows == next.rows && below.pass == next.pass, "Flash-Next: one byte short");
    }
    const auto fallback = fnx::pf_pick_fnx(0, margin);
    check(fallback.rows == 512 && fallback.pass == 2, "Flash-Next: margin exceeds free memory");

    const auto large = fnx::pf_pick_fnx_arena(874 * MiB, 1024 * MiB);
    check(large.rows == 2048 && large.pass == 4, "arena: keep 2048 x 4");
    for (size_t budget : {256 * MiB, 0 * MiB}) {
        const auto base = fnx::pf_pick_fnx(budget, 0);
        const auto exact = fnx::pf_pick_fnx_arena(budget, 594 * MiB);
        const auto tight = fnx::pf_pick_fnx_arena(budget, 594 * MiB - 1);
        check(exact.rows == 2048 && exact.pass == 2, "arena: prefer 2048 x 2");
        check(tight.rows == 1024 && tight.pass == 4, "arena: one byte short, use 1024 x 4");
        for (size_t available : {454 * MiB - 1, 0 * MiB}) {
            const auto pick = fnx::pf_pick_fnx_arena(budget, available);
            check(pick.rows == base.rows && pick.pass == base.pass && pick.mib == base.mib, "arena: keep base");
        }
    }

    // 4. Qwen4 pf_pick_q4 & pf_pick_q4_arena boundary conditions (O-10)
    {
        constexpr auto q4_count = sizeof fnx::kQ4PfPicks / sizeof fnx::kQ4PfPicks[0];
        for (size_t i = 0; i < q4_count; ++i) {
            const auto& p = fnx::kQ4PfPicks[i];
            const auto& next = i + 1 < q4_count ? fnx::kQ4PfPicks[i + 1] : p;
            const auto exact = fnx::pf_pick_q4(margin + p.mib * MiB, margin, 0);
            const auto below = fnx::pf_pick_q4(margin + p.mib * MiB - 1, margin, 0);
            check(exact.rows == p.rows && exact.pass == p.pass, "Qwen4: exact fit");
            check(below.rows == next.rows && below.pass == next.pass, "Qwen4: one byte short");
        }
        // When base already reaches >= 4096 rows/pass, evict_budget is never used (even for 1024 x 4 = 4096).
        for (size_t ok_budget : {1750 * MiB, 1302 * MiB, 747 * MiB, 523 * MiB, 390 * MiB}) {
            const auto base = fnx::pf_pick_q4(ok_budget, 0, 0);
            const auto p0 = fnx::pf_pick_q4_arena(ok_budget, 0);
            const auto p1 = fnx::pf_pick_q4_arena(ok_budget, 2 * GiB);
            check(p0.rows == base.rows && p0.pass == base.pass && p0.mib == base.mib, "Qwen4 arena: >=4096 base with 0 evict");
            check(p1.rows == base.rows && p1.pass == base.pass && p1.mib == base.mib, "Qwen4 arena: >=4096 base does not over-evict");
        }
        // Below 4096 rows/pass (e.g. 1024 x 2, 512 x 2, 256 x 2): evict_budget lifts to 2048 x 2 or 1024 x 4.
        for (size_t low_budget : {390 * MiB - 1, 278 * MiB, 155 * MiB, 0 * MiB}) {
            const auto base = fnx::pf_pick_q4(low_budget, 0, 0);
            check(base.rows * base.pass < 4096, "Qwen4 arena: base below 4096");
            const auto p_2048 = fnx::pf_pick_q4_arena(low_budget, 523 * MiB);
            const auto p_1024_hi = fnx::pf_pick_q4_arena(low_budget, 523 * MiB - 1);
            const auto p_1024_lo = fnx::pf_pick_q4_arena(low_budget, 390 * MiB);
            const auto p_short = fnx::pf_pick_q4_arena(low_budget, 390 * MiB - 1);
            const auto p_zero = fnx::pf_pick_q4_arena(low_budget, 0);
            check(p_2048.rows == 2048 && p_2048.pass == 2 && p_2048.mib == 523, "Qwen4 arena: exact 2048 x 2");
            check(p_1024_hi.rows == 1024 && p_1024_hi.pass == 4 && p_1024_hi.mib == 390, "Qwen4 arena: 1B short of 2048 x 2 -> 1024 x 4");
            check(p_1024_lo.rows == 1024 && p_1024_lo.pass == 4 && p_1024_lo.mib == 390, "Qwen4 arena: exact 1024 x 4");
            check(p_short.rows == base.rows && p_short.pass == base.pass && p_short.mib == base.mib, "Qwen4 arena: 1B short of 1024 x 4 -> base");
            check(p_zero.rows == base.rows && p_zero.pass == base.pass && p_zero.mib == base.mib, "Qwen4 arena: zero evict -> base");
        }
        // HostRing / disabled-DMA per-row savings: 64 KiB/row saves 128 MiB at 2048 rows (523->395) and 64 MiB at 1024 rows (390->326).
        const size_t saved_64k = 64ull * 1024ull;
        const auto hr_2048 = fnx::pf_pick_q4_arena(100 * MiB, 395 * MiB, saved_64k);
        const auto hr_1024 = fnx::pf_pick_q4_arena(100 * MiB, 395 * MiB - 1, saved_64k);
        const auto hr_expect = fnx::pf_pick_q4(100 * MiB, 0, saved_64k);
        const auto hr_base = fnx::pf_pick_q4_arena(100 * MiB, 326 * MiB - 1, saved_64k);
        check(hr_2048.rows == 2048 && hr_2048.pass == 2 && hr_2048.mib == 395, "Qwen4 arena saved: exact 2048 x 2");
        check(hr_1024.rows == 1024 && hr_1024.pass == 4 && hr_1024.mib == 326, "Qwen4 arena saved: fallback 1024 x 4");
        check(hr_expect.rows == 256 && hr_expect.pass == 2 &&
              hr_base.rows == hr_expect.rows && hr_base.pass == hr_expect.pass && hr_base.mib == hr_expect.mib,
              "Qwen4 arena saved: keep base when evict short");
        const auto hr_clamp = fnx::pf_pick_q4_arena(0, 0, 10 * MiB);
        check(hr_clamp.rows == 4096 && hr_clamp.pass == 4 && hr_clamp.mib == 0, "Qwen4 arena saved: clamp to 0 without wrap");

        // sm_75 22 GB default arena reserve rules
        check(fnx::pf_default_arena_reserve_mib(75, 22143 * MiB, true, 1) == 512, "reserve: Qwen4 sm75 22GB 1-lane -> 512");
        check(fnx::pf_default_arena_reserve_mib(75, 22528 * MiB, true, 4) == 512, "reserve: Qwen4 sm75 22GB 4-lane -> 512");
        check(fnx::pf_default_arena_reserve_mib(75, 22143 * MiB, false, 1) == 320, "reserve: FNX sm75 22GB 1-lane -> 320");
        check(fnx::pf_default_arena_reserve_mib(75, 22528 * MiB, false, 4) == 384, "reserve: FNX sm75 22GB multi-lane -> 384");
        check(fnx::pf_default_arena_reserve_mib(75, 24576 * MiB, false, 1) == 512, "reserve: sm75 24GB -> 512");
        check(fnx::pf_default_arena_reserve_mib(75, 16384 * MiB, false, 1) == 512, "reserve: sm75 16GB -> 512");
        check(fnx::pf_default_arena_reserve_mib(86, 22528 * MiB, false, 1) == 512, "reserve: sm86 -> 512");
    }

    // 5. stage_slice upper bound & staggered half split (O-09)
    {
        char fake_src[1] = {}, fake_dst[1] = {};
        const char* s0 = fake_src;
        char* d0 = fake_dst;
        const size_t cap = 4 * MiB, chunk = 1536 * 1024; // 1.5 MiB each

        // Unlimited (0) coalesces all contiguous pieces into one copy.
        std::vector<fnx::PfCopySlice> unlim;
        for (int i = 0; i < 6; ++i)
            fnx::pf_add_sliced_copy(unlim, s0 + i * chunk, d0 + i * chunk, chunk, 0);
        check(unlim.size() == 1 && unlim[0].n == 6 * chunk, "stage_slice=0: unlimited coalescing");

        // Capped at 4 MiB: 6 x 1.5 MiB = 9 MiB contiguous -> 4 MiB + 4 MiB + 1 MiB.
        std::vector<fnx::PfCopySlice> sliced;
        fnx::pf_add_sliced_copy(sliced, s0, d0, 0, cap);
        check(sliced.empty(), "stage_slice: 0-byte copy ignored");
        for (int i = 0; i < 6; ++i)
            fnx::pf_add_sliced_copy(sliced, s0 + i * chunk, d0 + i * chunk, chunk, cap);
        check(sliced.size() == 3, "stage_slice=4MiB: 9 MiB splits into 3 slices");
        check(sliced[0].n == 4 * MiB && sliced[1].n == 4 * MiB && sliced[2].n == 1 * MiB, "stage_slice=4MiB: slice sizes 4, 4, 1 MiB");
        size_t byte_off = 0;
        for (const auto& c : sliced) {
            check(c.n > 0 && c.n <= cap, "stage_slice=4MiB: every slice respects upper bound");
            check(c.src == s0 + byte_off && c.dst == d0 + byte_off, "stage_slice=4MiB: contiguous byte offsets preserved");
            byte_off += c.n;
        }
        check(byte_off == 6 * chunk, "stage_slice=4MiB: total bytes preserved");

        // Disjoint src breaks coalescing, and a single oversized copy is also sliced to cap.
        fnx::pf_add_sliced_copy(sliced, s0 + 16 * MiB, d0 + byte_off, 9 * MiB + 512 * 1024, cap);
        check(sliced.size() == 6, "stage_slice=4MiB: disjoint + oversized single copy splits cleanly");
        for (const auto& c : sliced) check(c.n > 0 && c.n <= cap, "stage_slice=4MiB: oversized copy slices <= cap");

        // Staggered half split
        std::vector<fnx::PfCopySlice> empty_cp, one_cp{{s0, d0, 4 * MiB}};
        check(fnx::pf_split_copies_half(empty_cp) == 0, "split_half: empty -> 0");
        check(fnx::pf_split_copies_half(one_cp) == 1, "split_half: single -> 1");
        std::vector<fnx::PfCopySlice> even_cp;
        for (int i = 0; i < 10; ++i) even_cp.push_back({s0 + i * cap, d0 + i * cap, cap});
        check(fnx::pf_split_copies_half(even_cp) == 5, "split_half: 10 x 4 MiB -> midpoint 5");
    }

    // 6. Arena contiguous cold-slot borrow, last-layer trim & return cleanup (O-08)
    {
        constexpr int L = 4, E = 8, TOT = L * E;
        const size_t sb = 2 * MiB;
        int pool_of[L] = {1, 0, 1, 1}; // pool 1 is arena_pool (layers 0, 2, 3), pool 0 is non-arena (layer 1)
        size_t layer_eb[L] = {sb, 3 * MiB, sb, sb};
        std::vector<int> slot_of(TOT, -1), owner(28, -1);
        std::vector<unsigned char> ref(28, 1);
        std::vector<char> dummy_host(TOT * 2), dummy_pool(24 * sb);
        std::vector<const char*> host_gu(TOT), host_dn(TOT), ep_gu(TOT), ep_dn(TOT);
        for (int i = 0; i < TOT; ++i) {
            host_gu[i] = &dummy_host[i * 2];
            host_dn[i] = &dummy_host[i * 2 + 1];
            ep_gu[i] = host_gu[i];
            ep_dn[i] = host_dn[i];
        }
        // Pool 0: s0 = 0, n = 4 (4 warm experts of layer 1, 4 cold experts in RAM = 12 MiB)
        for (int e = 0; e < 4; ++e) {
            const int id = 1 * E + e;
            slot_of[id] = e;
            owner[e] = id;
        }
        // Pool 1 (arena_pool): s0 = 4, n = 24 (all 24 experts of layers 0, 2, 3 initially warm, coldest first)
        int as = 0;
        for (int l : {0, 2, 3})
            for (int e = 0; e < E; ++e, ++as) {
                const int id = l * E + e, gs = 4 + as;
                slot_of[id] = gs;
                owner[gs] = id;
                char* at = dummy_pool.data() + (size_t) as * sb;
                ep_gu[id] = at;
                ep_dn[id] = at + sb / 2;
            }
        int hand[fnx::EC_POOLS] = {}, lent[fnx::EC_POOLS] = {};
        hand[1] = 4;

        fnx::ExpertCache ec;
        ec.n_pools = 2;
        ec.n_slots = 28;
        ec.arena_pool = 1;
        ec.s0[0] = 0; ec.n[0] = 4; ec.slot_bytes[0] = 3 * MiB;
        ec.s0[1] = 4; ec.n[1] = 24; ec.slot_bytes[1] = sb; ec.dn_off[1] = sb / 2;
        ec.pool[1] = dummy_pool.data();
        for (int l = 0; l < L; ++l) ec.pool_of[l] = pool_of[l];
        ec.slot_of = slot_of.data();
        ec.owner = owner.data();
        ec.ref = ref.data();
        ec.hand = hand;
        ec.lent = lent;
        ec.host_gu = host_gu.data();
        ec.host_dn = host_dn.data();
        ec.ep_gu = ep_gu.data();
        ec.ep_dn = ep_dn.data();

        // Simulate K/V already borrowing the coldest 2 slots [0, 2) of arena_pool.
        fnx::pf_borrow_slots_host(ec, 0, 2);
        check(ec.lent[1] == 2 && ec.hand[1] == 6, "borrow setup: K/V holds [0, 2)");
        const int kv_evicted0 = 0 * E + 0, kv_evicted1 = 0 * E + 1;
        check(slot_of[kv_evicted0] == -1 && slot_of[kv_evicted1] == -1, "borrow setup: K/V slots invalidated");

        // Plan borrow excluding last layer (L - 1 = 3): layer 1 needs 12 MiB -> 12 slots [2, 14), which makes all 8 experts
        // of layer 0 cold (16 MiB) -> converges at 2 x 16 MiB = 32 MiB = 16 slots [2, 18).
        const auto plan = fnx::pf_plan_stage_borrow(L - 1, E, slot_of.data(), pool_of, layer_eb, 1, 4, 24, sb, 2, 512 * MiB);
        check(plan.from == 2 && plan.to == 18 && plan.stage_bytes == 16 * MiB,
              "borrow plan: fixed-point accounts for newly evicted layer-0/2 slots (8 cold * 2 MiB = 16 MiB -> 16 slots)");
        check((size_t) (plan.to - plan.from) * sb >= 2 * plan.stage_bytes, "borrow plan: contiguous span covers 2x stage_bytes");

        // Apply borrow [plan.from, plan.to) and verify isolation from K/V [0, 2) and hot tail [plan.to, 24).
        std::vector<int> slot_snap = slot_of;
        fnx::pf_borrow_slots_host(ec, plan.from, plan.to);
        fnx::pf_invalidate_borrowed_slots(slot_snap.data(), TOT, ec.s0[1] + plan.from, ec.s0[1] + plan.to);
        check(slot_snap == slot_of, "borrow apply: host slot_of invalidation matches ExpertCache");
        check(ec.lent[1] == plan.to && ec.hand[1] == 4 + plan.to, "borrow apply: lent & hand moved past borrowed range");
        for (int i = plan.from; i < plan.to; ++i)
            check(owner[4 + i] == -1 && ref[4 + i] == 3, "borrow apply: borrowed slots marked empty & lent (ref=3)");
        for (int i = plan.to; i < 24; ++i) {
            const int hot_id = owner[4 + i];
            check(hot_id >= 0 && slot_of[hot_id] == 4 + i && ep_gu[hot_id] != host_gu[hot_id], "borrow apply: hot slots untouched");
        }

        // Return borrowed slots [plan.from, plan.to) -> plan.from: K/V [0, 2) stays lent, returned slots become free (ref=0), no dangling slot_of.
        fnx::pf_return_slots_host(ec, plan.from, plan.to);
        check(ec.lent[1] == plan.from && ec.hand[1] == 4 + plan.from, "return apply: lent & hand restored to K/V boundary");
        for (int i = 0; i < plan.from; ++i)
            check(owner[4 + i] == -1 && ref[4 + i] == 3, "return apply: K/V lent slots stay protected (ref=3)");
        for (int i = plan.from; i < plan.to; ++i)
            check(owner[4 + i] == -1 && ref[4 + i] == 0, "return apply: returned slots empty & claimable (ref=0)");
        for (int id = 0; id < TOT; ++id)
            check(!(slot_of[id] >= 4 + plan.from && slot_of[id] < 4 + plan.to), "return apply: zero stale slot_of into returned stage memory");

        // All-warm active layers (only last layer L - 1 has cold experts, trimmed by L - 1): borrows 0 slots.
        std::vector<int> warm_slots(TOT, 4);
        for (int e = 0; e < E; ++e) warm_slots[(L - 1) * E + e] = -1;
        const auto zero_plan = fnx::pf_plan_stage_borrow(L - 1, E, warm_slots.data(), pool_of, layer_eb, 1, 4, 24, sb, 0, 512 * MiB);
        check(zero_plan.from == 0 && zero_plan.to == 0 && zero_plan.stage_bytes == 0,
              "borrow plan: last-layer cold experts excluded -> 0 slots borrowed");
    }

    // 7. F-25: Auto stage-borrow cap widening (512 -> 1024 MiB when avail_bytes >= 4 * max_layer_cold_bytes) & explicit override
    {
        constexpr int L = 2, E = 4, TOT = L * E;
        const size_t sb = 16 * MiB;
        int pool_of[L] = {0, 1}; // pool 0 non-arena (layer 0 cold), pool 1 arena_pool (layer 1 warm)
        // Layer 0 has 4 cold experts * 180 MiB = 720 MiB (> 512 MiB, <= 1024 MiB)
        size_t layer_eb[L] = {180 * MiB, sb};
        std::vector<int> slots(TOT, -1);
        for (int e = 0; e < E; ++e) slots[1 * E + e] = 100 + e; // placed in hot tail of arena_pool

        // Case A: Roomy arena_pool (avail = 256 slots * 16 MiB = 4096 MiB >= 4 * 720 MiB = 2880 MiB):
        // auto_hi_cap_bytes = 1024 MiB widens single-stage cap and covers all 720 MiB (0 MiB read in place).
        const auto auto_wide = fnx::pf_plan_stage_borrow(L, E, slots.data(), pool_of, layer_eb, 1, 0, 256, sb, 0,
                                                         512 * MiB, 1024 * MiB);
        check(auto_wide.stage_bytes == 720 * MiB && auto_wide.max_cold_bytes == 720 * MiB,
              "F-25: roomy arena widens auto cap to cover 720 MiB (> 512 MiB)");
        check((256 - auto_wide.to) * 2 >= 256, "F-25: >= 50% of arena slots remain after double-stage borrow");

        // Explicit FNX_PF_STAGE_MIB=512 (auto_hi_cap_bytes = 0) keeps 512 MiB cap on the exact same layout.
        const auto explicit_512 = fnx::pf_plan_stage_borrow(L, E, slots.data(), pool_of, layer_eb, 1, 0, 256, sb, 0,
                                                            512 * MiB, 0);
        check(explicit_512.stage_bytes == 512 * MiB, "F-25: explicit 512 MiB cap respected without auto-widen");

        // Case B: Tight 128K arena_pool (avail = 160 slots * 16 MiB = 2560 MiB < 4 * 720 MiB = 2880 MiB):
        // auto_hi_cap_bytes = 1024 MiB stays conservative at 512 MiB.
        const auto tight_auto = fnx::pf_plan_stage_borrow(L, E, slots.data(), pool_of, layer_eb, 1, 0, 256, sb, 96,
                                                          512 * MiB, 1024 * MiB);
        check(tight_auto.stage_bytes == 512 * MiB, "F-25: tight arena (< 4x max_cold) stays at 512 MiB cap");

        // Case C: Cold layer > 1024 MiB (4 * 300 MiB = 1200 MiB) with roomy arena (avail = 512 * 16 MiB = 8192 MiB >= 4800 MiB):
        // widens up to 1024 MiB cap and stops at 1024 MiB.
        size_t huge_eb[L] = {300 * MiB, sb};
        const auto capped_1024 = fnx::pf_plan_stage_borrow(L, E, slots.data(), pool_of, huge_eb, 1, 0, 512, sb, 0,
                                                           512 * MiB, 1024 * MiB);
        check(capped_1024.stage_bytes == 1024 * MiB, "F-25: auto-widen caps at 1024 MiB when max_cold > 1024 MiB");
    }

    // 8. F-26 & F-27: Arena 4096 / 8192 / 16384 rows/pass, single-chunk 4K {4096, 1, 1034}, and Q2_0 dynamic RAM budget
    {
        // F-26: Heavy overflow (evict_budget >= 8 GiB, e.g. UD-Q4_K_XL / IQ3 where budget = 0 or 600 MiB)
        for (size_t budget : {0 * MiB, 256 * MiB, 600 * MiB}) {
            const auto p4k = fnx::pf_pick_fnx_arena(budget, 8 * GiB, 4096, true);
            const auto p8k = fnx::pf_pick_fnx_arena(budget, 8 * GiB, 8192, true);
            const auto p16k = fnx::pf_pick_fnx_arena(budget, 8 * GiB, 16384, true);
            check(p4k.rows == 2048 && p4k.pass == 2 && p4k.mib == 594, "F-26: target_rows=4096 fallback -> 2048 x 2");
            check(p8k.rows == 2048 && p8k.pass == 4 && p8k.mib == 874, "F-26: target_rows=8192 -> 2048 x 4");
            check(p16k.rows == 2048 && p16k.pass == 8 && p16k.mib == 1994, "F-26: target_rows=16384 aggressive -> 2048 x 8");
        }
        // Below 8 GiB evictable threshold (e.g. 8 GiB - 1): stays conservative at 4096 rows/pass (2048 x 2).
        const auto below_8g = fnx::pf_pick_fnx_arena(0, 8 * GiB - 1, 8192, true);
        const auto below_8g_16k = fnx::pf_pick_fnx_arena(0, 8 * GiB - 1, 16384, true);
        check(below_8g.rows == 2048 && below_8g.pass == 2, "F-26: < 8 GiB evictable keeps 2048 x 2 at target 8192");
        check(below_8g_16k.rows == 2048 && below_8g_16k.pass == 2, "F-26: < 8 GiB evictable keeps 2048 x 2 at target 16384");

        // F-27: Single-chunk 4K floor {4096, 1, 1034} & FNX_PF_SINGLE_4K toggle
        const auto s4k_on = fnx::pf_pick_fnx(margin + 1034 * MiB, margin, true);
        const auto s4k_off = fnx::pf_pick_fnx(margin + 1034 * MiB, margin, false);
        check(s4k_on.rows == 4096 && s4k_on.pass == 1 && s4k_on.mib == 1034, "F-27: single_4k=true picks 4096 x 1 at 1034 MiB");
        check(s4k_off.rows == 2048 && s4k_off.pass == 4 && s4k_off.mib == 874, "F-27: single_4k=false skips pass=1 -> 2048 x 4");
        // Q2_0 with budget in [1034, 1314) MiB preserves pf_c_ = 4096 even when evict_budget >= 8 GiB at target_rows=8192.
        const auto small = fnx::pf_pick_fnx_arena(591 * MiB, 12 * GiB, 4096, true);
        const auto floor = fnx::pf_q2_single_floor(small, 1034 * MiB);
        check(floor.rows == 4096 && floor.pass == 1, "Q2: single chunk before first upload");
        check(fnx::pf_q2_single_floor(small, 1034 * MiB - 1).rows == small.rows, "Q2: respect full KV floor");
        check(fnx::pf_q2_single_floor({4096, 2, 1314}, 12 * GiB).pass == 2, "Q2: preserve larger pass");
        const auto q2_arena = fnx::pf_pick_fnx_arena(1100 * MiB, 12 * GiB, 8192, true);
        check(q2_arena.rows == 4096 && q2_arena.pass == 1 && q2_arena.mib == 1034,
              "F-27: Q2_0 arena preserves 4096 x 1 without degrading pf_c_ to 2048");

        // F-27: Dynamic Q2_0 host RAM formula on 2x 2080 Ti 22 GB (~22016 MiB usable/card, ~16200 MiB/card Q2_0 experts)
        const size_t free_card = 22016 * MiB;
        const size_t q2_exp_card = 16200 * MiB; // 31.64 GiB across 2 cards
        const size_t base_non_exp = (2920 + 1150 + 1034 + 320 + 64 + 32) * MiB; // 5520 MiB (1-lane, no MTP)
        const double ram_no_mtp = fnx::pf_q2_dynamic_ram_gib(free_card, q2_exp_card, base_non_exp, 2);
        const double res_no_mtp = 1.0 - (ram_no_mtp * (double) GiB) / (2.0 * (double) q2_exp_card);
        check(ram_no_mtp == 0.0 || (res_no_mtp >= 0.96 && res_no_mtp <= 1.0), "F-27: 1-lane no-MTP residency >= 96%");

        // Tighter WDDM free VRAM (~21200 MiB/card): verify ~96.8% no-MTP, ~93.6% 1-lane MTP, ~93.8% 16-lane
        const size_t wddm_free = 21200 * MiB;
        const double ram_1l_nomtp = fnx::pf_q2_dynamic_ram_gib(wddm_free, q2_exp_card, base_non_exp, 2);
        const double ram_1l_mtp = fnx::pf_q2_dynamic_ram_gib(wddm_free, q2_exp_card, base_non_exp + 520 * MiB, 2);
        const double ram_16l = fnx::pf_q2_dynamic_ram_gib(wddm_free, q2_exp_card, base_non_exp + (64 + 15 * 38) * MiB, 2);
        const double pct_nomtp = 100.0 * (1.0 - (ram_1l_nomtp * (double) GiB) / (2.0 * (double) q2_exp_card));
        const double pct_mtp = 100.0 * (1.0 - (ram_1l_mtp * (double) GiB) / (2.0 * (double) q2_exp_card));
        const double pct_16l = 100.0 * (1.0 - (ram_16l * (double) GiB) / (2.0 * (double) q2_exp_card));
        check(pct_nomtp > 96.0 && pct_nomtp < 97.5, "F-27: WDDM 1-lane no-MTP ~96.8% residency");
        check(pct_mtp > 93.0 && pct_mtp < 94.5, "F-27: WDDM 1-lane MTP ~93.3%..94.2% residency");
        check(pct_16l > 92.5 && pct_16l < 94.5, "F-27: WDDM 16-lane ~93.8% residency");
    }

    // 9. V3-01: snap_block trimming (FNX_Q4_35B=0 & 1) and Q2_0 2048x2 full-residency budget
    {
        // Active compiled model geometry sanity (exercised with both -DFNX_Q4_35B=0 and -DFNX_Q4_35B=1)
        const auto compiled_geom = fnx::pf_default_borrow_geom(2048, FNX_Q4_35B != 0, 2, 65536);
        check(compiled_geom.n == fnx::N && compiled_geom.d == fnx::D && compiled_geom.topk == fnx::TOPK,
              "V3-01: compiled model.hpp geometry matches pf_default_borrow_geom");

        std::vector<std::string> toks;
        fnx::pf_tokenize_cmdline("\"C:\\path with spaces\\omnitp.exe\" --serve --batch 4 --spec 0 --lookup 0", toks);
        check(toks.size() == 8 && toks[0] == "C:\\path with spaces\\omnitp.exe" && toks[1] == "--serve",
              "V3-01: tokenize quoted command line");
        const auto h_spec0 = fnx::pf_parse_cli_snap_hints(toks, nullptr);
        check(h_spec0.serve_mode && h_spec0.lanes == 4 && h_spec0.spec == 0 && h_spec0.lookup == 0,
              "V3-01: parse --serve --batch 4 --spec 0 --lookup 0");
        const auto h_df2 = fnx::pf_parse_cli_snap_hints({"omnitp", "--serve", "--lookup", "0"}, "dflash2");
        check(h_df2.serve_mode && h_df2.is_df2 && h_df2.lookup == 0, "V3-01: parse FNX_DRAFT=dflash2");

        // Rollback row bounds across modes
        check(fnx::pf_max_rollback_rows(1, 0, 0, false, true, 16) == 0, "V3-01: 1-lane --spec 0 -> 0 rollback rows");
        check(fnx::pf_max_rollback_rows(4, 0, 0, false, true, 16) == 0, "V3-01: 4-lane --spec 0 -> 0 rollback rows");
        check(fnx::pf_max_rollback_rows(1, 6, 0, false, true, 16) == 8, "V3-01: 1-lane MTP (--spec 6 --lookup 0) -> 8 rows");
        check(fnx::pf_max_rollback_rows(1, -1, 0, true, true, 16) == 8, "V3-01: 1-lane DF2 (--lookup 0) -> 8 rows");
        check(fnx::pf_max_rollback_rows(1, 6, 8, false, true, 16) == 9, "V3-01: 1-lane --lookup 8 keeps absorber row -> 9 rows");
        check(fnx::pf_max_rollback_rows(1, 6, 15, false, true, 16) == 15, "V3-01: 1-lane --lookup 15 -> 15 rows");
        check(fnx::pf_max_rollback_rows(2, 6, 0, true, true, 16) == 15, "V3-01: batch>1 speculative -> MAXT-1 (15) floor");
        check(fnx::pf_max_rollback_rows(1, -1, -1, false, false, 16) == 15, "V3-01: raw driver without --spec -> MAXT-1 floor");

        // Flash-Next TP2 (row = 54 MiB, full = 810 MiB) & Qwen4-35B TP2 (row = 30 MiB, full = 450 MiB) snap_block trim
        const size_t fnx_row = 54 * MiB, fnx_full = 15 * fnx_row;
        const auto g_fnx = fnx::pf_default_borrow_geom(2048, false, 2, 65536);
        const size_t fnx_borrow = fnx::pf_prefill_borrow_bytes(g_fnx, fnx_full);
        check(fnx_borrow >= 400 * MiB && fnx_borrow <= 490 * MiB, "V3-01: Flash-Next 2048-row prefill borrow ~475 MiB");
        const size_t fnx_trim_spec0 = fnx::pf_snap_trim_bytes(fnx_full, fnx_row, fnx_borrow, 0, true, true);
        const size_t fnx_trim_mtp1 = fnx::pf_snap_trim_bytes(fnx_full, fnx_row, fnx_borrow, 8, true, true);
        const size_t fnx_trim_off = fnx::pf_snap_trim_bytes(fnx_full, fnx_row, fnx_borrow, 0, false, true);
        const size_t fnx_rb_only = fnx::pf_snap_trim_bytes(fnx_full, fnx_row, 0, 8, true, true);
        check(fnx_trim_spec0 == 16 * fnx_row && fnx_trim_mtp1 == fnx_trim_spec0 && fnx_rb_only == fnx_trim_spec0,
              "SNAP_TRIM: warm verify needs 16 physical rows even for spec 0");
        check(fnx_trim_off == fnx_full, "V3-01: FNX_SNAP_TRIM=0 keeps full 810 MiB");

        const size_t q4_row = 30 * MiB, q4_full = 15 * q4_row;
        const auto g_q4 = fnx::pf_default_borrow_geom(2048, true, 2, 65536);
        const size_t q4_borrow = fnx::pf_prefill_borrow_bytes(g_q4, q4_full);
        const size_t q4_trim_spec0 = fnx::pf_snap_trim_bytes(q4_full, q4_row, q4_borrow, 0, true, true);
        check(q4_trim_spec0 == 16 * q4_row, "SNAP_TRIM: Qwen4 warm verify floor");

        // Resident Pf convergence to 2048x2 (594 MiB) & Q2_0 1-4 lane 100% residency check
        const auto cap_2 = fnx::pf_cap_fnx_resident_pick({4096, 4, 2110}, 2048, 2, false);
        const auto cap_4 = fnx::pf_cap_fnx_resident_pick({4096, 4, 2110}, 2048, 4, false);
        const auto keep_small = fnx::pf_cap_fnx_resident_pick({1024, 4, 454}, 2048, 2, false);
        check(cap_2.rows == 2048 && cap_2.pass == 2 && cap_2.mib == 594, "V3-01: cap resident Pf to 2048 x 2 (594 MiB)");
        check(cap_4.rows == 2048 && cap_4.pass == 4 && cap_4.mib == 874, "V3-01: FNX_PF_Q2_MAX_PASS=4 allows 2048 x 4");
        check(keep_small.rows == 1024 && keep_small.pass == 4, "V3-01: smaller pick preserved");

        const size_t wddm_free = 21200 * MiB, q2_exp_card = 16200 * MiB;
        const size_t slim_non_exp_4l = (2920 + (1150 - 335) + 594 + 384 + 3 * 38 + 64) * MiB; // 4-lane --spec 0 after trim + 2048x2
        check(fnx::pf_q2_dynamic_ram_gib(wddm_free, q2_exp_card, slim_non_exp_4l, 2) == 0.0,
              "V3-01: Q2_0 4-lane after snap_block trim + 2048x2 reaches 100.00% residency (ram_gib == 0)");
    }

    // 10. V3-02: Micro stage-borrow suppression, Q8 own-KV page guard, coldest-slot D2D relocation & prompt-hot refill
    {
        // Micro-borrow threshold checks
        check(fnx::pf_skip_micro_stage_borrow(true, true, 256, 32 * MiB, 4096), "V3-02: total_cold == 256 skips borrow");
        check(!fnx::pf_skip_micro_stage_borrow(true, true, 257, 32 * MiB, 4096), "V3-02: total_cold == 257 & 32MiB & 4096 borrows");
        check(fnx::pf_skip_micro_stage_borrow(true, true, 500, 16 * MiB, 4096), "V3-02: max_layer_cold <= 16 MiB skips borrow");
        check(fnx::pf_skip_micro_stage_borrow(true, true, 500, 32 * MiB, 2047), "V3-02: rows < 2048 (e.g. 512 interleaved) skips borrow");
        check(!fnx::pf_skip_micro_stage_borrow(true, false, 10, 1 * MiB, 512), "V3-02: !arena_full does not trigger full-arena micro guard");
        check(!fnx::pf_skip_micro_stage_borrow(false, true, 10, 1 * MiB, 512), "V3-02: FNX_Q8_KV_GUARD=0 disables micro guard");

        // Multi-lane full-resident own-KV page guard
        check(fnx::pf_q8_kv_guard_own_pages(true, true, true, 1, 2, 342, 4096, 192) == 3,
              "V3-02: 1-lane full-resident keeps base extra_pages+1");
        check(fnx::pf_q8_kv_guard_own_pages(true, true, false, 4, 5, 342, 4096, 192) == 6,
              "V3-02: partial-resident 4-lane keeps base extra_pages+1");
        const int guarded_4l = fnx::pf_q8_kv_guard_own_pages(true, true, true, 4, 5, 342, 4096, 192);
        check(guarded_4l == 5 + 4 * 23, "V3-02: 4-lane full-resident protects 23 pages/lane + extra_pages");
        check(fnx::pf_q8_kv_guard_own_pages(true, true, true, 4, 5, 40, 4096, 192) == 40,
              "V3-02: own-KV guard clamps at n_pages");

        // Coldest-slot D2D relocation: prefix [0, 3) holds 2 hot experts (slots 0, 2) and 1 cold expert (slot 1);
        // tail [3, 6) holds 2 cold experts (slots 4, 5) and 1 hot expert (slot 3).
        const int owner[6] = {0, 1, 2, 3, 4, 5};
        const unsigned char ref[6] = {1, 0, 1, 1, 0, 0};
        const double score[6] = {90.0, 2.0, 80.0, 70.0, 1.0, 3.0};
        std::vector<std::pair<int, int>> moves;
        fnx::pf_build_cold_relocations(0, 3, 6, 0, owner, ref, score, 6, moves);
        check(moves.size() == 2, "V3-02: 2 hot prefix slots rescued into 2 cold tail victims");
        check(moves[0].first == 0 && moves[1].first == 2, "V3-02: hot slots 0 and 2 selected for rescue");
        check((moves[0].second == 4 && moves[1].second == 5) || (moves[0].second == 5 && moves[1].second == 4),
              "V3-02: cold tail slots 4 and 5 chosen as eviction victims");

        // Prompt-hot + static refill ranking on !arena_full (fixes empty-slot leak on release)
        constexpr int RL = 2, RE = 4, RTOT = RL * RE;
        const int r_slot_of[RTOT] = {0, -1, -1, -1,  10, -1, -1, -1}; // 3 missing in layer 0 (arena_pool=0), 3 in layer 1 (pool 1)
        const int r_pool_of[RL] = {0, 1};
        const size_t r_eb[RL] = {1024, 1024};
        const double r_static[RTOT] = {0.5 / 1024.0, 0.01 / 1024.0, 0.20 / 1024.0, 0.05 / 1024.0,
                                       0.5 / 1024.0, 0.99 / 1024.0, 0.99 / 1024.0, 0.99 / 1024.0};
        const int r_hits[RTOT] =      {0, 400, 0, 10,  0, 30, 30, 30};
        // Only layer 0 belongs to arena_pool=0: candidates are ids 1, 2, 3.
        // id 1 has high prompt_hits (400/500 = 0.80/1024), id 2 has higher static (0.20/1024), id 3 is lowest.
        const auto picked = fnx::pf_select_refill_experts(RL, RE, r_slot_of, r_pool_of, 0, r_eb, r_static, r_hits, 1.0, 2);
        check(picked.size() == 2, "V3-02: selects 2 missing arena_pool experts even when !arena_full");
        check(picked[1] == 1 && picked[0] == 2,
              "V3-02: prompt-hot id 1 beats static id 2 and sits at higher slot (hottest last)");
    }

    // 11. V3-03: Dynamic 8K/16K pass borrow (2 -> 4 / 6 / 8) and 128K tight-KV fallback to 2
    {
        const size_t one_extra = fnx::pf_extra_pass_chunk_bytes(2048, 10240, 2560, 4, 16, true, false);
        check(one_extra >= 140 * MiB && one_extra <= 141 * MiB, "V3-03: 1 extra 2048-row HCS chunk ~140 MiB");
        check(2 * one_extra >= 280 * MiB && 2 * one_extra <= 281 * MiB, "V3-03: pass_cur=4 borrows +280 MiB/card");
        check(4 * one_extra >= 560 * MiB && 4 * one_extra <= 562 * MiB, "V3-03: pass_cur=6 borrows +560 MiB/card");
        check(6 * one_extra >= 840 * MiB && 6 * one_extra <= 843 * MiB, "V3-03: pass_cur=8 borrows +840 MiB/card");

        // Roomy Q2_0 100%-resident arena: 4000 slots of 2 MiB (8 GiB), window_keep = 320 slots
        constexpr int DL = 4, DE = 64, DTOT = DL * DE;
        const size_t dsb = 2 * MiB;
        int d_pool_of[DL] = {0, 0, 0, 0};
        size_t d_eb[DL] = {dsb, dsb, dsb, dsb};
        std::vector<int> d_slots(DTOT);
        for (int i = 0; i < DTOT; ++i) d_slots[i] = 1000 + i; // all 100% resident in arena_pool 0

        const size_t extra4 = fnx::pf_extra_pass_chunk_bytes(4096, 10240, 2560, 4, 16, true, false);
        auto plan4 = [&](size_t rem, int cap, int limit = 0) {
            return fnx::pf_plan_dyn_pass_borrow(rem, 1, cap, 4096, limit, true, DL, DE, d_slots.data(), d_pool_of,
                                                d_eb, 0, 0, 4000, dsb, 0, 128, extra4, 512 * MiB, 0, 320);
        };
        for (size_t rem : {0, 4095, 4096}) {
            const auto short_plan = plan4(rem, 8);
            check(short_plan.pass_cur == 1 && short_plan.to == short_plan.from, "4K: no dynamic slots");
        }
        check(plan4(16383, 8).pass_cur == 4 && plan4(16383, 8).extra_chunk_bytes == 3 * extra4 &&
              plan4(16383, 3).pass_cur == 3 && plan4(16383, 2).pass_cur == 2, "4K: try 4/3/2 chunks");
        check(plan4(4097, 8).pass_cur == 2 && plan4(8193, 8).pass_cur == 3 &&
              plan4(16383, 8, 8192).pass_cur == 1, "4K: respect prompt size and explicit row limit");

        const auto p_4k = fnx::pf_plan_dyn_pass_borrow(4096, 2, 8, 2048, 0, true, DL, DE, d_slots.data(), d_pool_of,
                                                       d_eb, 0, 0, 4000, dsb, 0, 32, one_extra, 512 * MiB, 0, 320);
        const auto p_8k = fnx::pf_plan_dyn_pass_borrow(8192, 2, 8, 2048, 0, true, DL, DE, d_slots.data(), d_pool_of,
                                                       d_eb, 0, 0, 4000, dsb, 0, 64, one_extra, 512 * MiB, 0, 320);
        const auto p_12k = fnx::pf_plan_dyn_pass_borrow(12288, 2, 8, 2048, 0, true, DL, DE, d_slots.data(), d_pool_of,
                                                        d_eb, 0, 0, 4000, dsb, 0, 96, one_extra, 512 * MiB, 0, 320);
        const auto p_16k = fnx::pf_plan_dyn_pass_borrow(16384, 2, 8, 2048, 0, true, DL, DE, d_slots.data(), d_pool_of,
                                                        d_eb, 0, 0, 4000, dsb, 0, 128, one_extra, 512 * MiB, 0, 320);
        check(p_4k.pass_cur == 2 && p_4k.extra_chunk_bytes == 0, "V3-03: nt <= 4096 stays at pass_cur = 2 (0 extra borrow)");
        check(p_8k.pass_cur == 4 && p_8k.stage_from > p_8k.from &&
              (size_t) (p_8k.stage_from - p_8k.from) * dsb >= 2 * one_extra,
              "V3-03: 4096 < nt <= 8192 expands to pass_cur = 4 (+280 MiB whole-slot aligned)");
        check(p_12k.pass_cur == 6 && (size_t) (p_12k.stage_from - p_12k.from) * dsb >= 4 * one_extra,
              "V3-03: 8192 < nt <= 12288 expands to pass_cur = 6 (+560 MiB)");
        check(p_16k.pass_cur == 8 && (size_t) (p_16k.stage_from - p_16k.from) * dsb >= 6 * one_extra,
              "V3-03: nt > 12288 with roomy arena expands to pass_cur = 8 (+840 MiB)");

        // 100%-resident arena whose prefix experts [0, DTOT) sit right at [0, 256): borrowing chunks evicts some experts,
        // and pf_plan_dyn_pass_borrow automatically adds stage_bytes > 0 so evicted experts still DMA-stage cleanly.
        std::vector<int> prefix_slots(DTOT);
        for (int i = 0; i < DTOT; ++i) prefix_slots[i] = i;
        const auto p_8k_evict = fnx::pf_plan_dyn_pass_borrow(8192, 2, 8, 2048, 0, true, DL, DE, prefix_slots.data(), d_pool_of,
                                                             d_eb, 0, 0, 4000, dsb, 0, 64, one_extra, 512 * MiB, 0, 320);
        check(p_8k_evict.pass_cur == 4 && p_8k_evict.stage_bytes > 0 && p_8k_evict.to > p_8k_evict.stage_from,
              "V3-03: dynamic chunk borrow auto-budgets stage_bytes for temporarily evicted experts");

        // 128K extreme context: K/V lends 3550 of 4000 slots (only 450 slots left above future K/V watermark) -> falls back to 2
        const auto p_128k = fnx::pf_plan_dyn_pass_borrow(16384, 2, 8, 2048, 0, true, DL, DE, d_slots.data(), d_pool_of,
                                                         d_eb, 0, 0, 4000, dsb, 3200, 3550, one_extra, 512 * MiB, 0, 320);
        check(p_128k.pass_cur == 2 && p_128k.extra_chunk_bytes == 0,
              "V3-03: 128K high-KV pressure automatically falls back to pass_cur = 2");
    }

    // 12. V3-04: Two-stage lookahead cold-expert prefetch split (Top-70% static + 30% hit tail)
    {
        constexpr int LE = 20;
        int l_slots[LE];
        double l_score[LE];
        for (int e = 0; e < LE; ++e) {
            l_slots[e] = (e < 10) ? e : -1; // 10 resident [0..9], 10 cold [10..19]
            l_score[e] = (double) (e * 10); // cold experts 19, 18, ..., 10 descending by score
        }
        bool pre_mask[LE] = {}, tail_mask[LE] = {};
        const auto sp70 = fnx::pf_plan_lookahead_split(LE, l_slots, l_score, 10, 70, pre_mask, tail_mask);
        check(sp70.n_ram == 10 && sp70.n_pre == 7 && sp70.n_tail_cand == 3 && sp70.avail_tail == 3,
              "V3-04: 10 cold experts @ 70% splits into 7 lookahead + 3 tail candidates");
        for (int e = 0; e < 10; ++e) check(!pre_mask[e] && !tail_mask[e], "V3-04: resident experts excluded from both stages");
        for (int e = 13; e < 20; ++e) check(pre_mask[e] && !tail_mask[e], "V3-04: top-7 cold experts [13..19] in Stage-1 lookahead");
        for (int e = 10; e < 13; ++e) check(!pre_mask[e] && tail_mask[e], "V3-04: bottom-3 cold experts [10..12] in Stage-2 tail");

        // Stage overflow cap: max_fit = 5 < 7 caps Stage-1 at 5 with 0 tail slots remaining
        const auto sp_cap = fnx::pf_plan_lookahead_split(LE, l_slots, l_score, 5, 70, pre_mask, tail_mask);
        check(sp_cap.n_pre == 5 && sp_cap.n_tail_cand == 5 && sp_cap.avail_tail == 0,
              "V3-04: stage capacity overflow caps Stage-1 lookahead at max_fit");
    }

    std::printf("pf_pick_test: %s (%d failures)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}

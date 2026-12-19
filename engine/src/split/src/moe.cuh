// The routed experts in three launches (included by kernels.cu, after k_mmvq's helpers):
//   router + route: the logits, top-10 per token, their weights, and the job list (one job per distinct expert);
//   gate|up: every job's stacked [gate; up] rows for its tokens;
//   down: each block makes its job's silu(gate) * up rows as q8_1 in shared memory, then the down rows.
// Output rows: pair t*TOPK+k. The shared expert runs beside them as dense launches into rows T*TOPK+t; the weighted
// sum happens in the ring.
namespace {

// The router and the routing in one launch. logits rows of NEXP + 1: the router's, then the shared expert's gate,
// a warp per row. The last block to finish selects each token's top 10 by logit (softmax is monotonic; ties: the lower
// index), a warp per token, the weights the selected softmax renormalized (exp(l - l_max) over the ten), and builds
// the jobs; with an ExpertCache (ec.n_slots) its first warp then plans the layer's slots (cache_plan).
constexpr int RR_THREADS = 256, RR_WPR = 2, RR_ROWS = RR_THREADS / 32 / RR_WPR;   // two warps per logit row

// Job rows are appended by atomicAdd and need not be in token order.
__device__ __forceinline__ bool cache_admit(const Job& job, unsigned verified) {
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B
    return cold_policy::keep_job(job, uint16_t(verified));
#else
    for (int i = 0; i < job.n; ++i)
        if ((verified >> job.y[i]) & 1u) return true;
    return false;
#endif
}

// One warp pins this layer's hits before assigning its misses. CLOCK skips pinned and lent slots,
// ages the slots it passes, and takes the first with zero heat. The legacy mode uses refs 0/1/2.
// A miss enters at heat one; repeated hits can retain up to three passes of protection.
template <bool Stats = false, bool Selective = false, bool Probation = false>
__device__ void cache_plan(const Job* jobs, int nj, int layer, const ExpertCache& ec, int* list,
                           unsigned long long* stats = nullptr, unsigned verified = ~0u, const unsigned* rejected = nullptr) {
    const int lane = threadIdx.x & 31, base = layer * NEXP, p = ec.pool_of[layer], lent = ec.lent[p];
    // an arena's pools hold every expert until it lends, and then only its own pool's experts can be missing
    if (ec.arena_full && (p != ec.arena_pool || lent == 0)) {
        if (lane == 0) {
            list[0] = 0;
            if constexpr (Stats) atomicAdd(&stats[0], (unsigned long long) nj);
        }
        return;
    }
    const int s0 = ec.s0[p] + lent, n = ec.n[p] - lent;
    for (int j = lane; j < nj; j += 32)
        if (const int s = ec.slot_of[base + jobs[j].w]; s >= 0)
            ec.ref[s] = cache_pin(ec.ref[s], ec.hot_protect);
    __syncwarp();
    int hand = ec.hand[p] - s0, k = 0;   // within the slots not lent
    unsigned evictions = 0;
    if (hand < 0 || hand >= n) hand = 0;
    // the misses found 32 jobs at a time (a load each, side by side), then taken in job order
    for (int j0 = 0; j0 < nj; j0 += 32) {
        const int j = j0 + lane;
        bool missing = j < nj && ec.slot_of[base + jobs[j].w] < 0;
        if constexpr (Selective) {
            missing = missing && cache_admit(jobs[j], verified);
            if (rejected && ((rejected[j0 / 32] >> lane) & 1u)) missing = false;
        }
        unsigned miss = __ballot_sync(0xffffffffu, missing);
        while (miss) {
            const int job = j0 + __ffs(miss) - 1;
            const int g = base + jobs[job].w;
            miss &= miss - 1;
            int victim = -1;
            if constexpr (Probation) {
                // Look for zero heat across the entire pool before ageing any
                // hot entry. Skip the lent prefix and this window's pins.
                for (int i = 0; i < n; i += 32) {
                    const int idx = s0 + (hand + i + lane) % n;
                    const unsigned free = __ballot_sync(0xffffffffu, i + lane < n && ec.ref[idx] == 0);
                    if (free) {
                        victim = s0 + (hand + i + __ffs(free) - 1) % n;
                        hand = (victim - s0 + 1) % n;
                        break;
                    }
                }
            }
            while (victim < 0) {
                const int idx = s0 + (hand + lane) % n;
                const unsigned char r = ec.ref[idx];
                const unsigned free = __ballot_sync(0xffffffffu, r == 0);
                const int f = free ? __ffs(free) - 1 : 32;
                const unsigned char aged = cache_age(r, ec.hot_protect);
                if (lane < f && aged != r) ec.ref[idx] = aged;
                __syncwarp();
                if (free) victim = s0 + (hand + f) % n;
                hand = (hand + (free ? f + 1 : 32)) % n;
            }
            if (lane == 0) {
                if (const int o = ec.owner[victim]; o >= 0) {
                    if constexpr (Stats) ++evictions;
                    ec.slot_of[o] = -1;
                    ec.ep_gu[o] = ec.host_gu[o];
                    ec.ep_dn[o] = ec.host_dn[o];
                }
                ec.owner[victim] = g;
                ec.slot_of[g] = victim;
                ec.ref[victim] = cache_pin(0, ec.hot_protect);
                // 0x80 is a pin with zero heat. Unpin only after the last
                // allocation so two misses cannot share a DMA destination.
                if constexpr (Probation)
                    if (!cache_admit(jobs[job], verified)) ec.ref[victim] = 0x80;
                char* at = ec.pool[p] + (size_t) (victim - ec.s0[p]) * ec.slot_bytes[p];
                ec.ep_gu[g] = at;
                ec.ep_dn[g] = at + ec.dn_off[p];
                list[1 + k] = g;
            }
            ++k;
            __syncwarp();
        }
    }
    for (int j = lane; j < nj; j += 32) {
        const int slot = ec.slot_of[base + jobs[j].w];
        if constexpr (Selective) { if (slot < 0) continue; }  // direct host read
        unsigned char& r = ec.ref[slot];
        r = Probation && r == 0x80 ? 0 : cache_unpin(r, ec.hot_protect);
    }
    if (lane == 0) {
        ec.hand[p] = s0 + hand;
        list[0] = k;
        if constexpr (Stats) {
            atomicAdd(&stats[0], (unsigned long long) nj);
            atomicAdd(&stats[1], (unsigned long long) k);
            atomicAdd(&stats[2], (unsigned long long) evictions);
            atomicAdd(&stats[3], (unsigned long long) k * ec.slot_bytes[p]);
        }
    }
}

#if !FNX_HIP && (FNX_KPART == 0 || FNX_KPART == 8)
#if FNX_KPART == 0 && !FNX_Q4_35B && !FNX_27B
// The split module owns one decode stream per device. Reset history on a
// cache switch. All lanes see the pre-plan slots, including the CPU picks.
struct RecentLayer {
    unsigned recent_seen[16];
    unsigned step;
    const int* owner;
};
__device__ RecentLayer recent_layers[NL];
__device__ __forceinline__ unsigned filter_misses(const ExpertCache& ec, int layer, const Job* jobs,
        int nj, unsigned* rejected, bool two_hit, int limit) {
    static_assert(NEXP <= 512);
    const int lane = threadIdx.x;
    auto& state = recent_layers[layer];
    const unsigned step = state.owner == ec.slot_of ? state.step : 0;
    if (cold_policy::rotate(step) && lane < 16) state.recent_seen[lane] = 0;
    __syncwarp();
    if (!lane) {
        state.owner = ec.slot_of;
        state.step = step + 1;
    }
    int picks = 0, a = -1, b = -1;
    for (int base = 0; base < nj; base += 32) {
        const int j = base + lane;
        bool candidate = false;
        if (j < nj) {
            const int e = jobs[j].w;
            const int slot = ec.slot_of[layer * NEXP + e];
            const unsigned bit = 1u << (e & 31);
            const unsigned old = atomicOr(state.recent_seen + (e >> 5), bit);
            // Nonresident experts own no CLOCK reference. A cache hit
            // always remains on the GPU, even if its reference aged to 0.
            candidate = slot < 0 && cold_policy::first_miss(jobs[j].n, 0, old & bit);
        }
        const unsigned mask = __ballot_sync(0xffffffffu, candidate);
        unsigned todo = mask, chosen = 0;
        while (todo && cold_policy::take(picks, limit)) {
            const int e = jobs[base + __ffs(todo) - 1].w;
            if (!picks++) a = e; else b = e;
            chosen |= todo & -todo;
            todo &= todo - 1;
        }
        if (!lane) rejected[base / 32] = two_hit ? mask : chosen;
    }
    __syncwarp();
    return cold_policy::selection(a, b);
}
#endif
// An explicit plan when the router cannot decide the policy itself. Classify
// against the pre-plan slot table, before any miss is assigned a new slot.
// Scratch = [CPU active, hits, misses] followed by four P-element Job arrays.
__device__ __forceinline__ void plan_jobs(const ExpertCache& ec, int layer, int* list, const Job* gu,
        const Job* dn, const int* njobs, int pairs, int* scratch, bool cpu, bool automatic, bool overlap,
        bool protect, bool probation, const int* const* lanes, const int* first, const int* row_pos, unsigned long long* stats,
        bool two_hit = false, int hybrid = 0) {
    const int lane = threadIdx.x, nj = *njobs;
#if FNX_CPU_COLD_BUILD
    if (automatic) {
        const int lent = ec.arena_pool < 0 ? 0 : ec.lent[ec.arena_pool];
        cpu = cold_below_threshold(ec.n_slots - lent, NL * NEXP);
    }
#endif
    // step() has an independent request in every row. verify_rows() points
    // lane controls at row_pos and supplies all segment starts (zero padded).
    const unsigned* rejected = nullptr;
    unsigned selected = 0;
#if !FNX_Q4_35B && !FNX_27B
    const uint16_t anchor_row_mask = (protect || probation)
            ? cold_policy::anchors(pairs / TOPK, lanes != nullptr,
                    first && row_pos && lanes && lanes[0] == row_pos ? first : nullptr)
            : 0xffffu;
    unsigned verified = anchor_row_mask;
#if FNX_KPART == 0
    __shared__ unsigned skip[(MAXT * TOPK + 31) / 32];
    if (two_hit || hybrid) {
        selected = filter_misses(ec, layer, gu, nj, skip, two_hit, cpu ? hybrid : 0);
        rejected = skip;
        if (hybrid) cpu = false; // CPU has an explicit list. CLOCK still handles the rest.
    }
#endif
#else
    unsigned verified = ~0u;
    if (protect || probation) {
        if (!lanes) verified = 1u;
        else if (first && row_pos && lanes[0] == row_pos) {
            verified = 1u;
            for (int i = 0; i < pairs / TOPK; ++i) verified |= 1u << first[i];
        }
    }
#endif
    // A target-only batch must keep its regular CPU-vs-GPU policy.
    const unsigned all = (1u << (pairs / TOPK)) - 1u;
    protect = protect && (verified & all) != all;
    probation = probation && !protect && !cpu && (verified & all) != all;
    if (!protect && !probation) verified = ~0u;
    if (!lane) scratch[0] = cpu ? 1 : int(selected);
    if (overlap) {
        Job* hot = reinterpret_cast<Job*>(scratch + 3);
        Job* cold = hot + pairs;
        int hits = 0, misses = 0;
        for (int base = 0; base < nj; base += 32) {
            const int j = base + lane;
            const bool hit = j < nj && ec.slot_of[layer * NEXP + gu[j].w] >= 0;
            // When CPU routing is active, only admitted verified misses
            // belong on the second GPU stream. Other misses go to the CPU.
            bool copy = j < nj && !hit && (!cpu || (protect && cache_admit(gu[j], verified)));
#if !FNX_Q4_35B && !FNX_27B
            if (copy && selected && cold_policy::selected(selected, gu[j].w)) copy = false;
            if (cpu && rejected && ((rejected[base / 32] >> lane) & 1u)) copy = false;
#endif
            const unsigned h = __ballot_sync(0xffffffffu, hit);
            const unsigned c = __ballot_sync(0xffffffffu, copy);
            if (hit || copy) {
                const int index = (hit ? hits : misses) + __popc((hit ? h : c) & ((1u << lane) - 1));
                Job* dst = (hit ? hot : cold) + index;
                *dst = gu[j];
                dst[2 * pairs] = dn[j];
            }
            hits += __popc(h);
            misses += __popc(c);
        }
        if (!lane) scratch[1] = hits, scratch[2] = misses;
        __syncwarp();
    }
    if (cpu && !protect) {
        if (!lane) list[0] = 0;
    }
#if !FNX_Q4_35B && !FNX_27B
    else if (probation && !rejected) {
        if (stats) cache_plan<true, false, true>(gu, nj, layer, ec, list, stats, verified);
        else cache_plan<false, false, true>(gu, nj, layer, ec, list, nullptr, verified);
    }
#endif
    else if (stats) cache_plan<true, true>(gu, nj, layer, ec, list, stats, verified, rejected);
    else cache_plan<false, true>(gu, nj, layer, ec, list, nullptr, verified, rejected);
}
#endif

#if !FNX_HIP && FNX_KPART == 0
__global__ void __launch_bounds__(32) k_moe_split_plan(ExpertCache ec, int layer, int* list, const Job* gu,
        const Job* dn, const int* njobs, int pairs, int* scratch, bool cpu, bool automatic, bool overlap,
        bool protect,
#if !FNX_Q4_35B && !FNX_27B
        bool probation, bool two_hit, int hybrid,
#endif
        const int* const* lanes, const int* first, const int* row_pos, unsigned long long* stats) {
#if FNX_Q4_35B || FNX_27B
    constexpr bool probation = false, two_hit = false;
    constexpr int hybrid = 0;
#endif
    plan_jobs(ec, layer, list, gu, dn, njobs, pairs, scratch, cpu, automatic, overlap, protect, probation,
              lanes, first, row_pos, stats, two_hit, hybrid);
}

// A captured graph must not read the miss count back on the host. Bound
// launch dimensions by the window, then size the active grid on each replay.
// Stripe blocks across copies, with a separate stride for each expert.
template<int Phase = 0>
__global__ void __launch_bounds__(256) k_cache_copy_split(ExpertCache ec, int p, const int* list) {
    const int n = list[0];
    const int blocks = min(int(gridDim.x), 32 * n);
    if (int(blockIdx.x) >= blocks) return;
    const int k = blockIdx.x % n, g = list[1 + k];
    const size_t start = (blockIdx.x / n) * blockDim.x + threadIdx.x;
    const size_t stride = ((blocks - 1 - k) / n + 1) * blockDim.x;
    const size_t gu = ec.dn_off[p] / sizeof(uint4), total = ec.slot_bytes[p] / sizeof(uint4);
    auto* dst = reinterpret_cast<uint4*>(ec.pool[p] + size_t(ec.slot_of[g] - ec.s0[p]) * ec.slot_bytes[p]);
    const auto* src_gu = reinterpret_cast<const uint4*>(ec.host_gu[g]);
    const auto* src_dn = reinterpret_cast<const uint4*>(ec.host_dn[g]);
    for (size_t i = start + (Phase == 2 ? gu : 0); i < (Phase == 1 ? gu : total); i += stride) dst[i] = i < gu ? src_gu[i] : src_dn[i - gu];
}
#endif

#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_KPART == 8
template <int T, bool Plan = false>
#else
template <int T>
#endif
__global__ void __launch_bounds__(RR_THREADS) k_router_route(const float* __restrict__ W, const float* __restrict__ x,
                                                            float* __restrict__ logits, int* __restrict__ topi,
                                                            float* __restrict__ topw, Job* __restrict__ gu, Job* __restrict__ dn,
                                                            int* __restrict__ njobs, unsigned* __restrict__ counter,
                                                            const ExpertCache ec, int layer, int* list, const ShexpUp su
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_KPART == 8
                                                            , DecodeCachePlan extra
#endif
                                                            ) {
    static_assert(RR_THREADS == Q8S_THREADS, "the shared expert's q8s blocks in the router's launch");
    constexpr int NC = N / 4 / 32 / RR_WPR, L = NEXP + 1;   // float4 chunks per lane
    const int nrr = (int) gridDim.x - su.blocks;              // the router's own blocks; the shared expert's after them
    if ((int) blockIdx.x >= nrr) {
        const int bx = blockIdx.x - nrr;
        constexpr int TT = 3;
        if constexpr (T <= TT) {
            shexp_up_block<T>(su, bx);
        } else {
            // Limit the number of live activation values while retaining the column reduction of each token.
            ShexpUp tile = su;
#pragma unroll 1
            for (int t = 0; t + TT <= T; t += TT) {
                shexp_up_block<TT>(tile, bx);
                tile.y += (size_t) TT * (su.cols / 32);
                if (tile.tq) {
                    tile.tq += (size_t) TT * su.cols;
                    tile.td += (size_t) TT * (su.cols / 32);
                }
                tile.w.out[0] += (size_t) TT * su.w.stride[0];
            }
            if constexpr (T % TT != 0) shexp_up_block<T % TT>(tile, bx);
        }
        return;
    }
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, rw = warp / RR_WPR, half = warp % RR_WPR;
    const int row = blockIdx.x * RR_ROWS + rw;
    __shared__ float rsum[T][RR_THREADS / 32];
    if (row < L) {
        const float4* w4 = reinterpret_cast<const float4*>(W + (size_t) row * N) + half * NC * 32;
        float sums[T] = {};
        // Share each weight vector across the tokens. Keep only one column step's weights
        // live at a time, and accumulate each token's dot product in the original order.
#pragma unroll 1
        for (int i = 0; i < NC; ++i) {
            const float4 w = __ldg(w4 + i * 32 + lane);
            const float4* x4 = reinterpret_cast<const float4*>(x) + (half * NC + i) * 32 + lane;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 b = x4[(size_t) t * (N / 4)];
                sums[t] += w.x * b.x + w.y * b.y + w.z * b.z + w.w * b.w;
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float sum = wsum(sums[t]);
            if (lane == 0) rsum[t][warp] = sum;
        }
    }
    __syncthreads();
    for (int q = e; q < T * RR_ROWS; q += RR_THREADS) {
        const int t = q / RR_ROWS, r = q % RR_ROWS, lrow = blockIdx.x * RR_ROWS + r;
        if (lrow < L) logits[(size_t) t * L + lrow] = rsum[t][r * RR_WPR] + rsum[t][r * RR_WPR + 1];
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (e == 0) last = atomicAdd(counter, 1u) == (unsigned) nrr - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    // top 10 per token: warp w takes tokens w, w + 8, ...; lane l holds experts l + 32 i
    __shared__ int ex[MAXT * TOPK];
    static_assert(T * TOPK < RR_THREADS, "a thread per pick and one more (the job count) below");
#pragma unroll 1
    for (int t = warp; t < T; t += RR_THREADS / 32) {
        float v[NEXP / 32];
#pragma unroll
        for (int i = 0; i < NEXP / 32; ++i) v[i] = __ldcg(logits + (size_t) t * L + lane + 32 * i);
        unsigned taken = 0;
        float top0 = 0.f, z = 0.f, wk = 0.f;
#pragma unroll 1
        for (int k = 0; k < TOPK; ++k) {
            float bv = -INFINITY;
            int bi = NEXP;
#pragma unroll
            for (int i = 0; i < NEXP / 32; ++i)
                if (!(taken >> i & 1u) && v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
            if (k == 0) top0 = bv;
            const float ek = __expf(bv - top0);
            z += ek;
            if (lane == k) {
                wk = ek;
                topi[t * TOPK + k] = bi;
                ex[t * TOPK + k] = bi;
            }
        }
        if (lane < TOPK) topw[t * TOPK + lane] = wk / z;
    }
    __syncthreads();
    // jobs: one per distinct expert, numbered in the order of each expert's first pick; a pair takes the next slot of
    // its expert's job (the order of a job's rows does not matter)
    constexpr int P = T * TOPK;
    __shared__ int firstpair[NEXP], slots[NEXP], jobof[NEXP];
    __shared__ unsigned char first[MAXT * TOPK];
    for (int x2 = e; x2 < NEXP; x2 += RR_THREADS) {
        firstpair[x2] = P;
        slots[x2] = 0;
    }
    __syncthreads();
    if (e < P) atomicMin(&firstpair[ex[e]], e);
    __syncthreads();
    if (e < P) first[e] = firstpair[ex[e]] == e;
    __syncthreads();
    if (e < P && first[e]) {
        int j = 0;
        for (int q = 0; q < e; ++q) j += first[q];
        jobof[ex[e]] = j;
        gu[j].w = dn[j].w = ex[e];
    }
    __syncthreads();
    if (e < P) {
        const int j = jobof[ex[e]], s = atomicAdd(&slots[ex[e]], 1);
        gu[j].y[s] = e / TOPK;
        gu[j].out[s] = dn[j].y[s] = dn[j].out[s] = e;
    }
    __syncthreads();
    if (e < P && first[e]) gu[jobof[ex[e]]].n = dn[jobof[ex[e]]].n = slots[ex[e]];
    __shared__ int nj;
    if (e == P) {
        int n = 0;
        for (int q = 0; q < P; ++q) n += first[q];
        njobs[0] = nj = n;
        *counter = 0u;
    }
    if (!ec.n_slots) return;
    __syncthreads();
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_KPART == 8
    if (Plan && extra.scratch) {
        if (!warp) plan_jobs(ec, layer, list, gu, dn, njobs, P, extra.scratch, false, false, extra.overlap,
                             extra.protect, extra.probation, extra.lanes, extra.first, extra.row_pos, extra.stats);
        return;
    }
#endif
    if (warp == 0) cache_plan(gu, nj, layer, ec, list);
}

// one thread's dot of U columns of a weight row (its unit `u`) with one q8_1 activation row
template <GgmlType type, int U>
__device__ __forceinline__ float unit_dot(const char* wrow, int u, const block_q8_1* y) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    float s = 0.f;
    if constexpr (type == T_Q2_0 && U == 32) {
        return vdot<type>(wrow, y + (u / 2) * 2, u / 2, (u % 2) * VDR_Q2_0);
    } else if constexpr (U % qk == 0) {
#pragma unroll
        for (int b = 0; b < U / qk; ++b) {
            const int kbx = u * (U / qk) + b;
#pragma unroll
            for (int i = 0; i < qi / vdr; ++i) s += vdot<type>(wrow, y + kbx * (qk / QK8_1), kbx, vdr * i);
        }
    } else {
        __trap();   // a type whose blocks are wider than the unit: the launcher refuses it
    }
    return s;
}

#include "moe_w.cuh"
#if !FNX_HIP && FNX_KPART == 2
#include "moe_k_dot.cuh"
#endif

// gate|up: rows [0, 2 * ffs) of each job [0, *njobs)
template <GgmlType TA, int G, int TT>
__global__ void __launch_bounds__(MMVQ_THREADS) k_moe_gu(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                       const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
    const char* wr = moe_expert(w, jb.w) + (size_t) r * w.row_a;
    if constexpr (native_low_quant<TA>) {
        native_job_rows<TA, G, TT>(wr, live, row, w.ncols, jb.n, y, jb.y, w.ncols / 32, jb.out, out, w.nrows);
    } else {
        float tmp[TT] = {};
        job_rows<TA, G, TT>(wr, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp);
        job_store<G, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
    }
}

// down: one block per (job, rows_per_block rows). The block first makes its tokens' h = silu(gate) * up (gu rows
// jb.y[j] of [gate (ffs) | up (ffs)]) as q8_1 in shared memory; thread (row, u) then dots its 32-column unit u of the
// row with each token's h, and the block sums a row's units into out row jb.out[j]
constexpr int DN_THREADS = 256, DN_U = 32, DN_MAXB = FF_CARD_MAX / 32 > 8 ? FF_CARD_MAX / 32 : 8;   // DN_MAXB: ffs / 32 on any card

// One window per card. Split streams must only touch the pair rows owned by their jobs.
__device__ block_q8_1 g_moe_hq[MAXT * TOPK][DN_MAXB];

// h = silu(gate) * up of pair row e of gu ([gate (ffs) | up (ffs)]) as q8_1, a warp per (pair, 32 columns)
__global__ void k_moe_h(const float* __restrict__ gu, int ffs, int npairs) {
    const int nb = ffs / DN_U, q = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (q >= npairs * nb) return;
    const int e = q / nb, b = q % nb;
    const float* g = gu + (size_t) e * 2 * ffs;
    const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
    const float amax = wmax(fabsf(xi)), sm = wsum(xi);
    const float d = amax / 127.0f;
    block_q8_1& h = g_moe_hq[e][b];
    h.qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    if (lane == 0) h.ds = make_half2(__float2half(d), __float2half(sm));
}

#if !FNX_HIP && FNX_KPART == 2
#if !FNX_Q4_35B && !FNX_27B
__global__ void k_moe_h_jobs(const float* gu, const Job* jobs, const int* njobs, int ffs) {
    if (blockIdx.x >= *njobs) return;
    const Job& job = jobs[blockIdx.x];
    const int nb = ffs / 32, lane = threadIdx.x % 32;
    for (int q = threadIdx.x / 32; q < job.n * nb; q += blockDim.x / 32) {
        const int e = job.y[q / nb], b = q % nb;
        const float* g = gu + (size_t)e * 2 * ffs + b * 32 + lane;
        const float x = silu_(g[0]) * g[ffs];
        const float amax = wmax(fabsf(x)), sum = wsum(x), d = amax / 127.f;
        block_q8_1& h = g_moe_hq[e][b];
        h.qs[lane] = amax == 0.f ? 0 : (int8_t)roundf(x / d);
        if (!lane) h.ds = make_half2(__float2half(d), __float2half(sum));
    }
}

// Q2_0 already computes one integer dot per 32 values. The original Q4_0 and
// IQ4_NL unit_dot rounds two half-blocks separately (VDR=2). Match the fast
// kernel's single scale and, for Q4_0, its single zero-point correction.
template <GgmlType TA>
__device__ __forceinline__ float down_dot32(const char* wr, int u, const block_q8_1* y) {
    if constexpr (TA == T_Q2_0) {
        return unit_dot<TA, 32>(wr, u, y);
    } else {
        using Block = std::conditional_t<TA == T_Q4_0, block_q4_0, block_iq4_nl>;
        const auto& w = reinterpret_cast<const Block*>(wr)[u];
        const auto& a = y[u];
        int dot = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned p = get_int_b2(w.qs, i);
            int2 v;
            if constexpr (TA == T_Q4_0) v = make_int2(p & 0x0f0f0f0f, (p >> 4) & 0x0f0f0f0f);
            else v = get_int_from_table_16(p, kvalues_iq4nl);
            dot = qd_dp4a(v.x, get_int_b4(a.qs, i), dot);
            dot = qd_dp4a(v.y, get_int_b4(a.qs, 4+i), dot);
        }
        const float scale = __half2float(w.d);
        if constexpr (TA == T_Q4_0) return scale * (dot * __low2float(a.ds) - 8.f * __high2float(a.ds));
        else return (scale * __low2float(a.ds)) * dot;
    }
}

// A single 320-column row has ten dots. Pack 25 rows per block instead
// of padding each to 16 lanes. Preserve the fast kernel's XOR 8,4,2,1 tree.
template <GgmlType TA>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_tree320(MoeW w, const Job* jobs, const int* njobs,
                                                                const float* gu, float* out) {
    if (blockIdx.y >= *njobs) return;
    constexpr int nb = 10, rows = DN_THREADS / nb;
    const Job& job = jobs[blockIdx.y];
    __shared__ block_q8_1 hq[nb];
    __shared__ float part[rows * nb];
    const int lane = threadIdx.x % 32;
    const float* g = gu + (size_t)job.y[0] * 640;
    for (int b = threadIdx.x / 32; b < nb; b += DN_THREADS / 32) {
        const float x = silu_(g[b * 32 + lane]) * g[320 + b * 32 + lane];
        const float amax = wmax(fabsf(x)), sum = wsum(x), d = amax / 127.f;
        hq[b].qs[lane] = amax == 0.f ? 0 : (int8_t)roundf(x / d);
        if (!lane) hq[b].ds = make_half2(__float2half(d), __float2half(sum));
    }
    __syncthreads();
    const int base = blockIdx.x * rows;
    const int row = base + threadIdx.x / nb;
    if (threadIdx.x < rows * nb && row < w.nrows) {
        const char* wr = moe_expert(w, job.w) + (size_t)row * w.row_a;
        part[threadIdx.x] = down_dot32<TA>(wr, threadIdx.x % nb, hq);
    }
    __syncthreads();
    if (threadIdx.x < rows && base + threadIdx.x < w.nrows) {
        const float* p = part + threadIdx.x * nb;
        const float even = ((p[0] + p[8]) + p[4]) + (p[2] + p[6]);
        const float odd = ((p[1] + p[9]) + p[5]) + (p[3] + p[7]);
        out[(size_t)job.out[0] * w.nrows + base + threadIdx.x] = even + odd;
    }
}
#endif
template <GgmlType TA, bool PRE>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_fast(MoeW w, const Job* jobs, const int* njobs,
                                                              const float* gu, float* out) {
    if (blockIdx.y >= *njobs) return;
    const Job& job = jobs[blockIdx.y];
    extern __shared__ __align__(4) unsigned char storage[];
    auto* hq = reinterpret_cast<block_q8_1*>(storage);
    const int nb = w.ncols / 32;
    if constexpr (PRE) {
        for (int i = threadIdx.x; i < job.n * nb * 9; i += DN_THREADS) {
            const int h = i / 9;
            reinterpret_cast<int*>(hq)[i] = reinterpret_cast<const int*>(&g_moe_hq[job.y[h/nb]][h%nb])[i%9];
        }
    } else {
        const int lane = threadIdx.x % 32;
        const float* g = gu + (size_t)job.y[0] * 2 * w.ncols;
        for (int b = threadIdx.x / 32; b < nb; b += DN_THREADS / 32) {
            const float x = silu_(g[b*32 + lane]) * g[w.ncols + b*32 + lane];
            const float amax = wmax(fabsf(x)), sum = wsum(x), d = amax / 127.f;
            hq[b].qs[lane] = amax == 0.f ? 0 : (int8_t) roundf(x / d);
            if (!lane) hq[b].ds = make_half2(__float2half(d), __float2half(sum));
        }
    }
    __syncthreads();
    constexpr int G = 16;
    const int row = blockIdx.x * (DN_THREADS/G) + threadIdx.x/G, u = threadIdx.x % G;
    const bool live = row < w.nrows && u < nb;
    float scale;
    int words[8];
    if (live) {
        const char* wr = moe_expert(w, job.w) + (size_t)row * w.row_a;
        if constexpr (TA == T_Q2_0) {
            const block_q8_1* sub = hq;
            int unused0, unused1;
            moe_k_group<TA>(wr, u/2, u%2, sub, words, scale, unused0, unused1);
        } else {
            using Block = std::conditional_t<TA == T_Q4_0, block_q4_0, block_iq4_nl>;
            const auto& w4 = reinterpret_cast<const Block*>(wr)[u];
            scale = __half2float(w4.d);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned packed = get_int_b2(w4.qs, i);
                if constexpr (TA == T_Q4_0) {
                    words[i] = packed & 0x0f0f0f0f;
                    words[4+i] = (packed >> 4) & 0x0f0f0f0f;
                } else {
                    const int2 v = get_int_from_table_16(packed, kvalues_iq4nl);
                    words[i] = v.x;
                    words[4+i] = v.y;
                }
            }
        }
    }
#pragma unroll 1
    for (int j = 0; j < (PRE ? job.n : 1); ++j) {
        float v = 0.f;
        if (live) {
            const block_q8_1& a = hq[j*nb + u];
            int dot = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = qd_dp4a(words[i], get_int_b4(a.qs, i), dot);
            if constexpr (TA == T_Q4_0) v = scale * (dot * __low2float(a.ds) - 8.f * __high2float(a.ds));
            else v = (scale * __low2float(a.ds)) * dot;
        }
        moe_k_store<G>(v, row < w.nrows, row, job.out[j], out, w.nrows);
    }
}
#endif

// PRE: the pairs' h made by k_moe_h (past 8 rows: kbench 16 rows 82.9 -> 70.7 us); else each block makes its own (the
// extra launch costs more than it saves: 5 rows 30.7 -> 31.7)
#if !FNX_Q4_35B && !FNX_27B && !FNX_HIP
template <GgmlType TA, bool PRE, bool TREE = false>
#else
template <GgmlType TA, bool PRE>
#endif
__global__ void __launch_bounds__(DN_THREADS) k_moe_down(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                        const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    __shared__ block_q8_1 hq[MAXT][DN_MAXB];
    extern __shared__ float dn_part[];   // [the window's T][DN_THREADS] (launched with that much): MAXT's would halve the
    float(*part)[DN_THREADS] = reinterpret_cast<float(*)[DN_THREADS]>(dn_part);   // blocks an SM holds
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int ffs = w.ncols, nb = ffs / DN_U, n = jb.n;
    if constexpr (PRE) {
        static_assert(sizeof(block_q8_1) == 36, "a q8_1 block is 9 words");
        for (int q = threadIdx.x; q < n * nb * 9; q += DN_THREADS) {
            const int jb9 = q / 9, j = jb9 / nb, b = jb9 % nb;
            reinterpret_cast<int*>(&hq[j][b])[q % 9] = reinterpret_cast<const int*>(&g_moe_hq[jb.y[j]][b])[q % 9];
        }
    } else {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int q = warp; q < n * nb; q += DN_THREADS / 32) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq[j][b].ds = make_half2(__float2half(d), __float2half(sm));
        }
    }
    __syncthreads();
#if !FNX_HIP && FNX_KPART == 2 && !FNX_Q4_35B && !FNX_27B
    if constexpr (TREE) {
        const int row = blockIdx.x * (DN_THREADS / 16) + threadIdx.x / 16, u = threadIdx.x % 16;
        const bool valid = row < w.nrows && u < nb;
        const char* wr = moe_expert(w, jb.w) + (size_t)(valid ? row : 0) * w.row_a;
        for (int j = 0; j < n; ++j) {
            const float v = valid ? down_dot32<TA>(wr, u, hq[j]) : 0.f;
            moe_k_store<16>(v, row < w.nrows, row, jb.out[j], out, w.nrows);
        }
        return;
    }
#endif
    const int rpb = DN_THREADS / nb, r = threadIdx.x / nb, u = threadIdx.x % nb;
    const int row = blockIdx.x * rpb + r;
    const bool live = r < rpb && row < w.nrows;
    if (live) {
        const char* wr = moe_expert(w, jb.w) + (size_t) row * w.row_a;
        for (int j = 0; j < n; ++j) part[j][threadIdx.x] = unit_dot<TA, DN_U>(wr, u, hq[j]);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n * rpb; e += DN_THREADS) {
        const int j = e / rpb, rr = e % rpb, orow = blockIdx.x * rpb + rr;
        if (orow >= w.nrows) continue;
        float s = 0.f;
        for (int k = 0; k < nb; ++k) s += part[j][rr * nb + k];
        out[(size_t) jb.out[j] * w.nrows + orow] = s;
    }
}

template <GgmlType type> constexpr int per_block_of() { return qtraits<type>::qi / vdr_of<type>(); }
template <GgmlType type> constexpr bool down_shape_ok(int cols) {
    return cols > 0 && cols % qtraits<type>::qk == 0 && cols % DN_U == 0 && cols / DN_U <= DN_MAXB &&
           (type == T_Q2_0 || DN_U % qtraits<type>::qk == 0);
}

// lanes per row: enough to keep every block of a row busy (as mmvq picks them)
template <GgmlType TA> int moe_g(int ncols) {
    constexpr int pa = per_block_of<TA>();
    const int lanes = (ncols / qtraits<TA>::qk) * pa;
    int G = pa;
    while (G < lanes && G < 32) G *= 2;
    return G;
}

// k_moe_gu for BigJobs: the job's pairs MAXT at a time through the row
template <GgmlType TA, int G>
__global__ void __launch_bounds__(MMVQ_THREADS) k_moe_gu_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                           const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    load_bigjob(jb, jobs + ji);
    const int row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
    if constexpr (native_low_quant<TA>) {
        const char* wr = moe_expert(w, jb.w) + (size_t) r * w.row_a;
        native_job_rows<TA, G, 4>(wr, live, row, w.ncols, jb.n, y, jb.y, w.ncols / 32, jb.out, out, w.nrows);
    } else {
#pragma unroll 1
        for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
            const int nb = min(MAXT, jb.n - b0);
            float tmp[MAXT] = {};
            job_rows<TA, G, MAXT>(moe_expert(w, jb.w) + (size_t) r * w.row_a, live, w.ncols, nb, y, jb.y + b0, w.ncols / 32, tmp);
            job_store<G>(tmp, nb, live, row, jb.out + b0, out, w.nrows);
        }
    }
}

// k_moe_down for BigJobs: per MAXT pairs, their h into shared memory, the dots, the sums
template <GgmlType TA>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                            const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    __shared__ block_q8_1 hq[MAXT][DN_MAXB];
    __shared__ float part[MAXT][DN_THREADS];
    load_bigjob(jb, jobs + ji);
    const int ffs = w.ncols, nb = ffs / DN_U, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rpb = DN_THREADS / nb, r = threadIdx.x / nb, u = threadIdx.x % nb;
    const int row = blockIdx.x * rpb + r;
    const bool live = r < rpb && row < w.nrows;
    const char* wr = moe_expert(w, jb.w) + (size_t) (live ? row : 0) * w.row_a;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int n = min(MAXT, jb.n - b0);
        for (int q = warp; q < n * nb; q += DN_THREADS / 32) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[b0 + j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq[j][b].ds = make_half2(__float2half(d), __float2half(sm));
        }
        __syncthreads();
        if (live)
            for (int j = 0; j < n; ++j) part[j][threadIdx.x] = unit_dot<TA, DN_U>(wr, u, hq[j]);
        __syncthreads();
        for (int e = threadIdx.x; e < n * rpb; e += DN_THREADS) {
            const int j = e / rpb, rr = e % rpb, orow = blockIdx.x * rpb + rr;
            if (orow >= w.nrows) continue;
            float s = 0.f;
            for (int k = 0; k < nb; ++k) s += part[j][rr * nb + k];
            out[(size_t) jb.out[b0 + j] * w.nrows + orow] = s;
        }
        __syncthreads();
    }
}

template <GgmlType TA>
void moe_launch_big(bool down, const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap, const void* in, float* out,
                    cudaStream_t s) {
    if (down) {
        if (!down_shape_ok<TA>(w.ncols))
            throw std::runtime_error("moe_down: shape or type does not fit the units");
        const int rpb = DN_THREADS / (w.ncols / DN_U);
        k_moe_down_big<TA><<<dim3((w.nrows + rpb - 1) / rpb, njobs_cap), DN_THREADS, 0, s>>>(w, jobs, njobs, (const float*) in, out);
        return;
    }
    const int G = moe_g<TA>(w.ncols);
#define FNX_MB(g)                                                                                                        \
    {                                                                                                                    \
        const dim3 grid((w.nrows + MMVQ_THREADS / g - 1) / (MMVQ_THREADS / g), njobs_cap);                              \
        k_moe_gu_big<TA, g><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, (const block_q8_1*) in, out);                 \
        return;                                                                                                          \
    }
    if constexpr (TA == T_Q2_0) { if (G == 2) FNX_MB(2) }
    if constexpr (per_block_of<TA>() <= 4) { if (G == 4) FNX_MB(4) }
    if constexpr (per_block_of<TA>() <= 8) { if (G == 8) FNX_MB(8) }
    if constexpr (per_block_of<TA>() <= 16) { if (G == 16) FNX_MB(16) }
    FNX_MB(32)
#undef FNX_MB
}

// the gate|up kernel for a window of T rows (a job holds at most T)
template <GgmlType TA, int G>
void gu_launch(int T, dim3 grid, cudaStream_t s, const MoeW& w, const Job* jobs, const int* njobs, const block_q8_1* y, float* out) {
    if constexpr (native_low_quant<TA>) {
        switch (T) {
            case 1: k_moe_gu<TA, G, 1><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); return;
            case 2: k_moe_gu<TA, G, 2><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); return;
            case 3: k_moe_gu<TA, G, 3><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); return;
            default:
                if (T < 1 || T > MAXT) throw std::runtime_error("moe gate|up: T out of range");
                k_moe_gu<TA, G, 4><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out);
                return;
        }
    } else {
        switch (T) {
            case 1: k_moe_gu<TA, G, 1><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
            case 2: k_moe_gu<TA, G, 2><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
            case 3: k_moe_gu<TA, G, 3><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
            case 4: k_moe_gu<TA, G, 4><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
            case 5: k_moe_gu<TA, G, 5><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
            case 6: k_moe_gu<TA, G, 6><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
            case 7: k_moe_gu<TA, G, 7><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
            case 8: k_moe_gu<TA, G, 8><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
            case 9: k_moe_gu<TA, G, 9><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
            case 10: k_moe_gu<TA, G, 10><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
            case 11: k_moe_gu<TA, G, 11><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
            case 12: k_moe_gu<TA, G, 12><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
            case 13: k_moe_gu<TA, G, 13><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
            case 14: k_moe_gu<TA, G, 14><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
            case 15: k_moe_gu<TA, G, 15><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
            case 16: k_moe_gu<TA, G, 16><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
            default: throw std::runtime_error("moe gate|up: T out of range");
        }
    }
}

// gate|up with the shared expert's swiglu and down as extra rows of blocks (the other expert types' version of k_moe_gu_q4k's sd rows): 256-thread blocks (the shared
// expert's q8s blocks are Q8S_THREADS wide), G lanes a row as k_moe_gu has them, so every row sums its terms in the same order and the answers are the same bits
template <GgmlType TA, int G, int TT>
__global__ void __launch_bounds__(Q8S_THREADS) k_moe_gu_sd(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                           const block_q8_1* __restrict__ y, float* __restrict__ out, const ShexpDown sd, int sd_rows, int T) {
    const int tiles = native_low_quant<TA> ? (T + TT - 1) / TT : 1;
    const int ji = (int) blockIdx.y - sd_rows * tiles;
    if (ji < 0) {
        if constexpr (native_low_quant<TA>) shexp_down_tile<TT>(sd, blockIdx.y, sd_rows, T);
        else shexp_down_blocks<TT>(sd, blockIdx.y * gridDim.x + blockIdx.x, sd_rows * gridDim.x);
        return;
    }
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int row = blockIdx.x * (Q8S_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
    const char* wr = moe_expert(w, jb.w) + (size_t) r * w.row_a;
    if constexpr (native_low_quant<TA>) {
        native_job_rows<TA, G, TT>(wr, live, row, w.ncols, jb.n, y, jb.y, w.ncols / 32, jb.out, out, w.nrows);
    } else {
        float tmp[TT] = {};
        job_rows<TA, G, TT>(wr, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp);
        job_store<G, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
    }
}

template <GgmlType TA>
void gu_sd_launch(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out, cudaStream_t s, const ShexpDown& sd) {
    if (moe_g<TA>(w.ncols) != 32) throw std::runtime_error("moe gate|up: only 32 lanes a row are compiled (rows of N columns)");
    const int gx = (w.nrows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32), sd_blocks = (sd.rows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32);
    const int sd_rows = sd.rows ? (sd_blocks + gx - 1) / gx : 0;
    const dim3 grid(gx, njobs_max + sd_rows);
#define FNX_GS(t) case t: k_moe_gu_sd<TA, 32, t><<<grid, Q8S_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows, t); break;
    if constexpr (native_low_quant<TA>) {
        switch (T) {
            FNX_GS(1) FNX_GS(2) FNX_GS(3)
            default: {
                if (T < 1 || T > MAXT) throw std::runtime_error("moe gate|up (shared expert): T out of range");
                const dim3 tiled(gx, njobs_max + sd_rows * ((T + 3) / 4));
                k_moe_gu_sd<TA, 32, 4><<<tiled, Q8S_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows, T);
            }
        }
    } else {
        switch (T) {
            FNX_GS(1) FNX_GS(2) FNX_GS(3) FNX_GS(4) FNX_GS(5) FNX_GS(6) FNX_GS(7) FNX_GS(8)
            FNX_GS(9) FNX_GS(10) FNX_GS(11) FNX_GS(12) FNX_GS(13) FNX_GS(14) FNX_GS(15) FNX_GS(16)
            default: throw std::runtime_error("moe gate|up (shared expert): T out of range");
        }
    }
#undef FNX_GS
}

template <GgmlType TA>
void moe_launch(bool down, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out,
                cudaStream_t s, int T, [[maybe_unused]] bool split = false) {
    if (down) {
        if (!down_shape_ok<TA>(w.ncols))
            throw std::runtime_error("moe_down: shape or type does not fit the units");
        const int rpb = DN_THREADS / (w.ncols / DN_U), nh = njobs_max * (w.ncols / DN_U);   // njobs_max: the window's pairs
        auto prepare = [&] {
#if !FNX_HIP && FNX_KPART == 2 && !FNX_Q4_35B && !FNX_27B
            if (split) {
                k_moe_h_jobs<<<njobs_max, 256, 0, s>>>((const float*)in, jobs, njobs, w.ncols);
                return;
            }
#endif
            k_moe_h<<<(nh + 7) / 8, 256, 0, s>>>((const float*)in, w.ncols, njobs_max);
        };
#if !FNX_HIP && FNX_KPART == 2
        if constexpr (TA == T_Q2_0 || TA == T_Q4_0 || TA == T_IQ4_NL) {
            // The Flash-Next 320-column measurements favor the legacy path at T=1.
            if (w.ncols / DN_U <= 16 && fast_moe_lowq_enabled(w.ncols == 320 && T >= 4)) {
                if (T < 1 || T > MAXT || njobs_max != T * TOPK) throw std::runtime_error("moe_down: invalid window");
                const dim3 grid((w.nrows + 15) / 16, njobs_max);
                const size_t shared = T * (w.ncols / DN_U) * sizeof(block_q8_1);
                if (T >= 2) {
                    prepare();
                    k_moe_down_fast<TA, true><<<grid, DN_THREADS, shared, s>>>(w, jobs, njobs, (const float*)in, out);
                } else {
                    k_moe_down_fast<TA, false><<<grid, DN_THREADS, shared, s>>>(w, jobs, njobs, (const float*)in, out);
                }
                return;
            }
#if !FNX_Q4_35B && !FNX_27B
            static const bool tree = env_int("FNX_MOE_DOWN_TREE_REDUCE", 1) != 0;
            if (tree && w.ncols / DN_U <= 16) {
                if (T == 1 && w.ncols == 320) {
                    constexpr int rows = DN_THREADS / 10;
                    const dim3 grid((w.nrows + rows - 1) / rows, njobs_max);
                    k_moe_down_tree320<TA><<<grid, DN_THREADS, 0, s>>>(w, jobs, njobs, (const float*)in, out);
                    return;
                }
                const dim3 grid((w.nrows + 15) / 16, njobs_max);
                if (T > 8) {
                    prepare();
                    k_moe_down<TA, true, true><<<grid, DN_THREADS, 0, s>>>(w, jobs, njobs, (const float*)in, out);
                } else {
                    k_moe_down<TA, false, true><<<grid, DN_THREADS, 0, s>>>(w, jobs, njobs, (const float*)in, out);
                }
                return;
            }
#endif
        }
#endif
        const dim3 grid((w.nrows + rpb - 1) / rpb, njobs_max);
        const size_t smem = sizeof(float) * T * DN_THREADS;
        if (T > 8) {
            if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe_down: more pairs than g_moe_hq holds");
            prepare();
            k_moe_down<TA, true><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out);
        } else {
            k_moe_down<TA, false><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out);
        }
        return;
    }
    // gate|up rows have N columns, where every type's lanes per row come to 32: only that variant is compiled (the
    // others, never used, were 192 of the file's kernels). Q4_K's gate|up has a kernel of its own (moe_q4k.cuh)
    if constexpr (TA == T_Q4_K) {
        throw std::runtime_error("moe gate|up: Q4_K runs gu_q4k_launch");
    } else {
        if (moe_g<TA>(w.ncols) != 32) throw std::runtime_error("moe gate|up: only 32 lanes a row are compiled (rows of N columns)");
        const dim3 grid((w.nrows + MMVQ_THREADS / 32 - 1) / (MMVQ_THREADS / 32), njobs_max);
        gu_launch<TA, 32>(T, grid, s, w, jobs, njobs, (const block_q8_1*) in, out);
    }
}


}  // namespace

#if !FNX_HIP && FNX_KPART == 0
} // enclosing anonymous namespace in kernels.cu
void moe_split_plan(const ExpertCache& ec, int layer, int* list, const Job* gu, const Job* dn, const int* njobs,
                    int pairs, int* scratch, bool cpu, bool automatic, bool overlap, bool protect, bool probation,
                    const int* const* lanes, const int* first, const int* row_pos, unsigned long long* stats, cudaStream_t st) {
#if !FNX_Q4_35B && !FNX_27B
    static const bool two_hit = env_flag("FNX_EC_2HIT");
    static const int hybrid = int(env_int("FNX_CPU_COLD_HYBRID_MAX", 0));
#endif
    k_moe_split_plan<<<1, 32, 0, st>>>(ec, layer, list, gu, dn, njobs, pairs, scratch, cpu, automatic, overlap, protect,
#if !FNX_Q4_35B && !FNX_27B
                                       probation, two_hit, cpu ? hybrid : 0,
#endif
                                       lanes, first, row_pos, stats);
    ck_launch("moe_split_plan");
}
#if !FNX_Q4_35B && !FNX_27B
void moe_split_copy_phase(const ExpertCache& ec, int layer, const int* list, int pairs, bool down, void* stream) {
    const int blocks = std::min(320, 32 * pairs);
    auto st = static_cast<cudaStream_t>(stream);
    if (down) k_cache_copy_split<2><<<blocks, 256, 0, st>>>(ec, ec.pool_of[layer], list);
    else k_cache_copy_split<1><<<blocks, 256, 0, st>>>(ec, ec.pool_of[layer], list);
    ck_launch("moe_split_copy_phase");
}
#endif
void moe_split_copy(const ExpertCache& ec, int layer, const int* list, int pairs, cudaStream_t st) {
    const int blocks = std::min(320, 32 * pairs);
    k_cache_copy_split<><<<blocks, 256, 0, st>>>(ec, ec.pool_of[layer], list);
    ck_launch("moe_split_copy");
}
namespace {
#endif

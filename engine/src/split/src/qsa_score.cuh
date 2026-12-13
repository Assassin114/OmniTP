#include "qsa_constants.cuh"

namespace {

// Two adjacent lanes read a whole 32-byte sector from each of their keys.
// Exchange the off-diagonal uint4 once, then consume both in the original
// order. An odd last key pairs with itself. Every lane participates, even
// when its own key is outside the visible range.
__device__ __forceinline__ uint4 idx_key_pair(const uint4* key, const uint4* mate, int c, uint4& second) {
    const int odd = threadIdx.x & 1;
    const uint4 a = (odd ? mate : key)[c + odd];
    const uint4 b = (odd ? key : mate)[c + odd];
    const uint4 send = odd ? a : b;
    const uint4 recv = make_uint4(__shfl_xor_sync(0xffffffffu, send.x, 1), __shfl_xor_sync(0xffffffffu, send.y, 1),
                                  __shfl_xor_sync(0xffffffffu, send.z, 1), __shfl_xor_sync(0xffffffffu, send.w, 1));
    second = odd ? b : recv;
    return odd ? recv : a;
}

template <bool Coalesced = false>
__device__ __forceinline__ float idx_dot(const uint4* kr, const float* qs, const uint4* mate = nullptr) {
    float d[QSA_HEADS] = {};
    [[maybe_unused]] uint4 next;
#pragma unroll 4
    for (int c = 0; c < QSA_DIM / 8; ++c) {
        uint4 u;
        if constexpr (Coalesced) u = (c & 1) ? next : idx_key_pair(kr, mate, c, next);
        else u = kr[c];
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 kv = __half22float2(h2[k]);
            const int dim = c * 8 + 2 * k;
#pragma unroll
            for (int h = 0; h < QSA_HEADS; ++h) d[h] = fmaf(qs[h * QSA_DIM + dim], kv.x, fmaf(qs[h * QSA_DIM + dim + 1], kv.y, d[h]));
        }
    }
    const float w = rsqrtf((float) QSA_DIM);
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(d[h], 0.f) * w;
    return s;
}

// scores[t][j] for the visible blocks j of rows with more than QSA_TOP of them: a thread per block
template <bool Coalesced = false>
__global__ void __launch_bounds__(256) k_idx_score(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                   float* __restrict__ scores, int max_pools, const int* pos0p, LaneRows lr) {
    const int t = blockIdx.y, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL;
    if (nv <= QSA_TOP) return;
    g = row_pages(g, lr, t);
    __shared__ float qs[QSA_HEADS * QSA_DIM];
    for (int k = threadIdx.x; k < QSA_HEADS * QSA_DIM; k += blockDim.x) qs[k] = q[(size_t) t * QSA_HEADS * QSA_DIM + k];
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (Coalesced) {
        if ((j & ~31) >= nv) return;
        const auto* key = reinterpret_cast<const uint4*>(pooled + kvp_block(g, min(j, nv - 1)));
        const auto* mate = reinterpret_cast<const uint4*>(pooled + kvp_block(g, min(j ^ 1, nv - 1)));
        const float score = idx_dot<true>(key, qs, mate);
        if (j < nv) scores[(size_t)t * max_pools + j] = score;
        return;
    }
    if (j >= nv) return;
    const auto* key = reinterpret_cast<const uint4*>(pooled + kvp_block(g, j));
    scores[(size_t) t * max_pools + j] = idx_dot(key, qs);
}

// A four-row tile uses one load per pooled key when its rows share a page table.
// For mixed lanes, use the row's own table and the same dot product.
template <bool Coalesced = false>
__global__ void __launch_bounds__(256) k_idx_score_shared(const float* __restrict__ q, const __half* __restrict__ pooled,
                                                           KvPages g, float* __restrict__ scores, int max_pools,
                                                           const int* pos0p, LaneRows lr, int T) {
    constexpr int tile = 4, width = QSA_HEADS * QSA_DIM;
    const int t0 = blockIdx.y * tile, rows = min(tile, T - t0);
    const int j0 = blockIdx.x * blockDim.x, j = j0 + threadIdx.x;
    int counts[tile]{};
    int visible = 0;
    bool shared = true;
    const KvPages first = row_pages(g, lr, t0);
#pragma unroll
    for (int r = 0; r < tile; ++r) {
        if (r < rows) {
            counts[r] = (row_pos(lr, pos0p, t0 + r) + 1) / QSA_POOL;
            if (counts[r] > QSA_TOP) visible = max(visible, counts[r]);
            shared &= row_pages(g, lr, t0 + r).pt == first.pt;
        }
    }
    if (j0 >= visible) return;
    __shared__ float qs[tile][width];
    for (int i = threadIdx.x; i < rows * width; i += blockDim.x)
        qs[i / width][i % width] = q[(size_t) t0 * width + i];
    __syncthreads();
    if ((Coalesced ? j & ~31 : j) >= visible) return;
    if (!shared) {
#pragma unroll
        for (int r = 0; r < tile; ++r)
            if (counts[r] > QSA_TOP && (Coalesced ? j & ~31 : j) < counts[r]) {
                const auto pages = row_pages(g, lr, t0 + r);
                const auto* key = reinterpret_cast<const uint4*>(pooled + kvp_block(pages, min(j, counts[r] - 1)));
                const uint4* mate = nullptr;
                if constexpr (Coalesced) mate = reinterpret_cast<const uint4*>(pooled + kvp_block(pages, min(j ^ 1, counts[r] - 1)));
                const float score = idx_dot<Coalesced>(key, qs[r], mate);
                if (j < counts[r]) scores[(size_t) (t0 + r) * max_pools + j] = score;
            }
        return;
    }
    const auto* key = reinterpret_cast<const uint4*>(pooled + kvp_block(first, min(j, visible - 1)));
    [[maybe_unused]] const uint4* mate = nullptr;
    if constexpr (Coalesced) mate = reinterpret_cast<const uint4*>(pooled + kvp_block(first, min(j ^ 1, visible - 1)));
    float dot[tile][QSA_HEADS]{};
    [[maybe_unused]] uint4 next;
#pragma unroll 2
    for (int c = 0; c < QSA_DIM / 8; ++c) {
        uint4 u;
        if constexpr (Coalesced) u = (c & 1) ? next : idx_key_pair(key, mate, c, next);
        else u = key[c];
        const auto* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 kv = __half22float2(h2[k]);
            const int dim = c * 8 + 2 * k;
#pragma unroll
            for (int r = 0; r < tile; ++r)
#pragma unroll
                for (int h = 0; h < QSA_HEADS; ++h)
                    dot[r][h] = fmaf(qs[r][h * QSA_DIM + dim], kv.x, fmaf(qs[r][h * QSA_DIM + dim + 1], kv.y, dot[r][h]));
        }
    }
    const float w = rsqrtf((float) QSA_DIM);
#pragma unroll
    for (int r = 0; r < tile; ++r)
        if (counts[r] > QSA_TOP && j < counts[r]) {
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(dot[r][h], 0.f) * w;
            scores[(size_t) (t0 + r) * max_pools + j] = s;
        }
}

// 8 or 16 query rows against 64 keys, FP16 high and low halves with FP32 accumulation.
constexpr int QSC_ROWS = 16, QSC_KEYS = 64, QSC_LD = QSA_DIM + 8, QSC_SLD = 16 + 4;
template <int Rows = QSC_ROWS>
__device__ __forceinline__ void idx_score_tc_tile(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                      float* __restrict__ scores, int max_pools, int pos0, int T, int t0, bool visible_only) {
    using namespace nvcuda;
    const int j0 = blockIdx.x * QSC_KEYS, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    static_assert(Rows == 8 || Rows == 16);
    const int tl = min(T, t0 + Rows) - 1;   // the block's last row sees the most blocks
    const int nv_max = (pos0 + tl + 1) / QSA_POOL;
    if (nv_max <= QSA_TOP || j0 >= nv_max) return;
    constexpr int query_bytes = 2 * Rows * QSA_HEADS * QSC_LD * sizeof(__half);
    constexpr int result_bytes = 8 * 16 * QSC_SLD * sizeof(float);
    static_assert(result_bytes <= query_bytes);
    __shared__ __align__(32) unsigned char buf[query_bytes + (Rows == 8 ? 0 : result_bytes)];
    auto* qh = reinterpret_cast<__half (*)[QSC_LD]>(buf);
    auto* ql = qh + Rows * QSA_HEADS;
    auto* st = reinterpret_cast<float (*)[16][QSC_SLD]>(buf + (Rows == 8 ? 0 : query_bytes));
    for (int e = tid; e < Rows * QSA_HEADS * QSA_DIM; e += 256) {
        const int r = e / QSA_DIM, d = e % QSA_DIM;
        const float x = t0 + r / QSA_HEADS < T ? q[(size_t) t0 * QSA_HEADS * QSA_DIM + e] : 0.f;
        const __half h = __float2half_rn(x);
        qh[r][d] = h;
        ql[r][d] = __float2half_rn(x - __half2float(h));
    }
    __syncthreads();
    const float w = rsqrtf((float) QSA_DIM);
    constexpr int tiles = Rows / 8, warps_per_row = 4 / tiles;
    const int rt = warp / warps_per_row;
    for (int kk = 0; kk < tiles; ++kk) {
        const int kt = (warp % warps_per_row) * tiles + kk, jt = j0 + kt * 16;
        if constexpr (Rows == 16) { if (jt >= nv_max) break; }
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs;
        wmma::fill_fragment(fs, 0.f);
#pragma unroll
        for (int d0 = 0; d0 < QSA_DIM; d0 += 16) {
            if (jt >= nv_max) break;
            wmma::load_matrix_sync(fb, pooled + kvp_block(g, jt) + d0, QSA_DIM);   // 16 blocks never cross a page (48)
            wmma::load_matrix_sync(fa, &qh[rt * 16][d0], QSC_LD);
            wmma::mma_sync(fs, fa, fb, fs);
            wmma::load_matrix_sync(fa, &ql[rt * 16][d0], QSC_LD);
            wmma::mma_sync(fs, fa, fb, fs);
        }
        if constexpr (Rows == 8) {
            // Every warp has finished its only tile. Reuse qh/ql, even on a partial last page.
            __syncthreads();
            if (jt >= nv_max) return;
        }
        wmma::store_matrix_sync(&st[warp][0][0], fs, QSC_SLD, wmma::mem_row_major);
        __syncwarp();
        // the tile's 4 rows x 16 keys: the heads' relus summed in k_idx_score's order
        for (int e = lane; e < 4 * 16; e += 32) {
            const int r = e / 16, c = e % 16, t = t0 + rt * 4 + r, j = jt + c;
            if (t >= T || j >= max_pools) continue;
            const int visible = (pos0 + t + 1) / QSA_POOL;
            if (visible_only && (visible <= QSA_TOP || j >= visible)) continue;
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(st[warp][r * QSA_HEADS + h][c], 0.f) * w;
            scores[(size_t) t * max_pools + j] = s;
        }
        __syncwarp();
    }
}

template <int Rows = QSC_ROWS>
__global__ void __launch_bounds__(256) k_idx_score_tc(const float* q, const __half* pooled, KvPages g,
                                                       float* scores, int stride, const int* pos0, int T) {
    idx_score_tc_tile<Rows>(q, pooled, g, scores, stride, *pos0, T, blockIdx.y * Rows, false);
}

// The decode window has at most 16 rows, hence at most one run of 12 or more.
// Read the live position and table arrays on replay, including unaligned run starts.
template <bool Coalesced = false>
__global__ void __launch_bounds__(256) k_idx_score_decode(const float* q, const __half* pooled, KvPages g,
                                                         float* scores, int stride, const int* pos0, LaneRows lr, int T) {
    static_assert(MAXT == QSC_ROWS);
    int start = 0, length = T >= 12 ? T : 0;
    if (lr.pos) {
        length = 0;
        for (int r = 0; r + 12 <= T;) {
            int end = r + 1;
            const int first = row_pos(lr, pos0, r);
            while (end < T && lr.pt[end] == lr.pt[r] && row_pos(lr, pos0, end) == first + end - r) ++end;
            if (end - r >= 12) { start = r; length = end - r; break; }
            r = end;
        }
    }
    constexpr int width = QSA_HEADS * QSA_DIM;
    const int j0 = blockIdx.x * QSC_KEYS;
    if (length >= 12) {
        const int first = row_pos(lr, pos0, start);
        const int nv = (first + length) / QSA_POOL;
        if (nv > QSA_TOP && j0 < nv) {
            const auto pages = row_pages(g, lr, start);
            idx_score_tc_tile(q + (size_t)start * width, pooled, pages, scores + (size_t)start * stride,
                              stride, first, length, 0, true);
        }
        if (length == T) return;
    }
    for (int i = threadIdx.x; i < T * QSC_KEYS; i += blockDim.x) {
        const int t = i / QSC_KEYS, j = j0 + i % QSC_KEYS;
        if (t >= start && t < start + length) continue;
        const int nv = (row_pos(lr, pos0, t) + 1) / QSA_POOL;
        if (nv <= QSA_TOP || (Coalesced ? j & ~31 : j) >= nv) continue;
        const auto pages = row_pages(g, lr, t);
        const auto* key = reinterpret_cast<const uint4*>(pooled + kvp_block(pages, min(j, nv - 1)));
        const uint4* mate = nullptr;
        if constexpr (Coalesced) mate = reinterpret_cast<const uint4*>(pooled + kvp_block(pages, min(j ^ 1, nv - 1)));
        const float score = idx_dot<Coalesced>(key, q + (size_t)t * width, mate);
        if (j < nv) scores[(size_t)t * stride + j] = score;
    }
}

// row t's attended positions on this card (block j owned by card kv_card(j)), as local indices kv_local_block(j) * 4 + p % 4, ascending,
// into cells[t] (n_cells[t] of them), or n_cells[t] = -1 when every visible block is kept (dense). A block per row: a radix select of the QSA_TOP-th highest score (scores >= 0: their bits
// order as unsigned), then the blocks above it and the first ties by index, in index order, then the tail.
constexpr int QSA_SEL_THREADS = 1024;
constexpr int QSA_HIST_THREADS = 256;
__device__ __forceinline__ int idx_warp_prefix(int value) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffu, value, offset);
        if (lane >= offset) value += prev;
    }
    return value;
}

__device__ __forceinline__ int idx_block_exclusive(int value, int* totals) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int inclusive = idx_warp_prefix(value);
    if (lane == 31) totals[warp] = inclusive;
    __syncthreads();
    if (warp == 0) {
        const int sum = lane < blockDim.x / 32 ? totals[lane] : 0;
        const int exclusive = idx_warp_prefix(sum) - sum;
        if (lane < blockDim.x / 32) totals[lane] = exclusive;
    }
    __syncthreads();
    return inclusive - value + totals[warp];
}

// One warp picks the highest bin that contains the remaining rank.
__device__ __forceinline__ void idx_pick_bin(const unsigned* hist, int shift, unsigned prefix, unsigned want,
                                             unsigned* next_prefix, unsigned* next_want) {
    const int lane = threadIdx.x & 31, hi = 255 - 8 * lane;   // lane l: bins hi .. hi - 7
    unsigned own = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) own += hist[hi - i];
    unsigned before = own;   // inclusive scan over the lanes (higher bins first), then exclusive
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned v = __shfl_up_sync(0xffffffffu, before, o);
        if (lane >= o) before += v;
    }
    before -= own;
    const unsigned hit = __ballot_sync(0xffffffffu, before + own >= want);
    const int first = hit ? __ffs(hit) - 1 : 31;
    if (lane == first) {
        unsigned acc = before;
        int b = hi - 7;
        for (int i = 0; i < 8; ++i) {
            const int bb = hi - i;
            if (bb == 0 || acc + hist[bb] >= want) {
                b = bb;
                break;
            }
            acc += hist[bb];
        }
        *next_prefix = prefix | ((unsigned) b << shift);
        *next_want = want - acc;
    }
}

#if !FNX_HIP
constexpr int QSA_HIST_SHARDS = 32;
constexpr int QSA_PAR_MIN = 8192;   // per-row minimum inside a mixed or forced parallel window
constexpr int QSA_AUTO_MIN = 32768; // 128K tokens: smaller windows lose to launch overhead on SM75
static_assert(QSA_AUTO_MIN >= QSA_PAR_MIN);
enum class ParSelect { Off, Auto, On };

ParSelect parse_par_select(const char* value) {
    if (!value || !std::strcmp(value, "auto"))
        return FNX_Q4_35B && FNX_ARCH == 75 && NCARD == 2 ? ParSelect::Auto : ParSelect::Off;
    if (!std::strcmp(value, "0")) return ParSelect::Off;
    if (!std::strcmp(value, "1")) return ParSelect::On;
    throw std::runtime_error("FNX_QSA_PAR_SELECT must be auto, 0 or 1");
}

// One bit per window. Mixed windows still use the serial fallback for each short row.
constexpr bool par_select_live(ParSelect mode, int max_live_pos) {
    return mode == ParSelect::On || (mode == ParSelect::Auto && (max_live_pos + 1) / QSA_POOL >= QSA_AUTO_MIN);
}

using IdxHist = unsigned[QSA_HIST_SHARDS][256];

__global__ void __launch_bounds__(QSA_HIST_THREADS)
k_idx_hist(const float* scores, IdxHist* partial, const uint2* thresholds, int max_pools, const int* pos0p, LaneRows lr, int shift, int min_nv) {
    const int t = blockIdx.x, shard = blockIdx.y, tid = threadIdx.x, warp = tid >> 5;
    const int nv = (row_pos(lr, pos0p, t) + 1) / QSA_POOL;
    if (nv < min_nv) return;
    const unsigned prefix = shift == 24 ? 0u : thresholds[t].x;
    const unsigned mask = shift == 24 ? 0u : ~0u << (shift + 8);
    const auto* key = reinterpret_cast<const unsigned*>(scores + (size_t) t * max_pools);
    __shared__ unsigned hist[QSA_HIST_THREADS / 32][256];
    for (int w = 0; w < QSA_HIST_THREADS / 32; ++w) hist[w][tid] = 0;
    __syncthreads();
    for (int j0 = shard * QSA_HIST_THREADS; j0 < nv; j0 += QSA_HIST_THREADS * QSA_HIST_SHARDS) {
        const int j = j0 + tid;
        const unsigned k = j < nv ? key[j] : 0u;
        const bool in = j < nv && (k & mask) == prefix;
        const unsigned bin = in ? (k >> shift) & 255u : 256u;
        const unsigned peers = (unsigned) __match_any_sync(0xffffffffu, bin);
        if (in && (tid & 31) == __ffs(peers) - 1) atomicAdd(&hist[warp][bin], (unsigned) __popc(peers));
    }
    __syncthreads();
    unsigned sum = 0;
#pragma unroll
    for (int w = 0; w < QSA_HIST_THREADS / 32; ++w) sum += hist[w][tid];
    partial[t][shard][tid] = sum;
}

__global__ void __launch_bounds__(QSA_HIST_THREADS)
k_idx_hist_merge(const IdxHist* partial, uint2* thresholds, const int* pos0p, LaneRows lr, int shift, int min_nv) {
    const int t = blockIdx.x, bin = threadIdx.x;
    if ((row_pos(lr, pos0p, t) + 1) / QSA_POOL < min_nv) return;
    __shared__ unsigned hist[256];
    unsigned sum = 0;
    for (int shard = 0; shard < QSA_HIST_SHARDS; ++shard) sum += partial[t][shard][bin];
    hist[bin] = sum;
    __syncthreads();
    if (bin < 32) {
        const uint2 prev = shift == 24 ? make_uint2(0, QSA_TOP) : thresholds[t];
        __syncwarp();
        idx_pick_bin(hist, shift, prev.x, prev.y, &thresholds[t].x, &thresholds[t].y);
    }
}

// Reuse the completed histograms. Each warp owns a contiguous, warp-aligned
// range. The rank from the radix pass already counts all strictly higher keys
// (TOP - want), so we only need their local count and both counts for ties.
constexpr int QSA_RANGES = QSA_HIST_SHARDS * (QSA_HIST_THREADS / 32);
static_assert(QSA_RANGES == 256 && 3 * QSA_RANGES <= sizeof(IdxHist) / sizeof(unsigned));

// Distribute whole warp loads evenly, including rows just above 8192 keys.
__device__ __forceinline__ int idx_range_start(int nv, int range) {
    const int loads = (nv + 31) / 32;
    return 32 * (range * (loads / QSA_RANGES) + min(range, loads % QSA_RANGES));
}

__global__ void k_idx_count(const float* scores, unsigned* counts, const uint2* thresholds, int stride,
                            const int* pos0, int card, LaneRows lr) {
    const int t = blockIdx.x, nv = (row_pos(lr, pos0, t) + 1) / QSA_POOL;
    if (nv < QSA_PAR_MIN) return;
    const int lane = threadIdx.x & 31, range = (blockIdx.y * blockDim.x + threadIdx.x) >> 5;
    const int start = idx_range_start(nv, range), end = min(nv, idx_range_start(nv, range + 1));
    const unsigned thr = thresholds[t].x;
    int eq = 0, own_gt = 0, own_eq = 0;
    for (int base = start; base < end; base += 32) {
        const int j = base + lane;
        const unsigned k = j < end ? __float_as_uint(scores[(size_t)t * stride + j]) : 0u;
        const bool mine = j < end && kv_card(j) == card;
        eq += __popc(__ballot_sync(0xffffffffu, j < end && k == thr));
        own_gt += __popc(__ballot_sync(0xffffffffu, mine && k > thr));
        own_eq += __popc(__ballot_sync(0xffffffffu, mine && k == thr));
    }
    if (!lane) {
        unsigned* row = counts + 3 * QSA_RANGES * t;
        row[range] = eq;
        row[QSA_RANGES + range] = own_gt;
        row[2 * QSA_RANGES + range] = own_eq;
    }
}

__global__ void k_idx_offsets(const float* scores, unsigned* counts, const uint2* thresholds, int stride,
                              const int* pos0, int card, LaneRows lr) {
    const int t = blockIdx.x, nv = (row_pos(lr, pos0, t) + 1) / QSA_POOL;
    if (nv < QSA_PAR_MIN) return;
    const int r = threadIdx.x, lane = r & 31;
    unsigned* row = counts + 3 * QSA_RANGES * t;
    const int eq = row[r], gt_here = row[QSA_RANGES + r], eq_here = row[2 * QSA_RANGES + r];
    __shared__ int seq[QSA_RANGES / 32], sout[QSA_RANGES / 32];
    const int keep = max(0, (int)thresholds[t].y - idx_block_exclusive(eq, seq));
    int own = gt_here + (keep >= eq ? eq_here : 0);
    // At most one range straddles the global tie cutoff. Its warp resolves
    // ownership in index order, including ties belonging to the other cards.
    const unsigned cut = __ballot_sync(0xffffffffu, keep > 0 && keep < eq && eq_here);
    if (cut) {
        const int src = __ffs(cut) - 1, range = r - lane + src;
        int left = __shfl_sync(0xffffffffu, keep, src), local = 0;
        const int start = idx_range_start(nv, range), end = min(nv, idx_range_start(nv, range + 1));
        for (int base = start; base < end && left > 0; base += 32) {
            const int j = base + lane;
            const bool tie = j < nv && __float_as_uint(scores[(size_t)t * stride + j]) == thresholds[t].x;
            const unsigned mask = __ballot_sync(0xffffffffu, tie);
            const bool take = tie && __popc(mask & ((1u << lane) - 1)) < left && kv_card(j) == card;
            local += __popc(__ballot_sync(0xffffffffu, take));
            left -= __popc(mask);
        }
        if (lane == src) own += local;
    }
    row[r] = keep;
    row[QSA_RANGES + r] = idx_block_exclusive(own, sout);
}

__device__ __forceinline__ void idx_scatter(const unsigned* key, int* row, int* n, int nv, int tail, int card,
                                             unsigned thr, const unsigned* offsets) {
    const int lane = threadIdx.x & 31, range = (blockIdx.y * blockDim.x + threadIdx.x) >> 5;
    const int start = idx_range_start(nv, range), end = min(nv, idx_range_start(nv, range + 1));
    int left = offsets[range], out = offsets[QSA_RANGES + range];
    const unsigned lower = (1u << lane) - 1;
    for (int base = start; base < end; base += 32) {
        const int j = base + lane;
        const unsigned k = j < end ? key[j] : 0u;
        const unsigned eq = __ballot_sync(0xffffffffu, j < end && k == thr);
        const bool take = j < end && kv_card(j) == card && (k > thr || (k == thr && __popc(eq & lower) < left));
        const unsigned selected = __ballot_sync(0xffffffffu, take);
        if (take) {
            const int dst = out + __popc(selected & lower);
#pragma unroll
            for (int m = 0; m < QSA_POOL; ++m) row[dst * QSA_POOL + m] = kv_local_block(j) * QSA_POOL + m;
        }
        left = max(0, left - __popc(eq));
        out += __popc(selected);
    }
    if (range == QSA_RANGES - 1 && !lane) {
        int count = out * QSA_POOL;
        if (kv_card(nv) == card)
            for (int m = 0; m < tail; ++m) row[count++] = kv_local_block(nv) * QSA_POOL + m;
        *n = count;
    }
}
#endif

template <bool WarpScan, bool SplitHist = false, bool Parallel = false>
__global__ void __launch_bounds__(QSA_SEL_THREADS) k_idx_select(const float* __restrict__ scores, int* __restrict__ cells,
                                                                int* __restrict__ n_cells, int max_pools, const int* pos0p,
                                                                int card, LaneRows lr, const uint2* thresholds = nullptr,
                                                                const unsigned* offsets = nullptr) {
    constexpr int threads = Parallel ? QSA_HIST_THREADS : QSA_SEL_THREADS;
    static_assert(!Parallel || (WarpScan && !SplitHist));
    const int t = blockIdx.x, tid = threadIdx.x, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
#if !FNX_HIP
    if constexpr (Parallel) {
        if (nv >= QSA_PAR_MIN) {
            idx_scatter(reinterpret_cast<const unsigned*>(scores + (size_t)t * max_pools),
                        cells + (size_t)t * QSA_MAXSEL, n_cells + t, nv, n_tail, card, thresholds[t].x,
                        offsets + 3 * QSA_RANGES * t);
            return;
        }
        // Positions can change on graph replay. Let just one block handle a short row.
        if (blockIdx.y) return;
    }
#endif
    if (nv <= QSA_TOP) {
        if (tid == 0) n_cells[t] = -1;
        return;
    }
    const unsigned* key = reinterpret_cast<const unsigned*>(scores + (size_t) t * max_pools);
    unsigned prefix = 0, want = QSA_TOP;   // find the want-th largest among keys matching prefix on mask
    if constexpr (SplitHist) {
        prefix = thresholds[t].x;
        want = thresholds[t].y;
    } else {
        __shared__ unsigned hist[256];
        __shared__ unsigned prefix_s, want_s;
        unsigned mask = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int b = tid; b < 256; b += threads) hist[b] = 0;
            __syncthreads();
            // a warp's keys of one bin counted with one atomic (scores share their high bits: per key, the first pass's
            // atomics all hit two or three bins and queue)
            for (int j0 = 0; j0 < nv; j0 += threads) {
                const int j = j0 + tid;
                const unsigned k = j < nv ? key[j] : 0u;
                const bool in = j < nv && (k & mask) == prefix;
                const unsigned bin = in ? (k >> shift) & 255u : 256u;
#if FNX_HIP
                const unsigned peers = (unsigned) __match_any_sync(0xffffffffull, bin);   // HIP wants a 64-bit mask (wave32: the high half is empty)
#else
                const unsigned peers = __match_any_sync(0xffffffffu, bin);
#endif
                if (in && (tid & 31) == __ffs(peers) - 1) atomicAdd(&hist[bin], (unsigned) __popc(peers));
            }
            __syncthreads();
            if (tid < 32) idx_pick_bin(hist, shift, prefix, want, &prefix_s, &want_s);
            __syncthreads();
            prefix = prefix_s;
            want = want_s;
            mask |= 255u << shift;
            __syncthreads();
        }
    }
    // prefix: the threshold key; `want` ties at it are kept (the first by index). Contiguous chunks per thread
    const unsigned thr = prefix;
    const int chunk = (nv + threads - 1) / threads, j0 = min(nv, tid * chunk), j1 = min(nv, j0 + chunk);
    int n_eq = 0;
    for (int j = j0; j < j1; ++j) n_eq += key[j] == thr;
    // A separate shared array for each scan keeps the first scan's readers
    // from racing the second scan's warp totals.
    __shared__ int s_eq[WarpScan ? threads / 32 : threads], s_own[WarpScan ? threads / 32 : threads];
    int eq_start;
    if constexpr (WarpScan) eq_start = idx_block_exclusive(n_eq, s_eq);
    else {
        s_eq[tid] = n_eq;
        __syncthreads();
        for (int o = 1; o < threads; o <<= 1) {
            const int e = tid >= o ? s_eq[tid - o] : 0;
            __syncthreads();
            s_eq[tid] += e;
            __syncthreads();
        }
        eq_start = s_eq[tid] - n_eq;
    }
    // Which blocks of the chunk are taken (ties: the first want by index).
    int own = 0;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            own += take && kv_card(j) == card;
        }
    }
    int out;
    if constexpr (WarpScan) out = idx_block_exclusive(own, s_own);
    else {
        s_own[tid] = own;
        __syncthreads();
        for (int o = 1; o < threads; o <<= 1) {
            const int a = tid >= o ? s_own[tid - o] : 0;
            __syncthreads();
            s_own[tid] += a;
            __syncthreads();
        }
        out = s_own[tid] - own;
    }
    int* row = cells + (size_t) t * QSA_MAXSEL;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            if (take && kv_card(j) == card) {
#pragma unroll
                for (int m = 0; m < QSA_POOL; ++m) row[out * QSA_POOL + m] = kv_local_block(j) * QSA_POOL + m;
                ++out;
            }
        }
    }
    if (tid == threads - 1) {   // the last chunk's thread: `out` is the card's selected-block count
        int n = out * QSA_POOL;
        const int jt = p / QSA_POOL;   // the tail's block (incomplete)
        if (kv_card(jt) == card)
            for (int m = 0; m < n_tail; ++m) row[n++] = kv_local_block(jt) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        n_cells[t] = n;
    }
}

#if !FNX_HIP
void idx_select_split(const float* scores, int* cells, int* n_cells, int max_pools, const int* pos0,
                      int T, int card, LaneRows lr, unsigned* workspace, cudaStream_t s, bool parallel = false) {
    auto* partial = reinterpret_cast<IdxHist*>(workspace);
    auto* thresholds = reinterpret_cast<uint2*>(partial + MAXT);
    const int min_nv = parallel ? QSA_PAR_MIN : QSA_TOP + 1;
    for (int shift = 24; shift >= 0; shift -= 8) {
        k_idx_hist<<<dim3(T, QSA_HIST_SHARDS), QSA_HIST_THREADS, 0, s>>>(scores, partial, thresholds, max_pools, pos0, lr, shift, min_nv);
        k_idx_hist_merge<<<T, QSA_HIST_THREADS, 0, s>>>(partial, thresholds, pos0, lr, shift, min_nv);
    }
    if (parallel) {
        k_idx_count<<<dim3(T, QSA_HIST_SHARDS), QSA_HIST_THREADS, 0, s>>>(scores, workspace, thresholds, max_pools, pos0, card, lr);
        k_idx_offsets<<<T, QSA_RANGES, 0, s>>>(scores, workspace, thresholds, max_pools, pos0, card, lr);
        k_idx_select<true, false, true><<<dim3(T, QSA_HIST_SHARDS), QSA_HIST_THREADS, 0, s>>>(
            scores, cells, n_cells, max_pools, pos0, card, lr, thresholds, workspace);
        return;
    }
    k_idx_select<true, true><<<T, QSA_SEL_THREADS, 0, s>>>(scores, cells, n_cells, max_pools, pos0, card, lr, thresholds);
}

constexpr size_t idx_workspace_words() { return MAXT * (sizeof(IdxHist) + sizeof(uint2)) / sizeof(unsigned); }
#endif

}  // namespace

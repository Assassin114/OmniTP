#include "qsa_constants.cuh"

namespace {

__device__ __forceinline__ float idx_dot(const uint4* kr, const float* qs) {
    float d[QSA_HEADS] = {};
#pragma unroll 4
    for (int c = 0; c < QSA_DIM / 8; ++c) {
        const uint4 u = kr[c];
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
__global__ void __launch_bounds__(256) k_idx_score(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                   float* __restrict__ scores, int max_pools, const int* pos0p, LaneRows lr) {
    const int t = blockIdx.y, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL;
    if (nv <= QSA_TOP) return;
    g = row_pages(g, lr, t);
    __shared__ float qs[QSA_HEADS * QSA_DIM];
    for (int k = threadIdx.x; k < QSA_HEADS * QSA_DIM; k += blockDim.x) qs[k] = q[(size_t) t * QSA_HEADS * QSA_DIM + k];
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nv) return;
    const auto* key = reinterpret_cast<const uint4*>(pooled + kvp_block(g, j));
    scores[(size_t) t * max_pools + j] = idx_dot(key, qs);
}

// A four-row tile uses one load per pooled key when its rows share a page table.
// For mixed lanes, use the row's own table and the same dot product.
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
    if (j >= visible) return;
    if (!shared) {
#pragma unroll
        for (int r = 0; r < tile; ++r)
            if (counts[r] > QSA_TOP && j < counts[r]) {
                const auto* key = reinterpret_cast<const uint4*>(pooled + kvp_block(row_pages(g, lr, t0 + r), j));
                scores[(size_t) (t0 + r) * max_pools + j] = idx_dot(key, qs[r]);
            }
        return;
    }
    const auto* key = reinterpret_cast<const uint4*>(pooled + kvp_block(first, j));
    float dot[tile][QSA_HEADS]{};
    for (int c = 0; c < QSA_DIM / 8; ++c) {
        const uint4 u = key[c];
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

// the same for a prompt's rows on the tensor cores: a block takes 16 rows (their 4 heads: 64 rows of q, in f16 high and
// low halves) against 64 blocks' keys (f16 already), f32 accumulation; each key is read once per 16 rows instead of once
// per row. Columns past a row's visible blocks get scores too (the select reads only the visible ones)
constexpr int QSC_ROWS = 16, QSC_KEYS = 64, QSC_LD = QSA_DIM + 8, QSC_SLD = 16 + 4;
__device__ __forceinline__ void idx_score_tc_tile(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                      float* __restrict__ scores, int max_pools, int pos0, int T, int t0, bool visible_only) {
    using namespace nvcuda;
    const int j0 = blockIdx.x * QSC_KEYS, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tl = min(T, t0 + QSC_ROWS) - 1;   // the block's last row sees the most blocks
    const int nv_max = (pos0 + tl + 1) / QSA_POOL;
    if (nv_max <= QSA_TOP || j0 >= nv_max) return;
    __shared__ __align__(32) __half qh[QSC_ROWS * QSA_HEADS][QSC_LD];
    __shared__ __align__(32) __half ql[QSC_ROWS * QSA_HEADS][QSC_LD];
    __shared__ __align__(32) float st[8][16][QSC_SLD];
    for (int e = tid; e < QSC_ROWS * QSA_HEADS * QSA_DIM; e += 256) {
        const int r = e / QSA_DIM, d = e % QSA_DIM;
        const float x = t0 + r / QSA_HEADS < T ? q[(size_t) t0 * QSA_HEADS * QSA_DIM + e] : 0.f;
        const __half h = __float2half_rn(x);
        qh[r][d] = h;
        ql[r][d] = __float2half_rn(x - __half2float(h));
    }
    __syncthreads();
    const float w = rsqrtf((float) QSA_DIM);
    // 16 output tiles (4 of rows x 4 of keys); warp w takes row tile w / 2, key tiles 2 (w % 2) and 2 (w % 2) + 1
    const int rt = warp / 2;
    for (int kk = 0; kk < 2; ++kk) {
        const int kt = (warp % 2) * 2 + kk, jt = j0 + kt * 16;
        if (jt >= nv_max) break;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs;
        wmma::fill_fragment(fs, 0.f);
#pragma unroll
        for (int d0 = 0; d0 < QSA_DIM; d0 += 16) {
            wmma::load_matrix_sync(fb, pooled + kvp_block(g, jt) + d0, QSA_DIM);   // 16 blocks never cross a page (48)
            wmma::load_matrix_sync(fa, &qh[rt * 16][d0], QSC_LD);
            wmma::mma_sync(fs, fa, fb, fs);
            wmma::load_matrix_sync(fa, &ql[rt * 16][d0], QSC_LD);
            wmma::mma_sync(fs, fa, fb, fs);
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

// Prefill keeps its original tile geometry and padded score writes.
__global__ void __launch_bounds__(256) k_idx_score_tc(const float* q, const __half* pooled, KvPages g,
                                                       float* scores, int stride, const int* pos0, int T) {
    idx_score_tc_tile(q, pooled, g, scores, stride, *pos0, T, blockIdx.y * QSC_ROWS, false);
}

// The decode window has at most 16 rows, hence at most one run of 12 or more.
// Read the live position and table arrays on replay, including unaligned run starts.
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
        if (nv <= QSA_TOP || j >= nv) continue;
        const auto pages = row_pages(g, lr, t);
        scores[(size_t)t * stride + j] = idx_dot(reinterpret_cast<const uint4*>(pooled + kvp_block(pages, j)),
                                                 q + (size_t)t * width);
    }
}

// row t's attended positions on this card (block j owned by card kv_card(j)), as local indices kv_local_block(j) * 4 + p % 4, ascending,
// into cells[t] (n_cells[t] of them), or n_cells[t] = -1 when every visible block is kept (dense). A block per row: a radix select of the QSA_TOP-th highest score (scores >= 0: their bits
// order as unsigned), then the blocks above it and the first ties by index, in index order, then the tail.
constexpr int QSA_SEL_THREADS = 1024;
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
        const int sum = totals[lane];
        totals[lane] = idx_warp_prefix(sum) - sum;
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
constexpr int QSA_HIST_THREADS = 256;
using IdxHist = unsigned[QSA_HIST_SHARDS][256];

__global__ void __launch_bounds__(QSA_HIST_THREADS)
k_idx_hist(const float* scores, IdxHist* partial, const uint2* thresholds, int max_pools, const int* pos0p, LaneRows lr, int shift) {
    const int t = blockIdx.x, shard = blockIdx.y, tid = threadIdx.x, warp = tid >> 5;
    const int nv = (row_pos(lr, pos0p, t) + 1) / QSA_POOL;
    if (nv <= QSA_TOP) return;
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
k_idx_hist_merge(const IdxHist* partial, uint2* thresholds, const int* pos0p, LaneRows lr, int shift) {
    const int t = blockIdx.x, bin = threadIdx.x;
    if ((row_pos(lr, pos0p, t) + 1) / QSA_POOL <= QSA_TOP) return;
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

#endif

template <bool WarpScan, bool SplitHist = false>
__global__ void __launch_bounds__(QSA_SEL_THREADS) k_idx_select(const float* __restrict__ scores, int* __restrict__ cells,
                                                                int* __restrict__ n_cells, int max_pools, const int* pos0p,
                                                                int card, LaneRows lr, const uint2* thresholds = nullptr) {
    const int t = blockIdx.x, tid = threadIdx.x, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
    if (nv <= QSA_TOP) {
        if (tid == 0) n_cells[t] = -1;
        return;
    }
    const unsigned* key = reinterpret_cast<const unsigned*>(scores + (size_t) t * max_pools);
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, want_s;
    unsigned prefix = 0, mask = 0, want = QSA_TOP;   // find the want-th largest among keys matching prefix on mask
    if constexpr (SplitHist) {
        prefix = thresholds[t].x;
        want = thresholds[t].y;
    } else {
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int b = tid; b < 256; b += QSA_SEL_THREADS) hist[b] = 0;
            __syncthreads();
            // a warp's keys of one bin counted with one atomic (scores share their high bits: per key, the first pass's
            // atomics all hit two or three bins and queue)
            for (int j0 = 0; j0 < nv; j0 += QSA_SEL_THREADS) {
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
    const int chunk = (nv + QSA_SEL_THREADS - 1) / QSA_SEL_THREADS, j0 = min(nv, tid * chunk), j1 = min(nv, j0 + chunk);
    int n_eq = 0;
    for (int j = j0; j < j1; ++j) n_eq += key[j] == thr;
    // A separate shared array for each scan keeps the first scan's readers
    // from racing the second scan's warp totals.
    __shared__ int s_eq[WarpScan ? 32 : QSA_SEL_THREADS], s_own[WarpScan ? 32 : QSA_SEL_THREADS];
    int eq_start;
    if constexpr (WarpScan) eq_start = idx_block_exclusive(n_eq, s_eq);
    else {
        s_eq[tid] = n_eq;
        __syncthreads();
        for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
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
        for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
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
    if (tid == QSA_SEL_THREADS - 1) {   // the last chunk's thread: `out` is the card's selected-block count
        int n = out * QSA_POOL;
        const int jt = p / QSA_POOL;   // the tail's block (incomplete)
        if (kv_card(jt) == card)
            for (int m = 0; m < n_tail; ++m) row[n++] = kv_local_block(jt) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        n_cells[t] = n;
    }
}

#if !FNX_HIP
void idx_select_split(const float* scores, int* cells, int* n_cells, int max_pools, const int* pos0,
                      int T, int card, LaneRows lr, unsigned* workspace, cudaStream_t s) {
    auto* partial = reinterpret_cast<IdxHist*>(workspace);
    auto* thresholds = reinterpret_cast<uint2*>(partial + MAXT);
    for (int shift = 24; shift >= 0; shift -= 8) {
        k_idx_hist<<<dim3(T, QSA_HIST_SHARDS), QSA_HIST_THREADS, 0, s>>>(scores, partial, thresholds, max_pools, pos0, lr, shift);
        k_idx_hist_merge<<<T, QSA_HIST_THREADS, 0, s>>>(partial, thresholds, pos0, lr, shift);
    }
    k_idx_select<true, true><<<T, QSA_SEL_THREADS, 0, s>>>(scores, cells, n_cells, max_pools, pos0, card, lr, thresholds);
}

constexpr size_t idx_workspace_words() { return MAXT * (sizeof(IdxHist) + sizeof(uint2)) / sizeof(unsigned); }
#endif

}  // namespace

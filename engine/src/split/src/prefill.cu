// fnx prompt path: a prompt's rows in chunks of up to FNX_PF_ROWS (default 4096), as llama.cpp's CUDA backend runs a batch on a V100: the
// dense matrices dequantized to f16 and multiplied with cuBLAS on the tensor cores (f16 x f16, fp32 accumulation; FNX_PF_F16ACC=1
// accumulates in f16 as llama.cpp's COMPUTE_16F does), the f32 router and the bf16 indexer projections as f32 sgemm, the
// routed experts through the decode kernels' arithmetic in jobs of up to PF_JOB rows per expert. The recurrent core and the attention
// run per group of MAXT rows through the decode kernels (each group with its own position and tag, so the recurrent
// history's parity steps as it does window by window). The sums across the cards use a ring sized for a chunk.
// What the chunk leaves is the state a run of windows over the same rows leaves: K/V, recurrent states and
// histories, the PLE history, the QSA keys, and with the draft layer attached its K/V and QSA keys too (the draft layer
// over the chunk's final residuals in windows of MAXT rows).
#include "pf_common.cuh"
#include "pf_timing.hpp"
#include "engine.hpp"
#include "engine_impl.hpp"
#include "moe_down_k.hpp"
#include "env.hpp"
#include "pf_pick.hpp"
#include "pf_ring_plan.hpp"
#if FNX_HIP
#include "hip/rccl.h"
#endif

#include <cublas_v2.h>
#if !FNX_HIP
#include <cublasLt.h>
#endif
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <vector>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace fnx {

namespace {

constexpr size_t PF_WH = (size_t) 16 << 20;                      // halves: a dense matrix's f16 staging (larger ones go in slices)

// buffers carved from a block (aligned to 256 bytes); with base null it only sums the sizes
struct Arena {
    char* base;
    size_t size, off = 0;
    bool fits(size_t bytes) const { return ((off + 255) & ~(size_t) 255) + bytes <= size; }
    template <typename T> T* take(size_t n) {
        off = (off + 255) & ~(size_t) 255;
        if (off + n * sizeof(T) > size) throw std::runtime_error("prefill: an arena overflowed");
        T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
        off += n * sizeof(T);
        return p;
    }
};

__device__ __forceinline__ float pf_sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float pf_silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float pf_wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float pf_wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ float pf_block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = pf_wsum(v);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float r = 0.f;
    for (int w = 0; w < nw; ++w) r += sh[w];
    __syncthreads();
    return r;
}

// ---------------------------------------------------------------- conversions
__global__ void k_f16_f32(const __half* __restrict__ x, int rows, int cols, float* __restrict__ y, int ldy) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) rows * cols; e += (size_t) gridDim.x * blockDim.x)
        y[(e / cols) * ldy + e % cols] = __half2float(x[e]);
}
__global__ void k_bf16_f32(const uint16_t* __restrict__ x, size_t n, float* __restrict__ y) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x)
        y[e] = __uint_as_float((unsigned) x[e] << 16);
}

// ---------------------------------------------------------------- hyper-connection read, batched
// row t: R' = R + bo * 2 sigmoid(inj / HC) per stream (written back), rs[t][c] = 1 / sqrt(mean R'^2 + eps), and
// xn = R' * w_norm * rs as f16 (the down mix's input); with w_inj (bf16 rows of D) also inject_out[t][r] = w_inj[r] . xn
// from the same f32 xn while it is in registers (k_hcb_mixinj then needs no second pass over R)
constexpr int HCB_THREADS = 256, HCB_PER = N / HCB_THREADS;
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
#include "pf_hc_fuse.cuh"
#endif
static_assert(N % HCB_THREADS == 0, "stream elements per thread");
__global__ void __launch_bounds__(HCB_THREADS) k_hcb_prep(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj,
                                                          const float* __restrict__ wn, float* __restrict__ rs, __half* __restrict__ xh,
                                                          float eps, const uint16_t* __restrict__ w_inj, float* __restrict__ inject_out) {
    const int t = blockIdx.x, i0 = threadIdx.x;
    __shared__ float sh[32];
    __shared__ float shi[HC][HCB_THREADS / 32];
    float acc[HC] = {};
    for (int c = 0; c < HC; ++c) {
        float v[HCB_PER];
        float ss = 0.f;
        const float g = bo ? 2.0f * pf_sigm(inj[t * HC + c] / (float) HC) : 0.f;
#pragma unroll
        for (int k = 0; k < HCB_PER; ++k) {
            const int i = i0 + k * HCB_THREADS;
            float r = R[(size_t) t * D + c * N + i];
            if (bo) {
                r = fmaf(bo[(size_t) t * N + i], g, r);
                R[(size_t) t * D + c * N + i] = r;
            }
            v[k] = r;
            ss += r * r;
        }
        const float r_s = rsqrtf(pf_block_sum(ss, sh) / (float) N + eps);
        if (i0 == 0) rs[t * HC + c] = r_s;
#pragma unroll
        for (int k = 0; k < HCB_PER; ++k) {
            const int i = i0 + k * HCB_THREADS;
            const float xn = v[k] * wn[c * N + i] * r_s;
            xh[(size_t) t * D + c * N + i] = __float2half(xn);
            if (w_inj)
#pragma unroll
                for (int r = 0; r < HC; ++r) acc[r] = fmaf(__uint_as_float((unsigned) w_inj[(size_t) r * D + c * N + i] << 16), xn, acc[r]);
        }
    }
    if (!w_inj) return;
    const int lane = i0 & 31, warp = i0 >> 5;
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        const float s = pf_wsum(acc[r]);
        if (lane == 0) shi[r][warp] = s;
    }
    __syncthreads();
    if (i0 < HC) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < HCB_THREADS / 32; ++w) s += shi[i0][w];
        inject_out[t * HC + i0] = s;
    }
}
// lo = silu(down / HC) as f16
__global__ void k_hcb_lo(const float* __restrict__ down, int n, __half* __restrict__ lo) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) lo[e] = __float2half(pf_silu(down[e] / (float) HC));
}
// per row t: mixed[t][i] = mean_c xn_c[i] * sigmoid(up_c[i]), then (with w_inj: bf16 rows of D) inject[t][r] =
// w_inj[r] . xn[t]: warps 4 r .. 4 r + 3 take a quarter of D each, their sums added in order. xn = R wn rs,
// recomputed with k_hcb_prep's operations (so its values) rather than kept as a copy
constexpr int HCM_THREADS = 512, HCM_WPR = HCM_THREADS / 32 / HC;   // warps per inject row
__global__ void __launch_bounds__(HCM_THREADS) k_hcb_mixinj(const float* __restrict__ R, const float* __restrict__ wn,
                                                            const float* __restrict__ rs, const float* __restrict__ up,
                                                            float* __restrict__ mixed, __half* __restrict__ mixh,
                                                            const uint16_t* __restrict__ w_inj,
                                                            float* __restrict__ inj) {
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* Rt = R + (size_t) t * D;
    float r_s[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) r_s[c] = rs[t * HC + c];
    for (int i = tid; i < N; i += HCM_THREADS) {
        float g[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) g[c] = pf_sigm(up[(size_t) t * D + c * N + i]) * (Rt[c * N + i] * wn[c * N + i] * r_s[c]);
        const float m = (g[0] + g[1] + g[2] + g[3]) / (float) HC;
        mixed[(size_t) t * N + i] = m;
        mixh[(size_t) t * N + i] = __float2half(m);
    }
    if (!w_inj) return;
    __shared__ float part[HC][HCM_WPR];
    const int r = warp / HCM_WPR, q = warp % HCM_WPR;
    constexpr int QLEN = D / HCM_WPR;
    float acc = 0.f;
    for (int i = q * QLEN + lane; i < (q + 1) * QLEN; i += 32)
        acc += __uint_as_float((unsigned) w_inj[(size_t) r * D + i] << 16) * (Rt[i] * wn[i] * r_s[i / N]);
    acc = pf_wsum(acc);
    if (lane == 0) part[r][q] = acc;
    __syncthreads();
    if (tid < HC) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < HCM_WPR; ++k) s += part[tid][k];
        inj[t * HC + tid] = s;
    }
}

// ---------------------------------------------------------------- routing
// row t (a warp): top 10 of the NEXP logits (the lower index on a tie), weights the selected softmax renormalized
__global__ void k_pf_top10(const float* __restrict__ logits, int C, int* __restrict__ topi, float* __restrict__ topw) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= C) return;
    float v[NEXP / 32];
#pragma unroll
    for (int i = 0; i < NEXP / 32; ++i) v[i] = logits[(size_t) t * (NEXP + 1) + lane + 32 * i];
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
        }
    }
    if (lane < TOPK) topw[t * TOPK + lane] = wk / z;
}
__global__ void k_pf_count(const int* __restrict__ topi, int P, int* __restrict__ cnt) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < P) atomicAdd(&cnt[topi[p]], 1);
}
// one block of NEXP threads: each expert's first job (ceil(count / PF_JOB) jobs each), the job count
__global__ void k_pf_jobbase(const int* __restrict__ cnt, int* __restrict__ jbase, int* __restrict__ njobs) {
    __shared__ int s[NEXP];
    const int e = threadIdx.x;
    const int nj = (cnt[e] + PF_JOB - 1) / PF_JOB;
    s[e] = nj;
    __syncthreads();
    for (int o = 1; o < NEXP; o <<= 1) {
        const int a = e >= o ? s[e - o] : 0;
        __syncthreads();
        s[e] += a;
        __syncthreads();
    }
    jbase[e] = s[e] - nj;
    if (e == NEXP - 1) njobs[0] = s[e];
}
// Job membership decides the reduction order for short jobs.
// in index order, so a pair always lands in the same job: the expert kernel splits the k-range of small jobs, so which
// job a pair's row is in decides its summation order. A block per expert scans the pairs, a ballot prefix sum per pass
constexpr int PF_FILL_THREADS = 256;
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
// Preserve the count copy and both hot/cold enqueue sites. A CTA owns
// eight experts. Each warp counts four 32-pair blocks. Then one warp
// per expert scans the 32 counts in input order, carrying across tiles.
inline bool pf_route_scan() {
    static const bool enabled = env_flag("FNX_PF_ROUTE_SCAN");
    return enabled;
}
#endif
}  // namespace

// Internal prefill-only entry points in kernels.cu and moe_mma.cu.
void qsa_select_pf(const float*, const uint16_t*, const KvPages&, float*, int*, int*,
                   int, const int*, int, int, void*, int, unsigned*, size_t);
#if !FNX_HIP && FNX_ARCH == 75
bool moe_pair75(const DW&, size_t, const BigJob*, const int*, int, const __half*, int, uint16_t*, cudaStream_t);
#endif

namespace {
#if !FNX_HIP && FNX_ARCH == 75 && FNX_Q4_35B
inline bool q4_vec75() {
    static const bool enabled = env_int("FNX_Q4_Q8_VEC", 0) != 0;
    return enabled;
}

// Local overload for the anonymous namespace's dense and HC launches.
// Outside it the non-template pf_common kernel still wins overload resolution;
// the shared expert explicitly selects this overload below.
template<class Half>
__global__ void k_q8s_f16(const int8_t* q, const uint16_t* d, size_t n, Half* out, bool vec = q4_vec75()) {
    const size_t first = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    const size_t stride = gridDim.x * size_t(blockDim.x);
    if (!vec || n % 32 || (uintptr_t(q) & 7) || (uintptr_t(out) & 15)) {
        for (size_t i = first; i < n; i += stride)
            out[i] = __float2half(__half2float(__ushort_as_half(d[i/32])) * float(q[i]));
        return;
    }
    for (size_t i = first; i < n / 8; i += stride) {
        const int lane = threadIdx.x & 3;
        const unsigned mask = 15u << (threadIdx.x & 28);
        const float scale = __shfl_sync(mask, lane ? 0.f : __half2float(__ushort_as_half(d[i/4])), 0, 4);
        const uint2 v = reinterpret_cast<const uint2*>(q)[i];
        unsigned packed[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned word = (j < 2 ? v.x : v.y) >> (16 * (j % 2));
            const __half2 h = __floats2half2_rn(scale * float(int8_t(word)), scale * float(int8_t(word >> 8)));
            packed[j] = __half_as_ushort(h.x) | (unsigned(__half_as_ushort(h.y)) << 16);
        }
        reinterpret_cast<uint4*>(out)[i] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    }
}
#endif
#if !FNX_HIP && FNX_ARCH == 75 && !FNX_27B
// One input tile per block. Atomics count only, never allocate output slots.
__global__ void k_route_hist75(const int* topi, int P, int* bins) {
    __shared__ int hist[NEXP];
    const int tid = threadIdx.x, p = blockIdx.x * PF_FILL_THREADS + tid;
    for (int e = tid; e < NEXP; e += PF_FILL_THREADS) hist[e] = 0;
    __syncthreads();
    if (p < P) atomicAdd(hist + topi[p], 1);
    __syncthreads();
    for (int e = tid; e < NEXP; e += PF_FILL_THREADS) bins[blockIdx.x * NEXP + e] = hist[e];
}

__global__ void k_route_prefix75(int* bins, int tiles) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= NEXP) return;
    int sum = 0;
    for (int t = 0; t < tiles; ++t) {
        int& n = bins[t * NEXP + e];
        const int count = n;
        n = sum;
        sum += count;
    }
}

__global__ void k_route_scatter75(const int* topi, int P, const int* cnt, const int* jbase,
                                  const int* bins, BigJob* gu, BigJob* dn) {
    constexpr int warps = PF_FILL_THREADS / 32;
    __shared__ unsigned char counts[warps][NEXP];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    for (int i = tid; i < warps * NEXP; i += PF_FILL_THREADS) counts[i / NEXP][i % NEXP] = 0;
    __syncthreads();
    const int p = blockIdx.x * PF_FILL_THREADS + tid, e = p < P ? topi[p] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    const int rank = __popc(peers & ((1u << lane) - 1u));
    if (e >= 0 && !rank) counts[warp][e] = __popc(peers);
    __syncthreads();
    if (p >= P) return;
    int slot = bins[blockIdx.x * NEXP + e] + rank;
#pragma unroll
    for (int w = 0; w < warps; ++w) if (w < warp) slot += counts[w][e];
    const int j = jbase[e] + slot / PF_JOB, k = slot % PF_JOB;
    gu[j].y[k] = p / TOPK;
    gu[j].out[k] = dn[j].y[k] = dn[j].out[k] = p;
    if (!k) {
        gu[j].w = dn[j].w = e;
        gu[j].n = dn[j].n = min(PF_JOB, cnt[e] - slot);
    }
}
#endif
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
__device__ __forceinline__ void pf_scan_jobs(const int* topi, int P, const int* cnt, const int* jbase,
                                            BigJob* gu, BigJob* dn) {
    constexpr int group = 8, tile = 1024;
    const int first = blockIdx.x * group;
    if (first >= NEXP) return;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    __shared__ int hist[group][33];
    int carry = 0;
    for (int start = 0; start < P; start += tile) {
        hist[warp][lane] = 0;
        __syncthreads();
        int expert[4], rank[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = start + i * PF_FILL_THREADS + tid;
            const int e = p < P ? topi[p] - first : -1;
            const unsigned peers = __match_any_sync(0xffffffffu, e);
            expert[i] = e;
            rank[i] = __popc(peers & ((1u << lane) - 1u));
            if (unsigned(e) < group && !rank[i]) hist[e][i * group + warp] = __popc(peers);
        }
        __syncthreads();
        const int count = hist[warp][lane];
        int sum = count;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const int prev = __shfl_up_sync(0xffffffffu, sum, d);
            if (lane >= d) sum += prev;
        }
        hist[warp][lane] = carry + sum - count;
        carry += __shfl_sync(0xffffffffu, sum, 31);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (unsigned(expert[i]) >= group) continue;
            const int e = first + expert[i], p = start + i * PF_FILL_THREADS + tid;
            const int s = hist[expert[i]][i * group + warp] + rank[i];
            const int j = jbase[e] + s / PF_JOB, k = s % PF_JOB;
            gu[j].y[k] = p / TOPK;
            gu[j].out[k] = dn[j].y[k] = dn[j].out[k] = p;
            if (!k) {
                gu[j].w = dn[j].w = e;
                gu[j].n = dn[j].n = min(PF_JOB, cnt[e] - s);
            }
        }
        __syncthreads();
    }
}
#endif
__global__ void __launch_bounds__(PF_FILL_THREADS) k_pf_fill(const int* __restrict__ topi, int P, const int* __restrict__ cnt,
                                                             const int* __restrict__ jbase, BigJob* __restrict__ gu, BigJob* __restrict__ dn
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
                                                             , bool scan = pf_route_scan()
#endif
                                                             ) {
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
    if (scan) return pf_scan_jobs(topi, P, cnt, jbase, gu, dn);
#endif
    const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (cnt[e] == 0) return;
    __shared__ int wsum[PF_FILL_THREADS / 32];
    int base = 0;
    for (int p0 = 0; p0 < P; p0 += PF_FILL_THREADS) {
        const int p = p0 + tid;
        const bool mine = p < P && topi[p] == e;
        const unsigned m = __ballot_sync(0xffffffffu, mine);
        if (lane == 0) wsum[warp] = __popc(m);
        __syncthreads();
        int before = 0, total = 0;
#pragma unroll
        for (int w = 0; w < PF_FILL_THREADS / 32; ++w) {
            before += w < warp ? wsum[w] : 0;
            total += wsum[w];
        }
        if (mine) {
            const int s = base + before + __popc(m & ((1u << lane) - 1u)), j = jbase[e] + s / PF_JOB, k = s % PF_JOB;
            gu[j].y[k] = p / TOPK;
            gu[j].out[k] = p;
            dn[j].y[k] = p;
            dn[j].out[k] = p;
            if (k == 0) {
                gu[j].w = dn[j].w = e;
                gu[j].n = dn[j].n = min(PF_JOB, cnt[e] - (s / PF_JOB) * PF_JOB);
            }
        }
        base += total;
        __syncthreads();
    }
}
// h = silu(gate) * up as f16 (the shared expert's down input)
__global__ void k_pf_swiglu(const float* __restrict__ gu, int ffs, int C, __half* __restrict__ h) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < C * ffs; e += gridDim.x * blockDim.x) {
        const int t = e / ffs, i = e % ffs;
        h[e] = __float2half(pf_silu(gu[(size_t) t * 2 * ffs + i]) * gu[(size_t) t * 2 * ffs + ffs + i]);
    }
}

}  // namespace

// ---------------------------------------------------------------- per-card buffers
// the chunk sums on the copy engines: f16 rows (parts of the chunk's rows, one a card), two sets by the sum's parity,
// a receive slot per reduce hop, flags [2 sets][PF_RING_STEPS] set by the previous card's stream; n*: the next card's;
// plan: this card's steps (pf_ring_plan.hpp)
struct Engine::PfRing {
#if !FNX_HOSTRING && FNX_NCARD == 2 && !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
    bool sm_direct = false;
#endif
    __half *send, *in[NCARD - 1][2], *ag[2];   // in, ag: host memory, written by the previous card
    __half *din[NCARD - 1][2], *dag[2];        // this card's own copies in device memory (the add and the output read these)
    __half *nin[NCARD - 1][2], *nag[2];
    unsigned *flags, *nflags;
    __half* pag[NCARD][2];   // every card's gathered rows and flags (the direct gather writes to all of them)
    unsigned* pflags[NCARD];
    int next_dev = 0;
    bool direct = false;     // the plan is pf_ring_plan_direct
    cudaEvent_t fence_ev = nullptr;   // FNX_PF_DMA_BARRIER=1
    bool send_kernel = false;  // FNX_PF_SEND=kernel
    bool dma_check = false;  // FNX_PF_DMA_CHECK=1: compare each DMA copy with its host source by a kernel
    bool dma = true;         // receive and gather by DMA into device memory (FNX_PF_DMA=0: kernels read host memory)
    std::vector<PfRingOp> plan;
};

constexpr int ATT_PIECES_MAX = 8;   // the attention exchange's pieces at most (FNX_PF_ATT_PIECES)
// rows of a card's attention-exchange flags (aflags [row][piece], row k set by card + k + 1): one per other card, with
// a floor of two, so two cards' flag allocation is three cards'. A flag count only: the receive blocks (arecv) and
// every loop over the senders take NCARD - 1
constexpr int ATT_FLAG_ROWS = NCARD - 1 > 2 ? NCARD - 1 : 2;

struct Engine::Pf {
    PfTiming timing;
    cublasHandle_t blas = nullptr;
    __half* wh;                       // a dense matrix as f16
    float* widx;                      // the indexer projections as f32 [640][N]
    __half* xh;                       // f16 activations, up to a chunk's rows of D
    float *R, *xf, *rs, *lo32, *up32, *mixed, *bo_a, *bo_f, *inj_a, *inj_f;
    __half* lo16;
    void* xq;                         // mixed as q8_1 (with a twin), for the experts through the decode kernels
    uint16_t* h16;                    // the experts' swiglu rows as f16, for the tensor-core down product
    bool moe_q8 = false;              // FNX_PF_MOE_Q8=1: the experts through the decode kernels' q8_1 arithmetic
    float *logits, *topw, *gu, *part, *shg;
    __half* shh;
    int *topi, *cnt, *jbase, *njobs;
    BigJob *jobs_gu, *jobs_dn;
    float *qkvz, *ab, *y32;
    float *gdn_xc, *gdn_sq;           // the recurrent core's conv outputs (rows of ch) and output square sums
    float* gdn_ch;                    // its sub-chunks' state-free parts (gdn_prompt_work_floats)
    // the chunk sums on the copy engines (FNX_PF_RING_SM=1: the SM ring instead): f16 rows in parts of the chunk,
    // two sets by the sum's parity; flags [2 sets][PF_RING_STEPS], set by the previous card's stream (seq: the sum's number)
    bool ring_sm = false;
    PfRing ring_ce;                   // the chunk sums on the copy engines
    // FNX_PF_RCCL=1 (AMD): the chunk sums through RCCL in place on ring_ce.dag[set] (rc_api: RcclApi*, rc_comm: this card's communicator). RCCL launches a group's collectives
    // at ncclGroupEnd, so what must follow a sum on its stream (the f32 conversion, the `done` event) waits in post until the prompt loop's per-card pass is closed
    bool rccl = false;
    bool rc_f32 = false;              // FNX_PF_RCCL_F32=1: the sums in f32
    const void* rc_api = nullptr;
    void* rc_comm = nullptr;
    std::vector<std::function<void()>> post;
    int dev = 0;
    unsigned seq = 0;
    unsigned ring_seq = 0;
#if FNX_HIP || !FNX_HOSTRING
    // FNX_PF_PEER small-chunk sum (pf_common.cuh k_pfa_*): this card's mailbox [2 sets][NCARD senders][a2a_rows * N] f32 and flags [NCARD], the peers' pointers, the push kernel's counter
    int a2a_rows = 0;
    float4* a2a_box = nullptr;
    unsigned* a2a_flag = nullptr;
    unsigned* a2a_cnt = nullptr;
    float4** a2a_peer_box_d = nullptr;     // device arrays of the peers' pointers (kernel arguments)
    unsigned** a2a_peer_flag_d = nullptr;
#endif
    // attention partials (attn_prompt's blocks per owner card) and those received from the other cards; each card's
    // receive slots and flags (slot k: from card + k + 1). FNX_PF_ATTN_DEC=1: the decode attention
    bool attn_dec = false;
    // two sets by the chunk's parity: with the overlap a chunk's merge waits until the next chunk's hc read is issued
    // (its exchange meanwhile on the links), so the next chunk's exchange must not land in the same buffers
    float *apart[2] = {}, *arecv[2] = {};
    unsigned* aflags[2] = {};         // [slot][piece]
    // the exchange in att_pieces pieces of the chunk's rows (FNX_PF_ATT_PIECES): a piece's partials go while the next
    // piece is computed, so only the last one's copy waits; ev_piece: a piece computed, ev_j: a set's sends on st2 done
    int att_pieces = 4;
    cudaEvent_t ev_piece[ATT_PIECES_MAX], ev_j[2];
    unsigned att_seq[2] = {};         // a set's exchange's sequence number
    int att_pend = -1, att_pend_rows = 0;   // the chunk whose merge waits (-1: none), its rows
    float* parecv[2][NCARD];
    unsigned* paflags[2][NCARD];
    // FNX_PFX_ATTN_DMA (default on): the other cards' partials are copied from the host receive buffer into device memory by the copy engine on st3, piece by
    // piece as their flags arrive, so the merge reads device memory (reading the mapped host buffer from the merge kernel stalls its SMs at PCIe speed)
    bool attn_dma = false;
    float* arecv_dev[2] = {};
    cudaStream_t st3 = nullptr;
    cudaEvent_t ev_r[2] = {}, ev_m[2] = {};   // ev_r: a set's copies done; ev_m: its merge done (the next copies into the buffer wait for it)
    int pdev[NCARD];
    float *qg, *k, *v, *att, *yidx, *qidx;
    int *cells, *ncells;
    float* scores;                    // QSA scores of a group's rows
    int qsa_pf_rows = 256;            // a group's rows for QSA's block selection (FNX_PF_QSA_ROWS, a multiple of MAXT)
    float *ple_emb, *ple_key, *ple_val, *ple_tmp;
    int* ctl;                         // [1 + chunk rows / MAXT][2]: the chunk's (position, tag), then each group's
    Ring ring;
    bool f16acc = false;
    // a pass's chunks: what a chunk carries from one layer, or one half, to the next (R, ctl, bo_f, inj_f, bo_a, inj_a
    // above point at the chunk's while it runs; [0] are those)
    int pass = 1;                     // chunks per pass: FNX_PF_PASS (default 2; 4 with an ExpertCache)
    float *Rk[Engine::PF_PASS], *bofk[Engine::PF_PASS], *injfk[Engine::PF_PASS], *boak[Engine::PF_PASS],
        *injak[Engine::PF_PASS];
    int* ctlk[Engine::PF_PASS];
    // FNX_PF_OVERLAP (default on): each chunk's sums go round the ring on ring_st while the next chunk of the pass computes;
    // ev_go: a half's output ready for its sum, ev_ra / ev_rf: its attention / FFN sum done
    bool overlap = false;
    cudaStream_t ring_st = nullptr;
    cudaEvent_t ev_go[Engine::PF_PASS], ev_ra[Engine::PF_PASS], ev_rf[Engine::PF_PASS];
    // FNX_PF_HCSPLIT: the hyper-connection read of a chunk is done on one card's part of the rows each (the part its ring sum finishes),
    // and the cards swap the resulting `mixed` rows (f32) through host memory on the copy engines, in hg_pieces pieces. A chunk keeps its own
    // `mixed` (mixedk): the reads of the pass's chunks come before their heavy halves. hg_in: the landing place of the other card's rows (two
    // sets by the swap's number), hg_flags[set][piece] set by the other card's stream (the swap's number); rg_*: the same for the residual
    // streams R at the end of the pass (the draft layer reads every row of R).
    bool down_lt = false;                // the cublasLt algorithm was found (NVIDIA only; HIP never sets it, but the hyper-connection checks read it)
#if !FNX_HIP
    // the hyper-connection down GEMM (320 x 10240, K = 10240) through cublasLt with ONE algorithm whose rows do not depend on the number of rows
    // (found at start by pf_lt_calibrate: equal to cublasGemmEx's choice at 4096 rows, and the same rows at 2048); FNX_PF_HCSPLIT only. cublasGemmEx
    // picks split-K 5 at 4096 rows and a k16 kernel at 2048, which rounds differently
    struct LtShape {
        int n = 0;
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
        bool ok = false;
    };
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulAlgo_t down_algo;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 0;
    std::vector<LtShape> lt_shapes;
#endif
    bool hcs = false;
    int hcs_mode = 0;                    // FNX_PF_HCSPLIT=1: only passes of whole 4096-row chunks are split (bit-identical to the unsplit path when the calibration found an algorithm); 2: any chunk of 512 rows or more (the last bits differ)
    int hg_pieces = 4;
    float* mixedk[Engine::PF_PASS] = {};
    float* hg_in[2] = {};
    unsigned* hg_flags[2] = {};
    float* nhg_in[2] = {};
    unsigned* nhg_flags[2] = {};
    float* rg_in[2] = {};
    unsigned* rg_flags = nullptr;   // [set][8]
    float* nrg_in[2] = {};
    unsigned* nrg_flags = nullptr;
    unsigned hg_seq = 0, rg_seq = 0;
    cudaEvent_t ev_hc[Engine::PF_PASS] = {}, ev_ag[Engine::PF_PASS] = {}, ev_rg[Engine::PF_PASS] = {};
    cudaStream_t ag_st = nullptr;        // the swaps' stream (not ring_st: a swap must not queue behind a sum that waits for the other card)
    bool hf16 = false;                   // FNX_PF_HCSPLIT_F16=1: the rows go as f16 (half the bytes); both cards then use f16-rounded `mixed` for every row
    __half* mixhk[Engine::PF_PASS] = {};
    // with an ExpertCache: a pass's expert tables (device, [NL][NEXP]; pinned copies to build them in) and the copies
    // into stage[l & 1] (on cs) of layer l's experts not in a slot, as many as fit; the rest are read in place
    char* stage[2] = {};
    size_t stage_bytes = 0;
    size_t stage_cap_bytes = 0;       // FNX_PF_STAGE_MIB << 20 (default 512 MiB borrowed, 384 MiB resident)
    size_t stage_slice_bytes = 0;     // FNX_PF_STAGE_SLICE_MIB << 20 (default 4 MiB; 0 = unlimited)
    bool stage_borrow = false;        // FNX_PF_STAGE_BORROW=1: borrow contiguous cold slots from ec.pool[arena_pool]
    bool stage_trim_last = true;      // FNX_PF_STAGE_TRIM_LAST=1: exclude layer NL - 1 from staging stats/copies
    bool short_stage = true;          // FNX_PF_SHORT_STAGE=1: 64-token threshold, on-demand cnt[e]>0 DMA for 64<=C<1024
    bool stage_stagger = false;       // FNX_PF_STAGE_STAGGER: split stage_in(l+1) into two staggered halves on HostRing
    int borrow_from = 0, borrow_to = 0;
    size_t alloc_bytes = 0;           // what the prompt path holds on this card (palloc's tally; the stages added later)
    int stage_rows = 0;               // FNX_PF_STAGE_ROWS (default 64 with short_stage, else 2048): shorter reads take the experts in place
    const char **ep_gu = nullptr, **ep_dn = nullptr, **ep_hgu = nullptr, **ep_hdn = nullptr;
    const char **ep_od_gu[2] = {}, **ep_od_dn[2] = {};
    const char **ep_od_hgu[2] = {}, **ep_od_hdn[2] = {};
    int* slot_h = nullptr;            // pinned: the ExpertCache's slot_of at the pass's start
    int* cnt_h = nullptr;             // pinned [NEXP]: per-expert router hit counts for short-prompt on-demand DMA
    cudaEvent_t ev_cnt = nullptr;
    int od_buf = 0;
    bool layer_has_cold[NL] = {};
    struct Copy {
        const char* src;
        char* dst;
        size_t n;
    };
    std::vector<Copy> copies[NL];
    size_t staged = 0, in_place = 0;  // the pass's expert bytes copied in, and left in RAM
    cudaStream_t cs = nullptr;
    cudaEvent_t ev_ready[2], ev_done[2];   // stage[k] filled; its layer's experts done with
    cudaEvent_t ev_h2d_win[2][2] = {};     // [0=attn H2D window, 1=moe_compute startup][stage slot 0/1]
};

namespace {
// out[t * ldo + r] = W[r] . X[t] for t < C: W f16 [rows][cols], X f16 [C][cols]
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
#include "pf_q8_imma.cuh"
enum PfAccScope { PfDense = 1, PfShared = 2, PfHC = 4 };
inline bool pf_f16acc(const Engine::Pf& p, PfAccScope scope) {
    static const auto mask = env_int("FNX_PF_F16ACC_SCOPE", -1);
    if (mask < -1 || mask > 7) throw std::runtime_error("FNX_PF_F16ACC_SCOPE: expected -1 or 0..7");
    if (mask >= 0) return (mask & scope) != 0;
    return p.f16acc;
}
#endif
void pf_gemm(Engine::Pf& p, const __half* W, int rows, int cols, const __half* X, int C, float* out, int ldo, cudaStream_t s) {
    if (std::getenv("FNX_PF_GEMM_LOG")) {   // each shape once (for tools/gemm_bench.cu)
        static std::set<std::tuple<int, int, int, int>> seen;
        if (seen.insert({rows, cols, C, ldo}).second) std::fprintf(stderr, "pf_gemm: rows %d cols %d C %d ldo %d\n", rows, cols, C, ldo);
    }
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
    if (pf_f16acc(p, out == p.lo32 ? PfHC : X == p.shh || out == p.shg ? PfShared : PfDense)) {
#else
    if (p.f16acc) {
#endif
        // f16 accumulation and output (llama.cpp's COMPUTE_16F on a V100), then to f32
        const __half one = __float2half(1.0f), zero = __float2half(0.0f);
        __half* tmp = reinterpret_cast<__half*>(p.up32);
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
        // draft fc_hid writes up32. Its xf input has been converted to xh,
        // so use xf for staging to avoid an overlapping half->float expand.
        if (out == p.up32) tmp = reinterpret_cast<__half*>(p.xf);
#endif
        ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, W, CUDA_R_16F, cols, X, CUDA_R_16F, cols, &zero, tmp,
                         CUDA_R_16F, rows, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm f16");
        k_f16_f32<<<grid_for((size_t) rows * C), 256, 0, s>>>(tmp, C, rows, out, ldo);
    } else {
        const float one = 1.0f, zero = 0.0f;
        ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, W, CUDA_R_16F, cols, X, CUDA_R_16F, cols, &zero, out,
                         CUDA_R_32F, ldo, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm");
    }
}
// out = W . xh for a split-layout Q8_0 matrix (dequantized to f16), xh: C rows of cols as f16 already in p.xh
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
void pf_dense_xh(Engine::Pf& p, const Q8S& w, int rows, int cols, int C, float* out, int ldo, cudaStream_t s, bool qkv = false) {
#else
void pf_dense_xh(Engine::Pf& p, const Q8S& w, int rows, int cols, int C, float* out, int ldo, cudaStream_t s) {
#endif
    auto measure=p.timing.scope("dense_q8",s);
    if (!w.q) throw std::runtime_error("prefill: a dense matrix without the split Q8_0 layout");
    if (cols % 32 != 0 || (size_t) cols > PF_WH) throw std::runtime_error("prefill: a dense matrix's rows don't fit the f16 staging");
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
    // The shared expert retains its own accumulation policy. For non-QKV
    // shapes wh is free: stage 32 codes and one float per activation block.
    if (pf_imma75() && out != p.shg && !(uintptr_t(w.q) & 15)) {
        const int blocks = cols/32;
        const int chunk = qkv ? C : int(PF_WH / (size_t(blocks)*18));
        for (int t = 0; t < C; t += chunk) {
            const int count = std::min(chunk, C-t);
            const auto xq = qkv ? pf_qkv75(p.xh, C, false, s)
                                : pf_quant75(p.wh, p.xh + size_t(t)*cols, count*blocks, s);
            k_pf_q8_imma75<<<dim3((rows+63)/64, (count+63)/64), 128, 0, s>>>(
                xq, w, count, rows, blocks, out + size_t(t)*ldo, ldo);
        }
        ckc(cudaGetLastError(), "prefill Q8 IMMA");
        return;
    }
#endif
    // in slices of rows that fit the staging buffer (each slice: its rows of out)
    const int slice = (int) std::min<size_t>(rows, PF_WH / cols / 128 * 128);   // whole 128-row tiles
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int nr = std::min(slice, rows - r0);
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
        pf_unpack_q8(w.q + size_t(r0)*cols, w.d + size_t(r0)*cols/32, size_t(nr)*cols, p.wh, s);
#else
        k_q8s_f16<<<grid_for((size_t) nr * cols), 256, 0, s>>>(w.q + (size_t) r0 * cols, w.d + (size_t) r0 * cols / 32, (size_t) nr * cols, p.wh);
#endif
        pf_gemm(p, p.wh, nr, cols, p.xh, C, out + r0, ldo, s);
    }
}
// the same from x (f32, C rows of cols), converted into p.xh first
void pf_dense(Engine::Pf& p, const Q8S& w, int rows, int cols, const float* x, int C, float* out, int ldo, cudaStream_t s) {
    k_f32_f16<<<grid_for((size_t) C * cols), 256, 0, s>>>(x, (size_t) C * cols, p.xh);
    pf_dense_xh(p, w, rows, cols, C, out, ldo, s);
}
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
static bool pf_compact75(const DW& w) {
    static const bool enabled=env_int("FNX_DENSE_COMPACT_PREFILL",env_flag("FNX_DENSE_Q8_COMPACT_V2"))!=0;
    return enabled && w.p && !w.s.q && w.s.d && w.p!=w.s.d;
}

void pf_dense_xh(Engine::Pf& p, const DW& w, int rows, int cols, int C, float* out, int ldo, cudaStream_t s, bool start_qkv = false) {
    bool qkv = false;
    // Main: pf_dense(Q), then pf_dense_xh(K,V). Draft: pf_dense(K,V).
    // Prepare even if the first matrix is native and only later ones are Q8.
    if (pf_imma75() && cols == N) {
        qkv = start_qkv || ((out == p.k || out == p.v) && rows == NKVH*HD && ldo == rows);
        if (start_qkv) pf_qkv75(p.xh, C, true, s);
    }
    if (pf_compact75(w)) {
        if (cols!=w.n_in || rows>w.n_out || cols%32 || cols+cols/32*18>D)
            throw std::runtime_error("prefill: invalid compact activation shape");
        // xh has C*D halfs. Keep the input intact for later projections.
        const auto xq=qkv ? pf_qkv75(p.xh,C,false,s)
                          : pf_quant75(p.xh+size_t(C)*cols,p.xh,C*(cols/32),s);
        return dense_prefill75(w,xq.q,xq.d,C,rows,out,ldo,s);
    }
    if (w.s.q) return pf_dense_xh(p,w.s,rows,cols,C,out,ldo,s,qkv);
#else
void pf_dense_xh(Engine::Pf& p, const DW& w, int rows, int cols, int C, float* out, int ldo, cudaStream_t s) {
    if (w.s.q) return pf_dense_xh(p,w.s,rows,cols,C,out,ldo,s);
#endif
    int slice = int(PF_WH / cols / 128) * 128;
    if (!slice || cols != w.n_in || rows > w.n_out || cols % type_info(w.type).block)
        throw std::runtime_error("prefill: invalid native dense slice");
    for (int first=0; first<rows; first+=slice) {
        int count = std::min(slice,rows-first);
        dense_quant_f16(w,first,count,p.wh,s);
        pf_gemm(p,p.wh,count,cols,p.xh,C,out+first,ldo,s);
    }
}
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
// A mixed QKV/gate pair used to be one Q8 matrix. Preserve its GEMM
// shape and slice boundaries even when the two dictionaries differ.
void pf_compact_qkvz(Engine::Pf& p, const DW& qkv, const DW& z, int C, cudaStream_t s) {
    constexpr int slice = int(PF_WH / N / 128) * 128;
    const int rows = qkv.n_out + z.n_out;
    if (pf_compact75(qkv) || pf_compact75(z)) {
        const auto xq=pf_qkv75(p.xh,C,true,s);
        auto project=[&](const DW& w,float* out) {
            if (pf_compact75(w)) return dense_prefill75(w,xq.q,xq.d,C,w.n_out,out,rows,s);
            if (w.s.q && !(uintptr_t(w.s.q)&15)) {
                k_pf_q8_imma75<<<dim3((w.n_out+63)/64,(C+63)/64),128,0,s>>>(
                    xq,w.s,C,w.n_out,N/32,out,rows);
                return ckc(cudaGetLastError(),"prefill mixed Q8 IMMA");
            }
            pf_dense_xh(p,w,w.n_out,N,C,out,rows,s);
        };
        project(qkv,p.qkvz);
        project(z,p.qkvz+qkv.n_out);
        return;
    }
    auto unpack = [&](const DW& w, int first, int count, __half* dst) {
        if (!count) return;
        if (!w.s.q) return dense_quant_f16(w, first, count, dst, s);
        const size_t off = size_t(first) * N;
        pf_unpack_q8(w.s.q + off, w.s.d + off / 32, size_t(count) * N, dst, s);
    };
    for (int first = 0; first < rows; first += slice) {
        const int count = std::min(slice, rows - first);
        const int head = std::clamp(qkv.n_out - first, 0, count);
        unpack(qkv, first, head, p.wh);
        unpack(z, std::max(0, first - qkv.n_out), count - head, p.wh + size_t(head) * N);
        pf_gemm(p, p.wh, count, N, p.xh, C, p.qkvz + first, rows, s);
    }
}
#endif
void pf_dense(Engine::Pf& p, const DW& w, int rows, int cols, const float* x, int C, float* out, int ldo, cudaStream_t s) {
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
    bool reuse = false, start_qkv = false;
    if (x == p.mixed && cols == N) {
        // The draft indexer does not overwrite HC's xh. A pending attention
        // merge can overwrite it before Q in multi-chunk passes.
        const bool q = out == p.qg && rows == NQH*2*HD;
        const bool kv = (out == p.k || out == p.v) && rows == NKVH*HD;
        reuse = pf_q8_vec() && (kv || (q && (p.R == p.Rk[0] || !p.overlap)));
        start_qkv = q || (kv && out == p.k);
    }
    if (!reuse) k_f32_f16<<<grid_for(size_t(C)*cols),256,0,s>>>(x,size_t(C)*cols,p.xh);
    pf_dense_xh(p,w,rows,cols,C,out,ldo,s,start_qkv);
#else
    k_f32_f16<<<grid_for(size_t(C)*cols),256,0,s>>>(x,size_t(C)*cols,p.xh);
    pf_dense_xh(p,w,rows,cols,C,out,ldo,s);
#endif
}
// out = W . x, f32 weights [rows][cols] and activations
void pf_sgemm(Engine::Pf& p, const float* W, int rows, int cols, const float* x, int C, float* out, int ldo) {
    cudaStream_t stream=nullptr;
#if !FNX_HIP
    if(p.timing.enabled())ckb(cublasGetStream(p.blas,&stream),"timing stream");
#endif
    auto measure=p.timing.scope("dense_f32",stream);
    const float one = 1.0f, zero = 0.0f;
    ckb(cublasSgemm(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, W, cols, x, cols, &zero, out, ldo), "sgemm");
}
#if !FNX_HIP
// the Lt problem for n rows of the down GEMM (cached): out[t][r] = W[r] . X[t], W f16 [LR][D], X f16 [n][D], out f32 [n][LR]
Engine::Pf::LtShape& pf_lt_shape(Engine::Pf& p, int n) {
    for (Engine::Pf::LtShape& s : p.lt_shapes)
        if (s.n == n) return s;
    p.lt_shapes.emplace_back();
    Engine::Pf::LtShape& s = p.lt_shapes.back();
    s.n = n;
    cublasLtMatmulDescCreate(&s.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const cublasOperation_t t = CUBLAS_OP_T, nn = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(s.desc, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof t);
    cublasLtMatmulDescSetAttribute(s.desc, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof nn);
    cublasLtMatrixLayoutCreate(&s.a, CUDA_R_16F, D, LR, D);
    cublasLtMatrixLayoutCreate(&s.b, CUDA_R_16F, D, n, D);
    cublasLtMatrixLayoutCreate(&s.c, CUDA_R_32F, LR, n, LR);
    cublasLtMatmulHeuristicResult_t chk;
    s.ok = cublasLtMatmulAlgoCheck(p.lt, s.desc, s.a, s.b, s.c, s.c, &p.down_algo, &chk) == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= p.lt_ws_bytes;
    return s;
}
// the down GEMM with the chosen algorithm (the caller checked p.down_lt); false: this shape does not take it (the plain call is made instead)
bool pf_down_lt(Engine::Pf& p, const __half* W, const __half* X, int n, float* out, cudaStream_t s) {
    if (n != 4096 && n != 2048) return false;   // the sizes the algorithm was calibrated at (the plain call picks its own for any other)
    Engine::Pf::LtShape& sh = pf_lt_shape(p, n);
    if (!sh.ok) return false;
    const float one = 1.0f, zero = 0.0f;
    ckb(cublasLtMatmul(p.lt, sh.desc, &one, W, sh.a, X, sh.b, &zero, out, sh.c, out, sh.c, &p.down_algo, p.lt_ws, p.lt_ws_bytes, s), "lt gemm");
    return true;
}
// at start: the algorithm for the down GEMM. Candidates come from cublasLt's heuristic at 4096 rows; one is taken when its rows equal cublasGemmEx's at 4096
// rows bit for bit, and its first and second half of the rows at 2048 equal its own at 4096. None: down_lt stays false (the split's results then differ in
// the last bits from the unsplit path's)
void pf_lt_calibrate(Engine::Pf& p, cudaStream_t s) {
    const int rows = LR, cols = D, C0 = 4096;
    p.lt_ws_bytes = 4 << 20;
    ckc(cudaMalloc(&p.lt_ws, p.lt_ws_bytes), "lt workspace");
    own_dev(p.lt_ws);
    ckb(cublasLtCreate(&p.lt), "lt create");
    {
        cublasLtHandle_t h = p.lt;
        const int d = current_card();
        own([d, h] { cudaSetDevice(d); cublasLtDestroy(h); });
    }
    std::vector<__half> hw((size_t) rows * cols), hx((size_t) C0 * cols);
    uint32_t st = 12345u;
    auto rnd = [&] { st = st * 1664525u + 1013904223u; return (float) ((st >> 9) & 0xFFFF) / 65536.f - 0.5f; };
    for (__half& v : hw) v = __float2half(rnd() * 0.2f);
    for (__half& v : hx) v = __float2half(rnd() * 6.f);
    __half *dw = nullptr, *dx = nullptr;
    float* dy = nullptr;
    ckc(cudaMalloc(&dw, hw.size() * 2), "calibrate");
    ckc(cudaMalloc(&dx, hx.size() * 2), "calibrate");
    ckc(cudaMalloc(&dy, (size_t) C0 * rows * 4), "calibrate");
    ckc(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "calibrate");
    ckc(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "calibrate");
    auto fetch = [&](size_t n) {
        std::vector<float> v(n);
        ckc(cudaMemcpy(v.data(), dy, n * 4, cudaMemcpyDeviceToHost), "calibrate");
        return v;
    };
    const float one = 1.0f, zero = 0.0f;
    ckc(cudaMemset(dy, 0xFF, (size_t) C0 * rows * 4), "calibrate");
    ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C0, cols, &one, dw, CUDA_R_16F, cols, dx, CUDA_R_16F, cols, &zero, dy, CUDA_R_32F, rows,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "calibrate gemm");
    ckc(cudaStreamSynchronize(s), "calibrate");
    const std::vector<float> ref = fetch((size_t) C0 * rows);
    Engine::Pf::LtShape sh4, sh2;
    auto mk = [&](Engine::Pf::LtShape& sh, int n) {
        sh.n = n;
        cublasLtMatmulDescCreate(&sh.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        const cublasOperation_t t = CUBLAS_OP_T, nn = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(sh.desc, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof t);
        cublasLtMatmulDescSetAttribute(sh.desc, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof nn);
        cublasLtMatrixLayoutCreate(&sh.a, CUDA_R_16F, cols, rows, cols);
        cublasLtMatrixLayoutCreate(&sh.b, CUDA_R_16F, cols, n, cols);
        cublasLtMatrixLayoutCreate(&sh.c, CUDA_R_32F, rows, n, rows);
    };
    mk(sh4, C0), mk(sh2, C0 / 2);
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &p.lt_ws_bytes, sizeof p.lt_ws_bytes);
    std::vector<cublasLtMatmulHeuristicResult_t> cand(32);
    int nc = 0;
    if (cublasLtMatmulAlgoGetHeuristic(p.lt, sh4.desc, sh4.a, sh4.b, sh4.c, sh4.c, pref, 32, cand.data(), &nc) != CUBLAS_STATUS_SUCCESS) nc = 0;
    for (int i = 0; i < nc && !p.down_lt; ++i) {
        cublasLtMatmulAlgo_t al = cand[(size_t) i].algo;
        cublasLtMatmulHeuristicResult_t chk;
        if (cand[(size_t) i].workspaceSize > p.lt_ws_bytes) continue;
        if (cublasLtMatmulAlgoCheck(p.lt, sh2.desc, sh2.a, sh2.b, sh2.c, sh2.c, &al, &chk) != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > p.lt_ws_bytes) continue;
        ckc(cudaMemset(dy, 0xFF, (size_t) C0 * rows * 4), "calibrate");
        if (cublasLtMatmul(p.lt, sh4.desc, &one, dw, sh4.a, dx, sh4.b, &zero, dy, sh4.c, dy, sh4.c, &al, p.lt_ws, p.lt_ws_bytes, s) != CUBLAS_STATUS_SUCCESS) continue;
        ckc(cudaStreamSynchronize(s), "calibrate");
        const std::vector<float> o4 = fetch((size_t) C0 * rows);
        if (std::memcmp(o4.data(), ref.data(), o4.size() * 4) != 0) continue;
        bool halves = true;
        for (int h = 0; h < 2 && halves; ++h) {
            ckc(cudaMemset(dy, 0xFF, (size_t) C0 * rows * 4), "calibrate");
            if (cublasLtMatmul(p.lt, sh2.desc, &one, dw, sh2.a, dx + (size_t) h * (C0 / 2) * cols, sh2.b, &zero, dy + (size_t) h * (C0 / 2) * rows, sh2.c,
                               dy + (size_t) h * (C0 / 2) * rows, sh2.c, &al, p.lt_ws, p.lt_ws_bytes, s) != CUBLAS_STATUS_SUCCESS) {
                halves = false;
                break;
            }
            ckc(cudaStreamSynchronize(s), "calibrate");
            const std::vector<float> o2 = fetch((size_t) C0 * rows);
            if (std::memcmp(o2.data() + (size_t) h * (C0 / 2) * rows, o4.data() + (size_t) h * (C0 / 2) * rows, (size_t) (C0 / 2) * rows * 4) != 0) halves = false;
        }
        if (!halves) continue;
        p.down_algo = al;
        p.down_lt = true;
    }
    cublasLtMatmulPreferenceDestroy(pref);
    for (Engine::Pf::LtShape* sh : {&sh4, &sh2}) {
        cublasLtMatmulDescDestroy(sh->desc), cublasLtMatrixLayoutDestroy(sh->a), cublasLtMatrixLayoutDestroy(sh->b), cublasLtMatrixLayoutDestroy(sh->c);
    }
    cudaFree(dw), cudaFree(dx), cudaFree(dy);
    std::fprintf(stderr, "fnx: prompt path card %d: hyper-connection down GEMM %s\n", p.dev,
                 p.down_lt ? "through cublasLt with an algorithm that gives the same rows at 2048 and 4096 rows (and cublasGemmEx's at 4096)"
                           : "has no row-count-independent algorithm: the split's results differ in the last bits from the unsplit path's");
}
#endif

#if !FNX_HIP && !FNX_HOSTRING && FNX_NCARD == 2
// Reassemble immutable HC weights into the existing f16 workspace. Keeping the
// full GEMM dimensions preserves its reduction order and needs no peer wait.
#if !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
__global__ void k_hc_q8s_vec75(Q8S first, Q8S second, size_t shard8, size_t total8, uint4* out) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < total8; i += size_t(gridDim.x)*blockDim.x) {
        const size_t part = i / shard8;
        const Q8S w = part % 2 ? second : first;
        out[i] = pf_q8_unpack8(w.q, w.d, (part / 2) * shard8 + i % shard8);
    }
}
#endif
__global__ void k_hc_q8s_f16(Q8S first, Q8S second, size_t shard, size_t total, __half* out) {
    for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < total;
         e += (size_t)gridDim.x * blockDim.x) {
        const size_t part = e / shard;
        const size_t src = (part / 2) * shard + e % shard;
        const Q8S w = part % 2 ? second : first;
        out[e] = __float2half(__half2float(__ushort_as_half(w.d[src / 32])) * (float)w.q[src]);
    }
}
#endif

#if !FNX_HOSTRING && FNX_NCARD == 2 && !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
// Full-row prep on both cards preserves R and injection for unsplit consumers
// (including DFlash2 taps). Project only the owned half. Each up tile releases
// its mixed rows to ag_st immediately. The two halves may differ by one row.
template<class Project>
void pf_hc_pipe75(Engine::Pf& p, int C, float* mixed, cudaStream_t s, Project project) {
    const auto part = pf_hc_partition75(C, p.dev);
    const int first = part.first, other = part.other, nr = part.rows, pieces = part.pieces;
    const unsigned seq = ++p.hg_seq;
    const int slot = seq & 1;
    const auto ag = p.ag_st;
    for (int i = 0; i < pieces; ++i) {
        const int a = nr*i/pieces, end = nr*(i+1)/pieces;
        project(first+a, a, end-a);
        ckc(cudaEventRecord(p.ev_hc[0], s), "hc tile ready");
        ckc(cudaStreamWaitEvent(ag, p.ev_hc[0], 0), "hc tile wait");
        ckc(cudaMemcpyAsync(p.nhg_in[slot] + size_t(a)*N, mixed + size_t(first+a)*N,
                            size_t(end-a)*N*sizeof(float), cudaMemcpyDefault, ag), "hc tile send");
        cud(cuStreamWriteValue32((CUstream)ag, (CUdeviceptr)(p.nhg_flags[slot]+i), seq, 0), "hc tile flag");
    }
    for (int i = 0; i < pieces; ++i) {
        const int a = (C-nr)*i/pieces, end = (C-nr)*(i+1)/pieces;
        cud(cuStreamWaitValue32((CUstream)ag, (CUdeviceptr)(p.hg_flags[slot]+i), seq, CU_STREAM_WAIT_VALUE_GEQ), "hc tile recv");
        ckc(cudaMemcpyAsync(mixed + size_t(other+a)*N, p.hg_in[slot] + size_t(a)*N,
                            size_t(end-a)*N*sizeof(float), cudaMemcpyDefault, ag), "hc tile unpack");
    }
    ckc(cudaEventRecord(p.ev_ag[0], ag), "hc tiles done");
    ckc(cudaStreamWaitEvent(s, p.ev_ag[0], 0), "hc tiles join");
    k_f32_f16<<<grid_for(size_t(C-nr)*N), 256, 0, s>>>(mixed + size_t(other)*N, size_t(C-nr)*N, p.xh + size_t(other)*N);
}
#endif

// the hyper-connection read for C rows (see hc.cuh for what it computes)
void pf_hc_read(Engine::Pf& p, float* R, const float* bo, const float* inj_prev, const LayerW& weights, int half,
                float eps, float* mixed, float* inject, int C, cudaStream_t s, __half* mixh = nullptr,
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
                const LayerW* peer = nullptr, bool pipe = false) {
#else
                const LayerW* peer = nullptr) {
#endif
    auto measure=p.timing.scope("hyper_connection",s);
    const float* w_norm = weights.hc_norm[half];
    const uint16_t* w_inj = inject ? weights.hc_inj[half] : nullptr;
    auto unpack = [&](const Q8S& local, const Q8S* remote, size_t shard) {
#if !FNX_HIP && !FNX_HOSTRING && FNX_NCARD == 2
        if (remote) {
            const Q8S first = p.dev == 0 ? local : *remote;
            const Q8S second = p.dev == 0 ? *remote : local;
#if !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
            if (pf_q8_vec() && shard % 32 == 0 && !((uintptr_t(first.q) | uintptr_t(second.q)) & 7)) {
                constexpr size_t total8 = size_t(LR)*D/8;
                k_hc_q8s_vec75<<<grid_for(total8), 256, 0, s>>>(first, second, shard/8, total8, (uint4*)p.wh);
                return;
            }
#endif
            k_hc_q8s_f16<<<grid_for((size_t) LR * D), 256, 0, s>>>(first, second, shard, (size_t) LR * D, p.wh);
            return;
        }
#else
        (void)remote; (void)shard;
#endif
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
        pf_unpack_q8(local.q, local.d, (size_t) LR * D, p.wh, s);
#else
        k_q8s_f16<<<grid_for((size_t) LR * D), 256, 0, s>>>(local.q, local.d, (size_t) LR * D, p.wh);
#endif
    };
    k_hcb_prep<<<C, HCB_THREADS, 0, s>>>(R, bo, inj_prev, w_norm, p.rs, p.xh, eps, w_inj, inject);   // the inject rows here
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
    static const bool trim_io = env_int("FNX_PF_HC_TRIM_IO", 0) != 0 && !std::getenv("FNX_PF_HC_CHECK");
    const bool trim = trim_io && !pipe;
    const bool half_acc = pf_f16acc(p, PfHC);
    int first = 0, nr = C;
#if !FNX_HOSTRING && FNX_NCARD == 2 && !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
    if (pipe) {
        const auto part = pf_hc_partition75(C, p.dev);
        first = part.first;
        nr = part.rows;
    }
#endif
    const __half* input = p.xh + size_t(first)*D;
    constexpr size_t matrix = size_t(LR) * D;
    static_assert(2 * matrix <= PF_WH);
    const auto down = weights.hc_down[half], up = weights.hc_up[half];
    const bool paired = trim && !peer && !((uintptr_t(down.q) | uintptr_t(up.q)) & 7);
    // A nonzero row offset or explicit mixh identifies pf_hc_read_rows.
    // Only hc_phase advances mixedk across consecutive chunks of the same
    // layer/half. Chunk zero always refreshes wh before any reuse.
    const bool split_rows = mixh || (p.hcs && R != p.R);
    if (paired) {
        if (!split_rows || p.mixed == p.mixedk[0])
            k_hc_trim_unpack75<<<grid_for(matrix/4), 256, 0, s>>>(down, up, reinterpret_cast<uint4*>(p.wh));
    } else unpack(down, peer ? &peer->hc_down[half] : nullptr, matrix / 2);
    if (trim && half_acc) {
        const __half one = __float2half(1.f), zero = __float2half(0.f);
        auto tmp = reinterpret_cast<__half*>(p.up32);
        ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, LR, nr, D, &one, p.wh, CUDA_R_16F, D, input, CUDA_R_16F, D,
                         &zero, tmp, CUDA_R_16F, LR, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "hc down half");
        k_hc_trim_lo75<<<grid_for(size_t(nr)*LR/2), 256, 0, s>>>(tmp, nr*LR/2, reinterpret_cast<__half2*>(p.lo16));
    } else if (!trim && pf_hc_epilogue() && !half_acc) {
        k_hc_down_silu75<<<dim3(LR/32, (nr+63)/64), 128, 0, s>>>(input, p.wh, nr, p.lo16);
    } else {
        if (!(p.down_lt && !half_acc && pf_down_lt(p, p.wh, input, nr, p.lo32, s)))
            pf_gemm(p, p.wh, LR, D, input, nr, p.lo32, LR, s);
        if (trim) k_hc_trim_lo75<<<grid_for(size_t(nr)*LR/2), 256, 0, s>>>(p.lo32, nr*LR/2, reinterpret_cast<__half2*>(p.lo16));
        else k_hcb_lo<<<grid_for((size_t) nr * LR), 256, 0, s>>>(p.lo32, nr * LR, p.lo16);
    }
    if (!paired) unpack(up, peer ? &peer->hc_up[half] : nullptr, size_t(N) * LR / 2);
    const auto wh_up = p.wh + (paired ? matrix : 0);
    auto project = [&](int row, int low, int count) {
        const auto lo = p.lo16 + size_t(low)*LR;
        const auto residual = R + size_t(row)*D;
        const auto rs = p.rs + size_t(row)*HC;
        auto dst = mixed + size_t(row)*N;
        auto dsth = (mixh ? mixh : p.xh) + size_t(row)*N;
        static const bool fuse = env_flag("FNX_PF_HC_UP_MIX") && !std::getenv("FNX_PF_HC_CHECK");
        if (!trim && fuse && !half_acc) {
            k_hc_up_mix75<<<dim3(N/32, (count+15)/16), 128, 0, s>>>(lo, p.wh, residual, w_norm, rs, count, dst, dsth);
            return;
        }
        // swap_join regenerates the other representation for every split row.
        if (trim && split_rows) {
            if (mixh) dst = nullptr;
            else dsth = nullptr;
        }
        if (half_acc) {
            // Use the tile's xh rows only. Earlier tiles have already stored mixh.
            auto tmp = trim ? reinterpret_cast<__half*>(p.up32) : p.xh + size_t(row)*D;
            const __half one = __float2half(1.0f), zero = __float2half(0.0f);
            ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, count, LR, &one, wh_up, CUDA_R_16F, LR, lo, CUDA_R_16F, LR, &zero, tmp,
                             CUDA_R_16F, D, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm f16 (hc up)");
            if (trim) {
                k_hc_trim_mix75<<<count, HCM_THREADS, 0, s>>>(residual, w_norm, rs, tmp, dst, dsth);
                return;
            }
            k_f16_f32<<<grid_for((size_t) D * count), 256, 0, s>>>(tmp, count, D, p.up32, D);
        } else {
            const float one = 1.0f, zero = 0.0f;
            ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, count, LR, &one, wh_up, CUDA_R_16F, LR, lo, CUDA_R_16F, LR, &zero, p.up32,
                             CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm (hc up)");
        }
        if (trim) k_hc_trim_mix75<<<count, HCM_THREADS, 0, s>>>(residual, w_norm, rs, p.up32, dst, dsth);
        else k_hcb_mixinj<<<count, HCM_THREADS, 0, s>>>(residual, w_norm, rs, p.up32, dst, dsth, nullptr, nullptr);
    };
#if !FNX_HOSTRING && FNX_NCARD == 2 && !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
    if (pipe) pf_hc_pipe75(p, C, mixed, s, project);
    else
#endif
        project(0, 0, C);
#else
    unpack(weights.hc_down[half], peer ? &peer->hc_down[half] : nullptr, (size_t) LR * D / 2);
#if !FNX_HIP
    if (!(p.down_lt && !p.f16acc && pf_down_lt(p, p.wh, p.xh, C, p.lo32, s)))
#endif
        pf_gemm(p, p.wh, LR, D, p.xh, C, p.lo32, LR, s);
    k_hcb_lo<<<grid_for((size_t) C * LR), 256, 0, s>>>(p.lo32, C * LR, p.lo16);
    unpack(weights.hc_up[half], peer ? &peer->hc_up[half] : nullptr, (size_t) N * LR / 2);
    if (p.f16acc) {
        // pf_gemm's f16 path stages through up32: here up32 is the result, so stage through xh (free once lo is made)
        const __half one = __float2half(1.0f), zero = __float2half(0.0f);
        ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, C, LR, &one, p.wh, CUDA_R_16F, LR, p.lo16, CUDA_R_16F, LR, &zero, p.xh,
                         CUDA_R_16F, D, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm f16 (hc up)");
        k_f16_f32<<<grid_for((size_t) D * C), 256, 0, s>>>(p.xh, C, D, p.up32, D);
    } else {
        const float one = 1.0f, zero = 0.0f;
        ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, C, LR, &one, p.wh, CUDA_R_16F, LR, p.lo16, CUDA_R_16F, LR, &zero, p.up32,
                         CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm (hc up)");
    }
    k_hcb_mixinj<<<C, HCM_THREADS, 0, s>>>(R, w_norm, p.rs, p.up32, mixed, mixh ? mixh : p.xh, nullptr, nullptr);   // prep made the inject rows
#endif
    // FNX_PF_HC_CHECK=1 (debugging): the inject rows the way k_hcb_mixinj made them, against prep's
    static const bool check = std::getenv("FNX_PF_HC_CHECK") != nullptr;
    if (check && w_inj) {
        float* ref = nullptr;
        float* scratch = nullptr;
        ckc(cudaMalloc(&ref, (size_t) C * HC * 4), "hc check");
        ckc(cudaMalloc(&scratch, (size_t) C * N * 4 * 2), "hc check");
        k_hcb_mixinj<<<C, HCM_THREADS, 0, s>>>(R, w_norm, p.rs, p.up32, scratch, reinterpret_cast<__half*>(scratch + (size_t) C * N), w_inj, ref);
        std::vector<float> a((size_t) C * HC), b(a.size());
        ckc(cudaMemcpyAsync(a.data(), ref, a.size() * 4, cudaMemcpyDeviceToHost, s), "hc check");
        ckc(cudaMemcpyAsync(b.data(), inject, b.size() * 4, cudaMemcpyDeviceToHost, s), "hc check");
        ckc(cudaStreamSynchronize(s), "hc check");
        double md = 0, mv = 0;
        for (size_t i = 0; i < a.size(); ++i) md = std::max(md, (double) std::fabs(a[i] - b[i])), mv = std::max(mv, (double) std::fabs(a[i]));
        std::fprintf(stderr, "hc check: inject largest difference %.3g of largest value %.3g\n", md, mv);
        cudaFree(ref), cudaFree(scratch);
    }
    ckc(cudaGetLastError(), "hc read");
}

// FNX_PF_HCSPLIT: pf_hc_read on rows [r0, r0 + nr) of a chunk: every per-row pointer moved to the rows, the scratch (xh, rs, lo, up) used from its start
void pf_hc_read_rows(Engine::Pf& p, float* R, const float* bo, const float* inj_prev, const LayerW& weights, int half,
                     float eps, float* mixed, float* inject, int r0, int nr, cudaStream_t s, __half* mixh,
                     const LayerW* peer) {
    pf_hc_read(p, R + (size_t) r0 * D, bo ? bo + (size_t) r0 * N : nullptr, inj_prev ? inj_prev + (size_t) r0 * HC : nullptr,
               weights, half, eps, mixed + (size_t) r0 * N, inject ? inject + (size_t) r0 * HC : nullptr,
               nr, s, mixh ? mixh + (size_t) r0 * N : nullptr, peer);
}

// FNX_PF_HCSPLIT: the cards swap the rows they own of M (C rows of row_elems f32; the part card g finishes, (g + 1) % NCARD, is its own) through host
// memory, in `pieces` pieces on stream s: this card's piece i to the other card's landing place `nin` (flag nflags[i] = seq after it), then the other card's
// piece i from `in` into M once flags[i] reaches seq. Two cards only. A piece's copy is queued behind the stream's earlier work, so s must have waited for
// the event that says M's own rows are final.
void pf_swap_rows(void* Mv, size_t row_bytes, int C, int g, int pieces, const void* inv, const unsigned* flags, void* ninv, unsigned* nflags, unsigned seq,
                  cudaStream_t s, PfTiming& timing) {
    auto measure=timing.scope("hcsplit_exchange_wait",s);
    char* M = (char*) Mv;
    const char* in = (const char*) inv;
    char* nin = (char*) ninv;
    const int own = (g + 1) % NCARD, peer = (g + NCARD - 1) % NCARD, peer_part = (peer + 1) % NCARD;
    auto b0 = [&](int part) { return part * C / NCARD; };
    const int ob = b0(own), oe = b0(own + 1), pb = b0(peer_part), pe = b0(peer_part + 1);
    for (int i = 0; i < pieces; ++i) {
        const int a = ob + (int) ((long) (oe - ob) * i / pieces), e = ob + (int) ((long) (oe - ob) * (i + 1) / pieces);
        if (e > a)
            ckc(cudaMemcpyAsync(nin + (size_t) (a - ob) * row_bytes, M + (size_t) a * row_bytes, (size_t) (e - a) * row_bytes, cudaMemcpyDefault, s),
                "swap send");
        cud(cuStreamWriteValue32((CUstream) s, (CUdeviceptr) (nflags + i), seq, 0), "swap flag");
    }
    for (int i = 0; i < pieces; ++i) {
        const int a = pb + (int) ((long) (pe - pb) * i / pieces), e = pb + (int) ((long) (pe - pb) * (i + 1) / pieces);
        cud(cuStreamWaitValue32((CUstream) s, (CUdeviceptr) (flags + i), seq, CU_STREAM_WAIT_VALUE_GEQ), "swap wait");
        if (e > a)
            ckc(cudaMemcpyAsync(M + (size_t) a * row_bytes, in + (size_t) (a - pb) * row_bytes, (size_t) (e - a) * row_bytes, cudaMemcpyDefault, s),
                "swap recv");
    }
}

// R = the embedding row in every stream
__global__ void k_pf_streams(const float* __restrict__ emb, float* __restrict__ R, int C) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) C * D; e += (size_t) gridDim.x * blockDim.x)
        R[e] = emb[e / D * N + e % N];
}

// ---- the chunk sum on the copy engines
// this card's addend into x: the routed experts' weighted rows plus the gated shared row (as ring_x makes it)
__global__ void k_pfr_addend(float* __restrict__ x, const float* __restrict__ part, const float* __restrict__ topw,
                             const float* __restrict__ logits, int C) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) C * N; e += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (e / N), i = (int) (e % N);
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) s = fmaf(topw[t * TOPK + k], part[((size_t) t * TOPK + k) * N + i], s);
        x[e] = fmaf(pf_sigm(logits[(size_t) t * (NEXP + 1) + NEXP]), part[((size_t) C * TOPK + t) * N + i], s);
    }
}


// the sum of x (C rows of N) over the cards on card g, one way round (each card's link is busy both ways already: it
// sends to g + 1 while it takes from g - 1; measured, the other direction at once halves both)
void pf_ring(Engine::Pf& p, int g, float* x, int C, const RingMoe* m, unsigned* err, cudaStream_t s, bool own_out = false) {
    auto measure=p.timing.scope("ring_ce",s);
    // Count reductions separately from attention exchanges so seq & 1u always alternates.
    // FNX_PF_HR_SMALL_1HOP must not overwrite r.ag[set] while the peer still reads it.
    const unsigned seq = ++p.ring_seq;
    if (m) k_pfr_addend<<<grid_for((size_t) C * N), 256, 0, s>>>(x, m->part, m->topw, m->logits, C);
#if FNX_HIP
    if (p.rccl) {
        const RcclApi& api = *(const RcclApi*) p.rc_api;
        const size_t n = (size_t) C * N;
        if (p.rc_f32) {   // FNX_PF_RCCL_F32=1: the f32 rows summed in place (twice the bytes of the f16 sum, no rounding of the cards' parts)
            const int r = api.AllReduce(x, x, n, RCCL_FLOAT32, RCCL_SUM, p.rc_comm, (void*) s);
            if (r != RCCL_SUCCESS) throw std::runtime_error(std::string("prefill: ncclAllReduce: ") + api.ErrorString(r));
            return;
        }
        __half* buf = p.ring_ce.dag[seq & 1u];
        k_pfr_pack<<<grid_for(n / 2), 256, 0, s>>>((const float2*) x, (int) (n / 2), (__half2*) buf, err);
        const int r = api.AllReduce(buf, buf, n, RCCL_FLOAT16, RCCL_SUM, p.rc_comm, (void*) s);
        if (r != RCCL_SUCCESS) throw std::runtime_error(std::string("prefill: ncclAllReduce: ") + api.ErrorString(r));
        p.post.push_back([&p, buf, x, n, err, s] { k_pfr_out_chk<<<grid_for(n / 2), 256, 0, s>>>((const __half2*) buf, (float2*) x, (int) (n / 2), err); });
        ckc(cudaGetLastError(), "ring");
        return;
    }
#endif
#if FNX_HIP || !FNX_HOSTRING
    if (p.a2a_rows > 0 && C <= p.a2a_rows && !own_out) {   // a small chunk: all-to-all and a local sum, one cross-card latency (bit-identical to the ring)
        const size_t slot4 = (size_t) p.a2a_rows * N / 4, set_off4 = (size_t) (seq & 1u) * NCARD * slot4;
        const int n4 = C * N / 4;
        k_pfa_push<<<grid_for((size_t) n4), 256, 0, s>>>((const float4*) x, n4, p.a2a_peer_box_d, p.a2a_peer_flag_d, p.a2a_cnt, g, seq, set_off4, slot4);
        k_pfa_sum<<<grid_for((size_t) n4), 256, 0, s>>>(x, C, p.a2a_box, p.a2a_flag, g, seq, set_off4, slot4, err);
        ckc(cudaGetLastError(), "ring (small chunk)");
        return;
    }
#endif
    pf_ring_run(p.ring_ce, p.dev, g, x, C, seq, err, s, own_out);
    ckc(cudaGetLastError(), "ring");
}

// the attention partials to their heads' cards: block k of apart to card k (into its slot for this card), then wait
// for the other cards' blocks of this card's heads. One receive set: a card's next exchange comes after a chunk sum that
// needs every card past its merge
// rows [r0, r0 + nr) of the partials to their heads' cards (piece i of the exchange, flag [slot][i] there)
void pf_attn_send(Engine::Pf& p, int set, int g, int C, int r0, int nr, int i, unsigned seq, cudaStream_t s) {
    auto measure=p.timing.scope("attention_exchange_send",s);
    const size_t blk = attn_prompt_block_floats(C), off = attn_prompt_block_floats(r0);
    for (int d = 1; d < NCARD; ++d) {
        const int k = (g + d) % NCARD, slot = (g - k + NCARD) % NCARD - 1;
        ckc(cudaMemcpyAsync(p.parecv[set][k] + slot * blk + off, p.apart[set] + k * blk + off,
                            attn_prompt_block_floats(nr) * sizeof(float), cudaMemcpyDefault, s), "attn copy");   // device -> host buffer
        cud(cuStreamWriteValue32((CUstream) s, (CUdeviceptr) (p.paflags[set][k] + slot * ATT_PIECES_MAX + i), seq, 0), "attn flag");
    }
}

// a prompt chunk's attention and the sends of its exchange (buffer set `set`): each piece of the rows' partials goes to
// its heads' cards (on st2) while the next piece is computed
void pf_attn_start(Engine::Pf& p, CardBuf& b, uint16_t* kc, uint16_t* vc, int g, int C, int set, cudaStream_t s) {
    auto measure=p.timing.scope("attention_compute",s);
    const unsigned seq = p.att_seq[set] = ++p.seq;
    const int n = p.att_pieces;
    for (int i = 0; i < n; ++i) {
        const int r0 = (int) ((long) C * i / n), r1 = (int) ((long) C * (i + 1) / n);
        attn_prompt(p.qg, kc, vc, b.pg, p.ctl, p.cells, p.ncells, g, C, r0, r1 - r0, p.apart[set], s);
        ckc(cudaEventRecord(p.ev_piece[i], s), "attn event");
        ckc(cudaStreamWaitEvent(b.st2, p.ev_piece[i], 0), "attn wait piece");
        pf_attn_send(p, set, g, C, r0, r1 - r0, i, seq, b.st2);
    }
    ckc(cudaEventRecord(p.ev_j[set], b.st2), "attn event");
    if (p.attn_dma) {
        const size_t blk = attn_prompt_block_floats(C);
        ckc(cudaStreamWaitEvent(p.st3, p.ev_m[set], 0), "attn recv reuse");
        for (int i = 0; i < n; ++i) {
            const int r0 = (int) ((long) C * i / n), r1 = (int) ((long) C * (i + 1) / n);
            const size_t off = attn_prompt_block_floats(r0);
            for (int slot = 0; slot < NCARD - 1; ++slot) {
                cud(cuStreamWaitValue32((CUstream) p.st3, (CUdeviceptr) (p.aflags[set] + slot * ATT_PIECES_MAX + i), seq, CU_STREAM_WAIT_VALUE_GEQ), "attn wait (dma)");
                ckc(cudaMemcpyAsync(p.arecv_dev[set] + slot * blk + off, p.arecv[set] + slot * blk + off, attn_prompt_block_floats(r1 - r0) * sizeof(float),
                                    cudaMemcpyDefault, p.st3), "attn recv copy");   // host buffer -> device, on the copy engine
            }
        }
        ckc(cudaEventRecord(p.ev_r[set], p.st3), "attn event");
    }
}
// its merge into att once the other cards' pieces are here and this card's sends are done; qg must still be the
// chunk's (the merge reads its gates)
void pf_attn_finish(Engine::Pf& p, int g, int C, int set, cudaStream_t s) {
    auto measure=p.timing.scope("attention_merge_wait",s);
    if (p.attn_dma) {
        ckc(cudaStreamWaitEvent(s, p.ev_r[set], 0), "attn recv join");
        ckc(cudaStreamWaitEvent(s, p.ev_j[set], 0), "attn join");
        attn_prompt_merge(p.apart[set] + (size_t) g * attn_prompt_block_floats(C), p.arecv_dev[set], p.qg, p.att, C, g, s);
        ckc(cudaEventRecord(p.ev_m[set], s), "attn merge event");
        return;
    }
    for (int slot = 0; slot < NCARD - 1; ++slot)
        for (int i = 0; i < p.att_pieces; ++i)
            cud(cuStreamWaitValue32((CUstream) s, (CUdeviceptr) (p.aflags[set] + slot * ATT_PIECES_MAX + i), p.att_seq[set],
                                    CU_STREAM_WAIT_VALUE_GEQ),
                "attn wait");
    ckc(cudaStreamWaitEvent(s, p.ev_j[set], 0), "attn join");
    attn_prompt_merge(p.apart[set] + (size_t) g * attn_prompt_block_floats(C), p.arecv[set], p.qg, p.att, C, g, s);
}
void pf_attention(Engine::Pf& p, CardBuf& b, uint16_t* kc, uint16_t* vc, int g, int C, cudaStream_t s) {
    pf_attn_start(p, b, kc, vc, g, C, 0, s);
    pf_attn_finish(p, g, C, 0, s);
}
}  // namespace

void Engine::pf_clear_ring(int c) {
    const Pf& p = *pf_[(size_t) c];
    if (!p.ring_sm) return;   // the decode ring's buffers otherwise
    ckc(cudaMemset(p.ring.in, 0, ring_in_words(pf_c_) * sizeof(unsigned long long)), "prompt ring clear");
    ckc(cudaMemset(p.ring.ag, 0, ring_ag_words(pf_c_) * sizeof(unsigned long long)), "prompt ring clear");
    ckc(cudaMemset(p.ring.flags, 0, ring_flag_words() * sizeof(unsigned)), "prompt ring clear");
}

void Engine::pf_seq_reset(unsigned start) {
    // every card idle first: a card's stream writes its numbers into the next cards' flags
    for (CardBuf* b : cb_) { ckc(cudaSetDevice(b->dev), "set"); ckc(cudaDeviceSynchronize(), "prompt sequence reset sync"); }
    for (int c = 0; c < NCARD; ++c) {
        Pf& p = *pf_[(size_t) c];
        if (p.att_pend >= 0) throw std::runtime_error("prefill: sequence numbers restarted with an attention merge pending");
        ckc(cudaSetDevice(p.dev), "set");
        ckc(cudaMemset(p.ring_ce.flags, 0, 2 * PF_RING_STEPS * sizeof(unsigned)), "prompt ring flags");
#if FNX_HIP || !FNX_HOSTRING
        if (p.a2a_flag) ckc(cudaMemset(p.a2a_flag, 0, NCARD * sizeof(unsigned)), "small-chunk sum flags");
#endif
        for (unsigned* f : p.aflags) ckc(cudaMemset(f, 0, ATT_FLAG_ROWS * ATT_PIECES_MAX * sizeof(unsigned)), "attention exchange flags");
        if (p.hcs) {
#if FNX_HOSTRING
            for (unsigned* f : p.hg_flags) std::memset(f, 0, 8 * sizeof(unsigned));
            std::memset(p.rg_flags, 0, 16 * sizeof(unsigned));
#else
            for (unsigned* f : p.hg_flags) ckc(cudaMemset(f, 0, 8 * sizeof(unsigned)), "column swap flags");
            ckc(cudaMemset(p.rg_flags, 0, 16 * sizeof(unsigned)), "row swap flags");
#endif
            p.hg_seq = p.rg_seq = 0;
        }
        p.seq = p.ring_seq = p.att_seq[0] = p.att_seq[1] = start;
    }
    for (CardBuf* b : cb_) { ckc(cudaSetDevice(b->dev), "set"); ckc(cudaDeviceSynchronize(), "prompt sequence reset sync"); }
}

void Engine::prefill_alloc() {
    if (!pf_.empty()) throw std::runtime_error("prefill_alloc: the prompt path's buffers exist already");
    pf_.resize(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        ckc(cudaSetDevice(b.dev), "set");
        size_t free0 = 0, tot0 = 0;
        ckc(cudaMemGetInfo(&free0, &tot0), "mem info");
        pf_card_bytes = 0;
        Pf* p = new Pf;
        ckb(cublasCreate(&p->blas), "create");
        {
            const int d = current_card();
            cublasHandle_t h = p->blas;
            own([d, h] { cudaSetDevice(d); cublasDestroy(h); });
            own([p] { delete p; });
        }
        ckb(cublasSetStream(p->blas, b.st), "stream");
        ckb(cublasSetMathMode(p->blas, CUBLAS_TENSOR_OP_MATH), "math mode");
        p->f16acc = env_flag("FNX_PF_F16ACC");
        const int ffs = w.ff1 - w.ff0, rs_qkvz = w.conv_ch() + w.nv() * HS;
        // the borrowed block (the recurrent snapshots): the phase region, then whole-chunk scratch; the rest on its own
        Arena big{(char*) b.snap_block, b.snap_block_bytes};
        // one region for the buffers of each phase of a layer: they never live at once (the FFN half's are read last
        // by the chunk sum's addend, on the stream before the next half starts)
        auto ffn_set = [&](Arena& a) {
            p->gu = a.take<float>((size_t) pf_c_ * TOPK * 2 * ffs);
            p->part = a.take<float>((size_t) (pf_c_ * TOPK + pf_c_) * N);
            p->shg = a.take<float>((size_t) pf_c_ * 2 * ffs);
            p->shh = a.take<__half>((size_t) pf_c_ * ffs);
            p->h16 = a.take<uint16_t>((size_t) pf_c_ * TOPK * ffs);
        };
        auto attn_set = [&](Arena& a) {
            p->qg = a.take<float>((size_t) pf_c_ * NQH * 2 * HD);
            p->k = a.take<float>((size_t) pf_c_ * NKVH * HD);
            p->v = a.take<float>((size_t) pf_c_ * NKVH * HD);
            p->att = a.take<float>((size_t) pf_c_ * w.nq * HD);
            p->yidx = a.take<float>((size_t) pf_c_ * qsa_rows());
            p->qidx = a.take<float>((size_t) pf_c_ * 512);
            p->cells = a.take<int>((size_t) pf_c_ * qsa_maxsel());
            p->ncells = a.take<int>(pf_c_);
            if (const char* qr = std::getenv("FNX_PF_QSA_ROWS")) {
                char* end = nullptr;
                const long v = std::strtol(qr, &end, 10);
                if (end == qr || *end || v < MAXT || v % MAXT)
                    throw std::runtime_error("FNX_PF_QSA_ROWS: a positive multiple of " + std::to_string(MAXT) + ", not '" + qr + "'");
                p->qsa_pf_rows = (int) v;
            }
            p->scores = a.take<float>((size_t) std::max(attn_rows(), p->qsa_pf_rows) * (max_ctx_ / 4));
            p->apart[0] = a.take<float>(NCARD * attn_prompt_block_floats(pf_c_));
        };
        auto rec_set = [&](Arena& a) {
            p->qkvz = a.take<float>((size_t) pf_c_ * rs_qkvz);
            p->ab = a.take<float>((size_t) pf_c_ * 2 * w.nv());
            p->y32 = a.take<float>((size_t) pf_c_ * w.nv() * HS);
            p->gdn_xc = a.take<float>((size_t) pf_c_ * w.conv_ch());
            p->gdn_sq = a.take<float>((size_t) pf_c_ * w.nv() * 4);
            p->gdn_ch = a.take<float>(gdn_prompt_work_floats(pf_c_, w.nv()));
        };
        auto ple_set = [&](Arena& a) {
            p->ple_key = a.take<float>((size_t) pf_c_ * D);
            p->ple_val = a.take<float>((size_t) pf_c_ * N);
            p->ple_tmp = a.take<float>((size_t) 2 * MAXT * D);
        };
        size_t phase = 0;
        {
            Arena dry{nullptr, SIZE_MAX};
            ffn_set(dry), phase = std::max(phase, dry.off), dry.off = 0;
            attn_set(dry), phase = std::max(phase, dry.off), dry.off = 0;
            rec_set(dry), phase = std::max(phase, dry.off), dry.off = 0;
            ple_set(dry), phase = std::max(phase, dry.off);
        }
        char* region = big.fits(phase) ? big.take<char>(phase) : palloc<char>(phase);
        for (auto set : {0, 1, 2, 3}) {
            Arena a{region, phase};
            if (set == 0) ffn_set(a);
            else if (set == 1) attn_set(a);
            else if (set == 2) rec_set(a);
            else ple_set(a);
        }
        auto from_big = [&](size_t floats) { return big.fits(floats * sizeof(float)) ? big.take<float>(floats) : palloc<float>(floats); };
        p->up32 = from_big(std::max<size_t>((size_t) pf_c_ * D, (size_t) pf_c_ * NQH * 2 * HD / 2 + 16));
        p->xf = from_big((size_t) pf_c_ * D);
        p->bo_a = from_big((size_t) pf_c_ * N);
        p->widx = from_big((size_t) qsa_rows() * N);
        p->wh = palloc<__half>(PF_WH);
        p->xh = palloc<__half>((size_t) pf_c_ * D);
        p->R = palloc<float>((size_t) pf_c_ * D);
        p->rs = palloc<float>((size_t) pf_c_ * HC);
        p->lo32 = palloc<float>((size_t) pf_c_ * LR);
        p->lo16 = palloc<__half>((size_t) pf_c_ * LR);
        p->mixed = palloc<float>((size_t) pf_c_ * N);
        p->bo_f = palloc<float>((size_t) pf_c_ * N);
        p->inj_a = palloc<float>((size_t) pf_c_ * HC);
        p->inj_f = palloc<float>((size_t) pf_c_ * HC);
        p->moe_q8 = env_flag("FNX_PF_MOE_Q8");
        if (p->moe_q8) {
            p->xq = palloc<uint8_t>((size_t) pf_c_ * q8_1_bytes(N));
            q8_twin(p->xq, (size_t) pf_c_ * q8_1_bytes(N), palloc<int8_t>((size_t) pf_c_ * N), palloc<float>((size_t) pf_c_ * N / 32));
            const void* q = p->xq;
            own([q] { q8_untwin(q); });
        }
        p->logits = palloc<float>((size_t) pf_c_ * (NEXP + 1));
        p->topw = palloc<float>((size_t) pf_c_ * TOPK);
        p->topi = palloc<int>((size_t) pf_c_ * TOPK);
        p->cnt = palloc<int>(NEXP);
        p->jbase = palloc<int>(NEXP);
        p->njobs = palloc<int>(2);
        p->jobs_gu = palloc<BigJob>(pf_jobs_);
        p->jobs_dn = palloc<BigJob>(pf_jobs_);
        p->ple_emb = palloc<float>((size_t) pf_c_ * N);
        p->ctl = palloc<int>((size_t) (1 + (pf_c_ / MAXT)) * 2);
        p->ring_sm = env_int("FNX_PF_RING_SM", 0) != 0;   // strata-split: the chunk sums go through host memory on the copy engines; FNX_PF_RING_SM=1 is the GPU-thread ring (slower, kept as the fallback path)
        p->ring = b.ring;
        if (p->ring_sm) {   // ~140 MB a card at 1,024 rows a chunk
            p->ring.f32 = false;   // HOSTRING: the prompt path's sums are fp16 on every count; FNX_RING_F32 is the decode ring's
            p->ring.rows = pf_c_;
            p->ring.in = hpalloc<unsigned long long>(ring_in_words(pf_c_));
            p->ring.ag = hpalloc<unsigned long long>(ring_ag_words(pf_c_));
            p->ring.flags = hpalloc<unsigned>(ring_flag_words());
        }
        {
            PfRing& r = p->ring_ce;
#if FNX_HIP
            r.dma = env_int("FNX_PF_DMA", 0) != 0;
#else
            r.dma = env_int("FNX_PF_DMA", FNX_HOSTRING ? 1 : 0) != 0;
#endif
            const size_t share = (size_t) (pf_c_ + NCARD - 1) / NCARD * N;   // a card's share of the rows
            r.send = palloc<__half>(share);
            for (int k = 0; k < 2; ++k) {
#if FNX_HIP
                if (pf_peer_) {   // device memory on this card: the previous card's kernels store into it
                    for (int h = 0; h < NCARD - 1; ++h) r.in[h][k] = ppalloc<__half>(share);
                    r.ag[k] = ppalloc<__half>((size_t) pf_c_ * N);
                } else
#endif
                {
                    for (int h = 0; h < NCARD - 1; ++h) r.in[h][k] = hpalloc<__half>(share);   // a slot per reduce hop
                    r.ag[k] = hpalloc<__half>((size_t) pf_c_ * N);
                }
#if FNX_HIP
                {   // RCCL also uses dag when the host DMA path is disabled.
#else
                if (r.dma) {
#endif
                    for (int h = 0; h < NCARD - 1; ++h) r.din[h][k] = palloc<__half>(share);
                    r.dag[k] = palloc<__half>((size_t) pf_c_ * N);
                }
            }
#if FNX_HIP
            if (pf_peer_) r.flags = ppalloc<unsigned>(2 * PF_RING_STEPS);
            else
#endif
            r.flags = hpalloc<unsigned>(2 * PF_RING_STEPS);
#if FNX_HOSTRING && FNX_NCARD == 2 && !FNX_HIP && !FNX_27B
            // For a cap below 1024 the original fp16 sets cannot fit 512 fp32 rows.
            if (hr_small_enabled() && pf_c_ < 1024)
                for (int k = 0; k < 2; ++k)
                    r.ag[k] = hpalloc<__half>((size_t) 2 * std::min(512, pf_c_) * N);
#endif
#if FNX_HIP || !FNX_HOSTRING
            if (
#if FNX_HIP
                pf_peer_
#else
                true
#endif
            ) {   // the small-chunk sum: FNX_PF_A2A_ROWS rows at most (0: always the ring)
#if FNX_HIP
                const long long ar = env_int("FNX_PF_A2A_ROWS", 256);
#else
                const long long ar = env_int("FNX_PF_A2A_ROWS", 0);
#endif
                p->a2a_rows = (int) std::min<long long>(std::max<long long>(ar, 0), pf_c_);
                if (p->a2a_rows > 0) {
                    p->a2a_box = ppalloc<float4>((size_t) 2 * NCARD * p->a2a_rows * N / 4);
                    p->a2a_flag = ppalloc<unsigned>(NCARD);
                    p->a2a_cnt = palloc<unsigned>(1);
                    p->a2a_peer_box_d = palloc<float4*>(NCARD);
                    p->a2a_peer_flag_d = palloc<unsigned*>(NCARD);
                }
            }
#endif
        }
        p->dev = b.dev;
#if FNX_HIP
        if (rccl_on_) {
            p->rccl = true;
            p->rc_f32 = env_int("FNX_PF_RCCL_F32", 0) != 0;
            p->rc_api = &static_cast<RcclState*>(rccl_.get())->api;
            p->rc_comm = static_cast<RcclState*>(rccl_.get())->comm[(size_t) c];
        }
#endif
        p->attn_dec = env_flag("FNX_PF_ATTN_DEC");
        p->apart[1] = palloc<float>(NCARD * attn_prompt_block_floats(pf_c_));   // set 0 is in the attention phase's region
        for (int s = 0; s < 2; ++s) {
            p->arecv[s] = hpalloc<float>((NCARD - 1) * attn_prompt_block_floats(pf_c_));
            p->aflags[s] = hpalloc<unsigned>(ATT_FLAG_ROWS * ATT_PIECES_MAX);   // [slot][piece]
        }
        if (const char* ap = std::getenv("FNX_PF_ATT_PIECES")) {
            char* end = nullptr;
            const long v = std::strtol(ap, &end, 10);
            if (end == ap || *end || v < 1 || v > ATT_PIECES_MAX)
                throw std::runtime_error("FNX_PF_ATT_PIECES: 1 to " + std::to_string(ATT_PIECES_MAX) + ", not '" + ap + "'");
            p->att_pieces = (int) v;
        }
        for (cudaEvent_t& e : p->ev_piece) {
            ckc(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
            own_event(e);
        }
        for (cudaEvent_t& e : p->ev_j) {
            ckc(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
            own_event(e);
        }
        const long long prio_sw = env_int("FNX_PF_STREAM_PRIO", 1);
        if (prio_sw != 0 && prio_sw != 1)
            throw std::runtime_error("FNX_PF_STREAM_PRIO: want 0 or 1, got " + std::to_string(prio_sw));
        const bool stream_prio = prio_sw != 0;
        const long long stagger_sw = env_int("FNX_PF_STAGE_STAGGER", FNX_HOSTRING && stream_prio ? 1 : 0);
        if (stagger_sw != 0 && stagger_sw != 1)
            throw std::runtime_error("FNX_PF_STAGE_STAGGER: want 0 or 1, got " + std::to_string(stagger_sw));
        const bool stage_stagger = stagger_sw != 0;
        const long long short_sw = env_int("FNX_PF_SHORT_STAGE", 1);
        if (short_sw != 0 && short_sw != 1)
            throw std::runtime_error("FNX_PF_SHORT_STAGE: want 0 or 1, got " + std::to_string(short_sw));
        const bool short_stage = short_sw != 0;
        const long long trim_sw = env_int("FNX_PF_STAGE_TRIM_LAST", 1);
        if (trim_sw != 0 && trim_sw != 1)
            throw std::runtime_error("FNX_PF_STAGE_TRIM_LAST: want 0 or 1, got " + std::to_string(trim_sw));
        const bool stage_trim_last = trim_sw != 0;
        const long long slice_mib = env_int("FNX_PF_STAGE_SLICE_MIB", 4);
        if (slice_mib < 0 || slice_mib > 4096)
            throw std::runtime_error("FNX_PF_STAGE_SLICE_MIB: want 0..4096 MiB, got " + std::to_string(slice_mib));
        const size_t stage_slice_bytes = (size_t) slice_mib << 20;
#if FNX_HIP
        // HIP: the copy-engine receive is opt-in (FNX_PF_DMA=1, see r.dma above: a DMA read of a peer's host stores was not always complete on gfx1201), so the attention
        // partials' copy is opt-in too: FNX_PFX_ATTN_DMA=1 turns it on
        p->attn_dma = env_int("FNX_PFX_ATTN_DMA", 0) != 0;
#else
        p->attn_dma = env_int("FNX_PFX_ATTN_DMA", FNX_HOSTRING ? 1 : 0) != 0;
#endif
        if (p->attn_dma) {
            for (int s2 = 0; s2 < 2; ++s2) {
                p->arecv_dev[s2] = palloc<float>((NCARD - 1) * attn_prompt_block_floats(pf_c_));
                ckc(cudaEventCreateWithFlags(&p->ev_r[s2], cudaEventDisableTiming), "event");
                own_event(p->ev_r[s2]);
                ckc(cudaEventCreateWithFlags(&p->ev_m[s2], cudaEventDisableTiming), "event");
                own_event(p->ev_m[s2]);
            }
            pf_create_stream(&p->st3, stream_prio, true, "stream");
        }
        p->Rk[0] = p->R, p->bofk[0] = p->bo_f, p->injfk[0] = p->inj_f, p->ctlk[0] = p->ctl, p->boak[0] = p->bo_a,
        p->injak[0] = p->inj_a;
        {
            // the hyper-connection split (below) wants 4 chunks to a pass: a chunk's swap and sum then hide behind the other chunks' work (2: no gain)
            bool hcs_wanted = false;
#if !FNX_HIP
            hcs_wanted = NCARD == 2 && !p->ring_sm && env_int("FNX_PF_OVERLAP", 1) != 0 && env_int("FNX_PF_HCSPLIT", 1) != 0;
#endif
            const int def_pass = pf_pass_pick_ > 0 ? pf_pass_pick_ : (w.ec.n_slots || hcs_wanted ? 4 : 2);
            const long long pass = env_int("FNX_PF_PASS", def_pass);   // with an ExpertCache, staging amortizes over more
            if (pass < 1 || pass > PF_PASS) throw std::runtime_error("FNX_PF_PASS: 1 to " + std::to_string(PF_PASS) + ", got " + std::to_string(pass));
            p->pass = (int) pass;
            for (int k = 1; k < p->pass; ++k) {
                p->Rk[k] = palloc<float>((size_t) pf_c_ * D);
                p->bofk[k] = palloc<float>((size_t) pf_c_ * N);
                p->injfk[k] = palloc<float>((size_t) pf_c_ * HC);
                p->ctlk[k] = palloc<int>((size_t) (1 + (pf_c_ / MAXT)) * 2);
                p->boak[k] = palloc<float>((size_t) pf_c_ * N);
                p->injak[k] = palloc<float>((size_t) pf_c_ * HC);
            }
            p->overlap = !p->ring_sm && env_int("FNX_PF_OVERLAP", 1) != 0;
            if (p->overlap) {
                pf_create_stream(&p->ring_st, stream_prio, true, "ring stream");
                for (int k = 0; k < PF_PASS; ++k)
                    for (cudaEvent_t* e : {&p->ev_go[k], &p->ev_ra[k], &p->ev_rf[k]}) {
                        ckc(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
                        own_event(*e);
                    }
            }
            // FNX_PF_HCSPLIT (NVIDIA, two cards, the copy-engine ring): see Pf
#if !FNX_HIP
            const long long hcs_force = env_int("FNX_PF_HCS_FORCE", -1);
            if (hcs_force < -1 || hcs_force > 2)
                throw std::runtime_error("FNX_PF_HCS_FORCE: want -1..2, got " + std::to_string(hcs_force));
            p->hcs_mode = hcs_force >= 0 ? (int) hcs_force : (int) env_int("FNX_PF_HCSPLIT", 2);   // on by default (mode 2 since owner 11-03; mode 1 is bit-identical to the unsplit path): used only if the calibration finds the algorithm
            p->hcs = NCARD == 2 && p->overlap && !p->ring_sm && p->hcs_mode != 0;
#endif
            if (p->hcs) {
            const long long np = env_int("FNX_PF_HCSPLIT_PIECES", !FNX_HOSTRING && FNX_ARCH == 75 ? 1 : 4);
                if (np < 1 || np > 8) throw std::runtime_error("FNX_PF_HCSPLIT_PIECES: 1 to 8, got " + std::to_string(np));
                p->hg_pieces = (int) np;
                p->hf16 = env_int("FNX_PF_HCSPLIT_F16", 0) != 0;
#if !FNX_HIP
                if (env_int("FNX_PF_HCSPLIT_LT", 1) != 0) pf_lt_calibrate(*p, b.st);
#endif
                pf_create_stream(&p->ag_st, stream_prio, true, "swap stream");
                if (p->hf16)
                    for (int k = 0; k < p->pass; ++k) p->mixhk[k] = palloc<__half>((size_t) pf_c_ * N);
                const size_t share = (size_t) (pf_c_ + NCARD - 1) / NCARD;
                p->mixedk[0] = p->mixed;
                for (int k = 1; k < p->pass; ++k) p->mixedk[k] = palloc<float>((size_t) pf_c_ * N);
                for (int k = 0; k < 2; ++k) {
                    p->hg_in[k] = hpalloc<float>(share * N);
                    p->hg_flags[k] = hpalloc<unsigned>(8);
                }
                for (int k = 0; k < 2; ++k) p->rg_in[k] = hpalloc<float>(share * D);
                p->rg_flags = hpalloc<unsigned>(16);
                for (int k = 0; k < PF_PASS; ++k)
                    for (cudaEvent_t* e : {&p->ev_hc[k], &p->ev_ag[k], &p->ev_rg[k]}) {
                        ckc(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
                        own_event(*e);
                    }
            }
        }
        if (w.ec.n_slots) {   // the stages themselves: prefill_stages, once the experts' places are final
            p->short_stage = short_stage;
            p->stage_trim_last = stage_trim_last;
            p->stage_stagger = stage_stagger;
            p->stage_slice_bytes = stage_slice_bytes;
            const long long stage_rows = env_int("FNX_PF_STAGE_ROWS", short_stage ? 64 : 2048);
            if (stage_rows < 0 || stage_rows > INT32_MAX)
                throw std::runtime_error("FNX_PF_STAGE_ROWS: want tokens >= 0, got " + std::to_string(stage_rows));
            p->stage_rows = (int) stage_rows;
            p->ep_gu = (const char**) palloc<char*>((size_t) NL * NEXP);
            p->ep_dn = (const char**) palloc<char*>((size_t) NL * NEXP);
            ckc(cudaMallocHost(&p->ep_hgu, (size_t) NL * NEXP * sizeof(char*)), "pinned tables");
            own_pinned(p->ep_hgu);
            ckc(cudaMallocHost(&p->ep_hdn, (size_t) NL * NEXP * sizeof(char*)), "pinned tables");
            own_pinned(p->ep_hdn);
            ckc(cudaMallocHost(&p->slot_h, (size_t) NL * NEXP * sizeof(int)), "pinned slots");
            own_pinned(p->slot_h);
            ckc(cudaMallocHost(&p->cnt_h, (size_t) NEXP * sizeof(int)), "pinned cnt");
            own_pinned(p->cnt_h);
            ckc(cudaEventCreateWithFlags(&p->ev_cnt, cudaEventDisableTiming), "event");
            own_event(p->ev_cnt);
            for (int k = 0; k < 2; ++k) {
                p->ep_od_gu[k] = (const char**) palloc<char*>((size_t) NEXP);
                p->ep_od_dn[k] = (const char**) palloc<char*>((size_t) NEXP);
                ckc(cudaMallocHost(&p->ep_od_hgu[k], (size_t) NEXP * sizeof(char*)), "pinned od tables");
                own_pinned(p->ep_od_hgu[k]);
                ckc(cudaMallocHost(&p->ep_od_hdn[k], (size_t) NEXP * sizeof(char*)), "pinned od tables");
                own_pinned(p->ep_od_hdn[k]);
            }
            pf_create_stream(&p->cs, stream_prio, false, "copy stream");
            for (int k = 0; k < 2; ++k) {
                for (cudaEvent_t* e : {&p->ev_ready[k], &p->ev_done[k]}) {
                    ckc(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
                    own_event(*e);
                }
                for (int w2 = 0; w2 < 2; ++w2) {
                    ckc(cudaEventCreateWithFlags(&p->ev_h2d_win[w2][k], cudaEventDisableTiming), "event");
                    own_event(p->ev_h2d_win[w2][k]);
                }
            }
        }
        p->alloc_bytes = pf_card_bytes;
        pf_[c] = p;
        if (env_flag("FNX_PF_TIMING"))
            std::fprintf(stderr, "prefill buffers on card %d: %zu MiB (%zu MiB free before)\n", c, pf_card_bytes >> 20, free0 >> 20);
    }
    {   // the hyper-connection split runs on every card or on none; mode 1 needs the calibrated algorithm on every card
        bool all = true, asked = false;
        for (int c = 0; c < NCARD; ++c) {
            asked = asked || pf_[c]->hcs;
            all = all && pf_[c]->hcs && pf_[c]->down_lt;
        }
        for (int c = 0; c < NCARD; ++c) pf_[c]->hcs = all;
        if (asked && !all)
            std::fprintf(stderr, "fnx: prompt path: the hyper-connection read stays on both cards (no cublasLt algorithm that gives the same rows at 2048 and 4096 rows on this card)\n");
        else if (all)
            std::fprintf(stderr, "fnx: prompt path: the hyper-connection read is split between the cards (%s)\n", pf_[0]->hcs_mode == 1 ? "same results as the unsplit read" : "results differ in the last bits");
    }
    for (int c = 0; c < NCARD; ++c)
        for (int k = 0; k < NCARD; ++k) {
            for (int s = 0; s < 2; ++s) {
                pf_[c]->parecv[s][k] = pf_[k]->arecv[s];
                pf_[c]->paflags[s][k] = pf_[k]->aflags[s];
            }
            pf_[c]->pdev[k] = pf_[k]->dev;
        }
    for (int c = 0; c < NCARD; ++c) {
        Pf& p = *pf_[c];
        const Pf& n = *pf_[(c + 1) % NCARD];
        p.ring.next_in = n.ring.in;
        p.ring.next_ag = n.ring.ag;
        p.ring.next_flags = n.ring.flags;
        PfRing& r = p.ring_ce;
        for (int k = 0; k < 2; ++k) {
            for (int h = 0; h < NCARD - 1; ++h) r.nin[h][k] = n.ring_ce.in[h][k];
            r.nag[k] = n.ring_ce.ag[k];
        }
        r.nflags = n.ring_ce.flags;
        r.next_dev = n.dev;
#if FNX_HIP || !FNX_HOSTRING
        if (p.a2a_rows > 0) {
            ckc(cudaSetDevice(p.dev), "set");
            float4* boxes[NCARD];
            unsigned* flags[NCARD];
            for (int d = 0; d < NCARD; ++d) boxes[d] = pf_[d]->a2a_box, flags[d] = pf_[d]->a2a_flag;
            ckc(cudaMemcpy(p.a2a_peer_box_d, boxes, sizeof boxes, cudaMemcpyHostToDevice), "a2a boxes");
            ckc(cudaMemcpy(p.a2a_peer_flag_d, flags, sizeof flags, cudaMemcpyHostToDevice), "a2a flags");
        }
#endif
        if (p.hcs) {
            for (int k = 0; k < 2; ++k) p.nhg_in[k] = n.hg_in[k], p.nhg_flags[k] = n.hg_flags[k];
            for (int k = 0; k < 2; ++k) p.nrg_in[k] = n.rg_in[k];
            p.nrg_flags = n.rg_flags;
        }
        for (int d = 0; d < NCARD; ++d) {
            r.pflags[d] = pf_[d]->ring_ce.flags;
            for (int k = 0; k < 2; ++k) r.pag[d][k] = pf_[d]->ring_ce.ag[k];
        }
        // the all-gather: HIP defaults to the direct gather (a ring of host-to-host forwards costs 1/3 of the prompt time on four cards),
        // CUDA to the ring; FNX_PF_GATHER=ring|direct chooses
        const char* gather = std::getenv("FNX_PF_GATHER");
#if FNX_HIP
        r.direct = !(gather && std::strcmp(gather, "ring") == 0);
#else
        r.direct = gather && std::strcmp(gather, "direct") == 0;
#endif
        // HIP: the copy-engine receive/gather is opt-in (FNX_PF_DMA=1). On gfx1201 a DMA read of a peer's host stores was not always complete when the flag
        // said so (FNX_PF_DMA_CHECK=1 finds it; answers varied from start to start), and it was not faster; the kernel reads are repeatable
#if FNX_HIP
        r.dma = env_int("FNX_PF_DMA", 0) != 0;
#else
        r.dma = env_int("FNX_PF_DMA", FNX_HOSTRING ? 1 : 0) != 0;
#endif
        r.dma_check = env_int("FNX_PF_DMA_CHECK", 0) != 0;
        if (env_int("FNX_PF_DMA_BARRIER", 0) != 0) {
            ckc(cudaSetDevice(p.dev), "set");
            ckc(cudaEventCreateWithFlags(&r.fence_ev, cudaEventDisableTiming), "event");
            own_event(r.fence_ev);
        }
        { const char* sk = std::getenv("FNX_PF_SEND"); r.send_kernel = sk && std::strcmp(sk, "kernel") == 0; }
        r.plan = r.direct ? pf_ring_plan_direct(NCARD, c) : pf_ring_plan(NCARD, c);
    }
    // the flags as cudaMalloc left them could hold anything, and a wait passes on any flag >= its number
    const long long seq0 = env_int("FNX_PF_SEQ_START", 0);
    if (seq0 < 0 || seq0 > (long long) UINT32_MAX)
        throw std::runtime_error("FNX_PF_SEQ_START: want 0.." + std::to_string(UINT32_MAX) + ", got " + std::to_string(seq0));
    pf_seq_reset((unsigned) seq0);
}

void arena_slots_cold(const ExpertCache& ec, int from, int to, const double* host_score, int total_experts,
                      int* host_slot_of_out, void* st);
void arena_refill_prompt_hot(const CardW& w, ExpertCache& ec, const std::vector<double>& static_score,
                             const int* prompt_hits, double w_prompt, int hi_slot, int lo_slot,
                             cudaStream_t st, bool sync_stream,
                             const char** pin_epg = nullptr, const char** pin_epd = nullptr,
                             int* pin_slot_of = nullptr, int* pin_owner = nullptr, unsigned char* pin_ref = nullptr);

namespace {
bool pf_stage_auto() {
    const char* value = std::getenv("FNX_PF_STAGE_MIB");
    return value && !std::strcmp(value, "auto");
}

__global__ void k_pf_accum_hits(const int* cnt, int* dst) {
    for (int e = threadIdx.x; e < NEXP; e += blockDim.x) dst[e] += cnt[e];
}

struct PfV3Card {
    int dev = -1;
    int base_pass = 2;
    int* prompt_hits_d = nullptr;
    int* prompt_hits_h = nullptr;
    int* pin_owner = nullptr;
    unsigned char* pin_ref = nullptr;
    int pin_cap = 0;
    cudaEvent_t ev_hits = nullptr;
    int chunk_borrow_from = 0;
    int stage_slot_from = 0;
    bool refill_dispatched = false;
    bool xpass_prefetched_l0 = false;
    bool tables_built = false;
    bool la_pre_mask[NL][NEXP] = {};
    int la_max_fit[NL] = {};
    int la_n_pre[NL] = {};

    ~PfV3Card() {
        if (dev >= 0) cudaSetDevice(dev);
        if (prompt_hits_d) cudaFree(prompt_hits_d);
        if (prompt_hits_h) cudaFreeHost(prompt_hits_h);
        if (pin_owner) cudaFreeHost(pin_owner);
        if (pin_ref) cudaFreeHost(pin_ref);
        if (ev_hits) cudaEventDestroy(ev_hits);
    }
};

struct PfV3EngineCtx {
    PfV3Card cards[NCARD];
    bool initialized = false;
    bool borrow_active = false;
    bool hits_dirty = false;
    bool hits_d2h_issued = false;
    int active_pass_cur = 2;
    bool keep_borrow_next = false;
    bool has_preplanned_dyn = false;
    PfDynBorrowPlan preplanned_dyn[NCARD] = {};
    int future_kv_lent[NCARD] = {};
    bool stage_refill_on = false;
    double refill_weight = 1.0;
    bool q8_kv_guard_on = true;
    bool dyn_pass_on = false;
    bool xpass_prefetch_on = false;
    int hcs_force = -1;
    bool lookahead_filter_on = false;
    int lookahead_pct = 70;
};

std::mutex g_pf_v3_mu;
std::map<const Engine*, std::shared_ptr<PfV3EngineCtx>> g_pf_v3_map;

std::shared_ptr<PfV3EngineCtx> pf_v3_get_ctx(const Engine* eng, bool* created_out = nullptr) {
    std::lock_guard<std::mutex> lk(g_pf_v3_mu);
    auto& sp = g_pf_v3_map[eng];
    const bool created = !sp;
    if (created) sp = std::make_shared<PfV3EngineCtx>();
    if (created_out) *created_out = created;
    return sp;
}

void pf_v3_erase_ctx(const Engine* eng) {
    std::shared_ptr<PfV3EngineCtx> victim;
    {
        std::lock_guard<std::mutex> lk(g_pf_v3_mu);
        auto it = g_pf_v3_map.find(eng);
        if (it != g_pf_v3_map.end()) {
            victim = std::move(it->second);
            g_pf_v3_map.erase(it);
        }
    }
}

void pf_v3_ensure_card_buffers(PfV3Card& vc, int dev, int n_slots) {
    vc.dev = dev;
    ckc(cudaSetDevice(dev), "v3 set dev");
    const size_t n_all = (size_t) NL * NEXP;
    if (!vc.prompt_hits_d) ckc(cudaMalloc(&vc.prompt_hits_d, n_all * sizeof(int)), "v3 hits d");
    if (!vc.prompt_hits_h) ckc(cudaMallocHost(&vc.prompt_hits_h, n_all * sizeof(int)), "v3 hits h");
    if (!vc.ev_hits) ckc(cudaEventCreateWithFlags(&vc.ev_hits, cudaEventDisableTiming), "v3 ev_hits");
    if (n_slots > vc.pin_cap) {
        if (vc.pin_owner) { cudaFreeHost(vc.pin_owner); vc.pin_owner = nullptr; }
        if (vc.pin_ref) { cudaFreeHost(vc.pin_ref); vc.pin_ref = nullptr; }
        ckc(cudaMallocHost(&vc.pin_owner, (size_t) n_slots * sizeof(int)), "v3 pin_owner");
        ckc(cudaMallocHost(&vc.pin_ref, (size_t) n_slots), "v3 pin_ref");
        vc.pin_cap = n_slots;
    }
}

double pf_env_double_bounded(const char* name, double def, double lo, double hi) {
    const char* s = std::getenv(name);
    if (!s || !*s) return def;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s || *end || !std::isfinite(v) || v < lo || v > hi)
        throw std::runtime_error(std::string(name) + ": want " + std::to_string(lo) + ".." + std::to_string(hi) + ", got '" + s + "'");
    return v;
}

long long pf_stage_limit_mib(bool borrow) {
    const long long fallback = borrow ? 512 : 384;
    const long long mib = pf_stage_auto() ? fallback : env_int("FNX_PF_STAGE_MIB", fallback);
    if (mib < 0 || mib > 16384)
        throw std::runtime_error("FNX_PF_STAGE_MIB: want 0..16384 MiB, got " + std::to_string(mib));
    return mib;
}

bool pf_stage_borrow_on(const Model& m, int c) {
    const long long v = env_int("FNX_PF_STAGE_BORROW", 1);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_PF_STAGE_BORROW: want 0 or 1, got " + std::to_string(v));
    const CardW& w = m.cards[(size_t) c];
    return v != 0 && m.arena && w.ec.n_slots > 0 && w.ec.arena_pool >= 0;
}
}  // namespace
}  // namespace fnx

#include "pf_cpu_cold.cuh"

namespace fnx {

size_t Engine::pf_stage_bytes(int c) const {
    const CardW& w = m_.cards[c];
    if (!w.ec.n_slots) return 0;
    const bool borrow = pf_stage_borrow_on(m_, c);
    const long long stage_mib = pf_stage_limit_mib(borrow);
    if (borrow) return 0;
    const long long trim_sw = env_int("FNX_PF_STAGE_TRIM_LAST", 1);
    if (trim_sw != 0 && trim_sw != 1)
        throw std::runtime_error("FNX_PF_STAGE_TRIM_LAST: want 0 or 1, got " + std::to_string(trim_sw));
    const int l_end = trim_sw != 0 ? NL - 1 : NL;
    // a stage holds the largest active layer's experts not in a slot at the start, FNX_PF_STAGE_MIB at most
    size_t most = 0;
    for (int l = 0; l < l_end; ++l) {
        size_t n = 0;
        for (int e = 0; e < NEXP; ++e) n += m_.resident[(size_t) l][(size_t) e] ? 0 : 1;
        most = std::max(most, n * (w.L[(size_t) l].gu_e_stride + w.L[(size_t) l].down_e_stride));
    }
    // An arena can lend more experts after construction. Initial residency
    // alone can leave zero/tiny DMA stages and force those later misses through
    // mapped host reads. Reserve a measured floor BEFORE sizing the arena; the
    // constructor already budgets both stages and can re-place cold experts.
    const bool q4_floor = FNX_Q4_35B && max_ctx_ > 262144;
    const bool fnx_floor = !FNX_Q4_35B && !FNX_27B && max_ctx_ > 131072 && most == 0;
    const long long arena_mib = env_int("FNX_PF_ARENA_STAGE_MIB",
        FNX_ARCH == 75 && m_.arena && (q4_floor || fnx_floor) ? 128 : 0);
    if (arena_mib < 0 || arena_mib > 4096)
        throw std::runtime_error("FNX_PF_ARENA_STAGE_MIB: want 0..4096 MiB");
    if (m_.arena && arena_mib) {
        size_t layer_max = 0;
        for (int l = 0; l < l_end; ++l)
            layer_max = std::max(layer_max, (size_t) NEXP * (w.L[(size_t) l].gu_e_stride + w.L[(size_t) l].down_e_stride));
        most = std::max(most, std::min(layer_max, (size_t) arena_mib << 20));
    }
    return std::min(most, (size_t) stage_mib << 20);
}

void Engine::prefill_stages() {
#if !FNX_HIP && FNX_CPU_COLD_BUILD && !FNX_Q4_35B && !FNX_27B
    if (std::getenv("FNX_PF_CPU_COLD_MAX_K")) pf_cpu_cold_register_engine(this, pf_c_);
#endif
    const bool auto_cap = pf_stage_auto();
    for (int c = 0; c < NCARD; ++c) {
        Pf& p = *pf_[c];
        if (p.stage[0]) throw std::runtime_error("prefill_stages: card " + std::to_string(c) + " has its stages already");
        if (!m_.cards[c].ec.n_slots) continue;
        const bool borrow = pf_stage_borrow_on(m_, c);
        const long long stage_mib = pf_stage_limit_mib(borrow);
        p.stage_cap_bytes = (size_t) stage_mib << 20;
        if (borrow) {
            p.stage_borrow = p.stage_cap_bytes > 0;
            p.stage_bytes = 0;
            if (env_flag("FNX_PF_TIMING")) {
                const size_t report_mib = auto_cap ? 1024 : (p.stage_cap_bytes >> 20);
                std::fprintf(stderr, "prefill on card %d: passes of %d chunks, borrowed stages up to %zu MiB%s\n", c, p.pass,
                             report_mib, auto_cap ? " (auto)" : "");
            }
            continue;
        }
        p.stage_bytes = pf_stage_bytes(c);
        if (!p.stage_bytes) continue;
        ckc(cudaSetDevice(p.dev), "set");
        pf_card_bytes = p.alloc_bytes;   // palloc's out-of-memory message says what this card's prompt path holds
        for (char*& st : p.stage) st = palloc<char>(p.stage_bytes);
        p.alloc_bytes = pf_card_bytes;
        if (env_flag("FNX_PF_TIMING"))
            std::fprintf(stderr, "prefill on card %d: passes of %d chunks, stages of %zu MiB\n", c, p.pass, p.stage_bytes >> 20);
    }
}

// the draft layer over a chunk's rows, for its state only (its K/V and QSA keys; its outputs over a prompt are never
// read): row t's source is the chunk's final residual (p.R, as the last layer's FFN-half read leaves it), paired with
// the token after the row. As mtp_enqueue up to its attention, every card computing every row (no sums across them)
// Completed pooled keys live in the paged pool. Carry only the raw keys
// that the next chunk or decode window can still use to complete a pool.
__global__ void k_qsa_copy_tail(uint16_t* to, int to_rows, const uint16_t* from, int from_rows, int end) {
    const int pos = end - QSA_RAW_TAIL + blockIdx.x;
    if (pos < 0) return;
    const int i = threadIdx.x;
    to[(size_t) (pos % to_rows) * QSA_KEY + i] = from[(size_t) (pos % from_rows) * QSA_KEY + i];
}

void Engine::prefill_draft(int C, int set, int pos) {
    const float eps = m_.eps;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        Pf& p = *pf_[c];
        const MtpCard& mc = mtp_->cards[c];
        const LayerW& L = mc.L;
        cudaStream_t s = b.st;
        ckc(cudaSetDevice(b.dev), "set");
        // the next tokens' embeddings: rows 1.. of this chunk's, then the token after it (ple_emb is free past the PLE layer)
        if (C > 1) ckc(cudaMemcpyAsync(p.ple_emb, pf_emb_[set] + N, (size_t) (C - 1) * N * 4, cudaMemcpyHostToDevice, s), "draft emb");
        ckc(cudaMemcpyAsync(p.ple_emb + (size_t) (C - 1) * N, pf_after_[set], (size_t) N * 4, cudaMemcpyHostToDevice, s), "draft after");
        rms_norm_rows(p.ple_emb, mc.norm_emb, p.mixed, C, N, eps, s);   // mixed: free until the hc read below
        pf_dense(p, mc.fc_emb.s, N, N, p.mixed, C, p.bo_f, N, s);
        // the source: one RMS over the four streams, then fc_hidden per stream (HC * C rows of N)
        rms_norm_rows(p.R, mc.norm_hid, p.xf, C, D, eps, s);
        pf_dense(p, mc.fc_hid.s, N, N, p.xf, HC * C, p.up32, N, s);
        add_streams(p.up32, p.bo_f, p.R, C, s);
        pf_hc_read(p, p.R, nullptr, nullptr, L, 0, eps, p.mixed, nullptr, C, s);
        if (L.idx_wq) {
            k_bf16_f32<<<grid_for((size_t) 512 * N), 256, 0, s>>>(L.idx_wq, (size_t) 512 * N, p.widx);
            k_bf16_f32<<<grid_for((size_t) 128 * N), 256, 0, s>>>(L.idx_wk, (size_t) 128 * N, p.widx + (size_t) 512 * N);
            pf_sgemm(p, p.widx, qsa_rows(), N, p.mixed, C, p.yidx, qsa_rows());
        } else {
            pf_dense(p, L.idx_qk.s, qsa_rows(), N, p.mixed, C, p.yidx, qsa_rows(), s);
        }
        const int scratch_rows = qsa_ring_rows();
        k_qsa_copy_tail<<<QSA_RAW_TAIL, QSA_KEY, 0, s>>>(b.qsa_ring_scratch, scratch_rows, b.mtp_qsa_ring, QSA_DECODE_ROWS, pos);
        qsa_index(p.yidx, L.idx_qn, L.idx_kn, b.qsa_ring_scratch, b.mtp_qsa_pooled, b.pg, p.qidx, p.ctl, C, eps,
                  rope_of(b.mrope), s, scratch_rows);
        k_qsa_copy_tail<<<QSA_RAW_TAIL, QSA_KEY, 0, s>>>(b.mtp_qsa_ring, QSA_DECODE_ROWS, b.qsa_ring_scratch, scratch_rows, pos + C);
        pf_dense(p, L.wk, NKVH * HD, N, p.mixed, C, p.k, NKVH * HD, s);
        pf_dense(p, L.wv, NKVH * HD, N, p.mixed, C, p.v, NKVH * HD, s);
        attn_prep(nullptr, p.k, L.q_norm, L.k_norm, 0, NKVH, p.ctl, C, eps, rope_of(b.mrope), s);
        kv_append(p.k, p.v, b.mtp_kc, b.mtp_vc, b.pg, b.att_ring.card, C, p.ctl, s);
        ckc(cudaGetLastError(), "draft layer (prompt)");
    }
}

void Engine::prefill(const std::vector<int>& tokens, int after) {
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("prefill: a window is not committed");
    if (mtp_ && after < 0) throw std::runtime_error("prefill: the draft layer needs the token after the last row");
    if (pf_[0]->seq >= PF_SEQ_RESET || pf_[0]->ring_seq >= PF_SEQ_RESET) {
        std::fprintf(stderr, "fnx: prompt ring sequence numbers at %u: flags zeroed, numbers from 0 again\n",
                     std::max(pf_[0]->seq, pf_[0]->ring_seq));
        pf_seq_reset(0);
    }
    const long long refill_sw = env_int("FNX_PF_STAGE_REFILL", 0);
    if (refill_sw != 0 && refill_sw != 1)
        throw std::runtime_error("FNX_PF_STAGE_REFILL: want 0 or 1, got " + std::to_string(refill_sw));
    const double refill_w = pf_env_double_bounded("FNX_PF_REFILL_WEIGHT", 1.0, 0.0, 1000.0);
    const long long kv_guard_sw = env_int("FNX_Q8_KV_GUARD", 1);
    if (kv_guard_sw != 0 && kv_guard_sw != 1)
        throw std::runtime_error("FNX_Q8_KV_GUARD: want 0 or 1, got " + std::to_string(kv_guard_sw));
    const long long dyn_pass_sw = env_int("FNX_PF_DYN_PASS", 1);
    if (dyn_pass_sw != 0 && dyn_pass_sw != 1)
        throw std::runtime_error("FNX_PF_DYN_PASS: want 0 or 1, got " + std::to_string(dyn_pass_sw));
    const long long xpass_sw = env_int("FNX_PF_XPASS_PREFETCH", 0);
    if (xpass_sw != 0 && xpass_sw != 1)
        throw std::runtime_error("FNX_PF_XPASS_PREFETCH: want 0 or 1, got " + std::to_string(xpass_sw));
    const long long hcs_force_sw = env_int("FNX_PF_HCS_FORCE", -1);
    if (hcs_force_sw < -1 || hcs_force_sw > 2)
        throw std::runtime_error("FNX_PF_HCS_FORCE: want -1..2, got " + std::to_string(hcs_force_sw));
    const long long la_sw = env_int("FNX_PF_LOOKAHEAD_FILTER", 0);
    if (la_sw != 0 && la_sw != 1)
        throw std::runtime_error("FNX_PF_LOOKAHEAD_FILTER: want 0 or 1, got " + std::to_string(la_sw));
    const long long la_pct_sw = env_int("FNX_PF_LOOKAHEAD_PCT", 70);
    if (la_pct_sw < 0 || la_pct_sw > 100)
        throw std::runtime_error("FNX_PF_LOOKAHEAD_PCT: want 0..100, got " + std::to_string(la_pct_sw));

    bool created_ctx = false;
    std::shared_ptr<PfV3EngineCtx> v3_sp = pf_v3_get_ctx(this, &created_ctx);
    if (created_ctx) own([eng = this] { pf_v3_erase_ctx(eng); });
    PfV3EngineCtx& v3 = *v3_sp;
    if (!v3.initialized) {
        for (int c = 0; c < NCARD; ++c) {
            v3.cards[c].dev = cb_[(size_t) c]->dev;
            v3.cards[c].base_pass = pf_[(size_t) c]->pass;
        }
        v3.initialized = true;
    }
    v3.stage_refill_on = refill_sw != 0;
    v3.refill_weight = refill_w;
    v3.q8_kv_guard_on = kv_guard_sw != 0 && !m_.cards[0].L.empty() &&
                        m_.cards[0].L.front().gu_e.type == T_Q8_0;
    v3.dyn_pass_on = dyn_pass_sw != 0;
    v3.xpass_prefetch_on = xpass_sw != 0;
    v3.hcs_force = (int) hcs_force_sw;
    v3.lookahead_filter_on = la_sw != 0;
    v3.lookahead_pct = (int) la_pct_sw;
    v3.keep_borrow_next = false;
    v3.has_preplanned_dyn = false;
    v3.hits_dirty = false;
    v3.hits_d2h_issued = false;
    for (int c = 0; c < NCARD; ++c) {
        v3.cards[c].refill_dispatched = false;
        v3.cards[c].xpass_prefetched_l0 = false;
        v3.cards[c].tables_built = false;
    }

    // a prompt shorter than FNX_PF_STAGE_ROWS reads the experts in RAM in place, a chunk at a time
    const bool can_stage = pf_[0]->stage[0] != nullptr || pf_[0]->stage_borrow;
    const bool staging = can_stage && (int) tokens.size() >= pf_[0]->stage_rows;
    int base_K = PF_PASS;
    for (int c = 0; c < NCARD; ++c) base_K = std::min(base_K, v3.cards[c].base_pass);
    const int initial_cap = pass_rows_ > 0 && pass_rows_ < pf_c_ ? std::max(MAXT, pass_rows_ / MAXT * MAXT) : pf_c_;
    const int chunk_cap = initial_cap;
    const int sets = base_K;
    if (pass_rows_ > 0) base_K = std::max(1, std::min(base_K, pass_rows_ / initial_cap));
    const bool adaptive = FNX_Q4_35B && pass_rows_ > 0 && env_int("FNX_Q4_CONC_ADAPT", 1) != 0 &&
                          !std::getenv("FNX_CONC_PASS_ROWS") && !env_int("FNX_FORCE_PASS_ROWS", 0);
    bool split_one = false;
#if FNX_HOSTRING && FNX_NCARD == 2 && !FNX_HIP
    split_one = env_int("FNX_PF_HR_SPLIT_NK1", 1) != 0 && pf_[0]->overlap && !pf_[0]->ring_sm &&
                (tokens.size() <= (size_t) initial_cap || (pass_rows_ > 0 && base_K == 1)) &&
                tokens.size() >= 2048 && sets >= 2 && (adaptive ? pf_c_ : initial_cap) >= 2048;
    if (split_one) base_K = 2;
#endif

    auto ensure_host_set = [&](int s) {
        if (s < 0 || s >= PF_SETS || pf_emb_[s]) return;
        ckc(cudaMallocHost(&pf_emb_[s], (size_t) pf_c_ * N * sizeof(float)), "pinned emb");
        own_pinned(pf_emb_[s]);
        ckc(cudaMallocHost(&pf_ple_[s], (size_t) pf_c_ * N * sizeof(float)), "pinned ple");
        own_pinned(pf_ple_[s]);
        ckc(cudaMallocHost(&pf_ctl_[s], (size_t) (1 + (pf_c_ / MAXT)) * 2 * sizeof(int)), "pinned ctl");
        own_pinned(pf_ctl_[s]);
        ckc(cudaMallocHost(&pf_after_[s], (size_t) N * sizeof(float)), "pinned after");
        own_pinned(pf_after_[s]);
    };
    for (int h = 0; h < 2; ++h)
        for (int k = 0; k < base_K; ++k) ensure_host_set(h * PF_PASS + k);

    const int h0 = (int) history_.size();
    const auto tok_at = [&](int q) -> int { return q < h0 ? history_[q] : tokens[q - h0]; };
    const size_t nt = tokens.size();

    // Reserve K/V pages for the whole solo prompt upfront when capacity suffices so arena_w_ stays invariant across passes.
    if (staging && pf_[0]->stage_borrow && pass_rows_ == 0 && nt > 0 && pos_ + (int) nt <= max_ctx_) {
        const int need_all = (pos_ + (int) nt) / KVP_POS + 1;
        const int had_all = (int) lanes_[(size_t) cur_].pages.size();
        const int max_avail = (int) free_pages_.size() + std::max(0, arena_cap_ - arena_w_);
        if (need_all - had_all <= max_avail) ensure_pages(pos_ + (int) nt);
    }
    for (int c = 0; c < NCARD; ++c) {
        int fut_w = arena_w_;
        if (arena_cap_ > 0 && nt > 0) {
            const int end_pos = std::min(max_ctx_, pos_ + (int) nt);
            const int need_pg = end_pos / KVP_POS + 1;
            const int had_pg = (int) lanes_[(size_t) cur_].pages.size();
            const int short_pg = std::max(0, need_pg - had_pg - (int) free_pages_.size());
            constexpr int kArenaStepPages = 64;
            if (short_pg > 0) fut_w = std::min(arena_cap_, arena_w_ + std::max(short_pg, kArenaStepPages));
        }
        v3.future_kv_lent[c] = arena_cap_ > 0 ? arena_slots_for(c, fut_w) : 0;
    }

#if FNX_DF2
    if (df2_) {   // DFlash2: this read's last kRing positions are tapped into the lane's host ring (the drafter takes them at its first round)
        Df2Lane& L = df2_lane_[(size_t) cur_];
        if (!L.ring) {
            ckc(cudaHostAlloc((void**) &L.ring, (size_t) df2::kRing * df2::kTaps * N * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "df2 tap ring");
            own_pinned(L.ring);
        }
        df2_seg_end_ = h0 + (int) nt;
    }
#endif

    auto release_outer_borrow = [&](bool throwing) {
        if (!v3.borrow_active) return;
        v3.borrow_active = false;
        v3.keep_borrow_next = false;
        v3.has_preplanned_dyn = false;
        for (int c = 0; c < NCARD; ++c) {
            Pf& p = *pf_[(size_t) c];
            CardBuf& b = *cb_[(size_t) c];
            ExpertCache& ec = m_.cards[(size_t) c].ec;
            PfV3Card& vc = v3.cards[c];
            const cudaError_t e0 = cudaSetDevice(b.dev);
            if (!throwing) ckc(e0, "outer stage return device");
            if (p.cs) {
                const cudaError_t ecs = cudaStreamSynchronize(p.cs);
                if (!throwing) ckc(ecs, "outer stage return cs");
            }
            const cudaError_t ebs = cudaStreamSynchronize(b.st);
            if (!throwing) ckc(ebs, "outer stage return st");
            p.stage[0] = p.stage[1] = nullptr;
            p.stage_bytes = 0;
            for (int k = vc.base_pass; k < PF_PASS; ++k) {
                p.Rk[k] = p.bofk[k] = p.injfk[k] = p.boak[k] = p.injak[k] = p.mixedk[k] = nullptr;
                p.ctlk[k] = nullptr;
                p.mixhk[k] = nullptr;
            }
            p.pass = vc.base_pass;
            p.R = p.Rk[0], p.bo_f = p.bofk[0], p.inj_f = p.injfk[0], p.ctl = p.ctlk[0], p.bo_a = p.boak[0], p.inj_a = p.injak[0];
            if (p.hcs) p.mixed = p.mixedk[0];
            vc.xpass_prefetched_l0 = false;
            vc.refill_dispatched = false;
            vc.tables_built = false;
            if (p.borrow_to > p.borrow_from) {
                const int from = p.borrow_from, to = p.borrow_to;
                p.borrow_from = p.borrow_to = 0;
                try {
                    arena_slots(ec, to, from, b.st);
                    const int h = ec.s0[ec.arena_pool] + from;
                    ckc(cudaMemcpyAsync(ec.hand + ec.arena_pool, &h, sizeof(int), cudaMemcpyHostToDevice, b.st), "stage hand");
                    ckc(cudaStreamSynchronize(b.st), "stage return");
                    if (v3.stage_refill_on && !throwing) {
                        arena_refill_prompt_hot(m_.cards[(size_t) c], ec, m_.score,
                                                v3.hits_dirty ? vc.prompt_hits_h : nullptr, v3.refill_weight,
                                                to, from, p.cs ? p.cs : b.st, true,
                                                p.ep_hgu, p.ep_hdn, p.slot_h, vc.pin_owner, vc.pin_ref);
                    } else if (ec.arena_full) {
                        arena_refill(c, to, from);
                    }
                } catch (...) {
                    if (!throwing) throw;
                }
            }
        }
        v3.active_pass_cur = base_K;
        v3.hits_dirty = false;
        v3.hits_d2h_issued = false;
    };
    struct OuterBorrowScope {
        decltype(release_outer_borrow)& fn;
        int uncaught0 = std::uncaught_exceptions();
        ~OuterBorrowScope() { fn(std::uncaught_exceptions() > uncaught0); }
    } outer_scope{release_outer_borrow};

    const bool can_dyn_pass = v3.dyn_pass_on && staging && pf_[0]->stage_borrow && pass_rows_ == 0 &&
                              (pf_c_ == 2048 || pf_c_ == 4096) && chunk_cap == pf_c_ &&
                              std::getenv("FNX_PF_PASS") == nullptr;
    auto target_pass = [&](size_t rem) {
        if (!can_dyn_pass || rem <= 4096 || rem <= (size_t) pf_c_ * base_K) return base_K;
        return (rem <= 8192 ? 8192 : (rem <= 12288 ? 12288 : 16384)) / pf_c_;
    };
    auto choose_pass_k = [&](size_t rem_tokens) -> int {
        const int want = target_pass(rem_tokens);
        if (want <= base_K) return base_K;
        if (v3.borrow_active) return std::max(base_K, std::min(want, v3.active_pass_cur));
        const bool auto_stage_cap = pf_stage_auto();
        const bool have_score = v3.stage_refill_on && m_.score.size() == (size_t) NL * NEXP;
        PfDynBorrowPlan plans[NCARD] = {};
        std::vector<int> owners[NCARD];
        std::vector<unsigned char> refs[NCARD];
        for (int c = 0; c < NCARD; ++c) {
            CardBuf& b = *cb_[(size_t) c];
            const CardW& w = m_.cards[(size_t) c];
            const ExpertCache& ec = w.ec;
            Pf& p = *pf_[(size_t) c];
            ckc(cudaSetDevice(b.dev), "dyn plan dev");
            ckc(cudaMemcpyAsync(p.slot_h, ec.slot_of, (size_t) NL * NEXP * sizeof(int), cudaMemcpyDeviceToHost, b.st), "dyn slots");
            if (have_score && ec.n_slots > 0) {
                owners[c].resize((size_t) ec.n_slots);
                refs[c].resize((size_t) ec.n_slots);
                ckc(cudaMemcpyAsync(owners[c].data(), ec.owner, owners[c].size() * sizeof(int), cudaMemcpyDeviceToHost, b.st), "dyn owner");
                ckc(cudaMemcpyAsync(refs[c].data(), ec.ref, refs[c].size(), cudaMemcpyDeviceToHost, b.st), "dyn ref");
            }
            ckc(cudaStreamSynchronize(b.st), "dyn plan sync");
        }
        auto plan_for_max = [&](int max_p) -> int {
            int agreed = max_p;
            for (int c = 0; c < NCARD; ++c) {
                const CardW& w = m_.cards[(size_t) c];
                const ExpertCache& ec = w.ec;
                Pf& p = *pf_[(size_t) c];
                size_t layer_eb[NL] = {};
                for (int l = 0; l < NL; ++l) layer_eb[l] = w.L[(size_t) l].gu_e_stride + w.L[(size_t) l].down_e_stride;
                const int l_end = p.stage_trim_last ? NL - 1 : NL;
                const int kv_from = arena_slots_for(c, arena_w_);
                const int fut_from = std::max(kv_from, v3.future_kv_lent[c]);
                const size_t per_extra = pf_extra_pass_chunk_bytes(pf_c_, D, N, HC, MAXT, p.hcs, p.hf16);
                const size_t auto_hi = (auto_stage_cap && p.stage_cap_bytes < (1024ull << 20)) ? (1024ull << 20) : 0;
                plans[c] = pf_plan_dyn_pass_borrow(
                    rem_tokens, v3.cards[c].base_pass, max_p, pf_c_, pass_rows_, max_p > v3.cards[c].base_pass,
                    l_end, NEXP, p.slot_h, ec.pool_of, layer_eb, ec.arena_pool,
                    ec.s0[ec.arena_pool], ec.n[ec.arena_pool], ec.slot_bytes[ec.arena_pool],
                    kv_from, fut_from, per_extra, p.stage_cap_bytes, auto_hi, EXPERT_WINDOW_SLOTS,
                    owners[c].empty() ? nullptr : owners[c].data(),
                    refs[c].empty() ? nullptr : refs[c].data(),
                    have_score ? m_.score.data() : nullptr);
                agreed = std::min(agreed, plans[c].pass_cur);
            }
            return std::max(base_K, agreed);
        };
        int agreed = plan_for_max(std::min(want, (int) PF_PASS));
        bool mismatch = false;
        for (int c = 0; c < NCARD; ++c) mismatch = mismatch || (plans[c].pass_cur != agreed);
        if (mismatch) agreed = plan_for_max(agreed);
        for (int c = 0; c < NCARD; ++c)
            if (plans[c].pass_cur != agreed) return base_K;
        if (agreed > base_K) {
            for (int c = 0; c < NCARD; ++c) v3.preplanned_dyn[c] = plans[c];
            v3.has_preplanned_dyn = true;
        }
        return agreed;
    };

    // A separate tail would stage every layer's cold experts a second time.
    const bool lone_tail = pf_[0]->hcs && !staging;
    const int lone_min = (int) env_int("FNX_PF_HCSPLIT_MIN", 3);   // fewer whole chunks than this: the tail stays with them (one pass, the chunks hide each other's sums)
    auto chunks_of = [&](size_t i0, int half, int k_lim) {
        std::vector<PfChunk> ch;
        // The next pass is embedded one pass ahead. A new budget applies to
        // the next unprepared pass, without invalidating either pinned set.
        const int limit = adaptive ? std::min(pf_c_, pass_rows_) : initial_cap;
        const int budget = (int) std::min(nt - i0, (size_t) limit);
        const int first = hr_first_rows(budget, limit, sets, split_one);
        const size_t end = split_one || adaptive ? i0 + budget : nt;
        for (size_t i = i0; i < end && (int) ch.size() < k_lim; i += ch.back().tokens.size()) {
            const int chunk_cap = first && i == i0 ? first : (split_one || adaptive) ? (int) (end - i) : limit;
            const size_t e = std::min(nt, i + chunk_cap);
            if (lone_tail && (int) ch.size() >= lone_min && e - i != (size_t) chunk_cap) break;
            const int s = half * PF_PASS + (int) ch.size();
            ensure_host_set(s);
            ch.push_back({std::vector<int>(tokens.begin() + i, tokens.begin() + e), e < nt ? tokens[e] : after, s});
        }
        return ch;
    };
    auto embed = [&](size_t i0, const std::vector<PfChunk>& ch) {
        size_t i = i0;
        for (const PfChunk& c : ch) {
            embed_rows(h0 + (int) i, (int) c.tokens.size(), tok_at, pf_emb_[c.set], pf_ple_[c.set]);
            i += c.tokens.size();
        }
    };
    std::vector<PfChunk> ch = chunks_of(0, 0, choose_pass_k(nt));
    embed(0, ch);
    for (size_t i = 0, k = 0; i < nt; ++k) {
        size_t cov = 0;
        for (const PfChunk& c : ch) cov += c.tokens.size();
        const size_t next_rem = nt - (i + cov);
        const int next_k = std::max(base_K, std::min((int) ch.size(), target_pass(next_rem)));
        std::vector<PfChunk> next = next_rem > 0 ? chunks_of(i + cov, (int) ((k + 1) & 1), next_k) : std::vector<PfChunk>{};
        v3.keep_borrow_next = !next.empty() && pass_rows_ == 0 && (int) next.size() <= (int) ch.size();
        prefill_pass(ch, staging, [&] { embed(i + cov, next); });
        if (pass_rows_ > 0 && v3.borrow_active) release_outer_borrow(false);
        size_t e = i;
        for (const PfChunk& c : ch) {
            e += c.tokens.size();
            if (on_prefill_chunk) on_prefill_chunk((int) e);
        }
        i += cov;
        ch = std::move(next);
    }
    release_outer_borrow(false);
}

#if FNX_DF2
// DFlash2: rows [row, row + n) of a chunk (absolute position pos_first for the first) on card b: R's streams with the pending FFN write folded in, their mean, into
// the lane's host ring slots (position % kRing; a run that wraps is two launches)
void Engine::df2_prompt_tap(int slot, int pos_first, int row, int n, CardBuf& b, const float* R, const float* bo, const float* inj) {
    Df2Lane& L = df2_lane_[(size_t) cur_];
    constexpr int64_t rowf = (int64_t) df2::kTaps * N;
    for (int done = 0; done < n;) {
        const int pos = pos_first + done, at = pos % df2::kRing, k = std::min(n - done, df2::kRing - at);
        df2::Bridge::tap(R + (size_t) (row + done) * D, bo + (size_t) (row + done) * N, inj + (size_t) (row + done) * HC, N, k, slot, L.ring + (size_t) at * rowf, rowf, b.st);
        done += k;
    }
}

void Engine::df2_prompt_tap_rows(int slot, int pos_first, int row, int n, CardBuf& b, const float* mixed) {
    Df2Lane& L = df2_lane_[(size_t) cur_];
    constexpr int64_t rowf = (int64_t) df2::kTaps * N;
    for (int done = 0; done < n;) {
        const int pos = pos_first + done, at = pos % df2::kRing, k = std::min(n - done, df2::kRing - at);
        df2::Bridge::tap_rows(mixed + (size_t) (row + done) * N, N, k, slot, L.ring + (size_t) at * rowf, rowf, b.st);
        done += k;
    }
}
#else
void Engine::df2_prompt_tap(int, int, int, int, CardBuf&, const float*, const float*, const float*) {}
#endif

void Engine::prefill_pass(const std::vector<PfChunk>& chunks, bool staging, const std::function<void()>& between) {
    const auto t_pass = std::chrono::steady_clock::now();
    const int nk = (int) chunks.size();
    int rows = 0;
    std::vector<int> pos0((size_t) nk);
    for (int j = 0; j < nk; ++j) pos0[(size_t) j] = pos_ + rows, rows += (int) chunks[(size_t) j].tokens.size();
    PfV3EngineCtx& v3 = *pf_v3_get_ctx(this);
    if (pos_ + rows > max_ctx_) throw Refused("prefill: context full");
    if (v3.borrow_active) {
        const int need_pg = (pos_ + rows) / KVP_POS + 1;
        const int had_pg = (int) lanes_[(size_t) cur_].pages.size();
        if (need_pg - had_pg > (int) free_pages_.size()) {
            // Release active cross-pass borrow before ensure_pages calls arena_set to expand K/V pages.
            for (int c = 0; c < NCARD; ++c) {
                Pf& p = *pf_[(size_t) c];
                CardBuf& b = *cb_[(size_t) c];
                ExpertCache& ec = m_.cards[(size_t) c].ec;
                PfV3Card& vc = v3.cards[c];
                ckc(cudaSetDevice(b.dev), "pre-kv stage return dev");
                if (p.cs) ckc(cudaStreamSynchronize(p.cs), "pre-kv cs sync");
                ckc(cudaStreamSynchronize(b.st), "pre-kv st sync");
                p.stage[0] = p.stage[1] = nullptr;
                p.stage_bytes = 0;
                for (int k = vc.base_pass; k < PF_PASS; ++k) {
                    p.Rk[k] = p.bofk[k] = p.injfk[k] = p.boak[k] = p.injak[k] = p.mixedk[k] = nullptr;
                    p.ctlk[k] = nullptr;
                    p.mixhk[k] = nullptr;
                }
                p.pass = vc.base_pass;
                vc.xpass_prefetched_l0 = false;
                vc.refill_dispatched = false;
                vc.tables_built = false;
                if (p.borrow_to > p.borrow_from) {
                    const int from = p.borrow_from, to = p.borrow_to;
                    p.borrow_from = p.borrow_to = 0;
                    arena_slots(ec, to, from, b.st);
                    const int h = ec.s0[ec.arena_pool] + from;
                    ckc(cudaMemcpyAsync(ec.hand + ec.arena_pool, &h, sizeof(int), cudaMemcpyHostToDevice, b.st), "stage hand");
                    ckc(cudaStreamSynchronize(b.st), "stage return");
                    if (v3.stage_refill_on) {
                        arena_refill_prompt_hot(m_.cards[(size_t) c], ec, m_.score,
                                                v3.hits_dirty ? vc.prompt_hits_h : nullptr, v3.refill_weight,
                                                to, from, p.cs ? p.cs : b.st, true,
                                                p.ep_hgu, p.ep_hdn, p.slot_h, vc.pin_owner, vc.pin_ref);
                    } else if (ec.arena_full) {
                        arena_refill(c, to, from);
                    }
                }
            }
            v3.borrow_active = false;
            v3.hits_dirty = false;
            v3.hits_d2h_issued = false;
        }
    }
    ensure_pages(pos_ + rows);
    // The prompt borrows snap_block. During decode, a rollback may have
    // made one of those rows live; move it into a free row outside the
    // block before any prompt scratch is written. CUDA Graphs keep the
    // address of each pointer entry, so they can replay after relocation.
    if (cb_[0]->snap_refs) on_cards([&](int c) {
        CardBuf& b = *cb_[c];
        const auto borrowed = [&](float* ptr) {
            return (uintptr_t) ptr - (uintptr_t) b.snap_block < b.snap_block_bytes;
        };
        int n_rec = 0;
        for (int lr = 0; lr < NL; ++lr) n_rec += is_attn(lr) ? 0 : 1;
        bool moved = false;
        for (size_t l = 0; l < b.lanes.size(); ++l) {
            LaneDev& lane = b.lanes[l];
            if (!borrowed(lane.state_base)) continue;
            const auto dst = std::find_if(b.snap_bases.begin(), b.snap_bases.end(), [&](float* ptr) { return !borrowed(ptr); });
            if (dst == b.snap_bases.end()) throw std::runtime_error("prefill: no free GDN state row");
            const size_t bytes = b.state_layer_floats * (size_t) n_rec * sizeof(float);
            ckc(cudaMemcpyAsync(*dst, lane.state_base, bytes, cudaMemcpyDeviceToDevice, b.st), "relocate GDN state");
            std::swap(lane.state_base, *dst);
            ckc(cudaMemcpyAsync(lane.state_ref, &lane.state_base, sizeof(float*), cudaMemcpyHostToDevice, b.st), "GDN live pointer");
            if ((int) l == cur_) b.state_base = lane.state_base;
            moved = true;
        }
        if (moved) {
            ckc(cudaMemcpyAsync(b.snap_refs, b.snap_bases.data(), sizeof(b.snap_bases), cudaMemcpyHostToDevice, b.st),
                "GDN snapshot pointers");
            ckc(cudaStreamSynchronize(b.st), "relocate GDN state");
        }
    });
    const float eps = m_.eps;
    // each chunk's (position, tag) and each group's: a tag per group, so the recurrent history's parity steps per group
    for (int j = 0; j < nk; ++j) {
        const int Cj = (int) chunks[(size_t) j].tokens.size(), ngj = (Cj + MAXT - 1) / MAXT;
        int* ctl = pf_ctl_[chunks[(size_t) j].set];
        std::fill(ctl, ctl + (1 + (pf_c_ / MAXT)) * 2, 0);
        ctl[0] = pos0[(size_t) j];
        const unsigned tag0 = take_tags(ngj);
        ctl[1] = (int) tag0;
        for (int g = 0; g < ngj; ++g) {
            ctl[2 + 2 * g] = pos0[(size_t) j] + g * MAXT;
            ctl[3 + 2 * g] = (int) (tag0 + (unsigned) g);
        }
    }
    auto each = [&](auto&& f) {
#if FNX_HIP
        const RcclApi* rc = rccl_on_ ? &static_cast<RcclState*>(rccl_.get())->api : nullptr;
        if (rc) rc->GroupStart();
#endif
        for (int c = 0; c < NCARD; ++c) {
            ckc(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c], *pf_[c]);
        }
#if FNX_HIP
        if (rc) {   // the group's collectives launch now; what follows each sum on its stream is enqueued after them
            const int r = rc->GroupEnd();
            if (r != RCCL_SUCCESS) throw std::runtime_error(std::string("prefill: ncclGroupEnd: ") + rc->ErrorString(r));
            for (int c = 0; c < NCARD; ++c) {
                ckc(cudaSetDevice(cb_[c]->dev), "set");
                for (auto& fn : pf_[c]->post) fn();
                pf_[c]->post.clear();
            }
        }
#endif
    };
#if !FNX_HOSTRING && FNX_NCARD == 2 && !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
    // Multi-chunk passes already hide transfers behind the next chunk.
    static const auto sm_ring = env_int("FNX_PF_NVLINK_SM_RING", -1);
    for (int c = 0; c < NCARD; ++c)
        pf_[c]->ring_ce.sm_direct = sm_ring < 0 ? nk == 1 : sm_ring != 0;
#endif
    // the chunk that runs: its rows, groups and buffers
    int C = 0, ng = 0, set = 0;
    // FNX_PF_HCSPLIT: this pass's hyper-connection reads are split between the cards (every chunk of the pass long enough to be worth it)
    bool hs = pf_[0]->hcs;
    static const int hs_full = (int) env_int("FNX_PF_HCSPLIT_FULL", 0);   // 1: every card reads all rows in one call; 2: all rows in two halves (the split's GEMM shapes)
      // debugging: every card reads all the rows (the swap still runs): the answers must equal the unsplit path's
    // fewer than hcs_min chunks in the pass (default 3): the swap and the sum have nothing to hide behind, and the split read is slower than the plain one (6.4K prompt: 1.8 -> 2.3 s)
    const bool co_diag = env_flag("STRATA_COALESCE_DIAG");
    if (co_diag) {
        unsigned hash = 2166136261u;
        for (const auto& chunk : chunks)
            for (int token : chunk.tokens) hash = (hash ^ unsigned(token)) * 16777619u;
        std::fprintf(stderr, "fnx: coalesce prefill lane=%d pos=%d rows=%d chunks=%d hash=%08x history_ok=%d\n",
                     cur_, pos_, rows, nk, hash, int(history_.size() == (size_t) pos_));
    }
    const bool wide_pair = nk == 2 && rows >= 2048 && pass_rows_ > 0 && FNX_Q4_35B &&
                           env_int("FNX_Q4_CONC_ADAPT", 1) != 0;
    const int hcs_min = (int) env_int("FNX_PF_HCSPLIT_MIN", wide_pair ? 2 : 3);
    const int eff_hcs_min = v3.hcs_force == 2 ? std::min(hcs_min, 2) : hcs_min;
    // Dynamic borrowing must not change the default split reduction order.
    const int base_pass = v3.cards[0].base_pass;
    const bool gate_on_base = v3.dyn_pass_on && nk > base_pass &&
                              !std::getenv("FNX_PF_HCS_FORCE") && !std::getenv("FNX_PF_HCSPLIT_MIN");
    if (v3.hcs_force == 0 || (gate_on_base ? base_pass : nk) < eff_hcs_min) hs = false;
    for (const PfChunk& ck : chunks)
        if ((int) ck.tokens.size() < 512 || (pf_[0]->hcs_mode == 1 && (!pf_[0]->down_lt || (int) ck.tokens.size() != 4096))) hs = false;
    auto use = [&](int j) {
        C = (int) chunks[(size_t) j].tokens.size(), ng = (C + MAXT - 1) / MAXT, set = chunks[(size_t) j].set;
        for (Pf* p : pf_) {
            p->R = p->Rk[j], p->bo_f = p->bofk[j], p->inj_f = p->injfk[j], p->ctl = p->ctlk[j], p->bo_a = p->boak[j], p->inj_a = p->injak[j];
            if (p->hcs) p->mixed = p->mixedk[hs ? j : 0];
        }
    };
    // with an ExpertCache: the pass's expert tables, each layer's experts not in a slot at stage[l & 1] (as many as
    // fit, in expert order; the rest in place), the others in their slots
    if (nk == 0) return;
    if (staging && pf_[0]->short_stage && rows < pf_[0]->stage_rows) staging = false;
    struct StageBorrowGuard {
        Engine& eng;
        PfV3EngineCtx& v3;
        bool active = false;
        bool keep_alive = false;
        void dispatch_tail_refill() {
            if (!active || keep_alive || !v3.stage_refill_on) return;
            for (int c = 0; c < NCARD; ++c) {
                Pf& p = *eng.pf_[(size_t) c];
                CardBuf& b = *eng.cb_[(size_t) c];
                ExpertCache& ec = eng.m_.cards[(size_t) c].ec;
                PfV3Card& vc = v3.cards[c];
                const int lo = std::max(p.borrow_from, vc.stage_slot_from), hi = p.borrow_to;
                if (!p.cs || hi <= lo) continue;
                ckc(cudaSetDevice(b.dev), "tail refill dev");
                if (v3.hits_d2h_issued && vc.ev_hits) ckc(cudaEventSynchronize(vc.ev_hits), "tail refill hits sync");
                p.stage[0] = p.stage[1] = nullptr;
                p.stage_bytes = 0;
                vc.tables_built = false;
                ckc(cudaStreamWaitEvent(p.cs, p.ev_done[0], 0), "tail refill wait 0");
                ckc(cudaStreamWaitEvent(p.cs, p.ev_done[1], 0), "tail refill wait 1");
                arena_slots(ec, hi, lo, p.cs);
                if (lo == p.borrow_from) {
                    const int h = ec.s0[ec.arena_pool] + lo;
                    ckc(cudaMemcpyAsync(ec.hand + ec.arena_pool, &h, sizeof(int), cudaMemcpyHostToDevice, p.cs), "tail stage hand");
                }
                arena_refill_prompt_hot(eng.m_.cards[(size_t) c], ec, eng.m_.score,
                                        v3.hits_dirty ? vc.prompt_hits_h : nullptr, v3.refill_weight,
                                        hi, lo, p.cs, false,
                                        p.ep_hgu, p.ep_hdn, p.slot_h, vc.pin_owner, vc.pin_ref);
                p.borrow_to = lo;
                if (p.borrow_to <= p.borrow_from) p.borrow_from = p.borrow_to = 0;
                vc.refill_dispatched = true;
            }
        }
        void release(bool throwing) {
            if (!active) return;
            if (!throwing && keep_alive) {
                active = false;
                return;
            }
            active = false;
            keep_alive = false;
            v3.borrow_active = false;
            v3.has_preplanned_dyn = false;
            for (int c = 0; c < NCARD; ++c) {
                Pf& p = *eng.pf_[(size_t) c];
                CardBuf& b = *eng.cb_[(size_t) c];
                ExpertCache& ec = eng.m_.cards[(size_t) c].ec;
                PfV3Card& vc = v3.cards[c];
                const cudaError_t e0 = cudaSetDevice(b.dev);
                if (!throwing) ckc(e0, "stage return device");
                if (p.cs) {
                    const cudaError_t ec_s = cudaStreamSynchronize(p.cs);
                    if (!throwing) ckc(ec_s, "stage return cs sync");
                }
                const cudaError_t eb_s = cudaStreamSynchronize(b.st);
                if (!throwing) ckc(eb_s, "stage return st sync");
                p.stage[0] = p.stage[1] = nullptr;
                p.stage_bytes = 0;
                for (int k = vc.base_pass; k < PF_PASS; ++k) {
                    p.Rk[k] = p.bofk[k] = p.injfk[k] = p.boak[k] = p.injak[k] = p.mixedk[k] = nullptr;
                    p.ctlk[k] = nullptr;
                    p.mixhk[k] = nullptr;
                }
                p.pass = vc.base_pass;
                p.R = p.Rk[0], p.bo_f = p.bofk[0], p.inj_f = p.injfk[0], p.ctl = p.ctlk[0], p.bo_a = p.boak[0], p.inj_a = p.injak[0];
                if (p.hcs) p.mixed = p.mixedk[0];
                vc.xpass_prefetched_l0 = false;
                vc.refill_dispatched = false;
                vc.tables_built = false;
                if (p.borrow_to > p.borrow_from) {
                    const int from = p.borrow_from, to = p.borrow_to;
                    p.borrow_from = p.borrow_to = 0;
                    try {
                        arena_slots(ec, to, from, b.st);
                        const int h = ec.s0[ec.arena_pool] + from;
                        ckc(cudaMemcpyAsync(ec.hand + ec.arena_pool, &h, sizeof(int), cudaMemcpyHostToDevice, b.st), "stage hand");
                        ckc(cudaStreamSynchronize(b.st), "stage return");
                        if (v3.stage_refill_on && !throwing) {
                            arena_refill_prompt_hot(eng.m_.cards[(size_t) c], ec, eng.m_.score,
                                                    v3.hits_dirty ? vc.prompt_hits_h : nullptr, v3.refill_weight,
                                                    to, from, p.cs ? p.cs : b.st, true,
                                                    p.ep_hgu, p.ep_hdn, p.slot_h, vc.pin_owner, vc.pin_ref);
                        } else if (ec.arena_full) {
                            eng.arena_refill(c, to, from);
                        }
                    } catch (...) {
                        if (!throwing) throw;
                    }
                }
            }
            v3.active_pass_cur = v3.cards[0].base_pass;
            v3.hits_dirty = false;
            v3.hits_d2h_issued = false;
        }
        ~StageBorrowGuard() { release(true); }
    } borrow_guard{*this, v3};
    int pf_cpu_cold_k = 0;
    size_t cpu_pairs[NCARD] = {}, cpu_jobs[NCARD] = {};
#if !FNX_HIP && FNX_CPU_COLD_BUILD && !FNX_Q4_35B && !FNX_27B
    std::shared_ptr<PfCpuColdEngineCtx> pf_cold_ctx;
    std::vector<CardBuf*> cold_buffers;
    cold_buffers.reserve(NCARD);
    for (int c = 0; c < NCARD; ++c) cold_buffers.push_back(cb_[(size_t) c]);
    pf_cold_start(this, pf_c_, cold_buffers, m_);
    const bool cold_warming = staging || v3.borrow_active;
    const char* cpu_k_env = pf_cold_limit(this, m_, pf_[0]->short_stage, cold_warming,
                                          pf_[0]->moe_q8, rows, [](int) { return 0; });
    if (cpu_k_env && (staging || pf_half_enabled()) && m_.cards[0].ec.n_slots > 0 && !m_.cards[0].L.empty()) {
        int dom_gu_type = (int) m_.cards[0].L[0].gu_e.type;
        int type_hist[64] = {};
        for (int l = 0; l < NL; ++l) {
            const int t = (int) m_.cards[0].L[(size_t) l].gu_e.type;
            if (t >= 0 && t < 64 && ++type_hist[t] > type_hist[dom_gu_type >= 0 && dom_gu_type < 64 ? dom_gu_type : 0])
                dom_gu_type = t;
        }
        pf_cpu_cold_k = pf_resolve_cpu_cold_max_k(cpu_k_env, dom_gu_type, PF_JOB);
        if (pf_cpu_cold_k > 0) {
            pf_cold_ctx = pf_cpu_cold_get_ctx(this);
            bool all_ok = pf_cold_ctx != nullptr;
            const bool fp16 = pf_half_enabled();
            for (int c = 0; all_ok && c < NCARD; ++c)
                all_ok = pf_cpu_cold_ensure_card(pf_cold_ctx->cards[c], c, pf_c_, pf_cpu_cold_k,
                                                 *cb_[(size_t) c], m_.cards[(size_t) c], fp16);
            if (!all_ok) pf_cpu_cold_k = 0;
        }
    }
#endif
    // FP16 short-prompt routing uses host expert views directly. Keep the
    // on-demand table construction active even when the legacy stage gate
    // disabled staging for a short prompt.
#if !FNX_HIP && FNX_CPU_COLD_BUILD && !FNX_Q4_35B && !FNX_27B
    if (pf_half_enabled() && pf_cpu_cold_k > 0) staging = true;
#endif
    if (v3.borrow_active) {
        borrow_guard.active = true;
        borrow_guard.keep_alive = v3.keep_borrow_next;
        bool has_stage = false;
        for (int c = 0; c < NCARD; ++c) has_stage = has_stage || pf_[(size_t) c]->stage_bytes > 0;
        if (!has_stage && pf_cpu_cold_k == 0) staging = false;
    } else if (staging) {
        if (!v3.has_preplanned_dyn) {
            each([&](int, CardBuf& b, const CardW& w, Pf& p) {
                ckc(cudaMemcpyAsync(p.slot_h, w.ec.slot_of, (size_t) NL * NEXP * sizeof(int), cudaMemcpyDeviceToHost, b.st), "slots");
                ckc(cudaStreamSynchronize(b.st), "slots");
            });
        }
        if (pf_[0]->stage_borrow) {
            PfDynBorrowPlan plans[NCARD] = {};
            bool any_borrow = false, any_stage = false, skip_micro = true;
            const bool auto_stage_cap = pf_stage_auto();
            for (int c = 0; c < NCARD; ++c) {
                const CardW& w = m_.cards[(size_t) c];
                const ExpertCache& ec = w.ec;
                Pf& p = *pf_[(size_t) c];
                PfV3Card& vc = v3.cards[c];
                size_t layer_eb[NL] = {};
                for (int l = 0; l < NL; ++l) layer_eb[l] = w.L[(size_t) l].gu_e_stride + w.L[(size_t) l].down_e_stride;
                const int l_end = p.stage_trim_last ? NL - 1 : NL;
                const int from = arena_slots_for(c, arena_w_);
                const int extra_chunks = std::max(0, nk - vc.base_pass);
                int total_cold = 0;
                size_t max_layer_cold = 0;
                for (int l = 0; l < l_end; ++l) {
                    int lc = 0;
                    for (int e = 0; e < NEXP; ++e) lc += p.slot_h[(size_t) l * NEXP + e] < 0 ? 1 : 0;
                    total_cold += lc;
                    max_layer_cold = std::max(max_layer_cold, (size_t) lc * layer_eb[l]);
                }
                if (extra_chunks > 0 || !pf_skip_micro_stage_borrow(v3.q8_kv_guard_on, ec.arena_full, total_cold, max_layer_cold, rows))
                    skip_micro = false;
                if (v3.has_preplanned_dyn && extra_chunks > 0) {
                    plans[c] = v3.preplanned_dyn[c];
                } else {
                    const size_t auto_hi_cap = (auto_stage_cap && p.stage_cap_bytes < (1024ull << 20)) ? (1024ull << 20) : 0;
                    const PfStageBorrowPlan sp = pf_plan_stage_borrow(l_end, NEXP, p.slot_h, ec.pool_of, layer_eb, ec.arena_pool,
                                                                      ec.s0[ec.arena_pool], ec.n[ec.arena_pool], ec.slot_bytes[ec.arena_pool],
                                                                      from, p.stage_cap_bytes, auto_hi_cap);
                    plans[c] = {vc.base_pass, sp.from, sp.from, sp.to, 0, sp.stage_bytes, sp.max_cold_bytes};
                }
                if (plans[c].to > plans[c].from) any_borrow = true;
                if (plans[c].stage_bytes > 0) any_stage = true;
            }
            v3.has_preplanned_dyn = false;
            if (skip_micro || !any_borrow) {
                if (pf_cpu_cold_k == 0) staging = false;
            } else {
                v3.borrow_active = true;
                v3.active_pass_cur = nk;
                borrow_guard.active = true;
                borrow_guard.keep_alive = v3.keep_borrow_next;
                const bool cold_evict = v3.stage_refill_on && m_.score.size() == (size_t) NL * NEXP;
                for (int c = 0; c < NCARD; ++c) {
                    const PfDynBorrowPlan& pl = plans[c];
                    if (pl.to <= pl.from) continue;
                    CardBuf& b = *cb_[(size_t) c];
                    ExpertCache& ec = m_.cards[(size_t) c].ec;
                    Pf& p = *pf_[(size_t) c];
                    PfV3Card& vc = v3.cards[c];
                    const int qp = ec.arena_pool;
                    const size_t sb = ec.slot_bytes[qp];
                    const int extra_chunks = std::max(0, nk - vc.base_pass);
                    const size_t per_extra = pf_extra_pass_chunk_bytes(pf_c_, D, N, HC, MAXT, p.hcs, p.hf16);
                    const size_t need_chunk_bytes = pf_align256((size_t) extra_chunks * per_extra);
                    const size_t got_chunk_bytes = (size_t) (pl.stage_from - pl.from) * sb;
                    const size_t got_stage_bytes = (size_t) (pl.to - pl.stage_from) * sb;
                    if (!ec.pool[qp] || pl.from < 0 || pl.stage_from < pl.from || pl.to < pl.stage_from || pl.to > ec.n[qp] ||
                        got_chunk_bytes < need_chunk_bytes || got_stage_bytes < 2 * pl.stage_bytes)
                        throw std::runtime_error("prefill: arena stage/chunk borrow range is not contiguous or out of bounds");
                    ckc(cudaSetDevice(b.dev), "set");
                    ckc(cudaDeviceSynchronize(), "stage borrow idle");
                    if (cold_evict) {
                        arena_slots_cold(ec, pl.from, pl.to, m_.score.data(), NL * NEXP, p.slot_h, b.st);
                    } else {
                        arena_slots(ec, pl.from, pl.to, b.st);
                        ckc(cudaStreamSynchronize(b.st), "stage borrow");
                        pf_invalidate_borrowed_slots(p.slot_h, NL * NEXP, ec.s0[qp] + pl.from, ec.s0[qp] + pl.to);
                    }
                    if (extra_chunks > 0) {
                        Arena ca{ec.pool[qp] + (size_t) pl.from * sb, got_chunk_bytes};
                        for (int k = vc.base_pass; k < nk; ++k) {
                            p.Rk[k] = ca.take<float>((size_t) pf_c_ * D);
                            p.bofk[k] = ca.take<float>((size_t) pf_c_ * N);
                            p.injfk[k] = ca.take<float>((size_t) pf_c_ * HC);
                            p.ctlk[k] = ca.take<int>((size_t) (1 + (pf_c_ / MAXT)) * 2);
                            p.boak[k] = ca.take<float>((size_t) pf_c_ * N);
                            p.injak[k] = ca.take<float>((size_t) pf_c_ * HC);
                            if (p.hcs) {
                                p.mixedk[k] = ca.take<float>((size_t) pf_c_ * N);
                                if (p.hf16) p.mixhk[k] = ca.take<__half>((size_t) pf_c_ * N);
                            }
                        }
                        p.pass = nk;
                    }
                    if (pl.stage_bytes > 0) {
                        char* sbase = ec.pool[qp] + (size_t) pl.stage_from * sb;
                        p.stage[0] = sbase;
                        p.stage[1] = sbase + pl.stage_bytes;
                        p.stage_bytes = pl.stage_bytes;
                    } else {
                        p.stage[0] = p.stage[1] = nullptr;
                        p.stage_bytes = 0;
                    }
                    vc.chunk_borrow_from = pl.from;
                    vc.stage_slot_from = pl.stage_from;
                    vc.tables_built = false;
                    p.borrow_from = pl.from;
                    p.borrow_to = pl.to;
                    if (v3.stage_refill_on) {
                        pf_v3_ensure_card_buffers(vc, b.dev, ec.n_slots);
                        ckc(cudaMemsetAsync(vc.prompt_hits_d, 0, (size_t) NL * NEXP * sizeof(int), b.st), "zero prompt hits");
                    }
                }
                if (v3.stage_refill_on) {
                    v3.hits_dirty = true;
                    v3.hits_d2h_issued = false;
                }
                if (!any_stage && pf_cpu_cold_k == 0) staging = false;
            }
        }
    }
    const long long filter_unhit_sw = !FNX_Q4_35B ? env_int("FNX_PF_FILTER_UNHIT", 0) : 0;
    if (filter_unhit_sw != 0 && filter_unhit_sw != 1)
        throw std::runtime_error("FNX_PF_FILTER_UNHIT: want 0 or 1, got " + std::to_string(filter_unhit_sw));
    PfLayerStageTrack<NEXP> od_layer_track[NCARD];
    const bool short_od = pf_[0]->short_stage && rows < 1024;
    const bool lookahead_on = staging && v3.lookahead_filter_on && pf_cpu_cold_k == 0 && !short_od && pf_[0]->stage_bytes > 0;
    if (env_int("FNX_PF_PASS_TRACE", 0) != 0) {
        for (int c = 0; c < NCARD; ++c)
            std::fprintf(stderr, "fnx: pass card=%d rows=%d pf_c=%d chunks=%d hcs=%d arena_w=%d borrow=%d slots=[%d,%d) refill=%d\n",
                         c, (int) rows, pf_c_, nk, (int) hs, arena_w_, (int) v3.borrow_active,
                         pf_[c]->borrow_from, pf_[c]->borrow_to, (int) v3.stage_refill_on);
    }
    const bool on_demand = staging && !lookahead_on && (filter_unhit_sw != 0 || pf_cpu_cold_k > 0 || short_od);
    if (staging)
        each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
            PfV3Card& vc = v3.cards[c];
            p.staged = p.in_place = 0;
            p.od_buf = 0;
            if (vc.tables_built && !on_demand) {
                if (!lookahead_on) {
                    const int l_end = p.stage_trim_last ? NL - 1 : NL;
                    for (int l = 0; l < l_end; ++l) {
                        const size_t eb = w.L[(size_t) l].gu_e_stride + w.L[(size_t) l].down_e_stride;
                        int n_ram = 0;
                        for (int e = 0; e < NEXP; ++e) n_ram += p.slot_h[l * NEXP + e] < 0 ? 1 : 0;
                        const int fit = eb ? std::min(n_ram, (int) (p.stage_bytes / eb)) : 0;
                        p.staged += (size_t) fit * eb;
                        p.in_place += (size_t) (n_ram - fit) * eb;
                    }
                }
                return;
            }
            const ExpertCache& ec = w.ec;
            const int l_end = p.stage_trim_last ? NL - 1 : NL;
            for (int l = l_end; l < NL; ++l) {
                p.copies[l].clear();
                p.layer_has_cold[l] = false;
                for (int e = 0; e < NEXP; ++e) {
                    const size_t i = (size_t) l * NEXP + e;
                    const int s = p.slot_h[i];
                    if (s >= 0) {
                        const int q = ec.pool_of[l];
                        const char* at = ec.pool[q] + (size_t) (s - ec.s0[q]) * ec.slot_bytes[q];
                        p.ep_hgu[i] = at, p.ep_hdn[i] = at + ec.dn_off[q];
                    } else {
                        p.ep_hgu[i] = w.ec_host_gu[i], p.ep_hdn[i] = w.ec_host_dn[i];
                    }
                }
            }
            for (int l = 0; l < l_end; ++l) {
                const size_t gs = w.L[(size_t) l].gu_e_stride, ds = w.L[(size_t) l].down_e_stride;
                int n_ram = 0;
                for (int e = 0; e < NEXP; ++e) n_ram += p.slot_h[l * NEXP + e] < 0 ? 1 : 0;
                p.layer_has_cold[l] = n_ram > 0;
                std::vector<Pf::Copy>& cp = p.copies[l];
                cp.clear();
                if (on_demand) {
                    for (int e = 0; e < NEXP; ++e) {
                        const size_t i = (size_t) l * NEXP + e;
                        const int s = p.slot_h[i];
                        if (s >= 0) {
                            const int q = ec.pool_of[l];
                            const char* at = ec.pool[q] + (size_t) (s - ec.s0[q]) * ec.slot_bytes[q];
                            p.ep_hgu[i] = at, p.ep_hdn[i] = at + ec.dn_off[q];
                        } else {
                            p.ep_hgu[i] = w.ec_host_gu[i], p.ep_hdn[i] = w.ec_host_dn[i];
                        }
                    }
                    continue;
                }
                if (lookahead_on) {
                    const size_t base = (size_t) l * NEXP;
                    const int max_fit = (gs + ds) ? (int) (p.stage_bytes / (gs + ds)) : 0;
                    const double* score_l = m_.score.size() == (size_t) NL * NEXP ? m_.score.data() + base : nullptr;
                    const PfLookaheadSplit ls = pf_plan_lookahead_split(NEXP, p.slot_h + base, score_l, max_fit,
                                                                        v3.lookahead_pct, vc.la_pre_mask[l]);
                    vc.la_max_fit[l] = max_fit;
                    vc.la_n_pre[l] = ls.n_pre;
                    char* gu_at = p.stage[l & 1];
                    char* dn_at = gu_at ? gu_at + (size_t) max_fit * gs : nullptr;
                    int k = 0;
                    for (int e = 0; e < NEXP; ++e) {
                        const size_t i = base + (size_t) e;
                        const int s = p.slot_h[i];
                        if (s >= 0) {
                            const int q = ec.pool_of[l];
                            const char* at = ec.pool[q] + (size_t) (s - ec.s0[q]) * ec.slot_bytes[q];
                            p.ep_hgu[i] = at, p.ep_hdn[i] = at + ec.dn_off[q];
                        } else {
                            p.ep_hgu[i] = w.ec_host_gu[i], p.ep_hdn[i] = w.ec_host_dn[i];
                            if (vc.la_pre_mask[l][e]) {
                                pf_add_sliced_copy(cp, w.ec_host_gu[i], gu_at + (size_t) k * gs, gs, p.stage_slice_bytes);
                                pf_add_sliced_copy(cp, w.ec_host_dn[i], dn_at + (size_t) k * ds, ds, p.stage_slice_bytes);
                                ++k;
                            }
                        }
                    }
                    continue;
                }
                const int fit = std::min(n_ram, (int) (p.stage_bytes / (gs + ds)));
                // Select by heat only on overflow. Keep the original index order
                // below so adjacent transfers still coalesce.
                const bool ranked = n_ram > fit && m_.score.size() == (size_t) NL * NEXP;
                bool stage_pick[NEXP];
                if (ranked) {
                    int ids[NEXP], count = 0;
                    const size_t base = (size_t) l * NEXP;
                    for (int e = 0; e < NEXP; ++e)
                        if (p.slot_h[base + e] < 0) ids[count++] = e;
                    std::partial_sort(ids, ids + fit, ids + count, [&](int a, int b) {
                        const auto sa = m_.score[base + a], sb = m_.score[base + b];
                        return sa == sb ? a < b : sa > sb;
                    });
                    std::fill_n(stage_pick, NEXP, false);
                    for (int i = 0; i < fit; ++i) stage_pick[ids[i]] = true;
                }
                char* gu_at = p.stage[l & 1];
                char* dn_at = gu_at ? gu_at + (size_t) fit * gs : nullptr;
                int k = 0;
                for (int e = 0; e < NEXP; ++e) {
                    const size_t i = (size_t) l * NEXP + e;
                    const int s = p.slot_h[i];
                    if (s >= 0) {
                        const int q = ec.pool_of[l];
                        const char* at = ec.pool[q] + (size_t) (s - ec.s0[q]) * ec.slot_bytes[q];
                        p.ep_hgu[i] = at, p.ep_hdn[i] = at + ec.dn_off[q];
                    } else if (ranked ? stage_pick[e] : k < fit) {
                        p.ep_hgu[i] = gu_at + (size_t) k * gs, p.ep_hdn[i] = dn_at + (size_t) k * ds;
                        pf_add_sliced_copy(cp, w.ec_host_gu[i], gu_at + (size_t) k * gs, gs, p.stage_slice_bytes);
                        pf_add_sliced_copy(cp, w.ec_host_dn[i], dn_at + (size_t) k * ds, ds, p.stage_slice_bytes);
                        ++k;
                        p.staged += gs + ds;
                    } else {
                        p.ep_hgu[i] = w.ec_host_gu[i], p.ep_hdn[i] = w.ec_host_dn[i];
                        p.in_place += gs + ds;
                    }
                }
            }
            ckc(cudaMemcpyAsync(p.ep_gu, p.ep_hgu, (size_t) NL * NEXP * sizeof(char*), cudaMemcpyHostToDevice, b.st), "tables");
            ckc(cudaMemcpyAsync(p.ep_dn, p.ep_hdn, (size_t) NL * NEXP * sizeof(char*), cudaMemcpyHostToDevice, b.st), "tables");
            vc.tables_built = v3.borrow_active;
        });
    // layer l's experts into stage[l & 1] once the layer two before is done with it
    auto stage_in = [&](int l) {
        each([&](int, CardBuf&, const CardW&, Pf& p) {
            ckc(cudaStreamWaitEvent(p.cs, p.ev_done[l & 1], 0), "stage wait");
            auto measure=p.timing.scope("stage_in",p.cs);
            for (const Pf::Copy& c : p.copies[l]) ckc(cudaMemcpyAsync(c.dst, c.src, c.n, cudaMemcpyDefault, p.cs), "stage copy");
            ckc(cudaEventRecord(p.ev_ready[l & 1], p.cs), "stage ready");
        });
    };
    for (int j = 0; j < nk; ++j) {
        use(j);
        each([&](int, CardBuf& b, const CardW&, Pf& p) {
            // the embedding rows into xf (free until the first hc read), then into every stream of R
            ckc(cudaMemcpyAsync(p.xf, pf_emb_[set], (size_t) C * N * 4, cudaMemcpyHostToDevice, b.st), "emb");
            ckc(cudaMemcpyAsync(p.ctl, pf_ctl_[set], (size_t) (1 + (pf_c_ / MAXT)) * 2 * 4, cudaMemcpyHostToDevice, b.st), "ctl");
            k_pf_streams<<<grid_for((size_t) C * D), 256, 0, b.st>>>(p.xf, p.R, C);
        });
    }
    if (staging && (!on_demand || lookahead_on)) {
        if (v3.cards[0].xpass_prefetched_l0) {
            for (int c = 0; c < NCARD; ++c) v3.cards[c].xpass_prefetched_l0 = false;
        } else {
            stage_in(0);
        }
    }
    const auto t_up = std::chrono::steady_clock::now();
    // FNX_PF_OVERLAP: a half's sum goes round the ring on ring_st once its output is ready (and the routed experts' addend,
    // made here: the next chunk's experts reuse their buffers), while the pass's next chunk computes; `done` marks it
    // finished, and the chunk's next half waits for that alone. A layer runs every chunk's attention half, then every
    // chunk's FFN half, so there is a next chunk to compute meanwhile
    auto ring_async = [&](int c, CardBuf& b, Pf& p, float* x, const RingMoe* m, int j, cudaEvent_t done, int rows, bool own = false) {
        if (m) k_pfr_addend<<<grid_for((size_t) rows * N), 256, 0, b.st>>>(x, m->part, m->topw, m->logits, rows);
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
        static const bool direct = env_int("FNX_PF_RING_DIRECT_NK1", FNX_HOSTRING && NCARD == 2 ? 1 : 0) != 0;
        // All consumers are on b.st. Waits on done see only an earlier
        // (already joined) pass or an unrecorded event.
        if (direct && nk == 1) {
            pf_ring(p, c, x, rows, nullptr, b.ring.err, b.st, own);
            return;
        }
#endif
        ckc(cudaEventRecord(p.ev_go[j], b.st), "ring go");
        ckc(cudaStreamWaitEvent(p.ring_st, p.ev_go[j], 0), "ring go");
        pf_ring(p, c, x, rows, nullptr, b.ring.err, p.ring_st, own);
        if (p.rccl) p.post.push_back([&p, done] { ckc(cudaEventRecord(done, p.ring_st), "ring done"); });   // after the sum's conversion, once the group is closed
        else ckc(cudaEventRecord(done, p.ring_st), "ring done");
    };
#if !FNX_HOSTRING && FNX_NCARD == 2 && !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
    // Bind the policy only to this pass's full reads. Split reads and the
    // standalone draft layer continue to use the regular entry point.
    static const bool pipe75 = env_flag("FNX_PF_HC_PIPE75") && !std::getenv("FNX_PF_HC_CHECK");
    const bool pipe_pass = pipe75 && nk == 1 && !hs && pf_[0]->hcs && pf_[0]->hcs_mode == 2 && C >= 2048;
    auto pf_hc_read = [pipe_pass](Pf& p, const auto&... args) {
        fnx::pf_hc_read(p, args..., pipe_pass);
    };
#endif
    // with the overlap an attention chunk's merge (then wo and its sum) waits until the next chunk's hc read is issued,
    // its exchange crossing the links meanwhile; the layer's last chunk finishes after the layer's chunks
    auto finish_att = [&](int c, CardBuf& b, const CardW& w, Pf& p, int l) {
        const int j = p.att_pend, rows = p.att_pend_rows;
        if (j < 0) return;
        p.att_pend = -1;
        pf_attn_finish(p, c, rows, j & 1, b.st);
        pf_dense(p, w.L[l].wo, N, w.nq * HD, p.att, rows, p.boak[j], N, b.st);
        if (l < NL - 1 || mtp_) ring_async(c, b, p, p.boak[j], nullptr, j, p.ev_ra[j], rows, hs && l >= PLE_LAYER);   // the last layer's sum: unused
    };
    // FNX_PF_HCSPLIT: layer l's attention half (half 0) or FFN half (1) reads its hyper-connection on this card's rows of chunk j (use(j) done) and starts the
    // swap of the resulting `mixed` rows; the half's heavy part waits for the swap (ev_ag). The sum that feeds a split read is a reduce-scatter only (ring_async's
    // `own`): the attention half's output from layer PLE_LAYER on, the FFN half's from layer PLE_LAYER on (it feeds the next layer's read, which is split from
    // PLE_LAYER + 1 on: the PLE layer's own attention half writes every row of R first)
    auto hc_peer = [&](int c, int l) -> const LayerW* {
        return m_.hc_tp2 ? &m_.cards[1-c].L[l] : nullptr;
    };
    auto hc_phase = [&](int l, int half, int j) {
        each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
            const LayerW& L = w.L[l];
            cudaStream_t s = b.st;
            const int own = (c + 1) % NCARD, r0 = hs_full ? 0 : own * C / NCARD, nr = hs_full ? C : (own + 1) * C / NCARD - r0;
            const int nq = hs_full == 2 ? 2 : 1;
            auto Q0 = [&](int q) { return hs_full == 2 ? q * (C / 2) : r0; };
            auto QN = [&](int q) { return hs_full == 2 ? (q == 0 ? C / 2 : C - C / 2) : nr; };
            __half* mh = p.hf16 ? p.mixhk[j] : nullptr;
            if (half == 0) {
                ckc(cudaStreamWaitEvent(s, p.ev_rf[j], 0), "ffn sum");
                for (int q = 0; q < nq; ++q) pf_hc_read_rows(p, p.R, p.bo_f, p.inj_f, L, 0, eps, p.mixed, p.inj_a,
                                                            Q0(q), QN(q), s, mh, hc_peer(c, l));
            } else {
                ckc(cudaStreamWaitEvent(s, p.ev_ra[j], 0), "attention sum");
                for (int q = 0; q < nq; ++q) pf_hc_read_rows(p, p.R, p.bo_a, p.inj_a, L, 1, eps, p.mixed, p.inj_f,
                                                            Q0(q), QN(q), s, mh, hc_peer(c, l));
            }
            ckc(cudaEventRecord(p.ev_hc[j], s), "hc event");
            ckc(cudaStreamWaitEvent(p.ag_st, p.ev_hc[j], 0), "hc wait");
            const unsigned sq = ++p.hg_seq;
            const int hset = (int) (sq & 1u);
            if (p.hf16) pf_swap_rows(p.mixhk[j], N * sizeof(__half), C, c, p.hg_pieces, p.hg_in[hset], p.hg_flags[hset], p.nhg_in[hset], p.nhg_flags[hset], sq, p.ag_st, p.timing);
            else pf_swap_rows(p.mixed, N * sizeof(float), C, c, p.hg_pieces, p.hg_in[hset], p.hg_flags[hset], p.nhg_in[hset], p.nhg_flags[hset], sq, p.ag_st, p.timing);
            ckc(cudaEventRecord(p.ev_ag[j], p.ag_st), "swap done");
        });
    };
    // the heavy part's start after a split read: the swapped rows are here, and xh = f16 of mixed as the read leaves it (k_f32_f16 rounds as the read's
    // k_hcb_mixinj does)
    // the pass's last read, the draft layer's source: the attention sum folded into R on this card's rows, then the rows of R swapped (the draft layer reads all)
    auto draft_r_phase = [&](int l, int j) {
        each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
            const LayerW& L = w.L[l];
            cudaStream_t s = b.st;
            const int own = (c + 1) % NCARD, r0 = hs_full ? 0 : own * C / NCARD, nr = hs_full ? C : (own + 1) * C / NCARD - r0;
            const int nq = hs_full == 2 ? 2 : 1;
            auto Q0 = [&](int q) { return hs_full == 2 ? q * (C / 2) : r0; };
            auto QN = [&](int q) { return hs_full == 2 ? (q == 0 ? C / 2 : C - C / 2) : nr; };
            ckc(cudaStreamWaitEvent(s, p.ev_ra[j], 0), "attention sum");
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
            for (int q = 0; q < nq; ++q) {
                if (pf_hc_epilogue()) {
                    pf_hc_residual75(p.R, p.bo_a, p.inj_a, Q0(q), QN(q), s);
                    continue;
                }
                pf_hc_read_rows(p, p.R, p.bo_a, p.inj_a, L, 1, eps, p.mixed, p.inj_f, Q0(q), QN(q), s, nullptr, hc_peer(c, l));
            }
#else
            for (int q = 0; q < nq; ++q) pf_hc_read_rows(p, p.R, p.bo_a, p.inj_a, L, 1, eps, p.mixed, p.inj_f,
                                                        Q0(q), QN(q), s, nullptr, hc_peer(c, l));
#endif
            ckc(cudaEventRecord(p.ev_hc[j], s), "hc event");
            ckc(cudaStreamWaitEvent(p.ag_st, p.ev_hc[j], 0), "hc wait");
            const unsigned sq = ++p.rg_seq;
            const int rset = (int) (sq & 1u);
            pf_swap_rows(p.R, D * sizeof(float), C, c, p.hg_pieces, p.rg_in[rset], p.rg_flags + rset * 8, p.nrg_in[rset], p.nrg_flags + rset * 8, sq, p.ag_st, p.timing);
            ckc(cudaEventRecord(p.ev_rg[j], p.ag_st), "swap done");
        });
    };
    auto swap_join = [&](CardBuf& b, Pf& p, int j) {
        ckc(cudaStreamWaitEvent(b.st, p.ev_ag[j], 0), "swap join");
        if (p.hf16) {   // every row from the f16 values (own rows too: both cards must hold the same numbers)
            k_f16_f32<<<grid_for((size_t) C * N), 256, 0, b.st>>>(p.mixhk[j], C, N, p.mixed, N);
            ckc(cudaMemcpyAsync(p.xh, p.mixhk[j], (size_t) C * N * sizeof(__half), cudaMemcpyDeviceToDevice, b.st), "mixh");
        } else k_f32_f16<<<grid_for((size_t) C * N), 256, 0, b.st>>>(p.mixed, (size_t) C * N, p.xh);
    };
    auto xpass_prefetch_l0 = [&] {
        each([&](int c, CardBuf&, const CardW&, Pf& p) {
            ckc(cudaStreamWaitEvent(p.cs, p.ev_done[0], 0), "xpass wait 0");
            ckc(cudaStreamWaitEvent(p.cs, p.ev_done[(NL - 1) & 1], 0), "xpass wait tail");
            auto measure = p.timing.scope("stage_in", p.cs);
            for (const Pf::Copy& cp : p.copies[0]) ckc(cudaMemcpyAsync(cp.dst, cp.src, cp.n, cudaMemcpyDefault, p.cs), "xpass copy l0");
            ckc(cudaEventRecord(p.ev_ready[0], p.cs), "xpass l0 ready");
            v3.cards[c].xpass_prefetched_l0 = true;
        });
    };
    for (int l = 0; l < NL; ++l) {
        const int stage_l_end = pf_[0]->stage_trim_last ? NL - 1 : NL;
        const bool stage_next = staging && !on_demand && !lookahead_on && (l + 1 < stage_l_end);
        const bool stagger_next = stage_next && pf_[0]->stage_stagger;
        if (stage_next && !stagger_next) stage_in(l + 1);   // the last layer runs no experts
        if (l == NL - 1 && pf_[0]->stage_trim_last && staging && !on_demand && v3.borrow_active && v3.keep_borrow_next && v3.xpass_prefetch_on)
            xpass_prefetch_l0();
#if FNX_DF2
        // DFlash2: layer l - 1's completed output (its FFN half's sum folded into R as the next read would) is the tap of the rows of the last kRing positions of
        // this read. Before this layer's reads fold the sum into R; in the split read (HCSPLIT) a card holds the sums of its own rows only and taps those
        if (df2_ && !df2_tap_block_ && l > 0 && df2_slot_[(size_t) (l - 1)] >= 0) {
            const int slot = df2_slot_[(size_t) (l - 1)];
            for (int j2 = 0; j2 < nk; ++j2) {
                use(j2);
                const int lo = std::max(0, df2_seg_end_ - df2::kRing - pos0[(size_t) j2]);
                if (lo >= C) continue;
                const bool own_rows = hs && l - 1 >= PLE_LAYER;
                each([&](int c, CardBuf& b, const CardW&, Pf& p) {
                    int a = lo, z = C;
                    if (own_rows) {
                        const int own = (c + 1) % NCARD, r0 = hs_full ? 0 : own * C / NCARD, nr = hs_full ? C : (own + 1) * C / NCARD - r0;
                        a = std::max(a, r0), z = std::min(z, r0 + nr);
                    } else if (c != 0) {
                        return;   // every card holds all the sums: the first taps
                    }
                    if (a >= z) return;
                    if (p.overlap) ckc(cudaStreamWaitEvent(b.st, p.ev_rf[j2], 0), "ffn sum");
                    df2_prompt_tap(slot, pos0[(size_t) j2] + a, a, z - a, b, p.R, p.bo_f, p.inj_f);
                });
            }
        }
#endif
        for (int j = 0; j < nk; ++j) {
            use(j);
            // ---- attention half: the last layer's FFN sum (pending in bo_f) first
            const bool pending = l > 0;
            const bool sa = hs && l > PLE_LAYER;   // this half's read is split (the PLE layer's own attention half is not: it writes every row of R)
            if (sa && j == 0)
                for (int j2 = 0; j2 < nk; ++j2) use(j2), hc_phase(l, 0, j2);
            if (sa) use(j);
            each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
                const LayerW& L = w.L[l];
                cudaStream_t s = b.st;
                if (sa) swap_join(b, p, j);
                else if (pending && p.overlap) ckc(cudaStreamWaitEvent(s, p.ev_rf[j], 0), "ffn sum");
                if (stagger_next && j == 0) {
                    const int nl = l + 1, buf = nl & 1;
                    const size_t mid = pf_split_copies_half(p.copies[nl]);
                    ckc(cudaEventRecord(p.ev_h2d_win[0][buf], s), "stage win0");
                    ckc(cudaStreamWaitEvent(p.cs, p.ev_done[buf], 0), "stage wait");
                    ckc(cudaStreamWaitEvent(p.cs, p.ev_h2d_win[0][buf], 0), "stage win0 wait");
                    if (mid > 0) {
                        auto measure = p.timing.scope("stage_in", p.cs);
                        for (size_t ci = 0; ci < mid; ++ci) {
                            const Pf::Copy& cp = p.copies[nl][ci];
                            ckc(cudaMemcpyAsync(cp.dst, cp.src, cp.n, cudaMemcpyDefault, p.cs), "stage copy");
                        }
                    }
                }
                bool apply = pending;
                if (!sa && l == PLE_LAYER) {
                    auto measure=p.timing.scope("ple",s);
                    ckc(cudaMemcpyAsync(p.ple_emb, pf_ple_[set], (size_t) C * N * 4, cudaMemcpyHostToDevice, s), "ple");
                    hc_write(p.R, p.bo_f, p.inj_f, C, s);
                    apply = false;
                    pf_dense(p, w.ple_key, w.ple_key.n_out, w.ple_key.n_in, p.ple_emb, C, p.ple_key, w.ple_key.n_out, s);
                    pf_dense(p, w.ple_value, w.ple_value.n_out, w.ple_value.n_in, p.ple_emb, C, p.ple_val, w.ple_value.n_out, s);
                    // per group (the conv history runs row by row); ple_tmp holds a group's gated and normed rows
                    for (int g = 0; g < ng; ++g) {
                        const int r0 = g * MAXT, Tg = std::min(MAXT, C - r0);
                        ple_post(p.R + (size_t) r0 * D, p.ple_key + (size_t) r0 * D, p.ple_val + (size_t) r0 * N, w.ple_norm_key,
                                 w.ple_norm_query, w.ple_norm_conv, w.ple_conv, b.ple_hist, b.ple_hsnap, Tg, eps, s, p.ple_tmp);
                    }
                }
                if (!sa)
                    pf_hc_read(p, p.R, apply ? p.bo_f : nullptr, p.inj_f, L, 0, eps, p.mixed,
                               p.inj_a, C, s, nullptr, hc_peer(c, l));
#if FNX_DF2
                if (c == 0 && df2_ && df2_tap_block_ && df2_slot_[(size_t) l] >= 0) {
                    const int lo = std::max(0, df2_seg_end_ - df2::kRing - pos0[(size_t) j]);
                    if (lo < C) df2_prompt_tap_rows(df2_slot_[(size_t) l], pos0[(size_t) j] + lo, lo, C - lo, b, p.mixed);
                }
#endif
                if (!is_attn(l)) {
                    const int nv = w.nv(), ch = w.conv_ch(), rs_qkvz = ch + nv * HS;
                    if (L.qkvz.s.q || L.qkvz.p) pf_dense_xh(p, L.qkvz, rs_qkvz, N, C, p.qkvz, rs_qkvz, s);
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
                    else if ((L.qkv.p && L.qkv.s.d) || (L.z.p && L.z.s.d))
                        pf_compact_qkvz(p, L.qkv, L.z, C, s);
#endif
                    else {
                        pf_dense_xh(p,L.qkv,L.qkv.n_out,N,C,p.qkvz,rs_qkvz,s);
                        pf_dense_xh(p,L.z,L.z.n_out,N,C,p.qkvz+L.qkv.n_out,rs_qkvz,s);
                    }
                    pf_sgemm(p, L.ab, 2 * nv, N, p.mixed, C, p.ab, 2 * nv);
                    gdn_prompt(p.qkvz, p.ab, b.chist[l], L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, current_state(b, l), p.ctl, ng, w.nk, nv, w.vmap, C, eps,
                               p.gdn_xc, p.gdn_sq, p.y32, p.gdn_ch, s);
                    pf_dense(p, L.ssm_out, N, nv * HS, p.y32, C, p.bo_a, N, s);
                } else {
                    finish_att(c, b, w, p, l);   // the previous chunk's, before qg is this chunk's
                    // mixed to f16 again (finish_att's wo used xh), then k and v from that
                    pf_dense(p, L.wq, NQH * 2 * HD, N, p.mixed, C, p.qg, NQH * 2 * HD, s);
                    pf_dense_xh(p, L.wk, NKVH * HD, N, C, p.k, NKVH * HD, s);
                    pf_dense_xh(p, L.wv, NKVH * HD, N, C, p.v, NKVH * HD, s);
                    attn_prep(p.qg, p.k, L.q_norm, L.k_norm, NQH, NKVH, p.ctl, C, eps, rope_of(b.mrope), s);
                    kv_append(p.k, p.v, b.kc[l], b.vc[l], b.pg, b.att_ring.card, C, p.ctl, s);
                    // the indexer: bf16 projections as f32 (llama.cpp's choice past 8 rows on a V100)
                    {
                    auto measure=p.timing.scope("qsa_index_select",s);
                    k_bf16_f32<<<grid_for((size_t) 512 * N), 256, 0, s>>>(L.idx_wq, (size_t) 512 * N, p.widx);
                    k_bf16_f32<<<grid_for((size_t) 128 * N), 256, 0, s>>>(L.idx_wk, (size_t) 128 * N, p.widx + (size_t) 512 * N);
                    pf_sgemm(p, p.widx, qsa_rows(), N, p.mixed, C, p.yidx, qsa_rows());
                    const int scratch_rows = qsa_ring_rows();
                    if (j == 0)
                        k_qsa_copy_tail<<<QSA_RAW_TAIL, QSA_KEY, 0, s>>>(b.qsa_ring_scratch, scratch_rows, b.qsa_ring[l], QSA_DECODE_ROWS, pos0[0]);
                    qsa_index(p.yidx, L.idx_qn, L.idx_kn, b.qsa_ring_scratch, b.qsa_pooled[l], b.pg, p.qidx, p.ctl, C, eps,
                              rope_of(b.mrope), s, scratch_rows);
                    if (j + 1 == nk)
                        k_qsa_copy_tail<<<QSA_RAW_TAIL, QSA_KEY, 0, s>>>(b.qsa_ring[l], QSA_DECODE_ROWS, b.qsa_ring_scratch, scratch_rows, pos0[j] + C);
                    // groups of rows (each with the position and tag of its first MAXT group) for QSA's block selection:
                    // qsa_pf_rows (FNX_PF_QSA_ROWS), or attn_rows() when the decode attention takes the groups too
                    // The dense staging area is idle until the next projection.
                    const int AR = p.attn_dec ? attn_rows() : p.qsa_pf_rows;
                    for (int g = 0; g * AR < C; ++g) {
                        const int r0 = g * AR, Tg = std::min(AR, C - r0);
                        const int* gctl = p.ctl + 2 + 2 * (r0 / MAXT);
                        qsa_select_pf(p.qidx + (size_t) r0 * 512, b.qsa_pooled[l], b.pg, p.scores, p.cells + (size_t) r0 * qsa_maxsel(),
                                   p.ncells + r0, max_ctx_ / 4, gctl, Tg, b.att_ring.card, s, pos0[j] + r0,
                                      reinterpret_cast<unsigned*>(p.wh), PF_WH * sizeof(__half) / sizeof(unsigned));
                        if (!p.attn_dec) continue;
                        attn(p.qg + (size_t) r0 * NQH * 2 * HD, b.kc[l], b.vc[l], b.pg, p.att + (size_t) r0 * w.nq * HD, b.att_ring,
                             (const unsigned*) (gctl + 1), 128 + l, gctl, Tg, b.att_part, s, p.cells + (size_t) r0 * qsa_maxsel(),
                             p.ncells + r0);
                    }
                    }
                    if (!p.attn_dec && p.overlap) {
                        pf_attn_start(p, b, b.kc[l], b.vc[l], c, C, j & 1, s);   // merged by finish_att
                        p.att_pend = j, p.att_pend_rows = C;
                    } else {
                        if (!p.attn_dec) pf_attention(p, b, b.kc[l], b.vc[l], c, C, s);
                        pf_dense(p, L.wo, N, w.nq * HD, p.att, C, p.bo_a, N, s);
                    }
                }
            });
            if (l == NL - 1 && !mtp_) continue;   // the last layer's FFN half changes no state
            each([&](int c, CardBuf& b, const CardW&, Pf& p) {
                if (p.ring_sm) ring_sum(p.ring, p.bo_a, C, (const unsigned*) (p.ctl + 1), 2 * l, b.st);
                else if (p.overlap) {
                    if (!is_attn(l) || p.attn_dec) ring_async(c, b, p, p.bo_a, nullptr, j, p.ev_ra[j], C, hs && l >= PLE_LAYER);   // else finish_att's
                } else pf_ring(p, c, p.bo_a, C, nullptr, b.ring.err, b.st);
            });
        }
        if (is_attn(l)) each([&](int c, CardBuf& b, const CardW& w, Pf& p) { finish_att(c, b, w, p, l); });   // the last chunk
        if (l == NL - 1 && !mtp_) continue;
        for (int j = 0; j < nk; ++j) {
            use(j);
            each([&](int, CardBuf& b, const CardW&, Pf& p) {
                if (p.overlap) ckc(cudaStreamWaitEvent(b.st, p.ev_ra[j], 0), "attention sum");
            });
            const bool sf = hs && l >= PLE_LAYER;   // this half's read is split
            if (sf && j == 0) {
                for (int j2 = 0; j2 < nk; ++j2) {
                    use(j2);
                    if (l == NL - 1) draft_r_phase(l, j2);
                    else hc_phase(l, 1, j2);
                }
                use(j);
            }
            if (l == NL - 1 && sf) continue;   // read and swap issued above
            if (l == NL - 1) {
                // the draft layer's source: R with the last attention write folded in, as a window's FFN-half read leaves it
                each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
                    if (pf_hc_epilogue()) return pf_hc_residual75(p.R, p.bo_a, p.inj_a, 0, C, b.st);
#endif
                    const LayerW& L = w.L[l];
                    pf_hc_read(p, p.R, p.bo_a, p.inj_a, L, 1, eps, p.mixed, p.inj_f, C, b.st, nullptr, hc_peer(c, l));
                });
                continue;
            }
            // ---- FFN half
            bool any_cold = false;
            if (on_demand || lookahead_on)
                for (int c = 0; c < NCARD; ++c) any_cold = any_cold || pf_[(size_t) c]->layer_has_cold[l];
            if ((on_demand || lookahead_on) && any_cold) {
                if (j == 0) {
                    for (int c = 0; c < NCARD; ++c) {
                        PfLayerStageTrack<NEXP>& trk = od_layer_track[c];
                        trk.reset();
                        if (lookahead_on) {
                            Pf& p = *pf_[(size_t) c];
                            const LayerW& Lw = m_.cards[(size_t) c].L[(size_t) l];
                            PfV3Card& vc = v3.cards[c];
                            const size_t gs = Lw.gu_e_stride, ds = Lw.down_e_stride;
                            char* gu_base = p.stage[l & 1];
                            char* dn_base = gu_base ? gu_base + (size_t) vc.la_max_fit[l] * gs : nullptr;
                            for (int e = 0; e < NEXP; ++e) {
                                if (!vc.la_pre_mask[l][e]) continue;
                                trk.staged[e] = true;
                                trk.gu[e] = gu_base + (size_t) trk.k * gs;
                                trk.dn[e] = dn_base + (size_t) trk.k * ds;
                                ++trk.k;
                            }
                            p.staged += (size_t) trk.k * (gs + ds);
                            trk.waited = true;
                            trk.used = true;
                        }
                    }
                }
                each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
                    const LayerW& L = w.L[l];
                    cudaStream_t s = b.st;
                    const int P = C * TOPK, ffs = w.ff1 - w.ff0;
                    if (sf) swap_join(b, p, j);
                    else pf_hc_read(p, p.R, p.bo_a, p.inj_a, L, 1, eps, p.mixed, p.inj_f, C, s, nullptr, hc_peer(c, l));
#if !FNX_HIP && FNX_CPU_COLD_BUILD && !FNX_Q4_35B && !FNX_27B
                    const bool use_cpu_cold = pf_cpu_cold_k > 0 && pf_cold_ctx && p.layer_has_cold[l];
                    if (use_cpu_cold) ckc(cudaEventRecord(pf_cold_ctx->cards[c].ev_mixed[l & 1], s), "ev_mixed");
#else
                    const bool use_cpu_cold = false;
#endif
                    auto measure_moe = p.timing.scope("moe_compute", s);
                    if (p.moe_q8) quantize_q8_1(p.mixed, p.xq, N, C, s);
                    pf_sgemm(p, L.router, NEXP + 1, N, p.mixed, C, p.logits, NEXP + 1);
                    k_pf_top10<<<(C + 7) / 8, 256, 0, s>>>(p.logits, C, p.topi, p.topw);
                    ckc(cudaMemsetAsync(p.cnt, 0, NEXP * 4, s), "cnt");
                    k_pf_count<<<(P + 255) / 256, 256, 0, s>>>(p.topi, P, p.cnt);
                    if (v3.borrow_active && v3.stage_refill_on && v3.cards[c].prompt_hits_d) {
                        PfV3Card& vc = v3.cards[c];
                        k_pf_accum_hits<<<1, NEXP, 0, s>>>(p.cnt, vc.prompt_hits_d + (size_t) l * NEXP);
                        if (l == NL - 2 && j == nk - 1 && !v3.keep_borrow_next) {
                            ckc(cudaMemcpyAsync(vc.prompt_hits_h, vc.prompt_hits_d, (size_t) NL * NEXP * sizeof(int),
                                                cudaMemcpyDeviceToHost, s), "hits d2h");
                            ckc(cudaEventRecord(vc.ev_hits, s), "hits ev");
                            if (c == NCARD - 1) v3.hits_d2h_issued = true;
                        }
                    }
                    if (p.layer_has_cold[l]) {
                        ckc(cudaMemcpyAsync(p.cnt_h, p.cnt, NEXP * sizeof(int), cudaMemcpyDeviceToHost, s), "cnt d2h");
#if !FNX_HIP && FNX_CPU_COLD_BUILD && !FNX_Q4_35B && !FNX_27B
                        if (use_cpu_cold)
                            ckc(cudaMemcpyAsync(pf_cold_ctx->cards[c].topi_h, p.topi, (size_t) P * sizeof(int),
                                                cudaMemcpyDeviceToHost, s), "topi d2h");
#endif
                        ckc(cudaEventRecord(p.ev_cnt, s), "cnt event");
                    }
                    if (b.route_cnt) route_count(p.topi, P, b.route_cnt + (size_t) (NL + l) * NEXP, s);
                    if (!use_cpu_cold) {
                        k_pf_jobbase<<<1, NEXP, 0, s>>>(p.cnt, p.jbase, p.njobs);
                        k_pf_fill<<<NEXP, PF_FILL_THREADS, 0, s>>>(p.topi, P, p.cnt, p.jbase, p.jobs_gu, p.jobs_dn);
                    }
                    // Run the shared expert while p.cnt_h crosses PCIe and p.cs packs hit cold experts.
                    pf_dense_xh(p, L.sh_gu.s, 2 * ffs, N, C, p.shg, 2 * ffs, s);
                    k_pf_swiglu<<<grid_for((size_t) C * ffs), 256, 0, s>>>(p.shg, ffs, C, p.shh);
                    k_q8s_f16<<<grid_for((size_t) N * ffs), 256, 0, s>>>(L.sh_down.s.q, L.sh_down.s.d, (size_t) N * ffs, p.wh);
                    pf_gemm(p, p.wh, N, ffs, p.shh, C, p.part + (size_t) P * N, N, s);
                });
                each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
                    const LayerW& L = w.L[l];
                    cudaStream_t s = b.st;
                    const int P = C * TOPK, ffs = w.ff1 - w.ff0;
                    const size_t base = (size_t) l * NEXP, gs = L.gu_e_stride, ds = L.down_e_stride;
                    DW gu_e = L.gu_e, down_e = L.down_e;
                    gu_e.ep = p.ep_gu + base, down_e.ep = p.ep_dn + base;
                    PfLayerStageTrack<NEXP>& trk = od_layer_track[c];
                    const int stage_buf = l & 1;
                    const bool* cpu_exp_mask = nullptr;
                    if (p.layer_has_cold[l]) {
                        ckc(cudaEventSynchronize(p.ev_cnt), "cnt sync");
#if !FNX_HIP && FNX_CPU_COLD_BUILD && !FNX_Q4_35B && !FNX_27B
                        if (pf_cpu_cold_k > 0 && pf_cold_ctx) {
                            PfCpuColdCard& cc = pf_cold_ctx->cards[c];
                            const int buf = l & 1;
                            if (cc.buf_busy[buf]) {
                                ckc(cudaEventSynchronize(cc.ev_cpu_done[buf]), "cpu cold prev done");
                                cc.buf_busy[buf] = false;
                            }
                            const double* score_l = m_.score.size() == (size_t) NL * NEXP ? m_.score.data() + base : nullptr;
                            const auto split = pf_plan_hetero_cold_split(
                                NEXP, TOPK, C, pf_cpu_cold_k, cc.max_cpu_pairs, p.slot_h + base, p.cnt_h, cc.topi_h,
                                gs + ds, cc.is_cpu_exp, cc.cnt_gpu_h, cc.pf_cpu_tasks[buf], cc.pf_cpu_tok_ids[buf],
                                cc.pf_cpu_pair_ids[buf], cc.tok_map.data(), trk.staged, score_l);
                            if (split.n_cpu_jobs > 0) {
                                cpu_exp_mask = cc.is_cpu_exp;
                                cpu_pairs[c] += split.n_cpu_pairs;
                                cpu_jobs[c] += split.n_cpu_jobs;
                                ckc(cudaMemcpyAsync(p.cnt, cc.cnt_gpu_h, NEXP * sizeof(int), cudaMemcpyHostToDevice, s), "cnt gpu h2d");
                                k_pf_jobbase<<<1, NEXP, 0, s>>>(p.cnt, p.jbase, p.njobs);
                                // topi still includes the CPU pairs. The scan path assumes every
                                // occurrence has a GPU job and would overwrite the next expert.
                                k_pf_fill<<<NEXP, PF_FILL_THREADS, 0, s>>>(p.topi, P, p.cnt, p.jbase, p.jobs_gu, p.jobs_dn
#if FNX_ARCH == 75
                                                                            , false
#endif
                                );
                                if (cc.fp16) {
                                    pf_half_input(cc, buf, reinterpret_cast<const uint16_t*>(p.xh), C, split);
                                    if (c == NCARD - 1) pf_half_dispatch(*pf_cold_ctx, l);
                                } else {
                                    ckc(cudaStreamWaitEvent(cc.cpu_st, cc.ev_mixed[buf], 0), "wait mixed");
                                    ckc(cudaMemcpyAsync(cc.pf_cpu_tok_ids_d, cc.pf_cpu_tok_ids[buf],
                                                        (size_t) split.n_uniq_tokens * sizeof(int), cudaMemcpyHostToDevice,
                                                        cc.cpu_st), "tok_ids h2d");
                                    const dim3 qgrid((unsigned) ((N / 32 + 7) / 8), (unsigned) split.n_uniq_tokens);
                                    k_pf_quantize_sel_q8_1<<<qgrid, 256, 0, cc.cpu_st>>>(
                                        p.mixed, cc.pf_cpu_tok_ids_d, cc.pf_cpu_xq_d, N, split.n_uniq_tokens);
                                    ckc(cudaMemcpyAsync(cc.pf_cpu_xq[buf], cc.pf_cpu_xq_d,
                                                        (size_t) split.n_uniq_tokens * (size_t) (N / 32) * sizeof(ColdWire),
                                                        cudaMemcpyDeviceToHost, cc.cpu_st), "cpu_xq d2h");
                                    ckc(cudaEventRecord(cc.ev_cpu_in[buf], cc.cpu_st), "ev_cpu_in");
                                    cc.active_pairs[buf] = split.n_cpu_pairs;
                                    const int dev_id = cc.dev;
                                    cudaEvent_t ev_in = cc.ev_cpu_in[buf];
                                    cc.pool->dispatch_prefill({l, split.n_uniq_tokens, split.n_cpu_jobs, split.n_cpu_pairs,
                                                               cc.pf_cpu_xq[buf], cc.pf_cpu_tasks[buf], cc.pf_cpu_out[buf],
                                                               [dev_id, ev_in] {
                                                                   pf_cpu_cold_ck(cudaSetDevice(dev_id), "setDevice");
                                                                   pf_cpu_cold_ck(cudaEventSynchronize(ev_in), "ev_cpu_in sync");
                                                               }});
                                }
                            } else {
                                k_pf_jobbase<<<1, NEXP, 0, s>>>(p.cnt, p.jbase, p.njobs);
                                k_pf_fill<<<NEXP, PF_FILL_THREADS, 0, s>>>(p.topi, P, p.cnt, p.jbase, p.jobs_gu, p.jobs_dn);
                            }
                        }
#endif
                        int n_new_cold = 0, n_reused_cold = 0;
                        for (int e = 0; e < NEXP; ++e) {
                            if (p.slot_h[base + e] >= 0 || p.cnt_h[e] <= 0 || (cpu_exp_mask && cpu_exp_mask[e])) continue;
                            if (trk.staged[e]) ++n_reused_cold;
                            else ++n_new_cold;
                        }
                        const int max_fit = (gs + ds) ? (int) (p.stage_bytes / (gs + ds)) : 0;
                        const int avail_fit = std::max(0, max_fit - trk.k);
                        const int take_new = std::min(n_new_cold, avail_fit);
                        std::vector<Pf::Copy> tail_cp;
                        std::vector<Pf::Copy>& cp = lookahead_on ? tail_cp : p.copies[l];
                        cp.clear();
                        if (take_new > 0) {
                            const bool ranked = n_new_cold > take_new && m_.score.size() == (size_t) NL * NEXP;
                            bool stage_pick[NEXP] = {};
                            if (ranked) {
                                int ids[NEXP], count = 0;
                                for (int e = 0; e < NEXP; ++e)
                                    if (p.slot_h[base + e] < 0 && p.cnt_h[e] > 0 && !trk.staged[e] &&
                                        !(cpu_exp_mask && cpu_exp_mask[e]))
                                        ids[count++] = e;
                                std::partial_sort(ids, ids + take_new, ids + count, [&](int a, int b) {
                                    const auto sa = m_.score[base + a], sb = m_.score[base + b];
                                    return sa == sb ? a < b : sa > sb;
                                });
                                for (int i = 0; i < take_new; ++i) stage_pick[ids[i]] = true;
                            }
                            char* gu_base = p.stage[stage_buf];
                            char* dn_base = gu_base + (size_t) max_fit * gs;
                            int taken = 0;
                            for (int e = 0; e < NEXP && taken < take_new; ++e) {
                                const size_t i = base + (size_t) e;
                                if (p.slot_h[i] >= 0 || p.cnt_h[e] <= 0 || trk.staged[e] ||
                                    (cpu_exp_mask && cpu_exp_mask[e]))
                                    continue;
                                if (ranked && !stage_pick[e]) continue;
                                char* g_dst = gu_base + (size_t) trk.k * gs;
                                char* d_dst = dn_base + (size_t) trk.k * ds;
                                trk.staged[e] = true;
                                trk.gu[e] = g_dst;
                                trk.dn[e] = d_dst;
                                pf_add_sliced_copy(cp, w.ec_host_gu[i], g_dst, gs, p.stage_slice_bytes);
                                pf_add_sliced_copy(cp, w.ec_host_dn[i], d_dst, ds, p.stage_slice_bytes);
                                ++trk.k;
                                ++taken;
                                p.staged += gs + ds;
                            }
                        }
                        p.in_place += (size_t) (n_new_cold - take_new) * (gs + ds);
                        if (trk.k > 0 && (take_new > 0 || n_reused_cold > 0)) {
                            trk.used = true;
                            if (!cp.empty() || !trk.table_ready) {
                                for (int e = 0; e < NEXP; ++e) {
                                    const size_t i = base + (size_t) e;
                                    if (p.slot_h[i] >= 0) {
                                        p.ep_od_hgu[stage_buf][e] = p.ep_hgu[i];
                                        p.ep_od_hdn[stage_buf][e] = p.ep_hdn[i];
                                    } else if (trk.staged[e]) {
                                        p.ep_od_hgu[stage_buf][e] = trk.gu[e];
                                        p.ep_od_hdn[stage_buf][e] = trk.dn[e];
                                    } else {
                                        p.ep_od_hgu[stage_buf][e] = w.ec_host_gu[i];
                                        p.ep_od_hdn[stage_buf][e] = w.ec_host_dn[i];
                                    }
                                }
                                if (!trk.waited) {
                                    ckc(cudaStreamWaitEvent(p.cs, p.ev_done[stage_buf], 0), "od stage wait");
                                    trk.waited = true;
                                }
                                if (!cp.empty()) {
                                    auto measure = p.timing.scope("stage_in", p.cs);
                                    for (const Pf::Copy& cpy : cp)
                                        ckc(cudaMemcpyAsync(cpy.dst, cpy.src, cpy.n, cudaMemcpyDefault, p.cs), "od stage copy");
                                }
                                ckc(cudaMemcpyAsync(p.ep_od_gu[stage_buf], p.ep_od_hgu[stage_buf], (size_t) NEXP * sizeof(char*),
                                                    cudaMemcpyHostToDevice, p.cs), "od tables");
                                ckc(cudaMemcpyAsync(p.ep_od_dn[stage_buf], p.ep_od_hdn[stage_buf], (size_t) NEXP * sizeof(char*),
                                                    cudaMemcpyHostToDevice, p.cs), "od tables");
                                trk.table_ready = true;
                                ckc(cudaEventRecord(p.ev_ready[stage_buf], p.cs), "od stage ready");
                                ckc(cudaStreamWaitEvent(s, p.ev_ready[stage_buf], 0), "od stage in");
                            }
                            gu_e.ep = p.ep_od_gu[stage_buf];
                            down_e.ep = p.ep_od_dn[stage_buf];
                        }
                    }
                    {
                        auto measure_moe = p.timing.scope("moe_compute", s);
                        if (p.moe_q8) {
                            moe_gate_up_big(gu_e, L.gu_e_stride, p.jobs_gu, p.njobs, pf_jobs_, p.xq, p.gu, s);
                            if (is_down_256(down_e.type)) moe_down_big_k(down_e, L.down_e_stride, p.jobs_dn, p.njobs, pf_jobs_, p.gu, p.part, s);
                            else moe_down_big(down_e, L.down_e_stride, p.jobs_dn, p.njobs, pf_jobs_, p.gu, p.part, s);
                        } else {
                            moe_gate_up_mma(gu_e, L.gu_e_stride, p.jobs_gu, p.njobs, pf_jobs_, reinterpret_cast<const uint16_t*>(p.xh), p.gu, s);
                            swiglu_h16(p.gu, ffs, P, p.h16, s);
                            moe_down_mma(down_e, L.down_e_stride, p.jobs_dn, p.njobs, pf_jobs_, p.h16, p.part, s);
                        }
                    }
                    if (j == nk - 1 && (trk.used || lookahead_on)) ckc(cudaEventRecord(p.ev_done[stage_buf], s), "od stage done");
                    ckc(cudaGetLastError(), "ffn");
                });
            } else {
                each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
                    const LayerW& L = w.L[l];
                    cudaStream_t s = b.st;
                    const int P = C * TOPK, ffs = w.ff1 - w.ff0;
                    DW gu_e = L.gu_e, down_e = L.down_e;
                    if (staging) {
                        gu_e.ep = p.ep_gu + (size_t) l * NEXP, down_e.ep = p.ep_dn + (size_t) l * NEXP;
                        if (!on_demand && !lookahead_on && j == 0) ckc(cudaStreamWaitEvent(s, p.ev_ready[l & 1], 0), "stage in");
                    }
                    if (sf) swap_join(b, p, j);
                    else pf_hc_read(p, p.R, p.bo_a, p.inj_a, L, 1, eps, p.mixed, p.inj_f, C, s, nullptr, hc_peer(c, l));
                    if (stagger_next && j == 0) {
                        const int nl = l + 1, buf = nl & 1;
                        const size_t mid = pf_split_copies_half(p.copies[nl]);
                        ckc(cudaEventRecord(p.ev_h2d_win[1][buf], s), "stage win1");
                        ckc(cudaStreamWaitEvent(p.cs, p.ev_h2d_win[1][buf], 0), "stage win1 wait");
                        if (mid < p.copies[nl].size()) {
                            auto measure = p.timing.scope("stage_in", p.cs);
                            for (size_t ci = mid; ci < p.copies[nl].size(); ++ci) {
                                const Pf::Copy& cp = p.copies[nl][ci];
                                ckc(cudaMemcpyAsync(cp.dst, cp.src, cp.n, cudaMemcpyDefault, p.cs), "stage copy");
                            }
                        }
                        ckc(cudaEventRecord(p.ev_ready[buf], p.cs), "stage ready");
                    }
                    auto measure_moe=p.timing.scope("moe_compute",s);
                    if (p.moe_q8) quantize_q8_1(p.mixed, p.xq, N, C, s);   // else xh holds the hc read's f16 of mixed
                    pf_sgemm(p, L.router, NEXP + 1, N, p.mixed, C, p.logits, NEXP + 1);
                    k_pf_top10<<<(C + 7) / 8, 256, 0, s>>>(p.logits, C, p.topi, p.topw);
                    ckc(cudaMemsetAsync(p.cnt, 0, NEXP * 4, s), "cnt");
                    k_pf_count<<<(P + 255) / 256, 256, 0, s>>>(p.topi, P, p.cnt);
                    if (v3.borrow_active && v3.stage_refill_on && v3.cards[c].prompt_hits_d) {
                        PfV3Card& vc = v3.cards[c];
                        k_pf_accum_hits<<<1, NEXP, 0, s>>>(p.cnt, vc.prompt_hits_d + (size_t) l * NEXP);
                        if (l == NL - 2 && j == nk - 1 && !v3.keep_borrow_next) {
                            ckc(cudaMemcpyAsync(vc.prompt_hits_h, vc.prompt_hits_d, (size_t) NL * NEXP * sizeof(int),
                                                cudaMemcpyDeviceToHost, s), "hits d2h");
                            ckc(cudaEventRecord(vc.ev_hits, s), "hits ev");
                            if (c == NCARD - 1) v3.hits_d2h_issued = true;
                        }
                    }
                    if (b.route_cnt) route_count(p.topi, P, b.route_cnt + (size_t) (NL + l) * NEXP, s);
                    k_pf_jobbase<<<1, NEXP, 0, s>>>(p.cnt, p.jbase, p.njobs);
#if !FNX_HIP && FNX_ARCH == 75 && !FNX_27B
                    static const bool hist = env_int("FNX_PF_ROUTE_HIST", 0) != 0;
                    const int tiles = (P + PF_FILL_THREADS - 1) / PF_FILL_THREADS;
                    if (hist && tiles && size_t(tiles) * NEXP * sizeof(int) <= PF_WH * sizeof(__half)) {
                        // The shared expert reuses wh only after scatter on this stream.
                        auto* bins = reinterpret_cast<int*>(p.wh);
                        k_route_hist75<<<tiles, PF_FILL_THREADS, 0, s>>>(p.topi, P, bins);
                        k_route_prefix75<<<(NEXP + 63) / 64, 64, 0, s>>>(bins, tiles);
                        k_route_scatter75<<<tiles, PF_FILL_THREADS, 0, s>>>(p.topi, P, p.cnt, p.jbase, bins, p.jobs_gu, p.jobs_dn);
                    } else
#endif
                        k_pf_fill<<<NEXP, PF_FILL_THREADS, 0, s>>>(p.topi, P, p.cnt, p.jbase, p.jobs_gu, p.jobs_dn);
                    if (p.moe_q8) {
                        moe_gate_up_big(gu_e, L.gu_e_stride, p.jobs_gu, p.njobs, pf_jobs_, p.xq, p.gu, s);
                        if (is_down_256(down_e.type)) moe_down_big_k(down_e, L.down_e_stride, p.jobs_dn, p.njobs, pf_jobs_, p.gu, p.part, s);
                        else moe_down_big(down_e, L.down_e_stride, p.jobs_dn, p.njobs, pf_jobs_, p.gu, p.part, s);
                    } else {
#if !FNX_HIP && FNX_ARCH == 75
                        if (!moe_pair75(gu_e, L.gu_e_stride, p.jobs_gu, p.njobs, pf_jobs_, p.xh, ffs, p.h16, s))
#endif
                        {
                            moe_gate_up_mma(gu_e, L.gu_e_stride, p.jobs_gu, p.njobs, pf_jobs_, reinterpret_cast<const uint16_t*>(p.xh), p.gu, s);
                            swiglu_h16(p.gu, ffs, P, p.h16, s);
                        }
                        moe_down_mma(down_e, L.down_e_stride, p.jobs_dn, p.njobs, pf_jobs_, p.h16, p.part, s);
                    }
                    if (staging && (!on_demand || lookahead_on) && j == nk - 1) ckc(cudaEventRecord(p.ev_done[l & 1], s), "stage done");
                    // the shared expert: rows P + t of part
                    pf_dense_xh(p, L.sh_gu.s, 2 * ffs, N, C, p.shg, 2 * ffs, s);   // xh: still the f16 of mixed
                    k_pf_swiglu<<<grid_for((size_t) C * ffs), 256, 0, s>>>(p.shg, ffs, C, p.shh);
#if !FNX_HIP && FNX_ARCH == 75 && FNX_Q4_35B
                    k_q8s_f16<__half><<<grid_for(size_t(N)*ffs / (q4_vec75() ? 8 : 1)), 256, 0, s>>>(
                        L.sh_down.s.q, L.sh_down.s.d, size_t(N)*ffs, p.wh);
#else
                    k_q8s_f16<<<grid_for((size_t) N * ffs), 256, 0, s>>>(L.sh_down.s.q, L.sh_down.s.d, (size_t) N * ffs, p.wh);
#endif
                    pf_gemm(p, p.wh, N, ffs, p.shh, C, p.part + (size_t) P * N, N, s);
                    ckc(cudaGetLastError(), "ffn");
                });
            }
            each([&](int c, CardBuf& b, const CardW&, Pf& p) {
#if !FNX_HIP && FNX_CPU_COLD_BUILD && !FNX_Q4_35B && !FNX_27B
                if (pf_cpu_cold_k > 0 && pf_cold_ctx) {
                    PfCpuColdCard& cc = pf_cold_ctx->cards[c];
                    const int buf = l & 1, n_pairs = cc.active_pairs[buf];
                    if (n_pairs > 0) {
                        cc.pool->wait_prefill();
                        static const bool check_cpu = std::getenv("FNX_DUMP_FIRST_LOGITS") != nullptr;
                        if (check_cpu)
                            for (size_t i = 0; i < (size_t) n_pairs * N; ++i)
                                if (!std::isfinite(cc.pf_cpu_out[buf][i]))
                                    throw std::runtime_error("nonfinite CPU prefill at layer " + std::to_string(l));
                        if (cc.fp16) {
                            pf_half_write(cc, buf, p.part);
                        } else {
                            ckc(cudaMemcpyAsync(cc.pf_cpu_out_d, cc.pf_cpu_out[buf], (size_t) n_pairs * N * sizeof(float),
                                                cudaMemcpyHostToDevice, cc.cpu_st), "cpu_out h2d");
                            ckc(cudaMemcpyAsync(cc.pf_cpu_pair_ids_d, cc.pf_cpu_pair_ids[buf],
                                                (size_t) n_pairs * sizeof(int), cudaMemcpyHostToDevice, cc.cpu_st),
                                "pair_ids h2d");
                            k_pf_cpu_scatter<<<(unsigned) n_pairs, 256, 0, cc.cpu_st>>>(
                                p.part, cc.pf_cpu_out_d, cc.pf_cpu_pair_ids_d, N, n_pairs);
                        }
                        ckc(cudaEventRecord(cc.ev_cpu_done[buf], cc.cpu_st), "ev_cpu_done");
                        ckc(cudaStreamWaitEvent(b.st, cc.ev_cpu_done[buf], 0), "wait ev_cpu_done");
                        cc.active_pairs[buf] = 0;
                        cc.buf_busy[buf] = true;
                    }
                }
#endif
                RingMoe m;
                m.part = p.part;
                m.topw = p.topw;
                m.logits = p.logits;
                if (p.ring_sm) ring_sum(p.ring, p.bo_f, C, (const unsigned*) (p.ctl + 1), 2 * l + 1, b.st, m);
                else if (p.overlap) ring_async(c, b, p, p.bo_f, &m, j, p.ev_rf[j], C, hs && l >= PLE_LAYER);
                else pf_ring(p, c, p.bo_f, C, &m, b.ring.err, b.st);
            });
        }
        if (lookahead_on && (l + 1 < stage_l_end)) stage_in(l + 1);
    }
    if (!pf_[0]->stage_trim_last && staging && !on_demand && v3.borrow_active && v3.keep_borrow_next && v3.xpass_prefetch_on)
        xpass_prefetch_l0();
    static const bool draft8 = env_flag("FNX_PF_DRAFT8");
    if (mtp_ && !draft8)
        for (int j = 0; j < nk; ++j) {
            use(j);
            embed_token(chunks[(size_t) j].after, pos0[(size_t) j] + C, pf_after_[set]);
            if (hs)
                each([&](int, CardBuf& b, const CardW&, Pf& p) { ckc(cudaStreamWaitEvent(b.st, p.ev_rg[j], 0), "R swap"); });
            prefill_draft(C, set, pos0[j]);
        }
    if (hs && mtp_ && draft8)
        for (int j = 0; j < nk; ++j)
            each([&](int, CardBuf& b, const CardW&, Pf& p) { ckc(cudaStreamWaitEvent(b.st, p.ev_rg[j], 0), "R swap"); });
    const auto t_enq = std::chrono::steady_clock::now();
    size_t stage_capacity[NCARD] = {};
    for (int c = 0; c < NCARD; ++c) stage_capacity[c] = pf_[c]->stage_bytes;
    between();
    borrow_guard.dispatch_tail_refill();
    unsigned err = 0;
    // bounded: a copy-engine ring step waits on its flag without a timeout of its own
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    each([&](int, CardBuf& b, const CardW&, Pf&) {
#if defined(_WIN32) && !FNX_HIP
        static const bool event_wait = env_int("FNX_WAIT_EVENT_SYNC", 0) != 0;
        if (event_wait) pf_wait_pass(b.st, deadline);
        else
#endif
        for (;;) {
            const cudaError_t q = cudaStreamQuery(b.st);
            if (q == cudaSuccess) break;
            if (q != cudaErrorNotReady) ckc(q, "prefill sync");
            if (std::chrono::steady_clock::now() > deadline)
                throw std::runtime_error("prefill: a pass did not finish in 120 s (a ring step's flag never came?)");
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        unsigned e = 0;
        ckc(cudaMemcpy(&e, b.ring.err, 4, cudaMemcpyDeviceToHost), "err");
        err |= e;
    });
    if (err) throw std::runtime_error("prefill: ring error " + std::to_string(err));
    if (!(mtp_ && draft8)) borrow_guard.release(false);
    const auto t_main = std::chrono::steady_clock::now();
    if (mtp_ && draft8) {
        for (int j = 0; j < nk; ++j) {
            use(j);
            const std::vector<int>& tokens = chunks[(size_t) j].tokens;
            for (int r0 = 0; r0 < C; r0 += MAXT) {
                const int T = std::min(MAXT, C - r0);
                std::vector<const float*> src;
                for (Pf* p : pf_) src.push_back(p->R + (size_t) r0 * D);
                std::vector<int> next(tokens.begin() + r0 + 1, tokens.begin() + r0 + T);
                next.push_back(r0 + T < C ? tokens[(size_t) (r0 + T)] : chunks[(size_t) j].after);
                draft_rows(src, T, next, pos0[(size_t) j] + r0);
            }
        }
        borrow_guard.release(false);
    }
    use(0);
    for (const PfChunk& c : chunks) history_.insert(history_.end(), c.tokens.begin(), c.tokens.end());
    pos_ += rows;
#if FNX_DF2
    if (df2_) {   // the positions this pass tapped: [a, pos_) with a the later of the pass's start and the read's last kRing positions
        Df2Lane& L = df2_lane_[(size_t) cur_];
        const long a = std::max<long>(pos_ - rows, (long) df2_seg_end_ - df2::kRing), e = pos_;
        if (a < e) {
            if (L.hi == a && L.hi > L.lo) L.hi = e, L.lo = std::max<long>(L.lo, e - df2::kRing);
            else L.lo = a, L.hi = e;
        }
    }
#endif
    if (pf_[0]->timing.enabled()) each([&](int c, CardBuf&, const CardW&, Pf& p) { p.timing.flush(c); });
    static const bool timing = env_flag("FNX_PF_TIMING");
    if (timing) {
        if (staging)
            for (int c = 0; c < NCARD; ++c)
                std::fprintf(stderr, "PF_TRANSFER card=%d stage_bytes=%zu copied=%zu in_place=%zu\n",
                             c, stage_capacity[c], pf_[c]->staged, pf_[c]->in_place);
        if (pf_cpu_cold_k > 0)
            for (int c = 0; c < NCARD; ++c)
                std::fprintf(stderr, "PF_CPU card=%d k=%d jobs=%zu pairs=%zu\n", c, pf_cpu_cold_k, cpu_jobs[c], cpu_pairs[c]);
        std::fprintf(stderr, "prefill pass at %d: %d chunks, %d rows in %.1f ms (embed + upload %.1f ms, enqueued in %.1f ms, draft layer %.1f ms)",
                     pos_ - rows, nk, rows, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pass).count(),
                     std::chrono::duration<double, std::milli>(t_up - t_pass).count(),
                     std::chrono::duration<double, std::milli>(t_enq - t_pass).count(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_main).count());
        if (staging)
            for (int c = 0; c < NCARD; ++c)
                std::fprintf(stderr, "; card %d experts %zu MiB copied in, %zu MiB read in place", c, pf_[c]->staged >> 20, pf_[c]->in_place >> 20);
        std::fprintf(stderr, "\n");
    }
}

}  // namespace fnx

// Decode and fallback prompt MoE down-projection kernels for 256-value superblock quants.
#include "moe_down_k.hpp"
#include "kernels.hpp"
#include "env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "qdot.cuh"
#include "iqdot_hip.cuh"

namespace fnx {
namespace {

#include "moe_w.cuh"
#if !FNX_HIP
#include "moe_k_dot.cuh"
#endif

void ck_launch_k(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float silu_(float x) { return x / (1.0f + __expf(-x)); }

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

template <GgmlType type> __device__ __forceinline__ float vdot_k(const void* v, const block_q8_1* y, int kbx, int iqs) {
    if constexpr (type == T_Q4_K) return vec_dot_q4_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_Q5_K) return vec_dot_q5_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_Q6_K) return vec_dot_q6_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ4_XS) return vec_dot_iq4_xs_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ2_XXS) return vec_dot_iq2_q8_1<false>(v, y, kbx, iqs);
    else if constexpr (type == T_IQ2_XS) return vec_dot_iq2_q8_1<true>(v, y, kbx, iqs);
#if FNX_HIP
    else if constexpr (type == T_IQ3_S) return fnx_vec_dot_iq3_s_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ3_XXS) return fnx_vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ2_S) return fnx_vec_dot_iq2_s_q8_1(v, y, kbx, iqs);
#else
    else if constexpr (type == T_IQ3_S) return vec_dot_iq3_s_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ3_XXS) return vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ2_S) return vec_dot_iq2_s_q8_1(v, y, kbx, iqs);
#endif
    else return 0.0f;
}

template <GgmlType type> constexpr int vdr_of_k() {
    if constexpr (type == T_Q4_K) return VDR_Q4_K;
    else if constexpr (type == T_Q5_K) return VDR_Q5_K;
    else if constexpr (type == T_Q6_K) return VDR_Q6_K;
    else if constexpr (type == T_IQ4_XS) return VDR_IQ4_XS;
    else if constexpr (type == T_IQ3_S) return VDR_IQ3_S;
    else if constexpr (type == T_IQ3_XXS) return VDR_IQ3_XXS;
    else if constexpr (type == T_IQ2_XXS) return VDR_IQ2_XXS;
    else if constexpr (type == T_IQ2_XS) return VDR_IQ2_XS;
    else return VDR_IQ2_S;
}

template <GgmlType type> constexpr int per_block_k() { return qtraits<type>::qi / vdr_of_k<type>(); }

template <GgmlType TA> int moe_g_k(int ncols) {
    constexpr int pa = per_block_k<TA>();
    const int lanes = (ncols / qtraits<TA>::qk) * pa;
    int G = pa;
    while (G < lanes && G < 32) G *= 2;
    return G;
}

constexpr int DNK_THREADS = 128;
constexpr int DNK_MAXB = FF_CARD_MAX / 32 > 8 ? FF_CARD_MAX / 32 : 8;

#if !FNX_HIP
constexpr int DNK_DECODE_THREADS = 256;
__device__ __align__(4) block_q8_1 g_moe_hq_k[MAXT * TOPK][DNK_MAXB];

__device__ __forceinline__ void quantize_h_k(const float* gate, int ffs, int lane, block_q8_1& h) {
    const float x = silu_(gate[lane]) * gate[ffs + lane];
    const float amax = wmax(fabsf(x)), sum = wsum(x);
    const float d = amax / 127.0f;
    h.qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(x / d);
    if (lane == 0) h.ds = make_half2(__float2half(d), __float2half(sum));
}

__global__ void k_moe_h_k(const float* gu, int ffs, int pairs) {
    const int nb = ffs / 32, q = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (q >= pairs * nb) return;
    const int e = q / nb, b = q % nb;
    quantize_h_k(gu + (size_t) e * 2 * ffs + b * 32, ffs, threadIdx.x % 32, g_moe_hq_k[e][b]);
}

#if !FNX_Q4_35B && !FNX_27B
__global__ void k_moe_h_k_jobs(const float* gu, const Job* jobs, const int* njobs, int ffs) {
    if (blockIdx.x >= *njobs) return;
    const Job& job = jobs[blockIdx.x];
    const int nb = ffs / 32;
    for (int q = threadIdx.x / 32; q < job.n * nb; q += blockDim.x / 32) {
        const int e = job.y[q / nb], b = q % nb;
        quantize_h_k(gu + (size_t)e * 2 * ffs + b * 32, ffs, threadIdx.x % 32, g_moe_hq_k[e][b]);
    }
}
#endif

template <bool PRE, int THREADS>
__device__ __forceinline__ void prepare_down_hq(const Job& job, const float* gu, int ffs, block_q8_1* hq) {
    const int nb = ffs / 32;
    if constexpr (PRE) {
        static_assert(sizeof(block_q8_1) == 9 * sizeof(int));
        for (int i = threadIdx.x; i < job.n * nb * 9; i += THREADS) {
            const int h = i / 9;
            reinterpret_cast<int*>(hq)[i] = reinterpret_cast<const int*>(&g_moe_hq_k[job.y[h / nb]][h % nb])[i % 9];
        }
    } else {
        for (int b = threadIdx.x / 32; b < nb; b += THREADS / 32)
            quantize_h_k(gu + (size_t) job.y[0] * 2 * ffs + b * 32, ffs, threadIdx.x % 32, hq[b]);
    }
    __syncthreads();
}

template <GgmlType TA, int G, bool PRE, bool SINGLE, int THREADS, bool FAST>
__global__ void __launch_bounds__(THREADS) k_moe_down_decode_k(MoeW w, const Job* jobs, const int* njobs,
                                                               const float* gu, float* out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job job;
    extern __shared__ __align__(4) unsigned char scratch[];
    auto* hq = reinterpret_cast<block_q8_1*>(scratch);
    if (threadIdx.x == 0) job = jobs[ji];
    __syncthreads();

    const int ffs = SINGLE ? 256 : w.ncols;
    prepare_down_hq<PRE, THREADS>(job, gu, ffs, hq);
    const int row = blockIdx.x * (THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const char* wr = moe_expert(w, job.w) + (size_t) (live ? row : 0) * w.row_a;
    if constexpr (SINGLE && FAST) {
        // Each lane owns one weight group and reuses it for every token in the job.
        const int lane = threadIdx.x % G;
        const int offset = TA == T_Q6_K ? (lane % 2) * 4 : 0;
        int words[256 / G / 4];
        float scale;
        int sc0 = 0, sc1 = 0;
        const block_q8_1* sub = hq;
        if (live) moe_k_group<TA>(wr, 0, lane, sub, words, scale, sc0, sc1);
#pragma unroll 1
        for (int j = 0; j < (PRE ? job.n : 1); ++j) {
            const float v = live ? moe_k_accumulate<TA>(words, scale, sub[j * 8], offset, 0.f, sc0, sc1) : 0.f;
            moe_k_store<G>(v, live, row, job.out[j], out, w.nrows);
        }
    } else if constexpr (FAST) {
        moe_k_row<TA, G>(wr, ffs / 256, job, hq, nullptr, ffs / 32, live, row, out, w.nrows);
    } else {
        // These dots load the packed weights themselves. Accumulate one token
        // at a time so the mixed-quant packs also avoid a token array in local memory.
        constexpr int groups = per_block_k<TA>();
        const int lane = threadIdx.x % G, nb = ffs / 32;
        const int iqs = vdr_of_k<TA>() * (lane % groups);
#pragma unroll 1
        for (int j = 0; j < (PRE ? job.n : 1); ++j) {
            float v = 0.f;
            if (live) {
                for (int b = lane / groups; b < ffs / 256; b += G / groups)
                    v += vdot_k<TA>(wr, hq + j * nb + b * 8, b, iqs);
            }
            moe_k_store<G>(v, live, row, job.out[j], out, w.nrows);
        }
    }
}

template <GgmlType TA, int G, int THREADS, bool FAST = fast_moe_k<TA>>
void launch_decode_k(const MoeW& w, const Job* jobs, const int* njobs, int pairs, const float* gu,
                     float* out, cudaStream_t stream) {
    const int T = pairs / TOPK;
    constexpr int rows = THREADS / G;
    const dim3 grid((w.nrows + rows - 1) / rows, pairs);
    const size_t shared = (size_t) T * (w.ncols / 32) * sizeof(block_q8_1);
    constexpr int groups = FAST ? moe_k_groups<TA> : per_block_k<TA>();
    if constexpr (G == groups) {
        if (w.ncols == 256) {
            if (T > 1) k_moe_down_decode_k<TA, G, true, true, THREADS, FAST><<<grid, THREADS, shared, stream>>>(w, jobs, njobs, gu, out);
            else k_moe_down_decode_k<TA, G, false, true, THREADS, FAST><<<grid, THREADS, shared, stream>>>(w, jobs, njobs, gu, out);
            return;
        }
    }
    if (T > 1) k_moe_down_decode_k<TA, G, true, false, THREADS, FAST><<<grid, THREADS, shared, stream>>>(w, jobs, njobs, gu, out);
    else k_moe_down_decode_k<TA, G, false, false, THREADS, FAST><<<grid, THREADS, shared, stream>>>(w, jobs, njobs, gu, out);
}
#else
template <GgmlType TA, int G>
__global__ void __launch_bounds__(DNK_THREADS) k_moe_down_k(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                            const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    __shared__ block_q8_1 hq[MAXT][DNK_MAXB];
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();

    const int ffs = w.ncols, nb = ffs / 32, n = jb.n;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int q = warp; q < n * nb; q += DNK_THREADS / 32) {
        const int j = q / nb, b = q % nb;
        const float* g = gu + (size_t) jb.y[j] * 2 * ffs;
        const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
        const float amax = wmax(fabsf(xi)), sm = wsum(xi);
        const float d = amax / 127.0f;
        hq[j][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        if (lane == 0) hq[j][b].ds = make_half2(__float2half(d), __float2half(sm));
    }
    __syncthreads();

    const int row = blockIdx.x * (DNK_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const char* wr = moe_expert(w, jb.w) + (size_t) (live ? row : 0) * w.row_a;
    float tmp[MAXT] = {};
    constexpr int qk = qtraits<TA>::qk, per_block = per_block_k<TA>(), vdr = vdr_of_k<TA>(), bpi = G / per_block;
    const int gl = threadIdx.x % G, bpr = ffs / qk;
    if (live) {
#pragma unroll
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1), kqs = vdr * (gl % per_block);
#pragma unroll
            for (int j = 0; j < MAXT; ++j)
                if (j < n) tmp[j] += vdot_k<TA>(wr, &hq[j][kby], kbx, kqs);
        }
    }
#pragma unroll
    for (int j = 0; j < MAXT; ++j) {
        if (j >= n) break;
        float v = tmp[j];
#pragma unroll
        for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (live && gl == 0) out[(size_t) jb.out[j] * w.nrows + row] = v;
    }
}

#endif

template <GgmlType TA, int G>
__global__ void __launch_bounds__(DNK_THREADS) k_moe_down_big_k(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                                const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    __shared__ block_q8_1 hq[MAXT][DNK_MAXB];
    load_bigjob(jb, jobs + ji);

    const int ffs = w.ncols, nb = ffs / 32, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (DNK_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const char* wr = moe_expert(w, jb.w) + (size_t) (live ? row : 0) * w.row_a;
    constexpr int qk = qtraits<TA>::qk, per_block = per_block_k<TA>(), vdr = vdr_of_k<TA>(), bpi = G / per_block;
    const int gl = threadIdx.x % G, bpr = ffs / qk;

#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int n = min(MAXT, jb.n - b0);
        for (int q = warp; q < n * nb; q += DNK_THREADS / 32) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[b0 + j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq[j][b].ds = make_half2(__float2half(d), __float2half(sm));
        }
        __syncthreads();

        float tmp[MAXT] = {};
        if (live) {
#pragma unroll
            for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
                const int kby = kbx * (qk / QK8_1), kqs = vdr * (gl % per_block);
#pragma unroll
                for (int j = 0; j < MAXT; ++j)
                    if (j < n) tmp[j] += vdot_k<TA>(wr, &hq[j][kby], kbx, kqs);
            }
        }
#pragma unroll
        for (int j = 0; j < MAXT; ++j) {
            if (j >= n) break;
            float v = tmp[j];
#pragma unroll
            for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (live && gl == 0) out[(size_t) jb.out[b0 + j] * w.nrows + row] = v;
        }
        __syncthreads();
    }
}

template <GgmlType TA, bool BIG, typename JobT>
void launch_down_256(const MoeW& w, const JobT* jobs, const int* njobs, int njobs_lim, const float* gu, float* part, cudaStream_t s) {
    if (w.ncols <= 0 || w.ncols % qtraits<TA>::qk || w.ncols / 32 > DNK_MAXB)
        throw std::runtime_error("moe_down_k: ncols must be a positive multiple of 256 within DNK_MAXB");
#if !FNX_HIP
    if constexpr (!BIG) {
        // IQ4_XS improves at eight tokens with the smaller CTA on sm_75.
        constexpr int threads = FNX_ARCH == 75 && TA == T_IQ4_XS ? 128 : DNK_DECODE_THREADS;
        if constexpr (fast_moe_k<TA>) {
            // The default Flash-Next down results cover the 320-column path.
            if (!lowq_moe_k<TA> || fast_moe_lowq_enabled(false))
                return launch_decode_k<TA, moe_k_groups<TA>, threads>(w, jobs, njobs, njobs_lim, gu, part, s);
            if constexpr (!lowq_moe_k<TA>) return;
        }
        if constexpr (!fast_moe_k<TA> || lowq_moe_k<TA>) {
            const int G = moe_g_k<TA>(w.ncols);
            if constexpr (per_block_k<TA>() <= 8)
                if (G == 8) return launch_decode_k<TA, 8, threads, false>(w, jobs, njobs, njobs_lim, gu, part, s);
            if constexpr (per_block_k<TA>() <= 16)
                if (G == 16) return launch_decode_k<TA, 16, threads, false>(w, jobs, njobs, njobs_lim, gu, part, s);
            launch_decode_k<TA, 32, threads, false>(w, jobs, njobs, njobs_lim, gu, part, s);
        }
        return;
    } else
#endif
    {
    const int G = moe_g_k<TA>(w.ncols);
#if FNX_HIP
#define FNX_DECODE_HIP(g) else k_moe_down_k<TA, (g)><<<grid, DNK_THREADS, 0, s>>>(w, jobs, njobs, gu, part)
#else
#define FNX_DECODE_HIP(g)
#endif
#define FNX_DK(g)                                                                                                      \
    {                                                                                                                  \
        const dim3 grid((w.nrows + DNK_THREADS / (g) - 1) / (DNK_THREADS / (g)), njobs_lim);                         \
        if constexpr (BIG) k_moe_down_big_k<TA, (g)><<<grid, DNK_THREADS, 0, s>>>(w, jobs, njobs, gu, part);          \
        FNX_DECODE_HIP(g);                                                                                             \
        return;                                                                                                        \
    }
    if constexpr (per_block_k<TA>() <= 8) { if (G == 8) FNX_DK(8) }
    if constexpr (per_block_k<TA>() <= 16) { if (G == 16) FNX_DK(16) }
    FNX_DK(32)
#undef FNX_DK
#undef FNX_DECODE_HIP
    }
}

}  // namespace

#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B
static void down_k_impl(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max,
                        const float* gu, float* part, void* st, bool split) {
#else
void moe_down_k(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const float* gu, float* part, void* st) {
#endif
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    cudaStream_t s = (cudaStream_t) st;
#if !FNX_HIP
    const int T = njobs_max / TOPK;
    if (T < 1 || T > MAXT || njobs_max % TOPK || A.n_in <= 0 || A.n_in % 256 || A.n_in / 32 > DNK_MAXB)
        throw std::runtime_error("moe_down_k: invalid window or expert layout");
    if (T >= 2) {
        const int warps = DNK_DECODE_THREADS / 32, groups = njobs_max * (A.n_in / 32);
#if !FNX_Q4_35B && !FNX_27B
        if (split)
            k_moe_h_k_jobs<<<njobs_max, DNK_DECODE_THREADS, 0, s>>>(gu, jobs, njobs, A.n_in);
        else
#endif
            k_moe_h_k<<<(groups + warps - 1) / warps, DNK_DECODE_THREADS, 0, s>>>(gu, A.n_in, njobs_max);
    }
#endif
    switch (A.type) {
        case T_Q4_K: launch_down_256<T_Q4_K, false>(w, jobs, njobs, njobs_max, gu, part, s); break;
        case T_Q5_K: launch_down_256<T_Q5_K, false>(w, jobs, njobs, njobs_max, gu, part, s); break;
        case T_Q6_K: launch_down_256<T_Q6_K, false>(w, jobs, njobs, njobs_max, gu, part, s); break;
        case T_IQ4_XS: launch_down_256<T_IQ4_XS, false>(w, jobs, njobs, njobs_max, gu, part, s); break;
        case T_IQ3_S: launch_down_256<T_IQ3_S, false>(w, jobs, njobs, njobs_max, gu, part, s); break;
        case T_IQ3_XXS: launch_down_256<T_IQ3_XXS, false>(w, jobs, njobs, njobs_max, gu, part, s); break;
        case T_IQ2_XXS: launch_down_256<T_IQ2_XXS, false>(w, jobs, njobs, njobs_max, gu, part, s); break;
        case T_IQ2_XS: launch_down_256<T_IQ2_XS, false>(w, jobs, njobs, njobs_max, gu, part, s); break;
        case T_IQ2_S: launch_down_256<T_IQ2_S, false>(w, jobs, njobs, njobs_max, gu, part, s); break;
        default: throw std::runtime_error("moe_down_k: unsupported expert type " + std::to_string(A.type));
    }
    ck_launch_k("moe_down_k");
}

#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B
void moe_down_k(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const float* gu, float* part, void* st) {
    down_k_impl(A, sa, jobs, njobs, njobs_max, gu, part, st, false);
}
void moe_down_k_jobs(const DW& A, size_t sa, const Job* jobs, const int* njobs, int pairs, const float* gu, float* part, void* st) {
    down_k_impl(A, sa, jobs, njobs, pairs, gu, part, st, true);
}
#endif

void moe_down_big_k(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const float* gu, float* part, void* st) {
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    cudaStream_t s = (cudaStream_t) st;
    switch (A.type) {
        case T_Q4_K: launch_down_256<T_Q4_K, true>(w, jobs, njobs, njobs_cap, gu, part, s); break;
        case T_Q5_K: launch_down_256<T_Q5_K, true>(w, jobs, njobs, njobs_cap, gu, part, s); break;
        case T_Q6_K: launch_down_256<T_Q6_K, true>(w, jobs, njobs, njobs_cap, gu, part, s); break;
        case T_IQ4_XS: launch_down_256<T_IQ4_XS, true>(w, jobs, njobs, njobs_cap, gu, part, s); break;
        case T_IQ3_S: launch_down_256<T_IQ3_S, true>(w, jobs, njobs, njobs_cap, gu, part, s); break;
        case T_IQ3_XXS: launch_down_256<T_IQ3_XXS, true>(w, jobs, njobs, njobs_cap, gu, part, s); break;
        case T_IQ2_XXS: launch_down_256<T_IQ2_XXS, true>(w, jobs, njobs, njobs_cap, gu, part, s); break;
        case T_IQ2_XS: launch_down_256<T_IQ2_XS, true>(w, jobs, njobs, njobs_cap, gu, part, s); break;
        case T_IQ2_S: launch_down_256<T_IQ2_S, true>(w, jobs, njobs, njobs_cap, gu, part, s); break;
        default: throw std::runtime_error("moe_down_big_k: unsupported expert type " + std::to_string(A.type));
    }
    ck_launch_k("moe_down_big_k");
}

}  // namespace fnx

// Included inside prefill.cu's anonymous namespace on Flash-Next SM75.
#pragma once

struct PfHcPartition75 {
    int first, other, rows, pieces;
};
constexpr PfHcPartition75 pf_hc_partition75(int C, int dev) {
    const int first = (1-dev)*C/2, groups = ((C+1)/2 + 1023)/1024;
    return {first, dev*C/2, (2-dev)*C/2 - first, groups < 8 ? groups : 8};
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int pf_hc_weight75(int b, int width) {
    return (b / 8 % 4) * width + b / 32 * 8 + b % 8;
}

#ifdef __CUDACC__

// Keep both matrices in separate regions for consecutive hc_phase chunks.
// Each local group of four threads shares a Q8 scale.
__global__ void k_hc_trim_unpack75(Q8S down, Q8S up, uint4* dst) {
    constexpr size_t n8 = size_t(D) * LR / 8;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < 2 * n8; i += gridDim.x * blockDim.x) {
        const Q8S w = i < n8 ? down : up;
        dst[i] = pf_q8_unpack8(w.q, w.d, i % n8);
    }
}

template<class T>
__global__ void k_hc_trim_lo75(const T* down, int pairs, __half2* lo) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < pairs; i += gridDim.x * blockDim.x)
        lo[i] = __floats2half2_rn(pf_silu(float(down[2*i]) / HC), pf_silu(float(down[2*i+1]) / HC));
}

template<class T>
__global__ void k_hc_trim_mix75(const float* R, const float* wn, const float* rs, const T* up,
                                float* dst, __half* dsth) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float g[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const size_t j = size_t(t)*D + c*N + i;
            g[c] = pf_sigm(float(up[j])) * (R[j] * wn[c*N+i] * rs[t*HC+c]);
        }
        const float m = (g[0] + g[1] + g[2] + g[3]) / float(HC);
        if (dst) dst[size_t(t)*N+i] = m;
        if (dsth) dsth[size_t(t)*N+i] = __float2half(m);
    }
}

inline bool pf_hc_epilogue() {
    static const bool on = env_flag("FNX_PF_HC_EPILOGUE");
    return on;
}

// The last FFN read feeds only the draft residual. Match k_hcb_prep,
// including its explicit fused multiply-add and the sigmoid argument.
__global__ void k_hc_residual75(float* R, const float* bo, const float* inj) {
    const int t = blockIdx.x, i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float b = bo[size_t(t) * N + i];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float g = 2.0f * pf_sigm(inj[t * HC + c] / (float)HC);
        const size_t idx = size_t(t) * D + c * N + i;
        R[idx] = fmaf(b, g, R[idx]);
    }
}

inline void pf_hc_residual75(float* R, const float* bo, const float* inj, int start, int rows, cudaStream_t s) {
    if (!rows) return;
    k_hc_residual75<<<dim3(rows, (N + 255) / 256), 256, 0, s>>>(
        R + size_t(start) * D, bo + size_t(start) * N, inj + start * HC);
    ckc(cudaGetLastError(), "hc residual");
}

// A is 16 token rows, B eight transposed output rows. Each lane owns
// two adjacent channels on token groupID and groupID+8.
__device__ __forceinline__ void pf_hmma75(float (&v)[4], unsigned a, unsigned b, unsigned w) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]) : "r"(a), "r"(b), "r"(w));
}

// Staging has four half pairs of padding. Each warp consumes four 16x8
// tiles. Up shares A across warps, down shares B. No partial K sums.
template<bool Up>
__device__ __forceinline__ void pf_hc_project75(const __half* x, const __half* w, int rows, float (&acc)[4][4]) {
    constexpr int K = Up ? LR : D, A = Up ? 16 : 64, B = Up ? 128 : 32;
    static_assert(K % 32 == 0 && N % 32 == 0 && LR % 32 == 0 && HC == 4);
    __shared__ __align__(16) unsigned sh[A+B][20];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int t0 = blockIdx.y * A, j0 = blockIdx.x * 32;
    const int ar = (Up ? 0 : warp * 16) + lane / 4;
    const int br = (Up ? warp * 32 : 0) + lane / 4;
#pragma unroll 1
    for (int k = 0; k < K; k += 32) {
#pragma unroll
        for (int i = 0; i < (A+B+31)/32; ++i) {
            const int r = i * 32 + tid / 4, col = k + (tid % 4) * 8;
            if (r >= A+B) continue;
            uint4 v = {};
            if (r < A) {
                if (t0+r < rows) v = *reinterpret_cast<const uint4*>(x + size_t(t0+r) * K + col);
            } else {
                const int b = r-A;
                const int j = Up ? j0 + pf_hc_weight75(b, N) : j0 + b;
                v = *reinterpret_cast<const uint4*>(w + size_t(j) * K + col);
            }
            *reinterpret_cast<uint4*>(&sh[r][(tid % 4)*4]) = v;
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int col = q * 4 + lane % 4;
            const unsigned a = sh[ar][col], b = sh[ar+8][col];
#pragma unroll
            for (int c = 0; c < 4; ++c) pf_hmma75(acc[c], a, b, sh[A + br + c*8][col]);
        }
        __syncthreads();
    }
}

// 16 tokens x 32 hidden dimensions x 4 gates. Only the mixed row leaves
// registers. The preparation kernel already produced the injection rows.
__global__ void __launch_bounds__(128) k_hc_up_mix75(const __half* lo, const __half* w, const float* R,
                                                     const float* wn, const float* rs, int rows,
                                                     float* mixed, __half* mixh) {
    float acc[4][4] = {};
    pf_hc_project75<true>(lo, w, rows, acc);
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int t = blockIdx.y * 16 + lane / 4 + (l / 2) * 8;
        const int j = blockIdx.x * 32 + threadIdx.x / 32 * 8 + (lane % 4) * 2 + l % 2;
        if (t >= rows) continue;
        float g[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const int i = c * N + j;
            g[c] = pf_sigm(acc[c][l]) * (R[size_t(t) * D + i] * wn[i] * rs[t * HC + c]);
        }
        const float m = (g[0] + g[1] + g[2] + g[3]) / (float)HC;
        mixed[size_t(t) * N + j] = m;
        mixh[size_t(t) * N + j] = __float2half(m);
    }
}

// 64 tokens x 32 low-rank outputs. Round only after SiLU, as k_hcb_lo.
__global__ void __launch_bounds__(128) k_hc_down_silu75(const __half* x, const __half* w, int rows, __half* lo) {
    float acc[4][4] = {};
    pf_hc_project75<false>(x, w, rows, acc);
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int t = blockIdx.y * 64 + threadIdx.x / 32 * 16 + lane / 4 + (l / 2) * 8;
        if (t >= rows) continue;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int j = blockIdx.x * 32 + c * 8 + (lane % 4) * 2 + l % 2;
            lo[size_t(t) * LR + j] = __float2half(pf_silu(acc[c][l] / (float)HC));
        }
    }
}
#endif

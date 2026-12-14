// Included inside prefill.cu's anonymous namespace on Flash-Next SM75.
#pragma once

struct PfImmaLane75 {
    int token, weight, column;
};
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr PfImmaLane75 pf_imma_lane75(int tid) {
    const int lane = tid % 32, warp = tid / 32;
    return {(warp / 2)*32 + lane / 4, (warp % 2)*32 + lane / 4, (warp % 2)*32 + (lane % 4)*2};
}

#ifdef __CUDACC__

inline bool pf_imma75() {
    static const bool on = env_flag("FNX_PF_Q8_IMMA75");
    return on;
}

// One warp quantizes one block of the actual half inputs. Keep a float
// scale for every block, including a zero scale for all-zero blocks.
struct PfQ8X {
    int8_t* q;
    float* d;
};
__global__ void k_pf_q8_quant75(const __half* x, int blocks, PfQ8X dst) {
    const int lane = threadIdx.x % 32;
    for (int b = blockIdx.x * 8 + threadIdx.x / 32; b < blocks; b += gridDim.x * 8) {
        const float v = __half2float(x[b*32 + lane]);
        const float d = pf_wmax(fabsf(v)) / 127.f;
        const int q = d > 0.f ? __float2int_rn(v / d) : 0;
        dst.q[b*32 + lane] = (int8_t)max(-127, min(127, q));
        if (!lane) dst.d[b] = d;
    }
}

inline PfQ8X pf_quant75(__half* scratch, const __half* x, int blocks, cudaStream_t s) {
    PfQ8X dst{reinterpret_cast<int8_t*>(scratch), reinterpret_cast<float*>(scratch + size_t(blocks)*16)};
    k_pf_q8_quant75<<<std::min(4096, (blocks+7)/8), 256, 0, s>>>(x, blocks, dst);
    return dst;
}

__device__ __forceinline__ void pf_imma_step75(int x, int w, int& a, int& b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+r"(a), "+r"(b) : "r"(x), "r"(w));
}

// Each CTA computes 64 tokens x 64 outputs. The four 32x32 warps
// share both operands. Two m8n8k16 instructions reduce a full scale
// block before scaling; integers never accumulate across blocks.
__global__ void __launch_bounds__(128) k_pf_q8_imma75(PfQ8X x, Q8S w, int tokens, int rows,
                                                       int blocks, float* out, int ldo) {
    __shared__ __align__(16) int xs[64][12], ws[64][12];
    __shared__ float dx[64], dw[64];
    const int tid = threadIdx.x, lane = tid % 32;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const auto pos = pf_imma_lane75(tid);
    const int m = pos.token, n = pos.weight, col = pos.column;
    float acc[4][4][2] = {};
#pragma unroll 1
    for (int k = 0; k < blocks; ++k) {
        const int r = tid / 2, half = tid % 2;
        const size_t xb = size_t(m0 + r)*blocks + k, wb = size_t(n0 + r)*blocks + k;
        const int4 a = m0+r < tokens ? reinterpret_cast<const int4*>(x.q)[xb*2+half] : int4{};
        const int4 b = n0+r < rows ? reinterpret_cast<const int4*>(w.q)[wb*2+half] : int4{};
        *reinterpret_cast<int4*>(&xs[r][half*4]) = a;
        *reinterpret_cast<int4*>(&ws[r][half*4]) = b;
        if (!half) {
            dx[r] = m0+r < tokens ? x.d[xb] : 0.f;
            dw[r] = n0+r < rows ? __half2float(__ushort_as_half(w.d[wb])) : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int x0 = xs[m+i*8][lane%4], x1 = xs[m+i*8][lane%4+4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int u = 0, v = 0;
                pf_imma_step75(x0, ws[n+j*8][lane%4], u, v);
                pf_imma_step75(x1, ws[n+j*8][lane%4+4], u, v);
                const float scale = dx[m+i*8];
                acc[i][j][0] = fmaf(dw[col+j*8] * scale, float(u), acc[i][j][0]);
                acc[i][j][1] = fmaf(dw[col+j*8+1] * scale, float(v), acc[i][j][1]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = m0 + m + i*8;
        if (t >= tokens) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = n0 + col + j*8;
            if (r < rows) out[size_t(t)*ldo+r] = acc[i][j][0];
            if (r+1 < rows) out[size_t(t)*ldo+r+1] = acc[i][j][1];
        }
    }
}

// Q/K/V share the region beyond the C*N live halfs of xh (capacity C*D).
// Native weights may use wh between these projections, never this region.
inline PfQ8X pf_qkv75(__half* xh, int C, bool prepare, cudaStream_t s) {
    static_assert(2*N + N + N/8 <= 2*D);
    const size_t n = size_t(C)*N;
    if (prepare) return pf_quant75(xh+n, xh, int(n/32), s);
    return {reinterpret_cast<int8_t*>(xh+n), reinterpret_cast<float*>(xh+n+n/2)};
}
#endif

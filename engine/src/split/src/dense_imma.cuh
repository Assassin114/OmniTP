// Included by kernels.cu after dense.cuh.
#if !FNX_HIP && FNX_ARCH >= 75
namespace {

// Limit the number of K warps for a 16 x 16 output tile to leave room for
// more CTAs. An eight-warp block gives the smaller tiles more K parallelism.
template <bool WIDE, bool DOUBLE_ROWS> constexpr int q8s_imma_warps = WIDE && DOUBLE_ROWS ? 4 : 8;


__device__ __forceinline__ void q8s_mma(int a, int b, int& c0, int& c1) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}

template <bool SPLIT>
__device__ __forceinline__ void q8s_imma_a(const block_q8_1* y, const int8_t* tq, const float* td, int cols, int token, int b,
                                          int word, int& a0, int& a1, float& scale) {
    const size_t qb = (size_t) token * (cols / 32) + b;
    if constexpr (SPLIT) {
        const int* q = reinterpret_cast<const int*>(tq + qb * 32);
        a0 = q[word];
        a1 = q[word + 4];
        scale = td[qb];
    } else {
        const int* q = reinterpret_cast<const int*>(y[qb].qs);
        a0 = q[word];
        a1 = q[word + 4];
        scale = __low2float(y[qb].ds);
    }
}

// A K tile is loaded using aligned 16-byte transactions. XOR the column of each
// 16-byte vector with the row so ldmatrix sees each row in different shared banks.
__device__ __forceinline__ int q8s_imma_slot(int row, int vec, int vectors) {
    return row * vectors + (vec ^ (row & 7));
}

template <bool DOUBLE_ROWS>
__device__ __forceinline__ void q8s_imma_weights(const int4* sh, int lane, int vec, int vectors, int& w0, int& w1, int& w2, int& w3) {
    const int row = (lane & 7) + (DOUBLE_ROWS ? (lane >> 4) * 8 : 0);
    const unsigned addr = (unsigned) __cvta_generic_to_shared(sh + q8s_imma_slot(row, vec + ((lane >> 3) & 1), vectors));
    if constexpr (DOUBLE_ROWS) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3) : "r"(addr) : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(w0), "=r"(w1) : "r"(addr) : "memory");
    }
}

struct Q8ImmaRow {
    const int8_t* q;
    const uint16_t* d;
    float* out;
    int stride;
};

template <bool SEG>
__device__ __forceinline__ Q8ImmaRow q8s_imma_row(const Q8Segs& g, int row, int cols) {
    const int s = SEG ? q8s_seg(g, row) : 0;
    const int r = row - q8s_pick(s, 0, g.end[0], g.end[1]);
    return {q8s_pick(s, g.q[0], g.q[1], g.q[2]) + (size_t) r * cols,
            q8s_pick(s, g.d[0], g.d[1], g.d[2]) + (size_t) r * (cols / 32),
            q8s_pick(s, g.out[0], g.out[1], g.out[2]) + r,
            q8s_pick(s, g.stride[0], g.stride[1], g.stride[2])};
}

__device__ __forceinline__ void q8s_imma_acc(int w0, int w1, int a0, int a1, float dw, float2 da, float4& acc) {
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    q8s_mma(w0, a0, c0, c1);
    q8s_mma(w1, a1, c2, c3);
    acc.x = fmaf(dw * da.x, (float) c0, acc.x);
    acc.y = fmaf(dw * da.y, (float) c1, acc.y);
    acc.z = fmaf(dw * da.x, (float) c2, acc.z);
    acc.w = fmaf(dw * da.y, (float) c3, acc.w);
}

__device__ __forceinline__ float4 q8s_imma_sum(float4 a, float4 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}

template <int Count>
__device__ __forceinline__ float4 q8s_imma_lane_sum(const float4 (&acc)[Count]) {
    if constexpr (Count == 4)
        return q8s_imma_sum(q8s_imma_sum(acc[0], acc[2]), q8s_imma_sum(acc[1], acc[3]));
    else
        return q8s_imma_sum(acc[0], acc[1]);
}

#if FNX_KPART == 0
// Eight K warps, 8 rows x 8 or 16 tokens. Each warp keeps the same two
// 32-element blocks (and the two halves of each) as the Q8S XOR tree.
template<int B, bool EXACT, int PANELS>
__global__ void k_dense_imma75(Dense75 m, int rows, const block_q8_1* y, float* out, int stride, int T) {
    const int lane = threadIdx.x%32, warp = threadIdx.x/32;
    const int group = lane/4, word = lane%4;
    const int base = blockIdx.x*8;
    __shared__ int4 sh[8*32];
    __shared__ float scales[8][33];
    __shared__ float4 partial[PANELS][8][32];
    float4 acc[PANELS][2]{};
    for (int k=0; k<m.cols/16; k+=32) {
        if (k+lane<m.cols/16) {
            float dw;
            const int4 v = unpack75<B,EXACT>(m,min(base+warp,rows-1),k+lane,dw);
            sh[q8s_imma_slot(warp,lane,32)] = v;
            scales[warp][lane] = dw;
        }
        __syncthreads();
#pragma unroll
        for (int i=0; i<2; ++i) {
            const int h = (warp+i*8)*2;
            if (k+h>=m.cols/16) break;
            int w0,w1,w2,w3;
            q8s_imma_weights<false>(sh,lane,h,32,w0,w1,w2,w3);
            const float lo = scales[group][h], hi = scales[group][h+1];
#pragma unroll
            for (int panel=0; panel<PANELS; ++panel) {
                int a0,a1;
                float da;
                const int tok = min(panel*8+group,T-1);
                q8s_imma_a<false>(y,nullptr,nullptr,m.cols,tok,(k+h)/2,word,a0,a1,da);
                const float d0 = __shfl_sync(0xffffffffu,da,word*8);
                const float d1 = __shfl_sync(0xffffffffu,da,word*8+4);
                int x=0, z=0, u=0, v=0;
                q8s_mma(w0,a0,x,z);
                q8s_mma(w1,a1,u,v);
                auto& a = acc[panel][i];
                a.x = fmaf(lo*d0,float(x),a.x);
                a.y = fmaf(lo*d1,float(z),a.y);
                a.z = fmaf(hi*d0,float(u),a.z);
                a.w = fmaf(hi*d1,float(v),a.w);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int p=0; p<PANELS; ++p) partial[p][warp][lane] = q8s_imma_lane_sum(acc[p]);
    __syncthreads();
    if (warp>=PANELS || base+group>=rows) return;
    auto pair = [&](int w) { return q8s_imma_sum(partial[warp][w][lane],partial[warp][w+4][lane]); };
    const auto sum = q8s_imma_sum(q8s_imma_sum(pair(0),pair(2)),q8s_imma_sum(pair(1),pair(3)));
    const int t = warp*8+word*2;
    if (t<T) out[t*stride+base+group] = sum.x+sum.z;
    if (t+1<T) out[(t+1)*stride+base+group] = sum.y+sum.w;
}
#else
struct Q8ImmaF32 {
    const float* w = nullptr;
    const float* x = nullptr;
    float* out = nullptr;
    int rows = 0;
};

template <bool SPLIT, bool SEG, bool WIDE, bool DOUBLE_ROWS, bool F32>
__global__ void __launch_bounds__(32 * q8s_imma_warps<WIDE, DOUBLE_ROWS>)
k_q8s_imma(const Q8Segs g, int rows, int cols, const block_q8_1* y, const int8_t* tq, const float* td, int T,
           Q8ImmaF32 f32) {
    constexpr int WARPS = q8s_imma_warps<WIDE, DOUBLE_ROWS>, M = DOUBLE_ROWS ? 16 : 8, B = 16, V = B * 2, LOAD_ROWS = WARPS * 32 / V;
    int tile = blockIdx.x;
    if constexpr (F32) {
        if (tile < f32.rows) {
            gemv4_block<MAXT, true>(f32.w, f32.x, f32.out, f32.rows, tile, T);
            return;
        }
        tile -= f32.rows;
    }
    constexpr int PANELS = (WIDE ? 2 : 1) * (DOUBLE_ROWS ? 2 : 1);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int group = lane >> 2, word = lane & 3;
    const int base = tile * M, row = base + group, nb = cols / 32;
    const Q8ImmaRow r0 = q8s_imma_row<SEG>(g, min(row, rows - 1), cols);
    const Q8ImmaRow r1 = DOUBLE_ROWS ? q8s_imma_row<SEG>(g, min(row + 8, rows - 1), cols) : r0;
    const int load_vec = threadIdx.x % V, load_row = threadIdx.x / V;
    const int tok = min(group, T - 1), tok_hi = min(group + 8, T - 1);
    // The legacy kernel gives each of its 32 lanes 16 columns per 512-column
    // step. Preserve its two FP32 accumulators per 32-column quant block.
    // Each register index below belongs to a fully unrolled K block.
    constexpr int VALUES = B / WARPS;
    [[maybe_unused]] float4 acc0[VALUES]{}, acc1[VALUES]{}, acc2[VALUES]{}, acc3[VALUES]{};
    __shared__ int4 sh[M * V];
    for (int kb = 0; kb < nb; kb += B) {
        const int offset = kb * 32;
        if (kb + load_vec / 2 < nb) {
#pragma unroll
            for (int i = 0; i < M; i += LOAD_ROWS) {
                const int r = load_row + i;
                const auto q = q8s_imma_row<SEG>(g, min(base + r, rows - 1), cols).q + offset + 16 * load_vec;
                sh[q8s_imma_slot(r, load_vec, V)] = __ldg(reinterpret_cast<const int4*>(q));
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < B / WARPS; ++i) {
            const int block = warp + i * WARPS, b = kb + block;
            if (b >= nb) break;
            int w0, w1, w2, w3;
            q8s_imma_weights<DOUBLE_ROWS>(sh, lane, block * 2, V, w0, w1, w2, w3);
            const float dw = f16(__ldg(r0.d + b));
            [[maybe_unused]] const float dw_hi = DOUBLE_ROWS ? f16(__ldg(r1.d + b)) : 0.f;
            int a0, a1;
            float da;
            q8s_imma_a<SPLIT>(y, tq, td, cols, tok, b, word, a0, a1, da);
            float2 ds{__shfl_sync(0xffffffffu, da, word * 8), __shfl_sync(0xffffffffu, da, word * 8 + 4)};
            q8s_imma_acc(w0, w1, a0, a1, dw, ds, acc0[i]);
            if constexpr (DOUBLE_ROWS) q8s_imma_acc(w2, w3, a0, a1, dw_hi, ds, acc1[i]);
            if constexpr (WIDE) {
                q8s_imma_a<SPLIT>(y, tq, td, cols, tok_hi, b, word, a0, a1, da);
                ds = {__shfl_sync(0xffffffffu, da, word * 8), __shfl_sync(0xffffffffu, da, word * 8 + 4)};
                q8s_imma_acc(w0, w1, a0, a1, dw, ds, acc2[i]);
                if constexpr (DOUBLE_ROWS) q8s_imma_acc(w2, w3, a0, a1, dw_hi, ds, acc3[i]);
            }
        }
        __syncthreads();
    }

    __shared__ float4 partial[WARPS][PANELS][32];
    partial[warp][0][lane] = q8s_imma_lane_sum(acc0);
    if constexpr (DOUBLE_ROWS) partial[warp][1][lane] = q8s_imma_lane_sum(acc1);
    if constexpr (WIDE) partial[warp][DOUBLE_ROWS ? 2 : 1][lane] = q8s_imma_lane_sum(acc2);
    if constexpr (WIDE && DOUBLE_ROWS) partial[warp][3][lane] = q8s_imma_lane_sum(acc3);
    __syncthreads();
    if (warp >= PANELS) return;

    const bool upper_row = DOUBLE_ROWS && (warp & 1);
    if (row + (upper_row ? 8 : 0) >= rows) return;
    // Finish the legacy XOR tree at strides 16, 8, 4, 2, 1. The groups
    // with the same physical K warp have already been reduced above.
    const auto v = [&](int k) {
        const float4 first = partial[k][warp][lane];
        if constexpr (WARPS == 8) return q8s_imma_sum(first, partial[k + 4][warp][lane]);
        else return first;
    };
    const float4 sum = q8s_imma_sum(q8s_imma_sum(v(0), v(2)), q8s_imma_sum(v(1), v(3)));
    float* out = upper_row ? r1.out : r0.out;
    const int stride = upper_row ? r1.stride : r0.stride;
    const int t = (DOUBLE_ROWS ? warp / 2 : warp) * 8 + word * 2;
    if (t < T) out[(size_t) t * stride] = sum.x + sum.z;
    if (t + 1 < T) out[(size_t) (t + 1) * stride] = sum.y + sum.w;
}
bool q8s_use_imma(int rows, int cols, int T) {
    // Q8_0 scales cover full 32-element blocks. Preserve the legacy path for its 16-column granularity.
    return q8s_imma_policy(rows, cols, T, FNX_ARCH == 75 && env_int("FNX_Q8S_IMMA_TABLE", 1) != 0)
        && env_int("FNX_Q8S_IMMA", 1) != 0;
}

template <bool SPLIT, bool SEG, bool DOUBLE_ROWS, bool F32>
void q8s_imma_launch(const Q8Segs& g, int rows, int cols, const block_q8_1* y, const int8_t* tq, const float* td, int T,
                     cudaStream_t s, const Q8ImmaF32& f32) {
    constexpr int M = DOUBLE_ROWS ? 16 : 8;
    const int grid = f32.rows + (rows + M - 1) / M;
    if (T > 8) {
        constexpr int threads = 32 * q8s_imma_warps<true, DOUBLE_ROWS>;
        k_q8s_imma<SPLIT, SEG, true, DOUBLE_ROWS, F32><<<grid, threads, 0, s>>>(g, rows, cols, y, tq, td, T, f32);
    } else {
        constexpr int threads = 32 * q8s_imma_warps<false, DOUBLE_ROWS>;
        k_q8s_imma<SPLIT, SEG, false, DOUBLE_ROWS, F32><<<grid, threads, 0, s>>>(g, rows, cols, y, tq, td, T, f32);
    }
}

template <bool SEG, bool F32 = false>
void q8s_imma_run(const Q8Segs& g, int rows, int cols, const block_q8_1* y, int T, cudaStream_t s, const Q8ImmaF32& f32 = {}) {
    if (rows == 0 && f32.rows == 0) return;
    int8_t* tq;
    float* td;
    twin_of(y, cols, tq, td);
    if (rows >= 2048) {
        if (tq) q8s_imma_launch<true, SEG, true, F32>(g, rows, cols, y, tq, td, T, s, f32);
        else q8s_imma_launch<false, SEG, true, F32>(g, rows, cols, y, nullptr, nullptr, T, s, f32);
    } else {
        if (tq) q8s_imma_launch<true, SEG, false, F32>(g, rows, cols, y, tq, td, T, s, f32);
        else q8s_imma_launch<false, SEG, false, F32>(g, rows, cols, y, nullptr, nullptr, T, s, f32);
    }
    ck_launch("q8s_imma");
}

#endif  // FNX_KPART
}  // namespace
#endif

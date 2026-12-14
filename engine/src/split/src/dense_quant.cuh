// Included inside fnx in the dense kernel translation unit.
#if !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75 && !FNX_HIP
// Do not let a loader opt into the private layout before both launch sites
// in kernels.cu part 0 have been wired.
bool dense_compact_wired() {
#if FNX_DENSE_COMPACT_DISPATCH
    return true;
#else
    return false;
#endif
}

struct Dense75 {
    const uint8_t* rows;
    const uint8_t* tables;
    size_t pitch;
    int cols;
};

template<int B>
__device__ __forceinline__ int lookup75(uint4 table, unsigned selector) {
    unsigned lo = __byte_perm(table.x,table.y,selector);
    if constexpr (B < 4) return int(lo);
    unsigned hi = __byte_perm(table.z,table.w,selector);
    return int(__byte_perm(lo,hi,0x3210 | ((selector & 0x8888) >> 1)));
}

// One lane owns 16 adjacent K values. The three planes are aligned to
// 16 bytes even though the source GGUF strides (110/136) are not.
template<int B, bool EXACT>
__device__ __forceinline__ int4 unpack75(Dense75 m, int r, int h, float& scale) {
    const uint8_t* row = m.rows + r*m.pitch;
    const uint8_t* d = row + m.cols*B/8;
    const int g = B == 3 ? h : h/2;
    uint4 table{};
    if constexpr (EXACT) {
        scale = f16(__ldg(reinterpret_cast<const uint16_t*>(d)+h/2));
        int id = __ldg(reinterpret_cast<const uint16_t*>(d+m.cols/16)+g);
        if constexpr (B == 4) table = __ldg(reinterpret_cast<const uint4*>(m.tables)+id);
        if constexpr (B == 3) {
            uint2 t = __ldg(reinterpret_cast<const uint2*>(m.tables)+id);
            table.x = t.x;
            table.y = t.y;
        }
        if constexpr (B == 2) table.x = __ldg(reinterpret_cast<const unsigned*>(m.tables)+id);
    } else {
        const int sc = __ldg(reinterpret_cast<const int8_t*>(d+m.cols/128)+g);
        scale = f16(__ldg(reinterpret_cast<const uint16_t*>(d)+h/16))*sc;
        // Signed palettes include the zero-point correction before the dot.
        if constexpr (B == 3) table = make_uint4(0xfffefdfc,0x03020100,0,0);
        else {
            const auto* v = reinterpret_cast<const unsigned*>(kvalues_iq4nl);
            table = make_uint4(v[0],v[1],v[2],v[3]);
        }
    }
    constexpr int per = B == 4 ? 2 : 4;
    const uint4 a = __ldg(reinterpret_cast<const uint4*>(row)+h/per);
    uint4 b{};
    if constexpr (B == 3) b = __ldg(reinterpret_cast<const uint4*>(row+m.cols/4)+h/8);
    auto indices = [&](unsigned low, unsigned high) {
        unsigned v = (low >> ((h%per)*(8/per))) & (B == 4 ? 0x0f0f0f0fu : 0x03030303u);
        if constexpr (B == 3) v |= ((high >> (h%8)) & 0x01010101u) << 2;
        return v;
    };
    const unsigned x = indices(a.x,b.x) | (indices(a.y,b.y)<<4);
    const unsigned y = indices(a.z,b.z) | (indices(a.w,b.w)<<4);
    return make_int4(lookup75<B>(table,x),lookup75<B>(table,x>>16),
                     lookup75<B>(table,y),lookup75<B>(table,y>>16));
}

template<int B, bool EXACT, int T>
__global__ void k_dense_dp75(Dense75 m, int rows, const block_q8_1* y, float* out, int stride) {
    int lane = threadIdx.x%32, r = blockIdx.x*4+threadIdx.x/32;
    if (r >= rows) return;
    float acc[T]{};
    for (int h=lane; h<m.cols/16; h+=32) {
        float dw;
        const int4 v = unpack75<B,EXACT>(m,r,h,dw);
#pragma unroll
        for (int t=0; t<T; ++t) {
            const auto& a = y[t*(m.cols/32)+h/2];
            const auto* p = reinterpret_cast<const int*>(a.qs)+(h%2)*4;
            int s = __dp4a(v.x,p[0],0);
            s = __dp4a(v.y,p[1],s);
            s = __dp4a(v.z,p[2],s);
            s = __dp4a(v.w,p[3],s);
            acc[t] = fmaf(dw*__low2float(a.ds),float(s),acc[t]);
        }
    }
#pragma unroll
    for (int t=0; t<T; ++t) {
        float v = acc[t];
#pragma unroll
        for (int o=16; o; o>>=1) v += __shfl_xor_sync(0xffffffffu,v,o);
        if (!lane) out[t*stride+r] = v;
    }
}

template<int B, bool EXACT>
__global__ void k_dense_f1675(Dense75 m, int first, int rows, __half* dst) {
    int i = blockIdx.x*blockDim.x+threadIdx.x, n = m.cols/16;
    if (i>=rows*n) return;
    float dw;
    const int4 v = unpack75<B,EXACT>(m,first+i/n,i%n,dw);
    auto store = [&](int offset, int q) {
#pragma unroll
        for (int j=0; j<4; ++j) dst[i*16+offset+j] = __float2half(dw*int8_t(q>>(8*j)));
    };
    store(0,v.x); store(4,v.y); store(8,v.z); store(12,v.w);
}

#include "dense_imma.cuh"

template<int B, bool EXACT>
static void launch75(const DW& w, const void* input, float* out, int stride, int T, cudaStream_t st,
                     int first, int rows, __half* dst) {
    Dense75 m{static_cast<const uint8_t*>(w.p),reinterpret_cast<const uint8_t*>(w.s.d),w.row_bytes,w.n_in};
    const auto* y = static_cast<const block_q8_1*>(input);
    const int grid = (rows+3)/4;
    if (dst) k_dense_f1675<B,EXACT><<<(rows*(m.cols/16)+255)/256,256,0,st>>>(m,first,rows,dst);
    else if (T == 1) k_dense_dp75<B,EXACT,1><<<grid,128,0,st>>>(m,rows,y,out,stride);
    else if (T == 2) k_dense_dp75<B,EXACT,2><<<grid,128,0,st>>>(m,rows,y,out,stride);
    else if (T == 3) k_dense_dp75<B,EXACT,3><<<grid,128,0,st>>>(m,rows,y,out,stride);
    else if (T<=8) k_dense_imma75<B,EXACT,1><<<(rows+7)/8,256,0,st>>>(m,rows,y,out,stride,T);
    else k_dense_imma75<B,EXACT,2><<<(rows+7)/8,256,0,st>>>(m,rows,y,out,stride,T);
    ck_launch("compact dense SM75");
}

static auto dense_launch75(const DW& w) {
    const bool exact = w.p != w.s.d;
    if (w.type == T_Q3_K) return exact ? launch75<3,true> : launch75<3,false>;
    if (w.type == T_IQ4_XS) return exact ? launch75<4,true> : launch75<4,false>;
    if (w.type == T_Q2_0 && exact) return &launch75<2,true>;
    throw std::runtime_error("unexpected packed dense type");
}
static bool dense_packed75(const DW& w) { return w.p && !w.s.q && w.s.d; }
static void dense_gemv75(const DW& w, const void* y, float* out, int stride, int T, void* st) {
    if (T<1 || T>16) throw std::runtime_error("invalid compact dense window");
    dense_launch75(w)(w,y,out,stride,T,(cudaStream_t)st,0,w.n_out,nullptr);
}
static void dense_f1675(const DW& w, int first, int rows, void* dst, void* st) {
    dense_launch75(w)(w,nullptr,nullptr,0,0,(cudaStream_t)st,first,rows,static_cast<__half*>(dst));
}
#else
static constexpr bool dense_packed75(const DW&) { return false; }
static void dense_gemv75(const DW&, const void*, float*, int, int, void*) {}
static void dense_f1675(const DW&, int, int, void*, void*) {}
#endif

template<GgmlType Q> constexpr int dense_block =
    Q == T_Q4_0 || Q == T_IQ4_NL ? 32 : Q == T_Q2_0 ? 64 : 256;

template<GgmlType Q> constexpr int dense_bytes =
    Q == T_Q3_K || Q == T_IQ3_S ? 110 : Q == T_Q4_K ? 144 : Q == T_Q5_K ? 176 :
    Q == T_Q6_K ? 210 : Q == T_IQ4_XS ? 136 : 18;

__device__ __forceinline__ float dense_half(const uint8_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

template<GgmlType Q>
__device__ __forceinline__ float dense_value(const uint8_t* p, int i) {
    if constexpr (Q == T_Q3_K) return q3_k_scale(p,i) * q3_k_code(p,i);
    if constexpr (Q == T_Q2_0) return dense_half(p) * (int((p[2+i/4] >> (2*(i%4))) & 3)-1);
    if constexpr (Q == T_Q4_0 || Q == T_IQ4_NL) {
        int v = (p[2+i%16] >> (4*(i/16))) & 15;
        return dense_half(p) * (Q == T_Q4_0 ? v-8 : kvalues_iq4nl[v]);
    }
    if constexpr (Q == T_IQ4_XS) {
        int g = i/32;
        int hi = *reinterpret_cast<const uint16_t*>(p+2);
        int sc = ((p[4+g/2] >> (4*(g%2))) & 15) + 16*((hi >> (2*g)) & 3)-32;
        int v = (p[8+g*16+i%16] >> (4*((i/16)%2))) & 15;
        return dense_half(p)*sc*kvalues_iq4nl[v];
    }
    if constexpr (Q == T_IQ3_S) {
        int g = i/4;
        int idx = p[2+g] + 256*((p[66+g/8] >> (g%8)) & 1);
        int v = (iq3s_grid[idx] >> (8*(i%4))) & 255;
        int sc = (p[106+g/16] >> (4*((g/8)%2))) & 15;
        return dense_half(p)*(1+2*sc)*((p[74+i/8] & (1<<(i%8))) ? -v : v);
    }
    if constexpr (Q == T_Q6_K) {
        int h = i/128, g = (i/32)%4;
        int lo = (p[h*64+(g%2)*32+i%32] >> (4*(g/2))) & 15;
        int hi = (p[128+h*32+i%32] >> (2*g)) & 3;
        return dense_half(p+208)*int(reinterpret_cast<const int8_t*>(p)[192+i/16])*(lo+16*hi-32);
    }
    if constexpr (Q == T_Q4_K || Q == T_Q5_K) {
        int g = i/32;
        const auto* sc = p+4;
        int d = g<4 ? sc[g]&63 : (sc[g+4]&15) | ((sc[g-4]>>6)<<4);
        int m = g<4 ? sc[g+4]&63 : (sc[g+4]>>4) | ((sc[g]>>6)<<4);
        int v = (p[(Q==T_Q4_K ? 16 : 48)+(g/2)*32+i%32] >> (4*(g%2))) & 15;
        if constexpr (Q == T_Q5_K) v += 16*((p[16+i%32] >> g)&1);
        return __fsub_rn(dense_half(p)*d*v,dense_half(p+2)*m);
    }
}

template<GgmlType Q, int TC>
__global__ void k_dense_quant(const uint8_t* w, int rows, int cols, const block_q8_1* y,
                              float* out, int stride, int tokens) {
    int r = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    if (r >= rows) return;
    int t0 = blockIdx.y*TC;
    float acc[TC] = {};
    const auto* row = w + size_t(r)*(cols/dense_block<Q>)*dense_bytes<Q>;
    constexpr int elements = Q == T_Q3_K ? 4 : 1;
    for (int c = lane * elements; c < cols; c += 32 * elements) {
        const auto* block = row + c / dense_block<Q> * dense_bytes<Q>;
        const int offset = c % dense_block<Q>;
        float weight;
        unsigned codes = 0;
        if constexpr (Q == T_Q3_K) {
            weight = q3_k_scale(block, offset);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                codes |= unsigned(uint8_t(q3_k_code(block, offset+i))) << (8*i);
        } else weight = dense_value<Q>(block, offset);
#pragma unroll
        for (int k = 0; k < TC; ++k) {
            if (TC == 1 || t0+k < tokens) {
                const auto& a = y[(t0+k)*(cols/32)+c/32];
                if constexpr (Q == T_Q3_K) acc[k] += vec_dot_q3_K_q8_1(codes, weight, a, c%32);
                else acc[k] += weight * (__half2float(__low2half(a.ds))*a.qs[lane]);
            }
        }
    }
#pragma unroll
    for (int k=0; k<TC; ++k) {
        float v = wsum(acc[k]);
        if (!lane && t0+k<tokens) out[size_t(t0+k)*stride+r] = v;
    }
}

template<GgmlType Q>
__global__ void k_dw_f16(const uint8_t* w, size_t n, __half* dst) {
    size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<n) dst[i] = __float2half(dense_value<Q>(w + i/dense_block<Q>*dense_bytes<Q>, i%dense_block<Q>));
}

template<class F>
void dispatch_dense(uint32_t type, F launch) {
#define FNX_DENSE_CASE(q) case q: launch(std::integral_constant<GgmlType,q>{}); break
    switch(type) {
        FNX_DENSE_CASE(T_Q2_0); FNX_DENSE_CASE(T_Q3_K); FNX_DENSE_CASE(T_Q4_K);
        FNX_DENSE_CASE(T_Q5_K); FNX_DENSE_CASE(T_Q6_K); FNX_DENSE_CASE(T_IQ3_S);
        FNX_DENSE_CASE(T_IQ4_XS); FNX_DENSE_CASE(T_Q4_0); FNX_DENSE_CASE(T_IQ4_NL);
        default: throw std::runtime_error("unsupported dense block format");
    }
#undef FNX_DENSE_CASE
}

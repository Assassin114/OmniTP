// Included inside fnx in the dense kernel translation unit.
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

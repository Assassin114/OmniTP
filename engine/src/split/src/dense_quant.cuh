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
    int bits;
};

static Dense75 dense_view75(const DW& w) {
    const int bits = w.s.q ? 8 : w.type==T_Q2_0 ? 2 : w.type==T_Q3_K ? 3 :
                     w.type==T_Q5_K ? 5 : w.type==T_Q6_K ? 6 : 4;
    return {w.s.q ? reinterpret_cast<const uint8_t*>(w.s.q) : static_cast<const uint8_t*>(w.p),
            reinterpret_cast<const uint8_t*>(w.s.d),w.row_bytes,w.n_in,bits};
}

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
    const int g = B == 3 || B == 6 ? h : h/2;
    uint4 table{}, bank1{}, bank2{}, bank3{};
    if constexpr (EXACT) {
        scale = f16(__ldg(reinterpret_cast<const uint16_t*>(d)+h/2));
        int id = __ldg(reinterpret_cast<const uint16_t*>(d+m.cols/16)+g);
        if constexpr (B >= 4) {
            const auto* lut = reinterpret_cast<const uint4*>(m.tables) + id*(1<<(B-4));
            table = __ldg(lut);
            if constexpr (B >= 5) bank1 = __ldg(lut+1);
            if constexpr (B == 6) {
                bank2 = __ldg(lut+2);
                bank3 = __ldg(lut+3);
            }
        }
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
    constexpr int per = B >= 4 ? 2 : 4;
    const uint4 a = __ldg(reinterpret_cast<const uint4*>(row)+h/per);
    uint4 b{};
    if constexpr (B == 3) b = __ldg(reinterpret_cast<const uint4*>(row+m.cols/4)+h/8);
    if constexpr (B >= 5) {
        constexpr int groups = B==5 ? 8 : 4;
        b = __ldg(reinterpret_cast<const uint4*>(row+m.cols/2)+h/groups);
    }
    auto indices = [&](unsigned low, unsigned high) {
        unsigned v = (low >> ((h%per)*(8/per))) & (B >= 4 ? 0x0f0f0f0fu : 0x03030303u);
        if constexpr (B == 3) v |= ((high >> (h%8)) & 0x01010101u) << 2;
        return v;
    };
    const unsigned x = indices(a.x,b.x) | (indices(a.y,b.y)<<4);
    const unsigned y = indices(a.z,b.z) | (indices(a.w,b.w)<<4);
    if constexpr (B >= 5) {
        // Each bit above the low nibble selects one of 2/4 register banks.
        // Expand the selector bits to byte masks without cross-byte carries.
        auto select = [&](unsigned code, unsigned flags) {
            auto mask = [&](int bit) {
                const unsigned shift = (h%(B==5 ? 8 : 4))*(B-4)+bit;
                return ((flags>>shift)&0x01010101u)*255u;
            };
            const unsigned l = mask(0);
            unsigned v = (lookup75<4>(table,code)&~l) | (lookup75<4>(bank1,code)&l);
            if constexpr (B==6) {
                const unsigned hi = (lookup75<4>(bank2,code)&~l) | (lookup75<4>(bank3,code)&l);
                v = (v & ~mask(1)) | (hi & mask(1));
            }
            return int(v);
        };
        // Plane order is even/odd; undo the interleave for each group of four.
        return make_int4(select(x,__byte_perm(b.x,b.y,0x5140)),select(x>>16,__byte_perm(b.x,b.y,0x7362)),
                         select(y,__byte_perm(b.z,b.w,0x5140)),select(y>>16,__byte_perm(b.z,b.w,0x7362)));
    }
    return make_int4(lookup75<B>(table,x),lookup75<B>(table,x>>16),
                     lookup75<B>(table,y),lookup75<B>(table,y>>16));
}

// A fused grid owns complete tiles from one segment at a time. Padding at
// segment boundaries never becomes output, even for partial final warps.
struct DenseSegment75 {
    Dense75 m;
    float* out;
    int stride, rows;
};
struct DenseGrid75 {
    DenseSegment75 seg[3];
    int end[3];
    const float *ab, *x;
    float* aux;
    int aux_rows;

    __device__ __forceinline__ DenseSegment75 segment(int& tile) const {
        if (tile<end[0]) return seg[0];
        if (tile<end[1]) { tile-=end[0]; return seg[1]; }
        tile-=end[1];
        return seg[2];
    }
};

template<int B, bool EXACT>
__device__ __forceinline__ int4 dense_load75(Dense75 m, int r, int h, float& dw) {
    if constexpr (B!=0) return unpack75<B,EXACT>(m,r,h,dw);
    // Mixed exact/Q8 segments. A split Q8 segment needs no lookup.
    switch (m.bits) {
        case 2: return unpack75<2,true>(m,r,h,dw);
        case 3: return unpack75<3,true>(m,r,h,dw);
        case 4: return unpack75<4,true>(m,r,h,dw);
        case 5: return unpack75<5,true>(m,r,h,dw);
        case 6: return unpack75<6,true>(m,r,h,dw);
        default:
            const size_t i=size_t(r)*(m.cols/16)+h;
            dw=f16(__ldg(reinterpret_cast<const uint16_t*>(m.tables)+i/2));
            return __ldg(reinterpret_cast<const int4*>(m.rows)+i);
    }
}

template<int B, bool EXACT, int T>
__global__ void k_dense_dp75(const DenseGrid75 grid, const block_q8_1* y, int active) {
    int tile = int(blockIdx.x)-grid.aux_rows;
    if (tile<0) {
        gemv4_block<MAXT,true>(grid.ab,grid.x,grid.aux,grid.aux_rows,blockIdx.x,active);
        return;
    }
    const auto seg=grid.segment(tile);
    const Dense75 m=seg.m;
    int lane=threadIdx.x%32, r=tile*4+threadIdx.x/32;
    if (r>=seg.rows) return;
    float acc[T]{};
    for (int h=lane; h<m.cols/16; h+=32) {
        float dw;
        const int4 v = dense_load75<B,EXACT>(m,r,h,dw);
#pragma unroll
        for (int t=0; t<T; ++t) {
            if (T>8 && t>=active) break;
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
        if (!lane && (T<=8 || t<active)) seg.out[t*seg.stride+r] = v;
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

static bool dense_packed75(const DW& w) { return w.p && !w.s.q && w.s.d; }
static bool dense_exact75(const DW& w) { return dense_packed75(w) && w.p!=w.s.d; }

struct DenseOptions75 {
    bool policy, double_rows, split, fuse;
    DenseOptions75() {
        const bool v2=env_flag("FNX_DENSE_Q8_COMPACT_V2");
        policy=env_int("FNX_DENSE_COMPACT_POLICY",v2)!=0;
        double_rows=env_int("FNX_DENSE_COMPACT_DOUBLE_ROWS",v2)!=0;
        split=env_int("FNX_DENSE_COMPACT_SPLIT",v2)!=0;
        fuse=env_int("FNX_DENSE_COMPACT_FUSE",v2)!=0;
    }
};
static const DenseOptions75& dense_options75() {
    static const DenseOptions75 options;
    return options;
}

template<int B, bool EXACT, bool DOUBLE_ROWS, bool SPLIT>
static void dense_tensor75(const DenseGrid75& g, int blocks, const block_q8_1* y, const int8_t* tq,
                           const float* td, int T, cudaStream_t st) {
    if (T<=8) k_dense_imma75<B,EXACT,1,DOUBLE_ROWS,SPLIT><<<blocks,256,0,st>>>(g,y,tq,td,T);
    else k_dense_imma75<B,EXACT,2,DOUBLE_ROWS,SPLIT><<<blocks,256,0,st>>>(g,y,tq,td,T);
}

template<int B, bool EXACT>
static void launch75(DenseGrid75& g, int count, const void* input, int T, cudaStream_t st) {
    if (T<1 || T>16) throw std::runtime_error("invalid compact dense window");
    const auto& opt=dense_options75();
    const auto* y=static_cast<const block_q8_1*>(input);
    const int cols=g.seg[0].m.cols;
    int rows=0;
    for (int i=0; i<count; ++i) rows+=g.seg[i].rows;
    const bool imma=opt.policy ? q8s_imma_policy(rows,cols,T,true) : T>=4;
    const bool twice=opt.double_rows && rows>=2048;
    const int tile=imma ? (twice ? 16 : 8) : 4;
    int blocks=0;
    for (int i=0; i<count; ++i) {
        blocks+=(g.seg[i].rows+tile-1)/tile;
        g.end[i]=blocks;
    }
    blocks+=g.aux_rows;
    if (!imma) {
#define FNX_DP75(t) case t: k_dense_dp75<B,EXACT,t><<<blocks,128,0,st>>>(g,y,T); break
        switch (T) {
            FNX_DP75(1); FNX_DP75(2); FNX_DP75(3); FNX_DP75(4);
            FNX_DP75(5); FNX_DP75(6); FNX_DP75(7); FNX_DP75(8);
            default: k_dense_dp75<B,EXACT,16><<<blocks,128,0,st>>>(g,y,T);
        }
#undef FNX_DP75
    } else {
        int8_t* tq=nullptr;
        float* td=nullptr;
        if (opt.split) twin_of(y,cols,tq,td);
        const bool split=tq && td && !((uintptr_t(tq)|uintptr_t(td))&15);
        if (twice) {
            if (split) dense_tensor75<B,EXACT,true,true>(g,blocks,y,tq,td,T,st);
            else dense_tensor75<B,EXACT,true,false>(g,blocks,y,nullptr,nullptr,T,st);
        } else {
            if (split) dense_tensor75<B,EXACT,false,true>(g,blocks,y,tq,td,T,st);
            else dense_tensor75<B,EXACT,false,false>(g,blocks,y,nullptr,nullptr,T,st);
        }
    }
    ck_launch("compact dense SM75");
}

template<class F>
static void dense_dispatch75(int bits, F f) {
#define FNX_BITS75(b) case b: f(std::integral_constant<int,b>{}); break
    switch (bits) {
        FNX_BITS75(2); FNX_BITS75(3); FNX_BITS75(4); FNX_BITS75(5); FNX_BITS75(6);
        default: throw std::runtime_error("unexpected packed dense type");
    }
#undef FNX_BITS75
}

static void dense_run75(DenseGrid75& g, int count, const void* y, int T, void* stream) {
    const auto st=static_cast<cudaStream_t>(stream);
    const int bits=g.seg[0].m.bits;
    for (int i=1; i<count; ++i)
        if (g.seg[i].m.bits!=bits) return launch75<0,true>(g,count,y,T,st);
    dense_dispatch75(bits,[&](auto b) { launch75<decltype(b)::value,true>(g,count,y,T,st); });
}

static void dense_gemv75(const DW& w, const void* y, float* out, int stride, int T, void* st) {
    DenseGrid75 g{};
    g.seg[0]={dense_view75(w),out,stride,w.n_out};
    if (dense_exact75(w)) return dense_run75(g,1,y,T,st);
    if (w.type==T_Q3_K) launch75<3,false>(g,1,y,T,(cudaStream_t)st);
    else launch75<4,false>(g,1,y,T,(cudaStream_t)st);
}

bool dense_segments75(const DW& q, const DW& k, const DW& v, const void* y,
                      float* oq, float* ok, float* ov, int T, void* st) {
    if (!dense_options75().fuse || q.n_in!=k.n_in || q.n_in!=v.n_in ||
        !(dense_exact75(q) || dense_exact75(k) || dense_exact75(v))) return false;
    DenseGrid75 g{};
    const DW* w[]={&q,&k,&v};
    float* out[]={oq,ok,ov};
    for (int i=0; i<3; ++i) {
        const DW& a=*w[i];
        if (!dense_exact75(a) && !(a.s.q && a.s.d && !(uintptr_t(a.s.q)&15))) return false;
        g.seg[i]={dense_view75(a),out[i],a.n_out,a.n_out};
    }
    dense_run75(g,3,y,T,st);
    return true;
}

bool dense_ab75(const LayerW& layer, const void* y, float* out, const float* x,
                float* aux, int aux_rows, int T, void* st) {
    if (!dense_options75().fuse || aux_rows<=0 || aux_rows>160) return false;
    const bool joined=layer.qkvz.p || layer.qkvz.s.q;
    const DW& a=joined ? layer.qkvz : layer.qkv;
    const DW& b=layer.z;
    const int rows=a.n_out+(joined ? 0 : b.n_out);
    if (a.n_in!=N || !(dense_exact75(a) || (!joined && dense_exact75(b)))) return false;
    auto valid=[](const DW& w) {
        return w.n_in==N && (dense_exact75(w) || (w.s.q && w.s.d && !(uintptr_t(w.s.q)&15)));
    };
    if (!valid(a) || (!joined && !valid(b))) return false;
    DenseGrid75 g{};
    g.seg[0]={dense_view75(a),out,rows,a.n_out};
    if (!joined) g.seg[1]={dense_view75(b),out+a.n_out,rows,b.n_out};
    g.ab=layer.ab; g.x=x; g.aux=aux; g.aux_rows=aux_rows;
    dense_run75(g,joined ? 1 : 2,y,T,st);
    return true;
}

void dense_prefill75(const DW& w, const int8_t* q, const float* d, int tokens, int rows,
                     float* out, int ldo, void* st) {
    const auto m=dense_view75(w);
    dense_dispatch75(m.bits,[&](auto b) {
        k_pf_dense75_imma<decltype(b)::value><<<dim3((rows+63)/64,(tokens+63)/64),128,0,(cudaStream_t)st>>>(
            q,d,m,tokens,rows,m.cols/32,out,ldo);
    });
    ck_launch("compact prefill SM75");
}

static void dense_f1675(const DW& w, int first, int rows, void* dst, void* st) {
    const auto m=dense_view75(w);
    const int blocks=(rows*(m.cols/16)+255)/256;
    auto* out=static_cast<__half*>(dst);
    if (dense_exact75(w)) dense_dispatch75(m.bits,[&](auto b) {
        k_dense_f1675<decltype(b)::value,true><<<blocks,256,0,(cudaStream_t)st>>>(m,first,rows,out);
    });
    else if (w.type==T_Q3_K) k_dense_f1675<3,false><<<blocks,256,0,(cudaStream_t)st>>>(m,first,rows,out);
    else k_dense_f1675<4,false><<<blocks,256,0,(cudaStream_t)st>>>(m,first,rows,out);
    ck_launch("compact f16 SM75");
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

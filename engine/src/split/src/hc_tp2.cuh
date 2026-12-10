// Included in the HC kernel translation unit, alongside the replicated reference.
namespace {
constexpr int H_TP2_BLOCKS = N / (2 * H_UPC);
static_assert(H_TP2_BLOCKS == 2 * H_NS && H_TP2_BLOCKS <= 68);
static_assert(D / H_TP2_BLOCKS == 256 && LR/2 + HC <= 2*H_RPG);

__device__ void hc_exchange_done(unsigned* bar, unsigned* err, unsigned* local, unsigned* remote, unsigned tag) {
    // Every producer orders its own peer stores before the CTA announces completion.
    __threadfence_system();
    grid_sync<true>(bar, err, H_TP2_BLOCKS);
    if (!blockIdx.x && !threadIdx.x) {
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(remote), "r"(tag) : "memory");
        unsigned seen;
        const long long start = clock64();
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(seen) : "l"(local) : "memory");
            if (clock64() - start > 2000000000LL) { atomicOr(err, 4u); break; }
        } while (seen != tag);
    }
    grid_sync<true>(bar, err, H_TP2_BLOCKS);
}

template<int T>
__global__ void __launch_bounds__(H_DT, 1) k_hc_tp2(HcArgs a, HcPeer peer, unsigned call) {
    static_assert(sizeof(HcUp<T>) <= sizeof(float) * T * H_SL && LR % 16 == 0, "the up part's arrays inside xs, aligned");
    __shared__ __align__(16) float xs[T][H_SL];
    __shared__ __align__(16) int8_t xq[T][H_SL];
    __shared__ float xd[T][H_SL / 32];
    __shared__ float red[T][H_DT / 32];
    HcUp<T>& up = *reinterpret_cast<HcUp<T>*>(&xs[0][0]);
    auto& lq = up.lq;
    auto& ld = up.ld;
    auto& rs = up.rs;
    auto& ms = up.ms;
    auto& gs = up.gs;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    constexpr unsigned grid = H_TP2_BLOCKS;
    const int vb = blockIdx.x, s = vb / 2, grp = vb % 2;
    const int col0 = s * H_SL, c = col0 / N, i0 = col0 - c * N;
    // thread t < H_SL takes column t of every row, the rows' loads side by side (a row at a time, each cost a memory
    // latency: T of them on the group-0 blocks, which the others then waited for at the first barrier)
    static_assert(H_SL <= H_DT, "a thread per column");
    {
        float r[T];
        if (t < H_SL) {
            const float wn = a.w_norm[col0 + t];
#pragma unroll
            for (int k = 0; k < T; ++k) r[k] = rprime(a, k, c, i0 + t);
#pragma unroll
            for (int k = 0; k < T; ++k) xs[k][t] = r[k] * wn;
        }
        if (grp == 0) {
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float v = wsum(t < H_SL ? r[k] * r[k] : 0.f);
                if (lane == 0) red[k][warp] = v;
            }
        }
    }
    __syncthreads();
    if (grp == 0 && t < T) {
        float v = 0.f;
        for (int w = 0; w < H_DT / 32; ++w) v += red[t][w];
        a.ssp[(size_t) t * H_NS + s] = v;
    }
    for (int q = warp; q < T * (H_SL / 32); q += H_DT / 32) {
        const int k = q / (H_SL / 32), blk = q % (H_SL / 32);
        q8_block(xs[k][blk * 32 + lane], &xq[k][blk * 32], &xd[k][blk]);
    }
    __syncthreads();
    {
        constexpr int NQ = H_SL / 8 / H_TPRD;
        const int j = t % H_TPRD, row = grp * H_RPG + t / H_TPRD;
        const int nrows = LR/2 + (a.w_inj && peer.card == 0 ? HC : 0);
        const bool live = t / H_TPRD < H_RPG && row < nrows;
        const int rr = live ? row : 0;
        // the thread's weights to registers, then one pass per row t (rolled: unrolled over T the kernel is tens of KB
        // of code, fetched cold at every launch)
        if (rr < LR/2) {
            const uint2* w2 = reinterpret_cast<const uint2*>(a.w_down.q + (size_t) rr * D + col0);
            const uint16_t* wd = a.w_down.d + ((size_t) rr * D + col0) / 32;
            uint2 u[NQ];
            float sc[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                u[q] = __ldg(w2 + q * H_TPRD + j);
                sc[q] = f16(__ldg(wd + (q * H_TPRD + j) / 4));
            }
#pragma unroll 1
            for (int k = 0; k < T; ++k) {
                float acc = 0.f;
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const int ch = q * H_TPRD + j;
                    acc = fmaf(sc[q] * xd[k][ch / 4], (float) dot8i(u[q], *reinterpret_cast<const int2*>(&xq[k][ch * 8])), acc);
                }
                for (int o = 1; o < H_TPRD; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (live && j == 0) a.part[((size_t) s * T + k) * H_ROWS + row] = acc;
            }
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(a.w_inj + (size_t) (rr - LR/2) * D + col0);
            uint4 u[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) u[q] = __ldg(w4 + q * H_TPRD + j);
#pragma unroll 1
            for (int k = 0; k < T; ++k) {
                float acc = 0.f;
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const int ch = q * H_TPRD + j;
                    const uint16_t* hh = reinterpret_cast<const uint16_t*>(&u[q]);
                    const float4 x0 = *reinterpret_cast<const float4*>(&xs[k][ch * 8]);
                    const float4 x1 = *reinterpret_cast<const float4*>(&xs[k][ch * 8 + 4]);
                    acc += bf(hh[0]) * x0.x + bf(hh[1]) * x0.y + bf(hh[2]) * x0.z + bf(hh[3]) * x0.w + bf(hh[4]) * x1.x +
                           bf(hh[5]) * x1.y + bf(hh[6]) * x1.z + bf(hh[7]) * x1.w;
                }
                for (int o = 1; o < H_TPRD; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (live && j == 0) a.part[((size_t) s * T + k) * H_ROWS + row] = acc;
            }
        }
    }

    __threadfence();
    grid_sync<true>(peer.bar, a.err, grid);
    const unsigned slot = call & 1, tag = (*peer.tag << 8) | (call + 1);
    auto* out_q = static_cast<int8_t*>(peer.peer_lo[slot]);
    auto* out_d = reinterpret_cast<float*>(out_q + T*(LR/2));
    auto* out_inj = out_d + T*(LR/64);
    // ---------------- reduce: item (token k, lo block b) per warp, then each token's inject rows
    {
        constexpr int ITEMS = T * (LR / 64) + T;
        for (int it = blockIdx.x * (H_DT / 32) + warp; it < ITEMS; it += grid * (H_DT / 32)) {
            const bool inj_item = it >= T * (LR / 64);
            const int k = inj_item ? it - T * (LR / 64) : it / (LR / 64);
            // every lane runs the same path (q8_block shuffles across the warp); only an inject item's first HC lanes
            // have a row
            const bool active = !inj_item || (a.w_inj && peer.card == 0 && lane < HC);
            const int r = !active ? 0 : inj_item ? LR/2 + lane : (it % (LR / 64)) * 32 + lane;
            float pv[H_NS];
#pragma unroll
            for (int q = 0; q < H_NS; ++q) pv[q] = __ldcg(a.part + ((size_t) q * T + k) * H_ROWS + r);
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H_SPS; ++ss) p += pv[cc * H_SPS + ss];
                sum = fmaf(rs_of(a, k, cc), p, sum);
            }
            if (inj_item) {
                if (active) out_inj[k * HC + lane] = a.inject[k * HC + lane] = sum;
            } else q8_block(silu_(sum / (float) HC), a.loq + k * (LR/2) + (r & ~31), a.lod + k * (LR / 64) + r / 32);
        }
    }

    __syncthreads();
    // Each warp owns its reduction result. Publish it from the same CTA.
    for (int item = blockIdx.x*(H_DT/32) + warp; item < T*(LR/64); item += grid*(H_DT/32)) {
        out_q[item*32 + lane] = a.loq[item*32 + lane];
        if (!lane) out_d[item] = a.lod[item];
    }
    if (a.bo && t < 256) {
        const int col = vb*256 + t;
        for (int k = 0; k < T; ++k)
            a.R[k*D + col] = rprime(a, k, col/N, col%N);
    }
    hc_exchange_done(peer.bar, a.err, peer.local_flag_lo[slot], peer.peer_flag_lo[slot], tag);
    const auto* in_q = static_cast<const int8_t*>(peer.local_lo[slot]);
    const auto* in_d = reinterpret_cast<const float*>(in_q + T*(LR/2));
    if (!vb && peer.card && a.w_inj && t < T*HC) a.inject[t] = __ldcg(in_d + T*(LR/64) + t);
    if (t < T*HC) rs[t/HC][t%HC] = rs_of(a, t/HC, t%HC);
    for (int e=t; e<T*LR/4; e+=H_DT) {
        const int i=e%(LR/4), k=e/(LR/4), offset=k*(LR/8)+i%(LR/8);
        reinterpret_cast<int*>(lq)[e] = __ldcg(reinterpret_cast<const int*>(i/(LR/8)==peer.card ? a.loq : in_q)+offset);
    }
    for (int e=t; e<T*H_UB; e+=H_DT) {
        const int i=e%H_UB, k=e/H_UB, offset=k*(H_UB/2)+i%(H_UB/2);
        ld[k][i] = __ldcg((i/(H_UB/2)==peer.card ? a.lod : in_d)+offset);
    }
    __syncthreads();
    const int uj = t % H_TPRU, udd = t / H_TPRU;
    const bool ulive = t < H_UPC * H_TPRU && uj < H_UB;
    static_assert(H_UPC * H_TPRU < H_DT, "the block's last thread has no up lane (it runs the grid barrier)");
    uint4 wq[HC][2] = {};
    uint16_t wsh[HC] = {};
    const auto load_up = [&](int vb) {
        if (ulive)
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const size_t urow = (size_t) cc * (peer.wide_min_t ? N : N/2) + vb * H_UPC + udd;
                const uint4* wp = reinterpret_cast<const uint4*>(a.w_up.q + urow * LR + uj * 32);
                wq[cc][0] = __ldg(wp);
                wq[cc][1] = __ldg(wp + 1);
                wsh[cc] = __ldg(a.w_up.d + urow * (LR / 32) + uj);
            }
    };
    load_up(vb);
    float wsc[HC];
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) wsc[cc] = ulive ? f16(wsh[cc]) : 0.f;
    // one pass per row k, rolled (see the down part): the lane's block of lo against its block of each stream's row
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        const int4* xp = reinterpret_cast<const int4*>(&lq[k][(ulive ? uj : 0) * 32]);
        const int4 x0 = xp[0], x1 = xp[1];
        const float dl = ld[k][ulive ? uj : 0];
        float acc[HC];
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            const uint4 w0 = wq[cc][0], w1 = wq[cc][1];
            int sacc = __dp4a((int) w0.x, x0.x, 0);
            sacc = __dp4a((int) w0.y, x0.y, sacc);
            sacc = __dp4a((int) w0.z, x0.z, sacc);
            sacc = __dp4a((int) w0.w, x0.w, sacc);
            sacc = __dp4a((int) w1.x, x1.x, sacc);
            sacc = __dp4a((int) w1.y, x1.y, sacc);
            sacc = __dp4a((int) w1.z, x1.z, sacc);
            sacc = __dp4a((int) w1.w, x1.w, sacc);
            acc[cc] = wsc[cc] * dl * (float) sacc;
        }
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
#pragma unroll
            for (int o = 1; o < H_TPRU; o <<= 1) acc[cc] += __shfl_xor_sync(0xffffffffu, acc[cc], o);
            if (t < H_UPC * H_TPRU && uj == 0) gs[k][cc][udd] = acc[cc];   // the sigmoid below, once per element on
        }                                                                      // every lane (here a warp issued it for 2)
    }
    __syncthreads();
    // item (k, c, col): this block's 32 columns of stream c, row k, coalesced along the columns
    const int b = vb + peer.card * H_TP2_BLOCKS;
    for (int e = t; e < T * HC * H_UPC; e += H_DT) {
        const int col = e % H_UPC, cc = (e / H_UPC) % HC, k = e / (H_UPC * HC), dc = b * H_UPC + col;
        const float rv = __ldcg(a.R + (size_t) k * D + cc * N + dc);
        gs[k][cc][col] = sigm(gs[k][cc][col]) * (rv * a.w_norm[cc * N + dc] * rs[k][cc]);
    }
    __syncthreads();
    for (int e = t; e < T * H_UPC; e += H_DT) {
        const int col = e % H_UPC, k = e / H_UPC;
        const float sum = (gs[k][0][col] + gs[k][1][col] + gs[k][2][col] + gs[k][3][col]) / (float) HC;
        a.mixed[(size_t) k * N + b * H_UPC + col] = sum;
        ms[k][col] = sum;
    }

    __syncthreads();
    for (int e = t; e < T*(H_UPC/4); e += H_DT) {
        const int k = e/(H_UPC/4), group = e%(H_UPC/4);
        const float* values = ms[k] + 4*group;
        reinterpret_cast<float4*>(peer.peer_mixed + k*N + b*H_UPC)[group] =
            make_float4(values[0], values[1], values[2], values[3]);
    }
    static_assert(H_UPC == 32, "one q8_1 block per token per up block");
    if (a.q8 && warp < T) {
        const float xi = ms[warp][lane];
        const float amax = wmax(fabsf(xi)), sm = wsum(xi);
        const float dq = amax / 127.0f;
        block_q8_1& yq = a.q8[(size_t) warp * (N / 32) + b];
        const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / dq);
        auto& py = static_cast<block_q8_1*>(peer.peer_q8)[warp * (N/32) + b];
        yq.qs[lane] = qv;
        unsigned packed = static_cast<unsigned char>(qv);
        packed |= __shfl_down_sync(0xffffffffu, packed, 1) << 8;
        packed |= __shfl_down_sync(0xffffffffu, packed, 2) << 16;
        if (!(lane & 3)) reinterpret_cast<unsigned*>(py.qs)[lane/4] = packed;
        if (!lane) py.ds = make_half2(__float2half(dq), __float2half(sm));
        if (peer.peer_tq) {
            if (!(lane & 3)) reinterpret_cast<unsigned*>(peer.peer_tq + warp*N + b*32)[lane/4] = packed;
            if (!lane) peer.peer_td[warp*(N/32) + b] = __half2float(__float2half(dq));
        }
        if (lane == 0) yq.ds = make_half2(__float2half(dq), __float2half(sm));
        if (a.tq) {
            a.tq[(size_t) warp * N + b * 32 + lane] = qv;
            if (lane == 0) a.td[(size_t) warp * (N / 32) + b] = __half2float(__float2half(dq));
        }
    }

    hc_exchange_done(peer.bar, a.err, peer.local_flag_up[slot], peer.peer_flag_up[slot], tag);
}
} // namespace

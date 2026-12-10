// Included inside the split CUDA implementations' anonymous namespaces.
#pragma once

inline bool fast_moe_lowq_enabled(bool measured_default) {
    static const auto mode = env_int("FNX_FAST_MOE_LOWQ", -1);
    return mode < 0 ? FNX_ARCH == 75 && NCARD == 2 && !FNX_Q4_35B && measured_default : mode != 0;
}

template <GgmlType TA>
constexpr bool lowq_moe_k = TA == T_IQ2_XXS || TA == T_IQ2_XS || TA == T_IQ2_S || TA == T_IQ3_XXS;

template <GgmlType TA>
constexpr bool fast_moe_k = lowq_moe_k<TA> || TA == T_IQ4_XS || TA == T_IQ3_S || TA == T_Q6_K;

template <GgmlType TA>
constexpr int moe_k_groups = TA == T_Q6_K ? 16 : TA == T_Q2_0 ? 2 : 8;

// One group lives in registers across the token loop. IQ3_S and Q6_K
// blocks have only two-byte alignment, even when the row starts aligned.
template <GgmlType TA>
__device__ __forceinline__ void moe_k_group(const char* row, int block, int group, const block_q8_1*& y,
                                             int* words, float& scale, int& sc0, int& sc1) {
    if constexpr (TA == T_Q2_0) {
        const auto& w = reinterpret_cast<const block_q2_0*>(row)[block];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned packed = get_int_b2(w.qs, 2 * group + i);
#pragma unroll
            for (int k = 0; k < 4; ++k) words[4*i+k] = q2_0_codes((packed >> (8*k)) & 255);
        }
        scale = __half2float(w.d);
        y += 2 * block + group;
    } else if constexpr (TA == T_IQ2_XS || TA == T_IQ2_XXS) {
        Iq2Sub<TA == T_IQ2_XS> w;
        w.load(row, block, group);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned signs;
            const uint64_t grid = w.grid(i, signs);
            words[2*i] = iq2_signed_grid((unsigned)grid, signs & 15);
            words[2*i+1] = iq2_signed_grid(grid >> 32, signs >> 4);
        }
        scale = w.d;
        sc0 = w.scale(0);
        sc1 = w.scale(1);
        y += 8 * block + group;
    } else if constexpr (TA == T_IQ2_S) {
        const auto& w = reinterpret_cast<const block_iq2_s*>(row)[block];
        const unsigned codes = get_int_b2(w.qs, group), signs = get_int_b2(w.qs, 8 + group);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned code = ((codes >> (8*i)) & 255) | (((w.qh[group] >> (2*i)) & 3) << 8);
            const uint64_t grid = iq2s_grid[code];
            words[2*i] = iq2_signed_grid((unsigned)grid, (signs >> (8*i)) & 15);
            words[2*i+1] = iq2_signed_grid(grid >> 32, (signs >> (8*i+4)) & 15);
        }
        scale = __half2float(w.d);
        sc0 = w.scales[group] & 15;
        sc1 = w.scales[group] >> 4;
        y += 8 * block + group;
    } else if constexpr (TA == T_IQ3_XXS) {
        const auto& w = reinterpret_cast<const block_iq3_xxs*>(row)[block];
        const unsigned aux = get_int_b2(w.qs, 16 + group);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned signs = ksigns_iq2xs[(aux >> (7*i)) & 127];
            words[2*i] = iq2_signed_grid(iq3xxs_grid[w.qs[8*group+2*i]], signs & 15);
            words[2*i+1] = iq2_signed_grid(iq3xxs_grid[w.qs[8*group+2*i+1]], signs >> 4);
        }
        scale = __half2float(w.d);
        sc0 = aux >> 28;
        y += 8 * block + group;
    } else if constexpr (TA == T_IQ4_XS) {
        static_assert(sizeof(block_iq4_xs) == 136 && offsetof(block_iq4_xs, qs) % alignof(int) == 0);
        const auto& w = reinterpret_cast<const block_iq4_xs*>(row)[block];
        const auto* packed = reinterpret_cast<const int*>(w.qs) + 4 * group;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int2 v = get_int_from_table_16(__ldg(packed + i), kvalues_iq4nl);
            words[i] = v.x;
            words[i + 4] = v.y;
        }
        const int low = (w.scales_l[group / 2] >> (4 * (group % 2))) & 15;
        const int high = (w.scales_h >> (2 * group)) & 3;
        scale = __half2float(w.d) * (low + 16 * high - 32);
        y += 8 * block + group;
    } else if constexpr (TA == T_IQ3_S) {
        static_assert(sizeof(block_iq3_s) == 110);
        const auto& w = reinterpret_cast<const block_iq3_s*>(row)[block];
        const unsigned packed[2] = {unsigned(get_int_b2(w.qs, 2 * group)),
                                     unsigned(get_int_b2(w.qs, 2 * group + 1))};
        const unsigned high = w.qh[group], signs = get_int_b2(w.signs, group);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned code = ((packed[i / 4] >> (8 * (i % 4))) & 255) | (((high >> i) & 1) << 8);
            const unsigned s = (signs >> (4 * i)) & 15;
            const int mask = __vcmpne4(((s & 3) << 7) | ((s & 12) << 21), 0);
            words[i] = __vsub4(iq3s_grid[code] ^ mask, mask);
        }
        const int ls = (w.scales[group / 2] >> (4 * (group % 2))) & 15;
        scale = __half2float(w.d) * (1 + 2 * ls);
        y += 8 * block + group;
    } else {
        static_assert(TA == T_Q6_K && sizeof(block_q6_K) == 210);
        const auto& w = reinterpret_cast<const block_q6_K*>(row)[block];
        const int half = group / 8, quadrant = group / 2 % 4, offset = 4 * (group % 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int low = get_int_b2(w.ql, half * 16 + (quadrant % 2) * 8 + offset + i);
            const unsigned high = get_int_b2(w.qh, half * 8 + offset + i);
            const int nibble = (low >> (4 * (quadrant / 2))) & 0x0f0f0f0f;
            const int top = ((high >> (2 * quadrant)) << 4) & 0x30303030;
            words[i] = __vsubss4(nibble | top, 0x20202020);
        }
        scale = __half2float(w.d) * w.scales[group];
        y += 8 * block + group / 2;
    }
}

template <GgmlType TA>
__device__ __forceinline__ float moe_k_accumulate(const int* words, float scale, const block_q8_1& a,
                                                   int offset, float sum, int sc0, int sc1) {
    if constexpr (lowq_moe_k<TA>) {
        int lo = 0, hi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo = qd_dp4a(words[i], get_int_b4(a.qs, i), lo);
            hi = qd_dp4a(words[4+i], get_int_b4(a.qs, 4+i), hi);
        }
        const float d = scale * __low2float(a.ds);
        if constexpr (TA == T_IQ2_S) return fmaf(d, (lo*sc0 + hi*sc1 + (lo+hi)/2)/4, sum);
        if constexpr (TA == T_IQ3_XXS) return fmaf(d, (sc0*(lo+hi) + (lo+hi)/2)/2, sum);
        return fmaf(d * 0.125f, lo*sc0 + hi*sc1, sum);
    }
    constexpr int words_per_group = qtraits<TA>::qk / moe_k_groups<TA> / 4;
    int dot = 0;
#pragma unroll
    for (int i = 0; i < words_per_group; ++i)
        dot = qd_dp4a(words[i], get_int_b4(a.qs, offset + i), dot);
    return fmaf(scale * __low2float(a.ds), (float) dot, sum);
}

template <int G>
__device__ __forceinline__ void moe_k_store(float v, bool live, int row, int token, float* out, int rows) {
#pragma unroll
    for (int offset = G / 2; offset; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    if (live && threadIdx.x % G == 0) out[(size_t) token * rows + row] = v;
}

// Keep one accumulator per token in registers. Jobs up to four tokens unpack
// each weight group once. Longer jobs revisit the weights for the next four.
// FIXED_BLOCKS lets gate|up unroll its known number of superblocks per lane.
template <GgmlType TA, int G, int FIXED_BLOCKS = 0>
__device__ __forceinline__ void moe_k_row(const char* row, int blocks, const Job& job, const block_q8_1* y,
                                           const int* indices, int stride, bool live, int r, float* out, int rows) {
    constexpr int groups = moe_k_groups<TA>, words_per_group = qtraits<TA>::qk / groups / 4;
    const int lane = threadIdx.x % G;
    const int group = lane % groups;
    const int offset = TA == T_Q6_K ? (group % 2) * 4 : 0;
#pragma unroll 1
    for (int j = 0; j < job.n; j += 4) {
        const int n = job.n - j;
        const size_t a0 = (size_t) (indices ? indices[j] : j) * stride;
        const size_t a1 = n > 1 ? (size_t) (indices ? indices[j + 1] : j + 1) * stride : 0;
        const size_t a2 = n > 2 ? (size_t) (indices ? indices[j + 2] : j + 2) * stride : 0;
        const size_t a3 = n > 3 ? (size_t) (indices ? indices[j + 3] : j + 3) * stride : 0;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        if (live) {
#pragma unroll
            for (int b0 = 0; b0 < (FIXED_BLOCKS ? FIXED_BLOCKS : blocks); b0 += G / groups) {
                const int b = b0 + lane / groups;
                if constexpr (FIXED_BLOCKS == 0 || FIXED_BLOCKS % (G / groups) != 0)
                    if (b >= blocks) continue;
                int words[words_per_group];
                float scale;
                int sc0 = 0, sc1 = 0;
                const block_q8_1* sub = y;
                moe_k_group<TA>(row, b, group, sub, words, scale, sc0, sc1);
                s0 = moe_k_accumulate<TA>(words, scale, sub[a0], offset, s0, sc0, sc1);
                if (n > 1) s1 = moe_k_accumulate<TA>(words, scale, sub[a1], offset, s1, sc0, sc1);
                if (n > 2) s2 = moe_k_accumulate<TA>(words, scale, sub[a2], offset, s2, sc0, sc1);
                if (n > 3) s3 = moe_k_accumulate<TA>(words, scale, sub[a3], offset, s3, sc0, sc1);
            }
        }
        moe_k_store<G>(s0, live, r, job.out[j], out, rows);
        if (n > 1) moe_k_store<G>(s1, live, r, job.out[j + 1], out, rows);
        if (n > 2) moe_k_store<G>(s2, live, r, job.out[j + 2], out, rows);
        if (n > 3) moe_k_store<G>(s3, live, r, job.out[j + 3], out, rows);
    }
}

template <int CAP = 16, typename Launch>
void moe_k_tier(int T, Launch launch) {
    static_assert(CAP == 8 || CAP == 16);
    if (T <= 1) launch(std::integral_constant<int, 1>{});
    else if (T <= 2) launch(std::integral_constant<int, 2>{});
    else if (T <= 4) launch(std::integral_constant<int, 4>{});
    else if (T <= 8 || CAP == 8) launch(std::integral_constant<int, 8>{});
    else if constexpr (CAP == 16) launch(std::integral_constant<int, 16>{});
}

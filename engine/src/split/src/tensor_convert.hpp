// strata-split: load-time conversion of the small tensors of a GGUF whose types the engine does not read, to the types it does
// (what Unsloth's UD-Q4_K_XL file carries: Q8_0 for every dense matrix, the shared experts, the embeddings, the hyper-connection
// and PLE projections; F32 for the routers, the injections and the SSM gates). A set with other types for them (the ISTA-DAS IQ3_S
// set keeps K-quants, IQ4_XS and BF16 there) is dequantized to float and quantized again, once, at load. A tensor that already has the
// target type is never touched, so UD-Q4_K_XL and Q8_0 files load exactly as before. Pure host code, no CUDA.
//
// The dequantizers are ggml's reference ones (ggml-quants.c, dequantize_row_*), written out here because the engine does not link
// ggml's CPU library; tests/split/ check them against gguf-py on real tensors.
#pragma once

#include <algorithm>
#include <array>
#include <future>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "env.hpp"
#include "gguf.hpp"

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
#if defined(_MSC_VER)
#define FNX_CONV_X86_SIMD 1
#define FNX_CONV_AVX2_TARGET
#include <immintrin.h>
#include <intrin.h>
#elif !defined(__CUDACC__) && (defined(__GNUC__) || defined(__clang__))
#define FNX_CONV_X86_SIMD 1
#define FNX_CONV_AVX2_TARGET __attribute__((target("avx2,f16c")))
#include <immintrin.h>
#elif defined(__AVX2__) && defined(__F16C__)
#define FNX_CONV_X86_SIMD 1
#define FNX_CONV_AVX2_TARGET
#include <immintrin.h>
#else
#define FNX_CONV_X86_SIMD 0
#endif
#else
#define FNX_CONV_X86_SIMD 0
#endif
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "../../../include/strata/quant/strata-quant-common.h"
#undef GGML_COMMON_DECL_CPP
#undef GGML_COMMON_IMPL_CPP

namespace fnx {
namespace conv {

inline float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float f;
    if (e == 0) f = std::ldexp((float) m, -24);
    else if (e == 31) f = m ? NAN : INFINITY;
    else f = std::ldexp((float) (m + 1024), (int) e - 25);
    return s ? -f : f;
}
inline uint16_t f2h(float x) {   // round to nearest even, as ggml's GGML_FP32_TO_FP16
    uint32_t b;
    std::memcpy(&b, &x, 4);
    const uint32_t s = (b >> 16) & 0x8000, e = (b >> 23) & 0xFF, m = b & 0x7FFFFF;
    if (e == 0xFF) return (uint16_t) (s | 0x7C00 | (m ? 0x200 : 0));
    int ne = (int) e - 127 + 15;
    if (ne >= 31) return (uint16_t) (s | 0x7C00);
    if (ne <= 0) {
        if (ne < -10) return (uint16_t) s;
        const uint32_t mm = (m | 0x800000) >> (1 - ne);
        uint32_t r = mm >> 13;
        const uint32_t rem = mm & 0x1FFF;
        if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) ++r;
        return (uint16_t) (s | r);
    }
    uint32_t r = ((uint32_t) ne << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) ++r;
    return (uint16_t) (s | r);
}
inline float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline const int8_t* kvalues_iq4nl() {
    static const int8_t k[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    return k;
}
// the K-quants' 6-bit scale and min of sub-block j (ggml get_scale_min_k4)
inline void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

inline void dequant_iq2(const uint8_t* src, bool xs, float* y) {
    uint16_t dh;
    std::memcpy(&dh, src, 2);
    const float d = h2f(dh);
    for (int g = 0; g < 8; ++g) {
        const uint8_t* q = src + 2 + 8 * g;
        uint32_t aux;
        std::memcpy(&aux, q + 4, 4);
        for (int k = 0; k < 4; ++k) {
            uint16_t bits;
            std::memcpy(&bits, q + 2 * k, 2);
            const unsigned scale = xs ? (src[66 + g] >> (4 * (k / 2))) & 15 : aux >> 28;
            const float db = d * (0.5f + scale) * 0.25f;
            const uint64_t grid = xs ? iq2xs_grid[bits & 511] : iq2xxs_grid[q[k]];
            const unsigned signs = ksigns_iq2xs[xs ? bits >> 9 : (aux >> (7 * k)) & 127];
            for (int j = 0; j < 8; ++j) {
                const int magnitude = (grid >> (8 * j)) & 255;
                y[32*g + 8*k + j] = db * ((signs & (1u << j)) ? -magnitude : magnitude);
            }
        }
    }
}

inline void dequant_iq1_m(const uint8_t* src, float* y) {
    uint16_t scale[4];
    std::memcpy(scale, src + 48, sizeof scale);
    const uint16_t dh = (scale[0] >> 12) | ((scale[1] >> 8) & 0xf0) |
                        ((scale[2] >> 4) & 0xf00) | (scale[3] & 0xf000);
    const float d = h2f(dh);
    for (int group = 0; group < 32; ++group) {
        const unsigned high = (src[32 + group / 2] >> (4 * (group % 2))) & 15;
        const unsigned index = src[group] | ((high & 7) << 8);
        const float delta = high & 8 ? -0.125f : 0.125f;
        const float dl = d * (2 * ((scale[group / 8] >> (3 * ((group / 2) % 4))) & 7) + 1);
        const auto* grid = reinterpret_cast<const int8_t*>(iq1s_grid + index);
        for (int j = 0; j < 8; ++j) y[8 * group + j] = dl * (grid[j] + delta);
    }
}

// n values (a whole number of blocks) of `type` at `src`, as floats; throws on a type it has no reader for
inline void dequantize_scalar(uint32_t type, const uint8_t* src, size_t n, float* y) {
    switch (type) {
    case T_F32: std::memcpy(y, src, n * 4); return;
    case T_F16:
        for (size_t i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, src + 2 * i, 2); y[i] = h2f(h); }
        return;
    case T_BF16:
        for (size_t i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, src + 2 * i, 2); y[i] = bf2f(h); }
        return;
    case T_Q8_0:
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* p = src + b * 34;
            uint16_t dh;
            std::memcpy(&dh, p, 2);
            const float d = h2f(dh);
            for (int j = 0; j < 32; ++j) y[b * 32 + j] = d * (float) (int8_t) p[2 + j];
        }
        return;
    case T_Q4_0:
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* p = src + b * 18;
            uint16_t dh;
            std::memcpy(&dh, p, 2);
            const float d = h2f(dh);
            for (int j = 0; j < 16; ++j) {
                y[b * 32 + j] = d * (float) ((int) (p[2 + j] & 0xF) - 8);
                y[b * 32 + j + 16] = d * (float) ((int) (p[2 + j] >> 4) - 8);
            }
        }
        return;
    case T_Q5_0:
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* p = src + b * 22;
            uint16_t dh;
            uint32_t high;
            std::memcpy(&dh, p, sizeof dh);
            std::memcpy(&high, p + 2, sizeof high);
            const float d = h2f(dh);
            for (int j = 0; j < 16; ++j) {
                const int lo = (p[6 + j] & 15) | (((high >> j) & 1u) << 4);
                const int hi = (p[6 + j] >> 4) | (((high >> (j + 16)) & 1u) << 4);
                y[32 * b + j] = d * (lo - 16);
                y[32 * b + j + 16] = d * (hi - 16);
            }
        }
        return;
    case T_IQ1_M:
        if (n % 256) throw std::runtime_error("incomplete IQ1_M block");
        for (size_t b = 0; b < n / 256; ++b) dequant_iq1_m(src + 56 * b, y + 256 * b);
        return;
    case T_IQ3_XXS:
        if (n % 256) throw std::runtime_error("incomplete IQ3_XXS block");
        for (size_t b = 0; b < n/256; ++b) {
            const auto* p = src + 98*b;
            uint16_t dh;
            std::memcpy(&dh,p,2);
            for (int g=0; g<8; ++g) {
                uint32_t aux;
                std::memcpy(&aux,p+66+4*g,4);
                const float d = h2f(dh) * (0.5f + (aux >> 28)) * 0.5f;
                for (int j=0; j<32; ++j) {
                    const int mag = (iq3xxs_grid[p[2+8*g+j/4]] >> (8*(j%4))) & 255;
                    const int signs = ksigns_iq2xs[(aux >> (7*(j/8))) & 127];
                    y[256*b+32*g+j] = d * ((signs & (1<<(j%8))) ? -mag : mag);
                }
            }
        }
        return;
    case T_IQ3_S:
        if (n % 256) throw std::runtime_error("incomplete IQ3_S block");
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* p = src + 110*b;
            uint16_t h;
            std::memcpy(&h, p, 2);
            const float d = h2f(h);
            for (int g = 0; g < 64; ++g) {
                const unsigned index = p[2+g] | (((p[66+g/8] >> (g%8)) & 1u) << 8);
                const uint32_t grid = iq3s_grid[index];
                const unsigned scale = (p[106+g/16] >> (4*((g/8)%2))) & 15;
                const float db = d * (1 + 2*scale);
                for (int j = 0; j < 4; ++j) {
                    const int v = (grid >> (8*j)) & 255;
                    const int bit = (g%2)*4+j;
                    y[256*b+4*g+j] = db * ((p[74+g/2] & (1u<<bit)) ? -v : v);
                }
            }
        }
        return;
    case T_IQ2_XS:
    case T_IQ2_XXS:
        if (n % 256) throw std::runtime_error("incomplete IQ2 block");
        for (size_t i = 0; i < n / 256; ++i)
            dequant_iq2(src + i * (type == T_IQ2_XS ? 74 : 66), type == T_IQ2_XS, y + 256*i);
        return;
    case T_Q2_0:
        for (size_t b = 0; b < n / 64; ++b) {
            const uint8_t* p = src + b * 18;
            uint16_t dh;
            std::memcpy(&dh, p, 2);
            const float d = h2f(dh);
            for (int j = 0; j < 64; ++j) y[b * 64 + j] = d * (float) ((int) ((p[2 + j / 4] >> (2 * (j % 4))) & 3) - 1);
        }
        return;
    case T_IQ4_NL:
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* p = src + b * 18;
            uint16_t dh;
            std::memcpy(&dh, p, 2);
            const float d = h2f(dh);
            for (int j = 0; j < 16; ++j) {
                y[b * 32 + j] = d * (float) kvalues_iq4nl()[p[2 + j] & 0xF];
                y[b * 32 + j + 16] = d * (float) kvalues_iq4nl()[p[2 + j] >> 4];
            }
        }
        return;
    case T_IQ4_XS:
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* p = src + b * 136;
            uint16_t dh, sh;
            std::memcpy(&dh, p, 2);
            std::memcpy(&sh, p + 2, 2);
            const uint8_t* sl = p + 4;
            const uint8_t* qs = p + 8;
            const float d = h2f(dh);
            float* o = y + b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                const float dl = d * (float) (ls - 32);
                for (int j = 0; j < 16; ++j) {
                    o[j] = dl * (float) kvalues_iq4nl()[qs[j] & 0xF];
                    o[j + 16] = dl * (float) kvalues_iq4nl()[qs[j] >> 4];
                }
                o += 32;
                qs += 16;
            }
        }
        return;
    case T_Q3_K:
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* p = src + b * 110;
            uint16_t dh;
            std::memcpy(&dh, p + 108, sizeof dh);
            const float d = h2f(dh);
            for (int g = 0; g < 16; ++g) {
                // Each group of 16 has a signed 6-bit scale and shares one
                // bit-plane of the 32-byte high mask with its neighboring group.
                const int low = (p[96 + g % 8] >> (4 * (g / 8))) & 15;
                const int high = (p[104 + g % 4] >> (2 * (g / 4))) & 3;
                const float dl = d * ((low | (high << 4)) - 32);
                const int half = 16 * (g % 2);
                const auto* qs = p + 32 + 32 * (g / 8) + half;
                const int shift = 2 * ((g / 2) % 4);
                const unsigned mask = 1u << (g / 2);
                for (int j = 0; j < 16; ++j) {
                    const int q = ((qs[j] >> shift) & 3) - ((p[half + j] & mask) ? 0 : 4);
                    y[256 * b + 16 * g + j] = dl * q;
                }
            }
        }
        return;
    case T_Q4_K:
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* p = src + b * 144;
            uint16_t dh, mh;
            std::memcpy(&dh, p, 2);
            std::memcpy(&mh, p + 2, 2);
            const float d = h2f(dh), mn = h2f(mh);
            const uint8_t* sc = p + 4;
            const uint8_t* q = p + 16;
            float* o = y + b * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                scale_min_k4(is, sc, s1, m1);
                scale_min_k4(is + 1, sc, s2, m2);
                const float d1 = d * s1, mm1 = mn * m1, d2 = d * s2, mm2 = mn * m2;
                for (int l = 0; l < 32; ++l) *o++ = d1 * (float) (q[l] & 0xF) - mm1;
                for (int l = 0; l < 32; ++l) *o++ = d2 * (float) (q[l] >> 4) - mm2;
                q += 32;
                is += 2;
            }
        }
        return;
    case T_Q5_K:
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* p = src + b * 176;
            uint16_t dh, mh;
            std::memcpy(&dh, p, 2);
            std::memcpy(&mh, p + 2, 2);
            const float d = h2f(dh), mn = h2f(mh);
            const uint8_t* sc = p + 4;
            const uint8_t* qh = p + 16;
            const uint8_t* ql = p + 48;
            float* o = y + b * 256;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                scale_min_k4(is, sc, s1, m1);
                scale_min_k4(is + 1, sc, s2, m2);
                const float d1 = d * s1, mm1 = mn * m1, d2 = d * s2, mm2 = mn * m2;
                for (int l = 0; l < 32; ++l) *o++ = d1 * (float) ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - mm1;
                for (int l = 0; l < 32; ++l) *o++ = d2 * (float) ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - mm2;
                ql += 32;
                is += 2;
                u1 = (uint8_t) (u1 << 2);
                u2 = (uint8_t) (u2 << 2);
            }
        }
        return;
    case T_Q6_K:
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* p = src + b * 210;
            const uint8_t* ql = p;
            const uint8_t* qh = p + 128;
            const int8_t* sc = (const int8_t*) (p + 192);
            uint16_t dh;
            std::memcpy(&dh, p + 208, 2);
            const float d = h2f(dh);
            float* o = y + b * 256;
            for (int h = 0; h < 256; h += 128) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = (int) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    o[l] = d * (float) sc[is] * (float) q1;
                    o[l + 32] = d * (float) sc[is + 2] * (float) q2;
                    o[l + 64] = d * (float) sc[is + 4] * (float) q3;
                    o[l + 96] = d * (float) sc[is + 6] * (float) q4;
                }
                o += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        return;
    }
    throw std::runtime_error("tensor_convert: no reader for ggml type " + std::to_string(type));
}

// Q8_0 as ggml's quantize_row_q8_0_ref: per 32 values d = amax / 127 (stored as f16), q = round(x / d)
inline void quantize_q8_0_scalar(const float* x, size_t n, uint8_t* dst) {
    for (size_t b = 0; b < n / 32; ++b) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f, id = d != 0.f ? 1.0f / d : 0.f;
        const uint16_t dh = f2h(d);
        std::memcpy(dst + b * 34, &dh, 2);
        for (int j = 0; j < 32; ++j) dst[b * 34 + 2 + j] = (uint8_t) (int8_t) std::lround(x[b * 32 + j] * id);
    }
}

inline bool has_avx2_f16c() {
#if FNX_CONV_X86_SIMD
    static const bool ok = []() {
#if defined(_MSC_VER)
        int info[4] = {};
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuid(info, 1);
        const bool osxsave = (info[2] & (1 << 27)) != 0;
        const bool avx     = (info[2] & (1 << 28)) != 0;
        const bool f16c    = (info[2] & (1 << 29)) != 0;
        if (!osxsave || !avx || !f16c) return false;
        if ((_xgetbv(0) & 0x6) != 0x6) return false;
        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
#else
        return true;
#endif
    }();
    return ok;
#else
    return false;
#endif
}

#if FNX_CONV_X86_SIMD
FNX_CONV_AVX2_TARGET inline void dequant_f16_avx2(const uint8_t* src, size_t n, float* y) {
    size_t i = 0;
    const __m128i exp_mask = _mm_set1_epi16(0x7c00);
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2 * i));
        if (_mm_movemask_epi8(_mm_cmpeq_epi16(_mm_and_si128(h, exp_mask), exp_mask)) == 0) {
            _mm256_storeu_ps(y + i, _mm256_cvtph_ps(h));
        } else {
            for (size_t k = 0; k < 8; ++k) {
                uint16_t hk;
                std::memcpy(&hk, src + 2 * (i + k), 2);
                y[i + k] = h2f(hk);
            }
        }
    }
    for (; i < n; ++i) {
        uint16_t hk;
        std::memcpy(&hk, src + 2 * i, 2);
        y[i] = h2f(hk);
    }
}

FNX_CONV_AVX2_TARGET inline void dequant_bf16_avx2(const uint8_t* src, size_t n, float* y) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2 * i));
        const __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b8), 16);
        _mm256_storeu_ps(y + i, _mm256_castsi256_ps(u32));
    }
    for (; i < n; ++i) {
        uint16_t hk;
        std::memcpy(&hk, src + 2 * i, 2);
        y[i] = bf2f(hk);
    }
}

FNX_CONV_AVX2_TARGET inline void dequant_q8_0_avx2(const uint8_t* src, size_t n, float* y) {
    for (size_t b = 0; b < n / 32; ++b) {
        const uint8_t* p = src + b * 34;
        uint16_t dh;
        std::memcpy(&dh, p, 2);
        const float d = h2f(dh);
        const __m256 vd = _mm256_set1_ps(d);
        for (int g = 0; g < 4; ++g) {
            const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 2 + g * 8));
            const __m256 fq = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            _mm256_storeu_ps(y + b * 32 + g * 8, _mm256_mul_ps(vd, fq));
        }
    }
}

FNX_CONV_AVX2_TARGET inline void dequant_q4_0_avx2(const uint8_t* src, size_t n, float* y) {
    const __m128i low_mask = _mm_set1_epi8(0x0F);
    const __m128i sub8 = _mm_set1_epi8(8);
    for (size_t b = 0; b < n / 32; ++b) {
        const uint8_t* p = src + b * 18;
        uint16_t dh;
        std::memcpy(&dh, p, 2);
        const float d = h2f(dh);
        const __m256 vd = _mm256_set1_ps(d);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2));
        const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, low_mask), sub8);
        const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), low_mask), sub8);
        _mm256_storeu_ps(y + b * 32 + 0,  _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))));
        _mm256_storeu_ps(y + b * 32 + 8,  _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))));
        _mm256_storeu_ps(y + b * 32 + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))));
        _mm256_storeu_ps(y + b * 32 + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))));
    }
}

FNX_CONV_AVX2_TARGET inline __m256i lround_avx2(__m256 v) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 half_pos = _mm256_set1_ps(0.5f);
    const __m256 half_neg = _mm256_set1_ps(-0.5f);
    __m256i r = _mm256_cvtps_epi32(v);
    const __m256 diff = _mm256_sub_ps(v, _mm256_cvtepi32_ps(r));
    // Match std::lround (ties away from zero) bit-for-bit across all floats, including 0.49999997f and +/-0.5f.
    const __m256 pos_tie = _mm256_and_ps(_mm256_cmp_ps(v, zero, _CMP_GT_OQ), _mm256_cmp_ps(diff, half_pos, _CMP_EQ_OQ));
    const __m256 neg_tie = _mm256_and_ps(_mm256_cmp_ps(v, zero, _CMP_LT_OQ), _mm256_cmp_ps(diff, half_neg, _CMP_EQ_OQ));
    r = _mm256_sub_epi32(r, _mm256_castps_si256(pos_tie));
    r = _mm256_add_epi32(r, _mm256_castps_si256(neg_tie));
    return r;
}

FNX_CONV_AVX2_TARGET inline void quantize_q8_0_avx2(const float* x, size_t n, uint8_t* dst) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (size_t b = 0; b < n / 32; ++b) {
        const float* bx = x + b * 32;
        const __m256 v0 = _mm256_loadu_ps(bx);
        const __m256 v1 = _mm256_loadu_ps(bx + 8);
        const __m256 v2 = _mm256_loadu_ps(bx + 16);
        const __m256 v3 = _mm256_loadu_ps(bx + 24);
        const __m256 a0 = _mm256_andnot_ps(sign_mask, v0);
        const __m256 a1 = _mm256_andnot_ps(sign_mask, v1);
        const __m256 a2 = _mm256_andnot_ps(sign_mask, v2);
        const __m256 a3 = _mm256_andnot_ps(sign_mask, v3);
        const __m256 asum = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        if (_mm256_movemask_ps(_mm256_cmp_ps(asum, asum, _CMP_UNORD_Q)) != 0) {
            quantize_q8_0_scalar(bx, 32, dst + b * 34);
            continue;
        }
        const __m256 m = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        const float amax = _mm_cvtss_f32(m128);
        if (!std::isfinite(amax)) {
            quantize_q8_0_scalar(bx, 32, dst + b * 34);
            continue;
        }
        const float d = amax / 127.0f, id = d != 0.f ? 1.0f / d : 0.f;
        const uint16_t dh = f2h(d);
        uint8_t* out = dst + b * 34;
        std::memcpy(out, &dh, 2);
        if (id == 0.f) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2), _mm256_setzero_si256());
            continue;
        }
        const __m256 vid = _mm256_set1_ps(id);
        const __m256i r0 = lround_avx2(_mm256_mul_ps(v0, vid));
        const __m256i r1 = lround_avx2(_mm256_mul_ps(v1, vid));
        const __m256i r2 = lround_avx2(_mm256_mul_ps(v2, vid));
        const __m256i r3 = lround_avx2(_mm256_mul_ps(v3, vid));
        const __m256i p01 = _mm256_packs_epi32(r0, r1);
        const __m256i p23 = _mm256_packs_epi32(r2, r3);
        const __m256i p = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2), p);
    }
}
#endif  // FNX_CONV_X86_SIMD

inline void dequantize_ex(uint32_t type, const uint8_t* src, size_t n, float* y, bool simd) {
#if FNX_CONV_X86_SIMD
    if (simd && has_avx2_f16c()) {
        switch (type) {
        case T_F16:  dequant_f16_avx2(src, n, y);  return;
        case T_BF16: dequant_bf16_avx2(src, n, y); return;
        case T_Q8_0: dequant_q8_0_avx2(src, n, y); return;
        case T_Q4_0: dequant_q4_0_avx2(src, n, y); return;
        default: break;
        }
    }
#else
    (void) simd;
#endif
    dequantize_scalar(type, src, n, y);
}

inline void quantize_q8_0_ex(const float* x, size_t n, uint8_t* dst, bool simd) {
#if FNX_CONV_X86_SIMD
    if (simd && has_avx2_f16c()) {
        quantize_q8_0_avx2(x, n, dst);
        return;
    }
#else
    (void) simd;
#endif
    quantize_q8_0_scalar(x, n, dst);
}

inline void dequantize(uint32_t type, const uint8_t* src, size_t n, float* y) {
    dequantize_ex(type, src, n, y, true);
}

inline void quantize_q8_0(const float* x, size_t n, uint8_t* dst) {
    quantize_q8_0_ex(x, n, dst, true);
}

inline std::vector<uint8_t> draft_head_rows(const Tensor& t, const std::vector<int>& rows) {
    size_t cols = t.ne[0], rb = cols / 32 * 34;
    if (cols % 32) throw std::runtime_error("draft head: incomplete Q8 block");
    std::vector<uint8_t> result(rows.size()*rb);
    std::vector<float> tmp(cols);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] < 0 || rows[i] >= t.ne[1]) throw std::runtime_error("draft head: row outside vocabulary");
        const auto* src = t.data + size_t(rows[i])*t.row_bytes();
        auto* dst = result.data() + i*rb;
        if (t.type == T_Q8_0) std::memcpy(dst,src,rb);
        else {
            dequantize(t.type,src,cols,tmp.data());
            quantize_q8_0(tmp.data(),cols,dst);
        }
    }
    return result;
}

// the type the engine reads a tensor of this name as (what UD-Q4_K_XL carries), or 0xFFFFFFFF for a tensor that is left alone
inline uint32_t wanted_type(const std::string& name) {
    auto ends = [&](const char* s) { const size_t l = std::strlen(s); return name.size() >= l && name.compare(name.size() - l, l, s) == 0; };
    static const char* q8[] = {".attn_gate.weight", ".attn_k.weight", ".attn_output.weight", ".attn_q.weight", ".attn_qkv.weight", ".attn_v.weight",
                               ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight", ".hc_attn_down.weight",
                               ".hc_attn_up.weight", ".hc_ffn_down.weight", ".hc_ffn_up.weight", ".ple_key.weight", ".ple_value.weight",
                               ".ssm_out.weight"};
    static const char* f32[] = {".ffn_gate_inp.weight", ".ffn_gate_inp_shexp.weight", ".hc_attn_inject.weight", ".hc_ffn_inject.weight",
                                ".ssm_alpha.weight", ".ssm_beta.weight", ".ple_conv1d.weight"};
    for (const char* s : q8)
        if (ends(s)) return T_Q8_0;
    for (const char* s : f32)
        if (ends(s)) return T_F32;
    if (name == "output.weight" || name == "output_hc_down.weight" || name == "output_hc_up.weight" || name == "token_embd.weight") return T_Q8_0;
    return 0xFFFFFFFFu;
}

// Chunk bytes for L1-resident streaming conversion: FNX_CONVERT_CHUNK_KIB=64 by default; 0 falls back to whole-tensor scalar path.
inline size_t convert_chunk_bytes() {
    const long long kib = env_int("FNX_CONVERT_CHUNK_KIB", 64);
    if (kib < 0) throw std::runtime_error("FNX_CONVERT_CHUNK_KIB: want KiB >= 0, got " + std::to_string(kib));
    return (size_t) std::min(kib, 1048576ll) * 1024;
}

inline size_t validate_convert_size(const Tensor& t, uint32_t target, size_t& out_bytes) {
    size_t n = 1;
    for (int d = 0; d < 4; ++d) n *= (size_t) t.ne[d];
    const TypeInfo from = type_info(t.type);
    if (n % (size_t) from.block) throw std::runtime_error(t.name + ": not a whole number of blocks");
    if (target == T_Q8_0 && t.ne[0] % 32) throw std::runtime_error(t.name + ": rows are not a whole number of Q8_0 blocks");
    if (target == T_F32) out_bytes = n * 4;
    else if (target == T_Q8_0) out_bytes = n / 32 * 34;
    else throw std::runtime_error("tensor_convert: target type " + std::to_string(target));
    return n;
}

// Convert element sub-range [elem_off, elem_off + elem_count) of `src_data` into `dst_data` at the matching target offset.
// `elem_off` and `elem_count` must be multiples of max(from.block, target == T_Q8_0 ? 32 : 1).
inline void convert_elements(uint32_t src_type, const uint8_t* src_data, uint32_t target, uint8_t* dst_data,
                             size_t elem_off, size_t elem_count, size_t row_elems, size_t chunk_bytes) {
    if (elem_count == 0) return;
    const TypeInfo from = type_info(src_type);
    const size_t to_block = target == T_Q8_0 ? 32u : 1u;
    const size_t gran = (std::max)((size_t) from.block, to_block);
    const bool simd = chunk_bytes > 0;
    if (!simd) {
        std::vector<float> f(elem_count);
        const uint8_t* sp = src_data + (elem_off / (size_t) from.block) * (size_t) from.bytes;
        dequantize_ex(src_type, sp, elem_count, f.data(), false);
        if (target == T_F32) {
            std::memcpy(dst_data + elem_off * 4, f.data(), elem_count * 4);
        } else {
            quantize_q8_0_ex(f.data(), elem_count, dst_data + (elem_off / 32) * 34, false);
        }
        return;
    }
    const size_t max_floats = (std::max)(gran, chunk_bytes / sizeof(float));
    size_t step = gran;
    if (row_elems >= gran && row_elems % gran == 0 && row_elems <= max_floats) {
        step = (max_floats / row_elems) * row_elems;
    } else {
        step = (max_floats / gran) * gran;
    }
    step = (std::min)(step, elem_count);
    if (target == T_F32) {
        for (size_t pos = 0; pos < elem_count; pos += step) {
            const size_t cur = (std::min)(step, elem_count - pos);
            const uint8_t* sp = src_data + ((elem_off + pos) / (size_t) from.block) * (size_t) from.bytes;
            float* dp = reinterpret_cast<float*>(dst_data + (elem_off + pos) * 4);
            dequantize_ex(src_type, sp, cur, dp, true);
        }
        return;
    }
    std::vector<float> f(step);
    for (size_t pos = 0; pos < elem_count; pos += step) {
        const size_t cur = (std::min)(step, elem_count - pos);
        const uint8_t* sp = src_data + ((elem_off + pos) / (size_t) from.block) * (size_t) from.bytes;
        uint8_t* dp = dst_data + ((elem_off + pos) / 32) * 34;
        dequantize_ex(src_type, sp, cur, f.data(), true);
        quantize_q8_0_ex(f.data(), cur, dp, true);
    }
}

// `t` converted to `target` (Q8_0 or F32) into `out`; the Tensor then points at `out`
inline void convert(Tensor& t, uint32_t target, std::vector<uint8_t>& out) {
    size_t out_bytes = 0;
    const size_t n = validate_convert_size(t, target, out_bytes);
    const size_t chunk_bytes = convert_chunk_bytes();
    out.resize(out_bytes);
    convert_elements(t.type, t.data, target, out.data(), 0, n, (size_t) t.ne[0], chunk_bytes);
    t.type = target;
    t.data = out.data();
    t.nbytes = out.size();
    t.shard = -1;   // not in a GGUF file any more: readers that stage from the file by offset must take the bytes at t.data
    t.offset = 0;
}

// Host-side direct Q8_0 -> Q8S layout splitters (separating 32-byte int8 quants and 2-byte f16 scales without intermediate 34-byte buffers).
inline void q8s_split_blocks(const uint8_t* src, size_t nblk, int8_t* q_dst, uint16_t* d_dst) {
    for (size_t b = 0; b < nblk; ++b) {
        const uint8_t* blk = src + b * 34;
        std::memcpy(d_dst + b, blk, 2);
        std::memcpy(q_dst + b * 32, blk + 2, 32);
    }
}

inline const uint8_t* checked_row_of(const Tensor& t, int r, size_t row_bytes) {
    if (r < 0 || r >= t.nrows())
        throw std::runtime_error(t.name + ": row " + std::to_string(r) + " asked for, it has " + std::to_string(t.nrows()));
    return t.data + (size_t) r * row_bytes;
}

inline void q8s_pack_rows(const Tensor& t, const std::vector<int>& rows, int8_t* q_dst, uint16_t* d_dst) {
    if (t.type != T_Q8_0) throw std::runtime_error(t.name + ": q8s_pack_rows needs Q8_0");
    const size_t rb = t.row_bytes(), rblk = rb / 34;
    for (size_t i = 0; i < rows.size(); ++i) {
        const uint8_t* row = checked_row_of(t, rows[i], rb);
        q8s_split_blocks(row, rblk, q_dst + i * rblk * 32, d_dst + i * rblk);
    }
}

inline void q8s_pack_rows2(const Tensor& t1, const std::vector<int>& r1,
                           const Tensor& t2, const std::vector<int>& r2,
                           int8_t* q_dst, uint16_t* d_dst) {
    if (t1.type != T_Q8_0 || t2.type != T_Q8_0 || t1.ne[0] != t2.ne[0])
        throw std::runtime_error(t1.name + " and " + t2.name + " do not stack as Q8_0");
    const size_t rblk = t1.row_bytes() / 34;
    q8s_pack_rows(t1, r1, q_dst, d_dst);
    q8s_pack_rows(t2, r2, q_dst + r1.size() * rblk * 32, d_dst + r1.size() * rblk);
}

inline void q8s_pack_cols(const Tensor& t, const std::vector<int>& selected_blocks, int8_t* q_dst, uint16_t* d_dst) {
    if (t.type != T_Q8_0) throw std::runtime_error(t.name + ": q8s_pack_cols needs Q8_0");
    const size_t src_row = t.row_bytes(), n_out = (size_t) t.ne[1], rblk = selected_blocks.size();
    for (int b : selected_blocks)
        if (b < 0 || (size_t) (b + 1) * 34 > src_row)
            throw std::runtime_error(t.name + ": block " + std::to_string(b) + " asked for, a row has " + std::to_string(src_row / 34));
    // Collapse contiguous runs of blocks so common slices (range(a, b) or per-head block runs) stream linearly.
    struct Run { size_t src_blk, count; };
    std::vector<Run> runs;
    for (int b : selected_blocks) {
        if (!runs.empty() && runs.back().src_blk + runs.back().count == (size_t) b) ++runs.back().count;
        else runs.push_back(Run{(size_t) b, 1});
    }
    for (size_t r = 0; r < n_out; ++r) {
        const uint8_t* row = t.data + r * src_row;
        int8_t* qr = q_dst + r * rblk * 32;
        uint16_t* dr = d_dst + r * rblk;
        size_t off = 0;
        for (const Run& run : runs) {
            q8s_split_blocks(row + run.src_blk * 34, run.count, qr + off * 32, dr + off);
            off += run.count;
        }
    }
}

// Strata's Q2_0 (64 values in 18 bytes: f16 d, two bits per value, value j in byte j / 4 at bit 2 (j % 4), meaning (code - 1) * d) as two
// Q4_0 blocks (32 values in 18 bytes: f16 d, nibble i of the low half = value i, of the high half = value i + 16, meaning (nibble - 8) * d).
// Lossless: nibble = code + 7 gives (code + 7 - 8) * d, the same product. The engine's Q4_0 kernels then read it (the draft layer's
// experts.bin goes the same way, model.cpp Mtp::experts). Twice the bytes.
inline void repack_q2_0_to_q4_0(Tensor& t, std::vector<uint8_t>& out) {
    if (t.ne[0] % 64) throw std::runtime_error(t.name + ": rows are not a whole number of Q2_0 blocks");
    const size_t nb = t.nbytes / 18;
    out.resize(nb * 36);
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* in = t.data + b * 18;
        auto code = [&](int j) { return (in[2 + j / 4] >> (2 * (j % 4))) & 3; };
        for (int h = 0; h < 2; ++h) {
            uint8_t* o = out.data() + (2 * b + (size_t) h) * 18;
            o[0] = in[0];
            o[1] = in[1];
            for (int i = 0; i < 16; ++i) o[2 + i] = (uint8_t) ((code(32 * h + i) + 7) | ((code(32 * h + 16 + i) + 7) << 4));
        }
    }
    t.type = T_Q4_0;
    t.data = out.data();
    t.nbytes = out.size();
    t.shard = -1;
    t.offset = 0;
}

inline void repack_small_iq_to_q4_0(Tensor& t, uint32_t expected, std::vector<uint8_t>& out) {
    size_t stride;
    switch (expected) {
        case T_IQ1_M: stride = 56; break;
        case T_IQ2_XXS: stride = 66; break;
        case T_IQ2_XS: stride = 74; break;
        default: throw std::runtime_error(t.name + ": unsupported routed IQ repack");
    }
    if (t.type != expected || t.ne[0] % 256 || t.nbytes % stride)
        throw std::runtime_error(t.name + ": invalid routed IQ tensor");
    const size_t blocks = t.nbytes / stride;
    if (blocks > out.max_size() / 144) throw std::length_error("routed IQ tensor too large");
    out.resize(blocks * 144);
    for (size_t b = 0; b < blocks; ++b) {
        float f[256];
        dequantize(expected, t.data + b*stride, 256, f);
        for (int g = 0; g < 8; ++g) {
            const float* x = f + 32*g;
            float peak = 0;
            for (int j = 0; j < 32; ++j) peak = std::fmax(peak, std::fabs(x[j]));
            const uint16_t h = f2h(peak / 7.f);
            const float d = h2f(h);
            if (!std::isfinite(x[0]) || !std::isfinite(d)) throw std::runtime_error(t.name + ": nonfinite Q4 scale");
            auto nibble = [&](float v) {
                return d ? (int)std::max(-8L, std::min(7L, std::lround(v / d))) + 8 : 8;
            };
            auto* dst = out.data() + (b*8 + g)*18;
            std::memcpy(dst, &h, 2);
            for (int j = 0; j < 16; ++j) dst[2+j] = nibble(x[j]) | (nibble(x[16+j]) << 4);
        }
    }
    t.type = T_Q4_0;
    t.nbytes = out.size();
    t.data = out.data();
    t.shard = -1;
    t.offset = 0;
}
inline void repack_iq2_xxs_to_q4_0(Tensor& t, std::vector<uint8_t>& out) { repack_small_iq_to_q4_0(t, T_IQ2_XXS, out); }
inline void repack_iq2_xs_to_q4_0(Tensor& t, std::vector<uint8_t>& out) { repack_small_iq_to_q4_0(t, T_IQ2_XS, out); }

#if !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75 && !FNX_HIP
// Rows are independent, so both prefill slices and mixed GDN projections can
// address them directly. Each 16-byte vector holds 2/4 consecutive groups of
// 16 indices; Q3 adds one more plane (eight groups/vector). Within a group,
// bytes 0..3 and 4..7 interleave even and odd elements, likewise for 8..15.
enum class DenseMode { off, native, exact };

inline DenseMode dense_mode(uint32_t type) {
    if (type == T_Q4_K || type == T_Q5_K || type == T_Q6_K)
        return env_flag("FNX_DENSE_COMPACT_QK") ? DenseMode::exact : DenseMode::off;
    if (env_flag("FNX_DENSE_Q8_COMPACT_V2") &&
        (type == T_Q3_K || type == T_IQ4_XS || type == T_Q2_0 || type == T_IQ3_XXS)) return DenseMode::exact;
    if (type != T_Q3_K && type != T_IQ4_XS && type != T_Q2_0) return DenseMode::off;
    if (env_flag("FNX_DENSE_Q8_COMPACT")) return DenseMode::exact;
    if (type != T_Q2_0 && env_flag("FNX_DENSE_IMMA_LOWQ")) return DenseMode::native;
    return DenseMode::off;
}

struct DensePack {
    using Table = std::array<uint8_t,64>;
    std::vector<uint32_t> slots;
    std::vector<uint8_t> tables, data;
    const uint32_t type;
    const int cols, bits, width, entries;
    const bool exact;
    const bool simd;
    const size_t codes, stride;

    DensePack(uint32_t q, int n, DenseMode mode)
        : type(q), cols(n), bits(q==T_Q2_0 ? 2 : q==T_Q3_K ? 3 : q==T_Q5_K ? 5 : q==T_Q6_K ? 6 : 4),
          width(bits==3 || bits==6 ? 16 : 32), entries(1<<bits),
          exact(mode==DenseMode::exact),
          simd((q==T_Q4_K || q==T_Q5_K || q==T_Q6_K) && env_int("FNX_DENSE_PACK_SIMD",1) && has_avx2_f16c()),
          codes(size_t(n)*bits/8),
          stride((codes + (exact ? n/16 + 2*n/width : n/128 + n/width) + 15) & ~size_t(15)) {
        if (n<=0 || n%256 || mode==DenseMode::off ||
            (q!=T_Q3_K && q!=T_IQ4_XS && !(exact && (q==T_Q2_0 || q==T_Q4_K || q==T_Q5_K ||
                                                    q==T_Q6_K || q==T_IQ3_XXS))))
            throw std::runtime_error("unsupported compact dense shape or format");
    }

    // IDs occupy all 16 bits. Keep a separate empty sentinel and at least
    // half the probe array free, even for a completely full dictionary.
    uint32_t bucket(const uint8_t* lut) const {
        uint64_t h = 0;
        for (int i=0; i<entries; i+=4) {
            uint32_t word;
            std::memcpy(&word,lut+i,4);
            h = (h ^ word)*0x9e3779b97f4a7c15ull;
        }
        return uint32_t(h >> 47);
    }

    bool intern(const uint8_t* lut, uint8_t* dest) {
        if (slots.empty()) slots.resize(1<<17);
        uint32_t pos = bucket(lut);
        while (slots[pos] && std::memcmp(tables.data()+(slots[pos]-1)*entries,lut,entries))
            pos = (pos+1) & ((1<<17)-1);
        if (!slots[pos]) {
            if (tables.size() == 65536u*entries) return false;
            tables.insert(tables.end(),lut,lut+entries);
            slots[pos] = uint32_t(tables.size()/entries);
        }
        const uint16_t id = uint16_t(slots[pos]-1);
        std::memcpy(dest,&id,2);
        return true;
    }

#if FNX_CONV_X86_SIMD
    // Complete 16 entries at a time. The caller still overwrites every
    // observed entry with the reference byte, including rounding ties.
    FNX_CONV_AVX2_TARGET static void affine_palette(uint8_t* dest, int n, float unit, float bias, float inv) {
        const auto scale=_mm256_set1_ps(unit), off=_mm256_set1_ps(bias), id=_mm256_set1_ps(inv);
        const auto base=_mm256_setr_ps(0,1,2,3,4,5,6,7);
        for (int j=0; j<n; j+=16) {
            const auto x=_mm256_add_ps(base,_mm256_set1_ps(float(j-(n==64 ? 32 : 0))));
            const auto y=_mm256_add_ps(x,_mm256_set1_ps(8));
            auto lo=_mm256_mul_ps(_mm256_sub_ps(_mm256_mul_ps(x,scale),off),id);
            auto hi=_mm256_mul_ps(_mm256_sub_ps(_mm256_mul_ps(y,scale),off),id);
            const auto mn=_mm256_set1_ps(-127), mx=_mm256_set1_ps(127);
            const auto q0=lround_avx2(_mm256_min_ps(mx,_mm256_max_ps(mn,lo)));
            const auto q1=lround_avx2(_mm256_min_ps(mx,_mm256_max_ps(mn,hi)));
            const auto q=_mm256_permute4x64_epi64(_mm256_packs_epi32(q0,q1),0xd8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dest+j),
                _mm_packs_epi16(_mm256_castsi256_si128(q),_mm256_extracti128_si256(q,1)));
        }
    }
#endif

    bool pack_row(const uint8_t* src, uint8_t* row) {
        switch (type) {
            case T_Q4_K: return pack_codes<4>(src,row);
            case T_Q5_K: return pack_codes<5>(src,row);
            case T_Q6_K: return pack_codes<6>(src,row);
            default: return pack_codes<0>(src,row);
        }
    }

    template<int K>
    bool pack_codes(const uint8_t* src, uint8_t* row) {
        const int bits=K ? K : this->bits;
        const int width=K ? (K==6 ? 16 : 32) : this->width;
        const int entries=1<<bits;
        auto* d = row+codes;
        auto* scales = d+(exact ? cols/16 : cols/128);
        const auto ti = type_info(type);
        const int bytes = ti.bytes*(256/ti.block);
        for (int k=0; k<cols; k+=256, src+=bytes) {
            float x[256];
            uint8_t q8[8*34];
            if (exact) {
                dequantize(type,src,256,x);
                quantize_q8_0(x,256,q8);
            } else std::memcpy(d+k/128,src+(bits==3 ? 108 : 0),2);
            auto half_at = [&](int offset) {
                uint16_t h;
                std::memcpy(&h,src+offset,2);
                return h2f(h);
            };
            const float base=K ? half_at(K==6 ? 208 : 0) : 0;
            [[maybe_unused]] const float minimum=K==4 || K==5 ? half_at(2) : 0;
            for (int i=0; i<256; i+=width) {
                const int g=i/width, b=i/32, group=(k+i)/width;
                int scale=1;
                if (bits==3)
                    scale=((src[96+g%8] >> (4*(g/8))) & 15) + 16*((src[104+g%4] >> (2*(g/4))) & 3) - 32;
                if (!K && type==T_IQ4_XS)
                    scale=((src[4+g/2] >> (4*(g%2))) & 15) + 16*((src[2+g/4] >> (2*(g%4))) & 3) - 32;
                Table lut{};
                if (!exact) scales[group]=uint8_t(scale);
                else {
                    std::memcpy(d+(k+i)/32*2,q8+b*34,2);
                    // Complete missing codes to share palettes across different subsets.
                    // The reference quantizer below wins for every used code, including ties.
                    float peak=0;
                    for (int j=0; j<32; ++j) peak=std::max(peak,std::fabs(x[b*32+j]));
                    const float inv=peak ? 1.f/(peak/127.f) : 0.f;
                    float unit=0, bias=0;
                    if constexpr (K==4 || K==5) {
                        uint8_t sc,mn;
                        scale_min_k4(b,src+4,sc,mn);
                        unit=base*sc;
                        bias=minimum*mn;
                    } else if (bits==6) unit=base*int8_t(src[192+g]);
                    else if (type!=T_IQ3_XXS) unit=half_at(bits==3 ? 108 : bits==2 ? i/64*18 : 0)*scale;
#if FNX_CONV_X86_SIMD
                    if (K && simd) affine_palette(lut.data(),entries,unit,bias,inv);
                    else
#endif
                    for (int j=0; j<entries; ++j) {
                        const int v=!K && type==T_IQ4_XS ? kvalues_iq4nl()[j] :
                                    j-(bits==3 ? 4 : bits==2 ? 1 : bits==6 ? 32 : 0);
                        lut[j]=uint8_t(std::lround(std::clamp((unit*v-bias)*inv,-127.f,127.f)));
                    }
                }
                for (int j=0; j<width; ++j) {
                    const int l=i+j, a=l%32;
                    int v;
                    if (bits==3)
                        v=((src[32+l/128*32+a] >> (2*(b%4))) & 3) | (((src[a] >> b) & 1) << 2);
                    else if (!K && type==T_IQ4_XS) v=(src[8+b*16+j%16] >> (4*(j/16))) & 15;
                    else if (bits==2) v=(src[l/64*18+2+l%64/4] >> (2*(l%4))) & 3;
                    else if (bits==6)
                        v=((src[l/128*64+(b%2)*32+a] >> (4*((b/2)%2))) & 15) |
                          (((src[128+l/128*32+a] >> (2*(b%4))) & 3)<<4);
                    else if (!K && type==T_IQ3_XXS) {
                        const int mag=(iq3xxs_grid[src[2+l/4]] >> (8*(l%4))) & 255;
                        v=(mag>>3) | (x[l]<0 ? 8 : 0);
                    } else {
                        v=(src[(bits==4 ? 16 : 48)+b/2*32+a] >> (4*(b%2))) & 15;
                        if (bits==5) v|=((src[16+a]>>b)&1)<<4;
                    }
                    const int h=(k+l)/16, z=(j&8)+(j&1)*4+(j%8)/2;
                    if (bits>=4) row[h/2*16+z] |= (v&15) << (4*(h%2));
                    else row[h/4*16+z] |= (v&3) << (2*(h%4));
                    if (bits==3) row[cols/4+h/8*16+z] |= (v>>2) << (h%8);
                    if (bits==5) row[cols/2+h/8*16+z] |= (v>>4) << (h%8);
                    if (bits==6) row[cols/2+h/4*16+z] |= (v>>4) << (2*(h%4));
                    if (exact) lut[v]=q8[b*34+2+a];
                }
                if (exact && !intern(lut.data(),scales+group*2)) return false;
            }
        }
        return true;
    }

    size_t prefix() const { return (tables.size()+15) & ~size_t(15); }
    size_t bytes() const { return prefix()+data.size(); }

    bool slice(const Tensor& t, const std::vector<int>& indices, bool columns) {
        const auto ti = type_info(type);
        const size_t rb = t.row_bytes();
        if (t.type != type || t.ne[0] % ti.block ||
            (columns ? int(indices.size()*32) : t.ne[0]) != cols)
            throw std::runtime_error(t.name + ": invalid compact dense slice");
        const int step=ti.block/32;
        if (columns) {
            for (int i=0; i<cols/32; ++i)
                if (indices[i]<0 || indices[i]>=t.ne[0]/32 || indices[i]!=indices[i-i%step]+i%step || indices[i]%step!=i%step)
                    throw std::runtime_error(t.name + ": split compact dense block");
        }
        const int rows=columns ? int(t.ne[1]) : int(indices.size());
        const size_t first=data.size();
        data.resize(first+rows*stride);
        auto range = [&](DensePack& pack,int begin,int end) {
            std::vector<uint8_t> buf(columns ? cols/ti.block*ti.bytes : 0);
            for (int r=begin; r<end; ++r) {
                const auto* src=checked_row_of(t,columns ? r : indices[r],rb);
                if (columns) {
                    for (int i=0; i<cols/32; i+=step)
                        std::memcpy(buf.data()+i/step*ti.bytes,src+indices[i]/step*ti.bytes,ti.bytes);
                    src=buf.data();
                }
                if (!pack.pack_row(src,data.data()+first+r*stride)) return false;
            }
            return true;
        };
        const int limit=int(std::clamp<long long>(env_int("FNX_DENSE_PACK_THREADS",
            env_flag("FNX_DENSE_Q8_COMPACT_V2") || env_flag("FNX_DENSE_COMPACT_QK") ? 8 : 1),1,32));
        const int workers=std::min(limit,rows/32);
        if (!exact || workers<2) return range(*this,0,rows);
        // Private probe arrays avoid per-group locks. Merge in row order so
        // both dictionary numbering and packed bytes are schedule-independent.
        std::vector<DensePack> shards;
        shards.reserve(workers);
        for (int i=0; i<workers; ++i) shards.emplace_back(type,cols,DenseMode::exact);
        std::vector<std::future<bool>> jobs;
        for (int i=0; i<workers; ++i)
            jobs.push_back(std::async(std::launch::async,[&,i] {
                return range(shards[i],rows*i/workers,rows*(i+1)/workers);
            }));
        for (int i=0; i<workers; ++i) {
            if (!jobs[i].get()) return false;
            const auto& local=shards[i].tables;
            std::vector<uint16_t> ids(local.size()/entries);
            for (size_t j=0; j<ids.size(); ++j)
                if (!intern(local.data()+j*entries,reinterpret_cast<uint8_t*>(&ids[j]))) return false;
            for (int r=rows*i/workers; r<rows*(i+1)/workers; ++r) {
                auto* dst=data.data()+first+r*stride+codes+cols/16;
                for (int j=0; j<cols/width; ++j) {
                    uint16_t id;
                    std::memcpy(&id,dst+2*j,2);
                    std::memcpy(dst+2*j,&ids[id],2);
                }
            }
        }
        return true;
    }
};
#endif

}  // namespace conv
#if !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75 && !FNX_HIP
struct CardW;
size_t dense_vram_bytes(const CardW& card);
size_t dense_residency_credit(const CardW& card);
#endif
}  // namespace fnx

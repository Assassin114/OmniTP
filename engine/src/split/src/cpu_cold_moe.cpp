#include "cpu_cold_moe.hpp"
#include "env.hpp"
#include "pf_cpu_cold.cuh"
#include "tensor_convert.hpp"
#include <chrono>
#include <cstdio>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#if defined(__AVX2__) || defined(_MSC_VER) && defined(_M_X64)
#include <immintrin.h>
#endif

namespace fnx {
namespace {
float half(uint16_t bits) {
#if defined(__AVX2__) && (defined(_MSC_VER) || defined(__F16C__))
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
#else
  return conv::h2f(bits);
#endif
}
uint16_t u16(const uint8_t *p) {
  uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}
uint32_t u32(const uint8_t *p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}
int dot32(const int8_t *w, const int8_t *x, bool vectorize) {
#if defined(__AVX2__)
  if (vectorize) {
    auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w));
    auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x));
    // Activation codes are in [-127,127], so changing their sign is exact.
    auto pairs =
        _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(b, a));
    auto v = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    auto s = _mm_add_epi32(_mm256_castsi256_si128(v),
                           _mm256_extracti128_si256(v, 1));
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(s, s));
  }
#endif
  int sum = 0;
  for (int i = 0; i < 32; ++i)
    sum += w[i] * x[i];
  return sum;
}
void pause_worker() {
#if defined(__AVX2__) || defined(_M_X64)
  _mm_pause();
#else
  std::this_thread::yield();
#endif
}
// Mapped system-scope words have one writer each. Use acquire/release host
// operations on their naturally aligned storage (the GPU accesses the same
// 32-bit ABI).
unsigned acquire(unsigned *p) {
#ifdef _MSC_VER
  return __iso_volatile_load32(reinterpret_cast<volatile int *>(p));
#else
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}
void release(unsigned *p, unsigned value) {
#ifdef _MSC_VER
  _InterlockedExchange(reinterpret_cast<volatile long *>(p), value);
#else
  __atomic_store_n(p, value, __ATOMIC_RELEASE);
#endif
}
} // namespace
bool cold_type_supported(int t) {
  switch (t) {
  case T_Q4_K:
  case T_Q5_K:
  case T_Q5_1:
  case T_Q8_0:
  case T_Q4_0:
  case T_Q6_K:
  case T_Q5_0:
  case T_IQ4_XS:
  case T_IQ4_NL:
  case T_IQ3_S:
  case T_Q2_0:
  case T_IQ2_XS:
  case T_IQ2_XXS:
  case T_IQ3_XXS:
  case T_IQ2_S:
    return true;
  default:
    return false;
  }
}
namespace {
ColdQ8 expand(const ColdWire &wire) {
  ColdQ8 a{};
  static_cast<ColdWire &>(a) = wire;
  for (int i = 0; i < 32; ++i)
    a.qsum[i / 16] += a.q[i];
  a.qsum32 = a.qsum[0] + a.qsum[1];
  return a;
}

#if defined(__AVX2__)
__m256i load32(const void *p) {
  return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
}
__m256i nibbles(const uint8_t *p) {
  auto v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
  return _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(v, 4), v),
                          _mm256_set1_epi8(15));
}
// The mask after the word shift also removes bits from adjacent bytes.
template <int Type> __m256i unpack(const uint8_t *p, int g, unsigned aux) {
  const auto mask = _mm256_set1_epi8(15);
  if constexpr (Type == T_Q4_K || Type == T_Q5_K) {
    auto v = load32(p + (Type == T_Q5_K ? 48 : 16) + 32 * (g / 2));
    v = _mm256_and_si256((g & 1) ? _mm256_srli_epi16(v, 4) : v, mask);
    if constexpr (Type == T_Q5_K) {
      auto hi = _mm256_srl_epi16(load32(p + 16), _mm_cvtsi32_si128(g));
      v = _mm256_or_si256(
          v, _mm256_slli_epi16(_mm256_and_si256(hi, _mm256_set1_epi8(1)), 4));
    }
    return v;
  } else if constexpr (Type == T_Q6_K) {
    auto lo = load32(p + 64 * (g / 4) + 32 * (g & 1));
    lo = _mm256_and_si256((g & 2) ? _mm256_srli_epi16(lo, 4) : lo, mask);
    auto hi = _mm256_srl_epi16(load32(p + 128 + 32 * (g / 4)),
                               _mm_cvtsi32_si128(2 * (g % 4)));
    return _mm256_or_si256(
        lo, _mm256_slli_epi16(_mm256_and_si256(hi, _mm256_set1_epi8(3)), 4));
  } else if constexpr (Type == T_IQ4_XS) {
    auto table = _mm_loadu_si128(
        reinterpret_cast<const __m128i *>(conv::kvalues_iq4nl()));
    return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(table),
                               nibbles(p + 8 + 16 * g));
  } else {
    static_assert(Type == T_IQ3_XXS);
    auto idx = _mm256_cvtepu8_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p + 2 + 8 * g)));
    auto mag = _mm256_i32gather_epi32(
        reinterpret_cast<const int *>(iq3xxs_grid), idx, 4);
    // Broadcast each byte's eight sign bits to its own group of eight codes.
    auto signs = _mm256_set_epi64x(
        ksigns_iq2xs[(aux >> 21) & 127], ksigns_iq2xs[(aux >> 14) & 127],
        ksigns_iq2xs[(aux >> 7) & 127], ksigns_iq2xs[aux & 127]);
    signs =
        _mm256_shuffle_epi8(signs, _mm256_set_epi64x(0x0808080808080808LL, 0,
                                                     0x0808080808080808LL, 0));
    auto bits = _mm256_set1_epi64x(0x8040201008040201ULL);
    auto neg = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bits), bits);
    return _mm256_sub_epi8(_mm256_xor_si256(mag, neg), neg);
  }
}

__m256i unpack_q51(const uint8_t *p) {
  const auto high = _mm256_set1_epi32(int(u32(p + 4)));
  const auto bytes = _mm256_shuffle_epi8(high, _mm256_set_epi64x(
      0x0303030303030303LL, 0x0202020202020202LL, 0x0101010101010101LL, 0));
  const auto bits = _mm256_set1_epi64x(0x8040201008040201ULL);
  const auto set = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bits), bits);
  return _mm256_or_si256(nibbles(p + 8), _mm256_and_si256(set, _mm256_set1_epi8(16)));
}
int reduce4(__m128i v) {
  v = _mm_hadd_epi32(v, v);
  return _mm_cvtsi128_si32(_mm_hadd_epi32(v, v));
}
template <bool Signed> __m256i products(__m256i w, const ColdQ8 &a) {
  auto x = load32(a.q);
  // Codes have magnitude <= 127, so the pairwise sum cannot saturate.
  if constexpr (Signed) {
    x = _mm256_sign_epi8(x, w);
    w = _mm256_abs_epi8(w);
  }
  return _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), _mm256_set1_epi16(1));
}
#endif

template <int Type>
void block_dot(const uint8_t *p, const ColdQ8 *const *x, int offset, int n,
               float *out, bool vec) {
  const float d = half(u16(p + (Type == T_Q6_K ? 208 : 0)));
  const float m = (Type == T_Q4_K || Type == T_Q5_K) ? half(u16(p + 2)) : 0;
  for (int g = 0; g < 8; ++g) {
    uint8_t sc = 0, mn = 0;
    int scale = 0;
    const unsigned aux = Type == T_IQ3_XXS ? u32(p + 66 + 4 * g) : 0;
    if constexpr (Type == T_Q4_K || Type == T_Q5_K)
      conv::scale_min_k4(g, p + 4, sc, mn);
    if constexpr (Type == T_IQ4_XS)
      scale = (((p[4 + g / 2] >> (4 * (g % 2))) & 15) |
               (((u16(p + 2) >> (2 * g)) & 3) << 4)) -
              32;
    int8_t w[32];
#if defined(__AVX2__)
    __m256i v{};
    if (vec)
      v = unpack<Type>(p, g, aux);
    else
#endif
      for (int i = 0; i < 32; ++i) {
        if constexpr (Type == T_Q4_K || Type == T_Q5_K) {
          const auto *q = p + (Type == T_Q5_K ? 48 : 16) + 32 * (g / 2);
          w[i] = ((q[i] >> (4 * (g % 2))) & 15) +
                 (Type == T_Q5_K ? ((p[16 + i] >> g) & 1) * 16 : 0);
        } else if constexpr (Type == T_Q6_K) {
          w[i] =
              ((p[64 * (g / 4) + 32 * (g % 2) + i] >> (g & 2 ? 4 : 0)) & 15) |
              (((p[128 + 32 * (g / 4) + i] >> (2 * (g % 4))) & 3) << 4);
        } else if constexpr (Type == T_IQ4_XS) {
          w[i] =
              conv::kvalues_iq4nl()[(p[8 + 16 * g + i % 16] >> (4 * (i / 16))) &
                                    15];
        } else {
          const int code =
              (iq3xxs_grid[p[2 + 8 * g + i / 4]] >> (8 * (i % 4))) & 255;
          w[i] = ((ksigns_iq2xs[(aux >> (7 * (i / 8))) & 127] >> (i % 8)) & 1)
                     ? -code
                     : code;
        }
      }
    for (int t = 0; t < n; ++t) {
      const auto &a = x[t][offset + g];
      int lo = 0, hi = 0;
#if defined(__AVX2__)
      if (vec) {
        constexpr bool signed_weights = Type == T_IQ4_XS || Type == T_IQ3_XXS;
        auto z = products<signed_weights>(v, a);
        auto l = _mm256_castsi256_si128(z), h = _mm256_extracti128_si256(z, 1);
        if constexpr (Type == T_Q6_K) {
          lo = reduce4(l);
          hi = reduce4(h);
        } else
          lo = reduce4(_mm_add_epi32(l, h));
      } else
#endif
        for (int i = 0; i < 16; ++i) {
          lo += w[i] * a.q[i];
          hi += w[i + 16] * a.q[i + 16];
        }
      int dot = lo + hi;
      if constexpr (Type == T_Q4_K || Type == T_Q5_K) {
        out[t] += half(a.d) * (d * sc * dot - m * mn * a.qsum32);
      } else if constexpr (Type == T_Q6_K) {
        const auto *s = reinterpret_cast<const int8_t *>(p + 192 + 2 * g);
        dot = s[0] * (lo - 32 * a.qsum[0]) + s[1] * (hi - 32 * a.qsum[1]);
        out[t] += d * half(a.d) * dot;
      } else if constexpr (Type == T_IQ3_XXS) {
        out[t] += d * half(a.d) * ((int(aux >> 28) * dot + dot / 2) / 2);
      } else
        out[t] += d * scale * half(a.d) * dot;
    }
  }
}
} // namespace

namespace {
#if defined(__AVX2__) && (defined(_MSC_VER) || (defined(__F16C__) && defined(__FMA__)))
#define FNX_HALF_SIMD 1
inline uint16_t to_half(float v) {
  return uint16_t(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(v), 0), 0));
}
inline float rounded(float v) { return half(to_half(v)); }

// One activation block feeds four output rows. In MMA mode round each
// subscale and each reconstructed weight to half before the FP32 dot.
template<int Type, bool MMA>
void dot4(const char* row, size_t stride, const void* input, int cols, float* out) {
  constexpr bool k = Type == T_Q4_K || Type == T_Q5_K;
  constexpr int bytes = Type == T_Q4_K ? 144 : Type == T_Q5_K ? 176 : Type == T_Q5_1 ? 24 : 34;
  __m256 acc[4] = {};
  std::fill_n(out, 4, 0.f);
  for (int b = 0; b < cols / 32; ++b) {
    const auto* base = reinterpret_cast<const uint8_t*>(row) + (k ? b / 8 : b) * bytes;
    const int g = b % 8;
    __m256 x[4];
    if constexpr (MMA) {
      const auto* a = static_cast<const uint16_t*>(input) + b * 32;
      for (int i = 0; i < 4; ++i)
        x[i] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 8*i)));
    }
    for (int r = 0; r < 4; ++r) {
      const auto* p = base + r * stride;
      const float d = half(u16(p));
      const float m = Type == T_Q8_0 ? 0 : half(u16(p+2));
      uint8_t sc = 1, mn = 1;
      __m256i q;
      if constexpr (k) {
        conv::scale_min_k4(g, p+4, sc, mn);
        q = unpack<Type>(p, g, 0);
      } else if constexpr (Type == T_Q5_1) q = unpack_q51(p);
      else q = load32(p+2);
      if constexpr (MMA) {
        const auto scale = _mm256_set1_ps(k ? rounded(d*sc) : d);
        const auto bias = _mm256_set1_ps(k ? rounded(-m*mn) : m);
        for (int i = 0; i < 4; ++i) {
          const auto v = _mm256_castsi256_si128(q);
          const auto codes = Type == T_Q8_0 ? _mm256_cvtepi8_epi32(v) : _mm256_cvtepu8_epi32(v);
          const auto w = _mm256_fmadd_ps(_mm256_cvtepi32_ps(codes), scale, bias);
          acc[r] = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_cvtps_ph(w, 0)), x[i], acc[r]);
          q = _mm256_permute4x64_epi64(q, _MM_SHUFFLE(0,3,2,1));
        }
      } else {
        const auto& a = static_cast<const ColdQ8*>(input)[b];
        auto prod = products<Type == T_Q8_0>(q, a);
        int dot = reduce4(_mm_add_epi32(_mm256_castsi256_si128(prod), _mm256_extracti128_si256(prod, 1)));
        if constexpr (k) out[r] += half(a.d) * (d * sc * dot - m * mn * a.qsum32);
        else if constexpr (Type == T_Q5_1) out[r] += rounded(d * half(a.d)) * dot + rounded(m * half(a.sum));
        else out[r] += d * half(a.d) * dot;
      }
    }
  }
  if constexpr (MMA) {
    for (int r = 0; r < 4; ++r) {
      auto v = _mm_add_ps(_mm256_castps256_ps128(acc[r]), _mm256_extractf128_ps(acc[r], 1));
      v = _mm_hadd_ps(v,v);
      out[r] = _mm_cvtss_f32(_mm_hadd_ps(v,v));
    }
  }
}
#else
#define FNX_HALF_SIMD 0
inline uint16_t to_half(float v) { return conv::f2h(v); }
#endif
template<bool MMA>
void run4(int type, const char* row, size_t stride, const void* x, int cols, float* out) {
#if FNX_HALF_SIMD
  switch (type) {
    case T_Q4_K: return dot4<T_Q4_K,MMA>(row,stride,x,cols,out);
    case T_Q5_K: return dot4<T_Q5_K,MMA>(row,stride,x,cols,out);
    case T_Q5_1: return dot4<T_Q5_1,MMA>(row,stride,x,cols,out);
    case T_Q8_0: return dot4<T_Q8_0,MMA>(row,stride,x,cols,out);
  }
#endif
  if constexpr (MMA) throw std::invalid_argument("unsupported CPU half dot");
  else for (int i = 0; i < 4; ++i)
    out[i] = cold_dot(type, row+i*stride, static_cast<const ColdQ8*>(x), cols);
}
} // namespace
void cold_half_dot4(int type, const char* row, size_t stride, const uint16_t* x, int cols, float* out) {
  run4<true>(type,row,stride,x,cols,out);
}
void cold_decode_dot4(int type, const char* row, size_t stride, const ColdQ8* x, int cols, float* out) {
  run4<false>(type,row,stride,x,cols,out);
}

ColdQ8 cold_quantize(const float *x) {
  ColdWire out{};
  float sum[32], peak = 0;
  for (int i = 0; i < 32; ++i) {
    sum[i] = x[i];
    peak = std::max(peak, std::abs(x[i]));
  }
  for (int offset = 16; offset; offset /= 2)
    for (int i = 0; i < offset; ++i)
      sum[i] += sum[i + offset];
  float d = peak / 127.f;
  out.d = conv::f2h(d);
  out.sum = conv::f2h(sum[0]);
  for (int i = 0; i < 32; ++i)
    out.q[i] = d ? static_cast<int8_t>(std::round(x[i] / d)) : 0;
  return expand(out);
}
bool cold_avx2() {
#ifdef __AVX2__
  return true;
#else
  return false;
#endif
}
ColdMode cold_mode(const char *s) {
#if !FNX_Q4_35B && !FNX_27B
  if (!s && env_int("FNX_CPU_COLD_HYBRID_MAX", 0) > 0)
    return ColdMode::on;
#endif
  if (!s || !std::strcmp(s, "0"))
    return ColdMode::off;
  if (!std::strcmp(s, "1"))
    return ColdMode::on;
  if (!std::strcmp(s, "auto"))
    return ColdMode::automatic;
  throw std::invalid_argument("FNX_CPU_COLD_MOE: expected auto, 0 or 1");
}

void cold_dot_batch(int type, const char *row, const ColdQ8 *const *x, int cols,
                    int n, float *out, bool vec) {
  const auto *p = reinterpret_cast<const uint8_t *>(row);
  std::fill_n(out, n, 0.f);
  for (int col = 0; col < cols;) {
    const int b = col / 32;
    switch (type) {
    case T_Q4_K:
      block_dot<T_Q4_K>(p, x, b, n, out, vec);
      p += 144;
      col += 256;
      continue;
    case T_Q5_K:
      block_dot<T_Q5_K>(p, x, b, n, out, vec);
      p += 176;
      col += 256;
      continue;
    case T_Q6_K:
      block_dot<T_Q6_K>(p, x, b, n, out, vec);
      p += 210;
      col += 256;
      continue;
    case T_IQ3_XXS:
      block_dot<T_IQ3_XXS>(p, x, b, n, out, vec);
      p += 98;
      col += 256;
      continue;
    case T_IQ4_XS:
      block_dot<T_IQ4_XS>(p, x, b, n, out, vec);
      p += 136;
      col += 256;
      continue;
    }
    if (type == T_Q8_0 || type == T_Q5_1 || type == T_Q4_0) {
      const bool five = type == T_Q5_1;
      const float d = half(u16(p));
      int8_t w[32];
      if (type == T_Q8_0)
        std::memcpy(w, p + 2, 32);
      else {
        const unsigned high = five ? u32(p + 4) : 0;
        for (int i = 0; i < 32; ++i)
          w[i] = ((p[(five ? 8 : 2) + i % 16] >> (4 * (i / 16))) & 15) +
                 16 * ((high >> i) & 1);
      }
      for (int t = 0; t < n; ++t) {
        const auto &a = x[t][b];
        const int dot = dot32(w, a.q, vec);
        if (five)
          out[t] += half(conv::f2h(d * half(a.d))) * dot +
                    half(conv::f2h(half(u16(p + 2)) * half(a.sum)));
        else if (type == T_Q4_0)
          out[t] += d * (half(a.d) * dot - 8.f * half(a.sum));
        else
          out[t] += d * half(a.d) * dot;
      }
      col += 32;
      p += five ? 24 : type == T_Q8_0 ? 34 : 18;
    } else if (type == T_IQ2_S) {
      for (int g = 0; g < 8; ++g) {
        int8_t w[32];
        for (int k = 0; k < 4; ++k) {
          unsigned signs = p[34 + 4 * g + k];
          uint64_t grid =
              iq2s_grid[p[2 + 4 * g + k] | (((p[66 + g] >> (2 * k)) & 3) << 8)];
          for (int i = 0; i < 8; ++i) {
            int code = (grid >> (8 * i)) & 255;
            w[8 * k + i] = (signs >> i) & 1 ? -code : code;
          }
        }
        for (int t = 0; t < n; ++t) {
          const auto &a = x[t][b + g];
          int dots[2]{};
          for (int i = 0; i < 32; ++i)
            dots[i / 16] += w[i] * a.q[i];
          const int value =
              ((p[74 + g] & 15) * dots[0] + (p[74 + g] >> 4) * dots[1] +
               (dots[0] + dots[1]) / 2) /
              4;
          out[t] += half(u16(p)) * half(a.d) * value;
        }
      }
      col += 256;
      p += 82;
    } else {
      const int block = type == T_Q2_0                       ? 64
                        : type == T_IQ4_NL || type == T_Q5_0 ? 32
                                                             : 256;
      int bytes = 0;
      switch (type) {
      case T_Q2_0:
      case T_IQ4_NL:
        bytes = 18;
        break;
      case T_Q5_0:
        bytes = 22;
        break;
      case T_IQ3_S:
        bytes = 110;
        break;
      case T_IQ2_XS:
        bytes = 74;
        break;
      case T_IQ2_XXS:
        bytes = 66;
        break;
      default:
        throw std::invalid_argument("unknown cold weight type");
      }
      const TypeInfo info{block, bytes};
      float decoded[256];
      conv::dequantize(type, p, info.block, decoded);
      for (int g = 0; g < info.block / 32; ++g) {
        for (int t = 0; t < n; ++t) {
          float dot = 0;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
          if (vec) {
            auto acc = _mm256_setzero_ps();
            for (int j = 0; j < 32; j += 8) {
              auto bytes = _mm_loadl_epi64(
                  reinterpret_cast<const __m128i *>(x[t][b + g].q + j));
              auto codes = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
              acc = _mm256_fmadd_ps(_mm256_loadu_ps(decoded + g * 32 + j),
                                    codes, acc);
            }
            auto s = _mm_add_ps(_mm256_castps256_ps128(acc),
                                _mm256_extractf128_ps(acc, 1));
            s = _mm_hadd_ps(s, s);
            dot = _mm_cvtss_f32(_mm_hadd_ps(s, s));
          } else
#endif
            for (int j = 0; j < 32; ++j)
              dot += decoded[g * 32 + j] * x[t][b + g].q[j];
          out[t] += dot * half(x[t][b + g].d);
        }
      }
      p += info.bytes;
      col += info.block;
    }
  }
}
float cold_dot(int type, const char *row, const ColdQ8 *x, int cols, bool vec) {
  float result;
  cold_dot_batch(type, row, &x, cols, 1, &result, vec);
  return result;
}

namespace {
#ifdef _WIN32
void pin_worker(int card, int id) {
  if (id >= 8 || card < 0 || card > 1)
    return;
  // A 5950X exposes 16 physical cores. Use one allowed logical sibling per
  // physical core, in processor-mask order (not logical CPUs 0..15 with SMT).
  DWORD_PTR process = 0, system = 0;
  if (!GetProcessAffinityMask(GetCurrentProcess(), &process, &system))
    return;
  SYSTEM_LOGICAL_PROCESSOR_INFORMATION topology[256];
  DWORD bytes = sizeof(topology);
  if (!GetLogicalProcessorInformation(topology, &bytes))
    return;
  DWORD_PTR cores[64]{}, l3[2]{};
  int count = 0, caches = 0;
  for (DWORD i = 0; i < bytes / sizeof(*topology) && count < 64; ++i) {
    const auto &entry = topology[i];
    if (entry.Relationship == RelationProcessorCore)
      cores[count++] = entry.ProcessorMask;
    else if (entry.Relationship == RelationCache && entry.Cache.Level == 3) {
      if (caches < 2)
        l3[caches] = entry.ProcessorMask;
      ++caches;
    }
  }
  if (count != 16)
    return;
  std::sort(cores, cores + count);
  DWORD_PTR target = cores[8 * card + id];
  if (caches == 2 && !(l3[0] & l3[1])) {
    // Zen 3 has one shared L3 per CCD. Do not assume adjacent logical
    // processor numbers when Windows enumerates their cores interleaved.
    if (l3[1] & cores[0])
      std::swap(l3[0], l3[1]);
    int local = 0;
    for (int i = 0; i < count; ++i)
      if ((cores[i] & l3[card]) && local++ == id)
        target = cores[i];
    if (local != 8)
      return;
  }
  const DWORD_PTR allowed = target & process;
  if (allowed)
    SetThreadAffinityMask(GetCurrentThread(), allowed & (~allowed + 1));
}
#endif
} // namespace

CpuColdMoE::CpuColdMoE(ColdBuffers b, std::vector<ColdLayer> layers, int n,
                       int ff, int capacity, int workers, int card)
    : b_(b), layers_(std::move(layers)), n_(n), ff_(ff), workers_(workers),
      card_(card), affinity_(env_int("FNX_CPU_COLD_AFFINITY", 1) != 0),
      spin_(env_flag("FNX_CPU_COLD_SPIN")),
      vectorize_(cold_avx2() && env_int("FNX_CPU_COLD_AVX2", 1) != 0),
      input_(std::min(capacity, cold_max_rows) * (n / 32)),
      hidden_(capacity * (ff / 32)), output_(capacity * n) {
  try {
    for (int i = 0; i < workers_; ++i)
      threads_.emplace_back(&CpuColdMoE::run, this, i);
  } catch (...) {
    stop_ = true;
    wake();
    for (auto &t : threads_)
      t.join();
    throw;
  }
}
CpuColdMoE::~CpuColdMoE() {
  try {
    wait_prefill();
  } catch (...) {
  }
  stop_ = true;
  running_ = false;
  wake();
  for (auto &t : threads_)
    t.join();
}
void CpuColdMoE::wake() {
  // Register waiters before rechecking the predicate. Pair the notification
  // with their mutex only when someone is parking (no lost wake at timeout).
  if (waiting_.load()) {
    std::lock_guard<std::mutex> lock(mutex_);
    cv_.notify_all();
  }
}
void CpuColdMoE::begin_window() {
  running_ = true;
  wake();
}
void CpuColdMoE::end_window() {
  running_ = false;
  // Engine teardown releases the mapped mailbox before destroying the pool.
  // A leader entering after this check rechecks running_ before its first load.
  while (polling_.load())
    pause_worker();
}
void CpuColdMoE::barrier() {
  unsigned phase = phase_.load();
  if (arrived_.fetch_add(1) + 1 == workers_) {
    next_ = 0;
    arrived_ = 0;
    phase_.fetch_add(1);
  } else
    while (phase_.load() == phase)
      pause_worker();
}

void CpuColdMoE::dispatch_prefill(PfColdRequest req) {
  wait_prefill();
  if (req.count <= 0 || req.jobs <= 0 || req.rows <= 0)
    return;
  if (running_.load())
    throw std::runtime_error("CpuColdMoE: cannot dispatch prefill during an active decode window");
  const size_t need_in = static_cast<size_t>(req.rows) * static_cast<size_t>(n_ / 32);
  const size_t need_hid = static_cast<size_t>(req.count) * static_cast<size_t>(ff_ / 32);
  if (!req.wait_input.target<PfHalfInput>() && input_.size() < need_in)
    input_.resize(need_in);
  if (!req.wait_input.target<PfHalfInput>() && hidden_.size() < need_hid)
    hidden_.resize(need_hid);
  pf_err_ = nullptr;
  pf_req_ = std::move(req);
  const unsigned seq = ++pf_seq_;
  // Pair both prefill publications with the seq_cst waiting_ check in wake().
  pf_kick_.store(seq, std::memory_order_seq_cst);
  wake();
}

void CpuColdMoE::wait_prefill() {
  const unsigned target = pf_seq_;
  if (target == 0)
    return;
  for (int i = 0; i < 64; ++i) {
    if (pf_done_.load(std::memory_order_acquire) == target)
      break;
    pause_worker();
  }
  if (pf_done_.load(std::memory_order_acquire) != target) {
    std::unique_lock<std::mutex> lock(pf_mutex_);
    pf_cv_.wait(lock, [&] {
      return pf_done_.load(std::memory_order_acquire) == target;
    });
  }
  if (pf_err_) {
    std::exception_ptr e = pf_err_;
    pf_err_ = nullptr;
    std::rethrow_exception(e);
  }
}

// Read once for the lifetime of the decode pools, like the CUDA planner.
static bool hybrid_decode() {
#if FNX_Q4_35B || FNX_27B
  return false;
#else
  static const bool active = env_int("FNX_CPU_COLD_HYBRID_MAX", 0) > 0;
  return active;
#endif
}

void CpuColdMoE::run(int id) {
#ifdef _WIN32
  if (affinity_)
    pin_worker(card_, id);
#endif
  using Clock = std::chrono::steady_clock;
  unsigned seen = 0, seen_pf = 0;
  for (;;) {
    // GPU system stores cannot signal a host condition variable. Only the
    // leader polls the mapped mailbox during a window. The team waits on
    // cacheable memory, even if the graph has no misses for many layers.
    auto ready = [&] {
      return stop_.load() ||
             (id == 0 ? (running_.load() || pf_kick_.load(std::memory_order_seq_cst) != seen_pf)
                      : (epoch_.load() != seen || pf_epoch_.load(std::memory_order_seq_cst) != seen_pf));
    };
    if (spin_ && !ready()) {
      auto deadline = Clock::now() + std::chrono::microseconds(200);
      do {
        for (int i = 0; i < 32 && !ready(); ++i)
          pause_worker();
      } while (!ready() && Clock::now() < deadline);
    }
    if (!ready()) {
      std::unique_lock<std::mutex> lock(mutex_);
      ++waiting_;
      cv_.wait(lock, ready);
      --waiting_;
    }
    if (stop_.load())
      return;
    if (id == 0 && pf_kick_.load(std::memory_order_seq_cst) != seen_pf) {
      seen_pf = pf_kick_.load(std::memory_order_seq_cst);
      if (pf_req_.wait_input) {
        try {
          pf_req_.wait_input();
        } catch (...) {
          pf_err_ = std::current_exception();
        }
      }
      if (pf_err_) {
        {
          std::lock_guard<std::mutex> lock(pf_mutex_);
          pf_done_.store(seen_pf, std::memory_order_release);
        }
        pf_cv_.notify_all();
        continue;
      }
      pf_epoch_.store(seen_pf, std::memory_order_seq_cst);
      wake();
      compute_prefill(id, seen_pf);
      continue;
    }
    if (id != 0 && pf_epoch_.load(std::memory_order_seq_cst) != seen_pf) {
      seen_pf = pf_epoch_.load(std::memory_order_seq_cst);
      compute_prefill(id, seen_pf);
      continue;
    }
    if (id == 0) {
      if (!b_.mail)
        continue;
      polling_ = true;
      while (running_.load() && !stop_.load()) {
        const unsigned req = acquire(&b_.mail->request);
        if (req != seen) {
          std::atomic_thread_fence(std::memory_order_acquire);
          seen = req;
          if (req == 1)
            std::fprintf(stderr, "fnx: CPU cold card %d: first request, workers=%d avx2=%d spin=%d\n",
                         card_, workers_, int(vectorize_), int(spin_));
          if (hybrid_decode()) {
            for (int i = 0; i < b_.mail->rows * (n_ / 32); ++i)
              input_[i] = expand(b_.x[i]);
          }
          epoch_.store(req);
          wake();
          compute(id, req);
          break;
        }
        pause_worker();
      }
      polling_ = false;
    } else if (epoch_.load() != seen) {
      seen = epoch_.load();
      compute(id, seen);
    }
  }
}

void CpuColdMoE::compute_prefill(int id, unsigned seq) {
  const auto &layer = layers_[pf_req_.layer];
  const int groups = pf_req_.jobs, rows = pf_req_.rows;
  const int blocks = ff_ / 32, chunks = n_ / 32;
  const ColdRoute *tasks = pf_req_.tasks;
  float *dst = pf_req_.out;
  if (const auto* fp = pf_req_.wait_input.target<PfHalfInput>()) {
    for (int task; (task = next_.fetch_add(1)) < groups * blocks;) {
      const auto job = tasks[task / blocks].job;
      const int r = 32 * (task % blocks);
      for (int i = job.start; i < job.start + job.n; ++i) {
        const auto* x = fp->x + tasks[i].token * n_;
        for (int j = r; j < r+32; j += 4) {
          float g[4], u[4];
          const auto* base = layer.gu[job.e] + j * layer.gu_row;
          cold_half_dot4(layer.gu_type, base, layer.gu_row, x, n_, g);
          cold_half_dot4(layer.gu_type, base + ff_*layer.gu_row, layer.gu_row, x, n_, u);
          for (int k = 0; k < 4; ++k)
            fp->hidden[i * ff_ + j+k] = to_half(g[k] / (1.f + std::exp(-g[k])) * u[k]);
        }
      }
    }
    barrier();
    for (int task; (task = next_.fetch_add(1)) < groups * chunks;) {
      const auto job = tasks[task / chunks].job;
      const int r = 32 * (task % chunks);
      for (int i = job.start; i < job.start + job.n; ++i)
        for (int j = r; j < r+32; j += 4)
          cold_half_dot4(layer.down_type, layer.down[job.e] + j*layer.down_row,
                         layer.down_row, fp->hidden + i*ff_, ff_, dst + i*n_ + j);
    }
  } else {
    for (int task; (task = next_.fetch_add(8)) < rows * chunks;)
      for (int i = task; i < std::min(task + 8, rows * chunks); ++i)
        input_[i] = expand(pf_req_.x[i]);
    barrier();
    const ColdQ8 *x[cold_max_rows];
    float gate[cold_max_rows], up[cold_max_rows], h[cold_max_rows][32];
    for (int task; (task = next_.fetch_add(1)) < groups * blocks;) {
      const ColdJob job = tasks[task / blocks].job;
      const int block = task % blocks;
      const char *base = layer.gu[job.e] + 32 * block * layer.gu_row;
      for (int off = 0; off < job.n; off += cold_max_rows) {
        const int sub = std::min(cold_max_rows, job.n - off);
        for (int i = 0; i < sub; ++i)
          x[i] = input_.data() + tasks[job.start + off + i].token * chunks;
        for (int j = 0; j < 32; ++j) {
          cold_dot_batch(layer.gu_type, base + j * layer.gu_row, x, n_, sub, gate,
                         vectorize_);
          cold_dot_batch(layer.gu_type, base + (ff_ + j) * layer.gu_row, x, n_,
                         sub, up, vectorize_);
          for (int i = 0; i < sub; ++i)
            h[i][j] = (gate[i] / (1.f + std::exp(-gate[i]))) * up[i];
        }
        for (int i = 0; i < sub; ++i)
          hidden_[(job.start + off + i) * blocks + block] = cold_quantize(h[i]);
      }
    }
    barrier();
    for (int task; (task = next_.fetch_add(1)) < groups * chunks;) {
      const ColdJob job = tasks[task / chunks].job;
      const int r = 32 * (task % chunks);
      for (int off = 0; off < job.n; off += cold_max_rows) {
        const int sub = std::min(cold_max_rows, job.n - off);
        for (int i = 0; i < sub; ++i)
          x[i] = hidden_.data() + (job.start + off + i) * blocks;
        for (int j = r; j < r + 32; ++j) {
          cold_dot_batch(layer.down_type, layer.down[job.e] + j * layer.down_row,
                         x, ff_, sub, gate, vectorize_);
          for (int i = 0; i < sub; ++i)
            dst[(job.start + off + i) * n_ + j] = gate[i];
        }
      }
    }
  }
  barrier();
  if (id == 0) {
    {
      std::lock_guard<std::mutex> lock(pf_mutex_);
      pf_done_.store(seq, std::memory_order_release);
    }
    pf_cv_.notify_all();
  }
}
void CpuColdMoE::compute(int id, unsigned req) {
  const auto &layer = layers_[b_.mail->layer];
  const int count = b_.mail->count, groups = b_.mail->jobs,
            rows = b_.mail->rows;
  const int blocks = ff_ / 32, chunks = n_ / 32;
  const bool hybrid = hybrid_decode() && count == groups && count <= 2;
  float *dst = count > rows ? output_.data() : b_.part;
  if (hybrid) {
    // Hybrid jobs are singleton misses. Input was expanded by the leader
    // before epoch publication. Only the SwiGLU dependency is a barrier.
    for (int task; (task = next_.fetch_add(1)) < groups * blocks;) {
      const auto job = b_.pairs[task / blocks].job;
      const int block = task % blocks;
      const auto* x = input_.data() + b_.pairs[job.start].token * chunks;
      float h[32];
      for (int j = 0; j < 32; j += 4) {
        float g[4], u[4];
        const char* base = layer.gu[job.e] + (32*block + j)*layer.gu_row;
        cold_decode_dot4(layer.gu_type, base, layer.gu_row, x, n_, g);
        cold_decode_dot4(layer.gu_type, base + ff_*layer.gu_row, layer.gu_row, x, n_, u);
        for (int k = 0; k < 4; ++k) h[j+k] = g[k] / (1.f + std::exp(-g[k])) * u[k];
      }
      hidden_[job.start * blocks + block] = cold_quantize(h);
    }
    barrier();
    for (int task; (task = next_.fetch_add(1)) < groups * chunks;) {
      const auto job = b_.pairs[task / chunks].job;
      const int r = 32 * (task % chunks);
      for (int j = r; j < r+32; j += 4)
        cold_decode_dot4(layer.down_type, layer.down[job.e] + j*layer.down_row, layer.down_row,
                         hidden_.data() + job.start*blocks, ff_, dst + job.start*n_ + j);
    }
    // The GPU cannot submit another layer until this last worker publishes done.
    if (arrived_.fetch_add(1) + 1 != workers_) return;
    next_ = 0;
    arrived_ = 0;
  } else {
    // Convert the wire blocks once per input token, before fan-out to experts.
    for (int task; (task = next_.fetch_add(8)) < rows * chunks;)
      for (int i = task; i < std::min(task + 8, rows * chunks); ++i)
        input_[i] = expand(b_.x[i]);
    barrier();
    const ColdQ8 *x[cold_max_rows];
    float gate[cold_max_rows], up[cold_max_rows], h[cold_max_rows][32];
    for (int task; (task = next_.fetch_add(1)) < groups * blocks;) {
      const ColdJob job = b_.pairs[task / blocks].job;
      const int block = task % blocks;
      const char *base = layer.gu[job.e] + 32 * block * layer.gu_row;
      for (int i = 0; i < job.n; ++i)
        x[i] = input_.data() + b_.pairs[job.start + i].token * chunks;
      for (int j = 0; j < 32; ++j) {
        cold_dot_batch(layer.gu_type, base + j * layer.gu_row, x, n_, job.n, gate,
                       vectorize_);
        cold_dot_batch(layer.gu_type, base + (ff_ + j) * layer.gu_row, x, n_,
                       job.n, up, vectorize_);
        for (int i = 0; i < job.n; ++i)
          h[i][j] = (gate[i] / (1.f + std::exp(-gate[i]))) * up[i];
      }
      for (int i = 0; i < job.n; ++i)
        hidden_[(job.start + i) * blocks + block] = cold_quantize(h[i]);
    }
    barrier();
    // Do not break an expert group at a mapped-stage boundary. Use the local
    // buffer for overflow, then publish one stage at a time in routing order.
    for (int task; (task = next_.fetch_add(1)) < groups * chunks;) {
      const ColdJob job = b_.pairs[task / chunks].job;
      const int r = 32 * (task % chunks);
      for (int i = 0; i < job.n; ++i)
        x[i] = hidden_.data() + (job.start + i) * blocks;
      for (int j = r; j < r + 32; ++j) {
        cold_dot_batch(layer.down_type, layer.down[job.e] + j * layer.down_row, x,
                       ff_, job.n, gate, vectorize_);
        for (int i = 0; i < job.n; ++i)
          dst[(job.start + i) * n_ + j] = gate[i];
      }
    }
    barrier();
    if (id != 0)
      return;
  }
  if (count > rows) {
    for (int first = 0; first < count; first += rows) {
      int batch = std::min(rows, count - first);
      std::copy_n(dst + first * n_, batch * n_, b_.part);
      if (first + batch == count)
        break;
      release(&b_.mail->ready, first + batch);
      while (acquire(&b_.mail->consumed) != unsigned(first + batch) &&
             running_.load())
        pause_worker();
      std::atomic_thread_fence(std::memory_order_acquire);
    }
  }
  release(&b_.mail->done, req);
}
} // namespace fnx

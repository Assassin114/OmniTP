#include "cpu_cold_moe.hpp"
#include "tensor_convert.hpp"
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
ColdQ8 cold_quantize(const float *x) {
  ColdQ8 out{};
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
  return out;
}
float cold_dot(int type, const char *row, const ColdQ8 *x, int cols, bool vec) {
  const auto *p = reinterpret_cast<const uint8_t *>(row);
  float total = 0;
  for (int col = 0; col < cols;) {
    if (type == T_Q4_K || type == T_Q5_K) {
      const bool five = type == T_Q5_K;
      const float d = half(u16(p)), m = half(u16(p + 2));
      for (int g = 0; g < 8; ++g) {
        uint8_t sc, mn;
        conv::scale_min_k4(g, p + 4, sc, mn);
        int8_t w[32];
        const auto *q = p + (five ? 48 : 16) + 32 * (g / 2);
        for (int i = 0; i < 32; ++i)
          w[i] = ((q[i] >> (4 * (g % 2))) & 15) +
                 (five ? ((p[16 + i] >> g) & 1) * 16 : 0);
        const auto &a = x[col / 32 + g];
        int sx = 0;
        for (auto v : a.q)
          sx += v;
        total += half(a.d) * (d * sc * dot32(w, a.q, vec) - m * mn * sx);
      }
      col += 256;
      p += five ? 176 : 144;
    } else if (type == T_Q8_0 || type == T_Q5_1 || type == T_Q4_0) {
      const auto &a = x[col / 32];
      const float d = half(u16(p));
      if (type == T_Q8_0) {
        total += d * half(a.d) *
                 dot32(reinterpret_cast<const int8_t *>(p + 2), a.q, vec);
        p += 34;
      } else {
        const bool five = type == T_Q5_1;
        int8_t w[32];
        const unsigned high = five ? u32(p + 4) : 0;
        for (int i = 0; i < 32; ++i)
          w[i] = ((p[(five ? 8 : 2) + i % 16] >> (4 * (i / 16))) & 15) +
                 16 * ((high >> i) & 1);
        const int dot = dot32(w, a.q, vec);
        if (five)
          total += half(conv::f2h(d * half(a.d))) * dot +
                   half(conv::f2h(half(u16(p + 2)) * half(a.sum)));
        else
          total += d * (half(a.d) * dot - 8.f * half(a.sum));
        p += five ? 24 : 18;
      }
      col += 32;
    } else if (type == T_IQ3_XXS || type == T_IQ2_S) {
      const bool three = type == T_IQ3_XXS;
      for (int g = 0; g < 8; ++g) {
        const unsigned aux = three ? u32(p + 66 + 4 * g) : 0;
        int dots[2]{};
        for (int k = 0; k < 4; ++k) {
          unsigned signs =
              three ? ksigns_iq2xs[(aux >> (7 * k)) & 127] : p[34 + 4 * g + k];
          uint64_t grid;
          if (three)
            grid = iq3xxs_grid[p[2 + 8 * g + 2 * k]] |
                   (uint64_t(iq3xxs_grid[p[3 + 8 * g + 2 * k]]) << 32);
          else
            grid = iq2s_grid[p[2 + 4 * g + k] |
                             (((p[66 + g] >> (2 * k)) & 3) << 8)];
          for (int i = 0; i < 8; ++i) {
            int code = (grid >> (8 * i)) & 255;
            dots[k / 2] += ((signs >> i) & 1 ? -code : code) *
                           x[col / 32 + g].q[k * 8 + i];
          }
        }
        const int sum = dots[0] + dots[1];
        const int value = three ? (int(aux >> 28) * sum + sum / 2) / 2
                                : ((p[74 + g] & 15) * dots[0] +
                                   (p[74 + g] >> 4) * dots[1] + sum / 2) /
                                      4;
        total += half(u16(p)) * half(x[col / 32 + g].d) * value;
      }
      col += 256;
      p += three ? 98 : 82;
    } else {
      const int block = type == T_Q2_0                       ? 64
                        : type == T_IQ4_NL || type == T_Q5_0 ? 32
                                                             : 256;
      int bytes = 0;
      switch (type) {
      case T_Q6_K:
        bytes = 210;
        break;
      case T_Q2_0:
      case T_IQ4_NL:
        bytes = 18;
        break;
      case T_Q5_0:
        bytes = 22;
        break;
      case T_IQ4_XS:
        bytes = 136;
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
        float dot = 0;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
        if (vec) {
          auto acc = _mm256_setzero_ps();
          for (int j = 0; j < 32; j += 8) {
            auto bytes = _mm_loadl_epi64(
                reinterpret_cast<const __m128i *>(x[col / 32 + g].q + j));
            auto codes = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(decoded + g * 32 + j), codes,
                                  acc);
          }
          auto s = _mm_add_ps(_mm256_castps256_ps128(acc),
                              _mm256_extractf128_ps(acc, 1));
          s = _mm_hadd_ps(s, s);
          dot = _mm_cvtss_f32(_mm_hadd_ps(s, s));
        } else
#endif
          for (int j = 0; j < 32; ++j)
            dot += decoded[g * 32 + j] * x[col / 32 + g].q[j];
        total += dot * half(x[col / 32 + g].d);
      }
      p += info.bytes;
      col += info.block;
    }
  }
  return total;
}

CpuColdMoE::CpuColdMoE(ColdBuffers b, std::vector<ColdLayer> layers, int n,
                       int ff, int capacity, int workers)
    : b_(b), layers_(std::move(layers)), n_(n), ff_(ff), workers_(workers),
      hidden_(capacity * (ff / 32)) {
  try {
    for (int i = 0; i < workers_; ++i)
      threads_.emplace_back(&CpuColdMoE::run, this, i);
  } catch (...) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto &t : threads_)
      t.join();
    throw;
  }
}
CpuColdMoE::~CpuColdMoE() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
    running_ = false;
  }
  cv_.notify_all();
  for (auto &t : threads_)
    t.join();
}
void CpuColdMoE::begin_window() {
  std::unique_lock<std::mutex> lock(mutex_);
  cv_.wait(lock, [&] { return sleeping_ == workers_; });
  running_ = true;
  cv_.notify_all();
  cv_.wait(lock, [&] { return sleeping_ == 0; });
}
void CpuColdMoE::end_window() {
  std::unique_lock<std::mutex> lock(mutex_);
  running_ = false;
  cv_.wait(lock, [&] { return sleeping_ == workers_; });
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
void CpuColdMoE::run(int id) {
  unsigned seen = 0;
  for (;;) {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      ++sleeping_;
      cv_.notify_all();
      cv_.wait(lock, [&] { return running_.load() || stop_; });
      if (stop_)
        return;
      --sleeping_;
      cv_.notify_all();
    }
    while (running_.load()) {
      unsigned req = acquire(&b_.mail->request);
      if (req == seen) {
        pause_worker();
        continue;
      }
      std::atomic_thread_fence(std::memory_order_acquire);
      seen = req;
      const auto &layer = layers_[b_.mail->layer];
      const int count = b_.mail->count, blocks = ff_ / 32;
      for (int task; (task = next_.fetch_add(1)) < count * blocks;) {
        int pair = task / blocks, r = 32 * (task % blocks);
        auto job = b_.pairs[pair];
        auto base = layer.gu[job.expert];
        const auto *x = b_.x + job.token * (n_ / 32);
        float h[32];
        for (int j = 0; j < 32; ++j) {
          float g =
              cold_dot(layer.gu_type, base + (r + j) * layer.gu_row, x, n_);
          float up = cold_dot(layer.gu_type,
                              base + (r + j + ff_) * layer.gu_row, x, n_);
          h[j] = (g / (1.f + std::exp(-g))) * up;
        }
        hidden_[task] = cold_quantize(h);
      }
      barrier();
      const int chunks = (n_ + 31) / 32, stage_rows = b_.mail->rows;
      for (int first = 0; first < count; first += stage_rows) {
        const int rows = std::min(count - first, stage_rows);
        for (int task; (task = next_.fetch_add(1)) < rows * chunks;) {
          int pair = first + task / chunks, r = 32 * (task % chunks);
          auto base = layer.down[b_.pairs[pair].expert];
          for (int j = r; j < std::min(r + 32, n_); ++j)
            b_.part[(pair - first) * n_ + j] =
                cold_dot(layer.down_type, base + j * layer.down_row,
                         &hidden_[pair * blocks], ff_);
        }
        barrier();
        if (first + rows < count) {
          if (id == 0) {
            release(&b_.mail->ready, first + rows);
            while (acquire(&b_.mail->consumed) != unsigned(first + rows) &&
                   running_.load())
              pause_worker();
            std::atomic_thread_fence(std::memory_order_acquire);
          }
          barrier();
        }
      }
      if (id == 0)
        release(&b_.mail->done, req);
    }
  }
}
} // namespace fnx

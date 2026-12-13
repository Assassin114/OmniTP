#include "cpu_cold_moe.hpp"
#include "tensor_convert.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <random>
#ifdef _MSC_VER
#define NOMINMAX
#include <intrin.h>
#include <windows.h>
#endif
using namespace fnx;
namespace {
void require(bool ok, const char *what) {
  if (!ok)
    throw std::runtime_error(what);
}
void sethalf(uint8_t *p, float x) {
  uint16_t h = conv::f2h(x);
  std::memcpy(p, &h, 2);
}
float check_row(int type, int bytes, int width, std::mt19937 &rng,
                float &delta) {
  std::vector<uint8_t> row(bytes);
  for (auto &v : row)
    v = uint8_t(rng());
  sethalf(row.data() + (type == T_Q6_K ? 208 : 0), 0.015625f);
  if (type == T_Q4_K || type == T_Q5_K || type == T_Q5_1)
    sethalf(row.data() + 2, 0.0078125f);
  std::vector<float> weights(width);
  std::vector<ColdQ8> act(width / 32);
  for (auto &a : act) {
    float x[32];
    for (auto &v : x)
      v = (int(rng() % 255) - 127) * 0.0009765625f;
    a = cold_quantize(x);
  }
  float ref = 0;
  if (type == T_Q5_1) {
    uint32_t hi;
    std::memcpy(&hi, &row[4], 4);
    int dot = 0;
    for (int i = 0; i < 32; ++i) {
      int q = (row[8 + i % 16] >> (4 * (i / 16))) & 15;
      dot += (q + 16 * ((hi >> i) & 1)) * act[0].q[i];
    }
    ref = conv::h2f(conv::f2h(0.015625f * conv::h2f(act[0].d))) * dot +
          conv::h2f(conv::f2h(0.0078125f * conv::h2f(act[0].sum)));
  } else if (type == T_IQ3_XXS) {
    for (int g = 0; g < 8; ++g) {
      uint32_t aux;
      std::memcpy(&aux, &row[66 + 4 * g], 4);
      int dot = 0;
      for (int j = 0; j < 32; ++j) {
        int v = (iq3xxs_grid[row[2 + 8 * g + j / 4]] >> (8 * (j % 4))) & 255;
        unsigned signs = ksigns_iq2xs[(aux >> (7 * (j / 8))) & 127];
        dot += ((signs >> (j % 8)) & 1 ? -v : v) * act[g].q[j];
      }
      ref += 0.015625f * conv::h2f(act[g].d) *
             ((int(aux >> 28) * dot + dot / 2) / 2);
    }
  } else {
    conv::dequantize(type, row.data(), width, weights.data());
    double sum = 0;
    for (int i = 0; i < width; ++i)
      sum +=
          double(weights[i]) * conv::h2f(act[i / 32].d) * act[i / 32].q[i % 32];
    ref = float(sum);
  }
  float out = cold_dot(type, reinterpret_cast<const char *>(row.data()),
                       act.data(), width);
  const char *p = reinterpret_cast<const char *>(row.data());
  float scalar = cold_dot(type, p, act.data(), width, false);
  auto other = act;
  std::reverse(other.begin(), other.end());
  const ColdQ8 *xs[] = {other.data(), act.data(), other.data()};
  float batch[3];
  cold_dot_batch(type, p, xs, width, 3, batch, true);
  require(std::isfinite(out) && std::isfinite(ref) && std::isfinite(scalar) &&
              out == batch[1] && batch[0] == batch[2],
          "non-finite or inconsistent batch");
  delta = std::max(
      {delta, std::abs(out - scalar),
       std::abs(batch[0] - cold_dot(type, p, other.data(), width, false))});
  return std::abs(ref - out);
}
unsigned read_done(unsigned *p) {
#ifdef _MSC_VER
  return __iso_volatile_load32(reinterpret_cast<volatile int *>(p));
#else
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}
void roundtrip(int tokens, int threads, int gu_type = T_Q4_K,
               int dn_type = T_Q5_1) {
  constexpr int n = 2560, ff = 256;
  const bool five = gu_type == T_Q5_K, q8 = dn_type == T_Q8_0;
  const size_t gu_block = five ? 176 : 144, dn_block = q8 ? 34 : 24;
  const size_t gu_row = n / 256 * gu_block, dn_row = ff / 32 * dn_block;
  std::vector<uint8_t> gu(2 * ff * gu_row), dn(n * dn_row);
  for (size_t i = 0; i < gu.size(); i += gu_block) {
    sethalf(&gu[i], 0.015625f);
    std::fill_n(&gu[i + 4], 4, 1);
    std::fill_n(&gu[i + 12], 4, 1);
    if (five)
      std::fill_n(&gu[i + 16], 32, 255);
    std::fill_n(&gu[i + (five ? 48 : 16)], 128, 0x11);
  }
  for (size_t i = 0; i < dn.size(); i += dn_block) {
    sethalf(&dn[i], 0.015625f);
    if (q8)
      std::fill_n(&dn[i + 2], 32, 1);
    else
      std::fill_n(&dn[i + 8], 16, 0x11);
  }
  const char *a = reinterpret_cast<const char *>(gu.data());
  const char *d = reinterpret_cast<const char *>(dn.data());
  const char *gu_table[] = {a, a}, *dn_table[] = {d, d};
  ColdLayer layer{gu_table, dn_table, gu_type, dn_type, gu_row, dn_row};
  ColdMail mail{};
  std::vector<ColdRoute> pairs(tokens * 2);
  std::vector<ColdWire> x(tokens * n / 32);
  std::vector<float> part(2 * tokens * n), staged(tokens * n);
  for (int t = 0; t < tokens; ++t) {
    pairs[t].token = t;
    pairs[t].out = t;
    pairs[t + tokens].token = tokens - 1 - t;
    pairs[t + tokens].out = t + tokens;
    for (int j = 0; j < n / 32; ++j) {
      auto &block = x[t * (n / 32) + j];
      block.d = conv::f2h(0.00390625f);
      std::fill_n(block.q, 32, int8_t(t + 1));
    }
  }
  CpuColdMoE pool({&mail, pairs.data(), x.data(), staged.data()},
                  {layer, layer}, n, ff, tokens * 2, threads);
  std::vector<double> timings;
  for (unsigned seq = 1; seq <= 12; ++seq) {
    if (seq % 2)
      pool.begin_window();
    const bool grouped = seq != 2;
    mail.count = seq <= 2 ? tokens * 2 : tokens;
    mail.rows = tokens;
    mail.jobs = grouped ? mail.count / tokens : mail.count;
    for (int j = 0; j < mail.jobs; ++j)
      pairs[j].job =
          grouped ? ColdJob{j, j * tokens, tokens} : ColdJob{j / tokens, j, 1};
    mail.ready = mail.consumed = 0;
    mail.layer = seq % 2;
    auto start = std::chrono::steady_clock::now();
#ifdef _MSC_VER
    _InterlockedExchange(reinterpret_cast<volatile long *>(&mail.request), seq);
#else
    __atomic_store_n(&mail.request, seq, __ATOMIC_RELEASE);
#endif
    int copied = 0;
    while (read_done(&mail.done) != seq) {
      if (copied + mail.rows < mail.count &&
          read_done(&mail.ready) == unsigned(copied + mail.rows)) {
        std::atomic_thread_fence(std::memory_order_acquire);
        std::copy_n(staged.data(), mail.rows * n, part.data() + copied * n);
        copied += mail.rows;
#ifdef _MSC_VER
        _InterlockedExchange(reinterpret_cast<volatile long *>(&mail.consumed),
                             copied);
#else
        __atomic_store_n(&mail.consumed, copied, __ATOMIC_RELEASE);
#endif
      }
      if (std::chrono::steady_clock::now() - start > std::chrono::seconds(10))
        std::abort();
      std::this_thread::yield();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    std::copy_n(staged.data(), (mail.count - copied) * n,
                part.data() + copied * n);
    auto elapsed = std::chrono::steady_clock::now() - start;
    if (!(seq % 2))
      pool.end_window();
    if (seq > 2)
      timings.push_back(
          std::chrono::duration<double, std::micro>(elapsed).count());
    if (!(seq % 2))
      require(!pool.active(), "pool did not park");
    for (int t = 0; t < mail.count; ++t) {
      int token = pairs[t].token;
      float g = (five ? 17 : 1) * n * 0.015625f * 0.00390625f * (token + 1);
      float h[32];
      std::fill_n(h, 32, (g / (1.f + std::exp(-g))) * g);
      auto q = cold_quantize(h);
      float expected = ff * 127.f *
                       (q8 ? 0.015625f * conv::h2f(q.d)
                           : conv::h2f(conv::f2h(0.015625f * conv::h2f(q.d))));
      for (int j = 0; j < n; ++j)
        require(std::abs(part[t * n + j] - expected) < 1e-4f,
                "worker output mismatch");
    }
  }
#ifdef _WIN32
  if (tokens == 1 && threads == 8) {
    auto process_ticks = [] {
      FILETIME created, ended, kernel, user;
      require(GetProcessTimes(GetCurrentProcess(), &created, &ended, &kernel,
                              &user) != 0,
              "process times unavailable");
      auto ticks = [](FILETIME ft) {
        return (uint64_t(ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
      };
      return ticks(kernel) + ticks(user);
    };
    auto before = process_ticks();
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    std::printf("parked_250ms_process_cpu_us=%.1f\n",
                double(process_ticks() - before) / 10);
  }
#endif
  std::sort(timings.begin(), timings.end());
  std::printf("gu=%d down=%d T=%d threads=%d median_us=%.1f\n", gu_type,
              dn_type, tokens, threads, (timings[4] + timings[5]) / 2);
}
void policy_and_routes() {
  require(cold_mode(nullptr) == ColdMode::off &&
              cold_mode("0") == ColdMode::off &&
              cold_mode("1") == ColdMode::on &&
              cold_mode("auto") == ColdMode::automatic,
          "incorrect CPU mode");
  bool rejected = false;
  try {
    (void)cold_mode("automatic");
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected && cold_below_threshold(8499, 10000) &&
              !cold_below_threshold(8500, 10000) &&
              !cold_below_threshold(8501, 10000),
          "auto threshold or invalid mode");
  const int tokens[] = {2, 0, 3, 1}, slots[] = {23, 1, 34, 12};
  for (bool grouped : {false, true}) {
    ColdRoute routes[6]{};
    int groups = 0, count = 0;
    cold_append(routes, groups, count, 17, 4, tokens, slots, grouped);
    cold_append(routes, groups, count, 25, 2, tokens + 2, slots + 2, grouped);
    require(groups == (grouped ? 2 : 6) && count == 6, "route counts");
    for (int i = 0; i < groups; ++i) {
      const auto job = routes[i].job;
      const int pos = grouped ? 4 * i : i;
      require(job.e == (pos < 4 ? 17 : 25) && job.start == pos &&
                  job.n == (grouped ? (i == 0 ? 4 : 2) : 1),
              "job metadata");
    }
    for (int i = 0; i < count; ++i) {
      int idx = i < 4 ? i : i - 2;
      require(routes[i].token == tokens[idx] && routes[i].out == slots[idx],
              "route order");
    }
  }
  std::puts("auto_threshold=pass grouped_and_single_routes=pass");
}
void stress() {
  constexpr int n = 32, threads = 8;
  std::array<char, 64 * 34> zero{};
  const char *w = zero.data();
  ColdLayer layer{&w, &w, T_Q8_0, T_Q8_0, 34, 34};
  ColdMail mail{};
  ColdRoute route{{0, 0, 1}, 0, 0};
  ColdWire x{};
  float dst[n]{};
  CpuColdMoE pool({&mail, &route, &x, dst}, {layer}, n, n, 1, threads, 1);
  using Clock = std::chrono::steady_clock;
  for (int i = 0; i < 100; ++i) {
    pool.begin_window();
    pool.end_window();
  }
  auto start = Clock::now();
  constexpr unsigned cycles = 2000;
  mail.rows = mail.jobs = mail.count = 1;
  for (unsigned seq = 1; seq <= cycles; ++seq) {
    if (seq % 5 == 1)
      pool.begin_window();
    if (seq % 251 == 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    dst[0] = 1;
#ifdef _MSC_VER
    _InterlockedExchange(reinterpret_cast<volatile long *>(&mail.request), seq);
#else
    __atomic_store_n(&mail.request, seq, __ATOMIC_RELEASE);
#endif
    while (read_done(&mail.done) != seq) {
      if (Clock::now() - start > std::chrono::seconds(45))
        std::abort();
      std::this_thread::yield();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    require(dst[0] == 0, "stale epoch output");
    if (seq % 5 == 0)
      pool.end_window();
  }
  std::printf("epochs=%u windows=%u threads=%d requests_per_s=%.1f\n", cycles,
              cycles / 5, threads,
              cycles /
                  std::chrono::duration<double>(Clock::now() - start).count());
}
} // namespace
int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  // Exact half-way cases round away from zero. The stored sum is the
  // original float row's sum, before rounding the 32 integer codes.
  float edges[32] = {127.f, -127.f, 0.5f, -0.5f, 1.125f};
  auto edge = cold_quantize(edges);
  require(edge.d == 0x3c00 && edge.sum == 0x3c80 && edge.q[0] == 127 &&
              edge.q[1] == -127 && edge.q[2] == 1 && edge.q[3] == -1 &&
              edge.q[4] == 1,
          "Q8_1 rounding or original sum mismatch");
  require(edge.qsum[0] == 1 && edge.qsum[1] == 0 && edge.qsum32 == 1,
          "qsum mismatch");
#if defined(_MSC_VER) && defined(_M_X64)
  require(cold_avx2(), "MSVC x64 test requires /arch:AVX2");
#endif
  std::printf("avx2=%d\n", int(cold_avx2()));
  policy_and_routes();
  stress();
  std::mt19937 rng(2026);
  for (auto dims : {std::array<int, 3>{T_Q4_K, 144, 256},
                    {T_Q5_K, 176, 256},
                    {T_Q6_K, 210, 256},
                    {T_IQ4_XS, 136, 256},
                    {T_Q5_1, 24, 32},
                    {T_Q8_0, 34, 32},
                    {T_Q2_0, 18, 64},
                    {T_IQ2_XS, 74, 256},
                    {T_IQ3_XXS, 98, 256}}) {
    float error = 0, delta = 0;
    for (int rep = 0; rep < 100; ++rep)
      error = std::max(error, check_row(dims[0], dims[1], dims[2], rng, delta));
    std::printf("type=%d max_abs_delta=%g scalar_delta=%g\n", dims[0], error,
                delta);
    require(delta < 1e-3f &&
                error <
                    (dims[0] == T_Q6_K || dims[0] == T_IQ4_XS ? 1e-3f : 1e-4f),
            "dot mismatch");
  }
  roundtrip(cold_max_rows, 8, T_Q4_K, T_Q8_0);
  roundtrip(4, 4, T_Q4_K, T_Q8_0);
  roundtrip(4, 4, T_Q5_K, T_Q8_0);
  for (int workers : {1, 4, 8})
    for (int t : {1, 4})
      roundtrip(t, workers);
}

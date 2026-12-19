#ifndef FNX_NCARD
#define FNX_NCARD 2
#endif
#include "moe_down_k.hpp"
#include "cpu_cold_moe.hpp"
#include "pf_cpu_cold.cuh"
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

void hetero_prefill_three_engine_test() {
  // 1. Switch resolution: default 0, auto/-1 by quant (XL=4, IQ3=2, Q2_0=0), explicit 1..64, invalid throws.
  require(pf_resolve_cpu_cold_max_k(nullptr, T_Q4_K) == 0 &&
              pf_resolve_cpu_cold_max_k("", T_Q4_K) == 0 &&
              pf_resolve_cpu_cold_max_k("0", T_Q4_K) == 0,
          "F-28: default FNX_PF_CPU_COLD_MAX_K must be 0");
  require(pf_resolve_cpu_cold_max_k("auto", T_Q4_K) == 4 &&
              pf_resolve_cpu_cold_max_k("-1", T_Q5_K) == 4 &&
              pf_resolve_cpu_cold_max_k("auto", T_IQ4_XS) == 4 &&
              pf_resolve_cpu_cold_max_k("auto", T_IQ3_XXS) == 2 &&
              pf_resolve_cpu_cold_max_k("-1", T_IQ3_S) == 2 &&
              pf_resolve_cpu_cold_max_k("auto", T_Q2_0) == 0 &&
              pf_resolve_cpu_cold_max_k("2", T_Q2_0) == 2 &&
              pf_resolve_cpu_cold_max_k("24", T_Q4_K, 64) == 24,
          "F-28: auto/-1/explicit K resolution mismatch");
  for (const char *bad : {"-2", "65", "abc", "4x"}) {
    bool threw = false;
    try {
      (void)pf_resolve_cpu_cold_max_k(bad, T_Q4_K, 64);
    } catch (const std::runtime_error &) {
      threw = true;
    }
    require(threw, "F-28: invalid FNX_PF_CPU_COLD_MAX_K was not rejected");
  }

  // 2. Greedy ascending (1 <= cnt[e] <= K), dynamic shadow watermark sum(150 + 25*cnt) <= 0.85 * T_gpu_window,
  //    stage_in / gpu_jobs exclusion, and pair_id = t * TOPK + k global mutual exclusivity.
  constexpr int n_exp = 16, topk = 4, C = 12, P = C * topk;
  // Experts 0..3 resident (slot >= 0), experts 4..15 cold (slot = -1); expert 11 already staged in VRAM.
  int slot_of[n_exp];
  for (int e = 0; e < n_exp; ++e)
    slot_of[e] = e < 4 ? e : -1;
  bool already_staged[n_exp] = {};
  already_staged[11] = true;

  // Build deterministic routing topi[P] with controlled hit counts:
  //   e=0 (resident): 12, e=1 (resident): 10, e=2 (resident): 6
  //   e=4 (cold): 0 (unhit), e=5 (cold): 3, e=6 (cold): 1, e=7 (cold): 2,
  //   e=8 (cold): 4, e=9 (cold): 6 (> K=4, stays on GPU), e=10 (cold): 1,
  //   e=11 (cold but already_staged): 1 (stays on GPU), e=12 (cold): 2 -> sum = 48 = P.
  const int target_cnt[n_exp] = {12, 10, 6, 0, 0, 3, 1, 2, 4, 6, 1, 1, 2, 0, 0, 0};
  std::vector<int> topi;
  topi.reserve(P);
  for (int e = 0; e < n_exp; ++e)
    for (int k = 0; k < target_cnt[e]; ++k)
      topi.push_back(e);
  require((int)topi.size() == P, "test routing size");
  // Shuffle topi deterministically so tokens & topk slots are interleaved realistically.
  std::mt19937 shuf_rng(42);
  std::shuffle(topi.begin(), topi.end(), shuf_rng);
  int cnt_h[n_exp] = {};
  for (int p = 0; p < P; ++p)
    ++cnt_h[topi[p]];
  for (int e = 0; e < n_exp; ++e)
    require(cnt_h[e] == target_cnt[e], "cnt_h tally");

  // Eligible cold candidates for K=4 (excluding resident 0..3, unhit 4, >K 9, already_staged 11):
  //   cnt=1: e=6 (175 us), e=10 (175 us)
  //   cnt=2: e=7 (200 us), e=12 (200 us)
  //   cnt=3: e=5 (225 us)
  //   cnt=4: e=8 (250 us)
  // Set fixed T_gpu_window = 900.0 us -> 0.85 * 900 = 765.0 us:
  //   e=6 (175) + e=10 (175 -> 350) + e=7 (200 -> 550) + e=12 (200 -> 750 <= 765) accepted!
  //   Next is e=5 (225 -> 975 > 765) -> stopped by watermark!
  bool is_cpu[n_exp] = {};
  int cnt_gpu[n_exp] = {};
  std::vector<ColdRoute> tasks(P);
  std::vector<int> uniq_toks(C), pair_ids(P), tok_map(C);
  const auto sp = pf_plan_hetero_cold_split(
      n_exp, topk, C, /*max_k=*/4, /*max_cpu_pairs=*/P, slot_of, cnt_h,
      topi.data(), /*expert_bytes=*/1536 * 1024, is_cpu, cnt_gpu, tasks.data(),
      uniq_toks.data(), pair_ids.data(), tok_map.data(), already_staged,
      nullptr, /*fixed_gpu_window_us=*/900.0);

  require(sp.n_cpu_jobs == 4 && sp.n_cpu_pairs == (1 + 1 + 2 + 2) &&
              std::abs(sp.cpu_est_us - 750.0) < 1e-6 &&
              sp.cpu_est_us <= 0.85 * sp.gpu_window_us,
          "F-28: greedy ascending + watermark cap mismatch");
  require(is_cpu[6] && is_cpu[10] && is_cpu[7] && is_cpu[12] &&
              !is_cpu[5] && !is_cpu[8] && !is_cpu[9] && !is_cpu[11] &&
              !is_cpu[0] && !is_cpu[4],
          "F-28: wrong experts assigned to cpu_jobs");

  // Verify global mutual exclusivity & exact cover of pair_id = t * topk + k across CPU and GPU:
  std::vector<int> pair_owner(P, 0); // +1 = GPU, +2 = CPU
  for (int p = 0; p < P; ++p) {
    const int e = topi[p];
    if (cnt_gpu[e] > 0)
      pair_owner[p] += 1;
  }
  for (int r = 0; r < sp.n_cpu_pairs; ++r) {
    const int pid = tasks[r].out;
    require(pid == pair_ids[r] && pid >= 0 && pid < P, "F-28: invalid pair_id");
    require(uniq_toks[tasks[r].token] == pid / topk, "F-28: compacted token mapping mismatch");
    pair_owner[pid] += 2;
  }
  for (int p = 0; p < P; ++p)
    require(pair_owner[p] == 1 || pair_owner[p] == 2,
            "F-28: pair_id is either missing or written by BOTH CPU and GPU!");
  for (int e = 0; e < n_exp; ++e)
    require(is_cpu[e] ? cnt_gpu[e] == 0 : cnt_gpu[e] == cnt_h[e],
            "F-28: cnt_gpu exclusion mismatch");

  // Also test dynamic physical GPU window estimator (fixed_gpu_window_us = -1.0):
  const auto sp_dyn = pf_plan_hetero_cold_split(
      n_exp, topk, C, /*max_k=*/4, /*max_cpu_pairs=*/P, slot_of, cnt_h,
      topi.data(), /*expert_bytes=*/16 * 1024 * 1024, is_cpu, cnt_gpu,
      tasks.data(), uniq_toks.data(), pair_ids.data(), tok_map.data(),
      already_staged, nullptr, -1.0);
  require(sp_dyn.n_cpu_jobs == 6 && sp_dyn.n_cpu_pairs == 13 &&
              sp_dyn.cpu_est_us <= 0.85 * sp_dyn.gpu_window_us,
          "F-28: dynamic GPU window split mismatch");

  // 3. Three-engine numerical precision (< 1e-4) + 2-card concurrent 8-thread dispatch + (l & 1) double buffering
  //    + sub-batching past cold_max_rows (K = 20 > 16):
  constexpr int H = 256, F = 64, E = 6, TK = 3, Toks = 24, Pairs = Toks * TK;
  constexpr size_t gu_blk = 144, dn_blk = 34; // Q4_K gate/up, Q8_0 down
  constexpr size_t gu_row = (H / 256) * gu_blk, dn_row = (F / 32) * dn_blk;
  constexpr size_t gu_exp_bytes = 2 * F * gu_row, dn_exp_bytes = H * dn_row;

  std::mt19937 wrng(20261214);
  std::vector<uint8_t> card_gu[2], card_dn[2];
  const char *gu_ptrs[2][E]{}, *dn_ptrs[2][E]{};
  std::vector<ColdLayer> layers[2];
  for (int c = 0; c < 2; ++c) {
    card_gu[c].resize(E * gu_exp_bytes);
    card_dn[c].resize(E * dn_exp_bytes);
    for (int e = 0; e < E; ++e) {
      uint8_t *gbase = card_gu[c].data() + e * gu_exp_bytes;
      for (size_t off = 0; off < gu_exp_bytes; off += gu_blk) {
        sethalf(gbase + off, 0.0078125f * (1 + (e % 3)));
        sethalf(gbase + off + 2, 0.00390625f);
        for (int b = 4; b < 16; ++b)
          gbase[off + b] = uint8_t(1 + ((e + b + c) & 3));
        for (size_t b = 16; b < gu_blk; ++b)
          gbase[off + b] = uint8_t(wrng() & 0x77);
      }
      uint8_t *dbase = card_dn[c].data() + e * dn_exp_bytes;
      for (size_t off = 0; off < dn_exp_bytes; off += dn_blk) {
        sethalf(dbase + off, 0.0078125f);
        for (int b = 2; b < 34; ++b)
          dbase[off + b] = int8_t((int(wrng() % 19) - 9));
      }
      gu_ptrs[c][e] = reinterpret_cast<const char *>(gbase);
      dn_ptrs[c][e] = reinterpret_cast<const char *>(dbase);
    }
    // 2 layers to exercise (l & 1) double-buffer rotation
    layers[c].push_back({gu_ptrs[c], dn_ptrs[c], T_Q4_K, T_Q8_0, gu_row, dn_row});
    layers[c].push_back({gu_ptrs[c], dn_ptrs[c], T_Q4_K, T_Q8_0, gu_row, dn_row});
  }

  // Construct two concurrent 8-worker prefill-only pools (mail = nullptr, decode inactive).
  CpuColdMoE pool0(ColdBuffers{}, layers[0], H, F, 16, 8, 0);
  CpuColdMoE pool1(ColdBuffers{}, layers[1], H, F, 16, 8, 1);
  require(!pool0.active() && !pool1.active(), "F-28: prefill pools must stay inactive for decode");

  // Double buffers [l & 1] per card
  std::vector<ColdWire> pf_cpu_xq[2][2];
  std::vector<float> pf_cpu_out[2][2];
  std::vector<ColdRoute> pf_cpu_tasks[2][2];
  for (int c = 0; c < 2; ++c)
    for (int buf = 0; buf < 2; ++buf) {
      pf_cpu_xq[c][buf].resize(Toks * (H / 32));
      pf_cpu_out[c][buf].resize(Pairs * H);
      pf_cpu_tasks[c][buf].resize(Pairs);
    }

  const int slots_e[E] = {0, 1, -1, -1, -1, -1}; // experts 0,1 resident on GPU; 2..5 cold in RAM
  float max_combine_err = 0.f;

  for (int l = 0; l < 4; ++l) {
    const int buf = l & 1;
    std::vector<float> mixed(Toks * H);
    for (auto &v : mixed)
      v = (int(wrng() % 511) - 255) * 0.00390625f;

    // Include an expert with cnt = 20 (> cold_max_rows = 16) to test sub-batching, plus smaller long-tail experts.
    std::vector<int> l_topi(Pairs);
    float l_topw[Pairs];
    for (int t = 0; t < Toks; ++t) {
      l_topi[t * TK + 0] = (t < 20) ? 2 : 0; // e=2 gets 20 hits (cold, tests >16 sub-batch)
      l_topi[t * TK + 1] = (t % 2 == 0) ? 1 : (3 + (t % 3)); // e=1 (GPU) or e=3,4,5 (cold long-tail, 4 hits each)
      l_topi[t * TK + 2] = 0; // e=0 (GPU)
      l_topw[t * TK + 0] = 0.5f;
      l_topw[t * TK + 1] = 0.3f;
      l_topw[t * TK + 2] = 0.2f;
    }
    int l_cnt[E] = {};
    for (int p = 0; p < Pairs; ++p)
      ++l_cnt[l_topi[p]];

    bool cpu_mask[2][E]{};
    int gpu_cnt[2][E]{};
    std::vector<int> u_toks[2], p_ids[2], t_map(Toks);
    PfHeteroSplitSummary split[2];
    for (int c = 0; c < 2; ++c) {
      u_toks[c].resize(Toks);
      p_ids[c].resize(Pairs);
      split[c] = pf_plan_hetero_cold_split(
          E, TK, Toks, /*max_k=*/24, Pairs, slots_e, l_cnt, l_topi.data(),
          32 * 1024 * 1024, cpu_mask[c], gpu_cnt[c], pf_cpu_tasks[c][buf].data(),
          u_toks[c].data(), p_ids[c].data(), t_map.data(), nullptr, nullptr,
          /*fixed_gpu_window_us=*/5000.0);
      require(split[c].n_cpu_jobs == 4 && split[c].n_cpu_pairs == 32,
              "F-28: expected all 4 cold experts (cnt=20,4,4,4) split to CPU");
      // Quantize only the compacted unique tokens for this card (simulating k_pf_quantize_sel_q8_1).
      for (int r = 0; r < split[c].n_uniq_tokens; ++r) {
        const int src_t = u_toks[c][r];
        for (int b = 0; b < H / 32; ++b) {
          const ColdQ8 q = cold_quantize(&mixed[src_t * H + b * 32]);
          pf_cpu_xq[c][buf][r * (H / 32) + b] = static_cast<const ColdWire &>(q);
        }
      }
    }

    // Dispatch Card 0 (CCD0) and Card 1 (CCD1) concurrently!
    std::atomic<int> ready_hooks{0};
    pool0.dispatch_prefill({l & 1, split[0].n_uniq_tokens, split[0].n_cpu_jobs,
                            split[0].n_cpu_pairs, pf_cpu_xq[0][buf].data(),
                            pf_cpu_tasks[0][buf].data(), pf_cpu_out[0][buf].data(),
                            [&] { ready_hooks.fetch_add(1); }});
    pool1.dispatch_prefill({l & 1, split[1].n_uniq_tokens, split[1].n_cpu_jobs,
                            split[1].n_cpu_pairs, pf_cpu_xq[1][buf].data(),
                            pf_cpu_tasks[1][buf].data(), pf_cpu_out[1][buf].data(),
                            [&] { ready_hooks.fetch_add(1); }});

    // Simulate GPU0 and GPU1 concurrently computing ONLY their non-CPU experts (gpu_cnt[c][e] > 0) into part[c]:
    auto compute_expert_ref = [&](int c, int e, int tok, float *dst_row) {
      std::vector<ColdQ8> xq(H / 32), hq(F / 32);
      for (int b = 0; b < H / 32; ++b)
        xq[b] = cold_quantize(&mixed[tok * H + b * 32]);
      std::vector<float> h_f(F);
      for (int r = 0; r < F; ++r) {
        const float g = cold_dot(T_Q4_K, gu_ptrs[c][e] + r * gu_row, xq.data(), H, false);
        const float u = cold_dot(T_Q4_K, gu_ptrs[c][e] + (F + r) * gu_row, xq.data(), H, false);
        h_f[r] = (g / (1.f + std::exp(-g))) * u;
      }
      for (int b = 0; b < F / 32; ++b)
        hq[b] = cold_quantize(&h_f[b * 32]);
      for (int col = 0; col < H; ++col)
        dst_row[col] = cold_dot(T_Q8_0, dn_ptrs[c][e] + col * dn_row, hq.data(), F, false);
    };

    std::vector<float> part[2] = {std::vector<float>(Pairs * H, -999.f),
                                  std::vector<float>(Pairs * H, -999.f)};
    for (int c = 0; c < 2; ++c)
      for (int p = 0; p < Pairs; ++p) {
        const int e = l_topi[p];
        if (!cpu_mask[c][e])
          compute_expert_ref(c, e, p / TK, &part[c][p * H]);
      }

    // Wait & scatter CPU outputs into mutually exclusive pair_id rows (simulating ev_cpu_done[l & 1] + k_pf_cpu_scatter).
    pool0.wait_prefill();
    pool1.wait_prefill();
    require(ready_hooks.load() == 2 && !pool0.active() && !pool1.active(),
            "F-28: wait_input hooks or idle state failed");

    for (int c = 0; c < 2; ++c)
      for (int r = 0; r < split[c].n_cpu_pairs; ++r) {
        const int pid = p_ids[c][r];
        // Verify GPU never touched this pair_id slot (still sentinel -999.f):
        require(part[c][pid * H] == -999.f, "F-28: race detected on p.part[pair_id]!");
        std::copy_n(&pf_cpu_out[c][buf][r * H], H, &part[c][pid * H]);
      }

    // Compare 3-engine combined sum (GPU0 + GPU1 + 16-core CPU) against single-engine full reference:
    for (int t = 0; t < Toks; ++t) {
      std::vector<float> hetero_sum(H, 0.f), ref_sum(H, 0.f), tmp_row(H);
      for (int c = 0; c < 2; ++c)
        for (int k = 0; k < TK; ++k) {
          const float w = l_topw[t * TK + k];
          const int pid = t * TK + k;
          compute_expert_ref(c, l_topi[pid], t, tmp_row.data());
          for (int col = 0; col < H; ++col) {
            hetero_sum[col] += w * part[c][pid * H + col];
            ref_sum[col] += w * tmp_row[col];
          }
        }
      for (int col = 0; col < H; ++col)
        max_combine_err = std::max(max_combine_err, std::abs(hetero_sum[col] - ref_sum[col]));
    }
  }
  std::printf("hetero_3engine_prefill=pass max_combine_err=%g\n", max_combine_err);
  require(max_combine_err < 1e-4f, "F-28: 3-engine heterogeneous prefill error >= 1e-4");
}
void policy_v3() {
  using namespace cold_policy;
  const int first[16] = {0,4,8,12};
  auto mask = anchors(16,true,first);
  require(mask == 0x1111 && anchors(16,true,nullptr) == 65535 &&
          anchors(16,false,nullptr) == 1, "anchor mask");
  struct TestJob { int n, y[2]; };
  for (int i = 0; i < 16; ++i)
    require(keep_job(TestJob{1,{i,0}},mask) == !(i%4), "wrong anchor");
  require(keep_job(TestJob{2,{3,12}},mask), "unordered rows");
  unsigned seen[16]{};
  for (unsigned step = 0; step < 66; ++step) {
    if (rotate(step)) std::fill_n(seen,16,0);
    require(first_miss(1,0,seen[15] >> 31) == !(step%32), "2-hit rotation");
    seen[15] |= 1u << 31;
  }
  require(!first_miss(2,0,false) && !first_miss(1,1,false), "hot admission");
  for (int k = 0; k <= 2; ++k) {
    int ids[] = {-1,-1}, n = 0;
    for (int e : {0,511,13,27}) if (take(n,k)) ids[n++] = e;
    int count = 0;
    for (int e = 0; e < 512; ++e) count += selected(selection(ids[0],ids[1]),e);
    require(count == k && n == k, "hybrid cap");
  }
  require(pf_half_gate(true,false,59,100,512) && !pf_half_gate(true,false,60,100,512) &&
          !pf_half_gate(false,false,59,100,1) && !pf_half_gate(true,true,59,100,1) &&
          !pf_half_gate(true,false,59,100,513) && !pf_half_gate(true,false,59,100,1024), "half gate");
}

void half_test() {
  if (!cold_avx2()) return;
  constexpr int n = 256;
  std::mt19937 rng(20261219);
  auto rh = [](float a) { return conv::h2f(conv::f2h(a)); };
  uint16_t x[n];
  ColdQ8 act[n/32];
  for (int b = 0; b < n/32; ++b) {
    float a[32];
    for (int i = 0; i < 32; ++i) {
      x[b*32+i] = conv::f2h((int(rng()%255)-127)*0.00031f);
      a[i] = conv::h2f(x[b*32+i]);
    }
    act[b] = cold_quantize(a);
  }
  float maxerr = 0, delta = 0;
  for (int type : {T_Q4_K,T_Q5_K,T_Q5_1,T_Q8_0}) {
    const bool k = type == T_Q4_K || type == T_Q5_K;
    const int bytes = type == T_Q4_K ? 144 : type == T_Q5_K ? 176 : type == T_Q5_1 ? 24 : 34;
    const size_t stride = k ? bytes : 8*bytes;
    std::vector<uint8_t> data(4*stride);
    for (int rep = 0; rep < 20; ++rep) {
      for (auto& v : data) v = uint8_t(rng());
      for (size_t i = 0; i < data.size(); i += bytes) {
        sethalf(&data[i],0.000213f);
        if (type != T_Q8_0) sethalf(&data[i+2],-0.00117f);
      }
      auto* row = reinterpret_cast<const char*>(data.data());
      float got[4], decode[4];
      cold_half_dot4(type,row,stride,x,n,got);
      cold_decode_dot4(type,row,stride,act,n,decode);
      for (int r = 0; r < 4; ++r) {
        float ref = 0;
        for (int j = 0; j < n; ++j) {
          auto* p = data.data()+r*stride+(k ? 0 : j/32*bytes);
          auto h = [&](int offset) { uint16_t v; std::memcpy(&v,p+offset,2); return conv::h2f(v); };
          int i = j%32, g = j/32;
          float d = h(0), m = type == T_Q8_0 ? 0 : h(2);
          int q = 0;
          if (k) {
            uint8_t sc,mn;
            conv::scale_min_k4(g,p+4,sc,mn);
            d = rh(d*sc); m = rh(-m*mn);
            q = (p[(type == T_Q4_K ? 16 : 48)+32*(g/2)+i] >> (4*(g%2))) & 15;
            if (type == T_Q5_K) q += ((p[16+i] >> g)&1)*16;
          } else if (type == T_Q5_1) {
            q = ((p[8+i%16] >> (4*(i/16)))&15) + ((p[4+i/8] >> (i%8))&1)*16;
          } else q = int8_t(p[2+i]);
          ref = std::fma(rh(std::fma(float(q),d,m)),conv::h2f(x[j]),ref);
        }
        maxerr = std::max(maxerr,std::abs(ref-got[r]));
        delta = std::max(delta,std::abs(decode[r]-cold_dot(type,row+r*stride,act,n,false)));
      }
    }
  }
  std::printf("half_dot4_max_err=%g decode_dot4_max_err=%g\n",maxerr,delta);
  require(maxerr < 1e-5f && delta < 1e-5f,"four row dot mismatch");

  constexpr int f = 32;
  std::vector<uint8_t> gu(2*f*144), dn(n*24);
  for (int r = 0; r < 2*f; ++r) sethalf(&gu[144*r+2],-0.0123f);
  for (int r = 0; r < 2*f; ++r) std::fill_n(&gu[144*r+8],4,1);
  for (int r = 0; r < n; ++r) sethalf(&dn[24*r+2],0.173f);
  const char* a = reinterpret_cast<const char*>(gu.data());
  const char* b = reinterpret_cast<const char*>(dn.data());
  ColdLayer layer{&a,&b,T_Q4_K,T_Q5_1,144,24};
  CpuColdMoE p0({}, {layer}, n,f,1,4), p1({}, {layer}, n,f,1,4);
  ColdRoute route{{0,0,1},0,0};
  uint16_t hidden[2][f]{};
  float out[2][n]{};
  float gate[4];
  cold_half_dot4(T_Q4_K,a,144,x,n,gate);
  const auto h = rh(gate[0]/(1.f+std::exp(-gate[0]))*gate[0]);
  require(h != 0,"zero activation");
  std::atomic<int> ready{0};
  for (int seq = 0; seq < 100; ++seq) {
    for (int i : {0,1}) {
      out[i][0] = -1;
      (i ? p1 : p0).dispatch_prefill({0,1,1,1,nullptr,&route,out[i],
        PfHalfInput{x,hidden[i],[&]{ ++ready; }}});
    }
    p0.wait_prefill(); p1.wait_prefill();
    for (int i : {0,1})
      require(conv::h2f(hidden[i][0]) == h && std::abs(out[i][0]-f*h*rh(0.173f)) < 1e-5f,
              "half SwiGLU or down mismatch");
  }
  require(ready == 200,"lost half wake");
  std::puts("half_concurrent_wakes=100x2");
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
  if (env_int("FNX_CPU_COLD_HYBRID_MAX", 0) > 0) {
    require(cold_mode(nullptr) == ColdMode::on, "hybrid disabled");
    stress();
    roundtrip(1, 8, T_Q4_K, T_Q5_1);
    return 0;
  }
  policy_v3();
  half_test();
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
  hetero_prefill_three_engine_test();
}

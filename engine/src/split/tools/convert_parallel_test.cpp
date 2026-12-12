// #5800 + O-15: load-time conversion (64 KiB L1-chunked AVX2+F16C + 16-32 threads), host-side direct Q8_0 -> Q8S layout
// packing, and single-pass exact pool_slot_bytes eviction budgeting.
//   bin/convert_parallel_test        (CPU only, writes temporary GGUF files under $TMPDIR/$TEMP or /tmp and removes them)
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "../src/expert_residency.hpp"
#include "../src/gguf.hpp"
#include "../src/model.hpp"
#include "../src/tensor_convert.hpp"

namespace {

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void unset_env(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

std::string temp_dir() {
    for (const char* k : {"TMPDIR", "TEMP", "TMP"}) {
        if (const char* v = std::getenv(k); v && v[0]) return v;
    }
    return "/tmp";
}

int failures = 0, checks = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

struct Spec {
    std::string name;
    uint32_t type;
    std::vector<uint64_t> ne;
    std::vector<uint8_t> data;
};

uint64_t rng_state = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t) (rng_state >> 11);
}
uint16_t bf16_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) (u >> 16);
}

Spec bf16_matrix(const std::string& name, uint64_t cols, uint64_t rows) {
    Spec s{name, fnx::T_BF16, {cols, rows}, {}};
    s.data.resize((size_t) (cols * rows * 2));
    for (size_t i = 0; i < cols * rows; ++i) {
        const uint16_t b = bf16_of((float) ((int) (rnd() % 2001) - 1000) / 250.0f);
        std::memcpy(&s.data[i * 2], &b, 2);
    }
    return s;
}
Spec f16_matrix(const std::string& name, uint64_t cols, uint64_t rows) {
    Spec s{name, fnx::T_F16, {cols, rows}, {}};
    s.data.resize((size_t) (cols * rows * 2));
    for (size_t i = 0; i < cols * rows; ++i) {
        const float v = (float) ((int) (rnd() % 4001) - 2000) / 500.0f;
        const uint16_t h = fnx::conv::f2h(v);
        std::memcpy(&s.data[i * 2], &h, 2);
    }
    return s;
}
Spec q6k_matrix(const std::string& name, uint64_t cols, uint64_t rows) {
    const size_t blocks = (size_t) (cols * rows / 256);
    Spec s{name, fnx::T_Q6_K, {cols, rows}, std::vector<uint8_t>(blocks * 210)};
    for (size_t b = 0; b < blocks; ++b) {
        uint8_t* p = &s.data[b * 210];
        for (int i = 0; i < 208; ++i) p[i] = (uint8_t) rnd();
        const uint16_t d = 0x2C00 + (uint16_t) (rnd() % 64);   // a small, finite f16
        std::memcpy(p + 208, &d, 2);
    }
    return s;
}
Spec q4k_matrix(const std::string& name, uint64_t cols, uint64_t rows) {
    const size_t blocks = (size_t) (cols * rows / 256);
    Spec s{name, fnx::T_Q4_K, {cols, rows}, std::vector<uint8_t>(blocks * 144)};
    for (size_t b = 0; b < blocks; ++b) {
        uint8_t* p = &s.data[b * 144];
        const uint16_t d = 0x2C00 + (uint16_t) (rnd() % 64);
        const uint16_t m = 0x2800 + (uint16_t) (rnd() % 64);
        std::memcpy(p, &d, 2);
        std::memcpy(p + 2, &m, 2);
        for (int i = 4; i < 144; ++i) p[i] = (uint8_t) rnd();
    }
    return s;
}
Spec q4_0_matrix(const std::string& name, uint64_t cols, uint64_t rows) {
    const size_t blocks = (size_t) (cols * rows / 32);
    Spec s{name, fnx::T_Q4_0, {cols, rows}, std::vector<uint8_t>(blocks * 18)};
    for (size_t b = 0; b < blocks; ++b) {
        uint8_t* p = &s.data[b * 18];
        const uint16_t d = 0x2E00 + (uint16_t) (rnd() % 128);
        std::memcpy(p, &d, 2);
        for (int i = 2; i < 18; ++i) p[i] = (uint8_t) rnd();
    }
    return s;
}
Spec q8_0_matrix(const std::string& name, uint64_t cols, uint64_t rows) {
    const size_t blocks = (size_t) (cols * rows / 32);
    Spec s{name, fnx::T_Q8_0, {cols, rows}, std::vector<uint8_t>(blocks * 34)};
    for (size_t b = 0; b < blocks; ++b) {
        uint8_t* p = &s.data[b * 34];
        const uint16_t d = 0x2E00 + (uint16_t) (rnd() % 256);
        std::memcpy(p, &d, 2);
        for (int i = 2; i < 34; ++i) p[i] = (uint8_t) rnd();
    }
    return s;
}
Spec raw(const std::string& name, uint32_t type, uint64_t cols, uint64_t rows, size_t block_elems, size_t block_bytes) {
    const size_t blocks = (size_t) (cols * rows) / block_elems;
    Spec s{name, type, {cols, rows}, std::vector<uint8_t>(blocks * block_bytes)};
    for (auto& b : s.data) b = (uint8_t) rnd();
    return s;
}

void put32(std::vector<uint8_t>& o, uint32_t v) { o.insert(o.end(), (uint8_t*) &v, (uint8_t*) &v + 4); }
void put64(std::vector<uint8_t>& o, uint64_t v) { o.insert(o.end(), (uint8_t*) &v, (uint8_t*) &v + 8); }

bool write_gguf(const std::string& path, const std::vector<Spec>& ts) {
    std::vector<uint8_t> o;
    put32(o, 0x46554747u);
    put32(o, 3);
    put64(o, ts.size());
    put64(o, 0);   // no metadata
    uint64_t off = 0;
    for (const Spec& t : ts) {
        put64(o, t.name.size());
        o.insert(o.end(), t.name.begin(), t.name.end());
        put32(o, (uint32_t) t.ne.size());
        for (uint64_t e : t.ne) put64(o, e);
        put32(o, t.type);
        put64(o, off);
        off += (t.data.size() + 31) / 32 * 32;
    }
    while (o.size() % 32) o.push_back(0);
    for (const Spec& t : ts) {
        o.insert(o.end(), t.data.begin(), t.data.end());
        while (o.size() % 32) o.push_back(0);
    }
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(o.data(), 1, o.size(), f) == o.size();
    std::fclose(f);
    return ok;
}

// Reference whole-tensor scalar conversion matching the original pre-O-15 implementation byte-for-byte.
std::vector<uint8_t> legacy_convert_ref(const fnx::Tensor& src, uint32_t target) {
    size_t n = 1;
    for (int d = 0; d < 4; ++d) n *= (size_t) src.ne[d];
    std::vector<float> f(n);
    fnx::conv::dequantize_scalar(src.type, src.data, n, f.data());
    std::vector<uint8_t> out;
    if (target == fnx::T_F32) {
        out.resize(n * 4);
        std::memcpy(out.data(), f.data(), n * 4);
    } else {
        out.resize(n / 32 * 34);
        fnx::conv::quantize_q8_0_scalar(f.data(), n, out.data());
    }
    return out;
}

fnx::Tensor make_view(const Spec& s) {
    fnx::Tensor t;
    t.name = s.name;
    t.type = s.type;
    t.n_dims = (int) s.ne.size();
    for (size_t i = 0; i < s.ne.size(); ++i) t.ne[i] = (int64_t) s.ne[i];
    t.data = s.data.data();
    t.nbytes = s.data.size();
    return t;
}

void test_chunked_avx2_bit_exact() {
    // 1. Exhaustive 65,536 bit-pattern check for F16 -> F32 and BF16 -> F32, plus all finite F16/BF16 -> Q8_0.
    {
        Spec all16{"all16", fnx::T_F16, {256, 256}, std::vector<uint8_t>(65536 * 2)};
        Spec finite_f16{"fin_f16", fnx::T_F16, {256, 256}, std::vector<uint8_t>(65536 * 2)};
        for (uint32_t bits = 0; bits < 65536; ++bits) {
            const uint16_t h = (uint16_t) bits;
            std::memcpy(&all16.data[bits * 2], &h, 2);
            const uint16_t fh = ((h & 0x7c00u) == 0x7c00u) ? (uint16_t) (h & 0x83ffu) : h;   // replace Inf/NaN with subnormal for Q8_0
            std::memcpy(&finite_f16.data[bits * 2], &fh, 2);
        }
        set_env("FNX_CONVERT_CHUNK_KIB", "64");
        {
            fnx::Tensor t = make_view(all16);
            const auto ref = legacy_convert_ref(t, fnx::T_F32);
            std::vector<uint8_t> got;
            fnx::conv::convert(t, fnx::T_F32, got);
            check(got.size() == ref.size() && std::memcmp(got.data(), ref.data(), ref.size()) == 0,
                  "all 65536 F16 bit-patterns -> F32 match scalar reference bit-for-bit");
        }
        {
            Spec all_bf16 = all16;
            all_bf16.type = fnx::T_BF16;
            fnx::Tensor t = make_view(all_bf16);
            const auto ref = legacy_convert_ref(t, fnx::T_F32);
            std::vector<uint8_t> got;
            fnx::conv::convert(t, fnx::T_F32, got);
            check(got.size() == ref.size() && std::memcmp(got.data(), ref.data(), ref.size()) == 0,
                  "all 65536 BF16 bit-patterns -> F32 match scalar reference bit-for-bit");
        }
        {
            fnx::Tensor t = make_view(finite_f16);
            const auto ref = legacy_convert_ref(t, fnx::T_Q8_0);
            std::vector<uint8_t> got;
            fnx::conv::convert(t, fnx::T_Q8_0, got);
            check(got.size() == ref.size() && std::memcmp(got.data(), ref.data(), ref.size()) == 0,
                  "65536 finite/subnormal/signed-zero F16 values -> Q8_0 match scalar reference bit-for-bit");
        }
    }

    // 2. Rounding edge-cases for quantize_q8_0_avx2 vs std::lround (halfway ties +/-0.5, +/-1.5, +/-2.5, nextafter(+/-0.5, 0), zeros).
    {
        std::vector<float> edge;
        // Block 0: amax = 127.0f -> d = 1.0f, id = 1.0f, testing exact halfway ties and 1-ULP neighbors
        edge.push_back(127.0f);
        edge.push_back(-127.0f);
        edge.push_back(0.0f);
        edge.push_back(-0.0f);
        edge.push_back(std::nextafter(0.5f, 0.0f));
        edge.push_back(std::nextafter(-0.5f, 0.0f));
        edge.push_back(std::nextafter(0.5f, 1.0f));
        edge.push_back(std::nextafter(-0.5f, -1.0f));
        for (int k = -11; k <= 12; ++k) edge.push_back((float) k + (k >= 0 ? 0.5f : -0.5f));
        while (edge.size() % 32) edge.push_back(1.5f);
        // Block 1..64: all half-integers [-126.5 .. 126.5] and all zeros
        for (int blk = 0; blk < 32; ++blk) {
            edge.push_back(blk == 0 ? 0.0f : 127.0f * (float) (blk + 1) * 0.03125f);
            const float scale = (float) (blk + 1) * 0.03125f;
            for (int j = 1; j < 32; ++j) {
                const float q = (float) ((blk * 31 + j) % 253 - 126) + (((j & 1) ? 0.5f : -0.5f));
                edge.push_back(blk == 0 ? 0.0f : q * scale);
            }
        }
        Spec f32s{"edge_f32", fnx::T_F32, {32, (uint64_t) (edge.size() / 32)}, std::vector<uint8_t>(edge.size() * 4)};
        std::memcpy(f32s.data.data(), edge.data(), edge.size() * 4);
        fnx::Tensor t = make_view(f32s);
        const auto ref = legacy_convert_ref(t, fnx::T_Q8_0);
        std::vector<uint8_t> got;
        set_env("FNX_CONVERT_CHUNK_KIB", "16");
        fnx::conv::convert(t, fnx::T_Q8_0, got);
        check(got.size() == ref.size() && std::memcmp(got.data(), ref.data(), ref.size()) == 0,
              "quantize_q8_0 AVX2 halfway ties and 1-ULP boundaries match std::lround bit-for-bit");
    }

    // 3. Multi-format large matrices across chunk sizes (0 = legacy scalar whole-tensor, 16 KiB, 64 KiB, 256 KiB).
    const std::vector<Spec> cases = {
        bf16_matrix("m_bf16", 512, 96),
        f16_matrix("m_f16", 512, 96),
        q8_0_matrix("m_q8", 512, 64),
        q4_0_matrix("m_q4", 512, 64),
        q6k_matrix("m_q6k", 512, 48),
        q4k_matrix("m_q4k", 512, 48),
    };
    for (const Spec& sp : cases) {
        for (uint32_t target : {fnx::T_Q8_0, fnx::T_F32}) {
            const fnx::Tensor base = make_view(sp);
            const auto ref = legacy_convert_ref(base, target);
            for (const char* kib : {"0", "16", "64", "256"}) {
                set_env("FNX_CONVERT_CHUNK_KIB", kib);
                fnx::Tensor t = base;
                std::vector<uint8_t> got;
                fnx::conv::convert(t, target, got);
                check(got.size() == ref.size() && std::memcmp(got.data(), ref.data(), ref.size()) == 0,
                      sp.name + " -> type " + std::to_string(target) + " matches legacy reference at FNX_CONVERT_CHUNK_KIB=" + kib);
            }
        }
    }
    set_env("FNX_CONVERT_CHUNK_KIB", "64");
}

void test_host_q8s_direct_pack() {
    // Reference helper mirroring legacy Up::rows / rows2 / cols (pack 34B blocks) followed by Up::dense (split into d and q).
    auto legacy_split = [](const std::vector<uint8_t>& raw34, std::vector<int8_t>& q, std::vector<uint16_t>& d) {
        const size_t nblk = raw34.size() / 34;
        q.resize(nblk * 32);
        d.resize(nblk);
        for (size_t b = 0; b < nblk; ++b) {
            std::memcpy(&d[b], &raw34[b * 34], 2);
            std::memcpy(&q[b * 32], &raw34[b * 34 + 2], 32);
        }
    };

    const Spec s1 = q8_0_matrix("q8_a", 256, 37);
    const Spec s2 = q8_0_matrix("q8_b", 256, 29);
    const fnx::Tensor t1 = make_view(s1);
    const fnx::Tensor t2 = make_view(s2);
    const size_t rb = t1.row_bytes();

    // 1. Whole tensor q8s_split_blocks
    {
        std::vector<int8_t> rq, gq(s1.data.size() / 34 * 32);
        std::vector<uint16_t> rd, gd(s1.data.size() / 34);
        legacy_split(s1.data, rq, rd);
        fnx::conv::q8s_split_blocks(t1.data, s1.data.size() / 34, gq.data(), gd.data());
        check(gq == rq && gd == rd, "q8s_split_blocks matches legacy Q8S split byte-for-byte");
    }

    // 2. Non-contiguous / shuffled row selection (q8s_pack_rows)
    const std::vector<int> r1 = {36, 0, 17, 5, 22, 11, 3, 28, 19};
    {
        std::vector<uint8_t> raw34(r1.size() * rb);
        for (size_t i = 0; i < r1.size(); ++i)
            std::memcpy(&raw34[i * rb], t1.data + (size_t) r1[i] * rb, rb);
        std::vector<int8_t> rq, gq(raw34.size() / 34 * 32);
        std::vector<uint16_t> rd, gd(raw34.size() / 34);
        legacy_split(raw34, rq, rd);
        fnx::conv::q8s_pack_rows(t1, r1, gq.data(), gd.data());
        check(gq == rq && gd == rd, "q8s_pack_rows matches legacy rows+dense Q8S byte-for-byte");
    }

    // 3. Stacked two-tensor row slice (q8s_pack_rows2)
    const std::vector<int> r2 = {28, 4, 13, 0, 9, 21};
    {
        std::vector<uint8_t> raw34((r1.size() + r2.size()) * rb);
        size_t o = 0;
        for (int r : r1) { std::memcpy(&raw34[o], t1.data + (size_t) r * rb, rb); o += rb; }
        for (int r : r2) { std::memcpy(&raw34[o], t2.data + (size_t) r * rb, rb); o += rb; }
        std::vector<int8_t> rq, gq(raw34.size() / 34 * 32);
        std::vector<uint16_t> rd, gd(raw34.size() / 34);
        legacy_split(raw34, rq, rd);
        fnx::conv::q8s_pack_rows2(t1, r1, t2, r2, gq.data(), gd.data());
        check(gq == rq && gd == rd, "q8s_pack_rows2 matches legacy rows2+dense Q8S byte-for-byte");
    }

    // 4. Column block slicing: both contiguous range and scattered multi-run head blocks (q8s_pack_cols)
    for (const std::vector<int>& cols : {std::vector<int>{2, 3, 4, 5}, std::vector<int>{0, 1, 4, 5, 7}}) {
        const size_t dst_rb = cols.size() * 34;
        std::vector<uint8_t> raw34((size_t) t1.ne[1] * dst_rb);
        for (int r = 0; r < t1.ne[1]; ++r)
            for (size_t b = 0; b < cols.size(); ++b)
                std::memcpy(&raw34[(size_t) r * dst_rb + b * 34], t1.data + (size_t) r * rb + (size_t) cols[b] * 34, 34);
        std::vector<int8_t> rq, gq(raw34.size() / 34 * 32);
        std::vector<uint16_t> rd, gd(raw34.size() / 34);
        legacy_split(raw34, rq, rd);
        fnx::conv::q8s_pack_cols(t1, cols, gq.data(), gd.data());
        check(gq == rq && gd == rd, "q8s_pack_cols matches legacy cols+dense Q8S byte-for-byte");
    }

    // 5. Out-of-bounds row/column check
    {
        bool row_threw = false, col_threw = false;
        std::vector<int8_t> gq(rb / 34 * 32);
        std::vector<uint16_t> gd(rb / 34);
        try {
            fnx::conv::q8s_pack_rows(t1, {99}, gq.data(), gd.data());
        } catch (const std::exception&) { row_threw = true; }
        try {
            std::vector<int8_t> cq((size_t) t1.ne[1] * 32);
            std::vector<uint16_t> cd((size_t) t1.ne[1]);
            fnx::conv::q8s_pack_cols(t1, {8}, cq.data(), cd.data());
        } catch (const std::exception&) { col_threw = true; }
        check(row_threw && col_threw, "q8s_pack_rows and q8s_pack_cols reject out-of-range indices");
    }
}

void test_single_pass_eviction_planner() {
    // 3 heterogeneous expert pools across 2 cards with unequal FF slices (e.g. 3-block vs 2-block card split):
    //   Pool 0 (small, e.g. Q2_0):   card0 = 384 KiB,  card1 = 352 KiB   (layers 0, 1 - coldest experts)
    //   Pool 1 (medium, e.g. IQ3_S): card0 = 896 KiB,  card1 = 832 KiB   (layers 2, 3 - mid heat)
    //   Pool 2 (arena, e.g. Q4_K):   card0 = 1792 KiB, card1 = 1664 KiB  (layers 4, 5 - hottest)
    constexpr int ncard = 2, n_pools = 3, nl = 6, nexp = 64, floor = 32;
    const int pool_of[nl] = {0, 0, 1, 1, 2, 2};
    const std::vector<std::vector<size_t>> card_sb = {
        {384ull << 10, 896ull << 10, 1792ull << 10},
        {352ull << 10, 832ull << 10, 1664ull << 10},
    };
    // Whole-expert sizes (sum across both cards) for cross-checking against expert_residency().
    std::vector<std::pair<size_t, size_t>> whole_sizes(nl);
    for (int l = 0; l < nl; ++l) {
        const int p = pool_of[l];
        const size_t tot = card_sb[0][p] + card_sb[1][p];
        whole_sizes[(size_t) l] = {tot * 2 / 3, tot - tot * 2 / 3};
    }
    std::vector<double> score((size_t) nl * nexp);
    for (int l = 0; l < nl; ++l)
        for (int e = 0; e < nexp; ++e)
            score[(size_t) (l * nexp + e)] = (double) (l * 1000 + e);   // pool 0 coldest, then pool 1, then pool 2

    const double initial_want = 10.0 * (1ull << 20);   // ~10 MiB already in RAM initially
    const fnx::ExpertResidency init_res = fnx::expert_residency(whole_sizes, score, nexp, floor, initial_want, 0);

    // Case 1: Zero deficit -> 0 extra evictions.
    {
        const fnx::EvictPlan ev = fnx::plan_single_pass_eviction(
            ncard, n_pools, nexp, floor, pool_of, nl, card_sb, init_res.resident, score, {0, 0}, 8ull << 20);
        check(ev.extra == 0 && ev.freed_bytes[0] == 0 && ev.freed_bytes[1] == 0,
              "zero VRAM deficit plans zero extra evictions");
    }

    // Case 2: Cold experts reside in the small pool (384/352 KiB) + medium pool (896/832 KiB).
    // Verify legacy largest-pool division severely under-estimates while single-pass planner is exact & minimal.
    {
        const std::vector<size_t> deficit = {24ull << 20, 28ull << 20};
        const size_t margin = 4ull << 20;   // targets: card0 = 28 MiB, card1 = 32 MiB
        const size_t legacy_sb1 = card_sb[1][2];   // largest arena pool on card 1 (1664 KiB)
        const int legacy_more = (int) ((deficit[1] + margin + legacy_sb1 - 1) / legacy_sb1);   // 20 experts -> < 7 MiB freed in pool 0!
        const fnx::EvictPlan ev = fnx::plan_single_pass_eviction(
            ncard, n_pools, nexp, floor, pool_of, nl, card_sb, init_res.resident, score, deficit, margin);
        check(ev.extra > legacy_more,
              "single-pass planner accounts for smaller cold pool slots (" + std::to_string(ev.extra) + " vs legacy " + std::to_string(legacy_more) + ")");
        check(ev.freed_bytes[0] >= deficit[0] + margin && ev.freed_bytes[1] >= deficit[1] + margin && ev.met_with_margin,
              "single-pass planner meets deficit + margin on every card in one pass");
        check(ev.pool_slots[0] >= floor && ev.pool_slots[1] >= floor && ev.pool_slots[2] >= floor,
              "single-pass planner respects window floor on every pool (pool0=" + std::to_string(ev.pool_slots[0]) + ")");

        // Cross-check exact byte parity against expert_residency(..., initial_want, ev.extra)
        const fnx::ExpertResidency final_res = fnx::expert_residency(whole_sizes, score, nexp, floor, initial_want, ev.extra);
        size_t actual_freed[ncard] = {};
        int actual_slots[n_pools] = {};
        for (int l = 0; l < nl; ++l) {
            const int p = pool_of[l];
            for (int e = 0; e < nexp; ++e) {
                if (final_res.resident[(size_t) l][(size_t) e]) ++actual_slots[p];
                if (init_res.resident[(size_t) l][(size_t) e] && !final_res.resident[(size_t) l][(size_t) e]) {
                    actual_freed[0] += card_sb[0][p];
                    actual_freed[1] += card_sb[1][p];
                }
            }
        }
        check(actual_freed[0] == ev.freed_bytes[0] && actual_freed[1] == ev.freed_bytes[1],
              "planned freed_bytes match expert_residency delta to the exact byte on every card");
        check(actual_slots[0] == ev.pool_slots[0] && actual_slots[1] == ev.pool_slots[1] && actual_slots[2] == ev.pool_slots[2],
              "planned pool_slots match expert_residency final capacities exactly");

        // Minimality check: ev.extra - 1 must leave at least one card below deficit + margin.
        const fnx::ExpertResidency one_less = fnx::expert_residency(whole_sizes, score, nexp, floor, initial_want, ev.extra - 1);
        size_t less_freed[ncard] = {};
        for (int l = 0; l < nl; ++l)
            for (int e = 0; e < nexp; ++e)
                if (init_res.resident[(size_t) l][(size_t) e] && !one_less.resident[(size_t) l][(size_t) e]) {
                    less_freed[0] += card_sb[0][pool_of[l]];
                    less_freed[1] += card_sb[1][pool_of[l]];
                }
        check(less_freed[0] < deficit[0] + margin || less_freed[1] < deficit[1] + margin,
              "single-pass eviction count is minimal (ev.extra - 1 does not meet target)");
    }

    // Case 3: Unsatisfiable hard deficit throws cleanly.
    {
        bool threw = false;
        try {
            fnx::plan_single_pass_eviction(
                ncard, n_pools, nexp, floor, pool_of, nl, card_sb, init_res.resident, score, {1ull << 30, 1ull << 30}, 0);
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "unsatisfiable VRAM deficit throws an error");
    }

    // Each eviction frees 1 MiB. A 100 MiB deficit first moves 164 experts;
    // two growing stages consume 380 MiB more, leaving a new 316 MiB deficit.
    {
        constexpr size_t mib = 1ull << 20;
        constexpr int count = 1024;
        const int pool[] = {0};
        const size_t free_bytes[] = {1024 * mib, 1124 * mib}, base[] = {100 * mib, 100 * mib};
        std::vector<double> heat(count);
        std::iota(heat.begin(), heat.end(), 0.0);
        std::vector<std::vector<char>> res(1, std::vector<char>(count, 1));
        int extra = 0;
        std::vector<size_t> deficits;
        const int rounds = fnx::settle_expert_budget(extra, 2, free_bytes, base,
            [&](int) { return extra ? 380 * mib : 0; },
            [&] { std::fill_n(res[0].begin(), extra, 0); },
            [&](int) { return (count - extra) * mib; },
            [&](const std::vector<size_t>& deficit, size_t margin) {
                deficits.push_back(deficit[0]);
                return fnx::plan_single_pass_eviction(2, 1, count, floor, pool, 1, {{mib}, {mib}}, res, heat, deficit, margin);
            }, 64 * mib);
        check(rounds == 3 && deficits == std::vector<size_t>{100 * mib, 316 * mib, 0},
              "stage growth is re-budgeted until both cards fit");
        check(extra == 100 + 380 + 64 && res[0][extra] && !res[0][extra - 1],
              "only the new deficit plus 64 MiB is evicted after stage growth");
        check(fnx::add_expert_bytes(SIZE_MAX - 2, 3) == SIZE_MAX, "deferred pool byte sum saturates");
    }
}

}  // namespace

int run_all() {
    unset_env("FNX_CONVERT_THREADS");
    set_env("FNX_CONVERT_CHUNK_KIB", "64");

    const std::string base_tmp = temp_dir() + "/convert_parallel_test_" + std::to_string((long long) std::rand());
    const std::string path = base_tmp + "_ok.gguf";
    const std::string bad_path = base_tmp + "_bad.gguf";
    std::vector<Spec> ts;
    ts.push_back(raw("blk.0.ffn_gate_exps.weight", fnx::T_IQ3_S, 256, 8, 256, 110));   // the routed experts: IQ3_S, left as they are
    for (int l = 0; l < 24; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        ts.push_back(bf16_matrix(p + "attn_q.weight", 256, 24));       // BF16 -> Q8_0
        ts.push_back(q6k_matrix(p + "attn_k.weight", 256, 16));        // Q6_K -> Q8_0
        ts.push_back(bf16_matrix(p + "ffn_gate_inp.weight", 64, 8));   // BF16 -> F32
    }
    ts.push_back(raw("blk.3.ffn_down_exps.weight", fnx::T_Q2_0, 64, 6, 64, 18));      // native Q2_0 blocks
    ts.push_back(raw("blk.4.attn_v.weight", fnx::T_Q8_0, 32, 4, 32, 34));             // already Q8_0: not converted
    // Giant embedding (> 2M elements) to exercise multi-slice row parallelism across 16-32 threads as well as 64 KiB L1 chunking.
    ts.push_back(bf16_matrix("token_embd.weight", 256, 10000));                       // 2,560,000 elements: BF16 -> Q8_0
    check(write_gguf(path, ts), "the test file is written");

    {
        set_env("FNX_CONVERT_CHUNK_KIB", "0");
        set_env("STRATA_CONVERT_THREADS", "1");
        fnx::Gguf serial(path);

        set_env("FNX_CONVERT_CHUNK_KIB", "64");
        set_env("STRATA_CONVERT_THREADS", "8");
        fnx::Gguf parallel(path);

        check(serial.converted() == 24 * 3 + 1 && serial.converted() > 0,
              "the single-threaded load converts 24 x 3 dense tensors and the embedding table: " + std::to_string(serial.converted()));
        check(serial.converted() == parallel.converted(), "the same number of tensors converted");
        check(serial.tensors().size() == parallel.tensors().size(), "the same tensors");
        for (const auto& kv : serial.tensors()) {
            const fnx::Tensor* b = parallel.find(kv.first);
            check(b != nullptr, kv.first + " is in both");
            if (!b) continue;
            const fnx::Tensor& a = kv.second;
            check(a.type == b->type && a.nbytes == b->nbytes && a.shard == b->shard, kv.first + ": type, size and origin");
            check(a.nbytes == b->nbytes && std::memcmp(a.data, b->data, a.nbytes) == 0, kv.first + ": the same bytes");
        }

        // Verify FNX_CONVERT_THREADS=0 (legacy fallback), 16, 32 and auto against the scalar whole-tensor serial oracle.
        for (const char* tc : {"0", "16", "32", "auto"}) {
            set_env("FNX_CONVERT_THREADS", tc);
            fnx::Gguf g_tc(path);
            bool all_same = g_tc.converted() == serial.converted() && g_tc.tensors().size() == serial.tensors().size();
            for (const auto& kv : serial.tensors()) {
                const fnx::Tensor* b = g_tc.find(kv.first);
                if (!b || b->type != kv.second.type || b->nbytes != kv.second.nbytes ||
                    std::memcmp(kv.second.data, b->data, kv.second.nbytes) != 0) {
                    all_same = false;
                    break;
                }
            }
            check(all_same, std::string("FNX_CONVERT_THREADS=") + tc + " matches legacy scalar single-thread output byte-for-byte");
        }
        unset_env("FNX_CONVERT_THREADS");

        check(serial.t("blk.0.attn_q.weight").type == fnx::T_Q8_0 && parallel.t("blk.0.attn_q.weight").shard == -1,
              "a converted tensor lives in memory as Q8_0");
        check(parallel.t("blk.0.ffn_gate_inp.weight").type == fnx::T_F32,
              "the router is F32, type " + std::to_string(parallel.t("blk.0.ffn_gate_inp.weight").type));
        {   // the router's values are the BF16 values widened, not another conversion's
            const Spec& src = ts[3];
            uint32_t u0 = (uint32_t) src.data[0] | ((uint32_t) src.data[1] << 8);
            u0 <<= 16;
            float want0, got0;
            std::memcpy(&want0, &u0, 4);
            std::memcpy(&got0, parallel.t("blk.0.ffn_gate_inp.weight").data, 4);
            check(src.name == "blk.0.ffn_gate_inp.weight" && want0 == got0, "the router's first value is the BF16 source's");
        }
        check(parallel.t("blk.3.ffn_down_exps.weight").type == fnx::T_Q2_0, "the routed tensor keeps its native blocks");
        fnx::Gguf unaligned(path, false);
        check(unaligned.t("blk.3.ffn_down_exps.weight").type == fnx::T_Q4_0, "a card split inside a Q2_0 block uses Q4_0 down weights");
        check(parallel.t("blk.4.attn_v.weight").shard == 0, "a tensor already in the wanted type stays in the file");
    }
    std::remove(path.c_str());

    // a tensor that cannot be converted ends the load with the error, on one thread, eight, and 32
    ts.push_back(bf16_matrix("blk.9.attn_output.weight", 30, 4));   // 30 columns: not a whole number of Q8_0 blocks
    check(write_gguf(bad_path, ts), "the second test file is written");
    for (const char* n : {"1", "8", "32"}) {
        set_env("FNX_CONVERT_THREADS", n);
        bool threw = false;
        try {
            fnx::Gguf g(bad_path);
        } catch (const std::exception& e) {
            threw = std::string(e.what()).find("blk.9.attn_output.weight") != std::string::npos;
        }
        check(threw, std::string("a bad tensor ends the load with its name, FNX_CONVERT_THREADS=") + n);
    }
    unset_env("FNX_CONVERT_THREADS");
    std::remove(bad_path.c_str());

    // Run O-15 unit test suites
    test_chunked_avx2_bit_exact();
    test_host_q8s_direct_pack();
    test_single_pass_eviction_planner();

    std::printf("convert_parallel_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}

int main() {
    try {
        return run_all();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        return 1;
    }
}

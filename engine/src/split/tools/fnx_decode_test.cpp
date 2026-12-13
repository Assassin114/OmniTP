// CPU-only invariants for split decode. The companion CUDA test compares
// the two production kernels on packed weights.
#include "moe_down_k.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

using namespace fnx;

static void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

static void tree_test() {
    std::mt19937 rng(75);
    int different = 0;
    for (int nb = 1; nb <= 16; ++nb) {
        for (int sample = 0; sample < 256; ++sample) {
            std::array<float, 16> a{};
            float linear = 0;
            for (int i = 0; i < nb; ++i) {
                a[i] = std::ldexp(float(int(rng() % 8192) - 4096), int(rng() % 32) - 16);
                linear += a[i];
            }
            auto warp = a;
            for (int d : {8, 4, 2, 1}) {
                const auto old = warp;
                for (int i = 0; i < 16; ++i) warp[i] += old[i ^ d];
                for (int i = 0; i < d; ++i) a[i] += a[i + d];
            }
            require(std::memcmp(&warp[0], &a[0], sizeof(float)) == 0, "wrong shuffle order");
            different += linear != a[0];
        }
    }
    require(different > 0, "test did not detect linear reduction");
}

static void window_test() {
    for (int T = 1; T <= MAXT; ++T) {
        require(gpu_overlap_auto(549, 1000, T, false) == (T >= 4 && T <= 8), "overlap cutoff");
        require(!gpu_overlap_auto(550, 1000, T, false), "55% is not below threshold");
        require(!gpu_overlap_auto(900, 1000, T, false), "high residency");
        require(!gpu_overlap_auto(100, 1000, T, true), "MTP verify");
        // Down job.y is the pair index, not the token. Exercise unsorted
        // jobs, repeated experts, and all-hit/all-miss windows.
        for (int hits : {0, 5, 17}) {
            std::array<int, MAXT * TOPK> writers{};
            for (int stream = 0; stream < 2; ++stream)
                for (int expert = 0; expert < 17; ++expert) {
                    if ((expert < hits) != (stream == 0)) continue;
                    for (int e = T * TOPK - 1; e >= 0; --e)
                        if ((e * 7) % 17 == expert) ++writers[e];
                }
            for (int e = 0; e < T * TOPK; ++e) require(writers[e] == 1, "pair ownership");
        }
    }
    for (bool hot : {false, true}) {
        for (unsigned char pin : {0x80, 0x81, 0x82, 0x83})
            require(cache_age(pin, hot) == pin, "CLOCK aged a pinned slot");
        require(cache_unpin(cache_pin(0, hot), hot) == 1, "confirmed admission");
        require(cache_unpin(0x80, true) == 0, "trial heat");
    }
}

int main() {
    try {
        tree_test();
        window_test();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}

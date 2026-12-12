#include "strata/kernels/dflash2.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t count) { check(cudaMallocManaged(&data, count * sizeof(T))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
};

void verify(int nh, int nkv) {
    using namespace strata::kernels;
    constexpr int rows = 8, hd = 128, slots = 2064, window = 2048, anchor = 2100, epoch = 7;
    const int width = nh * hd;
    Buffer<float> q(rows * width), kr(nkv * slots * hd), vr(nkv * slots * hd);
    Buffer<float> kb(rows * nkv * hd), vb(rows * nkv * hd);
    Buffer<float> part(kDf2MaxChunks * rows * nh * 130), scales(rows * width / 32);
    Buffer<int8_t> codes(rows * width);
    Buffer<int64_t> tags(slots);
    Buffer<int32_t> meta(2);
    meta.data[0] = anchor;
    meta.data[1] = epoch;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> draw(-8, 8);
    auto fill = [&](float* data, int count) {
        for (int i = 0; i < count; ++i) data[i] = draw(rng) / 8.f;
    };
    fill(q.data, rows * width);
    fill(kr.data, nkv * slots * hd);
    fill(vr.data, nkv * slots * hd);
    fill(kb.data, rows * nkv * hd);
    fill(vb.data, rows * nkv * hd);
    for (int pos = anchor - slots; pos < anchor; ++pos) {
        const int gen = pos % 7 == 0 ? epoch - 1 : epoch;
        const int stored = pos % 11 == 0 ? pos - 1 : pos;
        tags.data[pos % slots] = (int64_t(gen) << 32) | stored;
    }
    std::vector<int8_t> baseline_codes;
    std::vector<float> baseline_scales;
    for (bool causal : {false, true}) {
        df2_attention_gqa(q.data, kr.data, vr.data, kb.data, vb.data, meta.data, slots, window,
                          part.data, codes.data, scales.data, nh, nkv, nullptr, tags.data, meta.data + 1, causal);
        check(cudaDeviceSynchronize());
        if (!causal && nh == 32) {
            std::vector<int8_t> expected_codes(codes.data, codes.data + rows * width);
            std::vector<float> expected_scales(scales.data, scales.data + rows * width / 32);
            check(cudaMemset(codes.data, 0, expected_codes.size()));
            check(cudaMemset(scales.data, 0, expected_scales.size() * sizeof(float)));
            df2_attention(q.data, kr.data, vr.data, kb.data, vb.data, meta.data, slots, window,
                          part.data, codes.data, scales.data, nullptr, tags.data, meta.data + 1);
            check(cudaDeviceSynchronize());
            if (std::memcmp(expected_codes.data(), codes.data, expected_codes.size()) ||
                std::memcmp(expected_scales.data(), scales.data, expected_scales.size() * sizeof(float)))
                throw std::runtime_error("legacy attention ABI produced different bytes");
        }
        for (int row = 0; row < rows; ++row) {
            for (int head = 0; head < nh; ++head) {
                const int kv = head / (nh / nkv);
                const int base = row * width + head * hd;
                double total = 0, sum[hd] = {};
                for (int pos = anchor + row - window + 1; pos < anchor + (causal ? row + 1 : rows); ++pos) {
                    const bool ring = pos < anchor;
                    if (ring && tags.data[pos % slots] != ((int64_t(epoch) << 32) | pos)) continue;
                    const int offset = hd * (ring ? kv * slots + pos % slots : (pos - anchor) * nkv + kv);
                    const float* k = (ring ? kr.data : kb.data) + offset;
                    const float* v = (ring ? vr.data : vb.data) + offset;
                    double dot = 0;
                    for (int d = 0; d < hd; ++d) dot += double(q.data[base + d]) * k[d];
                    const double weight = std::exp(dot / std::sqrt(double(hd)));
                    total += weight;
                    for (int d = 0; d < hd; ++d) sum[d] += weight * v[d];
                }
                for (int d = 0; d < hd; ++d) {
                    const int i = base + d;
                    const double step = scales.data[i / 32];
                    const double expected = sum[d] / total;
                    const double actual = codes.data[i] * step;
                    if (!(std::isfinite(step) && step > 0 && std::abs(expected - actual) <= step + 1e-7)) {
                        std::fprintf(stderr, "nh=%d row=%d head=%d d=%d expected=%g actual=%g step=%g\n",
                                     nh, row, head, d, expected, actual, step);
                        throw std::runtime_error("attention differs from FP64 reference");
                    }
                }
            }
        }
        if (!causal) {
            baseline_codes.assign(codes.data, codes.data + rows * width);
            baseline_scales.assign(scales.data, scales.data + rows * width / 32);
            continue;
        }
        for (int row = 0; row < rows - 1; ++row) {
            float max_change = 0.f;
            for (int i = row * width; i < (row + 1) * width; ++i) {
                const float delta = codes.data[i] * scales.data[i / 32] -
                                    baseline_codes[i] * baseline_scales[i / 32];
                max_change = std::max(max_change, std::abs(delta));
            }
            if (max_change <= 1e-3f) throw std::runtime_error("insignificant causal row change");
        }
        const int last = (rows - 1) * width;
        if (std::memcmp(codes.data + last, baseline_codes.data() + last, width) ||
            std::memcmp(scales.data + last / 32, baseline_scales.data() + last / 32, width / 32 * sizeof(float)))
            throw std::runtime_error("last causal row differs");
    }
}
}

int main() {
    try {
        int count = 0;
        check(cudaGetDeviceCount(&count));
        if (!count) return 77;
        verify(16, 2);
        verify(32, 8);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}

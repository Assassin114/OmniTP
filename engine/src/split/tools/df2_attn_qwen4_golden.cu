#include "strata/kernels/dflash2.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "../src/df2_tp2_head.cuh"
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

void verify_batch_boundaries() {
    using namespace strata::kernels;
    constexpr int width = 512, group = 16, stride = 4 * width / group, rows = 4 * kDf2Rows;
    Buffer<float> x(rows * width), dyn(rows * stride), base(2 * width);
    Buffer<int8_t> merged(rows * width), single(rows * width);
    Buffer<float> md(rows * width / 32), sd(rows * width / 32);
    for (int i = 0; i < rows * width; ++i) x.data[i] = (i % 13 - 6) * float(1 + i / width);
    std::fill_n(dyn.data, rows * stride, 0.f);
    std::fill_n(base.data, 2 * width, 1.f);
    df2_conv_quant(x.data, dyn.data, stride, base.data, rows, width, group, merged.data, md.data, nullptr);
    for (int row = 0; row < rows; row += kDf2Rows)
        df2_conv_quant(x.data + row * width, dyn.data + row * stride, stride, base.data, kDf2Rows, width, group,
                       single.data + row * width, sd.data + row * width / 32, nullptr);
    check(cudaDeviceSynchronize());
    if (std::memcmp(merged.data, single.data, rows * width) ||
        std::memcmp(md.data, sd.data, rows * width / 32 * sizeof(float)))
        throw std::runtime_error("convolution crossed a slot boundary");
}

void verify_ring() {
    constexpr int hd = 128, slots = 9, rows = 4;
    Buffer<float> k(rows * hd), v(rows * hd), gamma(hd), rope(rows * hd);
    Buffer<__half> kr(slots * hd), vr(slots * hd);
    Buffer<int32_t> positions(rows + 1);
    Buffer<int64_t> tag(slots);
    std::fill_n(tag.data, slots, -1);
    std::fill_n(gamma.data, hd, 1.f);
    for (int i = 0; i < rows * hd; ++i) {
        k.data[i] = i % 2 ? -1.f : 1.f;
        v.data[i] = (i - 240) / 37.f;
        rope.data[i] = i % hd < 64 ? 1.f : 0.f;
    }
    for (int r = 0; r < rows; ++r) positions.data[r] = r == 3 ? -1 : 8 + r;
    positions.data[rows] = 7;
    strata::kernels::df2_ring_storage(k.data, v.data, gamma.data, positions.data, rope.data,
        reinterpret_cast<float*>(kr.data), reinterpret_cast<float*>(vr.data), slots, rows, 1,
        1e-6f, nullptr, tag.data, positions.data + rows, true);
    check(cudaDeviceSynchronize());
    for (int r = 0; r < 3; ++r) {
        const int s = (8 + r) % slots;
        if (tag.data[s] != ((int64_t(7) << 32) | (8 + r))) throw std::runtime_error("bad ring tag");
        for (int d = 0; d < hd; ++d) {
            if (__half2float(kr.data[s * hd + d]) != k.data[r * hd + d] ||
                __half2float(vr.data[s * hd + d]) != __half2float(__float2half_rn(v.data[r * hd + d])))
                throw std::runtime_error("bad half2 ring write");
        }
    }
    for (int i = 2; i < slots - 1; ++i)
        if (tag.data[i] != -1) throw std::runtime_error("padding wrote a tag");
}

void verify(int nh, int nkv, bool fp16, bool tc) {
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
    Buffer<__half> hk(nkv * slots * hd), hv(nkv * slots * hd);
    if (fp16) for (int i = 0; i < nkv * slots * hd; ++i) {
        hk.data[i] = __float2half_rn(kr.data[i]);
        hv.data[i] = __float2half_rn(vr.data[i]);
    }
    std::vector<int8_t> baseline_codes;
    std::vector<float> baseline_scales;
    for (bool causal : {false, true}) {
        bool used_tc = false;
        df2_attention_storage(q.data, fp16 ? reinterpret_cast<float*>(hk.data) : kr.data,
                          fp16 ? reinterpret_cast<float*>(hv.data) : vr.data, kb.data, vb.data, meta.data, slots, window,
                          part.data, codes.data, scales.data, nh, nkv, nullptr, tags.data, meta.data + 1, causal, fp16, tc, &used_tc);
        if (used_tc != tc) throw std::runtime_error("unexpected SM75 dispatch");
        check(cudaDeviceSynchronize());
        if (!tc && !fp16 && !causal && nh == 32) {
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
                    if (!(std::isfinite(step) && step > 0 && std::abs(expected - actual) <= step + (tc ? 5e-5 : 1e-7))) {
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
        verify_batch_boundaries();
        verify_ring();
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, 0));
        for (bool tc : {false, true}) {
            if (tc && !(prop.major == 7 && prop.minor == 5)) continue;
            for (bool fp16 : {false, true}) {
                verify(16, 2, fp16, tc);
                verify(32, 8, fp16, tc);
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "kernels.hpp"
#include "env.hpp"
#include "cpu_cold_moe.hpp"
#include "moe_down_k.hpp"
#include "qdot.cuh"

// The integer decode reference needs the same immutable GGML codebooks on the host.
#undef GGML_COMMON_IMPL
#undef GGML_COMMON_IMPL_CUDA
#undef GGML_TABLE_BEGIN
#undef GGML_TABLE_END
#define GGML_COMMON_IMPL_CPP
namespace cpu_tables {
#include "strata/quant/strata-quant-common.h"
}
#undef GGML_COMMON_IMPL_CPP

namespace fnx {
void moe_reference_decode_row(uint32_t type, const uint8_t* row, int cols, float* values);
}

namespace {
using namespace fnx;
constexpr float eps = 1e-6f;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T> struct Device {
    T* ptr = nullptr;
    size_t size;
    explicit Device(size_t n) : size(n) { check(cudaMalloc(&ptr, size * sizeof(T))); }
    explicit Device(const std::vector<T>& host) : Device(host.size()) { put(host); }
    ~Device() { cudaFree(ptr); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const std::vector<T>& host) {
        if (host.size() != size) throw std::runtime_error("buffer size");
        check(cudaMemcpy(ptr, host.data(), size * sizeof(T), cudaMemcpyHostToDevice));
    }
    void zero() { check(cudaMemset(ptr, 0, size * sizeof(T))); }
    std::vector<T> get() const {
        std::vector<T> host(size);
        check(cudaMemcpy(host.data(), ptr, size * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
};

std::vector<float> samples(size_t n, std::mt19937& rng, float amplitude = 1.f) {
    std::vector<float> values(n);
    std::uniform_real_distribution<float> distribution(-amplitude, amplitude);
    for (float& value : values) value = distribution(rng);
    return values;
}

void compare(const Device<float>& actual, const Device<float>& expected, float limit, float& maximum, const char* what) {
    const auto a = actual.get(), e = expected.get();
    for (size_t i = 0; i < a.size(); ++i) {
        const float error = std::abs(a[i] - e[i]);
        if (!std::isfinite(a[i]) || !std::isfinite(e[i]) || !(error < limit))
            throw std::runtime_error(std::string(what) + " at " + std::to_string(i) + ": " +
                                     std::to_string(a[i]) + " vs " + std::to_string(e[i]));
        maximum = std::max(maximum, error);
    }
}

void exact(const Device<uint16_t>& actual, const Device<uint16_t>& expected, const char* what) {
    if (actual.get() != expected.get()) throw std::runtime_error(std::string(what) + ": cache mismatch");
}

template <class Block>
std::vector<Block> weights(size_t count, std::mt19937& rng) {
    std::vector<Block> blocks(count);
    for (size_t i = 0; i < count; ++i) {
        Block& block = blocks[i];
        auto* bytes = reinterpret_cast<uint8_t*>(&block);
        for (size_t k = 0; k < sizeof(block); ++k) bytes[k] = (uint8_t) rng();
        const auto d = __float2half(i % 11 == 0 ? 0.f : 0.00025f * (int(i % 9) - 4));
        if constexpr (std::is_same_v<Block, block_q4_K> || std::is_same_v<Block, block_q5_K>)
            block.dm = __halves2half2(d, __float2half(0.0005f));
        else block.d = d;
    }
    return blocks;
}

// Compare the actual grouped CPU dot with the CUDA decode kernel, not a
// second host dequantizer. Use identical packed activations on both sides.
template <class Block, GgmlType type>
void cold_gate(std::mt19937& rng, const char* name) {
    constexpr int rows = 64, blocks = N / 256, nb = N / 32;
    static_assert(sizeof(ColdWire) == sizeof(block_q8_1));
    const auto host = weights<Block>(rows * blocks, rng);
    Device<Block> packed(host);
    const DW gate{packed.ptr, type, N, rows, blocks * sizeof(Block)};
    Device<float> x(samples(MAXT * N, rng, 0.5f)), output(MAXT * rows);
    Device<block_q8_1> y(MAXT * nb);
    quantize_q8_1(x.ptr, y.ptr, N, MAXT, nullptr);
    const auto q = y.get();
    std::vector<ColdQ8> input(q.size());
    for (size_t i = 0; i < q.size(); ++i) {
        auto& a = input[i];
        std::memcpy(static_cast<ColdWire*>(&a), &q[i], sizeof(ColdWire));
        for (int j = 0; j < 32; ++j) a.qsum[j / 16] += a.q[j];
        a.qsum32 = a.qsum[0] + a.qsum[1];
    }
    Device<int> count(std::vector<int>{1});
    float maximum = 0;
    for (int T : {1, 4, 8, 16}) {
        Job job{};
        job.n = T;
        const ColdQ8* inputs[MAXT];
        for (int t = 0; t < T; ++t) {
            job.y[t] = T - 1 - t;
            job.out[t] = t;
            inputs[t] = input.data() + job.y[t] * nb;
        }
        Device<Job> jobs(std::vector<Job>{job});
        check(cudaMemset(output.ptr, 0xff, output.size * sizeof(float)));
        moe_gate_up(gate, 0, jobs.ptr, count.ptr, T * TOPK, y.ptr, output.ptr, nullptr);
        const auto values = output.get();
        for (int r = 0; r < rows; ++r) {
            float result[MAXT];
            cold_dot_batch(type, reinterpret_cast<const char*>(host.data() + r * blocks),
                           inputs, N, T, result, cold_avx2());
            for (int t = 0; t < T; ++t) {
                const float error = std::abs(values[t * rows + r] - result[t]);
                if (!(error < 1e-4f)) throw std::runtime_error(std::string(name) +
                    " CPU cold vs GPU error " + std::to_string(error) + " at T=" + std::to_string(T));
                maximum = std::max(maximum, error);
            }
        }
    }
    std::printf("%s CPU cold vs GPU max abs %.9g\n", name, maximum);
}

template <class Block, GgmlType type>
void native_moe(std::mt19937& rng, int cols, bool down) {
    constexpr int rows = 67, qk = qtraits<type>::qk;
    constexpr int tests = MAXT;
    const size_t row_bytes = cols / qk * sizeof(Block);
    const auto host_w = weights<Block>(rows * cols / qk, rng);
    Device<Block> packed(host_w);
    const DW w{packed.ptr, type, cols, rows, row_bytes};
    std::vector<float> ref_weights(rows * cols);
    for (int r = 0; r < rows; ++r)
        moe_reference_decode_row(type, reinterpret_cast<const uint8_t*>(host_w.data()) + r * row_bytes,
                                 cols, ref_weights.data() + r * cols);

    const auto x = samples(tests * cols, rng);
    Device<float> activations(x), gu(samples(tests * TOPK * 2 * cols, rng));
    Device<block_q8_1> y(tests * cols / 32);
    if (down) swiglu_stacked_q8_1(gu.ptr, y.ptr, cols, tests, nullptr);
    else quantize_q8_1(activations.ptr, y.ptr, cols, tests, nullptr);
    const auto q = y.get();
    std::vector<__half> xh(x.size());
    for (size_t i = 0; i < x.size(); ++i) xh[i] = __float2half(x[i]);
    Device<__half> half_x(xh);

    Job j{};
    BigJob b{};
    j.n = b.n = tests;
    for (int i = 0; i < tests; ++i) {
        j.y[i] = b.y[i] = tests - 1 - i;
        j.out[i] = b.out[i] = i;
    }
    Device<Job> jobs(std::vector<Job>{j});
    Device<BigJob> big(std::vector<BigJob>{b});
    Device<int> count(std::vector<int>{1});
    Device<float> actual(tests * rows), expected(tests * rows);
    std::vector<float> decode(tests * rows), prompt(tests * rows);
    for (int i = 0; i < tests; ++i) {
        for (int r = 0; r < rows; ++r) {
            double d = 0, p = 0;
            for (int c = 0; c < cols; ++c) {
                const auto& a = q[j.y[i] * (cols / 32) + c / 32];
                const float v = ref_weights[r * cols + c];
                d += (double) v * a.qs[c % 32] * __low2float(a.ds);
                p += (double) __half2float(__float2half(v)) * __half2float(xh[j.y[i] * cols + c]);
            }
            decode[i * rows + r] = (float) d;
            prompt[i * rows + r] = (float) p;
        }
    }
    float decode_error = 0, prompt_error = 0;
    expected.put(decode);
    mmvq(w, 0, jobs.ptr, count.ptr, 1, y.ptr, actual.ptr, rows, nullptr);
    compare(actual, expected, 2e-5f, decode_error, "native MMVQ");
    if (down && is_down_256(type)) {
        moe_down_k(w, 0, jobs.ptr, count.ptr, tests * TOPK, gu.ptr, actual.ptr, nullptr);
    } else if (down) {
        moe_down(w, 0, jobs.ptr, count.ptr, tests * TOPK, gu.ptr, actual.ptr, nullptr);
    } else {
        moe_gate_up(w, 0, jobs.ptr, count.ptr, tests * TOPK, y.ptr, actual.ptr, nullptr);
    }
    compare(actual, expected, 2e-5f, decode_error, "native decode");
    if (!down) {
        constexpr int shared_cols = 256;
        Device<float> shared_gu(samples(tests * 2 * shared_cols, rng));
        Device<block_q8_1> shared_y(tests * shared_cols / 32);
        std::vector<int8_t> codes(N * shared_cols);
        for (auto& value : codes) value = (int8_t) rng();
        Device<int8_t> shared_w(codes);
        Device<uint16_t> shared_scales(std::vector<uint16_t>(N * shared_cols / 32, 0x1419));
        const Q8S shared{shared_w.ptr, shared_scales.ptr};
        Device<float> shared_out(tests * N), shared_ref(tests * N);
        constexpr int active = tests - 1;   // full tiles and a partial last tile
        j.n = active;
        jobs.put(std::vector<Job>{j});
        swiglu_stacked_q8_1(shared_gu.ptr, shared_y.ptr, shared_cols, active, nullptr);
        q8s_gemv(shared, N, shared_cols, shared_y.ptr, shared_ref.ptr, N, active, nullptr);
        check(cudaMemset(shared_out.ptr + active * N, 0, N * sizeof(float)));
        check(cudaMemset(shared_ref.ptr + active * N, 0, N * sizeof(float)));
        moe_gate_up(w, 0, jobs.ptr, count.ptr, active * TOPK, y.ptr, actual.ptr, nullptr,
                    &shared, shared_cols, shared_gu.ptr, shared_out.ptr);
        compare(shared_out, shared_ref, 2e-5f, decode_error, "native fused shared expert");
        compare(actual, expected, 2e-5f, decode_error, "native fused routed expert");
    }
    if (down && is_down_256(type)) {
        moe_down_big_k(w, 0, big.ptr, count.ptr, 1, gu.ptr, actual.ptr, nullptr);
    } else if (down) {
        moe_down_big(w, 0, big.ptr, count.ptr, 1, gu.ptr, actual.ptr, nullptr);
    } else {
        moe_gate_up_big(w, 0, big.ptr, count.ptr, 1, y.ptr, actual.ptr, nullptr);
    }
    compare(actual, expected, 2e-5f, decode_error, "native prompt vector fallback");
    expected.put(prompt);
    const auto* h = reinterpret_cast<const uint16_t*>(half_x.ptr);
    if (down) moe_down_mma(w, 0, big.ptr, count.ptr, 1, h, actual.ptr, nullptr);
    else moe_gate_up_mma(w, 0, big.ptr, count.ptr, 1, h, actual.ptr, nullptr);
    compare(actual, expected, 2e-5f, prompt_error, "native prompt MMA");
    std::printf("native type=%d cols=%d down=%d max abs decode %.9g prompt %.9g\n",
                type, cols, down, decode_error, prompt_error);
}

// Reuse a bank larger than L2, with the same weights, expert jobs and activations for both encodings.
void micro_q2(std::mt19937& rng, int cols, int rows, bool down) {
    constexpr int experts = 40, repeats = 100;
    const auto q2 = weights<block_q2_0>(experts * rows * cols / 64, rng);
    std::vector<block_q4_0> q4(q2.size() * 2);
    for (size_t i = 0; i < q2.size(); ++i) {
        auto code = [&](int j) { return (q2[i].qs[j / 4] >> (2 * (j % 4))) & 3; };
        for (int h = 0; h < 2; ++h) {
            auto& b = q4[2 * i + h];
            b.d = q2[i].d;
            for (int j = 0; j < 16; ++j) b.qs[j] = (code(32 * h + j) + 7) | ((code(32 * h + j + 16) + 7) << 4);
        }
    }
    Device<block_q2_0> w2(q2);
    Device<block_q4_0> w4(q4);
    const DW w[] = {{w2.ptr, T_Q2_0, cols, rows, (size_t) cols / 64 * 18},
                    {w4.ptr, T_Q4_0, cols, rows, (size_t) cols / 32 * 18}};
    Device<float> x(samples(MAXT * cols, rng)), gu(samples(MAXT * TOPK * 2 * cols, rng));
    Device<block_q8_1> y(MAXT * cols / 32);
    Device<float> out(MAXT * experts * rows);
    quantize_q8_1(x.ptr, y.ptr, cols, MAXT, nullptr);
    for (int T : {1, 4, 8, 16}) {
        std::vector<Job> h_jobs(experts);
        for (int e = 0; e < experts; ++e) {
            auto& j = h_jobs[e];
            j.w = e;
            j.n = T;
            for (int t = 0; t < T; ++t) {
                j.y[t] = t;
                j.out[t] = e * T + t;
            }
        }
        Device<Job> jobs(h_jobs);
        const int per_launch = T * TOPK < experts ? std::gcd(T * TOPK, experts) : experts;
        Device<int> count(std::vector<int>{per_launch});
        float us[2];
        for (int k = 0; k < 2; ++k) {
            cudaEvent_t start, stop;
            check(cudaEventCreate(&start));
            check(cudaEventCreate(&stop));
            auto sweep = [&] {
                for (int first = 0; first < experts; first += per_launch) {
                    const size_t stride = w[k].row_bytes * rows;
                    if (down) moe_down(w[k], stride, jobs.ptr + first, count.ptr, T * TOPK, gu.ptr, out.ptr, nullptr);
                    else moe_gate_up(w[k], stride, jobs.ptr + first, count.ptr, T * TOPK, y.ptr, out.ptr, nullptr);
                }
            };
            sweep();
            check(cudaEventRecord(start));
            for (int i = 0; i < repeats; ++i) sweep();
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            float elapsed;
            check(cudaEventElapsedTime(&elapsed, start, stop));
            check(cudaEventDestroy(start));
            check(cudaEventDestroy(stop));
            us[k] = 1000 * elapsed / (repeats * (experts / per_launch));
        }
        std::printf("%s,%d,%d,%d,%.3f,%.3f,%.4f\n", down ? "down" : "gate_up", cols, rows, T, us[0], us[1], us[1] / us[0]);
    }
}

// Scalar CPU reference for one packed 32-column group. Keep the signed
// integer divisions here: dequantizing to float first loses the truncation.
template <class Block>
double cpu_group(const Block& w, int group, const block_q8_1& a) {
    int dot[2] = {};
    unsigned aux = 0;
    if constexpr (std::is_same_v<Block, block_iq2_xxs>)
        std::memcpy(&aux, w.qs + group * 4 + 2, 4);
    if constexpr (std::is_same_v<Block, block_iq3_xxs>)
        std::memcpy(&aux, w.qs + 64 + group * 4, 4);
    for (int k = 0; k < 32; ++k) {
        const int i = k / 8;
        int v;
        if constexpr (std::is_same_v<Block, block_q2_0>) {
            v = ((w.qs[group * 8 + k/4] >> (2*(k%4))) & 3) - 1;
        } else if constexpr (std::is_same_v<Block, block_q4_0> || std::is_same_v<Block, block_iq4_nl>) {
            v = (w.qs[k%16] >> (4*(k/16))) & 15;
            if constexpr (std::is_same_v<Block, block_iq4_nl>) v = cpu_tables::kvalues_iq4nl[v];
        } else {
            unsigned signs;
            if constexpr (std::is_same_v<Block, block_iq3_xxs>) {
                const unsigned grid = cpu_tables::iq3xxs_grid[w.qs[8*group+k/4]];
                v = (grid >> (8*(k%4))) & 255;
                signs = cpu_tables::ksigns_iq2xs[(aux >> (7*i)) & 127];
            } else {
                uint64_t grid;
                if constexpr (std::is_same_v<Block, block_iq2_xxs>) {
                    const auto* codes = reinterpret_cast<const uint8_t*>(w.qs + 4*group);
                    grid = cpu_tables::iq2xxs_grid[codes[i]];
                    signs = cpu_tables::ksigns_iq2xs[(aux >> (7*i)) & 127];
                } else if constexpr (std::is_same_v<Block, block_iq2_xs>) {
                    const unsigned code = w.qs[4*group+i];
                    grid = cpu_tables::iq2xs_grid[code & 511];
                    signs = cpu_tables::ksigns_iq2xs[code >> 9];
                } else {
                    const int code = w.qs[4*group+i] + 256*((w.qh[group] >> (2*i)) & 3);
                    grid = cpu_tables::iq2s_grid[code];
                    signs = w.qs[32+4*group+i];
                }
                v = (grid >> (8*(k%8))) & 255;
            }
            if ((signs >> (k%8)) & 1) v = -v;
        }
        dot[k/16] += v * a.qs[k];
    }
    const int total = dot[0] + dot[1];
    const double dw = __half2float(w.d), d = dw * __low2float(a.ds);
    if constexpr (std::is_same_v<Block, block_iq2_xxs>) return d * total * (1 + 2*(aux >> 28)) / 8;
    if constexpr (std::is_same_v<Block, block_iq2_xs> || std::is_same_v<Block, block_iq2_s>) {
        const int lo = w.scales[group] & 15, hi = w.scales[group] >> 4;
        if constexpr (std::is_same_v<Block, block_iq2_s>) return d * ((dot[0]*lo + dot[1]*hi + total/2)/4);
        return d * (dot[0]*(1+2*lo) + dot[1]*(1+2*hi)) / 8;
    }
    if constexpr (std::is_same_v<Block, block_iq3_xxs>) return d * ((int(aux >> 28)*total + total/2)/2);
    if constexpr (std::is_same_v<Block, block_q4_0>) return d * total - dw * 8 * __high2float(a.ds);
    return d * total;
}

template <class Block, GgmlType type, bool DOWN>
void fnx_case(std::mt19937& rng, const char* name, bool micro) {
    constexpr int cols = DOWN ? 320 : 2560, rows = DOWN ? 2560 : 640;
    constexpr int nb = cols/32, groups = qtraits<type>::qk/32, blocks = nb/groups;
    // Rotate through four banks of TOPK experts. Every token uses each
    // expert in its bank once, and every down activation has its own pair.
    const int banks = micro ? 4 : 1, experts = micro ? TOPK : 1;
    const auto host = weights<Block>((size_t)banks * experts * rows * blocks, rng);
    Device<Block> packed(host);
    const size_t stride = rows * blocks * sizeof(Block);
    const DW w{packed.ptr, type, cols, rows, blocks * sizeof(Block)};
    Device<float> gu(samples(MAXT*TOPK*2*cols, rng)), x(samples(MAXT*cols, rng));
    Device<block_q8_1> y((DOWN ? TOPK : 1)*MAXT*nb);
    if constexpr (DOWN) swiglu_stacked_q8_1(gu.ptr, y.ptr, cols, MAXT*TOPK, nullptr);
    else quantize_q8_1(x.ptr, y.ptr, cols, MAXT, nullptr);
    Device<float> out(MAXT*TOPK*rows);
    Device<int> count(std::vector<int>{experts});
    std::vector<float> reference;
    if (!micro) {
        const auto q = y.get();
        reference.resize(MAXT*rows);
        for (int t = 0; t < MAXT; ++t) {
            const int input = DOWN ? t*TOPK : t;
            for (int r = 0; r < rows; ++r) {
                double sum = 0;
                for (int u = 0; u < nb; ++u)
                    sum += cpu_group(host[r*blocks + u/groups], u%groups, q[input*nb+u]);
                reference[t*rows+r] = (float)sum;
            }
        }
    }
    const bool invariant = DOWN ? env_int("FNX_MOE_DOWN_TREE_REDUCE", 1) != 0 :
                                   type == T_IQ3_XXS && env_int("FNX_LOWQ_UNIFORM_T", 1) != 0;
    std::vector<float> previous(MAXT * rows);
    for (int T = 1; T <= MAXT; ++T) {
        if ((micro || !invariant) && T != 1 && T != 4 && T != 8 && T != 16) continue;
        std::vector<Job> batch(banks*experts);
        for (int e = 0; e < banks*experts; ++e) {
            auto& j = batch[e];
            j.n = T;
            j.w = e;
            for (int t = 0; t < T; ++t) {
                const int token = T-1-t;
                j.y[t] = DOWN ? token*TOPK + e%experts : token;
                j.out[t] = t*TOPK + e%experts;
            }
        }
        Device<Job> jobs(batch);
        auto launch = [&](int bank) {
            const Job* j = jobs.ptr + bank*experts;
            if constexpr (DOWN) moe_down(w, stride, j, count.ptr, T*TOPK, gu.ptr, out.ptr, nullptr);
            else moe_gate_up(w, stride, j, count.ptr, T*TOPK, y.ptr, out.ptr, nullptr);
        };
        if (micro) {
            constexpr int repeats = 100;
            cudaEvent_t start, stop;
            check(cudaEventCreate(&start));
            check(cudaEventCreate(&stop));
            for (int b = 0; b < banks; ++b) launch(b);
            check(cudaEventRecord(start));
            for (int i = 0; i < repeats; ++i) launch(i%banks);
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            float elapsed;
            check(cudaEventElapsedTime(&elapsed, start, stop));
            check(cudaEventDestroy(start));
            check(cudaEventDestroy(stop));
            std::printf("%s,%s,%d,%d,%d,%.3f\n", name, DOWN ? "down" : "gate_up", cols, rows, T, 1000*elapsed/repeats);
        } else {
            check(cudaMemset(out.ptr, 0xff, out.size*sizeof(float)));
            launch(0);
            const auto values = out.get();
            float maximum = 0;
            for (int t = 0; t < T; ++t) {
                if (invariant) {
                    // Job rows are reversed. Compare the same input token at
                    // every width, including the T=3 -> 4 dispatch boundary.
                    const int input = T - 1 - t;
                    auto* saved = previous.data() + input * rows;
                    const auto* current = values.data() + t * TOPK * rows;
                    if (input < T - 1 && std::memcmp(current, saved, rows * sizeof(float)))
                        throw std::runtime_error(std::string(name) + " window mismatch T=" +
                                                 std::to_string(T) + " token=" + std::to_string(input));
                    std::copy_n(current, rows, saved);
                }
                for (int r = 0; r < rows; ++r) {
                    const float error = std::abs(values[t*TOPK*rows+r] - reference[(T-1-t)*rows+r]);
                    if (!(error < 2e-5f)) throw std::runtime_error(std::string(name) + " CPU decode error " +
                        std::to_string(error) + " at T=" + std::to_string(T) + " row=" + std::to_string(r));
                    maximum = std::max(maximum, error);
                }
            }
            std::printf("%s %s T=%d CPU max abs %.9g\n", name, DOWN ? "down" : "gate_up", T, maximum);
        }
    }
}

#if !FNX_Q4_35B && !FNX_27B
template<class Block, GgmlType type, int cols>
void split_down_case(std::mt19937& rng) {
    constexpr int rows = 137, blocks = cols / qtraits<type>::qk;
    const size_t stride = rows * blocks * sizeof(Block);
    Device<Block> packed(weights<Block>(TOPK * rows * blocks, rng));
    const DW w{packed.ptr, type, cols, rows, blocks * sizeof(Block)};
    const auto single = is_down_256(type) ? moe_down_k : moe_down;
    const auto split = is_down_256(type) ? moe_down_k_jobs : moe_down_jobs;
    const auto values = samples(MAXT * TOPK * 2 * cols, rng);
    auto hot = values, cold = values;
    // A full-window prepass on either stream poisons the other stream's rows.
    for (int e = 0; e < MAXT * TOPK; ++e)
        std::fill_n((e % TOPK < 3 ? cold : hot).data() + e * 2 * cols, 2 * cols, 0.f);
    Device<float> all(values), a(hot), b(cold);
    Device<int> counts(std::vector<int>{TOPK, 3, TOPK - 3});
    Device<Job> jobs(TOPK);
    cudaStream_t stream[2]{};
    for (auto& s : stream) check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    for (int T : {1, 2, 3, 4, 7, 8, 9, 16}) {
        const int pairs = T * TOPK;
        Device<float> ref(pairs * rows), result(pairs * rows);
        std::vector<Job> h(TOPK);
        for (int j = 0; j < TOPK; ++j) {
            h[j].w = j;
            h[j].n = T;
            for (int i = 0; i < T; ++i) h[j].y[i] = h[j].out[i] = (T - 1 - i) * TOPK + j;
        }
        jobs.put(h);
        single(w, stride, jobs.ptr, counts.ptr, pairs, all.ptr, ref.ptr, nullptr);
        const auto expected = ref.get();
        for (int pass = 0; pass < 4; ++pass) {
            check(cudaMemset(result.ptr, 0xff, expected.size() * sizeof(float)));
            check(cudaStreamSynchronize(nullptr));
            for (int i = 0; i < 2; ++i) {
                const int side = i ^ (pass & 1);
                split(w, stride, jobs.ptr + 3 * side, counts.ptr + 1 + side, pairs,
                      side ? b.ptr : a.ptr, result.ptr, stream[side]);
            }
            for (auto s : stream) check(cudaStreamSynchronize(s));
            if (std::memcmp(result.get().data(), expected.data(), expected.size() * sizeof(float)))
                throw std::runtime_error("split down mismatch type=" + std::to_string(type) + " T=" + std::to_string(T));
        }
    }
    for (auto s : stream) check(cudaStreamDestroy(s));
}
#endif

void fnx_cases(std::mt19937& rng, bool micro) {
    fnx_case<block_q2_0, T_Q2_0, false>(rng, "Q2_0", micro);
    fnx_case<block_iq2_xs, T_IQ2_XS, false>(rng, "IQ2_XS", micro);
    fnx_case<block_iq2_xxs, T_IQ2_XXS, false>(rng, "IQ2_XXS", micro);
    fnx_case<block_iq2_s, T_IQ2_S, false>(rng, "IQ2_S", micro);
    fnx_case<block_iq3_xxs, T_IQ3_XXS, false>(rng, "IQ3_XXS", micro);
    fnx_case<block_q2_0, T_Q2_0, true>(rng, "Q2_0", micro);
    fnx_case<block_q4_0, T_Q4_0, true>(rng, "Q4_0", micro);
    fnx_case<block_iq4_nl, T_IQ4_NL, true>(rng, "IQ4_NL", micro);
#if !FNX_Q4_35B && !FNX_27B
    if (!micro) {
        split_down_case<block_q2_0, T_Q2_0, 320>(rng);
        split_down_case<block_iq3_xxs, T_IQ3_XXS, 256>(rng);
    }
#endif
}

template <class Block, GgmlType type>
void moe(std::mt19937& rng, const char* name, int ffs) {
    constexpr int rows = 35;
    Device<Block> gate_w(weights<Block>(rows * N / 256, rng)), down_w(weights<Block>(rows * ffs / 256, rng));
    const DW gate{gate_w.ptr, type, N, rows, N / 256 * sizeof(Block)};
    const DW down{down_w.ptr, type, ffs, rows, ffs / 256 * sizeof(Block)};
    Device<float> x(samples(MAXT * N, rng, 0.5f)), gu(samples(MAXT * TOPK * 2 * ffs, rng));
    Device<block_q8_1> y(MAXT * N / 32);
    Device<float> actual(MAXT * rows), expected(MAXT * rows);
    constexpr int shared_ffs = 256;
    Device<float> shared_gu(samples(MAXT * 2 * shared_ffs, rng));
    Device<block_q8_1> shared_hq(MAXT * shared_ffs / 32);
    std::vector<int8_t> shared_weights(N * shared_ffs);
    for (auto& weight : shared_weights) weight = (int8_t) rng();
    Device<int8_t> shared_w(shared_weights);
    Device<uint16_t> shared_scale(std::vector<uint16_t>(N * shared_ffs / 32, 0x1419));
    const Q8S shared_down{shared_w.ptr, shared_scale.ptr};
    Device<float> shared_out(MAXT * N), shared_ref(MAXT * N);
    Device<Job> job(1);
    Device<BigJob> big(1);
    Device<int> njobs(std::vector<int>{1});
    quantize_q8_1(x.ptr, y.ptr, N, MAXT, nullptr);
    float gate_error = 0, down_error = 0, shared_error = 0;
    for (int T : {1, 2, 3, 4, 7, 8, 9, 13, 16}) {
        shared_out.zero();
        shared_ref.zero();
        swiglu_stacked_q8_1(shared_gu.ptr, shared_hq.ptr, shared_ffs, T, nullptr);
        q8s_gemv(shared_down, N, shared_ffs, shared_hq.ptr, shared_ref.ptr, N, T, nullptr);
        for (int n = 1; n <= T; ++n) {
            Job small{};
            BigJob large{};
            small.n = large.n = n;
            for (int j = 0; j < n; ++j) {
                small.y[j] = large.y[j] = (5 * j + 1) % T;
                small.out[j] = large.out[j] = (j + 1) % T;
            }
            job.put({small});
            big.put({large});
            actual.zero();
            expected.zero();
            moe_gate_up(gate, 0, job.ptr, njobs.ptr, T * TOPK, y.ptr, actual.ptr, nullptr);
            moe_gate_up_big(gate, 0, big.ptr, njobs.ptr, 1, y.ptr, expected.ptr, nullptr);
            compare(actual, expected, 1e-4f, gate_error, "gate|up");
            if (n == T) {
                actual.zero();
                moe_gate_up(gate, 0, job.ptr, njobs.ptr, T * TOPK, y.ptr, actual.ptr, nullptr,
                            &shared_down, shared_ffs, shared_gu.ptr, shared_out.ptr);
                compare(actual, expected, 1e-4f, gate_error, "fused gate|up");
                compare(shared_out, shared_ref, 1e-4f, shared_error, "shared down");
            }

            for (int j = 0; j < n; ++j) small.y[j] = large.y[j] = small.y[j] * TOPK + TOPK - 1;
            job.put({small});
            big.put({large});
            actual.zero();
            expected.zero();
            moe_down_k(down, 0, job.ptr, njobs.ptr, T * TOPK, gu.ptr, actual.ptr, nullptr);
            moe_down_big_k(down, 0, big.ptr, njobs.ptr, 1, gu.ptr, expected.ptr, nullptr);
            compare(actual, expected, 1e-4f, down_error, "down");
        }
    }
    std::printf("%s ffs=%d gate|up max abs %.9g down max abs %.9g shared max abs %.9g\n",
                name, ffs, gate_error, down_error, shared_error);
}

void lanes(int T, bool q8, std::mt19937& rng) {
    const auto residual = samples(T * D, rng);
    const auto history = samples(T * 9 * D, rng);
    Device<float> r(residual), r_ref(residual), h(history), h_ref(history);
    Device<float> key(samples(T * D, rng)), value(samples(T * N, rng)), norm(samples(D, rng)), conv(samples(4 * D, rng));
    Device<float> scratch(2 * D);
    std::vector<float*> history_ptrs;
    for (int t = 0; t < T; ++t) history_ptrs.push_back(h.ptr + t * 9 * D);
    Device<float*> histories(history_ptrs);
    ple_post_lanes(r.ptr, key.ptr, value.ptr, norm.ptr, norm.ptr, norm.ptr, conv.ptr, histories.ptr, T, eps, nullptr);
    for (int t = 0; t < T; ++t)
        ple_post(r_ref.ptr + t * D, key.ptr + t * D, value.ptr + t * N, norm.ptr, norm.ptr, norm.ptr, conv.ptr,
                 h_ref.ptr + t * 9 * D, nullptr, 1, eps, nullptr, scratch.ptr);
    float ple_error = 0;
    compare(r, r_ref, 1e-5f, ple_error, "PLE residual");
    compare(h, h_ref, 1e-5f, ple_error, "PLE history");

    std::vector<int> positions, physical_pages, rotary(64 * 3);
    for (int t = 0; t < T; ++t) {
        positions.push_back(QSA_DECODE_ROWS - QSA_RAW_TAIL + t);
        physical_pages.push_back(T - t - 1);
    }
    for (int i = 0; i < 64; ++i)
        for (int k = 0; k < 3; ++k) rotary[i * 3 + k] = i / 2 + 7 * k;
    Device<int> pos(positions), pt(physical_pages), rope_tab(rotary);
    std::vector<const int*> pos_ptrs, pt_ptrs, rope_ptrs;
    for (int t = 0; t < T; ++t) {
        pos_ptrs.push_back(pos.ptr + t);
        pt_ptrs.push_back(pt.ptr + t);
        rope_ptrs.push_back(t % 2 ? rope_tab.ptr : nullptr);
    }
    Device<const int*> pos_rows(pos_ptrs), pt_rows(pt_ptrs), rope_rows(rope_ptrs);
    const LaneRows lr{pos_rows.ptr, pt_rows.ptr};
    const KvPages pages{nullptr, kvp_page(0, q8), kvp_rows(0), q8};
    const int ring_len = QSA_DECODE_ROWS * QSA_KEY, index_cols = QSA_HEADS * QSA_KEY;
    std::vector<uint16_t> raw((size_t) T * ring_len);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = 0x2c00u + (i % 4096);
    Device<uint16_t> ring(raw), ring_ref(raw), pool(T * pages.page), pool_ref(T * pages.page);
    pool.zero();
    pool_ref.zero();
    std::vector<uint16_t*> ring_ptrs;
    for (int t = 0; t < T; ++t) ring_ptrs.push_back(ring.ptr + (size_t) t * ring_len);
    Device<uint16_t*> rings(ring_ptrs);
    Device<float> idx(samples(T * qsa_rows(), rng)), query(T * index_cols), query_ref(T * index_cols);
    qsa_index_lanes(idx.ptr, norm.ptr, norm.ptr, rings.ptr, pool.ptr, pages, query.ptr, lr, T, eps, {}, rope_rows.ptr, nullptr);
    for (int t = 0; t < T; ++t) {
        KvPages pg = pages;
        pg.pt = pt.ptr + t;
        Rope rope;
        rope.tab = rope_ptrs[t];
        qsa_index(idx.ptr + t * qsa_rows(), norm.ptr, norm.ptr, ring_ref.ptr + (size_t) t * ring_len, pool_ref.ptr, pg,
                  query_ref.ptr + t * index_cols, pos.ptr + t, 1, eps, rope, nullptr);
    }
    float qsa_error = 0;
    compare(query, query_ref, 1e-5f, qsa_error, "QSA query");
    exact(ring, ring_ref, "QSA ring");
    exact(pool, pool_ref, "QSA pooled keys");

    constexpr int qcols = NQH * 2 * HD, kvcols = NKVH * HD;
    const auto qg_host = samples(T * qcols, rng), k_host = samples(T * kvcols, rng);
    Device<float> qg(qg_host), qg_ref(qg_host), k(k_host), k_ref(k_host), v(samples(T * kvcols, rng));
    Device<uint16_t> kc(T * pages.page), vc(T * pages.page), kc_ref(T * pages.page), vc_ref(T * pages.page);
    for (auto* cache : {&kc, &vc, &kc_ref, &vc_ref}) cache->zero();
    attn_prep_append_lanes(qg.ptr, k.ptr, v.ptr, norm.ptr, norm.ptr, kc.ptr, vc.ptr, pages, 0, T, lr, eps, {}, rope_rows.ptr, nullptr);
    for (int t = 0; t < T; ++t) {
        KvPages pg = pages;
        pg.pt = pt.ptr + t;
        Rope rope;
        rope.tab = rope_ptrs[t];
        attn_prep(qg_ref.ptr + t * qcols, k_ref.ptr + t * kvcols, norm.ptr, norm.ptr, NQH, NKVH, pos.ptr + t, 1, eps, rope, nullptr);
        kv_append(k_ref.ptr + t * kvcols, v.ptr + t * kvcols, kc_ref.ptr, vc_ref.ptr, pg, 0, 1, pos.ptr + t, nullptr);
    }
    float attn_error = 0;
    compare(qg, qg_ref, 1e-5f, attn_error, "attention query");
    compare(k, k_ref, 1e-5f, attn_error, "attention key");
    exact(kc, kc_ref, "attention key cache");
    exact(vc, vc_ref, "attention value cache");
    std::printf("T=%d kv_q8=%d max abs PLE %.9g QSA %.9g attention %.9g\n", T, q8, ple_error, qsa_error, attn_error);
}
}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    try {
        std::mt19937 rng(0x536c17);
        if (argc == 2 && std::strcmp(argv[1], "--micro-q2") == 0) {
            if (FF_CARD_MAX < 320) throw std::runtime_error("the microbenchmark needs the Flash-Next two-card FF width");
            std::puts("projection,cols,rows,t,q2_0_us,q4_0_us,q2_0_speedup");
            micro_q2(rng, 2560, 640, false);
            micro_q2(rng, 320, 2560, true);
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--micro-fnx-moe") == 0) {
            if (N != 2560 || FF_CARD_MAX < 320) throw std::runtime_error("requires the two-card Flash-Next build");
            std::puts("quant,projection,cols,rows,t,us");
            fnx_cases(rng, true);
            return 0;
        }
        if (N == 2560 && FF_CARD_MAX >= 320) fnx_cases(rng, false);
        std::mt19937 cold_rng(0x536c17);
        cold_gate<block_q4_K, T_Q4_K>(cold_rng, "Q4_K");
        cold_gate<block_q5_K, T_Q5_K>(cold_rng, "Q5_K");
        cold_gate<block_q6_K, T_Q6_K>(cold_rng, "Q6_K");
        cold_gate<block_iq3_xxs, T_IQ3_XXS>(cold_rng, "IQ3_XXS");
        cold_gate<block_iq4_xs, T_IQ4_XS>(cold_rng, "IQ4_XS");
        native_moe<block_q2_0, T_Q2_0>(rng, 2560, false);
        native_moe<block_q2_0, T_Q2_0>(rng, FF_CARD_MAX >= 320 ? 320 : 256, true);
        native_moe<block_iq2_xxs, T_IQ2_XXS>(rng, 2560, false);
        native_moe<block_iq2_xs, T_IQ2_XS>(rng, 2560, false);
        native_moe<block_iq2_xxs, T_IQ2_XXS>(rng, 256, true);
        native_moe<block_iq2_xs, T_IQ2_XS>(rng, 256, true);
        moe<block_iq4_xs, T_IQ4_XS>(rng, "IQ4_XS", 256);
        moe<block_iq2_s, T_IQ2_S>(rng, "IQ2_S", 256);
        moe<block_iq3_xxs, T_IQ3_XXS>(rng, "IQ3_XXS", 256);
        moe<block_iq3_s, T_IQ3_S>(rng, "IQ3_S", 256);
        moe<block_q6_K, T_Q6_K>(rng, "Q6_K", 256);
        moe<block_q4_K, T_Q4_K>(rng, "Q4_K", 256);
        if (FF_CARD_MAX >= 512) moe<block_q6_K, T_Q6_K>(rng, "Q6_K", 512);
        for (int T : {1, 4, 16})
            for (bool q8 : {false, true}) lanes(T, q8, rng);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

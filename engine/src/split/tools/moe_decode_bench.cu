#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels.hpp"
#include "moe_down_k.hpp"
#include "qdot.cuh"

namespace {
using namespace fnx;
constexpr int ffs = 256, gu_rows = 2 * ffs, samples = 200;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T> struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t count) {
        check(cudaMalloc(&data, count * sizeof(T)));
        check(cudaMemset(data, 0, count * sizeof(T)));
    }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void put(const std::vector<T>& values) {
        check(cudaMemcpy(data, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};

template <class Launch>
void time(const char* quant, const char* operation, int tokens, int jobs, Launch launch) {
    cudaEvent_t starts[samples], stops[samples];
    for (int i = 0; i < samples; ++i) {
        check(cudaEventCreate(&starts[i]));
        check(cudaEventCreate(&stops[i]));
    }
    for (int i = 0; i < 20; ++i) launch();
    check(cudaDeviceSynchronize());
    for (int i = 0; i < samples; ++i) {
        check(cudaEventRecord(starts[i]));
        launch();
        check(cudaEventRecord(stops[i]));
    }
    check(cudaDeviceSynchronize());
    float elapsed[samples];
    for (int i = 0; i < samples; ++i) {
        check(cudaEventElapsedTime(&elapsed[i], starts[i], stops[i]));
        check(cudaEventDestroy(starts[i]));
        check(cudaEventDestroy(stops[i]));
    }
    std::sort(elapsed, elapsed + samples);
    std::printf("%s,%s,%d,%d,%.3f\n", quant, operation, tokens, jobs,
                500.0f * (elapsed[samples / 2 - 1] + elapsed[samples / 2]));
}

std::vector<Job> routes(int T) {
    const int count = T == 1 ? 8 : T == 8 ? 56 : 100;
    std::vector<Job> jobs(count);
    std::vector<int> tokens(T);
    std::iota(tokens.begin(), tokens.end(), 0);
    std::mt19937 rng(57);
    int extra = T * TOPK - count;
    std::vector<int> pairs(T);
    for (int i = 0; i < count; ++i) {
        Job& job = jobs[i];
        job.w = i;
        job.n = 1;
        if (extra > 0 && (i == 0 || i % 3 == 0)) {
            const int added = std::min({extra, T - 1, i == 0 && T == 16 ? 4 : 1});
            job.n += added;
            extra -= added;
        }
        std::shuffle(tokens.begin(), tokens.end(), rng);
        std::stable_sort(tokens.begin(), tokens.end(), [&](int a, int b) { return pairs[a] < pairs[b]; });
        for (int j = 0; j < job.n; ++j) {
            const int token = tokens[j];
            job.y[j] = token;
            job.out[j] = token * TOPK + pairs[token]++;
        }
    }
    return jobs;
}

template <class Block, GgmlType Type>
void moe(const char* quant, const block_q8_1* y, const float* shared_gu, const Q8S& shared_w) {
    constexpr size_t gate_row = N / 256 * sizeof(Block), down_row = ffs / 256 * sizeof(Block);
    Buffer<unsigned char> gate_w(100 * gu_rows * gate_row), down_w(100 * N * down_row);
    const DW gate{gate_w.data, Type, N, gu_rows, gate_row}, down{down_w.data, Type, ffs, N, down_row};
    Buffer<Job> jobs(100);
    Buffer<int> njobs(1);
    Buffer<float> gu(MAXT * TOPK * gu_rows), out(MAXT * TOPK * N), shared_out(MAXT * N);
    Buffer<block_q8_1> shared_hq(MAXT * ffs / 32);
    cudaStream_t shared_stream;
    cudaEvent_t fork, join;
    check(cudaStreamCreateWithFlags(&shared_stream, cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
    check(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
    for (int T : {1, 8, 16}) {
        auto batch = routes(T);
        const int count = (int) batch.size();
        njobs.put({count});
        jobs.put(batch);
        time(quant, "gate_fused", T, count, [&] {
            moe_gate_up(gate, gu_rows * gate_row, jobs.data, njobs.data, T * TOPK, y, gu.data, nullptr,
                        &shared_w, ffs, shared_gu, shared_out.data);
        });
        time(quant, "gate_separate", T, count, [&] {
            moe_gate_up(gate, gu_rows * gate_row, jobs.data, njobs.data, T * TOPK, y, gu.data, nullptr);
            swiglu_stacked_q8_1(shared_gu, shared_hq.data, ffs, T, nullptr);
            q8s_gemv(shared_w, N, ffs, shared_hq.data, shared_out.data, N, T, nullptr);
        });
        time(quant, "gate_overlap", T, count, [&] {
            check(cudaEventRecord(fork));
            check(cudaStreamWaitEvent(shared_stream, fork));
            swiglu_stacked_q8_1(shared_gu, shared_hq.data, ffs, T, shared_stream);
            q8s_gemv(shared_w, N, ffs, shared_hq.data, shared_out.data, N, T, shared_stream);
            check(cudaEventRecord(join, shared_stream));
            moe_gate_up(gate, gu_rows * gate_row, jobs.data, njobs.data, T * TOPK, y, gu.data, nullptr);
            check(cudaStreamWaitEvent(nullptr, join));
        });
        for (auto& job : batch)
            for (int j = 0; j < job.n; ++j) job.y[j] = job.out[j];
        jobs.put(batch);
        std::vector<float> gate_output(T * TOPK * gu_rows);
        std::mt19937 rng(313);
        std::uniform_real_distribution<float> value(-0.5f, 0.5f);
        for (auto& v : gate_output) v = value(rng);
        gu.put(gate_output);
        time(quant, "down", T, count, [&] {
            moe_down_k(down, N * down_row, jobs.data, njobs.data, T * TOPK, gu.data, out.data, nullptr);
        });
    }
    check(cudaEventDestroy(join));
    check(cudaEventDestroy(fork));
    check(cudaStreamDestroy(shared_stream));
}

#ifndef BENCH_BASELINE
void set_option(const char* name, const char* value) {
#ifdef _WIN32
    const int rc = _putenv_s(name, value);
#else
    const int rc = setenv(name, value, 1);
#endif
    if (rc) throw std::runtime_error(name);
}

void ab_qkvz_8192(block_q8_1* y, const float* x) {
    constexpr int rows = 8192, ab_rows = 2 * NVH / NCARD;
    Buffer<int8_t> q(rows * N), tq(MAXT * N);
    Buffer<uint16_t> d(rows * N / 32);
    Buffer<float> td(MAXT * N / 32), ab_w(ab_rows * N);
    Buffer<float> qkvz(MAXT * rows), ab(MAXT * ab_rows);
    Buffer<float> qkvz_ref(MAXT * rows), ab_ref(MAXT * ab_rows);
    const Q8S weights{q.data, d.data};
    std::mt19937 rng(8192);
    std::uniform_int_distribution<int> quants(-127, 127), scales(0x2000, 0x3400);
    std::uniform_real_distribution<float> f32(-0.5f, 0.5f);
    std::vector<int8_t> q_host(rows * N);
    for (auto& v : q_host) v = (int8_t) quants(rng);
    q.put(q_host);
    std::vector<uint16_t> d_host(rows * N / 32);
    for (auto& v : d_host) v = (uint16_t) scales(rng);
    d.put(d_host);
    std::vector<float> w_host(ab_rows * N);
    for (auto& v : w_host) v = f32(rng);
    ab_w.put(w_host);
    q8_twin(y, MAXT * q8_1_bytes(N), tq.data, td.data);
    quantize_q8_1(x, y, N, MAXT, nullptr);

    auto equal = [](const float* actual, const float* expected, size_t n) {
        std::vector<float> a(n), b(n);
        check(cudaMemcpy(a.data(), actual, n * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), expected, n * sizeof(float), cudaMemcpyDeviceToHost));
        return std::memcmp(a.data(), b.data(), n * sizeof(float)) == 0;
    };
    for (bool imma : {false, true}) {
        set_option("FNX_Q8S_IMMA", imma ? "1" : "0");
        for (int T = imma ? 8 : 1; T <= MAXT; ++T) {
            const bool timed = T == 1 || T == 4 || T == 8 || T == 16;
            auto separate = [&] {
                gemv_f32(ab_w.data, x, ab_ref.data, ab_rows, N, T, nullptr);
                q8s_gemv(weights, rows, N, y, qkvz_ref.data, rows, T, nullptr);
            };
            separate();
            if (timed) time("Q8", imma ? "ab_qkvz_8192_imma_separate" : "ab_qkvz_8192_separate", T, 0, separate);
            for (int R : {2, 4}) {
                set_option("FNX_GDN_FUSE_R", imma ? "0" : R == 2 ? "2" : "4");
                auto fused = [&] {
                    q8s_gemv_f32(weights, rows, N, y, qkvz.data, ab_w.data, x, ab.data, ab_rows, T, nullptr);
                };
                fused();
                if (!equal(qkvz.data, qkvz_ref.data, (size_t) T * rows) ||
                    !equal(ab.data, ab_ref.data, (size_t) T * ab_rows))
                    throw std::runtime_error("ab_qkvz_8192 differs from separate projections at T=" + std::to_string(T));
                if (timed) time("Q8", imma ? "ab_qkvz_8192_imma_fused" : R == 2 ? "ab_qkvz_8192_r2" : "ab_qkvz_8192_r4", T, 0, fused);
                if (imma) break;
            }
        }
    }
    q8_untwin(y);
}

void dense(const block_q8_1* y, const float* x) {
    constexpr int q_rows = 4096, kv_rows = 256, z_rows = 6144, ab_rows = 32;
    constexpr int rows = q_rows + 2 * kv_rows;
    Buffer<int8_t> w(z_rows * N);
    Buffer<uint16_t> d(z_rows * N / 32);
    Buffer<float> ab_w(ab_rows * N), a(MAXT * z_rows), b(MAXT * kv_rows), c(MAXT * kv_rows);
    const Q8S weights[] = {{w.data, d.data}, {w.data + q_rows * N, d.data + q_rows * N / 32},
                           {w.data + (q_rows + kv_rows) * N, d.data + (q_rows + kv_rows) * N / 32}};
    const int sizes[] = {q_rows, kv_rows, kv_rows};
    float* const outputs[] = {a.data, b.data, c.data};
    static_assert(rows <= z_rows);
    for (int T : {1, 8, 16}) {
        time("Q8", "qkv_fused", T, 0, [&] {
            q8s_gemv_segs(weights, sizes, outputs, sizes, 3, N, y, T, nullptr);
        });
        time("Q8", "qkv_separate", T, 0, [&] {
            for (int i = 0; i < 3; ++i) q8s_gemv(weights[i], sizes[i], N, y, outputs[i], sizes[i], T, nullptr);
        });
        time("Q8", "ab_qkvz_fused", T, 0, [&] {
            q8s_gemv_f32(weights[0], z_rows, N, y, a.data, ab_w.data, x, b.data, ab_rows, T, nullptr);
        });
        time("Q8", "ab_qkvz_separate", T, 0, [&] {
            gemv_f32(ab_w.data, x, b.data, ab_rows, N, T, nullptr);
            q8s_gemv(weights[0], z_rows, N, y, a.data, z_rows, T, nullptr);
        });
    }
}
#endif
}  // namespace

int main(int argc, char** argv) {
    try {
        Buffer<float> x(MAXT * N);
        Buffer<block_q8_1> y(MAXT * N / 32);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> value(-0.5f, 0.5f);
        std::vector<float> host(MAXT * N);
        for (auto& v : host) v = value(rng);
        x.put(host);
        std::printf("quant,operation,tokens,jobs,median_us\n");
#ifndef BENCH_BASELINE
        if (argc == 2 && std::strcmp(argv[1], "--ab-qkvz-8192") == 0) {
            ab_qkvz_8192(y.data, x.data);
            return 0;
        }
#endif
        if (argc != 1) throw std::runtime_error("unknown benchmark option");
        Buffer<float> gu(MAXT * gu_rows);
        Buffer<int8_t> w(N * ffs);
        Buffer<uint16_t> d(N * ffs / 32);
        host.resize(MAXT * gu_rows);
        gu.put(host);
        quantize_q8_1(x.data, y.data, N, MAXT, nullptr);
        moe<block_iq4_xs, T_IQ4_XS>("IQ4_XS", y.data, gu.data, {w.data, d.data});
        moe<block_iq3_s, T_IQ3_S>("IQ3_S", y.data, gu.data, {w.data, d.data});
        moe<block_q6_K, T_Q6_K>("Q6_K", y.data, gu.data, {w.data, d.data});
        moe<block_q4_K, T_Q4_K>("Q4_K", y.data, gu.data, {w.data, d.data});
#ifndef BENCH_BASELINE
        dense(y.data, x.data);
        ab_qkvz_8192(y.data, x.data);
#endif
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "env.hpp"
#include "kernels.hpp"
#include "qdot.cuh"

namespace fnx {
namespace {
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float bf(uint16_t h) { return __uint_as_float((unsigned) h << 16); }
__device__ __forceinline__ float f16(uint16_t h) { return __half2float(__ushort_as_half(h)); }
}  // namespace

#include "hc.cuh"

namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template <typename T> struct Buffer {
    T* ptr = nullptr;
    size_t count;
    explicit Buffer(size_t n) : count(n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void clear() { check(cudaMemset(ptr, 0, count * sizeof(T))); }
    void write(const std::vector<T>& v) { check(cudaMemcpy(ptr, v.data(), count * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> read() const {
        std::vector<T> v(count);
        check(cudaMemcpy(v.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

unsigned scramble(unsigned h) {
    h *= 0x45d9f3bu;
    return h ^ (h >> 16);
}

struct Input {
    Buffer<int8_t> q;
    Buffer<uint16_t> d;

    Input(int rows, int cols, unsigned salt) : q((size_t) rows * cols), d(q.count / 32) {
        std::vector<int8_t> codes(q.count);
        std::vector<uint16_t> scales(d.count);
        for (size_t i = 0; i < q.count; ++i) codes[i] = (int8_t) (scramble((unsigned) i ^ salt) % 65 - 32);
        for (size_t i = 0; i < d.count; ++i) scales[i] = 0x1c00 + (scramble((unsigned) i ^ salt) & 0x03ff);
        q.write(codes);
        d.write(scales);
    }
    Q8S view() const { return {q.ptr, d.ptr}; }
};

std::vector<float> values(size_t count, unsigned salt) {
    std::vector<float> v(count);
    for (size_t i = 0; i < count; ++i) v[i] = (int(scramble((unsigned) i ^ salt) % 4096) - 2048) / 8192.f;
    return v;
}

struct Inputs {
    Input down{LR, D, 13}, up{D, LR, 17};
    Buffer<float> r{MAXT * D}, normal{D}, mixed{MAXT * N}, inj{MAXT * HC};
    Buffer<uint16_t> w_inj{HC * D};
    Buffer<block_q8_1> q8{MAXT * N / 32};
    Buffer<float> part{H_NS * MAXT * H_ROWS}, ssp{MAXT * H_NS}, lod{MAXT * LR / 32};
    Buffer<int8_t> loq{MAXT * LR};
    Buffer<unsigned> bar{1}, err{1};
    const std::vector<float> initial_r = values(r.count, 19);
    Buffer<float> bo{MAXT * N}, prev{MAXT * HC}, td{MAXT * N / 32};
    Buffer<int8_t> tq{MAXT * N};
    int grid;
    bool tight = FNX_ARCH == 75 && env_int("FNX_HC_TIGHT", 1) != 0;

    explicit Inputs(int sms) : grid(std::min(sms, H_BLOCKS)) {
        r.write(initial_r);
        bo.write(values(bo.count, 29));
        prev.write(values(prev.count, 31));
        auto norms = values(normal.count, 23);
        for (float& v : norms) v += 1.f;
        normal.write(norms);
        std::vector<uint16_t> weights(w_inj.count);
        for (size_t i = 0; i < weights.size(); ++i) weights[i] = (uint16_t) (0x3c80 + (scramble((unsigned) i) & 0x803f));
        w_inj.write(weights);
    }

    template <int T> void launch(bool one, bool split = false, bool folded = false, bool head = false, bool quant = true, bool twin = false) {
        HcArgs a{r.ptr, folded ? bo.ptr : nullptr, folded ? prev.ptr : nullptr, normal.ptr, down.view(), up.view(), head ? nullptr : w_inj.ptr, 1e-5f, mixed.ptr, inj.ptr,
                 part.ptr, ssp.ptr, loq.ptr, lod.ptr, bar.ptr, err.ptr, quant ? q8.ptr : nullptr, quant && twin ? tq.ptr : nullptr, quant && twin ? td.ptr : nullptr};
        a.tight = tight;
        hc_launch<T>(a, nullptr, one, grid, split);
    }

    void reset(bool wrap) {
        bar.write({wrap ? hc_bar_mod(grid) - (unsigned) grid : 0u});
        err.clear();
        mixed.clear();
        inj.clear();
        q8.clear();
    }
};

template <int T> void measure(Inputs& in, bool bench, std::ofstream& output) {
    const auto dump = [&](const auto& v) {
        if (output) output.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(v[0]));
    };
    in.reset(false);
    in.launch<T>(false);
    const auto mixed = in.mixed.read(), inj = in.inj.read();
    const auto q8 = in.q8.read();
    dump(mixed);
    dump(inj);
    dump(q8);
    for (bool one : {false, true}) {
        if (one && T > 8) continue;
        in.reset(true);
        in.launch<T>(one);
        in.launch<T>(one);
        const auto other_mixed = in.mixed.read(), other_inj = in.inj.read();
        const auto other_q8 = in.q8.read();
        const unsigned expected = (one ? 1 : 3) * in.grid;
        if (in.err.read()[0] || in.bar.read()[0] != expected ||
            std::memcmp(mixed.data(), other_mixed.data(), mixed.size() * sizeof(float)) ||
            std::memcmp(inj.data(), other_inj.data(), inj.size() * sizeof(float)) ||
            std::memcmp(q8.data(), other_q8.data(), q8.size() * sizeof(block_q8_1)))
            throw std::runtime_error("hc_read barrier wrap or output mismatch at T=" + std::to_string(T));
        if (!bench) continue;

        cudaEvent_t a, b;
        check(cudaEventCreate(&a));
        check(cudaEventCreate(&b));
        constexpr int repeats = 100;
        check(cudaEventRecord(a));
        for (int i = 0; i < repeats; ++i) in.launch<T>(one);
        check(cudaEventRecord(b));
        check(cudaEventSynchronize(b));
        if (in.err.read()[0]) throw std::runtime_error("hc_read barrier timeout in benchmark");
        float ms = 0;
        check(cudaEventElapsedTime(&ms, a, b));
        check(cudaEventDestroy(a));
        check(cudaEventDestroy(b));
        std::printf("hc,%d,%d,%d,%d,%d,%d,%zu,%.3f\n", N, D, LR, T, one ? 1 : 2, H_BLOCKS, sizeof(HcUp<T>), ms * 1000 / repeats);
    }
}

template <typename V>
void same(const char* field, const std::vector<V>& reference, const Buffer<V>& actual) {
    const auto got = actual.read();
    if (std::memcmp(reference.data(), got.data(), got.size() * sizeof(V)))
        throw std::runtime_error(std::string(field) + " differs");
}

template <int T> void split_parity(Inputs& in) {
    const auto reset = [&] {
        in.reset(false);
        in.r.write(in.initial_r);
        in.tq.clear();
        in.td.clear();
        in.part.clear();
        in.ssp.clear();
        in.loq.clear();
        in.lod.clear();
    };
    for (bool head : {false, true}) for (bool folded : {false, true}) for (bool quant : {false, true}) {
        reset();
        in.launch<T>(false, false, folded, head, quant, true);
        const auto r = in.r.read(), mixed = in.mixed.read(), inj = in.inj.read();
        const auto part = in.part.read(), ssp = in.ssp.read(), lod = in.lod.read(), td = in.td.read();
        const auto loq = in.loq.read(), tq = in.tq.read();
        const auto q8 = in.q8.read();
        if (in.err.read()[0]) throw std::runtime_error("legacy barrier timeout");
        for (bool local : {false, true}) {
            reset();
            in.launch<T>(local, true, folded, head, quant, true);
            try {
                same("part", part, in.part);
                same("ssp", ssp, in.ssp);
                if (!local) {
                    same("loq", loq, in.loq);
                    same("lod", lod, in.lod);
                }
                same("R", r, in.r);
                same("mixed", mixed, in.mixed);
                same("inject", inj, in.inj);
                same("q8", q8, in.q8);
                same("tq", tq, in.tq);
                same("td", td, in.td);
                if (in.bar.read()[0] || in.err.read()[0]) throw std::runtime_error("split touched barrier state");
            } catch (const std::exception& ex) {
                throw std::runtime_error("T=" + std::to_string(T) + " local=" + std::to_string(local) +
                    " head=" + std::to_string(head) + " folded=" + std::to_string(folded) +
                    " quant=" + std::to_string(quant) + ": " + ex.what());
            }
        }
    }
}

template <int T> void bench_split(Inputs& in) {
    const char* modes[] = {"legacy_hc1_2", "legacy_hc1_4", "split_two", "split_three"};
    for (int mode = 0; mode < 4; ++mode) {
        const bool split = mode >= 2, one = split ? mode == 2 : T <= (mode == 0 ? 2 : 4);
        in.reset(false);
        cudaEvent_t start, end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        constexpr int repeats = 100;
        for (int i = 0; i < 10; ++i) in.launch<T>(one, split);
        check(cudaEventRecord(start));
        for (int i = 0; i < repeats; ++i) in.launch<T>(one, split);
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        if (in.err.read()[0]) throw std::runtime_error("legacy barrier timeout");
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
        std::printf("hc,%d,%d,%d,%d,%s,%.3f\n", N, D, LR, T, modes[mode], ms * 1000 / repeats);
    }
}
}  // namespace
}  // namespace fnx

int main(int argc, char** argv) {
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
        cudaDeviceProp prop{};
        fnx::check(cudaGetDeviceProperties(&prop, 0));
        const bool bench = argc >= 2 && std::string(argv[1]) == "--bench";
        std::ofstream output;
        if (bench && argc == 3) {
            output.open(argv[2], std::ios::binary);
            if (!output) throw std::runtime_error("cannot open output");
        }
        fnx::Inputs in(prop.multiProcessorCount);
        if (argc == 2 && std::string(argv[1]) == "--bench-split") {
            std::puts("operation,N,D,LR,T,mode,us");
            fnx::bench_split<1>(in);
            fnx::bench_split<2>(in);
            fnx::bench_split<4>(in);
            fnx::bench_split<8>(in);
            fnx::bench_split<12>(in);
            fnx::bench_split<16>(in);
            return 0;
        }
        if (bench) std::puts("operation,N,D,LR,T,barriers,blocks,up_smem_bytes,us");
        fnx::measure<1>(in, bench, output);
        fnx::measure<2>(in, bench, output);
        fnx::measure<3>(in, bench, output);
        fnx::measure<4>(in, bench, output);
        fnx::measure<5>(in, bench, output);
        fnx::measure<6>(in, bench, output);
        fnx::measure<7>(in, bench, output);
        fnx::measure<8>(in, bench, output);
        fnx::measure<12>(in, bench, output);
        fnx::measure<16>(in, bench, output);
        if (!bench) {
            fnx::split_parity<1>(in);
            fnx::split_parity<2>(in);
            fnx::split_parity<3>(in);
            fnx::split_parity<4>(in);
            fnx::split_parity<8>(in);
            fnx::split_parity<12>(in);
            fnx::split_parity<16>(in);
            std::puts("hc_read legacy barrier wrap and split parity passed");
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

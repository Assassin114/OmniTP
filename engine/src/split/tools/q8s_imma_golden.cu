#include "kernels.hpp"
constexpr bool check_table() {
    struct Case { int rows, cols, first; };
    constexpr Case cases[] = {{12288,2560,5}, {62080,2560,5}, {7168,2560,14}, {2560,3072,11},
                              {5120,2048,17}, {124160,2048,10}, {4096,2560,12}, {12288,2559,17}};
    for (auto c : cases)
        for (int t = 0; t <= 17; ++t) {
            if (fnx::q8s_imma_policy(c.rows,c.cols,t,true) != (t >= c.first && t <= 16)) return false;
            if (fnx::q8s_imma_policy(c.rows,c.cols,t,false) != (t >= 8 && t <= 16 && c.cols % 32 == 0)) return false;
        }
    return true;
}
static_assert(check_table(), "IMMA dispatch thresholds");

#ifdef FNX_IMMA_TABLE_CPU_ONLY
int main() { return check_table() ? 0 : 1; }
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>



namespace {
using namespace fnx;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T> struct Buffer {
    T* ptr = nullptr;
    size_t count;
    explicit Buffer(size_t count) : count(count) { check(cudaMalloc(&ptr, count * sizeof(T))); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void clear(int byte) { check(cudaMemset(ptr, byte, count * sizeof(T))); }
    std::vector<T> read() const {
        std::vector<T> result(count);
        check(cudaMemcpy(result.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }
};

template <class T> __global__ void fill(T* data, size_t count, unsigned salt) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned h = ((unsigned) i ^ salt) * 0x45d9f3bu;
    h = ((h >> 16) ^ h) * 0x45d9f3bu;
    h ^= h >> 16;
    if constexpr (std::is_same_v<T, int8_t>) data[i] = (int8_t) (h & 255);
    else if constexpr (std::is_same_v<T, uint16_t>) data[i] = __half_as_ushort(__float2half((1 + (h & 31)) / 4096.f));
    else data[i] = (int(h & 1023) - 512) / 1024.f;
}

template <class T> void init(Buffer<T>& data, unsigned salt) {
    fill<<<(data.count + 255) / 256, 256>>>(data.ptr, data.count, salt);
    check(cudaGetLastError());
}

struct Matrix {
    Buffer<int8_t> q;
    Buffer<uint16_t> d;

    Matrix(int rows, int cols, unsigned salt) : q((size_t) rows * cols), d(q.count / 32) {
        init(q, salt);
        init(d, salt + 1);
    }

    Q8S at(int row, int cols) const {
        return {q.ptr + (size_t) row * cols, d.ptr + (size_t) row * (cols / 32)};
    }
};

struct Inputs {
    Buffer<float> x;
    Buffer<unsigned char> y;
    Buffer<int8_t> tq;
    Buffer<float> td;
    bool split;

    Inputs(int cols, bool split)
        : x(MAXT * cols), y(MAXT * q8_1_bytes(cols)), tq(x.count), td(x.count / 32), split(split) {
        if (split) q8_twin(y.ptr, y.count, tq.ptr, td.ptr);
        init(x, 413);
        quantize_q8_1(x.ptr, y.ptr, cols, MAXT, nullptr);
    }

    ~Inputs() { if (split) q8_untwin(y.ptr); }
};

void set_imma(bool enabled) {
#ifdef _WIN32
    const int rc = _putenv_s("FNX_Q8S_IMMA", enabled ? "1" : "0");
#else
    const int rc = setenv("FNX_Q8S_IMMA", enabled ? "1" : "0", 1);
#endif
    if (rc) throw std::runtime_error("setting FNX_Q8S_IMMA");
}

struct Shape {
    const char* name;
    int rows;
    int cols;
    int second = 0;
    int third = 0;
    int f32 = 0;

    int total() const { return rows + second + third; }
};

void compare(const std::vector<float>& a, const std::vector<float>& b, int rows, int stride, int T, float limit,
             const char* name, float& maximum) {
    for (size_t i = 0; i < a.size(); ++i) {
        if (i / stride >= (size_t) T || i % stride >= (size_t) rows) {
            if (!std::isnan(a[i]) || !std::isnan(b[i])) throw std::runtime_error(std::string(name) + ": padding overwritten");
            continue;
        }
        const float diff = std::abs(a[i] - b[i]);
        if (!std::isfinite(diff) || (limit == 0 ? diff != 0 : diff >= limit))
            throw std::runtime_error(std::string(name) + " T=" + std::to_string(T) + " at " + std::to_string(i) +
                                     ": " + std::to_string(a[i]) + " vs " + std::to_string(b[i]));
        maximum = std::max(maximum, diff);
    }
}

template <class Launch>
float time_us(Launch launch) {
    // Capture repeats so submission gaps do not dominate small matrices on WDDM.
    constexpr int repeats = 24;
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaEvent_t start, stop;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    check(cudaDeviceSynchronize());
    launch(stream);
    check(cudaStreamSynchronize(stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < repeats; ++i) launch(stream);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    check(cudaGraphLaunch(exec, stream));
    float measurements[7];
    for (float& ms : measurements) {
        check(cudaEventRecord(start, stream));
        check(cudaGraphLaunch(exec, stream));
        check(cudaEventRecord(stop, stream));
        check(cudaEventSynchronize(stop));
        check(cudaEventElapsedTime(&ms, start, stop));
    }
    std::sort(std::begin(measurements), std::end(measurements));
    check(cudaEventDestroy(stop));
    check(cudaEventDestroy(start));
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    return measurements[3] * 1000 / repeats;
}

void dense(const Shape& shape, bool split, bool bench) {
    const auto name = shape.name;
    const int rows = shape.rows, cols = shape.cols, second = shape.second, third = shape.third, rf = shape.f32;
    const int padding = bench ? 0 : 3;
    const int stride = rf ? rows : rows + padding;
    const int stride2 = (second ? second : std::max(1, rf)) + (rf ? 0 : padding);
    const int stride3 = std::max(1, third + padding);
    Matrix w(shape.total(), cols, 136);
    Inputs input(cols, split);
    Buffer<float> a(MAXT * stride), b(MAXT * stride2), c(MAXT * stride3), wf(std::max(1, rf) * cols);
    init(wf, 417);
    const auto launch = [&](int T, cudaStream_t stream) {
        if (rf) {
            q8s_gemv_f32(w.at(0, cols), rows, cols, input.y.ptr, a.ptr, wf.ptr, input.x.ptr, b.ptr, rf, T, stream);
        } else if (second) {
            const Q8S weights[] = {w.at(0, cols), w.at(rows, cols), w.at(rows + second, cols)};
            const int counts[] = {rows, second, third};
            const int strides[] = {stride, stride2, stride3};
            float* const out[] = {a.ptr, b.ptr, c.ptr};
            q8s_gemv_segs(weights, counts, out, strides, 3, cols, input.y.ptr, T, stream);
        } else {
            q8s_gemv(w.at(0, cols), rows, cols, input.y.ptr, a.ptr, stride, T, stream);
        }
    };
    if (bench) {
        for (int T : {1, 4, 5, 8, 12, 16}) {
            set_imma(false);
            const float baseline = time_us([&](cudaStream_t st) { launch(T, st); });
            set_imma(true);
            const float imma = time_us([&](cudaStream_t st) { launch(T, st); });
            std::printf("%s,%d,%d,%d,%d,%.3f,%.3f,%.3f\n", name, shape.total(), cols, T, split, baseline, imma, baseline / imma);
        }
        return;
    }

    float maximum = 0, f32_maximum = 0;
    for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16}) {
        a.clear(0xff);
        b.clear(0xff);
        c.clear(0xff);
        set_imma(false);
        launch(T, nullptr);
        const auto before_a = a.read(), before_b = b.read(), before_c = c.read();
        a.clear(0xff);
        b.clear(0xff);
        c.clear(0xff);
        set_imma(true);
        launch(T, nullptr);
        compare(a.read(), before_a, rows, stride, T, rf || T < 8 ? 0.f : 1e-4f, name, maximum);
        if (rf || second) compare(b.read(), before_b, rf ? rf : second, stride2, T, rf || T < 8 ? 0.f : 1e-4f, name,
                                  rf ? f32_maximum : maximum);
        if (third) compare(c.read(), before_c, third, stride3, T, rf || T < 8 ? 0.f : 1e-4f, name, maximum);
    }
    std::printf("%s %s max abs %.9g f32 %.9g\n", name, split ? "split" : "packed", maximum, f32_maximum);
}

void hc_timing() {
    Inputs input(N, true);
    Matrix down(LR, D, 991), up(D, LR, 293);
    Buffer<float> residual(MAXT * D), norm(D), mixed(MAXT * N), inject(MAXT * HC), scratch(hc_scratch_floats(MAXT));
    Buffer<uint16_t> w_inj(HC * D);
    Buffer<unsigned> err(1);
    init(residual, 119);
    init(norm, 379);
    w_inj.clear(0);
    err.clear(0);
    hc_prepare(scratch.ptr);
    for (int T : {1, 8, 16}) {
        const float us = time_us([&](cudaStream_t st) {
            hc_read(residual.ptr, nullptr, nullptr, norm.ptr, down.at(0, D), up.at(0, LR), w_inj.ptr, 1e-5f,
                    mixed.ptr, inject.ptr, scratch.ptr, err.ptr, T, st, input.y.ptr);
        });
        std::printf("hc_read,%d,%d,%d,1,%.3f,,\n", N, D, T, us);
    }
    if (err.read()[0]) throw std::runtime_error("hc_read barrier error");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--check-table") return check_table() ? 0 : 1;
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
        cudaDeviceProp props{};
        check(cudaGetDeviceProperties(&props, 0));
        if (props.major * 10 + props.minor < 75) return 77;
        const bool bench = argc == 2 && std::string(argv[1]) == "--bench";
        if (argc != 1 && !bench) throw std::runtime_error("usage: split_q8s_imma_golden [--bench]");
        const Shape shapes[] = {{"FN_wq", 12288, 2560}, {"qkvz_ab", 7168, N, 0, 0, 48}, {"w.out", 124160, 2048}, {"ple_key", 8192, 2048}, {"ab_qkvz", 6144, N, 0, 0, 32},
                                {"qkv", 4096, 2048, 256, 256}, {"ssm_out/wo/ple_value", 2048, 2048},
                                {"idx_qk", 640, 2048}, {"odd_tail", 77, 256}, {"seg_tails", 4093, 256, 257, 73}};
        if (bench) std::puts("operation,rows,cols,tokens,split,legacy_us,imma_us,speedup");
        for (const auto& shape : shapes) {
            if (!bench || shape.cols == 2048) {
                dense(shape, true, bench);
                if (!bench) dense(shape, false, false);
            }
        }
        if (bench) hc_timing();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

#endif

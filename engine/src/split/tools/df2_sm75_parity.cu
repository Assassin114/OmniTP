// Standalone. Compile with a C++17 compiler (-x c++ or /TP) for the CPU
// layout/reduction check. With nvcc -arch=sm_75 this tests the actual kernels,
// including 1..3 columns below the dispatch threshold. Do not link dflash2.o.
#ifdef __CUDACC__
#include "../../kernels/cuda/dflash2.cu"
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
#ifdef __CUDACC__
void checked(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template<class T> struct Buffer {
    T* p{};
    explicit Buffer(size_t n) { checked(cudaMallocManaged(&p, n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
};

void conv(int width) {
    using namespace strata::kernels;
    const int rows = 16, n = rows * width, group = 16, stride = 4 * width / group;
    Buffer<float> x(n), dyn(rows * stride), base(width * 2), gamma(width);
    Buffer<float> h(n), h2(n), xn(n), xn2(n), d(n / 32), d2(n / 32);
    Buffer<int8_t> q(n), q2(n);
    std::mt19937 rng(width);
    auto fill = [&](float* v, int count) {
        for (int i = 0; i < count; ++i) v[i] = (int(rng() % 2001) - 1000) * .001f;
    };
    fill(x.p, n);
    fill(dyn.p, rows * stride);
    fill(base.p, width * 2);
    fill(gamma.p, width);
    fill(h.p, n);
    std::copy_n(h.p, n, h2.p);
    conv_rms_quant_kernel<32><<<rows, 1024>>>(x.p, dyn.p, stride, base.p, h.p, gamma.p, xn.p, width, group, 1e-6f, q.p, d.p);
    conv_rms_quant_kernel<8><<<rows, 256>>>(x.p, dyn.p, stride, base.p, h2.p, gamma.p, xn2.p, width, group, 1e-6f, q2.p, d2.p);
    checked(cudaDeviceSynchronize());
    if (std::memcmp(h.p, h2.p, n * 4) || std::memcmp(xn.p, xn2.p, n * 4) ||
        std::memcmp(q.p, q2.p, n) || std::memcmp(d.p, d2.p, n / 8))
        throw std::runtime_error("conv output mismatch");
}
#endif

template<bool Q4>
void gemm(int rows, int width) {
    // Generate signed weights independently of the tiled layout. Scales are
    // exactly representable in half for weights, general floats for inputs.
    std::mt19937 rng(rows + width);
    const int nb = width / 32, bytes = Q4 ? 16 : 32;
    std::vector<int8_t> x(8 * width), w(rows * width);
    std::vector<float> dx(8 * nb), dw(rows * nb);
    for (auto& v : x) v = int(rng() % 255) - 127;
    for (auto& v : dx) v = (1 + rng() % 1000) * 1e-6f;
    for (auto& v : w) v = Q4 ? int(rng() % 16) - 8 : int(rng() % 255) - 127;
    for (auto& v : dw) v = (int(rng() % 17) - 8) / (Q4 ? 1024.f : 16384.f);

    std::vector<uint8_t> tiled(rows * nb * bytes);
    std::vector<float> scales(rows * nb);
    for (int r = 0; r < rows; ++r) for (int b = 0; b < nb; ++b) {
        const int dest = ((r / 8 * (nb / 16) + b / 16) * 8 + r % 8) * 16 + b % 16;
        scales[dest] = dw[r * nb + b];
        for (int i = 0; i < 32; ++i) {
            const int val = w[r * width + b * 32 + i];
            if constexpr (Q4) tiled[dest * 16 + i / 8 * 4 + i % 4] |= (val + 8) << (i & 4);
            else tiled[dest * 32 + i] = uint8_t(val);
        }
    }
    std::vector<double> ref(rows * 8);
    std::vector<float> model(rows * 8);
    for (int c = 0; c < 8; ++c) for (int r = 0; r < rows; ++r) {
        float partial[4]{};
        for (int b = 0; b < nb; ++b) {
            const int offset = (r & ~7) * nb + (b / 16) * 128 + (r & 7) * 16 + (b & 15);
            int dot = 0, reconstructed = 0;
            for (int i = 0; i < 32; ++i) {
                const int val = x[c * width + b * 32 + i];
                dot += val * w[r * width + b * 32 + i];
                const auto* t = tiled.data() + offset * bytes;
                const int q = Q4 ? ((t[(i >> 3) * 4 + (i & 3)] >> (i & 4)) & 15) - 8 : int8_t(t[i]);
                reconstructed += val * q;
            }
            ref[c * rows + r] += double(dw[r * nb + b]) * dx[c * nb + b] * dot;
            float& sum = partial[b % 4];
            sum = std::fma(scales[offset] * dx[c * nb + b], float(reconstructed), sum);
        }
        model[c * rows + r] = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    }
#ifdef __CUDACC__
    using namespace strata::kernels;
    if (!df2_sm75_gemm<false, Q4>(0)) throw std::runtime_error("requires SM75 device and SM75 image");
    Buffer<int8_t> weights(tiled.size()), codes(x.size());
    Buffer<__half> factors(scales.size());
    Buffer<float> act(dx.size()), out(rows * 9);
    std::memcpy(weights.p, tiled.data(), tiled.size());
    std::copy(x.begin(), x.end(), codes.p);
    std::copy(dx.begin(), dx.end(), act.p);
    for (size_t i = 0; i < scales.size(); ++i) factors.p[i] = __float2half(scales[i]);
    Df2Segs segs{};
    segs.n = 1;
    segs.s[0] = {weights.p, factors.p, out.p, rows, 0};
#endif
    double worst = 0;
    for (int cols = 1; cols <= 8; ++cols) {
#ifdef __CUDACC__
        std::fill_n(out.p, rows * 9, -999.f);
        gemm_tc_kernel<Q4><<<rows / 16, 128>>>(segs, codes.p, act.p, width, cols);
        checked(cudaDeviceSynchronize());
        for (int i = rows * cols; i < rows * 9; ++i)
            if (out.p[i] != -999.f) throw std::runtime_error("wrote beyond ncols");
        const float* result = out.p;
#else
        const float* result = model.data();
#endif
        for (int i = 0; i < rows * cols; ++i) {
            const double error = std::abs(result[i] - ref[i]);
            if (!(error < 1e-5)) throw std::runtime_error("GEMM mismatch");
            worst = std::max(worst, error);
        }
    }
    std::printf("Q%d rows=%d width=%d cols=1..8 max_abs=%g\n", Q4 ? 4 : 8, rows, width, worst);
}
} // namespace

int main() try {
#ifdef __CUDACC__
    int count = 0;
    checked(cudaGetDeviceCount(&count));
    if (!count) return 77;
    cudaDeviceProp prop{};
    checked(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 7 || prop.minor != 5) return 77;
    checked(cudaSetDevice(0));
    for (int width : {2048, 2560, 3072}) conv(width);
#else
    std::puts("CPU layout and reduction model only");
#endif
    for (int rows : {640, 2560, 4096, 7680, 15360}) {
        gemm<true>(rows, 2560);
        gemm<true>(rows, 2048);
        gemm<false>(rows, 2560);
    }
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "%s\n", ex.what());
    return 1;
}

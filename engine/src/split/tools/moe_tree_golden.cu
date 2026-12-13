// Include the production kernels directly, without the launcher table. This
// lets one process compare both paths independently of cached environment flags.
#define FNX_KPART 2
#define FNX_DOWN_GOLDEN 1
#include "kernels.cu"
#include <random>

namespace fnx {
// Normally supplied by part 0. These tests do not register Q8 twins.
std::vector<Q8Twin>& q8_twins() {
    static std::vector<Q8Twin> twins;
    return twins;
}
namespace {
void check_tree(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { check_tree(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const T* h, size_t n) { check_tree(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice)); }
};

void check_history() {
    std::vector<float> rows((9 + MAXT) * D);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = (int(i % 997) - 470) / 511.f;
    Buffer<float> r(MAXT * D), gated(MAXT * D), hist(9 * D), snap(MAXT * 9 * D), ref(MAXT * D);
    gated.upload(rows.data(), MAXT * D);
    std::vector<float> got(MAXT * 9 * D);
    for (int T = 1; T <= MAXT; ++T) {
        auto compare = [&] {
            std::vector<float> a(T * D), b(T * D);
            check_tree(cudaMemcpy(a.data(), r.p, T * D * sizeof(float), cudaMemcpyDeviceToHost));
            check_tree(cudaMemcpy(b.data(), ref.p, T * D * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(a.data(), b.data(), T * D * sizeof(float)))
                throw std::runtime_error("convolution result mismatch T=" + std::to_string(T));
        };
        ref.upload(rows.data() + 9 * D, T * D);
        hist.upload(rows.data(), 9 * D);
        k_ple_conv_indexed<<<(D + 255) / 256, 256>>>(ref.p, gated.p, ref.p, gated.p, hist.p, snap.p, T);
        check_tree(cudaGetLastError());
        check_tree(cudaMemset(snap.p, 0xff, MAXT * 9 * D * sizeof(float)));
        r.upload(rows.data() + 9 * D, T * D);
        hist.upload(rows.data(), 9 * D);
        k_ple_conv<<<(D + 255) / 256, 256>>>(r.p, gated.p, r.p, gated.p, hist.p, snap.p, T);
        check_tree(cudaGetLastError());
        compare();
        const size_t bytes = 9 * D * sizeof(float);
        check_tree(cudaMemcpy(got.data(), snap.p, (T - 1) * bytes, cudaMemcpyDeviceToHost));
        check_tree(cudaMemcpy(got.data() + (T - 1) * 9 * D, hist.p, bytes, cudaMemcpyDeviceToHost));
        for (int n = 1; n <= T; ++n)
            if (std::memcmp(got.data() + (n - 1) * 9 * D, rows.data() + n * D, bytes))
                throw std::runtime_error("PLE alias history mismatch");
        ref.upload(rows.data() + 3 * D, T * D);
        hist.upload(rows.data(), 3 * D);
        k_gdn_conv_indexed<<<(D + 255) / 256, 256>>>(ref.p, hist.p, gated.p, ref.p, D, T);
        check_tree(cudaGetLastError());
        r.upload(rows.data() + 3 * D, T * D);
        hist.upload(rows.data(), 3 * D);
        k_gdn_conv<<<(D + 255) / 256, 256>>>(r.p, hist.p, gated.p, r.p, D, T);
        check_tree(cudaGetLastError());
        compare();
        check_tree(cudaMemcpy(got.data(), hist.p, bytes / 3, cudaMemcpyDeviceToHost));
        if (std::memcmp(got.data(), rows.data() + T * D, bytes / 3))
            throw std::runtime_error("GDN history mismatch");
    }
}

template<GgmlType TA, class Block>
void check_down(std::mt19937& rng, int cols) {
    constexpr int rows = 53, count = 2;
    const int nb = cols / 32, blocks = cols / qtraits<TA>::qk;
    std::vector<Block> weights(count * blocks * rows);
    for (auto& w : weights) {
        for (auto& q : w.qs) q = (unsigned char)rng();
        w.d = __float2half(((int)(rng() % 101) - 50) * 0.00037f);
    }
    std::vector<float> gu(MAXT * TOPK * 2 * cols);
    for (auto& x : gu) x = ((int)(rng() % 4096) - 2048) / 997.f;
    std::fill_n(gu.begin(), 32, 0.f);
    Buffer<Block> packed(weights.size());
    packed.upload(weights.data(), weights.size());
    Buffer<float> input(gu.size()), slow(MAXT * count * rows), fast(MAXT * count * rows);
    input.upload(gu.data(), gu.size());
    Buffer<Job> jobs(count);
    Buffer<int> nj(1);
    nj.upload(&count, 1);
    const size_t row_bytes = blocks * sizeof(Block);
    const MoeW w{(const char*)packed.p, rows * row_bytes, row_bytes, rows, cols, nullptr};
    for (int T = 1; T <= MAXT; ++T) {
        Job h[count]{};
        for (int j = 0; j < count; ++j) {
            h[j].w = j;
            h[j].n = T;
            for (int i = 0; i < T; ++i) {
                h[j].y[i] = (T - i - 1) * TOPK + j;
                h[j].out[i] = i * count + j;
            }
        }
        jobs.upload(h, count);
        const dim3 grid((rows + 15) / 16, T * TOPK);
        const size_t shared = T * nb * sizeof(block_q8_1), bytes = T * count * rows * sizeof(float);
        check_tree(cudaMemset(slow.p, 0xff, bytes));
        check_tree(cudaMemset(fast.p, 0xaa, bytes));
        if (T == 1 && cols == 320) {
            constexpr int rpb = DN_THREADS / 10;
            const dim3 packed_grid((rows + rpb - 1) / rpb, T * TOPK);
            k_moe_down_tree320<TA><<<packed_grid, DN_THREADS>>>(w, jobs.p, nj.p, input.p, slow.p);
        } else if (T > 8) {
            k_moe_h_jobs<<<T * TOPK, 256>>>(input.p, jobs.p, nj.p, cols);
            k_moe_down<TA, true, true><<<grid, DN_THREADS>>>(w, jobs.p, nj.p, input.p, slow.p);
        } else {
            k_moe_down<TA, false, true><<<grid, DN_THREADS>>>(w, jobs.p, nj.p, input.p, slow.p);
        }
        if (T > 1) {
            k_moe_h<<<(T * TOPK * nb + 7) / 8, 256>>>(input.p, cols, T * TOPK);
            k_moe_down_fast<TA, true><<<grid, DN_THREADS, shared>>>(w, jobs.p, nj.p, input.p, fast.p);
        } else {
            k_moe_down_fast<TA, false><<<grid, DN_THREADS, shared>>>(w, jobs.p, nj.p, input.p, fast.p);
        }
        check_tree(cudaGetLastError());
        std::vector<float> a(T * count * rows), b(a.size());
        check_tree(cudaMemcpy(a.data(), slow.p, bytes, cudaMemcpyDeviceToHost));
        check_tree(cudaMemcpy(b.data(), fast.p, bytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < a.size(); ++i)
            if (!std::isfinite(a[i]) || std::memcmp(&a[i], &b[i], sizeof(float)))
                throw std::runtime_error("down bit mismatch type=" + std::to_string(TA) + " cols=" +
                    std::to_string(cols) + " T=" + std::to_string(T) + " element=" + std::to_string(i));
    }
}
} // namespace
} // namespace fnx

int main() {
    using namespace fnx;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    try {
        std::mt19937 rng(75321);
        check_history();
        for (int cols : {256, 320}) {
            check_down<T_Q2_0, block_q2_0>(rng, cols);
            check_down<T_Q4_0, block_q4_0>(rng, cols);
            check_down<T_IQ4_NL, block_iq4_nl>(rng, cols);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}

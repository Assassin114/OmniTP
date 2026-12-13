#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#define GGML_COMMON_DECL_CUDA
#include "../../../include/strata/quant/strata-quant-common.h"
#define FNX_ATT_MERGE_KERNELS
#include "kernels.hpp"
namespace fnx {
#include "qsa_score.cuh"

namespace {
void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template <typename T> struct Device {
    T* ptr = nullptr;
    size_t count;
    explicit Device(size_t n) : count(n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Device() { cudaFree(ptr); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    void write(const std::vector<T>& data) {
        check(cudaMemcpy(ptr, data.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
    void mark(int byte = 0xff) { check(cudaMemset(ptr, byte, count * sizeof(T))); }
    void compare(const Device<T>& other, const char* what, float max_abs_delta = 0.f) const {
        std::vector<T> actual(count), expected(count);
        check(cudaMemcpy(actual.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(expected.data(), other.ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        if (!std::memcmp(actual.data(), expected.data(), count * sizeof(T))) return;
        if constexpr (std::is_floating_point_v<T>) {
            if (max_abs_delta > 0.f) {
                for (size_t i = 0; i < count; ++i) {
                    if (!std::memcmp(&actual[i], &expected[i], sizeof(T))) continue;
                    if (!(std::abs(actual[i] - expected[i]) <= max_abs_delta)) throw std::runtime_error(what);
                }
                return;
            }
        }
        throw std::runtime_error(what);
    }
};

__global__ void init_values(float* q, __half* keys, size_t count, bool generic = false) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned h = (unsigned) i * 0x9e3779b1u;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    // Include repeated keys and zero scores to exercise ties.
    keys[i] = __float2half((int(h % 13) - 6) / 16.f);
    if (i < 16 * QSA_HEADS * QSA_DIM) q[i] = !generic && i < QSA_HEADS * QSA_DIM ? 0.f : (int(h % 37) - 18) / (generic ? 31.f : 32.f);
}

template <typename F> float time_us(F launch) {
    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    launch();
    check(cudaEventRecord(a));
    constexpr int repetitions = 15;
    for (int i = 0; i < repetitions; ++i) launch();
    check(cudaEventRecord(b));
    check(cudaEventSynchronize(b));
    float ms = 0;
    check(cudaEventElapsedTime(&ms, a, b));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    return ms * 1000 / repetitions;
}

// Preload the receive slots for every other sender. Outgoing writes use
// disjoint sender slots in a separate mailbox, so this needs only one device.
void attention_golden() {
    constexpr int T = 3, W = HD + 2, n = ATT_OWN * HD, call = 2;
    constexpr unsigned tag = 7 * 256 + call + 1;
    constexpr size_t slot = (size_t)ATT_ROWS * ATT_OWN * W, set = slot * (NCARD - 1);
    Device<unsigned long long> inbox(2 * set), outgoing(2 * set);
    Device<unsigned> tagp(1), err(1), zero(1);
    Device<float> qg(T * NQH * 2 * HD), part(T * NQH * W), out(T * n);
    Device<unsigned char> a(T * n / 32 * sizeof(block_q8_1)), b(a.count);
    Device<int8_t> aq(T * n), bq(aq.count);
    Device<float> ad(T * n / 32), bd(ad.count);
    std::vector<float> gates(qg.count), partial(part.count);
    std::vector<unsigned long long> incoming(inbox.count);
    for (int i = 0; i < (int)gates.size(); ++i) gates[i] = ((i * 23) % 83 - 41) / 7.f;
    for (int i = 0; i < (int)partial.size(); ++i) {
        const int k = i % W;
        partial[i] = k == HD ? (i % 9) * .25f : k == HD + 1 ? 1.75f :
                     k < 32 ? 0.f : ((i * 31) % 257 - 128) / 11.f;
    }
    for (size_t i = 0; i < incoming.size(); ++i) {
        const int k = i % W;
        const float value = k == HD ? -1.25f : k == HD + 1 ? 2.5f :
                            k < 32 ? 0.f : (int((i * 43) % 151) - 75) / 19.f;
        unsigned bits;
        std::memcpy(&bits, &value, sizeof(bits));
        incoming[i] = ((unsigned long long)tag << 32) | bits;
    }
    qg.write(gates);
    part.write(partial);
    inbox.write(incoming);
    tagp.write({7});
    err.write({0});
    zero.write({0});
    AttRing ring{};
    ring.in = inbox.ptr;
    ring.err = err.ptr;
    ring.onehop = true;
    for (auto& p : ring.peer_in) p = outgoing.ptr;
    const dim3 grid(ATT_OWN, T);
    for (int card = 0; card < NCARD; ++card) {
        ring.card = card;
        k_att_merge_a2a<false><<<grid, HD>>>(ring, qg.ptr, part.ptr, out.ptr, T, tagp.ptr, call);
        k_quantize<<<dim3((n / 32 + 7) / 8, T), 256>>>(out.ptr, (block_q8_1*)a.ptr, n, aq.ptr, ad.ptr);
        for (bool twins : {false, true}) {
            b.mark();
            bq.mark();
            bd.mark();
            k_att_merge_a2a<true><<<grid, HD>>>(ring, qg.ptr, part.ptr, nullptr, T, tagp.ptr, call,
                                                (block_q8_1*)b.ptr, twins ? bq.ptr : nullptr, twins ? bd.ptr : nullptr);
            check(cudaGetLastError());
            err.compare(zero, "attention mailbox timeout");
            b.compare(a, "fused Q8_1 block mismatch");
            if (twins) {
                bq.compare(aq, "fused Q8_1 twin bytes mismatch");
                bd.compare(ad, "fused Q8_1 twin scales mismatch");
            }
        }
    }
}

// Ties straddle the selection cutoff and are interspersed with larger
// scores on other cards. Include short and long lanes in the same launch.
void ties_golden() {
    constexpr int T = 7, stride = 131072;
    const int lengths[T] = {512, 8191, 8192, 8193, 16523, 65535, stride};
    Device<float> scores(T * stride);
    Device<int> pos(T), ac(T * QSA_MAXSEL), bc(ac.count), an(T), bn(T);
    Device<const int*> pp(T);
    Device<unsigned> workspace(idx_workspace_words());
    std::vector<const int*> pointers(T);
    std::vector<int> positions(T);
    std::vector<float> input(scores.count, 0.f);
    for (int t = 0; t < T; ++t) {
        pointers[t] = pos.ptr + t;
        positions[t] = lengths[t] * QSA_POOL - 1 + t % QSA_POOL;
        for (int j = 0; j < lengths[t]; ++j)
            input[t * stride + j] = j % 379 == 0 ? 2.f : j % 7 < 3 ? 1.f : 0.f;
    }
    scores.write(input);
    pp.write(pointers);
    pos.write(positions);
    const LaneRows lr{pp.ptr, nullptr};
    for (int card = 0; card < NCARD; ++card) {
        ac.mark();
        bc.mark();
        bn.mark(0x55);
        k_idx_select<false><<<T, QSA_SEL_THREADS>>>(scores.ptr, ac.ptr, an.ptr, stride, nullptr, card, lr);
        idx_select_split(scores.ptr, bc.ptr, bn.ptr, stride, nullptr, T, card, lr, workspace.ptr, nullptr, true);
        check(cudaGetLastError());
        bn.compare(an, "tie counts mismatch");
        bc.compare(ac, "tie order mismatch");
    }
}

void gating_golden() {
    const auto mode = parse_par_select(nullptr);
    if (mode != parse_par_select("auto") || parse_par_select("0") != ParSelect::Off || parse_par_select("1") != ParSelect::On ||
        mode != (FNX_Q4_35B && FNX_ARCH == 75 && NCARD == 2 ? ParSelect::Auto : ParSelect::Off))
        throw std::runtime_error("QSA parallel selection mode");
    for (int n : {8192, 32767, 32768, 65536, 131071, 131072, 262144, 491520}) {
        if (par_select_live(ParSelect::Auto, n - 1) != (n >= 131072) ||
            par_select_live(ParSelect::Off, n - 1) || !par_select_live(ParSelect::On, n - 1))
            throw std::runtime_error("QSA parallel selection boundary");
    }
    try { parse_par_select("2"); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid QSA selection mode accepted");
}

void run(int nv, int T, bool bench) {
    constexpr int thread_count = 256;
    const int stride = nv + 8, pages = (stride + KVP_BLOCKS - 1) / KVP_BLOCKS;
    const size_t page_size = KVP_BLOCKS * QSA_DIM;
    Device<float> q(16 * QSA_HEADS * QSA_DIM), legacy((size_t) T * stride), shared(legacy.count), paired(legacy.count);
    Device<__half> keys(2 * pages * page_size);
    Device<int> pt(2 * pages), pos(T), a_cells(T * QSA_MAXSEL), b_cells(a_cells.count), a_count(T), b_count(T);
    Device<unsigned> workspace(idx_workspace_words());
    Device<const int*> row_pt(T), row_pos_ptr(T);
    std::vector<int> pt_host(pt.count), pos_host(pos.count);
    for (int i = 0; i < 2 * pages; ++i) pt_host[i] = 2 * pages - 1 - i;
    pt.write(pt_host);
    init_values<<<(keys.count + 255) / 256, 256>>>(q.ptr, keys.ptr, keys.count);
    const KvPages g{pt.ptr, page_size};
    const int blocks = (stride + thread_count - 1) / thread_count;
    for (int layout = 0; layout < 5; ++layout) {
        const char* labels[] = {"sequence", "grouped", "mixed", "wide_segment", "generic"};
        const char* label = labels[layout];
        if (layout == 4) init_values<<<(keys.count + 255) / 256, 256>>>(q.ptr, keys.ptr, keys.count, true);
        LaneRows lr{};
        for (int t = 0; t < T; ++t) pos_host[t] = 4 * nv - 1 + t - (layout == 2 && t % 4 == 0 ? 8 : 0);
        pos.write(pos_host);
        if (layout && layout != 4) {
            std::vector<const int*> tables(T), positions(T);
            for (int t = 0; t < T; ++t) {
                tables[t] = pt.ptr + (layout == 3 ? int(t < 2) : (layout == 1 ? t / 4 : t) % 2) * pages;
                positions[t] = pos.ptr + t;
            }
            row_pt.write(tables);
            row_pos_ptr.write(positions);
            lr = {row_pos_ptr.ptr, row_pt.ptr};
        }
        legacy.mark();
        shared.mark();
        paired.mark();
        auto score_before = [&] {
            k_idx_score<<<dim3(blocks, T), thread_count>>>(q.ptr, keys.ptr, g, legacy.ptr, stride, pos.ptr, lr);
        };
        auto score_after = [&] {
            if (T >= 12) k_idx_score_decode<<<(stride + QSC_KEYS - 1) / QSC_KEYS, 256>>>(q.ptr, keys.ptr, g, shared.ptr, stride, pos.ptr, lr, T);
            else if (T == 1) k_idx_score<<<dim3(blocks, T), thread_count>>>(q.ptr, keys.ptr, g, shared.ptr, stride, pos.ptr, lr);
            else k_idx_score_shared<<<dim3(blocks, (T + 3) / 4), thread_count>>>(q.ptr, keys.ptr, g, shared.ptr, stride, pos.ptr, lr, T);
        };
        score_before();
        score_after();
        // Decode TC uses the same split FP16 query and FP32 accumulation as prefill TC.
        shared.compare(legacy, "score mismatch", T >= 12 ? 1e-5f : 0.f);
        auto coalesced = [&] {
            if (T >= 12) k_idx_score_decode<true><<<(stride + QSC_KEYS - 1) / QSC_KEYS, 256>>>(q.ptr, keys.ptr, g, paired.ptr, stride, pos.ptr, lr, T);
            else if (T == 1) k_idx_score<true><<<dim3(blocks, T), thread_count>>>(q.ptr, keys.ptr, g, paired.ptr, stride, pos.ptr, lr);
            else k_idx_score_shared<true><<<dim3(blocks, (T + 3) / 4), thread_count>>>(q.ptr, keys.ptr, g, paired.ptr, stride, pos.ptr, lr, T);
        };
        coalesced();
        check(cudaGetLastError());
        paired.compare(shared, "coalesced score mismatch");

        // Rounding can reorder tied keys in the generic fixture. Compare selectors
        // on the same scores there, and keep the end-to-end check for exact fixtures.
        const float* select_reference = layout == 4 && T >= 12 ? shared.ptr : legacy.ptr;
        for (int card = 0; card < NCARD; ++card) {
            a_cells.mark();
            b_cells.mark();
            auto select_before = [&] {
                k_idx_select<false><<<T, QSA_SEL_THREADS>>>(select_reference, a_cells.ptr, a_count.ptr, stride, pos.ptr, card, lr);
            };
            auto select_after = [&] {
                k_idx_select<true><<<T, QSA_SEL_THREADS>>>(shared.ptr, b_cells.ptr, b_count.ptr, stride, pos.ptr, card, lr);
            };
            select_before();
            select_after();
            b_count.compare(a_count, "selection count mismatch");
            b_cells.compare(a_cells, "selection cell mismatch");
            auto select_split = [&] {
                idx_select_split(shared.ptr, b_cells.ptr, b_count.ptr, stride, pos.ptr, T, card, lr, workspace.ptr, nullptr);
            };
            b_cells.mark();
            select_split();
            b_count.compare(a_count, "split selection count mismatch");
            b_cells.compare(a_cells, "split selection cell mismatch");
            auto parallel = [&] {
                idx_select_split(paired.ptr, b_cells.ptr, b_count.ptr, stride, pos.ptr, T, card, lr, workspace.ptr, nullptr, true);
            };
            b_cells.mark();
            b_count.mark(0x55);
            parallel();
            check(cudaGetLastError());
            b_count.compare(a_count, "parallel selection count mismatch");
            b_cells.compare(a_cells, "parallel selection cell mismatch");
            if (bench && card == 0) {
                const float before_score = time_us(score_before), after_score = time_us(score_after);
                const float before_select = time_us(select_before), after_select = time_us(select_after);
                std::printf("qsa,%s,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", label, nv, T,
                            before_score, after_score, before_select, after_select, time_us(select_split),
                            time_us(coalesced), time_us(parallel));
            }
        }
        if (!lr.pos) {
            const int gx = (stride + QSC_KEYS - 1) / QSC_KEYS;
            legacy.mark();
            paired.mark(0x55);
            k_idx_score_tc<16><<<dim3(gx, (T + 15) / 16), 256>>>(q.ptr, keys.ptr, g, legacy.ptr, stride, pos.ptr, T);
            k_idx_score_tc<8><<<dim3(gx, (T + 7) / 8), 256>>>(q.ptr, keys.ptr, g, paired.ptr, stride, pos.ptr, T);
            check(cudaGetLastError());
            // Tile sizes differ in the amount of padding they may write.
            std::vector<float> before(legacy.count), after(paired.count);
            check(cudaMemcpy(before.data(), legacy.ptr, legacy.count * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(after.data(), paired.ptr, paired.count * sizeof(float), cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                const int count = (pos_host[t] + 1) / QSA_POOL;
                if (count > QSA_TOP && std::memcmp(before.data() + t * stride, after.data() + t * stride, count * sizeof(float)))
                    throw std::runtime_error("prefill tile score mismatch");
            }
            for (int card = 0; card < NCARD; ++card) {
                a_cells.mark();
                b_cells.mark();
                b_count.mark(0x55);
                k_idx_select<false><<<T, QSA_SEL_THREADS>>>(legacy.ptr, a_cells.ptr, a_count.ptr, stride, pos.ptr, card, lr);
                k_idx_select<false><<<T, QSA_SEL_THREADS>>>(paired.ptr, b_cells.ptr, b_count.ptr, stride, pos.ptr, card, lr);
                check(cudaGetLastError());
                b_count.compare(a_count, "prefill tile count mismatch");
                b_cells.compare(a_cells, "prefill tile cell mismatch");
            }
        }
    }
}
}  // namespace
}  // namespace fnx

int main(int argc, char** argv) {
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
        const bool bench = argc == 2 && std::string(argv[1]) == "--bench";
        fnx::gating_golden();
        fnx::attention_golden();
        fnx::ties_golden();
        const auto sizes = bench ? std::vector<int>{16384, 32768, 122880} : std::vector<int>{512, 1001, 8192, 16384, 122880};
        if (bench) std::puts("operation,layout,nv,T,score_before_us,score_after_us,select_before_us,select_after_us,select_split_us,coalesced_us,parallel_us");
        for (int nv : sizes)
            for (int T : {1, 4, 9, 12, 16}) fnx::run(nv, T, bench);
        if (!bench) std::puts("QSA selection, coalesced scores and fused attention Q8_1 match bit for bit");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

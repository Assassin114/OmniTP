#pragma once
// F-28: Three-engine heterogeneous prefill (GPU0 + GPU1 + 2x8-core CCD-pinned AVX2 CPU).
// Long-tail cold experts (1 <= cnt[e] <= K) are split onto the per-card CpuColdMoE pool
// under the dynamic shadow watermark: sum(150 + 25 * cnt[e]) <= 0.85 * T_gpu_window_us,
// excluded from both GPU BigJobs and stage_in H2D copies (0 bytes PCIe weight transfer),
// and scattered into mutually exclusive pair_id = t * TOPK + k rows of p.part before k_pfr_addend.

#include "cpu_cold_moe.hpp"
#include "env.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fnx {

// The callback travels with PfColdRequest. Its typed target also owns the
// FP16 view, so legacy requests and their wire layout stay unchanged.
struct PfHalfInput {
    const uint16_t* x;
    uint16_t* hidden;
    std::function<void()> ready;
    void operator()() const { if (ready) ready(); }
};
inline bool pf_half_gate(bool short_stage, bool warming, int resident, int total, int rows) {
    return short_stage && !warming && rows > 0 && rows <= 512 && resident >= 0 &&
           5LL * resident < 3LL * total;
}
void cold_half_dot4(int type, const char* row, size_t stride, const uint16_t* x, int cols, float* out);
void cold_decode_dot4(int type, const char* row, size_t stride, const ColdQ8* x, int cols, float* out);

// Parse FNX_PF_CPU_COLD_MAX_K:
//   unset or "0"  -> 0 (disabled, bit-identical default path)
//   "-1" / "auto" -> quantization-aware automatic K (XL / K-quants / 4-bit+ = 4, IQ3 / IQ2 = 2, Q2_0 = 0)
//   "1"..max_k    -> explicit max hit count K per chunk for CPU cold experts
inline int pf_resolve_cpu_cold_max_k(const char* env_val, int primary_gu_type, int max_limit = 64) {
    if (!env_val || env_val[0] == '\0' || std::strcmp(env_val, "0") == 0) return 0;
    const bool is_auto = std::strcmp(env_val, "auto") == 0 || std::strcmp(env_val, "-1") == 0;
    if (is_auto) {
        // Types match strata-quant-common.h / tensor_convert.hpp GgmlType values.
        // K-quants & >=4-bit types (UD-Q4_K_XL: Q4_K=12, Q5_K=13, Q6_K=14, Q8_0=8, Q4_0=2, Q5_0=6, Q5_1=7, IQ4_NL=20, IQ4_XS=23) -> 4.
        // 2..3-bit IQ types (UD-IQ3_XXS: IQ3_XXS=18, IQ3_S=21, IQ2_XXS=16, IQ2_XS=17, IQ2_S=22) -> 2.
        switch (primary_gu_type) {
            case 2:   // T_Q4_0
            case 6:   // T_Q5_0
            case 7:   // T_Q5_1
            case 8:   // T_Q8_0
            case 12:  // T_Q4_K
            case 13:  // T_Q5_K
            case 14:  // T_Q6_K
            case 20:  // T_IQ4_NL
            case 23:  // T_IQ4_XS
                return std::min(4, max_limit);
            case 16:  // T_IQ2_XXS
            case 17:  // T_IQ2_XS
            case 18:  // T_IQ3_XXS
            case 21:  // T_IQ3_S
            case 22:  // T_IQ2_S
                return std::min(2, max_limit);
            default:
                return 0;
        }
    }
    long long v = 0;
    if (!parse_whole(env_val, v) || v < 0 || v > max_limit)
        throw std::runtime_error(std::string("FNX_PF_CPU_COLD_MAX_K: want 0, 1..") + std::to_string(max_limit) +
                                 ", -1 or auto, got '" + env_val + "'");
    return (int) v;
}

// Conservative GPU window duration estimate (in microseconds) covering remaining cold H2D stage_in + GPU MoE compute.
inline double pf_estimate_gpu_window_us(size_t rem_cold_h2d_bytes, int rem_gpu_experts, size_t expert_bytes,
                                        int rem_gpu_pairs, int chunk_rows) {
    const double h2d_us = (double) rem_cold_h2d_bytes / 12000.0;  // ~12.0 GB/s PCIe 3.0 x16 DMA
    const double vram_us = (double) ((size_t) std::max(rem_gpu_experts, 0) * expert_bytes) / 480000.0;  // ~480 GB/s GDDR6
    const double mma_us = 0.12 * (double) std::max(rem_gpu_pairs, 0) + 0.15 * (double) std::max(chunk_rows, 0);
    return h2d_us + vram_us + mma_us;
}

struct PfHeteroSplitSummary {
    int n_cpu_jobs = 0;
    int n_cpu_pairs = 0;
    int n_uniq_tokens = 0;
    double cpu_est_us = 0.0;
    double gpu_window_us = 0.0;
    size_t saved_h2d_bytes = 0;
};

// Greedy ascending (1 <= cnt[e] <= max_k) cold-expert splitter with dynamic shadow watermark:
//   sum_{e in cpu_jobs} (150 + 25 * cnt[e]) <= 0.85 * T_gpu_window_us
// Populates is_cpu_expert[n_exp], cnt_gpu[n_exp] (0 for CPU experts), ColdRoute tasks[n_cpu_pairs],
// compacted unique token IDs uniq_tok_ids[n_uniq_tokens], and mutually exclusive pair_ids[n_cpu_pairs].
inline PfHeteroSplitSummary pf_plan_hetero_cold_split(
    int n_exp, int topk, int chunk_rows, int max_k, int max_cpu_pairs,
    const int* slot_of_layer, const int* cnt_h, const int* topi_h, size_t expert_bytes,
    bool* is_cpu_expert, int* cnt_gpu, ColdRoute* tasks, int* uniq_tok_ids, int* pair_ids,
    int* tok_map_scratch, const bool* already_staged = nullptr, const double* score_layer = nullptr,
    double fixed_gpu_window_us = -1.0) {
    PfHeteroSplitSummary res{};
    if (n_exp <= 0 || !is_cpu_expert || !cnt_gpu || !cnt_h) return res;
    std::fill_n(is_cpu_expert, n_exp, false);
    std::copy_n(cnt_h, n_exp, cnt_gpu);
    if (max_k <= 0 || chunk_rows <= 0 || topk <= 0 || max_cpu_pairs <= 0 || !slot_of_layer || !topi_h ||
        !tasks || !uniq_tok_ids || !pair_ids || !tok_map_scratch)
        return res;

    size_t rem_cold_bytes = 0;
    int rem_gpu_experts = 0, rem_gpu_pairs = 0;
    std::vector<int> cands;
    cands.reserve((size_t) n_exp);
    for (int e = 0; e < n_exp; ++e) {
        const int c = cnt_h[e];
        if (c <= 0) continue;
        ++rem_gpu_experts;
        rem_gpu_pairs += c;
        const bool is_cold_unbuffered = slot_of_layer[e] < 0 && !(already_staged && already_staged[e]);
        if (is_cold_unbuffered) {
            rem_cold_bytes += expert_bytes;
            if (c <= max_k) cands.push_back(e);
        }
    }
    res.gpu_window_us = fixed_gpu_window_us >= 0.0
                            ? fixed_gpu_window_us
                            : pf_estimate_gpu_window_us(rem_cold_bytes, rem_gpu_experts, expert_bytes, rem_gpu_pairs, chunk_rows);
    if (cands.empty()) return res;

    std::sort(cands.begin(), cands.end(), [&](int a, int b) {
        if (cnt_h[a] != cnt_h[b]) return cnt_h[a] < cnt_h[b];
        if (score_layer && score_layer[a] != score_layer[b]) return score_layer[a] < score_layer[b];
        return a < b;
    });

    std::vector<int> accepted;
    accepted.reserve(cands.size());
    double cpu_us = 0.0;
    int cpu_pairs = 0;
    for (int e : cands) {
        const int c = cnt_h[e];
        if (cpu_pairs + c > max_cpu_pairs) continue;
        const int next_gpu_exp = rem_gpu_experts - 1;
        if (fixed_gpu_window_us < 0.0 && next_gpu_exp <= 0) break;
        const size_t next_cold_bytes = rem_cold_bytes >= expert_bytes ? rem_cold_bytes - expert_bytes : 0;
        const int next_gpu_pairs = rem_gpu_pairs - c;
        const double win_us = fixed_gpu_window_us >= 0.0
                                  ? fixed_gpu_window_us
                                  : pf_estimate_gpu_window_us(next_cold_bytes, next_gpu_exp, expert_bytes, next_gpu_pairs, chunk_rows);
        const double job_us = 150.0 + 25.0 * (double) c;
        if (cpu_us + job_us > 0.85 * win_us + 1e-9) break;
        is_cpu_expert[e] = true;
        cnt_gpu[e] = 0;
        accepted.push_back(e);
        cpu_us += job_us;
        cpu_pairs += c;
        rem_cold_bytes = next_cold_bytes;
        rem_gpu_experts = next_gpu_exp;
        rem_gpu_pairs = next_gpu_pairs;
        res.gpu_window_us = win_us;
    }
    if (accepted.empty() || cpu_pairs == 0) return res;

    // Preserve ascending expert order in HostPinArena reads for sequential prefetch locality.
    std::sort(accepted.begin(), accepted.end());
    std::vector<int> exp_cursor((size_t) n_exp, -1);
    int offset = 0;
    for (size_t g = 0; g < accepted.size(); ++g) {
        const int e = accepted[g];
        const int c = cnt_h[e];
        tasks[g].job = {e, offset, c};
        exp_cursor[(size_t) e] = offset;
        offset += c;
    }

    std::fill_n(tok_map_scratch, chunk_rows, -1);
    int n_uniq = 0;
    const int P = chunk_rows * topk;
    for (int p = 0; p < P; ++p) {
        const int e = topi_h[p];
        if (e < 0 || e >= n_exp || !is_cpu_expert[e]) continue;
        const int tok = p / topk;
        int ct = tok_map_scratch[tok];
        if (ct < 0) {
            ct = n_uniq++;
            tok_map_scratch[tok] = ct;
            uniq_tok_ids[ct] = tok;
        }
        const int dst = exp_cursor[(size_t) e]++;
        tasks[dst].token = ct;
        tasks[dst].out = p;
        pair_ids[dst] = p;
    }

    res.n_cpu_jobs = (int) accepted.size();
    res.n_cpu_pairs = cpu_pairs;
    res.n_uniq_tokens = n_uniq;
    res.cpu_est_us = cpu_us;
    res.saved_h2d_bytes = accepted.size() * expert_bytes;
    return res;
}

template <int NExp>
struct PfLayerStageTrack {
    int k = 0;
    bool waited = false;
    bool used = false;
    bool table_ready = false;
    bool staged[NExp] = {};
    const char* gu[NExp] = {};
    const char* dn[NExp] = {};
    void reset() {
        k = 0;
        waited = false;
        used = false;
        table_ready = false;
        std::fill_n(staged, NExp, false);
        std::fill_n(gu, NExp, nullptr);
        std::fill_n(dn, NExp, nullptr);
    }
};

#if (defined(__CUDACC__) || defined(__HIPCC__)) && !FNX_HIP && FNX_CPU_COLD_BUILD && !FNX_Q4_35B && !FNX_27B

__global__ void __launch_bounds__(256) k_pf_quantize_sel_q8_1(
    const float* __restrict__ mixed, const int* __restrict__ tok_ids,
    ColdWire* __restrict__ out, int n_cols, int n_toks) {
    const int r = (int) blockIdx.y;
    const int b = (int) blockIdx.x * 8 + ((int) threadIdx.x >> 5);
    const int lane = (int) threadIdx.x & 31;
    if (r >= n_toks || b >= n_cols / 32) return;
    const int src_tok = tok_ids[r];
    const float xi = mixed[(size_t) src_tok * (size_t) n_cols + (size_t) b * 32 + (size_t) lane];
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = amax / 127.0f;
    const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    ColdWire& w = out[(size_t) r * (size_t) (n_cols / 32) + (size_t) b];
    w.q[lane] = qv;
    if (lane == 0) {
        const __half dh = __float2half(d), sh = __float2half(sum);
        w.d = *reinterpret_cast<const uint16_t*>(&dh);
        w.sum = *reinterpret_cast<const uint16_t*>(&sh);
    }
}

__global__ void __launch_bounds__(256) k_pf_cpu_scatter(
    float* __restrict__ part, const float* __restrict__ cpu_out,
    const int* __restrict__ pair_ids, int n_cols, int n_pairs) {
    const int r = (int) blockIdx.x;
    if (r >= n_pairs) return;
    const int pair_id = pair_ids[r];
    float* __restrict__ dst = part + (size_t) pair_id * (size_t) n_cols;
    const float* __restrict__ src = cpu_out + (size_t) r * (size_t) n_cols;
    for (int i = (int) threadIdx.x; i < n_cols; i += 256)
        dst[i] = src[i];
}

struct PfCpuColdCard {
    int card = 0;
    int dev = 0;
    int pf_c = 0;
    int max_cpu_pairs = 0;
    bool fp16 = false;
    uint16_t* xh[2] = {};
    std::vector<uint16_t> hidden;
    int pending_jobs[2] = {}, pending_rows[2] = {};
    bool initialized = false;
    bool supported = false;
    // Double-buffered pinned host buffers rotated by (l & 1)
    ColdWire* pf_cpu_xq[2] = {};
    float* pf_cpu_out[2] = {};
    ColdRoute* pf_cpu_tasks[2] = {};
    int* pf_cpu_tok_ids[2] = {};
    int* pf_cpu_pair_ids[2] = {};
    int active_pairs[2] = {};
    bool buf_busy[2] = {};
    // Pinned routing staging & host scratch
    int* topi_h = nullptr;
    int* cnt_gpu_h = nullptr;
    std::vector<int> tok_map;
    bool is_cpu_exp[NEXP] = {};
    // Device staging & synchronization
    ColdWire* pf_cpu_xq_d = nullptr;
    float* pf_cpu_out_d = nullptr;
    int* pf_cpu_tok_ids_d = nullptr;
    int* pf_cpu_pair_ids_d = nullptr;
    cudaStream_t cpu_st = nullptr;
    cudaEvent_t ev_mixed[2] = {};
    cudaEvent_t ev_cpu_in[2] = {};
    cudaEvent_t ev_cpu_done[2] = {};
    // Reused or lazily-created 8-core CCD-pinned worker pool (parked during decode)
    CpuColdMoE* pool = nullptr;
    std::unique_ptr<CpuColdMoE> owned_pool;
    std::vector<const char*> host_gu, host_dn;

    ~PfCpuColdCard() {
        if (pool) {
            try { pool->wait_prefill(); } catch (...) {}
        }
        owned_pool.reset();
        if (initialized) {
            cudaSetDevice(dev);
            for (int k = 0; k < 2; ++k) {
                if (ev_mixed[k]) cudaEventDestroy(ev_mixed[k]);
                if (ev_cpu_in[k]) cudaEventDestroy(ev_cpu_in[k]);
                if (ev_cpu_done[k]) cudaEventDestroy(ev_cpu_done[k]);
                if (xh[k]) cudaFreeHost(xh[k]);
                if (pf_cpu_xq[k]) cudaFreeHost(pf_cpu_xq[k]);
                if (pf_cpu_out[k]) cudaFreeHost(pf_cpu_out[k]);
                if (pf_cpu_tasks[k]) cudaFreeHost(pf_cpu_tasks[k]);
                if (pf_cpu_tok_ids[k]) cudaFreeHost(pf_cpu_tok_ids[k]);
                if (pf_cpu_pair_ids[k]) cudaFreeHost(pf_cpu_pair_ids[k]);
            }
            if (topi_h) cudaFreeHost(topi_h);
            if (cnt_gpu_h) cudaFreeHost(cnt_gpu_h);
            if (pf_cpu_xq_d) cudaFree(pf_cpu_xq_d);
            if (pf_cpu_out_d) cudaFree(pf_cpu_out_d);
            if (pf_cpu_tok_ids_d) cudaFree(pf_cpu_tok_ids_d);
            if (pf_cpu_pair_ids_d) cudaFree(pf_cpu_pair_ids_d);
            if (cpu_st) cudaStreamDestroy(cpu_st);
        }
    }
};

struct PfCpuColdEngineCtx {
    int pf_c = 4096;
    PfCpuColdCard cards[NCARD];
};

inline std::mutex& pf_cpu_cold_mtx() {
    static std::mutex m;
    return m;
}

inline std::unordered_map<const void*, std::shared_ptr<PfCpuColdEngineCtx>>& pf_cpu_cold_map() {
    static std::unordered_map<const void*, std::shared_ptr<PfCpuColdEngineCtx>> m;
    return m;
}

inline void pf_cpu_cold_register_engine(const void* eng_key, int pf_c) {
    auto ctx = std::make_shared<PfCpuColdEngineCtx>();
    ctx->pf_c = pf_c;
    {
        std::lock_guard<std::mutex> lk(pf_cpu_cold_mtx());
        pf_cpu_cold_map()[eng_key] = ctx;
    }
    own([eng_key] {
        std::shared_ptr<PfCpuColdEngineCtx> doomed;
        {
            std::lock_guard<std::mutex> lk(pf_cpu_cold_mtx());
            auto& mp = pf_cpu_cold_map();
            auto it = mp.find(eng_key);
            if (it != mp.end()) {
                doomed = std::move(it->second);
                mp.erase(it);
            }
        }
        doomed.reset();
    });
}

inline std::shared_ptr<PfCpuColdEngineCtx> pf_cpu_cold_get_ctx(const void* eng_key) {
    std::lock_guard<std::mutex> lk(pf_cpu_cold_mtx());
    auto& mp = pf_cpu_cold_map();
    auto it = mp.find(eng_key);
    return it != mp.end() ? it->second : nullptr;
}

inline void pf_cpu_cold_ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("pf_cpu_cold: ") + what + ": " + cudaGetErrorString(e));
}

inline bool pf_cpu_cold_ensure_card(PfCpuColdCard& cc, int c, int pf_c, int max_k, CardBuf& b, const CardW& w, bool fp16 = false) {
    if (cc.initialized) return cc.supported;
    cc.initialized = true;
    cc.fp16 = fp16;
    if (fp16) pf_c = std::min(512, pf_c);
    cc.card = c;
    cc.dev = b.dev;
    cc.pf_c = pf_c;
    if (w.ec.n_slots <= 0 || w.ec_host_gu.empty() || w.ec_host_dn.empty()) {
        cc.supported = false;
        return false;
    }
    if (fp16 && !cold_avx2()) return false;
    for (int l = 0; l < NL; ++l) {
        auto supported = [](int t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q5_1 || t == T_Q8_0; };
        if (fp16 && (!supported(w.L[l].gu_e.type) || !supported(w.L[l].down_e.type))) return false;
        if (!cold_type_supported((int) w.L[(size_t) l].gu_e.type) ||
            !cold_type_supported((int) w.L[(size_t) l].down_e.type)) {
            cc.supported = false;
            return false;
        }
    }
    pf_cpu_cold_ck(cudaSetDevice(cc.dev), "setDevice");
    if (!b.cold) {
        auto resolve_table = [&](const std::vector<const char*>& mapped, bool gu, std::vector<const char*>& cpu) {
            if (mapped.size() < (size_t) NL * NEXP) return false;
            cpu.resize(mapped.size());
            for (int l = 0; l < NL; ++l) {
                cudaPointerAttributes attr{};
                const size_t base = (size_t) l * NEXP;
                if (cudaPointerGetAttributes(&attr, mapped[base]) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
                if (!attr.hostPointer) return false;
                const size_t stride = gu ? w.L[(size_t) l].gu_e_stride : w.L[(size_t) l].down_e_stride;
                for (int e = 0; e < NEXP; ++e) {
                    const size_t off = (size_t) e * stride;
                    if (uintptr_t(mapped[base + e]) != uintptr_t(mapped[base]) + off) return false;
                    cpu[base + e] = static_cast<const char*>(attr.hostPointer) + off;
                }
            }
            return true;
        };
        if (!resolve_table(w.ec_host_gu, true, cc.host_gu) || !resolve_table(w.ec_host_dn, false, cc.host_dn)) {
            cc.supported = false;
            return false;
        }
    }
    cc.max_cpu_pairs = std::min(pf_c * TOPK, std::max(2048, NEXP * std::max(max_k, 4)));
    if (fp16) {
        // At most one compact input per pair, including both parity buffers.
        constexpr int cap = 256;
        constexpr size_t pinned = 2 * (cap*(N*6 + sizeof(ColdRoute)+4) + 512*4)
                                  + (512*TOPK+NEXP)*4;
        static_assert(pinned <= 8u*1024*1024);
        cc.max_cpu_pairs = std::min(cap, pf_c * TOPK);
        cc.hidden.resize(size_t(cc.max_cpu_pairs) * (w.ff1 - w.ff0));
    }
    cc.tok_map.assign((size_t) pf_c, -1);

    const size_t xq_words = (size_t) pf_c * (size_t) (N / 32);
    const size_t out_floats = (size_t) cc.max_cpu_pairs * (size_t) N;
    for (int k = 0; k < 2; ++k) {
        if (fp16)
            pf_cpu_cold_ck(cudaMallocHost((void**) &cc.xh[k], size_t(cc.max_cpu_pairs)*N*2), "pf_cpu_xh");
        else pf_cpu_cold_ck(cudaMallocHost((void**) &cc.pf_cpu_xq[k], xq_words * sizeof(ColdWire)), "pf_cpu_xq");
        pf_cpu_cold_ck(cudaMallocHost((void**) &cc.pf_cpu_out[k], out_floats * sizeof(float)), "pf_cpu_out");
        pf_cpu_cold_ck(cudaMallocHost((void**) &cc.pf_cpu_tasks[k], (size_t) cc.max_cpu_pairs * sizeof(ColdRoute)), "pf_cpu_tasks");
        pf_cpu_cold_ck(cudaMallocHost((void**) &cc.pf_cpu_tok_ids[k], (size_t) pf_c * sizeof(int)), "pf_cpu_tok_ids");
        pf_cpu_cold_ck(cudaMallocHost((void**) &cc.pf_cpu_pair_ids[k], (size_t) cc.max_cpu_pairs * sizeof(int)), "pf_cpu_pair_ids");
        pf_cpu_cold_ck(cudaEventCreateWithFlags(&cc.ev_mixed[k], cudaEventDisableTiming), "ev_mixed");
        pf_cpu_cold_ck(cudaEventCreateWithFlags(&cc.ev_cpu_in[k], cudaEventDisableTiming), "ev_cpu_in");
        pf_cpu_cold_ck(cudaEventCreateWithFlags(&cc.ev_cpu_done[k], cudaEventDisableTiming), "ev_cpu_done");
    }
    pf_cpu_cold_ck(cudaMallocHost((void**) &cc.topi_h, (size_t) pf_c * TOPK * sizeof(int)), "topi_h");
    pf_cpu_cold_ck(cudaMallocHost((void**) &cc.cnt_gpu_h, (size_t) NEXP * sizeof(int)), "cnt_gpu_h");
    if (!fp16) {
        pf_cpu_cold_ck(cudaMalloc((void**) &cc.pf_cpu_xq_d, xq_words * sizeof(ColdWire)), "pf_cpu_xq_d");
        pf_cpu_cold_ck(cudaMalloc((void**) &cc.pf_cpu_out_d, out_floats * sizeof(float)), "pf_cpu_out_d");
        pf_cpu_cold_ck(cudaMalloc((void**) &cc.pf_cpu_tok_ids_d, (size_t) pf_c * sizeof(int)), "pf_cpu_tok_ids_d");
        pf_cpu_cold_ck(cudaMalloc((void**) &cc.pf_cpu_pair_ids_d, (size_t) cc.max_cpu_pairs * sizeof(int)), "pf_cpu_pair_ids_d");
    }
    pf_cpu_cold_ck(cudaStreamCreateWithFlags(&cc.cpu_st, cudaStreamNonBlocking), "cpu_st");

    if (b.cold) {
        cc.pool = b.cold.get();
    } else {
        std::vector<ColdLayer> layers;
        layers.reserve(NL);
        for (int l = 0; l < NL; ++l) {
            const auto& L = w.L[(size_t) l];
            layers.push_back({cc.host_gu.data() + (size_t) l * NEXP,
                              cc.host_dn.data() + (size_t) l * NEXP,
                              (int) L.gu_e.type, (int) L.down_e.type,
                              L.gu_e.row_bytes, L.down_e.row_bytes});
        }
        const int ffs = w.ff1 - w.ff0;
        const int workers = std::clamp((int) env_int("FNX_CPU_COLD_MOE_THREADS", 8), 1, 64);
        cc.owned_pool = std::make_unique<CpuColdMoE>(ColdBuffers{}, std::move(layers), N, ffs,
                                                     std::min(cc.max_cpu_pairs, 256), workers, c);
        cc.pool = cc.owned_pool.get();
    }
    cc.supported = true;
    return true;
}

inline bool pf_half_enabled() {
    static const bool enabled = env_flag("FNX_PF_CPU_COLD_FP16");
    return enabled;
}

inline void pf_cold_start(const void* key, int capacity, const std::vector<CardBuf*>& buffers,
                          const Model& model) {
    if (!pf_half_enabled() && !std::getenv("FNX_PF_CPU_COLD_MAX_K")) return;
    pf_cpu_cold_register_engine(key, capacity);
    if (!pf_half_enabled()) return;
    auto ctx = pf_cpu_cold_get_ctx(key);
    int saved = 0;
    pf_cpu_cold_ck(cudaGetDevice(&saved), "current device");
    for (int c = 0; c < NCARD; ++c)
        pf_cpu_cold_ensure_card(ctx->cards[c], c, capacity, 4, *buffers[c], model.cards[c], true);
    pf_cpu_cold_ck(cudaSetDevice(saved), "restore device");
}

template<class Lent>
inline const char* pf_cold_limit(const void* key, const Model& model, bool short_stage, bool warming,
                                bool q8, int rows, Lent lent) {
    const char* k = std::getenv("FNX_PF_CPU_COLD_MAX_K");
    if (!pf_half_enabled()) return k;
    const auto ctx = pf_cpu_cold_get_ctx(key);
    if (!ctx || q8) return nullptr;
    for (int c = 0; c < NCARD; ++c) {
        const auto& cc = ctx->cards[c];
        if (!cc.supported || !cc.fp16 || !pf_half_gate(short_stage, warming,
                model.cards[c].ec.n_slots - lent(c), NL * NEXP, rows)) return nullptr;
    }
    return k ? k : "auto";
}

// Unique tokens are emitted in ascending order. Coalesce adjacent rows
// directly into the compact host view without a gather kernel or Q8 pack.
inline void pf_half_input(PfCpuColdCard& cc, int buf, const void* xh, int rows,
                          const PfHeteroSplitSummary& plan) {
    const int* ids = cc.pf_cpu_tok_ids[buf];
    const auto* src = static_cast<const uint16_t*>(xh);
    pf_cpu_cold_ck(cudaStreamWaitEvent(cc.cpu_st, cc.ev_mixed[buf], 0), "wait mixed");
    for (int i = 0, j; i < plan.n_uniq_tokens; i = j) {
        for (j = i+1; j < plan.n_uniq_tokens && ids[j] == ids[j-1]+1; ++j) {}
        if (ids[i] < 0 || ids[j-1] >= rows) throw std::runtime_error("half token out of range");
        pf_cpu_cold_ck(cudaMemcpyAsync(cc.xh[buf] + size_t(i)*N, src + size_t(ids[i])*N,
            size_t(j-i)*N*sizeof(uint16_t), cudaMemcpyDeviceToHost, cc.cpu_st), "xh d2h");
    }
    pf_cpu_cold_ck(cudaEventRecord(cc.ev_cpu_in[buf], cc.cpu_st), "xh ready");
    cc.active_pairs[buf] = plan.n_cpu_pairs;
    cc.pending_jobs[buf] = plan.n_cpu_jobs;
    cc.pending_rows[buf] = plan.n_uniq_tokens;
}

// Called after all cards submitted their GPU experts, before any card joins.
inline void pf_half_dispatch(PfCpuColdEngineCtx& ctx, int l) {
    const int k = l & 1;
    for (auto& cc : ctx.cards) {
        if (!cc.fp16 || !cc.active_pairs[k]) continue;
        auto ready = [dev = cc.dev, event = cc.ev_cpu_in[k]] {
            pf_cpu_cold_ck(cudaSetDevice(dev), "half device");
            pf_cpu_cold_ck(cudaEventSynchronize(event), "half input");
        };
        cc.pool->dispatch_prefill({l, cc.pending_rows[k], cc.pending_jobs[k], cc.active_pairs[k],
            nullptr, cc.pf_cpu_tasks[k], cc.pf_cpu_out[k], PfHalfInput{cc.xh[k], cc.hidden.data(), ready}});
    }
}

// The caller waits for the pool and records the common completion event.
// GPU BigJobs exclude these pair IDs. No duplicate device output is needed.
inline void pf_half_write(PfCpuColdCard& cc, int k, float* part) {
    const int* ids = cc.pf_cpu_pair_ids[k];
    for (int i = 0, j; i < cc.active_pairs[k]; i = j) {
        for (j = i+1; j < cc.active_pairs[k] && ids[j] == ids[j-1]+1; ++j) {}
        pf_cpu_cold_ck(cudaMemcpyAsync(part + size_t(ids[i])*N, cc.pf_cpu_out[k] + size_t(i)*N,
            size_t(j-i)*N*sizeof(float), cudaMemcpyHostToDevice, cc.cpu_st), "half result");
    }
}

#endif  // CUDA && FNX_CPU_COLD_BUILD && !FNX_Q4_35B && !FNX_27B

}  // namespace fnx

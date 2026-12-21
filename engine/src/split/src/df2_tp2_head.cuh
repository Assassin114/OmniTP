#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace fnx::df2 {

constexpr int kTiledQ4 = -4; // internal marker for tiled Q4_0 draft head, never passed to native_mmvq

inline size_t head_stride_tiled(int type, size_t rows) {
    return (type == -8 || type == kTiledQ4) ? (rows + 15) / 16 * 16 : rows;
}

inline size_t head_row_bytes_for(int type, int width) {
    if (type == kTiledQ4) return size_t(width / 32) * 18;
    return size_t(width / 32) * 34;
}

// Asymmetric TP2 draft head split (V3-09, FNX_DF2_TP2_HEAD_BIAS).
// Splits vocab rows into [0, local_rows) on Card 0 and [remote_first, vocab) on Card 1,
// biasing up to 80%-100% onto Card 1 based on remaining dual-GPU VRAM headroom.
struct HeadSplit {
    size_t local_rows = 0;
    size_t remote_first = 0;
    size_t remote_count = 0;
    double remote_frac = 0.0;
};

inline bool iequals_ascii(const char* a, const char* b) {
    if (!a || !b) return false;
    while (*a && *b) {
        char ca = *a >= 'A' && *a <= 'Z' ? char(*a - 'A' + 'a') : *a;
        char cb = *b >= 'A' && *b <= 'Z' ? char(*b - 'A' + 'a') : *b;
        if (ca != cb) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

inline HeadSplit plan_tp2_head_split(size_t vocab,
                                     uint64_t free_card0,
                                     uint64_t free_card1,
                                     size_t head_bytes_per_row,
                                     int max_cols,
                                     const char* bias_env,
                                     bool align16 = true,
                                     uint64_t min_card1_reserve_bytes = 512ull << 20) {
    HeadSplit sp{};
    if (vocab == 0) return sp;
    const size_t half = vocab / 2;
    auto symmetric = [&]() {
        HeadSplit s;
        s.local_rows = half;
        s.remote_first = half;
        s.remote_count = vocab - half;
        s.remote_frac = double(s.remote_count) / double(vocab);
        return s;
    };
    if (!bias_env || !bias_env[0] || iequals_ascii(bias_env, "off") || iequals_ascii(bias_env, "0") ||
        iequals_ascii(bias_env, "symmetric")) {
        return symmetric();
    }
    double frac = 0.5;
    if (iequals_ascii(bias_env, "auto")) {
        const size_t per_row = head_bytes_per_row + sizeof(int32_t) + size_t(std::max(1, max_cols)) * sizeof(float);
        const double total_h = double(vocab) * double(per_row);
        if (total_h <= 0.0) return symmetric();
        const double diff = free_card1 > free_card0 ? double(free_card1 - free_card0) : 0.0;
        double f = 0.5 + diff / (2.0 * total_h);
        double f_max = 0.5;
        if (free_card1 > min_card1_reserve_bytes) {
            f_max = std::min(1.0, double(free_card1 - min_card1_reserve_bytes) / total_h);
            if (f_max < 0.5) f_max = 0.5;
        }
        f = std::clamp(f, 0.5, f_max);
        if (f >= 0.95 && f_max >= 1.0 - 1e-9) f = 1.0;
        else if (f <= 0.52) f = 0.5;
        frac = f;
    } else {
        char* end = nullptr;
        const double parsed = std::strtod(bias_env, &end);
        if (!end || end == bias_env || !std::isfinite(parsed)) return symmetric();
        frac = std::clamp(parsed, 0.5, 1.0);
    }
    if (frac >= 1.0 - 1e-9) {
        sp.local_rows = 0;
        sp.remote_first = 0;
        sp.remote_count = vocab;
        sp.remote_frac = 1.0;
        return sp;
    }
    if (std::abs(frac - 0.5) < 1e-9) return symmetric();
    size_t local = static_cast<size_t>(std::llround(double(vocab) * (1.0 - frac)));
    if (align16 && vocab >= 32) local = (local / 16) * 16;
    if (local >= vocab) local = align16 && vocab >= 32 ? vocab - 16 : vocab - 1;
    sp.local_rows = local;
    sp.remote_first = local;
    sp.remote_count = vocab - local;
    sp.remote_frac = double(sp.remote_count) / double(vocab);
    return sp;
}

// V3-08: Dual-GPU DFlash2 auto headroom probe (FNX_DF2_DUAL_GPU=auto).
// Falls back to single-GPU when Card 1 free VRAM cannot hold the pack + head + lanes + safety reserve.
inline bool dual_gpu_auto_fits(uint64_t free_card1,
                               uint64_t pack_bytes,
                               uint64_t head_bytes,
                               int card1_lanes,
                               uint64_t reserve_bytes = 4096ull << 20) {
    const uint64_t per_lane = 112ull << 20;
    const uint64_t need = pack_bytes + head_bytes + uint64_t(std::max(1, card1_lanes)) * per_lane;
    return free_card1 >= need && (free_card1 - need) >= reserve_bytes;
}

// V3-10 (F-07): SM75 TC GEMM policy.
// Restricts Turing INT8 TC GEMM to multi-lane batched Q4 (ncols >= 16) or Q8_0 (ncols >= 8 batched, >= 4 single-tile).
inline bool sm75_tc_gemm_allowed(bool q4, int ncols, bool batch) {
    if (batch) return q4 ? (ncols >= 16) : (ncols >= 8);
    return !q4 && ncols >= 4;
}

// V3-10 (F-07): SM75 Q4_0 GEMM rows-per-warp selector.
// Guards R=2 for rows <= 1024 (variant 17: W=2, R=2, U=2; never R=1 variant 34).
inline int sm75_q4_variant_for_rows(int rows, bool tune75) {
    if (!tune75) return 17;
    return rows >= 8 * 68 * 8 ? 11 : 17;
}

// V3-09 CPU reference helpers for Q8_0 -> Q4_0 LM head quantization, tiled Q4_0 dot product, and single-pass Top-1 + sum_exp.
inline uint16_t float_to_fp16_bits_ref(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = int32_t((x >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        const uint32_t m = (mant | 0x800000u) >> (1 - exp);
        return uint16_t(sign | ((m + 0x1000u) >> 13));
    }
    if (exp >= 31) return uint16_t(sign | 0x7c00u);
    uint32_t r = (mant + 0x1000u) >> 13;
    int32_t e = exp;
    if (r == 0x400u) { r = 0; ++e; }
    if (e >= 31) return uint16_t(sign | 0x7c00u);
    return uint16_t(sign | (uint32_t(e) << 10) | r);
}

inline float fp16_bits_to_float_ref(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, mant = h & 0x3ffu, bits = 0;
    if (e == 0) {
        if (mant == 0) bits = sign;
        else {
            e = 127 - 15 + 1;
            while (!(mant & 0x400u)) { mant <<= 1; --e; }
            bits = sign | (e << 23) | ((mant & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((e + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Convert one 32-element ggml Q8_0 block (34 B) into one ggml Q4_0 block (18 B), matching ggml quantize_row_q4_0_ref.
inline void q8_0_to_q4_0_block_ref(const uint8_t q8[34], uint8_t q4[18]) {
    uint16_t dh8 = uint16_t(q8[0]) | (uint16_t(q8[1]) << 8);
    const float d8 = fp16_bits_to_float_ref(dh8);
    float vals[32];
    float amax = 0.0f, vmax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float v = d8 * float(int8_t(q8[2 + i]));
        vals[i] = v;
        const float av = std::fabs(v);
        if (av > amax) { amax = av; vmax = v; }
    }
    const float d4 = vmax / -8.0f;
    const float inv = d4 != 0.0f ? 1.0f / d4 : 0.0f;
    const uint16_t dh4 = float_to_fp16_bits_ref(d4);
    q4[0] = uint8_t(dh4 & 0xffu);
    q4[1] = uint8_t(dh4 >> 8);
    for (int i = 0; i < 16; ++i) {
        const int ql = std::clamp(int(vals[i] * inv + 8.5f), 0, 15);
        const int qh = std::clamp(int(vals[i + 16] * inv + 8.5f), 0, 15);
        q4[2 + i] = uint8_t(ql | (qh << 4));
    }
}

// Exact dot product of a Q4_0 row [width] against planar Q8 activation [width] (codes + per-32 scales).
inline float q4_0_dot_planar_q8_ref(const uint8_t* q4_row, const int8_t* xq, const float* xd, int width) {
    const int nb = width / 32;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = q4_row + size_t(b) * 18;
        const uint16_t dh = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8);
        const float dw = fp16_bits_to_float_ref(dh);
        int isum = 0, xsum = 0;
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = blk[2 + i];
            const int xl = int(xq[b * 32 + i]);
            const int xh = int(xq[b * 32 + 16 + i]);
            xsum += xl + xh;
            isum += int(byte & 0x0fu) * xl + int(byte >> 4) * xh;
        }
        acc += (dw * xd[b]) * float(isum - 8 * xsum);
    }
    return acc;
}

// CPU reference for single-pass online Top-1 + sum_exp and TP2 merge (V3-09).
struct Top1Summary {
    float max_val = -std::numeric_limits<float>::infinity();
    float sum_exp = 0.0f;
    int32_t tok = 0;
    float prob() const { return sum_exp > 0.0f ? (1.0f / sum_exp) : 0.0f; }
};

inline Top1Summary top1_sum_exp_ref(const float* logits, int n, const int32_t* idx_map = nullptr) {
    Top1Summary s;
    int best_idx = 0x7fffffff;
    for (int i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v > s.max_val) {
            s.sum_exp = (s.max_val == -std::numeric_limits<float>::infinity())
                            ? 1.0f
                            : (s.sum_exp * std::exp(s.max_val - v) + 1.0f);
            s.max_val = v;
            best_idx = i;
        } else if (v > -std::numeric_limits<float>::infinity()) {
            if (v == s.max_val && i < best_idx) best_idx = i;
            s.sum_exp += std::exp(v - s.max_val);
        }
    }
    if (s.max_val > -std::numeric_limits<float>::infinity() && best_idx < n) {
        s.tok = idx_map ? idx_map[best_idx] : best_idx;
    }
    return s;
}

inline Top1Summary merge_top1_ref(const Top1Summary& left, const Top1Summary& right, bool remote_only = false) {
    if (remote_only) return right;
    Top1Summary out;
    const float nm = std::max(left.max_val, right.max_val);
    if (nm > -std::numeric_limits<float>::infinity()) {
        const float sa = left.max_val > -std::numeric_limits<float>::infinity() ? left.sum_exp * std::exp(left.max_val - nm) : 0.0f;
        const float sb = right.max_val > -std::numeric_limits<float>::infinity() ? right.sum_exp * std::exp(right.max_val - nm) : 0.0f;
        out.max_val = nm;
        out.sum_exp = sa + sb;
    }
    out.tok = (right.max_val > left.max_val) ? right.tok : left.tok;
    return out;
}

}  // namespace fnx::df2

#ifndef FNX_DF2_HEAD_SPLIT_CPU_ONLY
#include <cuda_runtime.h>

namespace strata::core {
class Dflash2Drafter;

// Bridge owns the graphs. Only a synchronous host recording/launch scope
// needs this view. Captured nodes retain device addresses, never this view.
struct SplitBatch {
    static constexpr int limit = 4;
    static constexpr int mask_slots = 1 << limit;   // 16 slots cover all 15 non-empty subsets of 4 lanes
    static constexpr int ctx_buckets = 4;           // packed context row buckets: 8, 16, 24, 32
    struct CtxMeta {
        int32_t pos[limit * 8]{};        // packed context position per row (-1 = pad)
        int32_t lane_idx[limit * 8]{};   // owning slot index 0..count-1 (-1 = pad)
        int32_t local_row[limit * 8]{};  // row index inside owning lane's landing_ (0..7)
        int32_t total_rows = 0;
        int32_t pad[3]{};
    };
    struct Slot {
        Dflash2Drafter* dr;
        int lane;
        int rows;
        int64_t pos;
        int anchor;
        const float* embedding;
    } slots[limit]{};
    struct Graph {
        cudaGraphExec_t exec[ctx_buckets]{};
        cudaGraphExec_t exec_top1[ctx_buckets]{};
        Dflash2Drafter* lanes[limit]{};
        int count{};
        int drafts{};
    } graphs[mask_slots]{};
    CtxMeta* h_ctx = nullptr;
    CtxMeta* m_ctx = nullptr;
    CtxMeta* d_ctx = nullptr;
    int capacity = 1, count = 0;
    int mask = 0;
    int ctx_bucket = 0;          // 0..3 -> n_cap = (ctx_bucket + 1) * 8
    // Defaults stay off for compatibility. The upper layer may set these from
    // FNX_DF2_COMPACT_CTX and FNX_DF2_MASK_GRAPH_CACHE explicitly.
    bool compact_ctx = false;
    bool mask_cache = false;
};

#ifdef STRATA_DF2_NO_BIND
inline thread_local SplitBatch* split_batch = nullptr;
struct BatchScope {
    SplitBatch* prev = split_batch;
    explicit BatchScope(SplitBatch& b) { split_batch = &b; }
    ~BatchScope() { split_batch = prev; }
};
#else
inline constexpr SplitBatch* split_batch = nullptr;
#endif
}

namespace strata::kernels {
struct Df2Mat;
void df2_topk_strided(const float* logits, int n, int stride, const int32_t* ids, int rows,
                      uint32_t* scratch, float* val, int32_t* tok, void* stream);
void df2_top1_strided(const float* logits, int n, int stride, const int32_t* ids, int rows,
                      uint32_t* scratch, float* val, int32_t* tok, void* stream);
void df2_top1_finalize(const float* val, const int32_t* tok, int rows, int32_t* out_tok, float* out_prob, void* stream);
void df2_q8_to_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream);
void df2_quant_rows_packed(const float* p0, const float* p1, const float* p2, const float* p3,
                           const int32_t* lane_idx, const int32_t* local_row, int K, int ncols,
                           void* xq, float* xd, void* stream);
void df2_ring_storage_packed(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                             const int32_t* lane_idx,
                             float* kr0, float* kr1, float* kr2, float* kr3,
                             float* vr0, float* vr1, float* vr2, float* vr3,
                             int64_t* tg0, int64_t* tg1, int64_t* tg2, int64_t* tg3,
                             const int32_t* ep0, const int32_t* ep1, const int32_t* ep2, const int32_t* ep3,
                             int slots, int rows, int heads, float eps, void* stream, bool fp16);
void df2_gemm_impl(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream, bool batch);
// Explicit storage format keeps the public float-ring ABI unchanged.
void df2_attention_storage(const float* q, const float* kr, const float* vr, const float* kb, const float* vb,
    const int32_t* anchor, int slots, int window, float* part, void* xq, float* xd, int nh, int nkv,
    void* stream, const int64_t* tags, const int32_t* epoch, bool causal, bool fp16, bool sm75_tc, bool* used_sm75 = nullptr);
void df2_ring_storage(const float* k, const float* v, const float* gamma, const int32_t* pos, const float* table,
    float* kr, float* vr, int slots, int rows, int heads, float eps, void* stream, int64_t* tag,
    const int32_t* epoch, bool fp16);
}

namespace fnx::df2 {
struct Candidates {
  float val[strata::core::SplitBatch::limit * 7 * 16];
  int32_t tok[strata::core::SplitBatch::limit * 7 * 16];
};
struct HeadTag {
  unsigned ordinal, signal;
};
void push_x(const void *x, void *remote, size_t bytes, HeadTag *local,
            HeadTag *peer, cudaStream_t st);
void wait_x(HeadTag *local, cudaStream_t st);
void send_candidates(const Candidates *src, Candidates *dst, int rows,
                     HeadTag *local, HeadTag *peer, cudaStream_t st);
void merge_candidates(float *val, int32_t *tok, const Candidates *peer,
                      const HeadTag *local, int rows, cudaStream_t st);
void copy_candidates(float *val, int32_t *tok, const Candidates *peer,
                     const HeadTag *local, int rows, cudaStream_t st);
void send_top1_candidates(const Candidates *src, Candidates *dst, int rows,
                          HeadTag *local, HeadTag *peer, cudaStream_t st);
void merge_top1_candidates(float *val, int32_t *tok, const Candidates *peer,
                           const HeadTag *local, int rows, bool remote_only,
                           cudaStream_t st);
namespace mapped {
void push_x(const void *x, void *remote, size_t bytes, HeadTag *local,
            HeadTag *peer, cudaStream_t st);
void wait_x(HeadTag *local, cudaStream_t st);
void send_candidates(const Candidates *src, Candidates *dst, int rows,
                     HeadTag *local, HeadTag *peer, cudaStream_t st);
void merge_candidates(float *val, int32_t *tok, const Candidates *peer,
                      const HeadTag *local, int rows, cudaStream_t st);
void copy_candidates(float *val, int32_t *tok, const Candidates *peer,
                     const HeadTag *local, int rows, cudaStream_t st);
void send_top1_candidates(const Candidates *src, Candidates *dst, int rows,
                          HeadTag *local, HeadTag *peer, cudaStream_t st);
void merge_top1_candidates(float *val, int32_t *tok, const Candidates *peer,
                           const HeadTag *local, int rows, bool remote_only,
                           cudaStream_t st);
}
void set_greedy_hint(bool greedy);
bool greedy_hint();
bool greedy_top1_active();
} // namespace fnx::df2
#endif  // FNX_DF2_HEAD_SPLIT_CPU_ONLY

#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace strata::core {
class Dflash2Drafter;

// Bridge owns the graphs. Only a synchronous host recording/launch scope
// needs this view. Captured nodes retain device addresses, never this view.
struct SplitBatch {
    static constexpr int limit = 4;
    struct Slot {
        Dflash2Drafter* dr;
        int rows;
        int64_t pos;
        int anchor;
        const float* embedding;
    } slots[limit]{};
    struct Graph {
        cudaGraphExec_t exec{};
        Dflash2Drafter* lanes[limit]{};
        int drafts{};
    } graphs[limit + 1]{};
    int capacity = 1, count = 0;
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
namespace mapped {
void push_x(const void *x, void *remote, size_t bytes, HeadTag *local,
            HeadTag *peer, cudaStream_t st);
void wait_x(HeadTag *local, cudaStream_t st);
void send_candidates(const Candidates *src, Candidates *dst, int rows,
                     HeadTag *local, HeadTag *peer, cudaStream_t st);
void merge_candidates(float *val, int32_t *tok, const Candidates *peer,
                      const HeadTag *local, int rows, cudaStream_t st);
}
} // namespace fnx::df2

// Decode and fallback prompt MoE down-projection kernels for 256-value superblock quants
// (Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XXS, IQ2_XS) when per-card FF slice is a whole multiple of 256.
#pragma once

#include <cstddef>
#include <cstdint>

#include "model.hpp"

namespace fnx {

struct Job;
struct BigJob;

inline bool is_down_256(uint32_t t) {
    return t == T_Q4_K || t == T_Q5_K || t == T_Q6_K || t == T_IQ4_XS || t == T_IQ3_S || t == T_IQ3_XXS || t == T_IQ2_S || t == T_IQ2_XXS || t == T_IQ2_XS;
}

void moe_down_k(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const float* gu, float* part, void* st);
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B
inline constexpr bool gpu_overlap_auto(int slots, int total, int tokens, bool mtp_verify) {
    return tokens >= 4 && tokens <= 8 && !mtp_verify && 100LL * slots < 55LL * total;
}
// Split-stream decode: only the down jobs' y rows belong to this stream.
void moe_down_k_jobs(const DW&, size_t, const Job*, const int*, int, const float*, float*, void*);
void moe_down_jobs(const DW&, size_t, const Job*, const int*, int, const float*, float*, void*);

// Optional work for the last router warp, after the shared expert was scheduled.
struct DecodeCachePlan {
    int* scratch = nullptr;
    bool overlap = false, protect = false, probation = false;
    const int* const* lanes = nullptr;
    const int* first = nullptr;
    const int* row_pos = nullptr;
    unsigned long long* stats = nullptr;
};
void router_route_planned(const float*, const float*, float*, int, int*, float*, Job*, Job*, int*, void*,
                          const ExpertCache*, int, int*, const Q8S*, int, const void*, float*, DecodeCachePlan);
#endif
void moe_down_big_k(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const float* gu, float* part, void* st);

}  // namespace fnx

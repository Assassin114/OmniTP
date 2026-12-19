// Decode and fallback prompt MoE down-projection kernels for 256-value superblock quants
// (Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XXS, IQ2_XS) when per-card FF slice is a whole multiple of 256.
#pragma once

#include <cstddef>
#include <cstdint>

#include "model.hpp"

namespace fnx {

struct Job;
struct BigJob;

#ifdef __CUDACC__
#define FNX_POLICY_HD __host__ __device__
#else
#define FNX_POLICY_HD
#endif
namespace cold_policy {
FNX_POLICY_HD inline uint16_t anchors(int rows, bool batched, const int* first) {
    if (!batched) return 1;
    if (!first) return uint16_t((1u << rows) - 1);
    uint16_t mask = 1;
    for (int i = 0; i < rows; ++i)
        if (unsigned(first[i]) < unsigned(rows)) mask |= uint16_t(1u << first[i]);
    return mask;
}
template<class J>
FNX_POLICY_HD inline bool keep_job(const J& job, uint16_t anchor_row_mask) {
    for (int i = 0; i < job.n; ++i)
        if ((anchor_row_mask >> job.y[i]) & 1u) return true;
    return false;
}
FNX_POLICY_HD constexpr bool first_miss(int n, unsigned heat, bool seen) {
    return n == 1 && !heat && !seen;
}
FNX_POLICY_HD constexpr bool rotate(unsigned step) { return !(step & 31u); }
// A nonzero mailbox flag can also carry up to two selected expert IDs.
// 1 is reserved for legacy all-miss routing, 0 disables the mailbox.
FNX_POLICY_HD constexpr unsigned selection(int a, int b) {
    return unsigned(a + 1) << 1 | unsigned(b + 1) << 11;
}
FNX_POLICY_HD constexpr bool selected(unsigned code, int e) {
    return code == 1 || ((code >> 1) & 1023u) == unsigned(e+1) || (code >> 11) == unsigned(e+1);
}
FNX_POLICY_HD constexpr bool take(int rank, int limit) {
    return rank < limit && rank < 2;
}
} // namespace cold_policy
#undef FNX_POLICY_HD


inline bool is_down_256(uint32_t t) {
    return t == T_Q4_K || t == T_Q5_K || t == T_Q6_K || t == T_IQ4_XS || t == T_IQ3_S || t == T_IQ3_XXS || t == T_IQ2_S || t == T_IQ2_XXS || t == T_IQ2_XS;
}

void moe_down_k(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const float* gu, float* part, void* st);
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B
void moe_split_copy_phase(const ExpertCache&, int, const int*, int, bool, void*);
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

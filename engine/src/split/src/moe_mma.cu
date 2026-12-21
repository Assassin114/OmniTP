// The prompt path's routed experts on the tensor cores (moe_mma.cuh), in an object of their own so a change to them
// recompiles in seconds.
#include "kernels.hpp"
#include "env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "qdot.cuh"   // block layouts and codebook tables (strata-quant-common.h)

namespace fnx {

namespace {

void ck_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
__device__ __forceinline__ float silu_(float x) { return x / (1.0f + __expf(-x)); }

#include "moe_w.cuh"
#include "moe_mma.cuh"
#include "moe_mma_iq.cuh"

template <int TYPE, bool Hmma>
void mma_dispatch(const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap, const __half* x, float* out, cudaStream_t s) {
    constexpr size_t sm = mm_smem<MM_BM>();
    static_assert(sm <= 48 * 1024, "moe_mma: shared memory past the default limit");
    const dim3 grid((w.nrows + MM_BM - 1) / MM_BM, njobs_cap);
#if FNX_ARCH == 75 && !FNX_HIP
#if FNX_Q4_35B
    static const bool compact = env_int("FNX_Q4_MOE_COMPACT", 0) != 0;
#else
    static const bool compact = env_int("FNX_PF_MOE_TILE75", 1) != 0;
    if constexpr (TYPE == T_Q2_0 || TYPE == T_IQ3_XXS || TYPE == T_Q4_K) {
        // Only Q4_K gained consistently in both transports. An explicit value overrides all three types.
        static const bool unpack = env_int("FNX_PF_MOE_UNPACK75", TYPE == T_Q4_K) != 0;
        if (unpack) {
            k_moe_mma<TYPE, MM_BM, Hmma, true><<<grid, MM_THREADS, sm, s>>>(w, jobs, njobs, x, w.ncols, out, compact);
            return;
        }
    }
#endif
    k_moe_mma<TYPE, MM_BM, Hmma><<<grid, MM_THREADS, sm, s>>>(w, jobs, njobs, x, w.ncols, out, compact);
#else
    k_moe_mma<TYPE, MM_BM><<<grid, MM_THREADS, sm, s>>>(w, jobs, njobs, x, w.ncols, out);
#endif
}

#if FNX_ARCH == 75 && !FNX_HIP
bool use_hmma75(int cols) {
#if FNX_Q4_35B
    static const bool both = env_flag("FNX_Q4_MOE_HMMA1688");
    static const bool down = env_int("FNX_Q4_MOE_HMMA1688_DOWN", both) != 0;
    static const bool gate = env_int("FNX_Q4_MOE_HMMA1688_GATE", both) != 0;
    return cols == N ? gate : down;
#else
    static const bool enabled = env_int("FNX_PF_MOE_HMMA75", 1) != 0;
    return enabled;
#endif
}

template<int TYPE, bool Fast = false>
void launch_pair(MoeW w, const BigJob* jobs, const int* njobs, int cap, const __half* x, __half* h, cudaStream_t s) {
    constexpr size_t bytes = mm_smem<MM_BM>() + PF_JOB * MM_BM * sizeof(float);
    static_assert(bytes + sizeof(BigJob) <= 48 * 1024);
    dim3 grid(w.nrows / (2 * MM_BM), cap);
    if (use_hmma75(w.ncols))
        k_moe_swiglu75<TYPE, true, Fast><<<grid, MM_THREADS, bytes, s>>>(w, jobs, njobs, x, h);
    else if constexpr (TYPE != T_IQ2_S)
        k_moe_swiglu75<TYPE, false, Fast><<<grid, MM_THREADS, bytes, s>>>(w, jobs, njobs, x, h);
}
#endif

template <int TYPE>
void mma_launch(const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap, const __half* x, float* out, cudaStream_t s) {
#if FNX_ARCH == 75 && !FNX_HIP
    if (use_hmma75(w.ncols)) return mma_dispatch<TYPE, true>(w, jobs, njobs, njobs_cap, x, out, s);
#endif
    mma_dispatch<TYPE, false>(w, jobs, njobs, njobs_cap, x, out, s);
}

void moe_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const __half* x, float* out, void* st) {
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    if (w.ncols % 32) throw std::runtime_error("moe_mma: columns not in units of 32");
    cudaStream_t s = (cudaStream_t) st;
    switch (A.type) {
        case T_Q4_K: mma_launch<T_Q4_K>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q5_K: mma_launch<T_Q5_K>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q6_K: mma_launch<T_Q6_K>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q5_1: mma_launch<T_Q5_1>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q8_0: mma_launch<T_Q8_0>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q4_0: mma_launch<T_Q4_0>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ4_NL: mma_launch<T_IQ4_NL>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ4_XS: mma_launch<T_IQ4_XS>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ3_S: mma_launch<T_IQ3_S>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ3_XXS: mma_launch<T_IQ3_XXS>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q2_0: mma_launch<T_Q2_0>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ2_XXS: mma_launch<T_IQ2_XXS>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ2_XS: mma_launch<T_IQ2_XS>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ2_S: mma_launch<T_IQ2_S>(w, jobs, njobs, njobs_cap, x, out, s); break;
        default: throw std::runtime_error("moe_mma: expert type " + std::to_string(A.type) + " not handled");
    }
    ck_launch("moe_mma");
}
}  // namespace
#if FNX_ARCH == 75 && !FNX_HIP
bool moe_pair75(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int cap, const __half* x,
                int ffs, uint16_t* out, cudaStream_t s) {
    static const bool enabled = env_int("FNX_MOE_FUSE_SWIGLU_FP16", 0) != 0;
    if (!enabled || ffs % MM_BM || A.n_out != 2 * ffs || A.n_in % 32) return false;
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    auto* h = reinterpret_cast<__half*>(out);
    switch (A.type) {
        case T_IQ4_XS: launch_pair<T_IQ4_XS>(w, jobs, njobs, cap, x, h, s); break;
        case T_Q4_K: launch_pair<T_Q4_K>(w, jobs, njobs, cap, x, h, s); break;
        case T_Q5_K: launch_pair<T_Q5_K>(w, jobs, njobs, cap, x, h, s); break;
        case T_Q6_K: launch_pair<T_Q6_K>(w, jobs, njobs, cap, x, h, s); break;
        case T_IQ3_S: launch_pair<T_IQ3_S>(w, jobs, njobs, cap, x, h, s); break;
        case T_IQ3_XXS: launch_pair<T_IQ3_XXS>(w, jobs, njobs, cap, x, h, s); break;
        case T_Q2_0: launch_pair<T_Q2_0>(w, jobs, njobs, cap, x, h, s); break;
        case T_Q8_0: launch_pair<T_Q8_0>(w, jobs, njobs, cap, x, h, s); break;
        case T_Q4_0: launch_pair<T_Q4_0>(w, jobs, njobs, cap, x, h, s); break;
        case T_IQ4_NL: launch_pair<T_IQ4_NL>(w, jobs, njobs, cap, x, h, s); break;
        case T_Q5_1: launch_pair<T_Q5_1>(w, jobs, njobs, cap, x, h, s); break;
        case T_IQ2_XXS: launch_pair<T_IQ2_XXS>(w, jobs, njobs, cap, x, h, s); break;
        case T_IQ2_XS: launch_pair<T_IQ2_XS>(w, jobs, njobs, cap, x, h, s); break;
        case T_IQ2_S:
            // The paired 884 variant spills on Turing. Keep the two-launch fallback.
            if (!use_hmma75(w.ncols)) return false;
            launch_pair<T_IQ2_S>(w, jobs, njobs, cap, x, h, s);
            break;
        default: return false;
    }
    ck_launch("moe_pair75");
    return true;
}
#endif
void moe_gate_up_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const uint16_t* xh, float* gu, void* st) {
    moe_mma(A, sa, jobs, njobs, njobs_cap, reinterpret_cast<const __half*>(xh), gu, st);
}
void swiglu_h16(const float* gu, int ffs, int P, uint16_t* h16, void* st) {
    k_swiglu_h16<<<(unsigned) std::min<size_t>(4096, ((size_t) P * ffs + 255) / 256), 256, 0, (cudaStream_t) st>>>(gu, ffs, P, reinterpret_cast<__half*>(h16));
    ck_launch("swiglu_h16");
}
void moe_down_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const uint16_t* h16, float* part, void* st) {
    moe_mma(A, sa, jobs, njobs, njobs_cap, reinterpret_cast<const __half*>(h16), part, st);
}

}  // namespace fnx

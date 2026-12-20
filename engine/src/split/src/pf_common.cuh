// What both models' prompt paths (prefill.cu, s27_prefill.cu) share: their error checks, the zeroed owned allocation
// every buffer comes from, the dequantizations and grid helper, and the copy-engine ring (pf_ring_plan.hpp's steps: a
// card's addend packed to fp16, added to what came in, the gathered sum read back), each setting the window's error
// bit 2 past fp16's range. The ring round itself is pf_ring_run, which both files' ring shapes run.
#pragma once

#if !defined(FNX_PF_POLICY_ONLY) || defined(FNX_PF_HALF_TEST)
#include <cuda_fp16.h>
#endif

namespace fnx {
// Only a one-chunk pass with a spare set may be split. Keep its exact row budget.
constexpr int hr_first_rows(int rows, int cap, int sets, bool enabled) {
    return enabled && sets >= 2 && rows >= 2048 && rows < 8192 && rows <= cap
        ? (rows / 2 + 127) / 128 * 128 : 0;
}
#if !defined(FNX_PF_POLICY_ONLY) || defined(FNX_PF_HALF_TEST)
// Shared by the mapped-memory kernel and the host-only binary16 oracle test.
#ifdef __CUDACC__
__host__ __device__
#endif
inline float hr_reduce(float local, float remote, bool local_first, bool& overflow) {
    const float a = local_first ? local : remote, b = local_first ? remote : local;
    const float sum = __half2float(__float2half_rn(a)) + b;
    overflow = !(a >= -65504.f && a <= 65504.f && sum >= -65504.f && sum <= 65504.f);
    return __half2float(__float2half_rn(sum));
}
#endif
}  // namespace fnx

#ifndef FNX_PF_POLICY_ONLY
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "kernels.hpp"
#include "owned.hpp"
#include "pf_ring_plan.hpp"
#include "env.hpp"
#if defined(_WIN32) && !FNX_HIP
#include <chrono>
#include <future>
#include <memory>
#endif

#ifndef FNX_ZERO_DEV
#define FNX_ZERO_DEV(p, bytes) cudaMemset((p), 0, (bytes))
#endif

namespace fnx {

inline void ckc(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("prefill: ") + what + ": " + cudaGetErrorString(e));
}
#if defined(_WIN32) && !FNX_HIP
inline void CUDART_CB pf_pass_complete(void* raw) {
    std::unique_ptr<std::promise<void>> signal(static_cast<std::promise<void>*>(raw));
    signal->set_value();
}

inline void pf_wait_pass(cudaStream_t stream, std::chrono::steady_clock::time_point deadline) {
    struct PassEvent {
        cudaEvent_t ev = nullptr;
        ~PassEvent() { if (ev) cudaEventDestroy(ev); }
    } done;
    ckc(cudaEventCreateWithFlags(&done.ev, cudaEventDisableTiming | cudaEventBlockingSync), "pass event");
    ckc(cudaEventRecord(done.ev, stream), "pass record");
    const auto spin = std::chrono::steady_clock::now() + std::chrono::microseconds(40);
    do {
        const auto q = cudaEventQuery(done.ev);
        if (q == cudaSuccess) return;
        if (q != cudaErrorNotReady) ckc(q, "pass query");
    } while (std::chrono::steady_clock::now() < spin);
    // EventSynchronize alone cannot time out. The callback owns the signal
    // even if the watchdog fires and the caller unwinds before notification.
    auto signal = std::make_unique<std::promise<void>>();
    auto ready = signal->get_future();
    auto* raw = signal.release();
    const auto status = cudaLaunchHostFunc(stream, pf_pass_complete, raw);
    if (status != cudaSuccess) {
        delete raw;
        ckc(status, "pass notification");
    }
    if (ready.wait_until(deadline) != std::future_status::ready) {
        const auto q = cudaEventQuery(done.ev);
        if (q == cudaErrorNotReady) throw std::runtime_error("prefill: event timeout after 120 s");
        ckc(q, "pass watchdog");
    }
    ckc(cudaEventSynchronize(done.ev), "pass sync");
}
#endif

inline void ckb(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("prefill: cublas ") + what + ": " + std::to_string((int) s));
}
inline void cud(CUresult e, const char* what) {
    if (e != CUDA_SUCCESS) {
        const char* s = nullptr;
        cuGetErrorString(e, &s);
        throw std::runtime_error(std::string("prefill: ") + what + ": " + (s ? s : "?"));
    }
}

// Create a non-blocking owned stream; with prio_on (NVIDIA), high_prio picks greatest priority (hi)
// for cross-card communication streams and !high_prio picks least priority (lo) for background H2D staging.
inline void pf_create_stream(cudaStream_t* s, bool prio_on, bool high_prio, const char* what) {
#if !FNX_HIP
    if (prio_on) {
        int lo = 0, hi = 0;
        ckc(cudaDeviceGetStreamPriorityRange(&lo, &hi), "stream priority range");
        ckc(cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, high_prio ? hi : lo), what);
        own_stream(*s);
        return;
    }
#else
    (void) prio_on;
    (void) high_prio;
#endif
    ckc(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking), what);
    own_stream(*s);
}

// the prompt path's allocations on the card being set up: reset per card as it is built; Flash-Next's later stages
// save and restore it around their own, and the 27B allocates nothing after prefill_alloc
inline size_t pf_card_bytes = 0;
// a buffer of n T's, zeroed and owned. A failure names the card, what is free there and what the prompt path already
// holds: which of the two this allocation died between is the whole question when the pool is sized from free VRAM
template <typename T> T* palloc(size_t n) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, n * sizeof(T));
    if (e != cudaSuccess) {
        cudaGetLastError();
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        int dev = -1;
        cudaGetDevice(&dev);
        throw std::runtime_error("prefill: cudaMalloc of " + std::to_string(n * sizeof(T) >> 20) + " MiB on card " + std::to_string(dev) +
                                 ": " + cudaGetErrorString(e) + " (" + std::to_string(fr >> 20) + " MiB free; the prompt path holds " +
                                 std::to_string(pf_card_bytes >> 20) + " MiB there already)");
    }
    pf_card_bytes += n * sizeof(T);
    ckc(FNX_ZERO_DEV(p, n * sizeof(T)), "cudaMemset");
    own_dev(p);
    return (T*) p;
}

// FNX_HOSTRING: n zeroed values of page-locked, mapped, portable host memory both cards reach (the prompt path's exchange
// buffers and flags), released by ~Engine
template <typename T> T* hpalloc(size_t n) {
#if !FNX_HOSTRING
    return palloc<T>(n);
#else
    void* p = nullptr;
    const cudaError_t e = cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocPortable | cudaHostAllocMapped);
    if (e != cudaSuccess) throw std::runtime_error("prefill: cudaHostAlloc of " + std::to_string(n * sizeof(T) >> 20) + " MiB: " + cudaGetErrorString(e));
    std::memset(p, 0, n * sizeof(T));
    own_pinned(p);
    return (T*) p;
#endif
}

#if FNX_HIP
// FNX_PF_PEER: n zeroed values of fine-grained device memory on the current card (the other cards' kernels store into it; hip/peer.h enabled the access), released by ~Engine
template <typename T> T* ppalloc(size_t n) {
    void* p = nullptr;
    if (hipExtMallocWithFlags(&p, n * sizeof(T), hipDeviceMallocFinegrained) != hipSuccess)
        throw std::runtime_error("prefill: fine-grained device allocation of " + std::to_string(n * sizeof(T) >> 10) + " KiB failed");
    pf_card_bytes += n * sizeof(T);
    ckc(FNX_ZERO_DEV(p, n * sizeof(T)), "peer buffer clear");
    own_dev(p);
    return (T*) p;
}
#endif

#if !FNX_HIP && !FNX_HOSTRING
template <typename T> T* ppalloc(size_t n) { return palloc<T>(n); }
#endif

// a grid of at most 4096 blocks over n values, 256 threads each
inline unsigned grid_for(size_t n) { return (unsigned) std::min<size_t>(4096, (n + 255) / 256); }

// the split Q8_0 layout (int8 rows, f16 scale per 32) to f16, d * q as ggml's dequantization to f16 rounds it
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
inline bool pf_q8_vec() {
    static const bool on = env_int("FNX_PF_Q8_VEC", FNX_NCARD == 2 ? 1 : 0) != 0;
    return on;
}
__device__ __forceinline__ uint4 pf_q8_unpack8(const int8_t* q, const uint16_t* d, size_t i) {
    const int lane = threadIdx.x & 3;
    const unsigned mask = 15u << (threadIdx.x & 28);
    const float scale = __shfl_sync(mask, lane ? 0.f : __half2float(__ushort_as_half(d[i/4])), 0, 4);
    const uint2 v = reinterpret_cast<const uint2*>(q)[i];
    unsigned packed[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned word = (j < 2 ? v.x : v.y) >> (16*(j%2));
        const float a = float(int8_t(word)), b = float(int8_t(word >> 8));
        const __half2 h = __floats2half2_rn(scale * a, scale * b);
        packed[j] = __half_as_ushort(h.x) | (unsigned(__half_as_ushort(h.y)) << 16);
    }
    return make_uint4(packed[0], packed[1], packed[2], packed[3]);
}
static __global__ void k_q8s_vec75(const int8_t* q, const uint16_t* d, size_t n8, __half* out) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n8; i += size_t(gridDim.x)*blockDim.x)
        reinterpret_cast<uint4*>(out)[i] = pf_q8_unpack8(q, d, i);
}
#endif
static __global__ void k_q8s_f16(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, size_t n, __half* __restrict__ out) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x)
        out[e] = __float2half(__half2float(__ushort_as_half(d[e / 32])) * (float) q[e]);
}
#if !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
inline void pf_unpack_q8(const int8_t* q, const uint16_t* d, size_t n, __half* out, cudaStream_t s) {
    if (pf_q8_vec() && n % 32 == 0 && !(uintptr_t(q) & 7) && !(uintptr_t(out) & 15)) {
        k_q8s_vec75<<<grid_for(n/8), 256, 0, s>>>(q, d, n/8, out);
        return;
    }
    k_q8s_f16<<<grid_for(n), 256, 0, s>>>(q, d, n, out);
}
#endif
static __global__ void k_f32_f16(const float* __restrict__ x, size_t n, __half* __restrict__ y) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) y[e] = __float2half(x[e]);
}

constexpr int PF_RING_STEPS = pf_ring_steps(NCARD);   // flags a set holds

// out = f16(x) over n values (n even)
static __global__ void k_pfr_pack(const float2* __restrict__ x, int n2, __half2* __restrict__ out, unsigned* err) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) {
        const float2 v = x[e];
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(err, 2u);   // past fp16's range (or NaN)
        out[e] = __floats2half2_rn(v.x, v.y);
    }
}
// out = f16(in + x) over n values (n even)
static __global__ void k_pfr_add(const __half2* __restrict__ in, const float2* __restrict__ x, int n2, __half2* __restrict__ out,
                                 unsigned* err) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) {
        const float2 a = __half22float2(in[e]), b = x[e];
        const float2 v = make_float2(a.x + b.x, a.y + b.y);
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(err, 2u);
        out[e] = __floats2half2_rn(v.x, v.y);
    }
}
// FNX_HOSTRING: a finished part from this card's gather buffer to the next card's, both in host memory, copied by a kernel. A host-to-host
// cudaMemcpyAsync blocks the calling thread until the stream has caught up, and the prompt path enqueues the cards one after the other on
// one thread: card 0's copy waits for a flag only card 1's (not yet enqueued) work sets, so the first read stalled. A kernel does not block.
static __global__ void k_pfr_copy(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n16, int sysfence = 0) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n16; e += (size_t) gridDim.x * blockDim.x) dst[e] = src[e];
#if FNX_HIP
    if (sysfence) __threadfence_system();   // (the destination is the next card's host memory)
#endif
}
// the direct gather's finishing add: f16(in + x) stored into every card's gathered rows (up to NCARD destinations, all host memory)
struct PfGatherDst {
    __half2* p[NCARD];
    int sysfence;   // DMA readers (FNX_PF_DMA=1) need the stores visible system-wide at once; kernel readers never did, and the fence flushes the L2
};
static __global__ void k_pfr_add_gather(const __half2* __restrict__ in, const float2* __restrict__ x, int n2, PfGatherDst dst, unsigned* err) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) {
        const float2 a = __half22float2(in[e]), b = x[e];
        const float2 v = make_float2(a.x + b.x, a.y + b.y);
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(err, 2u);
        const __half2 h = __floats2half2_rn(v.x, v.y);
#pragma unroll
        for (int d = 0; d < NCARD; ++d) dst.p[d][e] = h;
    }
#if FNX_HIP
    // the stores into the other cards' host buffers must be visible system-wide before the stream's flag write tells them so (a copy engine reads
    // that memory at once; a kernel read came late enough to hide it)
    if (dst.sysfence) __threadfence_system();
#endif
}
#if FNX_HIP || !FNX_HOSTRING
// FNX_PF_PEER, small chunks (rows <= p.a2a_rows): the sum in ONE cross-card latency instead of the ring's NCARD hops of copy + flag + wait. Every card stores its f32 addends of the
// chunk into slot [its number] of every other card's mailbox (device memory of the receiver, fine-grained), the last block to finish its stores raises the flag [its number] on
// every other card; then every card waits for its NCARD - 1 flags and makes the whole sum itself, row by row in the ring's own order and roundings: part k of the rows
// (rows [k C / n, (k + 1) C / n)) starts as f16(addend of card k), then card k + 1, k + 2, ... add their f32 addend to the f16 value and round to f16 again, so the result is
// bit for bit what the ring (PACK, ADD, GADD, OUT) produces. A flag is the sum's number (a wait passes on >=); one flag word per sender is enough: a sender cannot be a
// sum ahead of a set this card still reads (its next write to the same set follows this card's next sum).
static __global__ void k_pfa_push(const float4* __restrict__ x, int n4, float4* const* __restrict__ peer_box, unsigned* const* __restrict__ peer_flag, unsigned* __restrict__ counter,
                                  int g, unsigned seq, size_t set_off4, size_t slot4) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n4; e += gridDim.x * blockDim.x) {
        const float4 v = x[e];
#pragma unroll
        for (int d = 0; d < NCARD; ++d)
            if (d != g) peer_box[d][set_off4 + (size_t) g * slot4 + e] = v;
    }
    __threadfence_system();
    __syncthreads();
    __shared__ bool last;
    if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (last && threadIdx.x == 0) {
        __threadfence_system();
        *counter = 0u;
#pragma unroll
        for (int d = 0; d < NCARD; ++d)
            if (d != g) *(volatile unsigned*) (peer_flag[d] + g) = seq;
        __threadfence_system();
    }
}
static __global__ void k_pfa_sum(float* __restrict__ x, int C, const float4* __restrict__ box, const unsigned* __restrict__ flag, int g, unsigned seq, size_t set_off4,
                                 size_t slot4, unsigned* err) {
    if (threadIdx.x < NCARD && (int) threadIdx.x != g) {
        const long long t0 = clock64();
        while ((int) (*(volatile const unsigned*) (flag + threadIdx.x) - seq) < 0) {
#if FNX_HIP
            __builtin_amdgcn_s_sleep(1);
#else
            __nanosleep(64);
#endif
            if (clock64() - t0 > 4000000000LL) { atomicOr(err, 1u); break; }
        }
    }
    __syncthreads();
    __threadfence();
    const int n4 = C * N / 4;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n4; e += gridDim.x * blockDim.x) {
        const int row = (e * 4) / N;
        int k = 0;
        while (k + 1 < NCARD && row >= (k + 1) * C / NCARD) ++k;   // the part this row is in
        float4 a[NCARD];
#pragma unroll
        for (int c = 0; c < NCARD; ++c) {
            if (c == g) a[c] = reinterpret_cast<const float4*>(x)[e];
            else {
                const volatile float* src = reinterpret_cast<const volatile float*>(box + set_off4 + (size_t) c * slot4 + e);
                a[c] = make_float4(src[0], src[1], src[2], src[3]);
            }
        }
        float r[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int s = 0; s < NCARD; ++s) {
                const int c = (k + s) % NCARD;
                const float v = (j == 0 ? a[c].x : j == 1 ? a[c].y : j == 2 ? a[c].z : a[c].w);
                const float t = s == 0 ? v : acc + v;
                if (!(fabsf(t) <= RING_MAX)) atomicOr(err, 2u);
                acc = __half2float(__float2half(t));
            }
            r[j] = acc;
        }
        reinterpret_cast<float4*>(x)[e] = make_float4(r[0], r[1], r[2], r[3]);
    }
}
#endif
// FNX_PF_DMA_CHECK=1: the device copy a DMA made against the host buffer it read, compared by a kernel right after the copy; a block that finds a
// difference prints once (the DMA saw older data than a later load: the peer's stores were not visible to the copy engine yet)
static __global__ void k_pfr_cmp(const uint4* __restrict__ dev, const uint4* __restrict__ host, size_t n16, int card, int what, int rows0, unsigned* err) {
    unsigned bad = 0;
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n16; e += (size_t) gridDim.x * blockDim.x) {
        const uint4 a = dev[e];
        const unsigned* h = reinterpret_cast<const unsigned*>(host + e);   // uncached loads: what the memory holds now
#if FNX_HIP
        const unsigned b0 = __hip_atomic_load(h + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM), b1 = __hip_atomic_load(h + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM),
                       b2 = __hip_atomic_load(h + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM), b3 = __hip_atomic_load(h + 3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const unsigned b0 = __ldcv(h + 0), b1 = __ldcv(h + 1), b2 = __ldcv(h + 2), b3 = __ldcv(h + 3);   // NVIDIA: uncached loads (ld.global.cv)
#endif
        if (a.x != b0 || a.y != b1 || a.z != b2 || a.w != b3) ++bad;
    }
    if (bad) atomicOr(err, what ? 128u : 64u);   // "prefill: ring error 64" (receive) / 128 (gather)
    (void) card; (void) what; (void) rows0;
}
static __global__ void k_pfr_out(const __half2* __restrict__ ag, float2* __restrict__ x, int n2) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) x[e] = __half22float2(ag[e]);
}
// RCCL's fp16 sum back to x as f32, with the range check the host exchange's adds make (a sum past fp16's range, or NaN: error bit 2)
static __global__ void k_pfr_out_chk(const __half2* __restrict__ ag, float2* __restrict__ x, int n2, unsigned* err) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) {
        const float2 v = __half22float2(ag[e]);
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(err, 2u);
        x[e] = v;
    }
}

// one direction's sum of x (C rows of N) over the cards, on stream s; this card is at position g of the direction's
// ring (its next card: g + 1 there), by the steps of r.plan (pf_ring_plan.hpp, which describes the algorithm). Each
// copy into the next card is followed by a flag there; the step after waits on this card's flag (stream memory
// operations: no SM time, no host). Both files' ring shapes run it: Flash-Next's PfRing and the 27B's Pf, which holds
// the same buffers and takes its sequence number and copy-engine stream from itself rather than from the caller.
//
// own_out (FNX_PF_HCSPLIT): the sum's consumer works on this card's own part of the rows alone (the part it finishes, (g + 1) % n), so the
// gather half of the ring is skipped: no PASS, no gather flags, and OUT converts only the finished part into x. The part's values are the
// ones the full OUT would give.
#if FNX_HOSTRING && FNX_NCARD == 2 && !FNX_HIP && !FNX_27B
inline bool hr_small_enabled() {
    static const bool on = env_int("FNX_PF_HR_SMALL_1HOP", 0) != 0;
    return on;
}

// Each mapped gather set temporarily holds the other card's unrounded addend.
// The following stream flag has a system memory barrier (no NO_MEMORY_BARRIER).
static __global__ void k_hr_push(const float4* x, float4* dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[i] = x[i];
    __threadfence_system();
}
static __global__ void k_hr_local(float* x, const float* src, int n, int split, int g, unsigned* err) {
    __threadfence_system();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float remote = __ldcv(src + i), local = x[i];
        const bool first = g == int(i >= split);
        bool overflow;
        x[i] = hr_reduce(local, remote, first, overflow);
        if (overflow) atomicOr(err, 2u);
    }
}
#endif

template <typename Ring>
inline void pf_ring_run(const Ring& r, int dev, int g, float* x, int C, unsigned seq, unsigned* err, cudaStream_t s, bool own_out = false) {
    if (r.plan.empty() || r.plan.front().part != g) throw std::runtime_error("prefill: the ring's plan is not card " + std::to_string(g) + "'s");
    const int set = (int) (seq & 1u), fin_part = (g + 1) % NCARD;   // the part this card finishes (pf_ring_plan)
    __half* const own_ag = r.dma ? r.dag[set] : r.ag[set];             // where this card's gathered rows are (device with DMA, host without)
    auto r0 = [&](int k) { return k * C / NCARD; };
    auto rows = [&](int k) { return r0(k + 1) - r0(k); };
    CUstream cs = (CUstream) s;
    auto signal = [&](int step) {
        cud(cuStreamWriteValue32(cs, (CUdeviceptr) (r.nflags + set * PF_RING_STEPS + step), seq, 0), "ring flag");
    };
    auto wait = [&](int step) {
        cud(cuStreamWaitValue32(cs, (CUdeviceptr) (r.flags + set * PF_RING_STEPS + step), seq, CU_STREAM_WAIT_VALUE_GEQ), "ring wait");
    };
#if FNX_HOSTRING && FNX_NCARD == 2 && !FNX_HIP && !FNX_27B
    if (hr_small_enabled() && C > 0 && C <= 512 && !own_out && !r.dma_check) {
        const int n = C * N;
        k_hr_push<<<grid_for(n / 4), 256, 0, s>>>((const float4*) x, (float4*) r.nag[set], n / 4);
        signal(0);
        wait(0);
        k_hr_local<<<grid_for(n), 256, 0, s>>>(x, (const float*) r.ag[set], n, (C / 2) * N, g, err);
        return;
    }
#endif
#if !FNX_HOSTRING && FNX_NCARD == 2 && !FNX_HIP && !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75
    // One hop. Pack into the receiver's inbox. Round again only after
    // adding its local f32. Store the same half2 into both gather buffers.
    if (r.sm_direct && !r.dma_check) {
        const int send2 = rows(g) * N / 2, recv2 = rows(fin_part) * N / 2;
        if (send2)
            k_pfr_pack<<<grid_for(send2), 256, 0, s>>>((const float2*)(x + size_t(r0(g)) * N),
                                                      send2, (__half2*)r.nin[0][set], err);
        signal(0);
        wait(0);
        const size_t off = size_t(r0(fin_part)) * N;
        if (recv2) {
            const auto in = (const __half2*)r.in[0][set];
            const auto local = (const float2*)(x + off);
            if (own_out) {
                k_pfr_add<<<grid_for(recv2), 256, 0, s>>>(in, local, recv2, (__half2*)(r.ag[set] + off), err);
                k_pfr_out<<<grid_for(recv2), 256, 0, s>>>((const __half2*)(r.ag[set] + off), (float2*)(x + off), recv2);
            } else {
                PfGatherDst dst{{(__half2*)(r.ag[set] + off), (__half2*)(r.nag[set] + off)}, 0};
                k_pfr_add_gather<<<grid_for(recv2), 256, 0, s>>>(in, local, recv2, dst, err);
            }
        }
        if (!own_out) {
            signal(1);
            wait(1);
            k_pfr_out<<<grid_for(size_t(C) * N / 2), 256, 0, s>>>((const __half2*)r.ag[set], (float2*)x, C * N / 2);
        }
        return;
    }
#endif
    auto copy = [&](__half* dst, const __half* src, int nrows) {
        if (r.send_kernel) {   // FNX_PF_SEND=kernel: the sender's device -> host copy by a kernel (its stores are done when the kernel is)
            if (nrows > 0)
                k_pfr_copy<<<grid_for((size_t) nrows * N / 8), 256, 0, s>>>((const uint4*) src, (uint4*) dst, (size_t) nrows * N / 8);
            return;
        }
        ckc(cudaMemcpyAsync(dst, src, (size_t) nrows * N * sizeof(__half), cudaMemcpyDefault, s), "ring copy");   // device -> host buffer
    };
    // FNX_PF_DMA_BARRIER=1 (HIP): after a host -> device copy, an event recorded and waited on in the same stream, so no later kernel of the stream starts
    // before the copy engine is done (a copy engine's completion is not otherwise ordered against the compute queue's next kernel on every runtime)
    auto dma_fence = [&] {
        if (r.fence_ev) {
            ckc(cudaEventRecord(r.fence_ev, s), "dma fence");
            ckc(cudaStreamWaitEvent(s, r.fence_ev, 0), "dma fence");
        }
    };
    // a part can be empty (a chunk of fewer rows than cards: a read cut at a checkpoint): its kernels are skipped, its
    // copies move nothing, its flags still step
    auto add = [&](const __half* in, int part, __half* out) {
        if (rows(part) == 0) return;
        k_pfr_add<<<grid_for((size_t) rows(part) * N / 2), 256, 0, s>>>((const __half2*) in, (const float2*) (x + (size_t) r0(part) * N),
                                                                       rows(part) * N / 2, (__half2*) out, err);
    };
    for (const PfRingOp& o : r.plan) {
        if (own_out) {   // only the reduce-scatter half and this card's finished part
            if (o.k == PfRingOp::PASS || o.k == PfRingOp::SIGNALA || o.k == PfRingOp::WAITA) continue;
            if ((o.k == PfRingOp::SIGNAL || o.k == PfRingOp::WAIT) && o.step >= NCARD - 1) continue;
            if (o.k == PfRingOp::GADD) {   // the finishing add into this card's rows alone
                if (rows(o.part) > 0) {
                    if (r.dma) {
                        ckc(cudaMemcpyAsync(r.din[o.hop][set], r.in[o.hop][set], (size_t) rows(o.part) * N * sizeof(__half), cudaMemcpyDefault, s), "ring in");
                        dma_fence();
                    }
                    add(r.dma ? r.din[o.hop][set] : r.in[o.hop][set], o.part, own_ag + (size_t) r0(o.part) * N);
                }
                continue;
            }
            if (o.k == PfRingOp::OUT) {
                if (rows(fin_part) > 0)
                    k_pfr_out<<<grid_for((size_t) rows(fin_part) * N / 2), 256, 0, s>>>((const __half2*) (own_ag + (size_t) r0(fin_part) * N),
                                                                                     (float2*) (x + (size_t) r0(fin_part) * N), rows(fin_part) * N / 2);
                continue;
            }
        }
        switch (o.k) {
            case PfRingOp::PACK:
                if (rows(o.part) > 0)
                    k_pfr_pack<<<grid_for((size_t) rows(o.part) * N / 2), 256, 0, s>>>((const float2*) (x + (size_t) r0(o.part) * N),
                                                                                       rows(o.part) * N / 2, (__half2*) r.send, err);
                break;
            case PfRingOp::ADD:
                // the slot that arrived in host memory goes to device memory on the copy engine (asynchronous, beside the next chunk's
                // compute), and the add reads it there: a kernel reading host memory stalls its SMs at PCIe speed (FNX_PF_DMA=0: it reads the host slot)
                if (rows(o.part) > 0 && r.dma) {
                    ckc(cudaMemcpyAsync(r.din[o.hop][set], r.in[o.hop][set], (size_t) rows(o.part) * N * sizeof(__half), cudaMemcpyDefault, s),
                        "ring in");
                    dma_fence();
                    if (r.dma_check)
                        k_pfr_cmp<<<grid_for((size_t) rows(o.part) * N / 8), 256, 0, s>>>((const uint4*) r.din[o.hop][set], (const uint4*) r.in[o.hop][set],
                                                                                          (size_t) rows(o.part) * N / 8, g, 0, rows(o.part), err);
                }
                add(r.dma ? r.din[o.hop][set] : r.in[o.hop][set], o.part, o.fin ? own_ag + (size_t) r0(o.part) * N : r.send);
                break;
            case PfRingOp::SEND: copy(r.nin[o.hop][set], r.send, rows(o.part)); break;
            case PfRingOp::PASS:
                if (rows(o.part) > 0) {
                    const size_t off = (size_t) r0(o.part) * N;
                    // Device exchange buffers still use the copy engine when the local DMA shadows are disabled.
                    if (o.part == fin_part && (r.dma || !FNX_HOSTRING))
                        ckc(cudaMemcpyAsync(r.nag[set] + off, own_ag + off, (size_t) rows(o.part) * N * sizeof(__half), cudaMemcpyDefault, s),
                            "ring gather");
                    else   // a part that arrived (three or more cards), or no DMA: host -> host by a kernel (a host-to-host memcpy would block the thread)
                        k_pfr_copy<<<grid_for((size_t) rows(o.part) * N / 8), 256, 0, s>>>((const uint4*) (r.ag[set] + off), (uint4*) (r.nag[set] + off),
                                                                                       (size_t) rows(o.part) * N / 8);
                }
                break;
            case PfRingOp::GADD:
                if (rows(o.part) > 0) {
                    // the received slot to device memory by DMA (as ADD), the sum stored into this card's device rows and every other card's
                    // host rows (stores to host memory are posted, they do not stall the SMs as loads do)
                    if (r.dma) {
                        ckc(cudaMemcpyAsync(r.din[o.hop][set], r.in[o.hop][set], (size_t) rows(o.part) * N * sizeof(__half), cudaMemcpyDefault, s),
                            "ring in");
                        dma_fence();
                        if (r.dma_check)
                            k_pfr_cmp<<<grid_for((size_t) rows(o.part) * N / 8), 256, 0, s>>>((const uint4*) r.din[o.hop][set], (const uint4*) r.in[o.hop][set],
                                                                                              (size_t) rows(o.part) * N / 8, g, 0, rows(o.part), err);
                    }
                    PfGatherDst dst;
                    dst.sysfence = r.dma ? 1 : 0;
                    for (int d = 0; d < NCARD; ++d)
                        dst.p[d] = (__half2*) ((d == g ? own_ag : r.pag[d][set]) + (size_t) r0(o.part) * N);
                    k_pfr_add_gather<<<grid_for((size_t) rows(o.part) * N / 2), 256, 0, s>>>((const __half2*) (r.dma ? r.din[o.hop][set] : r.in[o.hop][set]),
                                                                                           (const float2*) (x + (size_t) r0(o.part) * N),
                                                                                           rows(o.part) * N / 2, dst, err);
                }
                break;
            case PfRingOp::SIGNALA:
                for (int d = 0; d < NCARD; ++d)
                    if (d != g)
                        cud(cuStreamWriteValue32(cs, (CUdeviceptr) (r.pflags[d] + set * PF_RING_STEPS + (NCARD - 1 + pf_gather_slot(NCARD, g, d))), seq, 0),
                            "gather flag");
                break;
            case PfRingOp::WAITA:
                for (int j = 0; j < NCARD - 1; ++j)
                    cud(cuStreamWaitValue32(cs, (CUdeviceptr) (r.flags + set * PF_RING_STEPS + NCARD - 1 + j), seq, CU_STREAM_WAIT_VALUE_GEQ), "gather wait");
                break;
            case PfRingOp::SIGNAL: signal(o.step); break;
            case PfRingOp::WAIT: wait(o.step); break;
            case PfRingOp::OUT:
                // the parts that arrived (everything but the one finished here) go to device memory by DMA, then one kernel reads it all
                if (r.dma)
                    for (int p = 0; p < NCARD; ++p)
                        if (p != fin_part && rows(p) > 0)
                        {
                            ckc(cudaMemcpyAsync(r.dag[set] + (size_t) r0(p) * N, r.ag[set] + (size_t) r0(p) * N, (size_t) rows(p) * N * sizeof(__half),
                                                cudaMemcpyDefault, s), "ring out");
                            dma_fence();
                            if (r.dma_check)
                                k_pfr_cmp<<<grid_for((size_t) rows(p) * N / 8), 256, 0, s>>>((const uint4*) (r.dag[set] + (size_t) r0(p) * N),
                                                                                             (const uint4*) (r.ag[set] + (size_t) r0(p) * N),
                                                                                             (size_t) rows(p) * N / 8, g, 1, rows(p), err);
                        }
                k_pfr_out<<<grid_for((size_t) C * N / 2), 256, 0, s>>>((const __half2*) own_ag, (float2*) x, C * N / 2);
                break;
            default: throw std::runtime_error("prefill: a ring step of unknown kind " + std::to_string((int) o.k));
        }
    }
}

}  // namespace fnx
#endif  // FNX_PF_POLICY_ONLY

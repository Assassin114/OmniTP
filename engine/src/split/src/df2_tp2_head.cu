#include "df2_tp2_head.cuh"

// The standalone HostRing target compiles the common DFlash2 kernel TU
// only. Give its mapped-memory specialization independent symbols.
#ifdef DF2_MAPPED_TRANSPORT
namespace fnx::df2::mapped {
#else
namespace fnx::df2 {
#endif
namespace {
__device__ void publish(unsigned *flag, unsigned tag) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(flag), "r"(tag)
               : "memory");
}
__device__ void wait(const unsigned *flag, unsigned tag) {
  const auto start = clock64();
  for (;;) {
    unsigned seen;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(seen)
                 : "l"(flag)
                 : "memory");
    if (seen == tag)
      return;
    if (clock64() - start > 1000000000ull)
      asm volatile("trap;");
  }
}
__global__ void push_kernel(const unsigned *src, unsigned *dst, int words,
                            HeadTag *local, HeadTag *peer) {
  for (int i = threadIdx.x; i < words; i += blockDim.x)
    dst[i] = src[i];
  __threadfence_system();
  __syncthreads();
  if (!threadIdx.x)
    publish(&peer->signal, ++local->ordinal);
}
__global__ void wait_kernel(HeadTag *tag) {
  wait(&tag->signal, ++tag->ordinal);
}
__global__ void send_kernel(const Candidates *src, Candidates *dst, int count,
                            HeadTag *local, HeadTag *peer) {
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    dst->val[i] = src->val[i];
    dst->tok[i] = src->tok[i];
  }
  __threadfence_system();
  __syncthreads();
  if (!threadIdx.x)
    publish(&peer->signal, local->ordinal);
}
__global__ void k_df2_tp2_merge_topk(float *val, int32_t *tok,
                                     const Candidates *peer,
                                     const HeadTag *tag) {
  // One thread per independent list. Work backwards to merge in-place without
  // clobbering left candidates.
  const int row = blockIdx.x * 16;
  wait(&tag->signal, tag->ordinal);
  int a = 0, b = 0;
  for (int k = 0; k < 16; ++k) {
    if (val[row + a] >= peer->val[row + b])
      ++a;
    else
      ++b;
  }
  for (int k = 15; k >= 0; --k) {
    // In the full df2_topk, equal values prefer the lower raw row, before
    // idx_map.
    if (b && (!a || peer->val[row + b - 1] <= val[row + a - 1])) {
      --b;
      val[row + k] = peer->val[row + b];
      tok[row + k] = peer->tok[row + b];
    } else {
      --a;
      val[row + k] = val[row + a];
      tok[row + k] = tok[row + a];
    }
  }
}
} // namespace
void push_x(const void *x, void *remote, size_t bytes, HeadTag *local,
            HeadTag *peer, cudaStream_t st) {
  push_kernel<<<1, 256, 0, st>>>((const unsigned *)x, (unsigned *)remote,
                                 int(bytes / 4), local, peer);
}
void wait_x(HeadTag *local, cudaStream_t st) {
  wait_kernel<<<1, 1, 0, st>>>(local);
}
void send_candidates(const Candidates *src, Candidates *dst, int rows,
                     HeadTag *local, HeadTag *peer, cudaStream_t st) {
  send_kernel<<<1, 128, 0, st>>>(src, dst, rows * 16, local, peer);
}
void merge_candidates(float *val, int32_t *tok, const Candidates *peer,
                      const HeadTag *local, int rows, cudaStream_t st) {
  k_df2_tp2_merge_topk<<<rows, 1, 0, st>>>(val, tok, peer, local);
}
} // namespace fnx::df2

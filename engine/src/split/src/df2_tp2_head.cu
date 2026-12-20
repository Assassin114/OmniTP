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
__global__ void send_top1_kernel(const Candidates *src, Candidates *dst, int rows,
                                 HeadTag *local, HeadTag *peer) {
  for (int r = threadIdx.x; r < rows; r += blockDim.x) {
    dst->val[r * 2 + 0] = src->val[r * 16 + 0];
    dst->val[r * 2 + 1] = src->val[r * 16 + 1];
    dst->tok[r] = src->tok[r * 16 + 0];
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
__global__ void k_df2_tp2_copy_topk(float *val, int32_t *tok,
                                    const Candidates *peer,
                                    const HeadTag *tag, int count) {
  if (!threadIdx.x)
    wait(&tag->signal, tag->ordinal);
  __syncthreads();
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    val[i] = peer->val[i];
    tok[i] = peer->tok[i];
  }
}
__global__ void k_df2_tp2_merge_top1(float *val, int32_t *tok,
                                     const Candidates *peer,
                                     const HeadTag *tag, int rows,
                                     bool remote_only) {
  if (!threadIdx.x)
    wait(&tag->signal, tag->ordinal);
  __syncthreads();
  const int r = threadIdx.x;
  if (r >= rows)
    return;
  const float m1 = peer->val[r * 2 + 0];
  const float se1 = peer->val[r * 2 + 1];
  const int32_t t1 = peer->tok[r];
  if (remote_only) {
    val[r * 16 + 0] = m1;
    val[r * 16 + 1] = se1;
    tok[r * 16 + 0] = t1;
    return;
  }
  const float m0 = val[r * 16 + 0];
  const float se0 = val[r * 16 + 1];
  const int32_t t0 = tok[r * 16 + 0];
  const float nm = fmaxf(m0, m1);
  float se = 0.0f;
  if (nm > -INFINITY) {
    const float sa = (m0 > -INFINITY) ? se0 * __expf(m0 - nm) : 0.0f;
    const float sb = (m1 > -INFINITY) ? se1 * __expf(m1 - nm) : 0.0f;
    se = sa + sb;
  }
  val[r * 16 + 0] = nm;
  val[r * 16 + 1] = se;
  // Local slice holds strictly lower raw row indices, so ties favor card 0 (m0 >= m1).
  tok[r * 16 + 0] = (m1 > m0) ? t1 : t0;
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
void copy_candidates(float *val, int32_t *tok, const Candidates *peer,
                     const HeadTag *local, int rows, cudaStream_t st) {
  k_df2_tp2_copy_topk<<<1, 128, 0, st>>>(val, tok, peer, local, rows * 16);
}
void send_top1_candidates(const Candidates *src, Candidates *dst, int rows,
                          HeadTag *local, HeadTag *peer, cudaStream_t st) {
  send_top1_kernel<<<1, 64, 0, st>>>(src, dst, rows, local, peer);
}
void merge_top1_candidates(float *val, int32_t *tok, const Candidates *peer,
                           const HeadTag *local, int rows, bool remote_only,
                           cudaStream_t st) {
  const int threads = rows <= 32 ? 32 : 64;
  k_df2_tp2_merge_top1<<<1, threads, 0, st>>>(val, tok, peer, local, rows,
                                              remote_only);
}
} // namespace fnx::df2

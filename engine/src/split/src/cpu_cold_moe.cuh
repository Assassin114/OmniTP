#pragma once
// Ordered after the router. Preserve resident job order and the original pair
// indices so ring_sum applies exactly the same router weights.
namespace fnx {
__global__ void k_cold_moe_route(ColdBuffers b, Job *gu, Job *dn, int *jobs,
                                 const int *slots, int layer, int t) {
  static_assert(MAXT <= cold_max_rows);
  int resident = 0, cold = 0, groups = 0;
  if (b.cpu_enabled && !*b.cpu_enabled)
    return;
  for (int j = 0; j < *jobs; ++j) {
    const int expert = gu[j].w;
    bool gpu = slots[expert] >= 0;
#if !FNX_Q4_35B && !FNX_27B
    if (b.cpu_enabled && !cold_policy::selected(*b.cpu_enabled, expert)) gpu = true;
#endif
    if (gpu) {
      if (j != resident) {
        gu[resident] = gu[j];
        dn[resident] = dn[j];
      }
      ++resident;
    } else {
      const Job &job = gu[j];
      cold_append(b.pairs, groups, cold, expert, job.n, job.y, job.out,
                  b.grouped);
    }
  }
  *jobs = resident;
  b.mail->jobs = groups;
  b.mail->ready = b.mail->consumed = 0;
  b.mail->rows = t;
  b.mail->layer = layer;
  b.mail->count = cold;
  if (!cold)
    return;
  unsigned seq = b.mail->request + 1u;
  __threadfence_system();
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(&b.mail->request),
               "r"(seq)
               : "memory");
}
__device__ __forceinline__ void cold_wait(unsigned *word, unsigned target) {
  unsigned observed;
  const auto start = clock64();
  do {
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(observed)
                 : "l"(word)
                 : "memory");
    if (clock64() - start > 4000000000ull)
      asm volatile("trap;");
  } while (observed != target);
}
__global__ void k_cold_moe_join(ColdBuffers b, float *part, int n) {
  if (b.cpu_enabled && !*b.cpu_enabled)
    return;
  const int count = b.mail->count, rows = b.mail->rows;
  if (count > rows) {
    // Only this CTA reuses the mapped stage, so its barrier covers every
    // reader before the CPU is told that it may overwrite the batch.
    if (blockIdx.x || blockIdx.y)
      return;
    for (int first = 0; first < count; first += rows) {
      int batch = min(rows, count - first);
      if (!threadIdx.x) {
        if (first + batch == count)
          cold_wait(&b.mail->done, b.mail->request);
        else
          cold_wait(&b.mail->ready, first + batch);
      }
      __syncthreads();
      for (int i = threadIdx.x; i < batch * n; i += blockDim.x)
        part[b.pairs[first + i / n].out * n + i % n] = b.part[i];
      __syncthreads();
      if (!threadIdx.x && first + batch < count)
        asm volatile(
            "st.release.sys.global.u32 [%0], %1;" ::"l"(&b.mail->consumed),
            "r"(first + batch)
            : "memory");
    }
  } else {
    int pair = blockIdx.y;
    if (pair >= count)
      return;
    if (!threadIdx.x)
      cold_wait(&b.mail->done, b.mail->request);
    __syncthreads();
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < n)
      part[b.pairs[pair].out * n + col] = b.part[pair * n + col];
  }
}
// Adaptive graphs may replay on either side of the residency threshold.
// Predicate the transfer on-device so a GPU-only layer never writes the
// mailbox.
__global__ void k_cold_input(ColdBuffers b, const ColdWire *src, int blocks) {
  if (!*b.cpu_enabled)
    return;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < blocks;
       i += gridDim.x * blockDim.x)
    b.x[i] = src[i];
  __threadfence_system();
}
void cold_moe_route(ColdBuffers b, Job *gu, Job *dn, int *jobs,
                    const int *slots, int layer, int *, const void *x, int t,
                    cudaStream_t st) {
  const int blocks = t * (N / 32);
  if (b.cpu_enabled) {
    k_cold_input<<<(blocks + 127) / 128, 128, 0, st>>>(
        b, static_cast<const ColdWire *>(x), blocks);
    ck_launch("cold_moe_input");
  } else {
    auto e = cudaMemcpyAsync(b.x, x, size_t(blocks) * sizeof(ColdWire),
                             cudaMemcpyDefault, st);
    if (e != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(e));
  }
  k_cold_moe_route<<<1, 1, 0, st>>>(b, gu, dn, jobs, slots, layer, t);
  ck_launch("cold_moe_route");
}
void cold_moe_join(ColdBuffers b, float *part, int pairs, cudaStream_t st) {
  k_cold_moe_join<<<dim3((N + 255) / 256, pairs), 256, 0, st>>>(b, part, N);
  ck_launch("cold_moe_join");
}
} // namespace fnx

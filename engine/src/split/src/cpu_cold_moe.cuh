#pragma once
// Ordered after the router. Preserve resident job order and the original pair
// indices so ring_sum applies exactly the same router weights.
namespace fnx {
__global__ void k_cold_moe_route(ColdBuffers b, Job *gu, Job *dn, int *jobs,
                                 const int *slots, int layer, int *list,
                                 int t) {
  int resident = 0, cold = 0;
  for (int j = 0; j < *jobs; ++j) {
    const int expert = gu[j].w;
    if (slots[expert] >= 0) {
      if (j != resident) {
        gu[resident] = gu[j];
        dn[resident] = dn[j];
      }
      ++resident;
    } else
      for (int i = 0; i < gu[j].n; ++i)
        b.pairs[cold++] = {expert, gu[j].y[i], gu[j].out[i]};
  }
  *jobs = resident;
  list[0] = 0;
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
void cold_moe_route(ColdBuffers b, Job *gu, Job *dn, int *jobs,
                    const int *slots, int layer, int *list, const void *x,
                    int t, cudaStream_t st) {
  auto e = cudaMemcpyAsync(b.x, x, size_t(t) * (N / 32) * sizeof(ColdQ8),
                           cudaMemcpyDefault, st);
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
  k_cold_moe_route<<<1, 1, 0, st>>>(b, gu, dn, jobs, slots, layer, list, t);
  ck_launch("cold_moe_route");
}
void cold_moe_join(ColdBuffers b, float *part, int pairs, cudaStream_t st) {
  k_cold_moe_join<<<dim3((N + 255) / 256, pairs), 256, 0, st>>>(b, part, N);
  ck_launch("cold_moe_join");
}
} // namespace fnx

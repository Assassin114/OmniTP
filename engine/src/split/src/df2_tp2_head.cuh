#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace fnx::df2 {
struct Candidates {
  float val[7 * 16];
  int32_t tok[7 * 16];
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
} // namespace fnx::df2

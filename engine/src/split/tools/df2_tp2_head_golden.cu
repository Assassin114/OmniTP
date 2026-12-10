#include "df2_bridge.hpp"
#include "df2_tp2_head.cuh"
#include "strata/kernels/dflash2.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

using namespace fnx::df2;
using strata::kernels::df2_topk;
#define CHECK(op)                                                              \
  do {                                                                         \
    auto status = (op);                                                        \
    if (status != cudaSuccess) {                                               \
      std::fprintf(stderr, "%s: %s\n", #op, cudaGetErrorString(status));       \
      return 1;                                                                \
    }                                                                          \
  } while (0)

int main() {
  constexpr int vocab = 67, rows = 7;
  constexpr size_t stride = 2560 / 32 * 34;
  const int half = int(head_slice(vocab, 0).count),
            sizes[] = {half, vocab - half};
  if (half != 33 || (vocab - half) * stride != vocab * stride - half * stride)
    return 1;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2)
    return 77;
  cudaStream_t stream[2];
  HeadTag *tag[2];
  Candidates *local[2], *full, *received;
  float *part[2], *all;
  int32_t *map[2], *full_map;
  uint32_t *scratch[2];
  unsigned *activation[2];
  std::vector<int32_t> ids(vocab);
  for (int i = 0; i < vocab; ++i)
    ids[i] = vocab - i; // raw-row tie order differs from token ID order
  for (int card = 0; card < 2; ++card) {
    CHECK(cudaSetDevice(card));
    int peer = 0;
    CHECK(cudaDeviceCanAccessPeer(&peer, card, 1 - card));
    if (!peer)
      return 77;
    CHECK(cudaDeviceEnablePeerAccess(1 - card, 0));
    CHECK(cudaStreamCreateWithFlags(&stream[card], cudaStreamNonBlocking));
    CHECK(cudaMalloc(&tag[card], sizeof(HeadTag)));
    CHECK(cudaMemset(tag[card], 0, sizeof(HeadTag)));
    CHECK(cudaMalloc(&local[card], sizeof(Candidates)));
    CHECK(cudaMalloc(&part[card], rows * sizes[card] * sizeof(float)));
    CHECK(cudaMalloc(&map[card], sizes[card] * sizeof(int32_t)));
    CHECK(cudaMemcpy(map[card], ids.data() + card * half, sizes[card] * 4,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&scratch[card], rows * strata::kernels::kDf2TopBlocks *
                                         16 * 2 * sizeof(uint32_t)));
    CHECK(cudaMalloc(&activation[card], sizeof(unsigned)));
  }
  CHECK(cudaSetDevice(0));
  CHECK(cudaMalloc(&received, sizeof(Candidates)));
  CHECK(cudaMalloc(&full, sizeof(Candidates)));
  CHECK(cudaMalloc(&all, rows * vocab * sizeof(float)));
  CHECK(cudaMalloc(&full_map, vocab * sizeof(int32_t)));
  CHECK(cudaMemcpy(full_map, ids.data(), vocab * 4, cudaMemcpyHostToDevice));
  unsigned epoch = 0;
  for (int t = 1; t <= rows; ++t) {
    cudaGraphExec_t exec[2];
    for (int c = 0; c < 2; ++c) {
      CHECK(cudaSetDevice(c));
      auto s = stream[c];
      CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
      if (c)
        wait_x(tag[1], s);
      else
        push_x(activation[0], activation[1], sizeof(unsigned), tag[0], tag[1],
               s);
      df2_topk(part[c], sizes[c], map[c], t, scratch[c], local[c]->val,
               local[c]->tok, s);
      if (c)
        send_candidates(local[1], received, t, tag[1], tag[0], s);
      else {
        merge_candidates(local[0]->val, local[0]->tok, received, tag[0], t, s);
        df2_topk(all, vocab, full_map, t, scratch[0], full->val, full->tok, s);
      }
      cudaGraph_t graph;
      CHECK(cudaStreamEndCapture(s, &graph));
      CHECK(cudaGraphInstantiate(&exec[c], graph, 0));
      CHECK(cudaGraphDestroy(graph));
    }
    for (int replay = 0; replay < 5; ++replay) {
      std::vector<float> values(t * vocab);
      for (int r = 0; r < t; ++r)
        for (int id = 0; id < vocab; ++id)
          if (replay == 0) values[r * vocab + id] = 1.f;
          else if (replay == 1) values[r * vocab + id] =
              (id == half || id + 1 == half) ? 1.f : (id % 2 ? -0.f : 0.f);
          else values[r * vocab + id] = float((id * 3 + r + replay) % 11);
      CHECK(cudaSetDevice(0));
      ++epoch;
      CHECK(cudaMemcpy(activation[0], &epoch, 4, cudaMemcpyHostToDevice));
      CHECK(cudaMemcpy(all, values.data(), values.size() * 4,
                       cudaMemcpyHostToDevice));
      for (int c = 0; c < 2; ++c) {
        CHECK(cudaSetDevice(c));
        CHECK(cudaMemcpy2D(part[c], sizes[c] * 4, values.data() + c * half,
                           vocab * 4, sizes[c] * 4, t, cudaMemcpyHostToDevice));
      }
      for (int c = 1; c >= 0; --c) {
        CHECK(cudaSetDevice(c));
        CHECK(cudaGraphLaunch(exec[c], stream[c]));
        (void)cudaStreamQuery(stream[c]);
      }
      CHECK(cudaStreamSynchronize(stream[0]));
      Candidates actual, expected;
      CHECK(cudaMemcpy(&actual, local[0], sizeof(actual),
                       cudaMemcpyDeviceToHost));
      CHECK(cudaMemcpy(&expected, full, sizeof(expected),
                       cudaMemcpyDeviceToHost));
      if (std::memcmp(actual.val, expected.val, t * 16 * sizeof(float)) ||
          std::memcmp(actual.tok, expected.tok, t * 16 * sizeof(int32_t)))
        return 1;
      for (int c = 0; c < 2; ++c) {
        CHECK(cudaSetDevice(c));
        HeadTag seen;
        CHECK(cudaMemcpy(&seen, tag[c], sizeof(seen), cudaMemcpyDeviceToHost));
        if (seen.ordinal != epoch || seen.signal != epoch)
          return 1;
      }
      unsigned arrived = 0;
      CHECK(cudaMemcpy(&arrived, activation[1], 4, cudaMemcpyDeviceToHost));
      if (arrived != epoch)
        return 1;
    }
    for (int c = 0; c < 2; ++c) {
      CHECK(cudaSetDevice(c));
      CHECK(cudaGraphExecDestroy(exec[c]));
    }
  }
  std::puts("df2_tp2_head_golden: ok");
  return 0;
}

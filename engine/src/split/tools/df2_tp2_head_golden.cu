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

// Exact integer-valued dot products exercise the Q8 planes, scale
// addressing and the Turing batch boundary without a model file.
int tiled_head() {
  constexpr int width = 2048, vocab = 64, max_cols = 28;
  constexpr int blocks = width / 32;
  unsigned char *raw, *packed;
  int8_t *codes;
  float *scales, *logits;
  CHECK(cudaMallocManaged(&raw, vocab * blocks * 34));
  CHECK(cudaMallocManaged(&packed, vocab * blocks * 34));
  CHECK(cudaMallocManaged(&codes, max_cols * width));
  CHECK(cudaMallocManaged(&scales, max_cols * blocks * sizeof(float)));
  CHECK(cudaMallocManaged(&logits, max_cols * vocab * sizeof(float)));
  for (int b = 0; b < vocab * blocks; ++b) {
    auto *p = raw + b * 34;
    p[0] = 0;
    p[1] = (b % 3) ? 0x3c : 0x40; // half 1 or 2
    for (int d = 0; d < 32; ++d)
      p[2 + d] = static_cast<unsigned char>((b * 7 + d) % 19 - 9);
  }
  for (int i = 0; i < max_cols * width; ++i)
    codes[i] = int8_t(i % 13 - 6);
  for (int i = 0; i < max_cols * blocks; ++i)
    scales[i] = float(1 + i % 5);
  strata::kernels::df2_q8_tile(raw, packed, packed + vocab * width, width, vocab * blocks, nullptr);
  const strata::kernels::Df2Mat mat{packed, logits, vocab, false};
  for (int cols : {1, 7, 8, 14, 21, 28}) {
    strata::kernels::df2_gemm_impl(&mat, 1, codes, scales, width, cols, nullptr, cols >= 8);
    CHECK(cudaDeviceSynchronize());
    for (int c = 0; c < cols; ++c) for (int r = 0; r < vocab; ++r) {
      int ref = 0;
      for (int d = 0; d < width; ++d) {
        const int b = r * blocks + d / 32;
        ref += int(int8_t(raw[b * 34 + 2 + d % 32])) * codes[c * width + d] *
               (b % 3 ? 1 : 2) * int(scales[c * blocks + d / 32]);
      }
      if (logits[c * vocab + r] != ref) {
        std::fprintf(stderr, "Split-Q8 mismatch T=%d col=%d row=%d\\n", cols, c, r);
        return 1;
      }
    }
  }
  CHECK(cudaFree(raw));
  CHECK(cudaFree(packed));
  CHECK(cudaFree(codes));
  CHECK(cudaFree(scales));
  CHECK(cudaFree(logits));
  return 0;
}

int main() {
  constexpr int vocab = 67, rows = 28;
  constexpr size_t stride = 2560 / 32 * 34;
  const int half = int(head_slice(vocab, 0).count),
            sizes[] = {half, vocab - half};
  const int pitch[] = {int(head_stride(kTiledQ8, sizes[0])), int(head_stride(kTiledQ8, sizes[1]))};
  if (half != 33 || (vocab - half) * stride != vocab * stride - half * stride)
    return 1;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
  if (tiled_head()) return 1;
  if (count < 2) return 77;
  struct Mailbox {
    HeadTag tag[2];
    Candidates received;
    unsigned activation[rows * 2048 * 9 / 8 / sizeof(unsigned)];
  };
  Mailbox *host{}, *alias[2]{};
  CHECK(cudaHostAlloc((void**)&host, sizeof(Mailbox), cudaHostAllocPortable | cudaHostAllocMapped));
  std::memset(host, 0, sizeof(*host));
  cudaStream_t stream[2];
  Candidates *local[2], *full;
  float *part[2], *all;
  int32_t *map[2], *full_map;
  uint32_t *scratch[2];
  unsigned *activation;
  std::vector<int32_t> ids(vocab);
  for (int i = 0; i < vocab; ++i)
    ids[i] = vocab - i; // raw-row tie order differs from token ID order
  for (int card = 0; card < 2; ++card) {
    CHECK(cudaSetDevice(card));
    CHECK(cudaHostGetDevicePointer((void**)&alias[card], host, 0));
    CHECK(cudaStreamCreateWithFlags(&stream[card], cudaStreamNonBlocking));
    CHECK(cudaMalloc(&local[card], sizeof(Candidates)));
    CHECK(cudaMalloc(&part[card], rows * pitch[card] * sizeof(float)));
    // Bytes 0x7e form a very large finite logit. Padding must not win.
    CHECK(cudaMemset(part[card], 0x7e, rows * pitch[card] * sizeof(float)));
    CHECK(cudaMalloc(&map[card], sizes[card] * sizeof(int32_t)));
    CHECK(cudaMemcpy(map[card], ids.data() + card * half, sizes[card] * 4,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&scratch[card], rows * strata::kernels::kDf2TopBlocks *
                                         16 * 2 * sizeof(uint32_t)));
  }
  CHECK(cudaSetDevice(0));
  CHECK(cudaMalloc(&activation, sizeof(host->activation)));
  CHECK(cudaMalloc(&full, sizeof(Candidates)));
  CHECK(cudaMalloc(&all, rows * vocab * sizeof(float)));
  CHECK(cudaMalloc(&full_map, vocab * sizeof(int32_t)));
  CHECK(cudaMemcpy(full_map, ids.data(), vocab * 4, cudaMemcpyHostToDevice));
  unsigned epoch = 0;
  for (int t : {1, 2, 3, 4, 5, 6, 7, 8, 14, 21, 28}) {
    const size_t bytes = size_t(t) * 2048 * 9 / 8;
    cudaGraphExec_t exec[2];
    for (int c = 0; c < 2; ++c) {
      CHECK(cudaSetDevice(c));
      auto s = stream[c];
      CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
      if (c)
        mapped::wait_x(&alias[c]->tag[1], s);
      else
        mapped::push_x(activation, alias[c]->activation, bytes, &alias[c]->tag[0],
                       &alias[c]->tag[1], s);
      strata::kernels::df2_topk_strided(part[c], sizes[c], pitch[c], map[c], t, scratch[c], local[c]->val,
               local[c]->tok, s);
      if (c)
        mapped::send_candidates(local[1], &alias[c]->received, t, &alias[c]->tag[1], &alias[c]->tag[0], s);
      else {
        mapped::merge_candidates(local[0]->val, local[0]->tok, &alias[c]->received, &alias[c]->tag[0], t, s);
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
      CHECK(cudaMemset(activation, int(epoch), bytes));
      CHECK(cudaMemcpy(all, values.data(), values.size() * 4,
                       cudaMemcpyHostToDevice));
      for (int c = 0; c < 2; ++c) {
        CHECK(cudaSetDevice(c));
        CHECK(cudaMemcpy2D(part[c], pitch[c] * 4, values.data() + c * half,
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
        CHECK(cudaStreamSynchronize(stream[c]));
        const HeadTag seen = host->tag[c];
        if (seen.ordinal != epoch || seen.signal != epoch)
          return 1;
      }
      for (size_t i = 0; i < bytes / sizeof(unsigned); ++i)
        if (host->activation[i] != epoch * 0x01010101u) return 1;
    }
    for (int c = 0; c < 2; ++c) {
      CHECK(cudaSetDevice(c));
      CHECK(cudaGraphExecDestroy(exec[c]));
    }
  }
  CHECK(cudaFreeHost(host));
  std::puts("df2_tp2_head_golden: ok");
  return 0;
}

#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace fnx {
// Wire layout is the GPU's q8_1. Integer sums belong only to the CPU copy.
struct ColdWire {
  uint16_t d, sum;
  int8_t q[32];
};
static_assert(sizeof(ColdWire) == 36);
struct ColdQ8 : ColdWire {
  int16_t qsum[2], qsum32; // two halves and the whole block
};
constexpr int cold_max_rows = 16;
struct ColdJob {
  int e, start, n;
};
// Two independent packed arrays in one mapped allocation. The first 'jobs'
// entries carry descriptors, the first 'count' entries carry row mappings.
struct ColdRoute {
  ColdJob job;
  int token, out;
};
#ifdef __CUDACC__
#define FNX_COLD_HD __host__ __device__
#else
#define FNX_COLD_HD
#endif
FNX_COLD_HD constexpr bool cold_below_threshold(int resident, int total) {
  return resident * 100 < 85 * total;
}
FNX_COLD_HD inline void cold_append(ColdRoute *routes, int &groups, int &count,
                                    int expert, int n, const int *tokens,
                                    const int *outputs, bool grouped) {
  if (grouped)
    routes[groups++].job = {expert, count, n};
  for (int i = 0; i < n; ++i) {
    if (!grouped)
      routes[groups++].job = {expert, count, 1};
    routes[count].token = tokens[i];
    routes[count++].out = outputs[i];
  }
}
#undef FNX_COLD_HD
struct ColdMail {
  alignas(64) unsigned request;
  alignas(64) unsigned done;
  unsigned ready, consumed;
  int count, layer, rows, jobs;
};
struct ColdBuffers {
  ColdMail *mail;
  ColdRoute *pairs;
  ColdWire *x;
  float *part; // at most one staging row per input token
  bool grouped = true, automatic = false;
  const int *cpu_enabled = nullptr; // optional graph-time decision on device
};
struct ColdLayer {
  const char *const *gu;
  const char *const *down;
  int gu_type, down_type;
  size_t gu_row, down_row;
};
enum class ColdMode { off, on, automatic };
ColdMode cold_mode(const char *value);
bool cold_type_supported(int type);
bool cold_avx2();
float cold_dot(int type, const char *row, const ColdQ8 *x, int cols,
               bool vectorize = true);
void cold_dot_batch(int type, const char *row, const ColdQ8 *const *x, int cols,
                    int n, float *out, bool vectorize);
ColdQ8 cold_quantize(const float *x);

struct PfColdRequest {
  int layer = 0;
  int rows = 0;  // unique input activation rows in x
  int jobs = 0;  // ColdJob descriptors in tasks[0..jobs-1].job
  int count = 0; // routed pairs in tasks[0..count-1]
  const ColdWire *x = nullptr;
  const ColdRoute *tasks = nullptr;
  float *out = nullptr; // [count][n] contiguous output rows
  std::function<void()> wait_input;
};

class CpuColdMoE {
public:
  CpuColdMoE(ColdBuffers buffers, std::vector<ColdLayer> layers, int n, int ff,
             int capacity, int workers, int card = 0);
  ~CpuColdMoE();
  void begin_window();
  void end_window();
  bool active() const { return running_.load(); }
  void dispatch_prefill(PfColdRequest req);
  void wait_prefill();
  int workers() const { return workers_; }

private:
  ColdBuffers b_;
  std::vector<ColdLayer> layers_;
  int n_, ff_, workers_, card_;
  bool affinity_, spin_, vectorize_;
  std::vector<ColdQ8> input_, hidden_;
  std::vector<float> output_;
  std::vector<std::thread> threads_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::atomic<bool> stop_{false}, running_{false}, polling_{false};
  std::atomic<int> waiting_{0};
  alignas(64) std::atomic<unsigned> epoch_{0};
  alignas(64) std::atomic<int> next_{0};
  alignas(64) std::atomic<int> arrived_{0};
  std::atomic<unsigned> phase_{0};
  PfColdRequest pf_req_{};
  std::exception_ptr pf_err_{};
  unsigned pf_seq_ = 0;
  std::mutex pf_mutex_;
  std::condition_variable pf_cv_;
  alignas(64) std::atomic<unsigned> pf_kick_{0};
  alignas(64) std::atomic<unsigned> pf_epoch_{0};
  alignas(64) std::atomic<unsigned> pf_done_{0};
  void wake();
  void barrier();
  void run(int worker);
  void compute(int worker, unsigned req);
  void compute_prefill(int worker, unsigned seq);
};
} // namespace fnx

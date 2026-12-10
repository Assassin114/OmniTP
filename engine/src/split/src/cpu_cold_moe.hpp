#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace fnx {
struct ColdQ8 {
  uint16_t d, sum;
  int8_t q[32];
};
static_assert(sizeof(ColdQ8) == 36);
struct ColdPair {
  int expert, token, out;
};
struct ColdMail {
  alignas(64) unsigned request;
  alignas(64) unsigned done;
  unsigned ready,
      consumed; // intermediate batches; done publishes the final batch
  int count, layer, rows;
};
struct ColdBuffers {
  ColdMail *mail;
  ColdPair *pairs;
  ColdQ8 *x;
  float *part; // at most one staging row per input token
};
struct ColdLayer {
  const char *const *gu;
  const char *const *down;
  int gu_type, down_type;
  size_t gu_row, down_row;
};
bool cold_type_supported(int type);
float cold_dot(int type, const char *row, const ColdQ8 *x, int cols,
               bool vectorize = true);
ColdQ8 cold_quantize(const float *x);

class CpuColdMoE {
public:
  CpuColdMoE(ColdBuffers buffers, std::vector<ColdLayer> layers, int n, int ff,
             int capacity, int workers);
  ~CpuColdMoE();
  void begin_window();
  void end_window();
  bool active() const { return running_.load(); }

private:
  ColdBuffers b_;
  std::vector<ColdLayer> layers_;
  int n_, ff_, workers_;
  std::vector<ColdQ8> hidden_;
  std::vector<std::thread> threads_;
  std::mutex mutex_;
  std::condition_variable cv_;
  bool stop_ = false;
  int sleeping_ = 0;
  std::atomic<bool> running_{false};
  std::atomic<int> next_{0}, arrived_{0};
  std::atomic<unsigned> phase_{0};
  void barrier();
  void run(int worker);
};
} // namespace fnx

// The DFlash2 drafter for the all-cards split engine. strata::core::Dflash2Drafter (src/core/dflash2.cpp) is compiled in the strata world
// (src/split/CMakeLists.txt, library strata_split_df2) and this header is all the fnx world sees of it: raw pointers, plain C++, no strata header.
//
// One drafter per lane. Each active card shares its pack and head among its lanes. The taps it
// reads (the mean of the 4 hyper-connection streams after layers 5, 15, 25, 35, 45) are made by tap() inside the engine's window graphs.
#pragma once

#include <cstdlib>
#include <cstdint>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace fnx {
namespace df2 {

constexpr int kRows = 8;      // block rows: the anchor + 7 masks; also the most context rows a draft() takes
constexpr int kDrafts = 7;
constexpr int kTaps = 5;      // tapped layers
constexpr int kRing = 2048;   // positions of taps the drafter looks back over

inline bool enabled(const char* name, bool fallback = true) {
    const char* v = std::getenv(name);
    return v && v[0] ? v[0] != '0' : fallback;
}

// SM75's batched INT8 reduction changes Flash-Next draft choices. Keep
// its single-lane reduction for both halves of the head and the draft body.
inline bool batch_tc(int hidden) { return hidden == 2048; }

struct Round { int lane, rows; int64_t pos; int anchor; };
constexpr int kBatch = 4;
constexpr int kTiledQ8 = -8; // internal marker, never passed to native_mmvq
inline size_t head_stride(int type, size_t rows) {
    return type == kTiledQ8 ? (rows + 15) / 16 * 16 : rows;
}

struct HeadSlice {
    size_t first, count;
    size_t offset(size_t row_bytes) const { return first * row_bytes; }
};
inline HeadSlice head_slice(size_t vocab, int card) {
    const size_t half = vocab / 2;
    return card ? HeadSlice{half, vocab-half} : HeadSlice{0,half};
}

class Bridge {
public:
    Bridge();
    ~Bridge();
    Bridge(const Bridge&) = delete;
    Bridge& operator=(const Bridge&) = delete;

    // pack: tools/dflash2_pack.py's file (Q8_0 or Q4_0 matrices); device: the card; lanes: drafters (one per engine lane);
    // vocab: the draft vocabulary's token ids, head_rows: those tokens' rows of output.weight (Q8_0 blocks, vocab.size() * row_bytes, host);
    // embed(tok, out): the token's embedding row (N floats), host side. Everything is allocated here, before the engine sizes its K/V pool
    bool load(const std::string& pack, int device, int lanes, const std::vector<int32_t>& vocab, const void* head_rows, size_t row_bytes,
              int head_type, std::function<void(int, float*)> embed, std::string& err, bool peer_pair =
#if FNX_NCARD == 2 && !FNX_HIP
              true
#else
              false
#endif
              );
    int n_embd() const;
    int lane_card(int lane) const;
    int device() const;
    int lanes() const;
    const std::vector<int>& tap_layers() const;   // {5, 15, 25, 35, 45}
    uint64_t vram_bytes(int device = -1) const;   // tracked allocations on this device, or the total

    // window taps: R (stride D = 4 N), bo (stride N) and inj (stride 4) of the card the drafter sits on, `rows` rows -> out rows (stride out_stride)
    // for tap slot `slot`. Enqueued on `stream`, so it can be captured into a graph
    static void tap(const float* R, const float* bo, const float* inj, int n_embd, int rows, int slot, float* out, int64_t out_stride, void* stream);

    static void tap_rows(const float* src, int n_embd, int rows, int slot, float* out, int64_t out_stride, void* stream);

    float* landing(int lane) const;   // [kRows][kTaps][n_embd] on the drafter's card: the rows a draft() reads (its graphs are captured on it)
    void* stream(int lane) const;
    // the committed rows' taps (device, [n][kTaps * n_embd]) for positions pos0 ... into lane's ring; waits
    bool context(int lane, const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    // one round: rows 0..n_new-1 of landing(lane) are the committed rows at pos0 ..., anchor the last committed token (at pos0 + n_new)
    void deferred(int lane, void* producer);
    bool run_batch(const std::vector<Round>& rounds, std::string& err);
    bool launch(int lane, int n_new, int64_t pos0, int anchor, std::string& err);
    bool finish(int lane, int32_t* drafts, float* probs, std::string& err);   // kDrafts of each
    void reset(int lane);                      // the lane's ring is empty (a new sequence)
    int64_t ring_hi(int lane) const;           // one past the highest position its ring holds in this epoch
    void set_max_drafts(int max_drafts);
    int max_drafts() const { return max_drafts_; }
    bool prepare(std::string& err);            // every lane's round graphs captured now
    double ms_gpu(int lane) const;
    long rounds(int lane) const;

private:
    int max_drafts_ = kDrafts;
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace df2
}  // namespace fnx

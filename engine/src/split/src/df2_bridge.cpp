// See df2_bridge.hpp. Compiled with the strata tree's headers (not the fnx ones).
#include "df2_bridge.hpp"

#include "strata/core/dflash2.hpp"
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "df2_tp2_head.cuh"
#include "strata/kernels/native_mmvq.hpp"

namespace fnx {
namespace df2 {

using strata::core::Dflash2Drafter;

namespace {
using namespace strata::kernels;
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
// Tile eight-row groups in bounded chunks. The codes and scales of
// the entire matrix occupy two contiguous, independently aligned planes.
void upload(uint8_t* dst, const void* src, int type, int width, size_t rows, size_t stride) {
    if (type != kTiledQ8) {
        check(cudaMemcpy(dst, src, rows * stride, cudaMemcpyHostToDevice));
        return;
    }
    const size_t padded = head_stride(type, rows);
    constexpr size_t chunk = 1024;
    void* tmp = nullptr;
    check(cudaMalloc(&tmp, chunk * stride));
    struct Scratch { void* p; ~Scratch() { cudaFree(p); } } guard{tmp};
    for (size_t i = 0; i < rows; i += chunk) {
        const size_t n = std::min(rows - i, chunk);
        check(cudaMemcpy(tmp, static_cast<const uint8_t*>(src) + i * stride, n * stride, cudaMemcpyHostToDevice));
        const size_t count = head_stride(type, n);
        if (count != n) check(cudaMemset(static_cast<uint8_t*>(tmp) + n * stride, 0, (count - n) * stride));
        df2_q8_tile(tmp, dst + i * width, dst + padded * width + i * width / 16, width, count * width / 32, nullptr);
    }
    check(cudaStreamSynchronize(nullptr));
}

#if !defined(STRATA_USE_HIP)
#if FNX_DF2_PEER
namespace transport = ::fnx::df2;
#else
namespace transport = ::fnx::df2::mapped;
#endif
class ParallelHead final : public Dflash2Drafter::PeerHead {
    int primary, width, type, vocab_size;
    std::vector<void*> owned[2];
    HeadTag* tag[2]{};
    Candidates* picks[2]{};
    void *weights{}, *x{}, *il{};
    int32_t* vocab{};
    uint32_t* scratch{};
    float* logits{};
    uint64_t allocated[2]{};
    static constexpr int max_cols = kBatch * kDrafts;
    cudaGraphExec_t exec[max_cols + 1]{};
#if !FNX_DF2_PEER
    struct alignas(64) Mailbox {
        alignas(64) HeadTag request, response;
        alignas(64) Candidates reply;
    };
    Mailbox *host{}, *alias[2]{};
#endif
    size_t payload(int rows) const {
        return size_t(rows) * (type == kTiledQ8 ? size_t(width) * 9 / 8 : native_q8_1_bytes(width, 1));
    }
    cudaStream_t worker{};
    template<class T> void alloc(int side, T*& p, size_t count) {
        check(cudaMalloc((void**)&p, count * sizeof(T)));
        owned[side].push_back(p);
        allocated[side] += count * sizeof(T);
    }
    void* bytes(size_t size) {
        uint8_t* p;
        alloc(1, p, size);
        return p;
    }
public:
    ParallelHead(int device, int n, int t, int v) : primary(device), width(n), type(t), vocab_size(v) {}
    void init(const void* rows, size_t row_bytes, const int32_t* ids) {
#if !FNX_DF2_PEER
        const size_t size = sizeof(Mailbox) + payload(max_cols);
        check(cudaHostAlloc((void**)&host, size, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(host, 0, size);
#endif
        for (int c = 0; c < 2; ++c) {
            check(cudaSetDevice(primary + c));
#if FNX_DF2_PEER
            alloc(c, tag[c], 1);
            check(cudaMemset(tag[c], 0, sizeof(HeadTag)));
            alloc(c, picks[c], 1);
#else
            check(cudaHostGetDevicePointer((void**)&alias[c], host, 0));
            if (c) alloc(c, picks[1], 1);
#endif
        }
        check(cudaStreamCreateWithFlags(&worker, cudaStreamNonBlocking));
        weights = bytes(head_stride(type, vocab_size) * row_bytes);
        alloc(1, vocab, vocab_size);
        upload(static_cast<uint8_t*>(weights), rows, type, width, vocab_size, row_bytes);
        check(cudaMemcpy(vocab, ids, size_t(vocab_size)*4, cudaMemcpyHostToDevice));
        x = bytes(payload(max_cols) + 4096);
        il = bytes(native_q8_1_il_bytes(width, kRows) + 4096);
        alloc(1, logits, size_t(max_cols) * head_stride(type, vocab_size));
        alloc(1, scratch, max_cols * kDf2TopBlocks * kDf2TopK * 2);
        check(cudaSetDevice(primary));
    }
    uint64_t bytes_on(int side) const { return allocated[side]; }
    ~ParallelHead() override {
        cudaSetDevice(primary + 1);
        if (worker) cudaStreamSynchronize(worker);
        for (auto g : exec) if (g) cudaGraphExecDestroy(g);
        if (worker) cudaStreamDestroy(worker);
        for (int c = 1; c >= 0; --c) {
            cudaSetDevice(primary + c);
            for (auto p : owned[c]) cudaFree(p);
        }
#if !FNX_DF2_PEER
        if (host) cudaFreeHost(host);
#endif
    }
    void push(const void* src, int rows, cudaStream_t st) override {
#if FNX_DF2_PEER
        transport::push_x(src, x, payload(rows), tag[0], tag[1], st);
#else
        transport::push_x(src, alias[0] + 1, payload(rows), &alias[0]->response, &alias[0]->request, st);
#endif
    }
    void merge(float* val, int32_t* tok, int rows, cudaStream_t st) override {
#if FNX_DF2_PEER
        transport::merge_candidates(val, tok, picks[0], tag[0], rows, st);
#else
        transport::merge_candidates(val, tok, &alias[0]->reply, &alias[0]->response, rows, st);
#endif
    }
    bool launch(int rows, std::string& err) override {
        if (rows < 1 || rows > max_cols) {
            err = "dflash2: parallel head row count out of range";
            return false;
        }
        try {
            check(cudaSetDevice(primary + 1));
            if (!exec[rows]) {
                check(cudaStreamBeginCapture(worker, cudaStreamCaptureModeThreadLocal));
                cudaGraph_t graph{};
                try {
#if FNX_DF2_PEER
                    transport::wait_x(tag[1], worker);
#else
                    transport::wait_x(&alias[1]->request, worker);
                    check(cudaMemcpyAsync(x, host + 1, payload(rows), cudaMemcpyHostToDevice, worker));
#endif
                    const char* setting = std::getenv("STRATA_DF2_HEAD_IL");
                    if (type == kTiledQ8) {
                        const Df2Mat mat{weights, logits, int(head_stride(type, vocab_size)), false};
                        const auto* scales = reinterpret_cast<const float*>(static_cast<const uint8_t*>(x) + size_t(rows) * width);
                        df2_gemm_impl(&mat, 1, x, scales, width, rows, worker, rows >= 8 && batch_tc(width));
                    } else if (rows <= kRows && !(setting && setting[0]=='0') && native_mmvq_il_supported(type, rows, vocab_size)) {
                        native_q8_1_interleave(x, il, width, rows, worker);
                        native_mmvq_il(type, weights, x, il, logits, width, vocab_size, rows, worker);
                    } else native_mmvq(type, weights, x, logits, width, vocab_size, rows, worker);
                    df2_topk_strided(logits, vocab_size, int(head_stride(type, vocab_size)), vocab, rows,
                                     scratch, picks[1]->val, picks[1]->tok, worker);
#if FNX_DF2_PEER
                    transport::send_candidates(picks[1], picks[0], rows, tag[1], tag[0], worker);
#else
                    transport::send_candidates(picks[1], &alias[1]->reply, rows, &alias[1]->request, &alias[1]->response, worker);
#endif
                } catch (...) {
                    cudaStreamEndCapture(worker, &graph);
                    if (graph) cudaGraphDestroy(graph);
                    throw;
                }
                check(cudaStreamEndCapture(worker, &graph));
                auto status = cudaGraphInstantiate(&exec[rows], graph, 0);
                cudaGraphDestroy(graph);
                check(status);
            }
            check(cudaGraphLaunch(exec[rows], worker));
            (void)cudaStreamQuery(worker);
            check(cudaSetDevice(primary));
            return true;
        } catch (const std::exception& ex) {
            cudaSetDevice(primary);
            err = ex.what();
            return false;
        }
    }
};
#endif
}
struct Bridge::Impl {
    strata::core::SplitBatch batch;
    std::vector<cudaEvent_t> deferred;
    cudaEvent_t previous{};
    bool pinned = enabled("FNX_DF2_PINNED_ANCHOR", false);
#if !defined(STRATA_USE_HIP)
    std::unique_ptr<ParallelHead> peer;
#endif
    std::unique_ptr<Bridge> groups[2];
    int device = -1;
    std::vector<std::unique_ptr<Dflash2Drafter>> d;
    std::vector<float*> stage;              // per lane: the block's embeddings [kRows][N] on the card (row 0 the anchor, the rest the mask token)
    std::vector<float*> anchor; // per lane, host: the anchor's embedding row
    std::vector<float> mask;                // the mask token's embedding row
    std::function<void(int, float*)> embed;
    uint8_t* head = nullptr;
    uint64_t extra = 0;
    std::vector<int> taps;
    Dflash2Drafter& drafter(int lane) const {
        if (groups[0]) return groups[lane % 2]->p_->drafter(lane / 2);
        return *d.at((size_t)lane);
    }
    int lane_of(cudaStream_t cs) const {
        for (size_t i = 0; i < d.size(); ++i)
            if (d[i]->stream() == cs) return (int) i;
        return -1;
    }
};

Bridge::Bridge() : p_(new Impl) {}

Bridge::~Bridge() {
    if (!p_) return;
    if (p_->device >= 0) cudaSetDevice(p_->device);
    for (auto& graph : p_->batch.graphs) if (graph.exec) cudaGraphExecDestroy(graph.exec);
    for (auto e : p_->deferred) if (e) cudaEventDestroy(e);
    if (p_->previous) cudaEventDestroy(p_->previous);
    for (auto& dr : p_->d) dr.reset();   // (their streams and buffers first)
    for (float* a : p_->anchor) {
        if (p_->pinned) cudaFreeHost(a);
        else delete[] a;
    }
    for (float* s : p_->stage) if (s) cudaFree(s);
    if (p_->head) cudaFree(p_->head);
}

bool Bridge::load(const std::string& pack, int device, int lanes, const std::vector<int32_t>& vocab, const void* head_rows, size_t row_bytes, int head_type,
                  std::function<void(int, float*)> embed, std::string& err, bool peer_pair) {
    Impl& I = *p_;
    I.device = device;
    const char* dual = std::getenv("FNX_DF2_DUAL_GPU");
    if (peer_pair && lanes >= 2 && dual && dual[0] && dual[0] != '0') {
        for (int card = 0; card < 2; ++card) {
            I.groups[card] = std::make_unique<Bridge>();
            if (!I.groups[card]->load(pack, device + card, (lanes + 1 - card) / 2, vocab,
                                     head_rows, row_bytes, head_type, embed, err, false)) return false;
        }
        max_drafts_ = I.groups[0]->max_drafts();
        cudaSetDevice(device);
        return true;
    }
    I.embed = std::move(embed);
    // the ring log (host copies of the activation rows for a rebuild) is the main engine's way of resuming a conversation; the split starts a lane's ring over instead
#ifdef _WIN32
    if (!std::getenv("STRATA_DF2_RING_LOG")) _putenv_s("STRATA_DF2_RING_LOG", "0");
#else
    ::setenv("STRATA_DF2_RING_LOG", "0", 0);
#endif
    if (cudaSetDevice(device) != cudaSuccess) { err = "dflash2: cannot select the card"; return false; }
    if (lanes < 1 || vocab.empty()) { err = "dflash2: empty lane or vocabulary"; return false; }
    const auto active = [](const char* key) { const char* v = std::getenv(key); return v && *v == '1'; };
    if (enabled("FNX_DF2_BATCH_DRAFT", false) && !active("STRATA_DF2_PROFILE") && !enabled("STRATA_DF2_RING_LOG"))
        I.batch.capacity = std::min(lanes, kBatch);
    strata::core::BatchScope scope(I.batch);
    I.d.emplace_back(new Dflash2Drafter);
    Dflash2Drafter& parent = *I.d[0];
    if (!parent.load(pack, device, err)) return false;
    // The embedding callback writes one target-model row into a drafter-sized staging row.
    if (head_type == 8 && row_bytes != size_t(parent.n_embd() / 32) * 34) {
        err = "dflash2: draft and target hidden widths differ";
        return false;
    }
    for (int i = 1; i < lanes; ++i) {
        I.d.emplace_back(new Dflash2Drafter);
        if (!I.d.back()->clone_alloc(parent, err)) return false;
    }
    size_t local_rows = vocab.size();
    // Single-lane Qwen4 and Flash-Next. The kernel also checks the device and compiled image.
    const bool tc = enabled("FNX_DF2_SM75_TC_ATTN", lanes == 1 && (parent.n_embd() == 2048 || parent.n_embd() == 2560) &&
                                                    !(dual && *dual && *dual != '0'));
    for (auto& dr : I.d) dr->set_sm75_attention(tc);
    if (head_type == 8 && enabled("FNX_DF2_TILED_HEAD"))
        head_type = kTiledQ8;
#if !defined(STRATA_USE_HIP)
    const char* setting = std::getenv("FNX_DF2_TP2_HEAD");
    // The native dense INT8 dispatch changes at 1024 output rows. Keep that
    // dispatch identical to the unsplit head when binding a small custom pack.
    const bool same_dispatch = local_rows < 1024 || local_rows >= 2048;
    const bool force = setting && setting[0] == '1';
    if (peer_pair && local_rows >= 32 && (same_dispatch || force || head_type == kTiledQ8) && enabled("FNX_DF2_TP2_HEAD")) {
        const auto remote = head_slice(vocab.size(), 1);
        local_rows = remote.first;
        I.peer = std::make_unique<ParallelHead>(device, parent.n_embd(), head_type, int(remote.count));
        try {
            I.peer->init(static_cast<const uint8_t*>(head_rows) + remote.offset(row_bytes),
                         row_bytes, vocab.data() + local_rows);
        } catch (const std::exception& ex) { err = ex.what(); return false; }
        I.extra += I.peer->bytes_on(0) + I.peer->bytes_on(1);
        const size_t moved = vocab.size() - local_rows;
        const size_t saved = moved * (row_bytes + sizeof(int32_t) + kDrafts * sizeof(float)) - I.peer->bytes_on(0);
        std::fprintf(stderr, "dflash2: TP2 head: %zu/%zu rows, card 0 saves %.2f MiB, card 1 uses %.2f MiB\n",
                     local_rows, moved, saved / 1048576., I.peer->bytes_on(1) / 1048576.);
        for (auto& dr : I.d) dr->set_peer_head(I.peer.get());
        if (cudaEventCreateWithFlags(&I.previous, cudaEventDisableTiming) != cudaSuccess) {
            err = "dflash2: TP2 serialization event";
            return false;
        }
    }
#endif
    const size_t bytes = head_stride(head_type, local_rows) * row_bytes;
    if (cudaMalloc((void**) &I.head, bytes) != cudaSuccess) { err = "dflash2: the draft head's rows do not fit"; return false; }
    try { upload(I.head, head_rows, head_type, parent.n_embd(), local_rows, row_bytes); }
    catch (const std::exception& ex) { err = ex.what(); return false; }
    I.extra += bytes;
    const int N = parent.n_embd();
    I.mask.assign((size_t) N, 0.f);
    I.embed(parent.mask_token(), I.mask.data());
    Impl* ip = &I;
    auto fn = [ip](const int32_t*, int n, float* out, cudaStream_t cs) {
        const int lane = ip->lane_of(cs);
        const int L = lane < 0 ? 0 : lane;
        cudaMemcpyAsync(out, ip->stage[(size_t) L], (size_t) n * (size_t) (ip->mask.size()) * 4, cudaMemcpyDeviceToDevice, cs);
    };
    for (int i = 0; i < lanes; ++i) {
        float* s = nullptr;
        if (cudaMalloc((void**) &s, (size_t) kRows * (size_t) N * 4) != cudaSuccess) { err = "dflash2: the embedding staging does not fit"; return false; }
        I.extra += (size_t) kRows * (size_t) N * 4;
        std::vector<float> rows((size_t) kRows * (size_t) N);
        for (int r = 0; r < kRows; ++r) std::memcpy(rows.data() + (size_t) r * N, I.mask.data(), (size_t) N * 4);
        cudaMemcpy(s, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice);
        I.stage.push_back(s);
        float* anchor = nullptr;
        if (!I.pinned) anchor = new float[N];
        else if (cudaHostAlloc((void**)&anchor, size_t(N) * sizeof(float), cudaHostAllocPortable) != cudaSuccess) {
            err = "dflash2: pinned anchor";
            return false;
        }
        I.anchor.push_back(anchor);
        I.deferred.push_back(nullptr);
        if (cudaEventCreateWithFlags(&I.deferred.back(), cudaEventDisableTiming) != cudaSuccess) {
            err = "dflash2: deferred event";
            return false;
        }
    }
    if (!parent.bind_raw(fn, I.head, head_type, (int64_t) local_rows, std::vector<int32_t>(vocab.begin(), vocab.begin() + local_rows), err)) return false;
    for (int i = 1; i < lanes; ++i)
        if (!I.d[(size_t) i]->clone_bind(parent, err)) return false;
    set_max_drafts(0);
    I.taps = parent.tap_layers();
    return true;
}

int Bridge::n_embd() const { return p_->groups[0] ? p_->groups[0]->n_embd() : p_->d[0]->n_embd(); }
int Bridge::device() const { return p_->device; }
int Bridge::lane_card(int lane) const { return p_->groups[0] ? lane % 2 : 0; }
int Bridge::lanes() const {
    return p_->groups[0] ? p_->groups[0]->lanes() + p_->groups[1]->lanes() : (int)p_->d.size();
}
const std::vector<int>& Bridge::tap_layers() const { return p_->groups[0] ? p_->groups[0]->tap_layers() : p_->taps; }

uint64_t Bridge::vram_bytes(int device) const {
    if (p_->groups[0]) return p_->groups[0]->vram_bytes(device) + p_->groups[1]->vram_bytes(device);
    uint64_t total = p_->extra;
    for (const auto& d : p_->d) total += d->vram_bytes();
    if (device < 0) return total;
    uint64_t remote = 0;
#if !defined(STRATA_USE_HIP)
    if (p_->peer) remote = p_->peer->bytes_on(1);
#endif
    if (device == p_->device) return total - remote;
    return device == p_->device + 1 ? remote : 0;
}

void Bridge::tap(const float* R, const float* bo, const float* inj, int n_embd, int rows, int slot, float* out, int64_t out_stride, void* stream) {
    strata::kernels::df2_tap_gr(R, 4 * n_embd, bo, n_embd, inj, 4, out + (size_t) slot * n_embd, out_stride, rows, n_embd, 4, stream);
}

void Bridge::tap_rows(const float* src, int n_embd, int rows, int slot, float* out, int64_t out_stride, void* stream) {
    strata::kernels::df2_tap_rows(src, out + (size_t) slot * n_embd, out_stride, n_embd, 1, rows, stream);
}

float* Bridge::landing(int lane) const { return p_->drafter(lane).landing(); }
void* Bridge::stream(int lane) const { return p_->drafter(lane).stream(); }

bool Bridge::context(int lane, const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    return p_->drafter(lane).context(taps_dev, n, pos0, err);
}

void Bridge::deferred(int lane, void* producer) {
    if (p_->groups[0]) return p_->groups[lane % 2]->deferred(lane / 2, producer);
    auto e = p_->deferred.at(lane);
    check(cudaEventRecord(e, static_cast<cudaStream_t>(producer)));
    check(cudaStreamWaitEvent(p_->d.at(lane)->stream(), e, 0));
}

bool Bridge::launch(int lane, int n_new, int64_t pos0, int anchor, std::string& err) {
    return run_batch({Round{lane, n_new, pos0, anchor}}, err);
}

bool Bridge::run_batch(const std::vector<Round>& rounds, std::string& err) {
    Impl& I = *p_;
    if (rounds.empty()) return true;
    if (I.groups[0]) {
        std::vector<Round> groups[2];
        for (const auto& r : rounds) groups[r.lane % 2].push_back({r.lane / 2, r.rows, r.pos, r.anchor});
        return I.groups[0]->run_batch(groups[0], err) && I.groups[1]->run_batch(groups[1], err);
    }
    try {
        check(cudaSetDevice(I.device));
        for (const auto& r : rounds) {
            if (r.rows < 1 || r.rows > kRows) throw std::runtime_error("dflash2: bad round size");
            auto* a = I.anchor.at(r.lane);
            I.embed(r.anchor, a);
            check(cudaMemcpyAsync(I.stage[r.lane], a, I.mask.size() * sizeof(float), cudaMemcpyHostToDevice, I.d[r.lane]->stream()));
        }
        for (size_t first = 0; first < rounds.size();) {
            const int count = int(std::min<size_t>(rounds.size() - first, I.batch.capacity));
            static const bool trace = [] {
                const char* v = std::getenv("FNX_DF2_TRACE");
                return v && v[0] == '1';
            }();
            if (trace) std::fprintf(stderr, "df2: draft batch %d of %zu lanes\n", count, rounds.size());
            const auto& r = rounds[first];
            auto& d = *I.d[count > 1 ? 0 : r.lane];
            if (I.previous) check(cudaStreamWaitEvent(d.stream(), I.previous, 0));
            if (count > 1) {
                I.batch.count = count;
                for (int i = 0; i < count; ++i) {
                    const auto& q = rounds[first + i];
                    I.batch.slots[i] = {I.d[q.lane].get(), q.rows, q.pos, q.anchor, I.stage[q.lane]};
                }
                strata::core::BatchScope scope(I.batch);
                if (!d.draft_launch(d.landing(), r.rows, r.pos, r.anchor, err)) return false;
            } else if (!d.draft_launch(d.landing(), r.rows, r.pos, r.anchor, err)) return false;
            if (I.previous) check(cudaEventRecord(I.previous, d.stream()));
            first += count;
        }
        return true;
    } catch (const std::exception& ex) { err = ex.what(); return false; }
}

bool Bridge::finish(int lane, int32_t* drafts, float* probs, std::string& err) { return p_->drafter(lane).draft_finish(drafts, probs, err); }
void Bridge::reset(int lane) { p_->drafter(lane).reset(); }
int64_t Bridge::ring_hi(int lane) const { return p_->drafter(lane).ring_hi(); }
void Bridge::set_max_drafts(int max_drafts) {
    if (max_drafts <= 0) {
        const char* v = std::getenv("FNX_DF2_MAX_DRAFTS");
        max_drafts = v && *v >= '1' && *v <= '7' && !v[1] ? *v - '0' : kDrafts;
    }
    max_drafts_ = std::min(max_drafts, kDrafts);
    for (auto& g : p_->groups) if (g) g->set_max_drafts(max_drafts_);
    for (auto& d : p_->d) d->set_max_drafts(max_drafts_);
}
double Bridge::ms_gpu(int lane) const { return p_->drafter(lane).ms_gpu; }
long Bridge::rounds(int lane) const { return p_->drafter(lane).rounds; }

bool Bridge::prepare(std::string& err) {
    for (auto& g : p_->groups) if (g && !g->prepare(err)) return false;
    for (auto& d : p_->d)
        if (!d->prepare(d->landing(), err)) return false;
    return true;
}

}  // namespace df2
}  // namespace fnx

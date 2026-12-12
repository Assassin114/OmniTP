// See df2_bridge.hpp. Compiled with the strata tree's headers (not the fnx ones).
#include "df2_bridge.hpp"

#include "strata/core/dflash2.hpp"
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#if FNX_DF2_PEER
#include "df2_tp2_head.cuh"
#include "strata/kernels/native_mmvq.hpp"
#endif

namespace fnx {
namespace df2 {

using strata::core::Dflash2Drafter;

#if FNX_DF2_PEER
namespace {
using namespace strata::kernels;
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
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
    cudaGraphExec_t exec[kRows]{};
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
        for (int c = 0; c < 2; ++c) {
            check(cudaSetDevice(primary + c));
            alloc(c, tag[c], 1);
            check(cudaMemset(tag[c], 0, sizeof(HeadTag)));
            alloc(c, picks[c], 1);
        }
        check(cudaStreamCreateWithFlags(&worker, cudaStreamNonBlocking));
        weights = bytes(size_t(vocab_size) * row_bytes);
        alloc(1, vocab, vocab_size);
        check(cudaMemcpy(weights, rows, size_t(vocab_size)*row_bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(vocab, ids, size_t(vocab_size)*4, cudaMemcpyHostToDevice));
        x = bytes(native_q8_1_bytes(width, kRows) + 4096);
        il = bytes(native_q8_1_il_bytes(width, kRows) + 4096);
        alloc(1, logits, size_t(kDrafts) * vocab_size);
        alloc(1, scratch, kDrafts * kDf2TopBlocks * kDf2TopK * 2);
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
    }
    void push(const void* src, int rows, cudaStream_t st) override {
        push_x(src, x, native_q8_1_bytes(width, rows), tag[0], tag[1], st);
    }
    void merge(float* val, int32_t* tok, int rows, cudaStream_t st) override {
        merge_candidates(val, tok, picks[0], tag[0], rows, st);
    }
    bool launch(int rows, std::string& err) override {
        try {
            check(cudaSetDevice(primary + 1));
            if (!exec[rows]) {
                check(cudaStreamBeginCapture(worker, cudaStreamCaptureModeThreadLocal));
                cudaGraph_t graph{};
                try {
                    wait_x(tag[1], worker);
                    const char* setting = std::getenv("STRATA_DF2_HEAD_IL");
                    if (!(setting && setting[0]=='0') && native_mmvq_il_supported(type, rows, vocab_size)) {
                        native_q8_1_interleave(x, il, width, rows, worker);
                        native_mmvq_il(type, weights, x, il, logits, width, vocab_size, rows, worker);
                    } else native_mmvq(type, weights, x, logits, width, vocab_size, rows, worker);
                    df2_topk(logits, vocab_size, vocab, rows, scratch, picks[1]->val, picks[1]->tok, worker);
                    send_candidates(picks[1], picks[0], rows, tag[1], tag[0], worker);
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
}
#endif
struct Bridge::Impl {
#if FNX_DF2_PEER
    std::unique_ptr<ParallelHead> peer;
#endif
    std::unique_ptr<Bridge> groups[2];
    int device = -1;
    std::vector<std::unique_ptr<Dflash2Drafter>> d;
    std::vector<float*> stage;              // per lane: the block's embeddings [kRows][N] on the card (row 0 the anchor, the rest the mask token)
    std::vector<std::vector<float>> anchor; // per lane, host: the anchor's embedding row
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
    for (auto& dr : p_->d) dr.reset();   // (their streams and buffers first)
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
#if FNX_DF2_PEER
    const char* setting = std::getenv("FNX_DF2_TP2_HEAD");
    // The native dense INT8 dispatch changes at 1024 output rows. Keep that
    // dispatch identical to the unsplit head when binding a small custom pack.
    const bool same_dispatch = local_rows < 1024 || local_rows >= 2048;
    if (peer_pair && lanes == 1 && local_rows >= 2 && same_dispatch && !(setting && setting[0] == '0')) {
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
        parent.set_peer_head(I.peer.get());
    }
#endif
    const size_t bytes = local_rows * row_bytes;
    if (cudaMalloc((void**) &I.head, bytes) != cudaSuccess) { err = "dflash2: the draft head's rows do not fit"; return false; }
    if (cudaMemcpy(I.head, head_rows, bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: the draft head's upload"; return false; }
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
        I.anchor.emplace_back((size_t) N, 0.f);
    }
    if (!parent.bind_raw(fn, I.head, head_type, (int64_t) local_rows, std::vector<int32_t>(vocab.begin(), vocab.begin() + local_rows), err)) return false;
    for (int i = 1; i < lanes; ++i)
        if (!I.d[(size_t) i]->clone_bind(parent, err)) return false;
    for (auto& dr : I.d) dr->set_max_drafts(kDrafts);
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
#if FNX_DF2_PEER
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

bool Bridge::launch(int lane, int n_new, int64_t pos0, int anchor, std::string& err) {
    Impl& I = *p_;
    if (I.groups[0]) return I.groups[lane % 2]->launch(lane / 2, n_new, pos0, anchor, err);
    if (cudaSetDevice(I.device) != cudaSuccess) { err = "dflash2: cannot select the lane's card"; return false; }
    std::vector<float>& a = I.anchor[(size_t) lane];
    I.embed(anchor, a.data());
    // row 0 of the lane's block staging (the rest stays the mask row); ordered before the graph on the drafter's own stream
    if (cudaMemcpyAsync(I.stage[(size_t) lane], a.data(), a.size() * 4, cudaMemcpyHostToDevice, I.d[(size_t) lane]->stream()) != cudaSuccess) {
        err = "dflash2: the anchor's embedding upload";
        return false;
    }
    Dflash2Drafter& d = *I.d[(size_t) lane];
    return d.draft_launch(d.landing(), n_new, pos0, anchor, err);
}

bool Bridge::finish(int lane, int32_t* drafts, float* probs, std::string& err) { return p_->drafter(lane).draft_finish(drafts, probs, err); }
void Bridge::reset(int lane) { p_->drafter(lane).reset(); }
int64_t Bridge::ring_hi(int lane) const { return p_->drafter(lane).ring_hi(); }
void Bridge::set_max_drafts(int n) { for (auto& g : p_->groups) if (g) g->set_max_drafts(n); for (auto& d : p_->d) d->set_max_drafts(n); }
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

#include "kernels.hpp"
#include <cuda_runtime.h>
#include <array>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace fnx;
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

struct Output {
    float *r, *mixed, *inj, *td, *scratch;
    int8_t* tq;
    void* q8;
};
struct Card {
    int id;
    cudaStream_t stream{};
    HcPeer peer{};
    Q8S down{}, up{}, sliced_down{}, sliced_up{};
    float *norm, *bo, *prev;
    uint16_t* wi;
    unsigned* err;
    Output ref{}, shard{};
    std::vector<void*> allocations;
    template<class V> V* alloc(size_t n) {
        V* ptr;
        check(cudaMalloc(&ptr, n*sizeof(V)));
        allocations.push_back(ptr);
        check(cudaMemset(ptr, 0, n*sizeof(V)));
        return ptr;
    }
    template<class V> V* upload(const std::vector<V>& v) {
        auto* ptr = alloc<V>(v.size());
        check(cudaMemcpy(ptr, v.data(), v.size()*sizeof(V), cudaMemcpyHostToDevice));
        return ptr;
    }
    Q8S weights(int streams, int rows, int cols, bool sliced, int seed) {
        std::mt19937 rng(seed);
        std::vector<int8_t> q;
        std::vector<uint16_t> d;
        for (int c=0; c<streams; ++c) for (int r=0; r<rows; ++r) {
            const bool keep = !sliced || r/(rows/2)==id;
            for (int b=0; b<cols/32; ++b) {
                uint16_t scale = 0x2100 + rng()%512;
                if (keep) d.push_back(scale);
                for (int i=0; i<32; ++i) {
                    int8_t v = int(rng()%129)-64;
                    if (keep) q.push_back(v);
                }
            }
        }
        return {upload(q), upload(d)};
    }
    float* floats(int n, unsigned seed, float bias=0) {
        std::mt19937 rng(seed);
        std::vector<float> v(n);
        for (auto& x : v) x = bias + (int(rng()%2048)-1024)/2048.f;
        return upload(v);
    }
    Output output() {
        Output o{floats(MAXT*D, 71), alloc<float>(MAXT*N), alloc<float>(MAXT*HC),
                 alloc<float>(MAXT*N/32), alloc<float>(hc_scratch_floats(MAXT)), alloc<int8_t>(MAXT*N),
                 alloc<unsigned char>(MAXT*q8_1_bytes(N))};
        q8_twin(o.q8, MAXT*q8_1_bytes(N), o.tq, o.td);
        return o;
    }
    void init(int card) {
        id = card;
        check(cudaSetDevice(id));
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        down = weights(1,LR,D,false,13);
        sliced_down = weights(1,LR,D,true,13);
        up = weights(HC,N,LR,false,19);
        sliced_up = weights(HC,N,LR,true,19);
        norm = floats(D,21,1); bo = floats(MAXT*N,31); prev = floats(MAXT*HC,41);
        std::vector<uint16_t> w(HC*D);
        std::mt19937 rng(17);
        for (auto& v : w) v = 0x3b80 + (rng() & 0x807f);
        wi = upload(w);
        ref = output(); shard = output();
        hc_prepare(ref.scratch);
        err = alloc<unsigned>(1);
        peer.card = id; peer.tag = alloc<unsigned>(1); peer.bar = alloc<unsigned>(1);
        for (int i=0; i<2; ++i) {
            peer.local_lo[i] = alloc<char>(hc_tp2_mailbox_bytes(MAXT));
            peer.local_flag_lo[i] = alloc<unsigned>(1);
            peer.local_flag_up[i] = alloc<unsigned>(1);
        }
    }
    void connect(Card& dst) {
        peer.peer_mixed = dst.shard.mixed; peer.peer_q8 = dst.shard.q8;
        hc_peer_twin(peer);
        for (int i=0; i<2; ++i) {
            peer.peer_lo[i] = dst.peer.local_lo[i];
            peer.peer_flag_lo[i] = dst.peer.local_flag_lo[i];
            peer.peer_flag_up[i] = dst.peer.local_flag_up[i];
        }
    }
    void launch(bool tp, int T, int call, int mask) {
        Output& o = tp ? shard : ref;
        auto* b = mask&1 ? bo : nullptr;
        auto* w = mask&2 ? wi : nullptr;
        auto* q = mask&4 ? o.q8 : nullptr;
        if (tp) hc_read_tp2(peer, call, o.r, b, prev, norm, peer.wide_min_t ? down : sliced_down, peer.wide_min_t ? up : sliced_up, w, 1e-5f,
                            o.mixed, o.inj, o.scratch, err, T, stream, q);
        else hc_read(o.r, b, prev, norm, down, up, w, 1e-5f, o.mixed, o.inj, o.scratch, err, T, stream, q);
    }
    void compare(int T) {
        check(cudaStreamSynchronize(stream));
        auto same = [&](const char* field, const void* a, const void* b, size_t bytes) {
            std::vector<char> x(bytes), y(bytes);
            check(cudaMemcpy(x.data(),a,bytes,cudaMemcpyDeviceToHost));
            check(cudaMemcpy(y.data(),b,bytes,cudaMemcpyDeviceToHost));
            if (std::memcmp(x.data(),y.data(),bytes)) throw std::runtime_error(std::string(field)+" differs on card "+std::to_string(id));
        };
        unsigned error;
        check(cudaMemcpy(&error,err,sizeof(error),cudaMemcpyDeviceToHost));
        if (error) throw std::runtime_error("HC barrier timeout");
        same("R",ref.r,shard.r,T*D*4);
        same("mixed",ref.mixed,shard.mixed,T*N*4);
        same("inject",ref.inj,shard.inj,T*HC*4);
        same("q8",ref.q8,shard.q8,T*q8_1_bytes(N));
        same("tq",ref.tq,shard.tq,T*N);
        same("td",ref.td,shard.td,T*N/32*4);
    }
    ~Card() {
        if (allocations.empty()) return;
        cudaSetDevice(id);
        q8_untwin(ref.q8); q8_untwin(shard.q8);
        cudaStreamDestroy(stream);
        for (auto* p : allocations) cudaFree(p);
    }
};
void run(bool bench) {
    std::array<Card,2> cards{};
    auto each = [&](auto f) {
        for (int c=0;c<2;++c) { check(cudaSetDevice(c)); f(cards[c], c); }
    };
    each([&](Card& c,int i) { check(cudaDeviceEnablePeerAccess(1-i,0)); c.init(i); });
    each([&](Card& c,int i) { c.connect(cards[1-i]); });
    unsigned seq = 0;
    auto advance = [&] {
        ++seq;
        each([&](Card& c,int) { check(cudaMemcpy(c.peer.tag,&seq,sizeof(seq),cudaMemcpyHostToDevice)); });
    };
    // Compare the same full tag sequence for both geometries; time the real model length.
    const int calls = bench ? 2*NL+1 : 97;
    for (const auto& window : {std::pair{1,false}, {2,false}, {4,false}, {8,false}, {16,false}, {12,true}, {16,true}}) {
        const auto [t, replicated] = window;
        if (replicated && bench) continue;
        each([&](Card& c,int) {
            c.peer.wide_min_t = replicated ? 12 : 0;
            if (hc_tp2_window(c.peer, -1, t) || !hc_tp2_window(c.peer, 0, t) ||
                hc_tp2_window(c.peer, 0, 11) == replicated)
                throw std::runtime_error("incorrect HC dispatch");
        });
        if (bench && t==2) continue;
        if (bench) {
            for (bool tp : {false,true}) {
                advance();
                for (int j=0;j<8;++j) each([&](Card& c,int) { c.launch(tp,t,j,7); });
                each([&](Card& c,int) { check(cudaStreamSynchronize(c.stream)); });
                advance();
                cudaEvent_t start[2]{}, end[2]{};
                each([&](Card& c,int i) {
                    check(cudaEventCreate(&start[i]));
                    check(cudaEventCreate(&end[i]));
                    check(cudaEventRecord(start[i], c.stream));
                });
                for (int j=0;j<calls;++j) each([&](Card& c,int) { c.launch(tp,t,j,7); });
                each([&](Card& c,int i) { check(cudaEventRecord(end[i], c.stream)); });
                float slower = 0;
                each([&](Card& c,int i) {
                    check(cudaEventSynchronize(end[i]));
                    float ms;
                    check(cudaEventElapsedTime(&ms, start[i], end[i]));
                    slower = std::max(slower, ms);
                    check(cudaEventDestroy(start[i]));
                    check(cudaEventDestroy(end[i]));
                    unsigned error;
                    check(cudaMemcpy(&error,c.err,sizeof(error),cudaMemcpyDeviceToHost));
                    if (error) throw std::runtime_error("HC timeout during timing");
                });
                std::printf("N=%d LR=%d T=%d mode=%s us/call=%.3f\n",N,LR,t,tp?"tp2":"replicated",slower*1000/calls);
            }
            continue;
        }
        advance();
        for (int j=0;j<calls;++j) {
            each([&](Card& c,int) { c.launch(false,t,j,j%8); c.launch(true,t,j,j%8); });
            each([&](Card& c,int) { c.compare(t); });
        }
        cudaGraphExec_t exec[2]{};
        each([&](Card& c,int i) {
            cudaGraph_t graph{};
            check(cudaStreamBeginCapture(c.stream,cudaStreamCaptureModeThreadLocal));
            for (int j=0;j<calls;++j) { c.launch(false,t,j,j%8); c.launch(true,t,j,j%8); }
            check(cudaStreamEndCapture(c.stream,&graph));
            check(cudaGraphInstantiate(&exec[i],graph,0));
            check(cudaGraphDestroy(graph));
        });
        for (int replay=0; replay<3; ++replay) {
            advance();
            each([&](Card& c,int i) { check(cudaGraphLaunch(exec[i],c.stream)); });
            each([&](Card& c,int) { c.compare(t); });
        }
        each([&](Card&,int i) { check(cudaGraphExecDestroy(exec[i])); });
        std::printf("N=%d LR=%d T=%d calls=0..%d graph_replays=3 memcmp=0\n", N, LR, t, calls-1);
    }
}
}
int main(int argc,char** argv) {
#if FNX_HOSTRING
    std::puts("HostRing build: TP2 HC disabled"); return 77;
#else
    try { run(argc==2 && std::string(argv[1])=="--bench"); return 0; }
    catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
#endif
}

#include "engine.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <thread>

namespace fnx {
#include "topk.cuh"
}

namespace {
using namespace fnx;
constexpr int slice = 512;
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void budget_test() {
    PinnedBudget b;
    require(b.reserve(7, 12) && !b.reserve(6, 12) && b.reserve(5, 12), "budget limit");
    b.release(7);
    require(b.reserve(7, 12) && !b.reserve(SIZE_MAX, 12), "budget rollback");
    b.release(12);
    require(!b.reserve(1, 0) && b.used.load() == 0, "disabled budget");
    std::vector<std::thread> workers;
    std::atomic<unsigned> reserved{0};
    for (int i = 0; i < 16; ++i) workers.emplace_back([&] {
        if (b.reserve(3, 17)) ++reserved;
    });
    for (auto& worker : workers) worker.join();
    require(reserved == 5 && b.used == 15, "concurrent budget");
    b.release(reserved * 3);
    require(b.used == 0, "concurrent cleanup");
}

struct Card {
    int dev;
    cudaStream_t st{};
    cudaGraphExec_t exec{};
    std::vector<void*> owned;
    float *logits, *v, *par;
    int *ids, *tok, *cnt, *n, *ctl;
    unsigned* err;
    template<class V> V* alloc(size_t count) {
        V* ptr;
        check(cudaMalloc(&ptr, count * sizeof(V)));
        owned.push_back(ptr);
        return ptr;
    }
    template<class V> V* upload(const std::vector<V>& data) {
        auto ptr = alloc<V>(data.size());
        check(cudaMemcpy(ptr, data.data(), data.size() * sizeof(V), cudaMemcpyHostToDevice));
        return ptr;
    }
    Card(int device, int T) : dev(device) {
        check(cudaSetDevice(dev));
        check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        logits = alloc<float>(T * slice);
        v = alloc<float>(T * TOPK_N);
        ids = alloc<int>(T * TOPK_N);
        ctl = alloc<int>(2);
        err = alloc<unsigned>(1);
        std::vector<int> tokens, counts;
        std::vector<float> params;
        for (int t = 0; t < T; ++t) {
            tokens.insert(tokens.end(), {t, slice + t});
            counts.insert(counts.end(), {2, 3});
            params.insert(params.end(), {2.f, .25f, .5f});
        }
        tok = upload(tokens);
        cnt = upload(counts);
        n = upload(std::vector<int>(T, 2));
        par = upload(params);
    }
    ~Card() {
        cudaSetDevice(dev);
        if (exec) cudaGraphExecDestroy(exec);
        cudaStreamDestroy(st);
        for (auto p : owned) cudaFree(p);
    }
};

void run(int T) {
    Card a(0, T), b(1, T);
    check(cudaSetDevice(0));
    auto pv = a.alloc<float>(T * TOPK_N), ov = a.alloc<float>(T * TOPK_N);
    auto pi = a.alloc<int>(T * TOPK_N), oi = a.alloc<int>(T * TOPK_N);
    auto pe = a.alloc<unsigned>(1), oe = a.alloc<unsigned>(1), flag = a.alloc<unsigned>(1);
    check(cudaMemset(flag, 0, 4));
    for (Card* c : {&a, &b}) {
        check(cudaSetDevice(c->dev));
        check(cudaStreamBeginCapture(c->st, cudaStreamCaptureModeRelaxed));
        check(cudaMemsetAsync(c->err, 0, 4, c->st));
        k_topk_rows<<<T, TOPK_THREADS, 0, c->st>>>(c->logits, slice, c->dev * slice, c->tok, c->cnt,
            c->n, 2, c->par, c->v, c->ids, c->err);
        if (c->dev) k_topk_publish<<<1, 128, 0, c->st>>>(T * TOPK_N, c->v, c->ids, c->err, pv, pi, pe, flag, c->ctl);
        else {
            check(cudaMemsetAsync(oe, 0, 4, c->st));
            k_topk_merge_nvlink<<<T, 1, 0, c->st>>>(c->v, c->ids, c->err, pv, pi, pe, flag, c->ctl, ov, oi, oe);
        }
        cudaGraph_t graph;
        check(cudaStreamEndCapture(c->st, &graph));
        check(cudaGraphInstantiate(&c->exec, graph, 0));
        check(cudaGraphDestroy(graph));
    }
    for (int tag = 1; tag <= 6; ++tag) {
        std::vector<std::vector<std::pair<float,int>>> ref(T);
        for (Card* c : {&a, &b}) {
            check(cudaSetDevice(c->dev));
            std::vector<float> input(T * slice);
            for (int t = 0; t < T; ++t) for (int j = 0; j < slice; ++j) {
                const int id = c->dev * slice + j;
                float val = tag == 1 ? 1.f : (float)((j * 7 + t + tag + c->dev) % 29 - 14);
                if (tag == 3) val = -16.f;
                if (tag == 4) val = (j & 1) ? 0.f : -0.f;
                if (j == t) val = tag == 3 ? -1.f : 40.f;
                if (j == 10 && c->dev && tag >= 5)
                    val = tag == 5 ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
                input[t * slice + j] = val;
                if (j == t) val = (val <= 0 ? val * 2 : val / 2) - (2 + c->dev) * .25f - .5f;
                ref[t].emplace_back(val, id);
            }
            check(cudaMemcpy(c->logits, input.data(), input.size() * 4, cudaMemcpyHostToDevice));
            check(cudaMemcpy(c->ctl + 1, &tag, 4, cudaMemcpyHostToDevice));
        }
        for (Card* c : {&a, &b}) {
            check(cudaSetDevice(c->dev));
            check(cudaGraphLaunch(c->exec, c->st));
        }
        for (Card* c : {&b, &a}) {
            check(cudaSetDevice(c->dev));
            check(cudaStreamSynchronize(c->st));
        }
        unsigned result;
        check(cudaMemcpy(&result, oe, 4, cudaMemcpyDeviceToHost));
        require(result == (tag >= 5 ? 16u : 0u), "peer error or stale tag");
        if (tag >= 5) continue;
        std::vector<float> values(T * TOPK_N);
        std::vector<int> ids(T * TOPK_N);
        check(cudaMemcpy(values.data(), ov, values.size() * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(ids.data(), oi, ids.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            std::sort(ref[t].begin(), ref[t].end(), [](auto x, auto y) {
                return x.first > y.first || (x.first == y.first && x.second < y.second);
            });
            for (int k = 0; k < TOPK_N; ++k)
                require(ref[t][k] == std::make_pair(values[t * TOPK_N + k], ids[t * TOPK_N + k]), "top-64 mismatch");
        }
    }
}
}

int main() try {
    budget_test();
    int n = 0, peer = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return 77;
    check(cudaDeviceCanAccessPeer(&peer, 1, 0));
    if (!peer) return 77;
    check(cudaSetDevice(1));
    check(cudaDeviceEnablePeerAccess(0, 0));
    for (int T : {1, 4, 8, 16}) run(T);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}

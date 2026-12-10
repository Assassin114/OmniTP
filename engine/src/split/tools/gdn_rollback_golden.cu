#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels.hpp"

namespace {
using namespace fnx;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template <class T> struct Device {
    T* ptr = nullptr;
    size_t n;
    explicit Device(size_t count) : n(count) {
        check(cudaMalloc(&ptr, n * sizeof(T)));
        check(cudaMemset(ptr, 0, n * sizeof(T)));
    }
    ~Device() { cudaFree(ptr); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    void write(const T* src) { check(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice)); }
};

void exact(const void* a, const void* b, size_t bytes, const char* what) {
    std::vector<char> x(bytes), y(bytes);
    check(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost));
    if (std::memcmp(x.data(), y.data(), bytes)) throw std::runtime_error(what);
}

void fill(Device<float>& buf, unsigned salt) {
    std::vector<float> v(buf.n);
    for (size_t i = 0; i < buf.n; ++i) {
        unsigned h = ((unsigned) i ^ salt) * 0x45d9f3bu;
        h = ((h >> 16) ^ h) * 0x45d9f3bu;
        v[i] = (int((h >> 16) & 255) - 128) / 512.f;
    }
    buf.write(v.data());
}

constexpr int nk = 1, nv = 1, ch = (2 * nk + nv) * HS, T = 4;
constexpr int sf = nv * HS * HS, hf = 3 * ch, layers = 2;
constexpr size_t sb = sf * sizeof(float), hb = hf * sizeof(float);
constexpr int lanes = 2, rows = lanes * T;

struct State {
    Device<float> state{lanes * layers * sf}, saved{(MAXT - 1) * layers * sf};
    Device<float> history{lanes * layers * 2 * hf}, hsnap{rows * layers * hf};
    Device<float*> refs{lanes}, snap_refs{MAXT - 1}, seg_states{lanes}, seg_history{lanes};
    Device<int> ctl{2 * lanes}, row0{lanes};
    Device<const int*> seg_ctl{lanes};
    Device<char> q8{rows * q8_1_bytes(nv * HS)};
    Device<float> scratch{gdn_scratch_floats(nv)};
    Device<CopyJob> jobs{lanes * 2 * layers};
    std::array<float*, lanes> active{};
    std::array<float*, MAXT - 1> snapshots{};
    bool exchange;

    explicit State(bool exchange) : exchange(exchange) {
        for (int i = 0; i < lanes; ++i) active[i] = state.ptr + i * layers * sf;
        for (int i = 0; i < MAXT - 1; ++i) snapshots[i] = saved.ptr + i * layers * sf;
        refs.write(active.data());
        snap_refs.write(snapshots.data());
        const int offsets[lanes] = {0, T};
        const int* controls[lanes] = {ctl.ptr, ctl.ptr + 2};
        row0.write(offsets);
        seg_ctl.write(controls);
    }

    void set_layer(int layer) {
        const size_t off = layer * sf;
        const size_t h = layer * lanes * 2 * hf;
        float* pointers[lanes] = {exchange ? reinterpret_cast<float*>(refs.ptr) : active[0] + off,
                                  exchange ? reinterpret_cast<float*>(refs.ptr + 1) : active[1] + off};
        float* histories[lanes] = {history.ptr + h, history.ptr + h + 2 * hf};
        seg_states.write(pointers);
        seg_history.write(histories);
    }

    void rollback(int nl, int parity, const std::array<int, lanes>& keep) {
        for (int i = 0; i < nl; ++i) {
            const int at = i * T + keep[i] - 1;
            std::array<CopyJob, 2 * layers> work{};
            int n = 0;
            if (exchange) work[n++] = {refs.ptr + i, snap_refs.ptr + at, 0};
            for (int l = 0; l < layers; ++l) {
                if (!exchange) work[n++] = {active[i] + l * sf, saved.ptr + (l * (MAXT - 1) + at) * sf, sb};
                work[n++] = {history.ptr + (l * lanes * 2 + i * 2 + (parity ^ 1)) * hf,
                             hsnap.ptr + (l * rows + at) * hf, hb};
            }
            check(cudaMemcpy(jobs.ptr, work.data(), n * sizeof(CopyJob), cudaMemcpyHostToDevice));
            copy_many(jobs.ptr, n, nullptr);
            check(cudaDeviceSynchronize());
            if (exchange) std::swap(active[i], snapshots[at]);
        }
    }
};

void run(bool segmented, cudaStream_t st) {
    Device<float> x{rows * (ch + nv * HS)}, ab{rows * 2 * nv}, conv{ch * 4}, dt{nv}, decay{nv}, norm{HS};
    Device<int> vmap{nv};
    fill(x, 23);
    fill(ab, 29);
    fill(conv, 31);
    fill(dt, 37);
    fill(norm, 41);
    const float decay_value = -0.125f;
    decay.write(&decay_value);
    const int map = 1 << 8;
    vmap.write(&map);

    State legacy(false), rotation(true);
    auto launch = [&](State& state, int l) {
        const auto off = (size_t) l * sf;
        float* saved = state.exchange ? nullptr : state.saved.ptr + (size_t) l * (MAXT - 1) * sf;
        float* hs = state.hsnap.ptr + (size_t) l * rows * hf;
        float* const* table = state.exchange ? state.snap_refs.ptr : nullptr;
        if (segmented) {
            const GdnLanes segments{state.seg_states.ptr, state.seg_history.ptr, state.seg_ctl.ptr, state.row0.ptr,
                                    saved, hs, {nullptr, table, off}};
            gdn_core_segs(x.ptr, ab.ptr, conv.ptr, dt.ptr, decay.ptr, norm.ptr, state.q8.ptr, state.scratch.ptr, nk, nv,
                          vmap.ptr, segments, lanes, T, 1e-5f, st);
        } else {
            gdn_core(x.ptr, ab.ptr, state.history.ptr + l * lanes * 2 * hf, conv.ptr, dt.ptr, decay.ptr, norm.ptr,
                     state.exchange ? nullptr : state.active[0] + off, state.q8.ptr, state.ctl.ptr, state.scratch.ptr,
                     saved, hs, nk, nv, vmap.ptr, T, 1e-5f, st, nullptr, {state.exchange ? state.refs.ptr : nullptr, table, off});
        }
    };
    cudaGraphExec_t graphs[layers]{};
    for (int l = 0; l < layers; ++l) {
        rotation.set_layer(l);
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        launch(rotation, l);
        cudaGraph_t graph;
        check(cudaStreamEndCapture(st, &graph));
        check(cudaGraphInstantiate(&graphs[l], graph, 0));
        check(cudaGraphDestroy(graph));
    }

    const int nl = segmented ? lanes : 1;
    for (int round = 0; round < 4; ++round) {
        const int ctl[lanes * 2] = {round, round, round + T, round};
        legacy.ctl.write(ctl);
        rotation.ctl.write(ctl);
        for (int l = 0; l < layers; ++l) {
            legacy.set_layer(l);
            launch(legacy, l);
            rotation.set_layer(l);
            check(cudaGraphLaunch(graphs[l], st));
            check(cudaStreamSynchronize(st));
            try {
                for (int i = 0; i < nl; ++i) {
                    exact(legacy.active[i] + l * sf, rotation.active[i] + l * sf, sb, "GDN final state changed");
                    for (int t = 0; t < T - 1; ++t) {
                        const int r = i * T + t;
                        exact(legacy.saved.ptr + (l * (MAXT - 1) + r) * sf, rotation.snapshots[r] + l * sf,
                              sb, "GDN snapshot changed");
                    }
                }
                exact(legacy.q8.ptr, rotation.q8.ptr, nl * T * q8_1_bytes(nv * HS), "GDN graph output changed");
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string(e.what()) + " at " + (segmented ? "segmented" : "single") +
                                         " round " + std::to_string(round) + " layer " + std::to_string(l));
            }
        }
        const std::array<int, lanes> keep{1 + round % (T - 1), T - 1 - round % (T - 1)};
        legacy.rollback(nl, round & 1, keep);
        rotation.rollback(nl, round & 1, keep);
        for (int i = 0; i < nl; ++i)
            exact(legacy.active[i], rotation.active[i], layers * sb, "GDN kept state changed");
        exact(legacy.history.ptr, rotation.history.ptr, legacy.history.n * sizeof(float), "GDN kept history changed");
    }
    for (auto graph : graphs) check(cudaGraphExecDestroy(graph));
}
}  // namespace

int main() {
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
        cudaStream_t st;
        check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        run(false, st);
        run(true, st);
        check(cudaStreamDestroy(st));
        std::puts("GDN graph replay, recurrent state and convolution history match bit for bit");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}

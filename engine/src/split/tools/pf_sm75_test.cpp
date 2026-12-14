// CPU-only. Build with a C++17 compiler; no CUDA runtime or device needed.
#include "../src/pf_hc_fuse.cuh"
#include "../src/pf_q8_imma.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("prefill SM75 invariant failed");
}

// Compare full job records, including the unchanged unused entries in short jobs.
template<int Size>
static void routes(const std::vector<int>& pick) {
    struct Job {
        int w = -1, n = 0;
        std::array<int, Size> y{}, out{};
        bool operator==(const Job& o) const { return w == o.w && n == o.n && y == o.y && out == o.out; }
    };
    constexpr int experts = 512;
    std::array<int, experts> count{}, base{}, carry{};
    for (int e : pick) ++count[e];
    int jobs = 0;
    for (int e = 0; e < experts; ++e) {
        base[e] = jobs;
        jobs += (count[e]+Size-1)/Size;
    }
    std::vector<Job> gu(jobs), dn(jobs), ref_gu(jobs), ref_dn(jobs);
    std::vector<std::vector<int>> ordered(experts);
    for (int p = 0; p < int(pick.size()); ++p) ordered[pick[p]].push_back(p);
    for (int e = 0; e < experts; ++e)
        for (int s = 0; s < count[e]; ++s) {
            const int j = base[e] + s/Size, k = s%Size, p = ordered[e][s];
            ref_gu[j].w = ref_dn[j].w = e;
            ++ref_gu[j].n;
            ++ref_dn[j].n;
            ref_gu[j].y[k] = p/10;
            ref_gu[j].out[k] = ref_dn[j].y[k] = ref_dn[j].out[k] = p;
        }
    for (int start = 0; start < int(pick.size()); start += 1024) {
        const int len = std::min(1024, int(pick.size())-start);
        std::array<std::array<int,32>,experts> hist{};
        int rank[1024];
        for (int i = 0; i < len; ++i) rank[i] = hist[pick[start+i]][i/32]++;
        for (int e = 0; e < experts; ++e)
            for (int& n : hist[e]) {
                const int a = carry[e];
                carry[e] += n;
                n = a;
            }
        for (int i = 0; i < len; ++i) {
            const int p = start+i, e = pick[p], s = hist[e][i/32]+rank[i];
            const int j = base[e]+s/Size, k = s%Size;
            gu.at(j).y[k] = p/10;
            gu[j].out[k] = dn[j].y[k] = dn[j].out[k] = p;
            if (!k) {
                gu[j].w = dn[j].w = e;
                gu[j].n = dn[j].n = std::min(Size, count[e]-s);
            }
        }
    }
    check(count == carry && ref_gu == gu && ref_dn == dn);
}

static void hc() {
    for (int C : {2048, 2049, 4095, 4096, 4097, 8193, 16385, 32768}) {
        std::vector<int> seen(C);
        for (int dev : {0, 1}) {
            const auto a = pf_hc_partition75(C, dev), b = pf_hc_partition75(C, 1-dev);
            check(a.rows + b.rows == C && a.first == b.other && a.pieces == b.pieces);
            check(a.pieces >= 1 && a.pieces <= 8);
            for (int i = 0; i < a.pieces; ++i) {
                const int lo = a.rows*i/a.pieces, hi = a.rows*(i+1)/a.pieces;
                check(lo < hi && hi <= (C+1)/2);
                for (int r = lo; r < hi; ++r) ++seen.at(a.first+r);
            }
        }
        for (int n : seen) check(n == 1);
    }
    for (int warp = 0; warp < 4; ++warp)
        for (int c = 0; c < 4; ++c)
            for (int j = 0; j < 8; ++j)
                check(pf_hc_weight75(32*warp+8*c+j, 2560) == c*2560+8*warp+j);
}

// Emulate m8n8k16 lane ownership and two differently scaled K blocks.
// A raw integer sum with one final scale would fail this comparison.
static void imma(int tokens, int rows) {
    std::vector<int> seen(tokens*rows);
    for (int tid = 0; tid < 128; ++tid) {
        const auto pos = pf_imma_lane75(tid);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                for (int v = 0; v < 2; ++v) {
                    const int t = pos.token+8*i, r = pos.column+8*j+v;
                    if (t >= tokens || r >= rows) continue;
                    ++seen.at(t*rows+r);
                    const int source = (tid/32)*32 + ((tid%4)*2+v)*4;
                    const int w = pf_imma_lane75(source).weight + 8*j;
                    check(w == r);
                    float actual = 0, expected = 0, raw = 0;
                    for (int b = 0; b < 2; ++b) {
                        const float dx = (t+1)*(b ? 0.125f : 0.25f), dw = (r+1)*(b ? 0.0625f : 0.5f);
                        int a = 0, ref = 0;
                        for (int h = 0; h < 2; ++h)
                            for (int word = 0; word < 4; ++word)
                                for (int byte = 0; byte < 4; ++byte) {
                                    const int k = h*16+word*4+byte;
                                    const int x = pf_imma_lane75(tid/4*4+word).token + i*8;
                                    const int y = pf_imma_lane75(source+word).weight + j*8;
                                    a += (x-k)*(y+k-2*b);
                                }
                        for (int k = 0; k < 32; ++k) ref += (t-k)*(r+k-2*b);
                        raw += float(ref);
                        actual = std::fma(dw*dx, float(a), actual);
                        expected = std::fma(dw*dx, float(ref), expected);
                    }
                    check(actual == expected);
                    if (!t && !r) check(actual != raw * 0.125f);
                }
    }
    for (int n : seen) check(n == 1);
}

int main() {
    std::mt19937 rng(75);
    for (int n : {1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025, 40950, 40960}) {
        std::vector<int> pick(n, 511);
        routes<64>(pick); routes<128>(pick);
        for (int& e : pick) e = int(rng()%512);
        routes<64>(pick); routes<128>(pick);
    }
    hc();
    imma(1, 1); imma(15, 33); imma(63, 61); imma(64, 64);
    std::puts("SM75 CPU checks passed: 60 routing cases, HC partitions and gates, IMMA tiles and tails");
}

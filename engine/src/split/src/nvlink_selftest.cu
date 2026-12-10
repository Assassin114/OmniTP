// CUDA TP2 communication/graph regression test. Build with the same geometry and
// kernels_p*.obj as strata-split-2; no model or HIP kernels are required.
#include "kernels.hpp"
#include "peer_probe.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "pf_pick.hpp"
#include "pf_common.cuh"

namespace {
void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> T* alloc(size_t n) { T* p; check(cudaMalloc(&p,n*sizeof(T))); check(cudaMemset(p,0,n*sizeof(T))); return p; }
template<class T> T* exchange_alloc(size_t n) {
#if FNX_HOSTRING
    T* p;check(cudaHostAlloc(&p,n*sizeof(T),cudaHostAllocPortable|cudaHostAllocMapped));
    std::memset(p,0,n*sizeof(T));return p;
#else
    return alloc<T>(n);
#endif
}
void exchange_zero(void* p,size_t bytes) {
#if FNX_HOSTRING
    std::memset(p,0,bytes);
#else
    check(cudaMemset(p,0,bytes));
#endif
}
__global__ void tick(unsigned* tag) { ++*tag; }
__global__ void fill(float* x,int n,float v,const unsigned* tag) {
    const float value=v*(float)(*tag+1);
    for(int i=threadIdx.x+blockIdx.x*blockDim.x;i<n;i+=blockDim.x*gridDim.x)x[i]=value;
}
struct Card { fnx::Ring ring{}; float* x; unsigned* tag; cudaStream_t stream; cudaGraph_t graph; cudaGraphExec_t exec; cudaEvent_t start,end; };

#if !FNX_HOSTRING
__global__ void fill_attention(float* acc, int n, int splits, int card, const unsigned* tag) {
    const float base = (float) ((card + 1) * (*tag + 1));
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x)
        acc[i] = base + i / (splits * fnx::HD) + i % fnx::HD;
}

void test_attention(Card (&cards)[2]) {
    constexpr int calls = 32, replays = 3, heads = fnx::NQH / 2, hd = fnx::HD;
    const size_t mailbox_bytes = fnx::att_ring_words() * sizeof(unsigned long long);
    const size_t scratch_size = fnx::attn_scratch_floats(fnx::MAXT);
    // The scratch layout is [split accumulators][split maxima/sums][merged partials].
    const size_t split_count = (scratch_size - (size_t) fnx::attn_rows() * fnx::NQH * (hd + 2)) / (hd + 2);
    const int splits = (int) (split_count / (fnx::attn_rows() * fnx::NQH));
    struct AttCard {
        fnx::AttRing ring{};
        float *scratch, *qg, *out;
    } att[2];
    for (int g = 0; g < 2; ++g) {
        check(cudaSetDevice(g));
        auto& a = att[g];
        a.ring.card = g;
        a.ring.in = alloc<unsigned long long>(fnx::att_ring_words());
        a.ring.err = cards[g].ring.err;
        a.ring.onehop = true;
        a.scratch = alloc<float>(scratch_size);
        a.qg = alloc<float>((size_t) fnx::MAXT * fnx::NQH * 2 * hd);
        a.out = alloc<float>((size_t) calls * fnx::MAXT * heads * hd);
        // All splits have equal maxima and unit normalizers. Zero gate logits give exactly 1/2.
        std::vector<float> mz(split_count * 2, 0.f);
        for (size_t i = 1; i < mz.size(); i += 2) mz[i] = 1.f;
        check(cudaMemcpy(a.scratch + split_count * hd, mz.data(), mz.size() * sizeof(float), cudaMemcpyHostToDevice));
        cudaPointerAttributes attributes{};
        check(cudaPointerGetAttributes(&attributes, a.ring.in));
        if (attributes.type != cudaMemoryTypeDevice || attributes.device != g)
            throw std::runtime_error("attention mailbox is not on its receiving device");
    }
    for (int rows : {1, fnx::MAXT}) for (bool tight : {false, true}) {
        const size_t width = (size_t) rows * heads * hd;
        const int acc_count = (int) (split_count / fnx::attn_rows() * rows * hd);
        for (int g = 0; g < 2; ++g) {
            check(cudaSetDevice(g));
            auto& b = cards[g];
            auto& a = att[g];
            a.ring.next_in = tight ? nullptr : att[1-g].ring.in;
            for (int d = 0; d < 2; ++d) a.ring.peer_in[d] = att[d].ring.in;
            check(cudaMemset(b.tag, 0, sizeof(unsigned)));
            check(cudaMemset(b.ring.err, 0, sizeof(unsigned)));
            check(cudaMemset(a.ring.in, 0, mailbox_bytes));
            check(cudaDeviceSynchronize());
            check(cudaStreamBeginCapture(b.stream, cudaStreamCaptureModeGlobal));
            for (int call = 0; call < calls; ++call) {
                tick<<<1, 1, 0, b.stream>>>(b.tag);
                fill_attention<<<32, 256, 0, b.stream>>>(a.scratch, acc_count, splits, g, b.tag);
                fnx::attn_finish(a.qg, a.out + call * width, a.ring, b.tag, call, rows, a.scratch, b.stream);
            }
            check(cudaStreamEndCapture(b.stream, &b.graph));
            check(cudaGraphInstantiate(&b.exec, b.graph, nullptr, nullptr, 0));
        }
        float gpu_us = 0;
        for (int replay = 0; replay < replays; ++replay) {
            for (int g = 0; g < 2; ++g) {
                check(cudaSetDevice(g));
                check(cudaEventRecord(cards[g].start, cards[g].stream));
                check(cudaGraphLaunch(cards[g].exec, cards[g].stream));
                check(cudaEventRecord(cards[g].end, cards[g].stream));
            }
            for (int g = 0; g < 2; ++g) {
                check(cudaSetDevice(g));
                auto& b = cards[g];
                check(cudaEventSynchronize(b.end));
                float ms = 0;
                check(cudaEventElapsedTime(&ms, b.start, b.end));
                if (replay > 0) gpu_us = fmaxf(gpu_us, ms * 1000 / calls);
                unsigned err = 0;
                check(cudaMemcpy(&err, b.ring.err, sizeof(err), cudaMemcpyDeviceToHost));
                if (err) throw std::runtime_error("attention merge timeout");
                std::vector<float> out(calls * width);
                check(cudaMemcpy(out.data(), att[g].out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (int call = 0; call < calls; ++call) {
                    for (size_t i = 0; i < width; ++i) {
                        const size_t head = i / hd, token = head / heads;
                        const size_t global_head = token * fnx::NQH + g * heads + head % heads;
                        const float expected = 0.75f * (replay * calls + call + 2) + 0.5f * (global_head + i % hd);
                        if (out[call * width + i] != expected) throw std::runtime_error("attention merge output mismatch");
                    }
                }
            }
        }
        for (int g = 0; g < 2; ++g) {
            check(cudaSetDevice(g));
            check(cudaGraphExecDestroy(cards[g].exec));
            check(cudaGraphDestroy(cards[g].graph));
        }
        std::printf("PASS attention rows=%d vram_poll=%s graph_replays=%d gpu_pair_us=%.2f (includes fill, tag and local merge)\n",
                    rows, tight ? "tight" : "sleep", replays, gpu_us);
    }
    for (int g = 0; g < 2; ++g) {
        check(cudaSetDevice(g));
        check(cudaFree(att[g].out));
        check(cudaFree(att[g].qg));
        check(cudaFree(att[g].scratch));
        check(cudaFree(att[g].ring.in));
    }
}
#endif
}
int main() {
    static_assert(FNX_NCARD == 2, "CUDA TP2 build required");
    try {
        const size_t mib=1ull<<20;
        for(const auto& p:fnx::kQ4PfPicks) {
            const auto fit=fnx::pf_pick_q4((p.mib+256)*mib,256*mib,0);
            if(fit.rows!=p.rows || fit.pass!=p.pass)throw std::runtime_error("Qwen4 budget exact boundary");
            const auto below=fnx::pf_pick_q4((p.mib+256)*mib-1,256*mib,0);
            if(p.rows!=256 || p.pass!=2)
                if(below.rows==p.rows && below.pass==p.pass)throw std::runtime_error("Qwen4 budget one-byte boundary");
        }
        const auto saved=fnx::pf_pick_q4(800*mib,256*mib,32*1024);
        if(saved.rows!=2048 || saved.pass!=2)throw std::runtime_error("Qwen4 DMA savings budget");
        std::puts("Qwen4 prompt budget boundaries: PASS");
#if !FNX_HOSTRING
        fnx::enable_and_probe_peers({0,1});
#endif
        Card c[2];
        for (int g=0;g<2;++g) {
            check(cudaSetDevice(g)); auto& b=c[g]; b.ring.card=g; b.ring.rows=fnx::MAXT;
            b.ring.in=exchange_alloc<unsigned long long>(fnx::ring_in_words(fnx::MAXT));
            b.ring.ag=exchange_alloc<unsigned long long>(fnx::ring_ag_words(fnx::MAXT));
            b.ring.pk=alloc<unsigned long long>((size_t)2*2*fnx::MAXT*(fnx::N/2));
            b.ring.err=alloc<unsigned>(1); b.tag=alloc<unsigned>(1); b.x=alloc<float>((size_t)fnx::MAXT*fnx::N);
            check(cudaStreamCreateWithFlags(&b.stream,cudaStreamNonBlocking));
            check(cudaEventCreate(&b.start));check(cudaEventCreate(&b.end));
        }
        for (int g=0;g<2;++g) {
            c[g].ring.next_in=c[1-g].ring.in; c[g].ring.next_ag=c[1-g].ring.ag;
            for(int d=0;d<2;++d) { c[g].ring.peer_in[d]=c[d].ring.in; c[g].ring.peer_pk[d]=c[d].ring.pk; }
        }
        for(int rows : {1,16}) for(int mode : {0,1,2,3}) {
            if (FNX_HOSTRING && mode == 2) continue;
            for(int g=0;g<2;++g) {
                check(cudaSetDevice(g)); auto& b=c[g]; b.ring.onehop=mode==1 || mode==2; b.ring.peer=mode==2; b.ring.f32=mode==3;
                check(cudaMemset(b.tag,0,sizeof(unsigned))); check(cudaMemset(b.ring.err,0,sizeof(unsigned)));
                exchange_zero(b.ring.in,fnx::ring_in_words(fnx::MAXT)*8);
                exchange_zero(b.ring.ag,fnx::ring_ag_words(fnx::MAXT)*8);
                check(cudaMemset(b.ring.pk,0,(size_t)2*2*fnx::MAXT*(fnx::N/2)*8));
                // Exact fp16 values: any wrong word, tag, order or graph replay is visible.
                std::vector<float> x((size_t)rows*fnx::N,(float)(g+1)/8);
                check(cudaMemcpy(b.x,x.data(),x.size()*4,cudaMemcpyHostToDevice));
                check(cudaStreamBeginCapture(b.stream,cudaStreamCaptureModeGlobal));
                // One device-side batch avoids charging host submission gaps
                // to every exchange in the communication microbenchmark.
                for(int replay=0;replay<128;++replay) for(int call=0;call<2;++call) {
                    fill<<<32,256,0,b.stream>>>(b.x,rows*fnx::N,(float)(g+1)/8,b.tag);
                    tick<<<1,1,0,b.stream>>>(b.tag);
                    // Replay single-call windows with a new sequence each time.
                    const int ring_call = mode == 2 ? 0 : call;
                    fnx::ring_sum(b.ring,b.x,rows,b.tag,ring_call,b.stream);
                }
                check(cudaStreamEndCapture(b.stream,&b.graph));
                check(cudaGraphInstantiate(&b.exec,b.graph,nullptr,nullptr,0));
            }
            // Load both devices' kernels before timing; restart tags AND mailboxes.
            for(int warm=0;warm<32;++warm)
                for(int g=0;g<2;++g) { check(cudaSetDevice(g));check(cudaGraphLaunch(c[g].exec,c[g].stream)); }
            for(int g=0;g<2;++g) { check(cudaSetDevice(g));check(cudaStreamSynchronize(c[g].stream)); }
            for(int g=0;g<2;++g) {
                check(cudaSetDevice(g));auto& b=c[g];
                check(cudaMemset(b.tag,0,4));exchange_zero(b.ring.in,fnx::ring_in_words(fnx::MAXT)*8);
                exchange_zero(b.ring.ag,fnx::ring_ag_words(fnx::MAXT)*8);
                check(cudaMemset(b.ring.pk,0,(size_t)2*2*fnx::MAXT*(fnx::N/2)*8));
            }
            // The graph contains 256 continuous exchanges. Double-buffered
            // tagged mailboxes keep devices at most one exchange apart.
            auto start=std::chrono::steady_clock::now();
            for(int g=0;g<2;++g) { check(cudaSetDevice(g));check(cudaEventRecord(c[g].start,c[g].stream)); }
            for(int g=0;g<2;++g) {
                check(cudaSetDevice(g)); auto& b=c[g];
                check(cudaGraphLaunch(b.exec,b.stream));
            }
            for(int g=0;g<2;++g) { check(cudaSetDevice(g));check(cudaEventRecord(c[g].end,c[g].stream)); }
            float gpu_us=0;
            for(int g=0;g<2;++g) {
                check(cudaSetDevice(g));check(cudaEventSynchronize(c[g].end));float ms=0;
                check(cudaEventElapsedTime(&ms,c[g].start,c[g].end));gpu_us=std::max(gpu_us,ms*1000/256);
            }
            double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/256;
            for(int g=0;g<2;++g) {
                check(cudaSetDevice(g)); auto& b=c[g]; unsigned err;
                std::vector<float> x((size_t)rows*fnx::N); check(cudaMemcpy(x.data(),b.x,x.size()*4,cudaMemcpyDeviceToHost));
                check(cudaMemcpy(&err,b.ring.err,4,cudaMemcpyDeviceToHost));
                if(err) throw std::runtime_error("ring.err != 0");
                for(float v:x) if(v!=96.f) throw std::runtime_error("sum mismatch or stale mailbox");
                check(cudaGraphExecDestroy(b.exec)); check(cudaGraphDestroy(b.graph));
            }
            std::printf("PASS rows=%d mode=%d graph_replays=1 exchanges=256 gpu_pair_us=%.2f host_wall_us=%.2f (device-side batch; includes input fill and tag kernel)\n",rows,mode,gpu_us,us);
        }
#if !FNX_HOSTRING
        test_attention(c);
        // A decode graph keeps its sequence fixed and alternates mailbox sets
        // through consecutive call IDs. Check every sum, with no host waits
        // between calls, at the largest decode window.
        constexpr int calls = 2 * fnx::NL, rows = fnx::MAXT;
        const size_t width = (size_t) rows * fnx::N;
        float* sums[2];
        for (int g = 0; g < 2; ++g) {
            check(cudaSetDevice(g));
            auto& b = c[g];
            sums[g] = alloc<float>(calls * width);
            check(cudaMemset(b.tag, 0, sizeof(unsigned)));
            check(cudaMemset(b.ring.err, 0, sizeof(unsigned)));
            check(cudaMemset(b.ring.pk, 0, (size_t) 2 * 2 * fnx::MAXT * (fnx::N / 2) * 8));
            // The graph uses a nonblocking stream. Finish the default-stream
            // resets on both devices before the first peer store can arrive.
            check(cudaDeviceSynchronize());
            b.ring.peer = b.ring.onehop = true;
            b.ring.f32 = false;
            check(cudaStreamBeginCapture(b.stream, cudaStreamCaptureModeGlobal));
            for (int call = 0; call < calls; ++call) {
                float* x = sums[g] + call * width;
                fill<<<32,256,0,b.stream>>>(x, (int) width, (float) ((g + 1) * (call + 1)) / 8, b.tag);
                fnx::ring_sum(b.ring, x, rows, b.tag, call, b.stream);
            }
            check(cudaStreamEndCapture(b.stream, &b.graph));
            check(cudaGraphInstantiate(&b.exec, b.graph, nullptr, nullptr, 0));
        }
        for (int g = 0; g < 2; ++g) {
            check(cudaSetDevice(g));
            check(cudaGraphLaunch(c[g].exec, c[g].stream));
        }
        for (int g = 0; g < 2; ++g) {
            check(cudaSetDevice(g));
            auto& b = c[g];
            check(cudaStreamSynchronize(b.stream));
            unsigned err = 0;
            std::vector<float> x(calls * width);
            check(cudaMemcpy(x.data(), sums[g], x.size() * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(&err, b.ring.err, sizeof(err), cudaMemcpyDeviceToHost));
            if (err) throw std::runtime_error("decode call sequence: ring.err = " + std::to_string(err));
            for (int call = 0; call < calls; ++call)
                for (size_t i = 0; i < width; ++i)
                    if (x[call * width + i] != 3.f * (call + 1) / 8)
                        throw std::runtime_error("decode call sequence: sum mismatch");
            check(cudaGraphExecDestroy(b.exec));
            check(cudaGraphDestroy(b.graph));
            check(cudaFree(sums[g]));
        }
        std::printf("PASS decode rows=%d fixed_sequence calls=%d all sums checked\n", rows, calls);

        struct Prompt { float* x; float4* box; unsigned* flags; unsigned* counter; float4** boxes; unsigned** peers; } p[2];
        const size_t slot4=(size_t)1024*fnx::N/4;
        for(int g=0;g<2;++g) {
            check(cudaSetDevice(g));auto& a=p[g];
            a.x=alloc<float>((size_t)1024*fnx::N);a.box=alloc<float4>(4*slot4);
            a.flags=alloc<unsigned>(2);a.counter=alloc<unsigned>(1);
            a.boxes=alloc<float4*>(2);a.peers=alloc<unsigned*>(2);
        }
        for(int g=0;g<2;++g) {
            check(cudaSetDevice(g));float4* boxes[]={p[0].box,p[1].box};unsigned* flags[]={p[0].flags,p[1].flags};
            check(cudaMemcpy(p[g].boxes,boxes,sizeof boxes,cudaMemcpyHostToDevice));
            check(cudaMemcpy(p[g].peers,flags,sizeof flags,cudaMemcpyHostToDevice));
        }
        unsigned seq=0;
        for(int rows:{256,512,1024}) {
            for(int g=0;g<2;++g) { check(cudaSetDevice(g));check(cudaMemset(c[g].tag,0,4)); }
            for(int it=0;it<32;++it) {
                ++seq;const size_t set=(seq&1u)*2*slot4;
                for(int g=0;g<2;++g) {
                    check(cudaSetDevice(g));auto& a=p[g];auto s=c[g].stream;
                    fill<<<32,256,0,s>>>(a.x,rows*fnx::N,g?0.20007f:0.10003f,c[g].tag);
                    tick<<<1,1,0,s>>>(c[g].tag);
                    fnx::k_pfa_push<<<fnx::grid_for((size_t)rows*fnx::N/4),256,0,s>>>((const float4*)a.x,rows*fnx::N/4,a.boxes,a.peers,a.counter,g,seq,set,slot4);
                    fnx::k_pfa_sum<<<fnx::grid_for((size_t)rows*fnx::N/4),256,0,s>>>(a.x,rows,a.box,a.flags,g,seq,set,slot4,c[g].ring.err);
                }
                for(int g=0;g<2;++g) { check(cudaSetDevice(g));check(cudaStreamSynchronize(c[g].stream)); }
            }
            float max_abs=0,max_relative=0;
            for(int g=0;g<2;++g) {
                check(cudaSetDevice(g));unsigned err=0;std::vector<float> x((size_t)rows*fnx::N);
                check(cudaMemcpy(x.data(),p[g].x,x.size()*4,cudaMemcpyDeviceToHost));
                check(cudaMemcpy(&err,c[g].ring.err,4,cudaMemcpyDeviceToHost));
                if(err)throw std::runtime_error("prefill push ring.err");
                for(size_t i=0;i<x.size();++i) {
                    const bool owner1=i/(size_t)fnx::N>=(size_t)rows/2;
                    const float first=(owner1?0.20007f:0.10003f)*32,second=(owner1?0.10003f:0.20007f)*32;
                    const float expected=__half2float(__float2half(__half2float(__float2half(first))+second));
                    if(x[i]!=expected)throw std::runtime_error("prefill push FP16 ring rounding or stale mailbox");
                    const float error=std::abs(x[i]-(first+second));
                    max_abs=std::max(max_abs,error);max_relative=std::max(max_relative,error/std::abs(first+second));
                }
            }
            std::printf("PASS prefill rows=%d changing_inputs=32 bit_exact_fp16_ring_order max_abs_vs_fp32=%.8g max_relative_vs_fp32=%.8g\n",rows,max_abs,max_relative);
        }
#endif
        for(int g=0;g<2;++g) { check(cudaSetDevice(g)); check(cudaDeviceReset()); }
        std::puts(FNX_HOSTRING ? "CUDA HostRing TP2 communication selftest: 6/6 PASS" : "CUDA NVLink TP2 communication selftest: 16/16 PASS"); return 0;
    } catch(const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1; }
}

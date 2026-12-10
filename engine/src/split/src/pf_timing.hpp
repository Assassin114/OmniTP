#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fnx {
#if FNX_HIP
class PfTiming {
public:
    struct Scope {};
    bool enabled() const { return false; }
    Scope scope(const char*,cudaStream_t) { return {}; }
    void flush(int) {}
};
#else
// Diagnostic only. Labels may nest and streams overlap: their GPU times must
// never be added to infer wall time. No events or device calls when disabled.
class PfTiming {
    struct Record { const char* label=nullptr; cudaEvent_t a=nullptr,b=nullptr; };
    std::vector<Record> records_;
    size_t used_=0;
    int dev_=-1;
    cudaError_t error_=cudaSuccess;
    bool on_=[] { const char* s=std::getenv("FNX_PF_STAGE_TIMING"); return s && std::strcmp(s,"1")==0; }();
    static void check(cudaError_t e) { if(e!=cudaSuccess)throw std::runtime_error(std::string("prefill stage timing: ")+cudaGetErrorString(e)); }
    size_t begin(const char* label,cudaStream_t s) {
        if(!on_)return SIZE_MAX;
        if(dev_<0)check(cudaGetDevice(&dev_));
        if(used_==records_.size()) {
            records_.push_back({}); auto& r=records_.back();
            check(cudaEventCreate(&r.a)); check(cudaEventCreate(&r.b));
        }
        const size_t id=used_++; records_[id].label=label;
        check(cudaEventRecord(records_[id].a,s)); return id;
    }
    void end(size_t id,cudaStream_t s) noexcept {
        if(id!=SIZE_MAX) { const auto e=cudaEventRecord(records_[id].b,s); if(e!=cudaSuccess)error_=e; }
    }
public:
    bool enabled() const { return on_; }
    struct Scope {
        PfTiming& owner; cudaStream_t stream; size_t id;
        ~Scope() { owner.end(id,stream); }
    };
    Scope scope(const char* label,cudaStream_t s) { return {*this,s,begin(label,s)}; }
    void flush(int card) {
        if(!on_)return;
        check(error_);
        std::map<std::string,std::pair<double,size_t>> sums;
        for(size_t i=0;i<used_;++i) {
            auto& r=records_[i]; check(cudaEventSynchronize(r.b)); float ms=0;
            check(cudaEventElapsedTime(&ms,r.a,r.b));
            auto& total=sums[r.label]; total.first+=ms; ++total.second;
        }
        for(const auto& v:sums)std::fprintf(stderr,"PF_STAGE card=%d label=%s gpu_ms=%.4f calls=%zu nested_and_overlapping=1\n",card,v.first.c_str(),v.second.first,v.second.second);
        used_=0;
    }
    ~PfTiming() {
        if(dev_<0)return;
        int old=-1;cudaGetDevice(&old);cudaSetDevice(dev_);
        for(const auto& r:records_) { if(r.a)cudaEventDestroy(r.a);if(r.b)cudaEventDestroy(r.b); }
        if(old>=0)cudaSetDevice(old);
    }
};
#endif
}

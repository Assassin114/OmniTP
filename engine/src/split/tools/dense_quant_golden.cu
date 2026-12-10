#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "kernels.hpp"
#include "tensor_convert.hpp"
#include <random>

namespace {
using namespace fnx;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T> struct Buffer {
    T* ptr = nullptr;
    size_t count;
    explicit Buffer(size_t count) : count(count) { check(cudaMalloc(&ptr, count * sizeof(T))); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void clear(int byte) { check(cudaMemset(ptr, byte, count * sizeof(T))); }
    std::vector<T> read() const {
        std::vector<T> result(count);
        check(cudaMemcpy(result.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }
};

template<class T> void upload(Buffer<T>& dst, const std::vector<T>& src) {
    check(cudaMemcpy(dst.ptr,src.data(),src.size()*sizeof(T),cudaMemcpyHostToDevice));
}

struct Metrics {
    double err2=0, ref2=0, val2=0, dot=0, max_abs=0;
    void add(double v,double ref) {
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite output");
        double err=v-ref;
        err2+=err*err; ref2+=ref*ref; val2+=v*v; dot+=v*ref;
        max_abs=std::max(max_abs,std::abs(err));
    }
    void report(const char* name, int q,int t,double tolerance) {
        double rel=std::sqrt(err2/ref2), cosine=dot/std::sqrt(val2*ref2);
        std::printf("%s type=%d T=%d max_abs_err=%.8g rel_l2=%.8g cosine=%.10g\n",name,q,t,max_abs,rel,cosine);
        if (!(rel<=tolerance && cosine>=1-1e-6)) throw std::runtime_error("reference mismatch");
    }
};

template<class F> float measure(F run) {
    cudaEvent_t begin,end;
    check(cudaEventCreate(&begin)); check(cudaEventCreate(&end));
    run();
    check(cudaEventRecord(begin));
    for (int i=0;i<10;++i) run();
    check(cudaEventRecord(end)); check(cudaEventSynchronize(end));
    float ms;
    check(cudaEventElapsedTime(&ms,begin,end));
    check(cudaEventDestroy(begin)); check(cudaEventDestroy(end));
    return ms/10;
}

void exercise(GgmlType type,int rows,int cols,bool bench) {
    const auto ti=fnx::type_info(type);
    const int stride=rows+(bench ? 0 : 7);
    DW w;
    w.type=type; w.n_in=cols; w.n_out=rows; w.row_bytes=size_t(cols/ti.block)*ti.bytes;
    std::vector<uint8_t> weights(rows*w.row_bytes);
    std::mt19937 rng(500+type);
    for (auto& v:weights) v=uint8_t(rng());
    auto scale=[&](uint8_t* p) {
        uint16_t h=conv::f2h((1+int(rng()%100))/16384.f);
        std::memcpy(p,&h,2);
    };
    for (size_t i=0;i<weights.size();i+=ti.bytes) {
        scale(weights.data()+i+(type==T_Q3_K ? 108 : type==T_Q6_K ? 208 : 0));
        if (type==T_Q4_K || type==T_Q5_K) scale(weights.data()+i+2);
    }
    Buffer<uint8_t> raw(weights.size()); upload(raw,weights); w.p=raw.ptr;
    // q8_1 rows: two binary16 fields (d, sum) followed by 32 signed bytes.
    std::vector<uint8_t> act(MAXT*cols/32*36);
    std::vector<float> x(MAXT*cols);
    for (size_t i=0;i<x.size();i+=32) {
        auto* b=act.data()+i/32*36;
        uint16_t dh=conv::f2h((1+rng()%20)/256.f);
        float d=conv::h2f(dh);
        int sum=0;
        for (int j=0;j<32;++j) {
            int v=int(rng()%255)-127;
            b[4+j]=uint8_t(v); sum+=v; x[i+j]=d*v;
        }
        uint16_t sh=conv::f2h(sum*d);
        std::memcpy(b,&dh,2); std::memcpy(b+2,&sh,2);
    }
    Buffer<uint8_t> input(act.size()); upload(input,act);
    Buffer<float> output(MAXT*stride);
    Buffer<int8_t> q(bench ? size_t(rows)*cols : 1);
    Buffer<uint16_t> scales(bench ? size_t(rows)*cols/32 : 1);
    std::vector<float> ref(bench ? cols : rows*cols);
    if (bench) {
        std::vector<int8_t> qs(q.count);
        std::vector<uint16_t> ds(scales.count);
        std::vector<uint8_t> packed(cols/32*34);
        for (int r=0;r<rows;++r) {
            conv::dequantize(type,weights.data()+r*w.row_bytes,cols,ref.data());
            conv::quantize_q8_0(ref.data(),cols,packed.data());
            for (int b=0;b<cols/32;++b) {
                size_t n=size_t(r)*(cols/32)+b;
                std::memcpy(&ds[n],&packed[b*34],2);
                std::memcpy(&qs[n*32],&packed[b*34+2],32);
            }
        }
        upload(q,qs); upload(scales,ds);
    } else {
        conv::dequantize(type,weights.data(),ref.size(),ref.data());
        Buffer<uint16_t> half(ref.size());
        dense_quant_f16(w,0,rows,half.ptr,nullptr);
        auto actual=half.read();
        Metrics metric;
        for (size_t i=0;i<ref.size();++i) metric.add(conv::h2f(actual[i]),conv::h2f(conv::f2h(ref[i])));
        metric.report("f16",type,0,0);
    }
    for (int t:{1,4,8,16}) {
        auto native=[&]{dense_quant_gemv(w,input.ptr,output.ptr,stride,t,nullptr);};
        if (bench) {
            auto q8=[&]{q8s_gemv({q.ptr,scales.ptr},rows,cols,input.ptr,output.ptr,stride,t,nullptr);};
            float ms=measure(native), base=measure(q8);
            std::printf("type=%d rows=%d cols=%d T=%d native_ms=%g q8_ms=%g\n",type,rows,cols,t,ms,base);
        } else {
            output.clear(255); native();
            auto actual=output.read();
            Metrics metric;
            for (int k=0;k<MAXT;++k) for (int r=0;r<stride;++r) {
                float v=actual[k*stride+r];
                if (k>=t || r>=rows) {
                    if (!std::isnan(v)) throw std::runtime_error("stride guard overwritten");
                    continue;
                }
                double sum=0;
                for (int c=0;c<cols;++c) sum+=double(ref[r*cols+c])*x[k*cols+c];
                metric.add(v,sum);
            }
            metric.report("gemv",type,t,2e-5);
        }
    }
}
}

int main(int argc,char** argv) try {
    if (argc==1) {
        for (auto q:{T_Q2_0,T_Q3_K,T_Q4_K,T_Q5_K,T_Q6_K,T_IQ3_S,T_IQ4_XS,T_Q4_0,T_IQ4_NL})
            exercise(q,19,768,false);
    } else if (argc==2 && std::string(argv[1])=="--bench") {
        for (auto q:{T_Q2_0,T_Q3_K,T_Q4_K,T_Q5_K,T_IQ4_XS})
            for (auto shape:{std::pair{7168,2560},{2560,3072},{12288,2560},{62080,2560}})
                exercise(q,shape.first,shape.second,true);
    } else throw std::runtime_error("usage: dense_quant_golden [--bench]");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}

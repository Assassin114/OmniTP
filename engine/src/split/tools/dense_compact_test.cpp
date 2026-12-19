// CPU only. Optional argument: first GGUF shard. Print one histogram per tensor.
#include "model.hpp"
#include "tensor_convert.hpp"
#include <cstdio>
#include <array>
#include <chrono>

using namespace fnx;

using conv::DenseMode;
using conv::DensePack;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("dense compact mismatch");
}
static uint16_t half_bits(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h,p,2);
    return h;
}

struct Group {
    float d;
    int8_t q[16];
};

static Group decode(const DensePack& pack, const uint8_t* row, int h) {
    const int bits = pack.bits, group = h*16/pack.width;
    const auto* d = row + pack.codes;
    Group out;
    const uint8_t* lut = nullptr;
    if (pack.exact) {
        out.d = conv::h2f(half_bits(d+h/2*2));
        lut = pack.tables.data() + (half_bits(d+pack.cols/16+group*2)<<bits);
    } else {
        out.d = conv::h2f(half_bits(d+h/16*2))*int8_t(d[pack.cols/128+group]);
    }
    for (int i=0; i<16; ++i) {
        const int s = (i/8)*8 + (i%2)*4 + i%8/2;
        int v = bits >= 4 ? (row[h/2*16+s] >> (h%2*4)) & 15 : (row[h/4*16+s] >> (h%4*2)) & 3;
        if (bits == 3) v += 4*((row[pack.cols/4+h/8*16+s] >> (h%8)) & 1);
        if (bits == 5) v += 16*((row[pack.cols/2+h/8*16+s] >> (h%8)) & 1);
        if (bits == 6) v += 16*((row[pack.cols/2+h/4*16+s] >> (2*(h%4))) & 3);
        out.q[i] = lut ? int8_t(lut[v]) : bits == 3 ? v-4 : conv::kvalues_iq4nl()[v];
    }
    return out;
}

// Independently emulate the four byte permutations used for the Q5/Q6
// upper planes. The scalar decoder above addresses one byte at a time.
static void verify_banks(const DensePack& p, const uint8_t* row, int h, const uint8_t* expected) {
    const int groups=8/(p.bits-4);
    const auto id=half_bits(row+p.codes+p.cols/16+2*(h*16/p.width));
    const auto* lut=p.tables.data()+id*p.entries;
    for (int i=0; i<16; i+=4) {
        const auto* lo=row+h/2*16+i/8*8;
        const auto* hi=row+p.cols/2+h/groups*16+i/8*8;
        const unsigned perm=i%8 ? 0x7362 : 0x5140;
        unsigned selector=0, flags=0;
        for (int j=0; j<4; ++j) {
            const unsigned a=(lo[j]>>(4*(h%2)))&15;
            const unsigned b=(lo[j+4]>>(4*(h%2)))&15;
            selector|=(a|(b<<4))<<(8*j);
            flags|=unsigned(hi[(perm>>(4*j))&7])<<(8*j);
        }
        selector>>=4*(i%8);
        auto mask=[&](int bit) { return ((flags>>((h%groups)*(p.bits-4)+bit))&0x01010101u)*255u; };
        const unsigned banks=(mask(0)&0x10101010u) | (p.bits==6 ? mask(1)&0x20202020u : 0u);
        for (int j=0; j<4; ++j)
            check(lut[((selector>>(4*j))&15) | ((banks>>(8*j))&48)]==expected[i+j]);
    }
}

// Compare packed rows to an independent selection of reference Q8 blocks.
static void verify(const DensePack& p, size_t first, const Tensor& ref, const std::vector<int>& index, bool columns) {
    const size_t rows = columns ? ref.ne[1] : index.size();
    check(p.data.size() == first+rows*p.stride);
    for (size_t r=0; r<rows; ++r) {
        const auto* row = p.data.data()+first+r*p.stride;
        for (int h=0; h<p.cols/16; ++h) {
            const auto* q = ref.data+(columns ? r : index[r])*ref.row_bytes()+(columns ? index[h/2] : h/2)*34;
            Group g = decode(p,row,h);
            check(!std::memcmp(row+p.codes+h/2*2,q,2));
            check(!std::memcmp(g.q,q+2+(h%2)*16,16));
            if (p.bits>=5 && r<32) verify_banks(p,row,h,q+2+(h%2)*16);
        }
    }
}

static std::vector<int> slice_indices(const Tensor& t, int card, bool& columns) {
    const auto has = [&](const char* s) { return t.name.find(s) != std::string::npos; };
    const bool qkv = has(".attn_qkv."), gate = has(".attn_gate.");
    columns = has(".ssm_out.") || has(".attn_output.");
    std::vector<int> v;
    for (int i=0; i<(columns ? t.ne[0]/32 : t.ne[1]); ++i) {
        if (qkv || gate) {
            const int h = i/HS;
            if ((qkv && h<2*NKH ? (h%NKH)/(NKH/2) : vhead_card(2,h-(qkv ? 2*NKH : 0))) != card) continue;
        } else if (columns) {
            if ((has(".ssm_out.") ? vhead_card(2,i*32/HS) : i/(NQH*HD/64)) != card) continue;
        } else if (!has(".attn_q.") && !has(".attn_k.") && !has(".attn_v.") && !has(".ple_")) return {};
        v.push_back(i);
    }
    return v;
}

struct Totals {
    size_t q8=0, exact=0, native=0;
    double pack_seconds=0;
    std::map<uint32_t, size_t> saved;
};

static void measure(const Tensor& src, const Tensor& ref, int card, Totals& totals,
                    std::map<std::string,DensePack>& shared) {
    bool columns;
    auto index = slice_indices(src,card,columns);
    if (index.empty()) {
        std::printf(",0,0,0");
        return;
    }
    const int cols = columns ? int(index.size())*32 : int(src.ne[0]);
    const size_t rows = columns ? src.ne[1] : index.size();
    const size_t base = rows*cols/32*34;
    size_t exact = base, native = base;
    if (src.type == T_Q3_K || src.type == T_IQ4_XS || src.type == T_Q2_0 ||
        src.type == T_IQ3_XXS || src.type == T_Q4_K || src.type == T_Q5_K || src.type == T_Q6_K) {
        // GDN gate precedes qkv in the map. Charge only dictionary growth
        // for a second projection using the same layer and source format.
        const bool gdn = src.name.find(".attn_gate.")!=std::string::npos || src.name.find(".attn_qkv.")!=std::string::npos;
        const auto key = gdn ? src.name.substr(0,src.name.find(".attn_"))+"-"+std::to_string(src.type) : src.name;
        auto& p = shared.try_emplace(key,src.type,cols,DenseMode::exact).first->second;
        const size_t before = p.bytes(), first = p.data.size();
        const auto start=std::chrono::steady_clock::now();
        if (!p.slice(src,index,columns)) throw std::runtime_error(src.name + ": dictionary full");
        totals.pack_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        try { verify(p,first,ref,index,columns); }
        catch (const std::exception&) { throw std::runtime_error(src.name + ": reference mismatch"); }
        exact = p.bytes()-before;
        if (exact>=base) {
            std::fprintf(stderr,"%s card %d: Q8 fallback (%zu >= %zu)\n",src.name.c_str(),card,exact,base);
            exact=base;
        }
        totals.saved[src.type] += base-exact;
        if (!gdn || src.name.find(".attn_qkv.")!=std::string::npos) shared.erase(key);
        if (src.type==T_Q3_K || src.type==T_IQ4_XS) {
            DensePack direct(src.type,cols,DenseMode::native);
            native = rows*direct.stride;
        }
    }
    totals.q8 += base;
    totals.exact += exact;
    totals.native += native;
    std::printf(",%zu,%zu,%zu",base,exact,native);
}

static void scan(const char* path,bool qk_only=false) {
    Gguf gg(path);
    Totals totals[2];
    std::map<std::string,DensePack> shared[2];
    std::printf("name,type,cols,rows,q8_bytes");
    for (int i = 1; i <= 32; ++i) std::printf(",u%d", i);
    std::puts(",q8_0,exact_0,native_0,q8_1,exact_1,native_1");
    for (const auto& item : gg.tensors()) {
        Tensor t = item.second;
        if (qk_only) {
            bool columns;
            if ((t.type!=T_Q4_K && t.type!=T_Q5_K && t.type!=T_Q6_K) ||
                t.name.compare(0,4,"blk.") || std::atoi(t.name.c_str()+4)>=NL ||
                slice_indices(t,0,columns).empty()) continue;
        }
        if (t.name.find(".attn_gate.") != std::string::npos)
            for (auto& s : shared) s.clear();
        if (conv::wanted_type(t.name) != T_Q8_0) continue;
        std::vector<uint8_t> buf;
        if (t.type != T_Q8_0) conv::convert(t, T_Q8_0, buf);
        size_t hist[33]{}, seen[256]{};
        for (size_t b = 0; b < t.nbytes / 34; ++b) {
            int distinct = 0;
            for (int i = 0; i < 32; ++i) {
                auto& tag = seen[t.data[b*34+2+i]];
                distinct += tag != b+1;
                tag = b+1;
            }
            ++hist[distinct];
        }
        std::printf("%s,%u,%lld,%lld,%zu", t.name.c_str(), item.second.type,
                    (long long)t.ne[0], (long long)t.nrows(), t.nbytes);
        for (int i = 1; i <= 32; ++i) std::printf(",%zu", hist[i]);
        for (int c=0; c<2; ++c) measure(item.second,t,c,totals[c],shared[c]);
        std::puts("");
    }
    for (int c=0; c<2; ++c) {
        const auto& r = totals[c];
        std::fprintf(stderr,"card %d: q8=%zu exact=%zu native=%zu\n",c,r.q8,r.exact,r.native);
        std::fprintf(stderr,"pack only: %.3f s (excludes reference conversion and verification)\n",r.pack_seconds);
        for (auto entry : r.saved)
            std::fprintf(stderr,"type %u: saved %zu\n",entry.first,entry.second);
    }
}

// CPU oracle for both reduction layouts. A lane owns K = lane*16 mod
// 512; IMMA distributes those lanes over two slots, eight warps and two
// halves. No CUDA runtime or GPU is needed by this test.
static float reduce(float* a, bool wide) {
    if (!wide) {
        for (int step=16; step; step/=2)
            for (int i=0; i<step; ++i) a[i] += a[i+step];
        return a[0];
    }
    float result[2];
    for (int h=0; h<2; ++h) {
        float w[8];
        for (int i=0; i<8; ++i) w[i] = a[2*i+h]+a[16+2*i+h];
        result[h] = ((w[0]+w[4])+(w[2]+w[6]))+((w[1]+w[5])+(w[3]+w[7]));
    }
    return result[0]+result[1];
}

static double golden(uint32_t type, DenseMode mode, int cols) {
    constexpr int rows=11, stride=rows+3;
    uint32_t seed=1981;
    auto next = [&]() { seed=1664525*seed+1013904223; return seed>>24; };
    Tensor t;
    t.ne[0]=cols;
    t.ne[1]=rows;
    t.type=type;
    t.nbytes=t.row_bytes()*rows;
    std::vector<uint8_t> data(t.nbytes);
    for (auto& v : data) v=uint8_t(next());
    const auto ti=fnx::type_info(type);
    for (size_t off=0; off<data.size(); off+=ti.bytes) {
        const int exp = type==T_IQ4_XS ? 0x0400 : 0x1400;
        uint16_t d = off==0 ? 0 : uint16_t((next()&1)*32768+exp+next());
        std::memcpy(data.data()+off+(type==T_Q3_K ? 108 : type==T_Q6_K ? 208 : 0),&d,2);
        if (type==T_Q4_K || type==T_Q5_K) {
            uint16_t m=uint16_t(0x1400+next());
            std::memcpy(data.data()+off+2,&m,2);
        }
    }
    t.data=data.data();
    DensePack pack(type,cols,mode);
    const std::vector<int> first{7,0,1,3,9}, tail{2,4,5,6,8,10};
    check(pack.slice(t,first,false) && pack.slice(t,tail,false));
    check(pack.stride%16==0 && pack.prefix()%16==0);
    std::vector<int> order(first);
    order.insert(order.end(),tail.begin(),tail.end());
    std::vector<uint8_t> buf;
    if (pack.exact) {
        conv::convert(t,T_Q8_0,buf);
        verify(pack,0,t,order,false);
    }
    std::vector<float> ref(rows*cols);
    for (int r=0;r<rows;++r)
        conv::dequantize(t.type,t.data+order[r]*t.row_bytes(),cols,ref.data()+r*cols);
    std::vector<int8_t> y(16*cols);
    std::vector<float> dy(y.size()/32);
    for (auto& v : y) v=int8_t(int(next()%255)-127);
    for (auto& v : dy) v=conv::h2f(uint16_t(0x1400+next()));
    double worst=0;
    for (int T=1; T<=16; ++T) {
        std::vector<float> out(T*stride,-999);
        for (int t0=0; t0<T; t0+=8)
            for (int j=0; j<8 && t0+j<T; ++j)
                for (int r=0; r<rows; ++r) {
                    const int token=t0+j;
                    float lane[32]{}, baseline[32]{};
                    double sum=0;
                    for (int h=0; h<cols/16; ++h) {
                        Group g=decode(pack,pack.data.data()+r*pack.stride,h);
                        int dot=0;
                        const int off=token*cols+h*16;
                        for (int k=0;k<16;++k) {
                            const float v=ref[r*cols+h*16+k];
                            check(v==g.d*g.q[k]);
                            sum+=double(v)*dy[off/32]*y[off+k];
                            dot+=int(g.q[k])*y[off+k];
                        }
                        const int l=h%32;
                        lane[l]=std::fma(g.d*dy[off/32],float(dot),lane[l]);
                        if (pack.exact) {
                            const auto* b=t.data+order[r]*t.row_bytes()+h/2*34;
                            int qdot=0;
                            for (int k=0;k<16;++k) qdot+=int8_t(b[2+(h%2)*16+k])*y[off+k];
                            baseline[l]=std::fma(conv::h2f(half_bits(b))*dy[off/32],float(qdot),baseline[l]);
                        }
                    }
                    float& got=out[token*stride+r];
                    got=reduce(lane,T>=4);
                    if (pack.exact) {
                        const float expected=reduce(baseline,false);
                        check(!std::memcmp(&got,&expected,sizeof(float)));
                    }
                    check(std::fabs(got-sum)<1e-4);
                    worst=std::max(worst,std::fabs(got-sum));
                }
        for (int j=0;j<T;++j)
            for (int c=rows;c<stride;++c) check(out[j*stride+c]==-999);
    }
    return worst;
}

static void dictionary_test() {
    DensePack p(T_Q2_0,256,DenseMode::exact);
    uint8_t id[2];
    bool collision=false;
    std::vector<bool> seen(1<<17);
    for (uint32_t i=0; i<=65536; ++i) {
        const uint32_t value=i*2654435761u;
        const auto* key=reinterpret_cast<const uint8_t*>(&value);
        auto slot=p.bucket(key);
        collision |= seen[slot];
        seen[slot]=true;
        check(p.intern(key,id)==(i<65536));
        if (i<65536) check(half_bits(id)==i);
    }
    check(collision);
    for (uint32_t i=0; i<65536; ++i) {
        const uint32_t value=i*2654435761u;
        check(p.intern(reinterpret_cast<const uint8_t*>(&value),id) && half_bits(id)==i);
    }
}

static void parallel_test(uint32_t type) {
    Tensor t;
    t.type=type;
    t.ne[0]=512;
    t.ne[1]=129;
    t.nbytes=t.row_bytes()*t.ne[1];
    std::vector<uint8_t> data(t.nbytes);
    uint32_t seed=37;
    for (auto& v:data) v=uint8_t((seed=1664525*seed+1013904223)>>24);
    const auto ti=fnx::type_info(type);
    for (size_t i=0; i<data.size(); i+=ti.bytes) {
        data[i+(type==T_Q6_K ? 209 : type==T_Q3_K ? 109 : 1)]=0x11;
        if (type==T_Q4_K || type==T_Q5_K) data[i+3]=0x18;
    }
    t.data=data.data();
    Tensor ref=t;
    std::vector<uint8_t> q8;
    conv::convert(ref,T_Q8_0,q8);
    for (bool columns : {true,false}) {
        std::vector<int> idx;
        if (columns) for (int i=0; i<16; ++i) idx.push_back(i^8);
        else for (int i=128; i>=0; --i) idx.push_back(i);
        DensePack serial(type,512,DenseMode::exact), parallel(type,512,DenseMode::exact);
        auto threads=[](const char* n) {
#ifdef _WIN32
            _putenv_s("FNX_DENSE_PACK_THREADS",n);
#else
            setenv("FNX_DENSE_PACK_THREADS",n,1);
#endif
        };
        threads("1");
        check(serial.slice(t,idx,columns));
        threads("4");
        check(parallel.slice(t,idx,columns));
        verify(parallel,0,ref,idx,columns);
        check(serial.tables==parallel.tables && serial.data==parallel.data);
    }
}

int main(int argc, char** argv) try {
    Tensor t;
    t.type=T_Q3_K;
    t.ne[0]=512;
    bool rejected=false;
    try {
        DensePack p(T_Q3_K,256,DenseMode::native);
        p.slice(t,{0,1,2,3,4,5,6,8},true);
    } catch (const std::runtime_error&) { rejected=true; }
    check(rejected);
    const auto* requested=std::getenv("FNX_DENSE_PACK_THREADS");
    const std::string saved=requested ? requested : "";
    dictionary_test();
    for (uint32_t q : {T_Q3_K,T_IQ4_XS,T_Q2_0,T_IQ3_XXS,T_Q4_K,T_Q5_K,T_Q6_K}) {
        parallel_test(q);
        for (auto mode : {DenseMode::native,DenseMode::exact}) {
            if (q!=T_Q3_K && q!=T_IQ4_XS && mode==DenseMode::native) continue;
            double worst=0;
            for (int n : {256,768,2560,3072}) worst=std::max(worst,golden(q,mode,n));
            std::fprintf(stderr,"type=%u exact=%d T=1..16 max_abs=%.9g\n",q,int(mode==DenseMode::exact),worst);
        }
    }
#ifdef _WIN32
    _putenv_s("FNX_DENSE_PACK_THREADS",saved.c_str());
#else
    if (saved.empty()) unsetenv("FNX_DENSE_PACK_THREADS");
    else setenv("FNX_DENSE_PACK_THREADS",saved.c_str(),1);
#endif
    if (argc == 2) scan(argv[1]);
    if (argc == 3 && std::string(argv[1])=="--qk") {
#ifdef _WIN32
        _putenv_s("FNX_DENSE_COMPACT_QK","1");
#else
        setenv("FNX_DENSE_COMPACT_QK","1",1);
#endif
        scan(argv[2],true);
    }
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr,"dense compact test: %s\n",ex.what());
    return 1;
}

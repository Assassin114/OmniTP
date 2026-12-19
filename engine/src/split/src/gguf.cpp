#include "gguf.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <exception>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <stdexcept>

#include "model.hpp"
#include "env.hpp"
#include "tensor_convert.hpp"

namespace fnx {
static bool mul_overflow(uint64_t a, uint64_t b, uint64_t* out) {
    if (b && a > UINT64_MAX / b) return true;
    *out = a * b;
    return false;
}
static bool add_overflow(uint64_t a, uint64_t b, uint64_t* out) {
    if (a > UINT64_MAX - b) return true;
    *out = a + b;
    return false;
}

TypeInfo type_info(uint32_t t) {
    switch (t) {
        case T_F32: return {1, 4};
        case T_F16: return {1, 2};
        case T_BF16: return {1, 2};
        case T_Q4_0: return {32, 18};
        case T_Q4_1: return {32, 20};
        case T_Q5_0: return {32, 22};
        case T_Q5_1: return {32, 24};
        case T_Q8_0: return {32, 34};
        case T_Q8_1: return {32, 36};
        case T_Q2_K: return {256, 84};
        case T_Q3_K: return {256, 110};
        case T_Q4_K: return {256, 144};
        case T_Q5_K: return {256, 176};
        case T_Q6_K: return {256, 210};
        case T_IQ4_NL: return {32, 18};
        case T_IQ3_XXS: return {256, 98};
        case T_IQ3_S: return {256, 110};
        case T_IQ2_XXS: return {256, 66};
        case T_IQ2_XS: return {256, 74};
        case T_IQ2_S: return {256, 82};
        case T_IQ1_M: return {256, 56};
        case T_IQ4_XS: return {256, 136};
        case T_Q2_0: return {64, 18};
    }
    throw std::runtime_error("gguf: unknown ggml type " + std::to_string(t));
}

size_t Tensor::row_bytes() const {
    const TypeInfo ti = type_info(type);
    return (size_t) (ne[0] / ti.block) * ti.bytes;
}

namespace {
struct Cur {
    const uint8_t* p;
    const uint8_t* end;
    template <typename T> T get() {
        if (p + sizeof(T) > end) throw std::runtime_error("gguf: truncated header");
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (p + n > end) throw std::runtime_error("gguf: truncated string");
        std::string s((const char*) p, n);
        p += n;
        return s;
    }
};

int scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
    }
    return -1;
}

int64_t read_int(Cur& c, uint32_t t) {
    switch (t) {
        case 0: return c.get<uint8_t>();
        case 1: return c.get<int8_t>();
        case 2: return c.get<uint16_t>();
        case 3: return c.get<int16_t>();
        case 4: return c.get<uint32_t>();
        case 5: return c.get<int32_t>();
        case 7: return c.get<uint8_t>();
        case 10: return (int64_t) c.get<uint64_t>();
        case 11: return c.get<int64_t>();
    }
    throw std::runtime_error("gguf: not an integer type");
}
}  // namespace

// Threads for the load-time conversion:
// - FNX_CONVERT_THREADS=auto (default): up to 32 hardware threads (16-32 on modern many-core CPUs, now safe with 64 KiB L1 chunking);
// - FNX_CONVERT_THREADS=0: legacy path capped at 8 threads with whole-tensor job scheduling;
// - FNX_CONVERT_THREADS=N (1..256): explicit thread count;
// - STRATA_CONVERT_THREADS: honoured when FNX_CONVERT_THREADS is unset.
struct ConvertConcurrency {
    int threads = 1;
    bool legacy = false;
};

static ConvertConcurrency convert_concurrency(int jobs) {
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    if (const char* fnx_v = std::getenv("FNX_CONVERT_THREADS")) {
        if (std::strcmp(fnx_v, "auto") == 0) {
            const int cap = (int) std::min(32u, hw);
            return {std::max(1, std::min(cap, jobs)), false};
        }
        long long n = 0;
        if (!parse_whole(fnx_v, n) || n < 0 || n > 256)
            throw std::runtime_error(std::string("FNX_CONVERT_THREADS: want 'auto', 0, or 1..256, got '") + fnx_v + "'");
        if (n == 0) {
            const int cap = (int) std::min(8u, hw);
            return {std::max(1, std::min(cap, jobs)), true};
        }
        return {std::max(1, std::min((int) n, jobs)), false};
    }
    if (const char* v = std::getenv("STRATA_CONVERT_THREADS")) {
        const int n = std::atoi(v);
        if (n > 0) return {std::max(1, std::min(n, jobs)), false};
    }
    const int cap = (int) std::min(32u, hw);
    return {std::max(1, std::min(cap, jobs)), false};
}

Gguf::Gguf(const std::string& first) : Gguf(first, true) {}

Gguf::Gguf(const std::string& first, bool native_q2_down) {
    std::smatch m;
    static const std::regex split(R"((.*-)(\d{5})(-of-)(\d{5})(\.gguf)$)");
    if (std::regex_match(first, m, split)) {
        const int n = std::stoi(m[4]);
        for (int i = 1; i <= n; ++i) {
            char num[8];
            std::snprintf(num, sizeof num, "%05d", i);
            load_shard(m[1].str() + num + m[3].str() + m[4].str() + m[5].str(), i == 1);
        }
    } else {
        load_shard(first, true);
    }
    split_merged_tensors();
#ifndef FNX_DENSE_SCAN_RAW
    convert_small_tensors(native_q2_down);
#endif
}

// Qwen4-35B-A3B GGUFs fuse output-adjacent projections (llama.cpp's create_merged): attn_qkv_gate -> attn_qkv | attn_gate,
// ssm_beta_alpha -> ssm_beta | ssm_alpha, hc_*_down_inject -> hc_*_down | hc_*_inject. Each quantized row is self-contained
// along ne[0], so slicing along ne[1] creates byte-exact zero-copy views into the same mmap and file offsets for Stager.
void Gguf::split_merged_tensors() {
    const std::string p = "qwen4exp.";
    if (!has(p + "block_count") || !has(p + "ssm.state_size") || !has(p + "ssm.group_count") ||
        !has(p + "ssm.inner_size") || !has(p + "hyper_connection.count") || !has(p + "hyper_connection.low_rank"))
        return;
    const int64_t n_blocks = i(p + "block_count");
    const int64_t state = i(p + "ssm.state_size");
    const int64_t group = i(p + "ssm.group_count");
    const int64_t inner = i(p + "ssm.inner_size");
    const int64_t hc = i(p + "hyper_connection.count");
    const int64_t lr = i(p + "hyper_connection.low_rank");
    if (state <= 0 || group <= 0 || inner <= 0 || hc <= 0 || lr <= 0 || inner % state != 0) return;
    const int64_t qkv_w = 2 * state * group + inner;
    const int64_t gate_w = inner;
    const int64_t beta_w = inner / state;
    auto slice_pair = [&](const std::string& src, const std::string& dst0, int64_t r0, const std::string& dst1, int64_t r1) {
        const auto it = tensors_.find(src);
        if (it == tensors_.end()) return;
        const Tensor orig = it->second;
        if (orig.n_dims != 2 || orig.ne[1] != r0 + r1)
            throw std::runtime_error("gguf: merged tensor " + src + " has " + std::to_string(orig.ne[1]) +
                                     " rows, expected " + std::to_string(r0 + r1));
        const size_t rb = orig.row_bytes();
        Tensor t0 = orig;
        t0.name = dst0;
        t0.ne[1] = r0;
        t0.nbytes = (size_t) r0 * rb;
        Tensor t1 = orig;
        t1.name = dst1;
        t1.ne[1] = r1;
        t1.nbytes = (size_t) r1 * rb;
        t1.data = orig.data + (size_t) r0 * rb;
        t1.offset = orig.offset + (uint64_t) r0 * rb;
        tensors_.erase(it);
        if (!tensors_.count(dst0)) tensors_[dst0] = t0;
        if (!tensors_.count(dst1)) tensors_[dst1] = t1;
    };
    for (int64_t l = 0; l < n_blocks; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        slice_pair(b + "attn_qkv_gate.weight", b + "attn_qkv.weight", qkv_w, b + "attn_gate.weight", gate_w);
        slice_pair(b + "ssm_beta_alpha.weight", b + "ssm_beta.weight", beta_w, b + "ssm_alpha.weight", beta_w);
        slice_pair(b + "hc_attn_down_inject.weight", b + "hc_attn_down.weight", lr, b + "hc_attn_inject.weight", hc);
        slice_pair(b + "hc_ffn_down_inject.weight", b + "hc_ffn_down.weight", lr, b + "hc_ffn_inject.weight", hc);
    }
}

// A file with routed experts in the IQ types or Strata's 2-bit type (the ISTA IQ3_S set) also keeps its dense matrices, routers,
// embeddings and projections in K-quants, IQ4_XS and BF16, which the engine does not read. Those are dequantized and written
// again as Q8_0 (F32 for the small ones), once, here. Routed experts keep their native blocks when the kernels and card slices
// support them. Files such as Unsloth's
// UD-IQ4_XS / UD-IQ4_NL may also store dense layers or embeddings in K-quants while leaving iq_experts_ false for GDN tensor cores.
static bool native_dense_enabled() {
    return env_int("FNX_NATIVE_DENSE", 0) != 0;
}

static uint32_t wanted_type(const Tensor& t) {
    const auto legacy = conv::wanted_type(t.name);
#if !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75 && !FNX_HIP
    const bool compact = env_flag("FNX_DENSE_Q8_COMPACT_V2") || env_flag("FNX_DENSE_COMPACT_QK") ||
                         env_flag("FNX_DENSE_Q8_COMPACT") || env_flag("FNX_DENSE_IMMA_LOWQ");
    if (compact) {
        // Only the trunk DW projections below have the packed dispatch.
        if (legacy != T_Q8_0 || conv::dense_mode(t.type) == conv::DenseMode::off || t.ne[0]%256 ||
            t.name.compare(0,4,"blk.") || std::atoi(t.name.c_str()+4) >= NL) return legacy;
    } else
#endif
    if (legacy != T_Q8_0 || !native_dense_enabled() || !native_dense_type(t.type)) return legacy;
    const int block = type_info(t.type).block;
    if (t.ne[0] % block) return legacy;
    auto ends = [&](const char* suffix) {
        size_t n = std::strlen(suffix);
        return t.name.size() >= n && t.name.compare(t.name.size()-n, n, suffix) == 0;
    };
    if (ends(".ssm_out.weight")) {
        if (t.ne[0] != NVH * HS) return legacy;
        for (int h = 1; h < NVH; ++h)
            if (vhead_card(NCARD,h) != vhead_card(NCARD,h-1) && h*HS % block) return legacy;
        return UINT32_MAX;
    }
    if (ends(".attn_output.weight"))
        return t.ne[0] == NQH*HD && (NQH/NCARD*HD) % block == 0 ? UINT32_MAX : legacy;
    for (auto suffix : {".attn_qkv.weight", ".attn_gate.weight", ".attn_q.weight", ".attn_k.weight",
                        ".attn_v.weight", ".ple_key.weight", ".ple_value.weight"})
        if (ends(suffix)) return UINT32_MAX;
    return t.name == "output.weight" ? UINT32_MAX : legacy;
}

std::vector<uint8_t> draft_head_rows(const Tensor& t, const std::vector<int>& rows) {
    return conv::draft_head_rows(t, rows);
}

void Gguf::convert_small_tensors(bool native_q2_down) {
    auto repack_routed = [native_q2_down](const Tensor& t, uint32_t want) {
        return want == UINT32_MAX && (t.type == T_IQ1_M ||
               (!native_q2_down && t.type == T_Q2_0 && t.name.find("ffn_down_exps.weight") != std::string::npos));
    };
    bool mixed = false;
    bool need_work = false;
    for (const auto& kv : tensors_) {
        const uint32_t tp = kv.second.type;
        mixed |= tp == T_IQ2_XXS || tp == T_IQ2_XS || tp == T_IQ2_S || tp == T_IQ3_XXS || tp == T_IQ3_S || tp == T_Q2_0 || tp == T_IQ1_M;
        const uint32_t want = wanted_type(kv.second);
        if (repack_routed(kv.second, want) || (want != UINT32_MAX && want != tp)) need_work = true;
    }
    iq_experts_ = mixed;
    if (!need_work) return;
    // #5800: every tensor is converted on its own (its own input, its own output vector), so the conversions run on several threads: one thread took 62 s of
    // a 122 s cold load of the ISTA IQ3_S set on a 12-core Xeon.  The jobs and their output slots are made in the map's order first, so owned_ holds
    // the same vectors in the same order as before and the bytes do not depend on the thread count.  STRATA_CONVERT_THREADS=1 is the old single-threaded loop.
    struct Job {
        Tensor* t;
        uint32_t want;   // the type to convert to
        bool repack;     // use Q4_0 for IQ1_M and down slices that cut a Q2_0 block
        std::vector<uint8_t>* out;
        size_t n_elems = 0;
    };
    std::vector<Job> jobs;
    for (auto& kv : tensors_) {
        Tensor& t = kv.second;
        const uint32_t want = wanted_type(t);
        if (repack_routed(t, want)) {
            owned_.emplace_back();
            jobs.push_back({&t, 0, true, &owned_.back(), 0});
            continue;
        }
        if (want == 0xFFFFFFFFu || want == t.type) continue;
        owned_.emplace_back();
        jobs.push_back({&t, want, false, &owned_.back(), 0});
    }
    const size_t chunk_bytes = conv::convert_chunk_bytes();
    const ConvertConcurrency probe_cc = convert_concurrency(std::max((int) jobs.size(), 256));
    if (probe_cc.legacy || probe_cc.threads <= 1 || chunk_bytes == 0) {
        const int n_threads = convert_concurrency((int) jobs.size()).threads;
        std::atomic<size_t> next{0};
        std::exception_ptr failed;
        std::mutex failed_mu;
        auto work = [&] {
            for (;;) {
                const size_t i = next.fetch_add(1);
                if (i >= jobs.size()) return;
                try {
                    const Job& j = jobs[i];
                    if (!j.repack) conv::convert(*j.t, j.want, *j.out);
                    else if (j.t->type == T_Q2_0) conv::repack_q2_0_to_q4_0(*j.t, *j.out);
                    else conv::repack_small_iq_to_q4_0(*j.t, T_IQ1_M, *j.out);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(failed_mu);
                    if (!failed) failed = std::current_exception();
                    next.store(jobs.size());   // the others stop at their next tensor
                    return;
                }
            }
        };
        if (n_threads <= 1) {
            work();
        } else {
            std::vector<std::thread> pool;
            for (int k = 0; k < n_threads; ++k) pool.emplace_back(work);
            for (std::thread& th : pool) th.join();
        }
        if (failed) std::rethrow_exception(failed);
    } else {
        // Pre-validate shapes and split multi-megabyte matrices (token_embd.weight, output.weight) into row slices so 16-32 threads stay saturated.
        struct Task {
            size_t job_idx;
            size_t elem_off;
            size_t elem_count;
            bool whole;
        };
        std::vector<Task> tasks;
        constexpr size_t SLICE_TARGET_ELEMS = 1ull << 20;   // ~1M elements per parallel slice on giant matrices
        for (size_t idx = 0; idx < jobs.size(); ++idx) {
            Job& j = jobs[idx];
            if (j.repack) {
                tasks.push_back({idx, 0, 0, true});
                continue;
            }
            size_t out_bytes = 0;
            j.n_elems = conv::validate_convert_size(*j.t, j.want, out_bytes);
            j.out->resize(out_bytes);
            const TypeInfo from = type_info(j.t->type);
            const size_t gran = std::max<size_t>(from.block, j.want == T_Q8_0 ? 32u : 1u);
            const size_t row_elems = (size_t) j.t->ne[0];
            if (j.n_elems > SLICE_TARGET_ELEMS * 2 && row_elems >= gran && row_elems % gran == 0) {
                const size_t total_rows = j.n_elems / row_elems;
                const size_t rows_per_slice = std::max<size_t>(1, SLICE_TARGET_ELEMS / row_elems);
                for (size_t r = 0; r < total_rows; r += rows_per_slice) {
                    const size_t nr = std::min(rows_per_slice, total_rows - r);
                    tasks.push_back({idx, r * row_elems, nr * row_elems, false});
                }
            } else {
                tasks.push_back({idx, 0, j.n_elems, false});
            }
        }
        const int n_threads = convert_concurrency((int) tasks.size()).threads;
        std::atomic<size_t> next{0};
        std::exception_ptr failed;
        std::mutex failed_mu;
        auto work = [&] {
            for (;;) {
                const size_t ti = next.fetch_add(1);
                if (ti >= tasks.size()) return;
                try {
                    const Task& tk = tasks[ti];
                    Job& j = jobs[tk.job_idx];
                    if (tk.whole) {
                        if (j.t->type == T_Q2_0) conv::repack_q2_0_to_q4_0(*j.t, *j.out);
                        else conv::repack_small_iq_to_q4_0(*j.t, T_IQ1_M, *j.out);
                    } else {
                        conv::convert_elements(j.t->type, j.t->data, j.want, j.out->data(),
                                               tk.elem_off, tk.elem_count, (size_t) j.t->ne[0], chunk_bytes);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(failed_mu);
                    if (!failed) failed = std::current_exception();
                    next.store(tasks.size());
                    return;
                }
            }
        };
        if (n_threads <= 1) {
            work();
        } else {
            std::vector<std::thread> pool;
            for (int k = 0; k < n_threads; ++k) pool.emplace_back(work);
            for (std::thread& th : pool) th.join();
        }
        if (failed) std::rethrow_exception(failed);
        for (Job& j : jobs) {
            if (j.repack) continue;
            j.t->type = j.want;
            j.t->data = j.out->data();
            j.t->nbytes = j.out->size();
            j.t->shard = -1;
            j.t->offset = 0;
        }
    }
    converted_ = (int) jobs.size();
    std::fprintf(stderr, "gguf: %d tensors converted at load (dense Q8_0/F32 and routed Q4_0 repacks)\n", converted_);
}

Gguf::~Gguf() {
    for (Map& mp : maps_) {
#ifdef _WIN32
        if (mp.base) UnmapViewOfFile(mp.base);
        if (mp.hmap) CloseHandle((HANDLE) mp.hmap);
        if (mp.hfile && mp.hfile != INVALID_HANDLE_VALUE) CloseHandle((HANDLE) mp.hfile);
#else
        if (mp.base) munmap(mp.base, mp.size);
        if (mp.fd >= 0) close(mp.fd);
#endif
    }
}

void Gguf::load_shard(const std::string& path, bool meta) {
    Map mp;
    mp.path = path;
#ifdef _WIN32
    HANDLE hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) throw std::runtime_error("gguf: cannot open " + path);
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart <= 0) {
        CloseHandle(hf);
        throw std::runtime_error("gguf: cannot stat " + path);
    }
    HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hm) {
        CloseHandle(hf);
        throw std::runtime_error("gguf: CreateFileMapping failed for " + path);
    }
    void* base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!base) {
        CloseHandle(hm);
        CloseHandle(hf);
        throw std::runtime_error("gguf: MapViewOfFile failed for " + path);
    }
    mp.hfile = (void*) hf;
    mp.hmap = (void*) hm;
    mp.size = (size_t) fsz.QuadPart;
    mp.base = base;
#else
    mp.fd = open(path.c_str(), O_RDONLY);
    if (mp.fd < 0) throw std::runtime_error("gguf: cannot open " + path);
    struct stat st;
    fstat(mp.fd, &st);
    mp.size = (size_t) st.st_size;
    mp.base = mmap(nullptr, mp.size, PROT_READ, MAP_SHARED, mp.fd, 0);
    if (mp.base == MAP_FAILED) throw std::runtime_error("gguf: mmap failed for " + path);
#endif
    maps_.push_back(mp);
    Cur c{(const uint8_t*) mp.base, (const uint8_t*) mp.base + mp.size};
    if (c.get<uint32_t>() != 0x46554747u) throw std::runtime_error("gguf: bad magic in " + path);
    c.get<uint32_t>();
    const uint64_t n_t = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = c.str();
        if (meta) keys_.insert(key);
        const uint32_t vt = c.get<uint32_t>();
        if (vt == 8) {
            std::string v = c.str();
            if (meta) strs_[key] = std::move(v);
        } else if (vt == 9) {
            const uint32_t et = c.get<uint32_t>();
            const uint64_t n = c.get<uint64_t>();
            if (et == 8) {
#if FNX_27B   // the tokenizer's tokens: the 27B finds its image-pad token there (Flash-Next's GGUF names it)
                if (meta && key == "tokenizer.ggml.tokens") {
                    std::vector<std::string> v(n);
                    for (uint64_t k = 0; k < n; ++k) v[k] = c.str();
                    str_arrays_[key] = std::move(v);
                } else
#endif
                for (uint64_t k = 0; k < n; ++k) c.str();
            } else {
                const int sz = scalar_size(et);
                if (sz < 0) throw std::runtime_error("gguf: nested array in " + key);
                if (meta && et != 6 && et != 12) {
                    std::vector<int64_t> v(n);
                    for (uint64_t k = 0; k < n; ++k) v[k] = read_int(c, et);
                    int_arrays_[key] = std::move(v);
                } else {
                    c.p += n * (uint64_t) sz;
                }
            }
        } else if (vt == 6) {
            const float v = c.get<float>();
            if (meta) floats_[key] = v;
        } else if (vt == 12) {
            const double v = c.get<double>();
            if (meta) floats_[key] = v;
        } else {
            const int64_t v = read_int(c, vt);
            if (meta) ints_[key] = v;
            if (key == "general.alignment") {
                if (v < 1) throw std::runtime_error("gguf: general.alignment " + std::to_string(v) + " in " + path);
                align = (uint64_t) v;
            }
        }
    }
    std::vector<Tensor> ts;
    std::vector<uint64_t> offs;
    for (uint64_t i = 0; i < n_t; ++i) {
        Tensor t;
        t.name = c.str();
        const uint32_t n_dims = c.get<uint32_t>();
        if (n_dims < 1 || n_dims > 4)
            throw std::runtime_error("gguf: tensor " + t.name + " has " + std::to_string(n_dims) + " dimensions in " +
                                     path + " (1 to 4 allowed)");
        t.n_dims = (int) n_dims;
        for (int d = 0; d < t.n_dims; ++d) {
            const uint64_t ne = c.get<uint64_t>();
            if (ne < 1 || ne > (uint64_t) INT64_MAX)
                throw std::runtime_error("gguf: tensor " + t.name + " has size " + std::to_string(ne) +
                                         " in dimension " + std::to_string(d) + " in " + path);
            t.ne[d] = (int64_t) ne;
        }
        t.type = c.get<uint32_t>();
        offs.push_back(c.get<uint64_t>());
        ts.push_back(t);
    }
    const uint64_t data0 = ((uint64_t) (c.p - (const uint8_t*) mp.base) + align - 1) / align * align;
    for (size_t i = 0; i < ts.size(); ++i) {
        Tensor& t = ts[i];
        const TypeInfo ti = type_info(t.type);
        // element count, byte count and end offset in checked arithmetic: a wrapped product would pass the end check
        uint64_t n_el = 1, nbytes = 0, end = 0;
        for (int d = 0; d < 4; ++d)
            if (mul_overflow(n_el, (uint64_t) t.ne[d], &n_el))
                throw std::runtime_error("gguf: tensor " + t.name + "'s element count overflows in " + path);
        if (mul_overflow(n_el / ti.block, (uint64_t) ti.bytes, &nbytes) ||
            add_overflow(data0, offs[i], &end) || add_overflow(end, nbytes, &end) ||
            end > mp.size)
            throw std::runtime_error("gguf: tensor " + t.name + " runs past the end of " + path);
        t.nbytes = (size_t) nbytes;
        t.data = (const uint8_t*) mp.base + data0 + offs[i];
        t.shard = (int) maps_.size() - 1;
        t.offset = data0 + offs[i];
        tensors_[t.name] = t;
    }
}

const Tensor* Gguf::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}
const Tensor& Gguf::t(const std::string& name) const {
    if (const Tensor* p = find(name)) return *p;
    throw std::runtime_error("gguf: no tensor " + name);
}
bool Gguf::has(const std::string& key) const { return ints_.count(key) || floats_.count(key) || int_arrays_.count(key); }
int64_t Gguf::i(const std::string& key) const {
    auto it = ints_.find(key);
    if (it == ints_.end()) throw std::runtime_error("gguf: no integer key " + key);
    return it->second;
}
double Gguf::f(const std::string& key) const {
    auto it = floats_.find(key);
    if (it == floats_.end()) throw std::runtime_error("gguf: no float key " + key);
    return it->second;
}
const std::string& Gguf::s(const std::string& key) const {
    auto it = strs_.find(key);
    if (it == strs_.end()) throw std::runtime_error("gguf: no string key " + key);
    return it->second;
}
#if FNX_27B
const std::vector<std::string>& Gguf::tokens() const {
    auto it = str_arrays_.find("tokenizer.ggml.tokens");
    if (it == str_arrays_.end()) throw std::runtime_error("gguf: no tokenizer.ggml.tokens");
    return it->second;
}
#endif

std::vector<int64_t> Gguf::ia(const std::string& key) const {
    auto it = int_arrays_.find(key);
    if (it == int_arrays_.end()) throw std::runtime_error("gguf: no integer array " + key);
    return it->second;
}

// ---------------------------------------------------------------- Stager
namespace {
constexpr uint64_t PAGE = 4096;
constexpr uint64_t PIECE = 16ull << 20;   // 4 threads x 16 MiB: 3.4 GB/s from the NVMe; more of either did not read faster
constexpr int READERS = 4;
constexpr uint64_t MERGE_GAP = 1ull << 20;   // tensors closer than this in a file are read as one range
}  // namespace

Stager::Stager(const Gguf& g, std::vector<Group> groups, int consumers, int ahead) : g_(g), consumers_(consumers), ahead_(ahead) {
    if (consumers < 1 || ahead < 1) throw std::runtime_error("stager: needs a consumer and a group ahead");
#ifdef _WIN32
    for (int s = 0; s < g.shards(); ++s) {
        HANDLE hf = CreateFileA(g.shard_path(s).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) {
            for (void* h : plain_handle_) CloseHandle((HANDLE) h);
            plain_handle_.clear();
            throw std::runtime_error("stager: cannot open " + g.shard_path(s));
        }
        plain_handle_.push_back((void*) hf);
    }
#else
    bool no_direct = false;
    for (int s = 0; s < g.shards(); ++s) {
        const int pf = ::open(g.shard_path(s).c_str(), O_RDONLY);
        if (pf < 0) throw std::runtime_error("stager: cannot open " + g.shard_path(s) + ": " + std::strerror(errno));
        plain_fd_.push_back(pf);
        // a file system without O_DIRECT (tmpfs) is read through the page cache: the same bytes, only slower
        const int df = ::open(g.shard_path(s).c_str(), O_RDONLY | O_DIRECT);
        if (df < 0 && errno != EINVAL) throw std::runtime_error("stager: cannot open " + g.shard_path(s) + ": " + std::strerror(errno));
        no_direct |= df < 0;
        direct_fd_.push_back(df);
    }
    if (no_direct) std::fprintf(stderr, "gguf: the model's file system refuses O_DIRECT: read through the page cache\n");
#endif
    groups_.resize(groups.size());
    for (size_t i = 0; i < groups.size(); ++i) {
        G& gr = groups_[i];
        gr.spec = std::move(groups[i]);
        gr.left = consumers;
        std::vector<const Tensor*> ts;
        for (const std::string& n : gr.spec.names) {
            const Tensor& t = g.t(n);
            if (t.shard < 0) {
                if (!t.data) throw std::runtime_error("stager: " + n + " is not in a file");
                gr.t[n] = t;   // converted at load: nothing to read
                gr.fixed.insert(n);
                continue;
            }
            ts.push_back(&t);
        }
        std::sort(ts.begin(), ts.end(), [](const Tensor* a, const Tensor* b) { return a->shard != b->shard ? a->shard < b->shard : a->offset < b->offset; });
        for (const Tensor* t : ts) {
            const uint64_t a = t->offset / PAGE * PAGE, e = (t->offset + t->nbytes + PAGE - 1) / PAGE * PAGE;
            Span* last = gr.spans.empty() ? nullptr : &gr.spans.back();
            if (last && last->shard == t->shard && a <= last->off + last->len + MERGE_GAP) {
                last->len = std::max(last->len, e - last->off);
            } else {
                if (last) gr.bytes += last->len;
                gr.spans.push_back(Span{t->shard, a, e - a, 0});
                gr.spans.back().at = gr.bytes;
            }
        }
        if (!gr.spans.empty()) gr.bytes += gr.spans.back().len;
        // each tensor's copy, its data an offset into the buffer until the buffer is there (read_group)
        for (const Tensor* t : ts) {
            const Span* sp = nullptr;
            for (const Span& s : gr.spans)
                if (s.shard == t->shard && t->offset >= s.off && t->offset + t->nbytes <= s.off + s.len) sp = &s;
            if (!sp) throw std::runtime_error("stager: " + t->name + " fell outside its group's ranges");
            Tensor c = *t;
            c.data = (const uint8_t*) (uintptr_t) (sp->at + (t->offset - sp->off));
            gr.t[t->name] = c;
        }
        buf_bytes_ = std::max(buf_bytes_, gr.bytes);
    }
    reader_ = std::thread([this] { run(); });
}

Stager::~Stager() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (error_.empty()) error_ = "stager: closed";
    }
    cv_.notify_all();
    reader_.join();
#ifdef _WIN32
    for (G& gr : groups_) if (gr.buf) _aligned_free(gr.buf);
    for (uint8_t* b : free_) if (b) _aligned_free(b);
    for (void* h : plain_handle_) CloseHandle((HANDLE) h);
#else
    for (G& gr : groups_) std::free(gr.buf);
    for (uint8_t* b : free_) std::free(b);
    for (int fd : plain_fd_) ::close(fd);
    for (int fd : direct_fd_)
        if (fd >= 0) ::close(fd);
#endif
}

void Stager::run() {
    for (G& gr : groups_) {
        uint8_t* buf = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return held_ < ahead_ || !error_.empty(); });
            if (!error_.empty()) return;
            ++held_;
            if (!free_.empty()) buf = free_.back(), free_.pop_back();
        }
        try {
            if (!buf) {
#ifdef _WIN32
                void* p = _aligned_malloc(std::max(buf_bytes_, PAGE), PAGE);
                if (!p)
                    throw std::runtime_error("stager: " + std::to_string(buf_bytes_ >> 20) + " MiB for a group's buffer");
#else
                void* p = nullptr;
                if (posix_memalign(&p, PAGE, std::max(buf_bytes_, PAGE)))
                    throw std::runtime_error("stager: " + std::to_string(buf_bytes_ >> 20) + " MiB for a group's buffer");
#endif
                buf = (uint8_t*) p;
            }
            gr.buf = buf;
            read_group(gr);
        } catch (const std::exception& e) {
            abort(e.what());
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            gr.ready = true;
        }
        cv_.notify_all();
    }
}

// the group's ranges in PIECE-sized pieces, READERS threads taking the next piece: one wholly in the page cache read
// through it (no disk), any other past it, so a cold model does not also fill the page cache (the loader keeps its
// own copies; Q8_0's file and copies together do not fit in RAM)
void Stager::read_group(G& gr) {
    const auto t0 = std::chrono::steady_clock::now();
    struct Piece { const Span* s; uint64_t k; };
    std::vector<Piece> pieces;
    for (const Span& s : gr.spans)
        for (uint64_t k = 0; k < s.len; k += PIECE) pieces.push_back(Piece{&s, k});
    std::atomic<size_t> next{0};
    std::vector<std::string> errs(READERS);
    std::vector<std::thread> th;
    for (int r = 0; r < READERS; ++r)
        th.emplace_back([&, r] {
#ifndef _WIN32
            std::vector<unsigned char> inc(PIECE / PAGE);
#endif
            try {
                for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
                    const Span& s = *pieces[i].s;
                    const uint64_t fo = s.off + pieces[i].k, n = std::min(PIECE, s.len - pieces[i].k);
                    const uint64_t file = g_.shard_size(s.shard), valid = std::min(n, file - fo);   // the span's last page may pass the end
                    uint8_t* dst = gr.buf + s.at + pieces[i].k;
#ifdef _WIN32
                    HANDLE hf = (HANDLE) plain_handle_[(size_t) s.shard];
                    uint64_t got = 0;
                    while (got < valid) {
                        OVERLAPPED ov{};
                        const uint64_t pos = fo + got;
                        ov.Offset = (DWORD) (pos & 0xffffffffull);
                        ov.OffsetHigh = (DWORD) (pos >> 32);
                        const DWORD want = (DWORD) std::min<uint64_t>(valid - got, 16ull << 20);
                        DWORD rd = 0;
                        if (!ReadFile(hf, dst + got, want, &rd, &ov) || rd == 0)
                            throw std::runtime_error("stager: read of " + g_.shard_path(s.shard) + " at " + std::to_string(pos));
                        got += rd;
                    }
                    disk_bytes_ += valid;
#else
                    if (mincore((void*) (g_.shard_base(s.shard) + fo), valid, inc.data()) != 0)
                        throw std::runtime_error(std::string("stager: mincore: ") + std::strerror(errno));
                    bool cached = gr.spec.cached;
                    if (!cached) {
                        cached = true;
                        for (uint64_t p = 0; p < (valid + PAGE - 1) / PAGE; ++p) cached &= inc[p] & 1;
                    }
                    const int fd = cached || direct_fd_[(size_t) s.shard] < 0 ? plain_fd_[(size_t) s.shard] : direct_fd_[(size_t) s.shard];
                    uint64_t got = 0;
                    while (got < valid) {
                        // O_DIRECT reads whole pages: the last piece of a file asks past its end and gets what is there
                        const ssize_t k = ::pread(fd, dst + got, (size_t) (n - got), (off_t) (fo + got));
                        if (k < 0 && errno == EINTR) continue;
                        if (k <= 0)
                            throw std::runtime_error("stager: read of " + g_.shard_path(s.shard) + " at " + std::to_string(fo + got) + ": " +
                                                     (k < 0 ? std::strerror(errno) : "end of file"));
                        got += (uint64_t) k;
                    }
                    (cached ? cache_bytes_ : disk_bytes_) += valid;
#endif
                }
            } catch (const std::exception& e) {
                errs[(size_t) r] = e.what();
                next = pieces.size();
            }
        });
    for (auto& t : th) t.join();
    for (const std::string& e : errs)
        if (!e.empty()) throw std::runtime_error(e);
    for (auto& [name, t] : gr.t)
        if (!gr.fixed.count(name)) t.data = gr.buf + (uintptr_t) t.data;
    read_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

const Tensor& Stager::t(int group, const std::string& name) {
    G& gr = groups_.at((size_t) group);
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return gr.ready || !error_.empty(); });
    if (!error_.empty()) throw std::runtime_error(error_);
    const auto it = gr.t.find(name);
    if (it == gr.t.end()) throw std::runtime_error("stager: " + name + " is not in group " + std::to_string(group));
    return it->second;
}

void Stager::done(int group) {
    G& gr = groups_.at((size_t) group);
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return gr.ready || !error_.empty(); });
        if (!error_.empty()) return;   // ending anyway: the buffers are freed by the destructor
        if (gr.left <= 0) throw std::runtime_error("stager: group " + std::to_string(group) + " given back twice");
        if (--gr.left) return;
        free_.push_back(gr.buf);
        gr.buf = nullptr;
        --held_;
    }
    cv_.notify_all();
}

void Stager::abort(const std::string& why) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (error_.empty()) error_ = why;
    }
    cv_.notify_all();
}

}  // namespace fnx

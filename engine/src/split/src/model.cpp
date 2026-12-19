#include "model.hpp"
#include "card_check.hpp"
#include "env.hpp"
#include "expert_residency.hpp"
#include "memlock.hpp"
#include "rope_gguf.hpp"
#include "tensor_convert.hpp"

#include "store.hpp"
#if FNX_HIP
#include "hip/selftest_policy.hpp"
#include "selftest.hpp"
#endif

#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <sys/stat.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>

#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <memory>
#include <numeric>
#include <sstream>
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace fnx {

struct HostPinArena {
    struct Slab {
        uint8_t* hp = nullptr;
        char* dp = nullptr;
        size_t size = 0;
        size_t used = 0;
    };
    struct Card {
        int dev = 0;
        size_t slab_unit = 0;
        std::deque<size_t> planned_sizes;
        std::vector<Slab> slabs;
        std::vector<void*> raw;
    };
    std::vector<Card> cards;
    HostPinArena(int ncard, size_t unit) : cards((size_t) ncard) {
        for (int c = 0; c < ncard; ++c) {
            cards[(size_t) c].dev = c;
            cards[(size_t) c].slab_unit = unit;
        }
    }
    ~HostPinArena() {
        for (Card& card : cards) {
            for (Slab& s : card.slabs)
                if (s.hp) cudaFreeHost(s.hp);
            for (void* p : card.raw)
                if (p) cudaFreeHost(p);
        }
    }
    static size_t align256(size_t n) { return (n + 255) & ~(size_t) 255; }
    void add_slab(int c, size_t bytes) {
        Card& card = cards[(size_t) c];
        void* hp = nullptr;
        const cudaError_t err = cudaHostAlloc(&hp, bytes, cudaHostAllocMapped);
        if (err != cudaSuccess)
            throw std::runtime_error("place: " + std::to_string(bytes >> 20) + " MiB page-locked host slab on card " +
                                     std::to_string(c) + ": " + cudaGetErrorString(err));
        void* dp = nullptr;
        const cudaError_t derr = cudaHostGetDevicePointer(&dp, hp, 0);
        if (derr != cudaSuccess) {
            cudaFreeHost(hp);
            throw std::runtime_error(std::string("place: mapped slab pointer: ") + cudaGetErrorString(derr));
        }
        card.slabs.push_back(Slab{(uint8_t*) hp, (char*) dp, bytes, 0});
    }
    // Plan in load_card order. Pinning the entire plan here would evict unread GGUF pages on Windows.
    void plan_card(int c, int dev, const std::vector<size_t>& reqs) {
        Card& card = cards[(size_t) c];
        card.dev = dev;
        card.planned_sizes.clear();
        if (card.slab_unit == 0 || reqs.empty()) return;
        size_t cur = 0;
        for (size_t raw_b : reqs) {
            const size_t b = align256(raw_b);
            if (cur <= card.slab_unit && b <= card.slab_unit - cur) {
                cur += b;
            } else {
                if (cur > 0) card.planned_sizes.push_back(cur);
                cur = b;
            }
        }
        if (cur > 0) card.planned_sizes.push_back(cur);
    }
    uint8_t* take(int c, size_t bytes, char** dp_out) {
        Card& card = cards[(size_t) c];
        if (card.slab_unit == 0) {
            void* hp = nullptr;
            const cudaError_t err = cudaHostAlloc(&hp, bytes, cudaHostAllocMapped);
            if (err != cudaSuccess)
                throw std::runtime_error("place: " + std::to_string(bytes >> 20) + " MiB of page-locked host memory for experts: " +
                                         cudaGetErrorString(err));
            card.raw.push_back(hp);
            void* dp = nullptr;
            const cudaError_t derr = cudaHostGetDevicePointer(&dp, hp, 0);
            if (derr != cudaSuccess)
                throw std::runtime_error(std::string("place: mapped pointer: ") + cudaGetErrorString(derr));
            if (dp_out) *dp_out = (char*) dp;
            return (uint8_t*) hp;
        }
        const size_t need = align256(bytes);
        for (Slab& s : card.slabs) {
            if (need <= s.size - s.used) {
                uint8_t* hp = s.hp + s.used;
                if (dp_out) *dp_out = s.dp + s.used;
                s.used += need;
                return hp;
            }
        }
        // Only this card's loader consumes its plan, after Stager has supplied the layer.
        const cudaError_t se = cudaSetDevice(card.dev);
        if (se != cudaSuccess)
            throw std::runtime_error(std::string("cudaSetDevice for host slab: ") + cudaGetErrorString(se));
        auto& plan = card.planned_sizes;
        while (!plan.empty() && plan.front() < need) plan.pop_front();
        add_slab(c, plan.empty() ? std::max(need, card.slab_unit) : plan.front());
        if (!plan.empty()) plan.pop_front();
        Slab& s = card.slabs.back();
        uint8_t* hp = s.hp;
        if (dp_out) *dp_out = s.dp;
        s.used = need;
        return hp;
    }
};

bool hc_tp2_enabled() {
#if FNX_NCARD == 2 && !FNX_HOSTRING && !FNX_27B && !FNX_HIP
    return env_int("FNX_HC_TP2", 0) != 0;
#else
    return false;
#endif
}

// Some card counts split down rows inside a 64-value block.
static constexpr bool native_q2_down() {
    for (int c = 0; c < NCARD; ++c)
        if (ff_hi(NCARD, c) % 64) return false;
    return true;
}

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

#if !FNX_HOSTRING && !defined(_WIN32)
// a card's PCI address in sysfs's spelling
std::string card_bdf(int dev) {
    char bus[32];
    ck(cudaDeviceGetPCIBusId(bus, sizeof bus, dev), "cudaDeviceGetPCIBusId");
    try {
        return sysfs_bdf(bus);
    } catch (const std::exception& e) {
        throw std::runtime_error("card " + std::to_string(dev) + ": " + e.what());
    }
}
// the ring stores straight into the next card's memory: with translated IOMMU domains every such write faults
// (dmesg: "DMAR: ... PTE Write access is not set") and the first window ends in a ring timeout that names nothing.
// Each card's IOMMU group must be identity (boot with iommu=pt); a card whose iommu_group link is absent has no IOMMU
// in the way. Only absent: a link that cannot be read or points nowhere (iommu_groups hidden from this process) is
// refused, as a translated domain behind it would look the same
void require_identity_iommu(int dev, const std::string& dir) {
    if (access(dir.c_str(), F_OK) != 0)
        throw std::runtime_error("card " + std::to_string(dev) + ": no " + dir + " to read its IOMMU group from");
    const std::string link = dir + "/iommu_group", path = link + "/type";
    struct stat st;
    if (lstat(link.c_str(), &st) != 0) {
        if (errno == ENOENT) return;
        throw std::runtime_error("card " + std::to_string(dev) + ": cannot read " + link + ": " + std::strerror(errno));
    }
    std::FILE* f = std::fopen(path.c_str(), "r");
    char type[64] = {0};
    if (!f || !std::fgets(type, sizeof type, f)) {
        if (f) std::fclose(f);
        throw std::runtime_error("card " + std::to_string(dev) + ": cannot read " + path);
    }
    std::fclose(f);
    std::string t(type);
    while (!t.empty() && (t.back() == '\n' || t.back() == ' ')) t.pop_back();
    if (t != "identity")
        throw std::runtime_error("card " + std::to_string(dev) + " is in an IOMMU group of type '" + t + "' (" + path +
                                 "): the ring's writes between cards need identity domains; boot with iommu=pt");
}
// the card's BAR1 from sysfs, held to its memory (require_bar1_covers)
void check_bar1(int dev, const std::string& bdf, const std::string& dir, const cudaDeviceProp& prop) {
    const std::string path = dir + "/resource";
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) throw std::runtime_error("card " + std::to_string(dev) + ": cannot open " + path + " to read its BAR1 from");
    std::string text;
    char buf[4096];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
    const bool bad = std::ferror(f);
    std::fclose(f);
    if (bad) throw std::runtime_error("card " + std::to_string(dev) + ": cannot read " + path);
    require_bar1_covers(dev, bdf, prop.name, bar1_bytes(text, path), prop.totalGlobalMem, NCARD);
}
#endif
// the Makefile passes the arch the kernels were compiled for (ARCH): a default here would let a card of another one
// run them through the driver's PTX compiler unchecked
#ifndef FNX_ARCH
#error "FNX_ARCH is unset: build through the Makefile (make ARCH=70 or 86)"
#endif
// The cards are checked before anything is placed on them (src/card_check.hpp has the rules): a card that fails one
// would otherwise take the whole load first and then fail far from the cause, an sm_70 build on 24 GB cards out of
// memory, a short BAR1 as a ring that never completes. The IOMMU check comes before BAR1's, as it is the one that
// refuses a card with no sysfs directory: BAR1's would only say it cannot open the file
void check_cards() {
    const bool skip_bar1 = env_flag("FNX_SKIP_BAR1_CHECK");
    if (skip_bar1) std::fprintf(stderr, "fnx: FNX_SKIP_BAR1_CHECK=1: the cards' BAR1 is not checked against their memory\n");
    for (int dev = 0; dev < NCARD; ++dev) {
        cudaDeviceProp prop;
        ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
#if FNX_HIP
        // the code objects in the binary: gfx1201 (R9700, RX 9070; run), gfx1200 (RX 9060) and gfx1100..1103 (RDNA3; not run on a multi-card PC): the card's gfx name, not a
        // compute capability. Any other card would find no kernels
        {
            bool built = false;
            for (const char* a : {"gfx1201", "gfx1200", "gfx1100", "gfx1101", "gfx1102", "gfx1103"})
                if (std::strncmp(prop.gcnArchName, a, 7) == 0) built = true;
            if (!built)
                throw std::runtime_error("card " + std::to_string(dev) + " (" + prop.name + ") is " + prop.gcnArchName +
                                         " and this build has kernels for gfx1201, gfx1200 and gfx1100..gfx1103 only");
        }
        (void) FNX_ARCH;
#else
        require_card_arch(dev, prop.name, prop.major, prop.minor, FNX_ARCH);
#endif
#if FNX_HOSTRING || defined(_WIN32)
        (void) skip_bar1;   // no card writes into another: the identity-domain and BAR1 requirements do not apply
#else
        const std::string bdf = card_bdf(dev), dir = "/sys/bus/pci/devices/" + bdf;
        require_identity_iommu(dev, dir);
        if (!skip_bar1) check_bar1(dev, bdf, dir, prop);
#endif
    }
#if FNX_HIP
    // a card Strata has not run the split on (anything but gfx1201): say so once, then check its kernels against a scalar reference before the model is loaded (hip/selftest_policy.hpp)
    {
        cudaDeviceProp prop;
        ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
        const SelftestDecision d = selftest_decide(prop.gcnArchName, std::getenv("FNX_SELFTEST"), std::getenv("FNX_SELFTEST_FAIL"), [&](std::string& covered) {
            for (int dev = 0; dev < NCARD; ++dev) {
                std::string c;
                const std::string bad = selftest_card(dev, c);
                if (!bad.empty()) return "card " + std::to_string(dev) + ": " + bad;
                covered += (covered.empty() ? "" : "; ") + c;
            }
            return std::string();
        });
        for (const std::string& line : d.lines) std::fprintf(stderr, "fnx: %s\n", line.c_str());
        if (!d.ok) throw std::runtime_error("the kernel self-test failed on " + std::string(prop.gcnArchName).substr(0, std::string(prop.gcnArchName).find(':')) + ", the split engine does not run on this card");
    }
#endif
}

float f16_to_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s << 31;
        else {
            int ee = 0;
            uint32_t mm = m;
            while (!(mm & 1024)) { mm <<= 1; --ee; }
            u = (s << 31) | ((uint32_t) (ee + 127 - 14) << 23) | ((mm & 1023) << 13);
        }
    } else if (e == 31) u = (s << 31) | 0x7f800000u | (m << 13);
    else u = (s << 31) | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) {   // subnormal or zero in f16
        if (e < -10) return (uint16_t) s;
        m |= 0x800000u;
        const int shift = 14 - e;
        uint32_t h = m >> shift;
        if ((m >> (shift - 1)) & 1u && ((m & ((1u << (shift - 1)) - 1)) || (h & 1u))) ++h;
        return (uint16_t) (s | h);
    }
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    if ((m >> 12) & 1u && ((m & 0xfffu) || (h & 1u))) ++h;   // nearest, ties to even
    return (uint16_t) (s | h);
}

uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// an F32 tensor's first n values, read on the host
const float* f32_data(const Tensor& t, size_t n) {
    if (t.type != T_F32) throw std::runtime_error(t.name + " is not F32");
    if (t.nbytes < n * sizeof(float)) throw std::runtime_error(t.name + " holds fewer than " + std::to_string(n) + " values");
    return (const float*) t.data;
}

// The host-read tables locked in RAM as far as this machine lets the engine (memlock.hpp): the memory-lock limit raised as far as the hard limit allows, the free RAM
// respected, the parts locked in the order given, the rest read into memory by the same 16 threads. Never a failed start because of the lock. Returns the one log
// line (empty when everything is locked); it is printed here too.
std::string lock_tables(const std::vector<const Tensor*>& ts) {
    std::vector<LockPart> parts;
    uint64_t want = 0;
    for (const Tensor* t : ts) {
        LockPart p;
        p.name = t->name.c_str();
        p.data = t->data;
        p.nbytes = t->nbytes;
        parts.push_back(p);
        want += lock_page_ceil(t->nbytes) + kLockPage;
    }
    const LockEnv env = read_lock_env(want);
    const LockOutcome out = lock_parts(parts, env);
    const std::string line = lock_line(parts, out);
    if (!line.empty()) std::fprintf(stderr, "%s\n", line.c_str());
    return line;
}

// the stager's groups for load_card: group l every tensor of layer l, group NL the output head's. The head is read
// through the page cache: the draft layer (Mtp) takes its rows of output.weight from the mapping after the load
std::vector<Stager::Group> stage_groups(const Gguf& g) {
#if FNX_27B
    // and group NL + 1 the draft layer, blk.NL (Flash-Next's comes from separate files, Mtp)
    std::vector<Stager::Group> gs(NL + 2);
    for (const auto& kv : g.tensors()) {
        int l = -1, n = 0;
        if (std::sscanf(kv.first.c_str(), "blk.%d.%n", &l, &n) == 1 && n > 0 && l >= 0 && l <= NL)
            gs[(size_t) (l < NL ? l : NL + 1)].names.push_back(kv.first);
    }
    gs[NL].names = {"output_norm.weight", "output.weight"};
#else
    std::vector<Stager::Group> gs(NL + 1);
    for (const auto& kv : g.tensors()) {
        int l = -1, n = 0;
        if (std::sscanf(kv.first.c_str(), "blk.%d.%n", &l, &n) == 1 && n > 0 && l >= 0 && l < NL) gs[(size_t) l].names.push_back(kv.first);
    }
    gs[NL].names = {"output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", "output.weight"};
#endif
    gs[NL].cached = true;
    return gs;
}

struct PinnedStage {
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    bool pinned = false;
    std::vector<uint8_t> fallback;
    ~PinnedStage() {
        if (pinned && ptr) cudaFreeHost(ptr);
    }
    uint8_t* ensure(size_t need) {
        if (need <= cap) return ptr;
        if (pinned && ptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            pinned = false;
        }
        cap = std::max(need, cap ? cap * 2 : (size_t) (32ull << 20));
        void* hp = nullptr;
        if (cudaHostAlloc(&hp, cap, cudaHostAllocDefault) == cudaSuccess) {
            ptr = (uint8_t*) hp;
            pinned = true;
            return ptr;
        }
        cudaGetLastError();
        fallback.resize(cap);
        ptr = fallback.data();
        return ptr;
    }
};

struct StreamGuard {
    cudaStream_t st = nullptr;
    ~StreamGuard() {
        if (st) cudaStreamDestroy(st);
    }
};

bool single_pass_load_enabled() {
    const long long v = env_int("FNX_SINGLE_PASS_LOAD", 1);
    if (v != 0 && v != 1)
        throw std::runtime_error("FNX_SINGLE_PASS_LOAD: want 0 or 1, got " + std::to_string(v));
    return v != 0;
}

size_t pin_slab_unit_bytes() {
    const long long mib = env_int("FNX_PIN_SLAB_MIB", 2048);
    if (mib < 0 || mib > 262144)
        throw std::runtime_error("FNX_PIN_SLAB_MIB: want 0..262144 MiB, got " + std::to_string(mib));
    return (size_t) mib << 20;
}

bool host_q8s_convert_enabled() {
    const long long v = env_int("FNX_HOST_Q8S_CONVERT", 1);
    if (v != 0 && v != 1)
        throw std::runtime_error("FNX_HOST_Q8S_CONVERT: want 0 or 1, got " + std::to_string(v));
    return v != 0;
}

void resolve_host_copy_ptr(const char* mapped_or_host, const char*& src_out, cudaMemcpyKind& kind_out) {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, mapped_or_host) == cudaSuccess && attr.hostPointer) {
        src_out = (const char*) attr.hostPointer;
        kind_out = cudaMemcpyHostToDevice;
        return;
    }
    cudaGetLastError();
    src_out = mapped_or_host;
    kind_out = cudaMemcpyDefault;
}

void plan_expert_cache(CardW& c, const std::vector<std::vector<char>>& res, const std::vector<double>* arena_score) {
    ExpertCache& ec = c.ec;
    ec = ExpertCache{};
    ec.hot_protect = env_int("FNX_EC_HOT_PROTECT", 1) != 0;
    std::vector<std::pair<size_t, size_t>> sizes;   // each pool's (gate|up, down) bytes
    for (int l = 0; l < NL; ++l) {
        const LayerW& L = c.L[(size_t) l];
        if (L.gu_e_stride % 16 || L.down_e_stride % 16) throw std::runtime_error("expert cache: expert strides not in 16-byte units");
        const std::pair<size_t, size_t> s{L.gu_e_stride, L.down_e_stride};
        auto it = std::find(sizes.begin(), sizes.end(), s);
        if (it == sizes.end()) {
            if (sizes.size() == EC_POOLS) throw std::runtime_error("expert cache: more than " + std::to_string(EC_POOLS) + " expert sizes");
            sizes.push_back(s);
            it = sizes.end() - 1;
        }
        ec.pool_of[l] = (int) (it - sizes.begin());
    }
    ec.n_pools = (int) sizes.size();
    if (arena_score) {   // the largest pool by bytes
        size_t most = 0;
        for (int p = 0; p < ec.n_pools; ++p) {
            size_t b = 0;
            for (int l = 0; l < NL; ++l) b += ec.pool_of[l] == p ? (size_t) NEXP * (sizes[(size_t) p].first + sizes[(size_t) p].second) : 0;
            if (b > most) most = b, ec.arena_pool = p;
        }
    }
    std::vector<int> owner, slot_of((size_t) NL * NEXP, -1);
    for (int p = 0; p < ec.n_pools; ++p) {
        ec.s0[p] = (int) owner.size();
        for (int l = 0; l < NL; ++l)
            if (ec.pool_of[l] == p)
                for (int e = 0; e < NEXP; ++e)
                    if (res[(size_t) l][(size_t) e]) owner.push_back(l * NEXP + e);
        if (p == ec.arena_pool)
            std::stable_sort(owner.begin() + ec.s0[p], owner.end(),
                             [&](int a, int b) { return (*arena_score)[(size_t) a] < (*arena_score)[(size_t) b]; });
        for (int s = ec.s0[p]; s < (int) owner.size(); ++s) slot_of[(size_t) owner[(size_t) s]] = s;
        ec.n[p] = (int) owner.size() - ec.s0[p];
        if (ec.n[p] < EXPERT_WINDOW_SLOTS)
            throw std::runtime_error("expert cache: pool " + std::to_string(p) + " has " + std::to_string(ec.n[p]) + " slots, a window needs " +
                                     std::to_string(EXPERT_WINDOW_SLOTS) + " (fewer experts in RAM)");
        ec.dn_off[p] = sizes[(size_t) p].first;
        ec.slot_bytes[p] = sizes[(size_t) p].first + sizes[(size_t) p].second;
    }
    ec.n_slots = (int) owner.size();
    ec.arena_full = arena_score && ec.n_slots == NL * NEXP;
    c.ec_owner0 = std::move(owner);
    c.ec_slot0 = std::move(slot_of);
}

struct Up {
    CardW& c;
    Store* store = nullptr;               // the lab's holder: the shared memory instead of cudaMalloc / cudaHostAlloc
    std::vector<void*>* track = nullptr;  // a worker placing its experts: what it allocates (Model::free_experts)
    HostPinArena* pin_arena = nullptr;
    int card_idx = 0;
    bool host_q8s = host_q8s_convert_enabled();
    PinnedStage q8s_stage{};
    template <typename T> T* alloc_dev(size_t bytes) {
        void* d = nullptr;
        if (store) d = store->dev(c.dev, bytes);
        else ck(cudaMalloc(&d, bytes), "cudaMalloc");
        if (track) track->push_back(d);
        c.bytes += bytes;
        return (T*) d;
    }
    template <typename T> T* put(const void* host, size_t bytes) {
        T* d = alloc_dev<T>(bytes);
        ck(cudaMemcpy(d, host, bytes, cudaMemcpyDefault), "upload");
        return d;
    }
    template <typename T> T* put_async(const void* pinned_host, size_t bytes, cudaStream_t st) {
        T* d = alloc_dev<T>(bytes);
        const cudaMemcpyKind kind = q8s_stage.pinned ? cudaMemcpyHostToDevice : cudaMemcpyDefault;
        ck(cudaMemcpyAsync(d, pinned_host, bytes, kind, st), "async upload");
        return d;
    }
    void stage_q8s_buffers(size_t nblk, int8_t*& q_out, uint16_t*& d_out) {
        const size_t q_bytes = nblk * 32;
        const size_t d_off = (q_bytes + 15) & ~(size_t) 15;
        uint8_t* base = q8s_stage.ensure(d_off + nblk * 2);
        q_out = reinterpret_cast<int8_t*>(base);
        d_out = reinterpret_cast<uint16_t*>(base + d_off);
    }
    Q8S upload_staged_q8s(const int8_t* q_host, const uint16_t* d_host, size_t nblk) {
        Q8S s;
        const cudaMemcpyKind kind = q8s_stage.pinned ? cudaMemcpyHostToDevice : cudaMemcpyDefault;
        s.q = alloc_dev<int8_t>(nblk * 32);
        ck(cudaMemcpy(s.q, q_host, nblk * 32, kind), "upload q8s.q");
        s.d = alloc_dev<uint16_t>(nblk * 2);
        ck(cudaMemcpy(s.d, d_host, nblk * 2, kind), "upload q8s.d");
        return s;
    }
    // a norm or small weight as the window reads it: exactly n floats (F32 as-is, F16/BF16 widened to F32).
    // A tensor of another width would feed garbage rows silently; the whole tensor must match.
    float* f32(const Tensor& t, size_t n) {
        if (t.type == T_F32) {
            if (t.nbytes != n * 4)
                throw std::runtime_error(t.name + " holds " + std::to_string(t.nbytes / 4) + " floats, not the " + std::to_string(n) +
                                         " the window reads it at");
            return put<float>(t.data, t.nbytes);
        }
        if (t.type == T_F16 || t.type == T_BF16) {
            if (t.nbytes != n * 2)
                throw std::runtime_error(t.name + " holds " + std::to_string(t.nbytes / 2) + " values, not the " + std::to_string(n) +
                                         " the window reads it at");
            std::vector<float> h(n);
            const uint16_t* s = reinterpret_cast<const uint16_t*>(t.data);
            if (t.type == T_F16) {
                for (size_t i = 0; i < n; ++i) h[i] = f16_to_f32(s[i]);
            } else {
                for (size_t i = 0; i < n; ++i) {
                    const uint32_t u = (uint32_t) s[i] << 16;
                    std::memcpy(&h[i], &u, 4);
                }
            }
            return put<float>(h.data(), h.size() * 4);
        }
        throw std::runtime_error(t.name + " is not F32, F16 or BF16");
    }
    struct ExpertBuf {
        uint8_t* hp = nullptr;
        char* dp = nullptr;
    };
    // where a tensor's routed experts are assembled: with an ExpertCache (host_of) their mapped page-locked host copy
    // (sub-allocated from lazy slabs when FNX_PIN_SLAB_MIB > 0), else tmp
    ExpertBuf expert_buf(size_t bytes, const char** host_of, std::vector<uint8_t>& tmp) {
        if (!host_of) {
            tmp.resize(bytes);
            return {tmp.data(), nullptr};
        }
        if (store) {
            void* hp = store->host(c.dev, bytes);
            c.host_bytes += bytes;
            return {(uint8_t*) hp, (char*) hp};
        }
        if (pin_arena) {
            char* dp = nullptr;
            uint8_t* hp = pin_arena->take(card_idx, bytes, &dp);
            c.host_bytes += bytes;
            return {hp, dp};
        }
        void* hp = nullptr;
        const cudaError_t err = cudaHostAlloc(&hp, bytes, cudaHostAllocMapped);
        if (err != cudaSuccess)
            throw std::runtime_error("place: " + std::to_string(bytes >> 20) + " MiB of page-locked host memory for experts: " +
                                     cudaGetErrorString(err));
        void* dp = nullptr;
        ck(cudaHostGetDevicePointer(&dp, hp, 0), "place: mapped pointer");
        c.host_bytes += bytes;
        return {(uint8_t*) hp, (char*) dp};
    }
    // routed experts (eb from expert_buf: every expert's matrix, stride bytes apart): to VRAM at p, or with an
    // ExpertCache each one's address in host_of (the layer's row of the card's host addresses)
    void place(DW& w, const ExpertBuf& eb, size_t bytes, size_t stride, const char** host_of) {
        if (!host_of) {
            w.p = put<uint8_t>(eb.hp, bytes);
            return;
        }
        for (size_t e = 0; e < bytes / stride; ++e) host_of[e] = eb.dp + e * stride;
    }
    // the card's ExpertCache: a slot for each resident expert (res) in its size's pool, filled from its host copy; the
    // layers' tables. With arena_score (FNX_ARENA) the largest pool's slots go coldest first and are neither allocated
    // nor filled here: the engine puts them in its arena (Engine::arena_fill); until then its experts point at RAM
    void expert_cache(const std::vector<std::vector<char>>& res, const std::vector<const char*>& hgu, const std::vector<const char*>& hdn,
                      const std::vector<double>* arena_score, bool async_dma = true) {
        plan_expert_cache(c, res, arena_score);
        ExpertCache& ec = c.ec;
        for (int p = 0; p < ec.n_pools; ++p) {
            if (p == ec.arena_pool) continue;
            ck(cudaMalloc(&ec.pool[p], (size_t) ec.n[p] * ec.slot_bytes[p]), "expert cache: slots");
            if (track) track->push_back(ec.pool[p]);
            c.bytes += (size_t) ec.n[p] * ec.slot_bytes[p];
        }
        std::vector<const char*> epg(hgu), epd(hdn);
        if (!async_dma) {
            for (int s = 0; s < ec.n_slots; ++s) {
                const int i = c.ec_owner0[(size_t) s], p = ec.pool_of[i / NEXP];
                if (p == ec.arena_pool) continue;
                const LayerW& L = c.L[(size_t) (i / NEXP)];
                char* at = ec.pool[p] + (size_t) (s - ec.s0[p]) * ec.slot_bytes[p];
                ck(cudaMemcpy(at, hgu[(size_t) i], L.gu_e_stride, cudaMemcpyDefault), "expert cache: fill");
                ck(cudaMemcpy(at + ec.dn_off[p], hdn[(size_t) i], L.down_e_stride, cudaMemcpyDefault), "expert cache: fill");
                epg[(size_t) i] = at;
                epd[(size_t) i] = at + ec.dn_off[p];
            }
            ec.ep_gu = put<const char*>(epg.data(), epg.size() * sizeof(char*));
            ec.ep_dn = put<const char*>(epd.data(), epd.size() * sizeof(char*));
            ec.host_gu = put<const char*>(hgu.data(), hgu.size() * sizeof(char*));
            ec.host_dn = put<const char*>(hdn.data(), hdn.size() * sizeof(char*));
            c.ec_host_gu = hgu;
            c.ec_host_dn = hdn;
            ec.slot_of = put<int>(c.ec_slot0.data(), c.ec_slot0.size() * sizeof(int));
            ec.owner = put<int>(c.ec_owner0.data(), c.ec_owner0.size() * sizeof(int));
            const std::vector<unsigned char> ref((size_t) ec.n_slots, 0);
            ec.ref = put<unsigned char>(ref.data(), ref.size());
            ec.hand = put<int>(ec.s0, sizeof ec.s0);
            const int none[EC_POOLS] = {};
            ec.lent = put<int>(none, sizeof none);
        } else {
            StreamGuard sg;
            ck(cudaStreamCreateWithFlags(&sg.st, cudaStreamNonBlocking), "expert cache: stream");
            std::vector<const char*> cpu_gu(NL), cpu_dn(NL);
            std::vector<cudaMemcpyKind> kind_gu(NL), kind_dn(NL);
            for (int l = 0; l < NL; ++l) {
                resolve_host_copy_ptr(hgu[(size_t) l * NEXP], cpu_gu[(size_t) l], kind_gu[(size_t) l]);
                resolve_host_copy_ptr(hdn[(size_t) l * NEXP], cpu_dn[(size_t) l], kind_dn[(size_t) l]);
            }
            for (int s = 0; s < ec.n_slots; ++s) {
                const int i = c.ec_owner0[(size_t) s], l = i / NEXP, e = i % NEXP, p = ec.pool_of[l];
                if (p == ec.arena_pool) continue;
                const LayerW& L = c.L[(size_t) l];
                char* at = ec.pool[p] + (size_t) (s - ec.s0[p]) * ec.slot_bytes[p];
                ck(cudaMemcpyAsync(at, cpu_gu[(size_t) l] + (size_t) e * L.gu_e_stride, L.gu_e_stride, kind_gu[(size_t) l], sg.st),
                   "expert cache: async fill");
                ck(cudaMemcpyAsync(at + ec.dn_off[p], cpu_dn[(size_t) l] + (size_t) e * L.down_e_stride, L.down_e_stride, kind_dn[(size_t) l], sg.st),
                   "expert cache: async fill");
                epg[(size_t) i] = at;
                epd[(size_t) i] = at + ec.dn_off[p];
            }
            c.ec_host_gu = hgu;
            c.ec_host_dn = hdn;
            // Pack all 9 metadata tables into the pinned stage buffer for batched async DMA upload on the same stream.
            auto align16 = [](size_t x) { return (x + 15) & ~(size_t) 15; };
            const size_t sz_ptr = epg.size() * sizeof(char*);
            const size_t sz_slot = c.ec_slot0.size() * sizeof(int);
            const size_t sz_own = c.ec_owner0.size() * sizeof(int);
            const size_t sz_ref = (size_t) ec.n_slots;
            const size_t sz_pools = sizeof ec.s0;
            size_t off = 0;
            const size_t o_epg = off; off += align16(sz_ptr);
            const size_t o_epd = off; off += align16(sz_ptr);
            const size_t o_hgu = off; off += align16(sz_ptr);
            const size_t o_hdn = off; off += align16(sz_ptr);
            const size_t o_slt = off; off += align16(sz_slot);
            const size_t o_own = off; off += align16(sz_own);
            const size_t o_ref = off; off += align16(sz_ref);
            const size_t o_hnd = off; off += align16(sz_pools);
            const size_t o_lnt = off; off += align16(sz_pools);
            uint8_t* stg = q8s_stage.ensure(off);
            std::memcpy(stg + o_epg, epg.data(), sz_ptr);
            std::memcpy(stg + o_epd, epd.data(), sz_ptr);
            std::memcpy(stg + o_hgu, hgu.data(), sz_ptr);
            std::memcpy(stg + o_hdn, hdn.data(), sz_ptr);
            std::memcpy(stg + o_slt, c.ec_slot0.data(), sz_slot);
            std::memcpy(stg + o_own, c.ec_owner0.data(), sz_own);
            if (sz_ref) std::memset(stg + o_ref, 0, sz_ref);
            std::memcpy(stg + o_hnd, ec.s0, sz_pools);
            std::memset(stg + o_lnt, 0, sz_pools);
            ec.ep_gu = put_async<const char*>(stg + o_epg, sz_ptr, sg.st);
            ec.ep_dn = put_async<const char*>(stg + o_epd, sz_ptr, sg.st);
            ec.host_gu = put_async<const char*>(stg + o_hgu, sz_ptr, sg.st);
            ec.host_dn = put_async<const char*>(stg + o_hdn, sz_ptr, sg.st);
            ec.slot_of = put_async<int>(stg + o_slt, sz_slot, sg.st);
            ec.owner = put_async<int>(stg + o_own, sz_own, sg.st);
            ec.ref = put_async<unsigned char>(stg + o_ref, sz_ref, sg.st);
            ec.hand = put_async<int>(stg + o_hnd, sz_pools, sg.st);
            ec.lent = put_async<int>(stg + o_lnt, sz_pools, sg.st);
            ck(cudaStreamSynchronize(sg.st), "expert cache: async sync");
        }
        for (int l = 0; l < NL; ++l) {
            c.L[(size_t) l].gu_e.ep = ec.ep_gu + (size_t) l * NEXP;
            c.L[(size_t) l].down_e.ep = ec.ep_dn + (size_t) l * NEXP;
        }
    }
    // row r of t (counting every matrix's rows, in order), which must be one of its rows: a row list made from the model's
    // geometry would otherwise read the next tensor's bytes from the mapping when a GGUF's tensor is shorter than it
    static const uint8_t* row_of(const Tensor& t, int r, size_t row_bytes) {
        if (r < 0 || r >= t.nrows())
            throw std::runtime_error(t.name + ": row " + std::to_string(r) + " asked for, it has " + std::to_string(t.nrows()));
        return t.data + (size_t) r * row_bytes;
    }
    // rows `rows` of a 2-D F32 tensor (ne1 indexes rows)
    float* f32_rows(const Tensor& t, const std::vector<int>& rows, size_t row_floats) {
        if (t.type != T_F32) throw std::runtime_error(t.name + " is not F32");
        if ((size_t) t.ne[0] != row_floats)
            throw std::runtime_error(t.name + " is " + std::to_string(t.ne[0]) + " floats a row, not the " + std::to_string(row_floats) +
                                     " its reader takes");
        std::vector<float> h(rows.size() * (size_t) t.ne[0]);
        for (size_t i = 0; i < rows.size(); ++i)
            std::memcpy(&h[i * t.ne[0]], row_of(t, rows[i], (size_t) t.ne[0] * 4), (size_t) t.ne[0] * 4);
        return put<float>(h.data(), h.size() * 4);
    }
    // Q8_0 -> bf16, the whole tensor; F32 -> bf16 likewise
    uint16_t* bf16(const Tensor& t) {
        const size_t n = (size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
        std::vector<uint16_t> h(n);
        if (t.type == T_F32) {
            const float* f = (const float*) t.data;
            for (size_t i = 0; i < n; ++i) h[i] = f32_to_bf16(f[i]);
        } else if (t.type == T_Q8_0) {
            for (size_t b = 0; b < n / 32; ++b) {
                const uint8_t* blk = t.data + b * 34;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                const float d = f16_to_f32(dh);
                for (int j = 0; j < 32; ++j) h[b * 32 + j] = f32_to_bf16(d * (float) (int8_t) blk[2 + j]);
            }
        } else if (t.type == T_BF16) {
            std::memcpy(h.data(), t.data, n * 2);
        } else {
            throw std::runtime_error(t.name + ": bf16 conversion supports F32, Q8_0 and BF16");
        }
        return put<uint16_t>(h.data(), h.size() * 2);
    }
    // a dense matrix for q8s_gemv: Q8_0 slices move to the split layout (other types, or Q8_0 already split on the host, stay as they are)
    DW dense(DW w) {
        if (w.type != T_Q8_0 || w.s.q != nullptr) return w;
        const size_t bytes = (size_t) w.n_out * w.row_bytes, nblk = bytes / 34;
        std::vector<uint8_t> h(bytes);
        ck(cudaMemcpy(h.data(), w.p, bytes, cudaMemcpyDeviceToHost), "dense: download");
        if (store) store->free_dev(c.dev, w.p, bytes);   // the upload just before: its room is used again
        else ck(cudaFree(w.p), "dense: free");
        if (track) track->erase(std::remove(track->begin(), track->end(), (void*) w.p), track->end());   // not freed twice
        c.bytes -= bytes;
        std::vector<int8_t> q(nblk * 32);
        std::vector<uint16_t> d(nblk);
        for (size_t b = 0; b < nblk; ++b) {
            std::memcpy(&d[b], &h[b * 34], 2);
            std::memcpy(&q[b * 32], &h[b * 34 + 2], 32);
        }
        w.p = nullptr;
        w.s.q = put<int8_t>(q.data(), q.size());
        w.s.d = put<uint16_t>(d.data(), d.size() * 2);
        return w;
    }
    // bf16 values [n] as the split int8 layout (per 32 values: d = amax / 127, ggml's rounding)
    Q8S q8split_bf16(const uint16_t* v, size_t n) {
        std::vector<int8_t> q(n);
        std::vector<uint16_t> d(n / 32);
        for (size_t b = 0; b < n / 32; ++b) {
            float x[32], amax = 0.f;
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) v[b * 32 + j] << 16;
                std::memcpy(&x[j], &u, 4);
                amax = std::max(amax, std::fabs(x[j]));
            }
            const float dd = amax / 127.0f, id = dd > 0.f ? 1.0f / dd : 0.f;
            for (int j = 0; j < 32; ++j) q[b * 32 + j] = (int8_t) std::lround(x[j] * id);
            d[b] = f32_to_f16(dd);
        }
        Q8S s;
        s.q = put<int8_t>(q.data(), q.size());
        s.d = put<uint16_t>(d.data(), d.size() * 2);
        return s;
    }
    // a whole Q8_0 tensor as int8 values and f16 scales
    Q8S q8split(const Tensor& t) {
        if (t.type != T_Q8_0) throw std::runtime_error(t.name + ": q8split needs Q8_0");
        const size_t n = (size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]), nblk = n / 32;
        if (host_q8s) {
            int8_t* q = nullptr;
            uint16_t* d = nullptr;
            stage_q8s_buffers(nblk, q, d);
            conv::q8s_split_blocks(t.data, nblk, q, d);
            return upload_staged_q8s(q, d, nblk);
        }
        std::vector<int8_t> q(n);
        std::vector<uint16_t> d(nblk);
        for (size_t b = 0; b < nblk; ++b) {
            const uint8_t* blk = t.data + b * 34;
            std::memcpy(&d[b], blk, 2);
            std::memcpy(&q[b * 32], blk + 2, 32);
        }
        Q8S s;
        s.q = put<int8_t>(q.data(), q.size());
        s.d = put<uint16_t>(d.data(), d.size() * 2);
        return s;
    }
    Q8S hc_weight(const Tensor& t, int streams, int rows, int cols) {
        if (!c.hc_tp2) return q8split(t);
        if (t.type != T_Q8_0 || t.ne[0] != cols || t.ne[1] != streams * rows)
            throw std::runtime_error(t.name + ": unexpected HC weight shape or type");
        // Select complete quantization blocks before the only device upload.
        Tensor shard = t;
        shard.ne[1] /= 2;
        const size_t bytes = (size_t)(rows / 2) * t.row_bytes();
        std::vector<uint8_t> packed(streams * bytes);
        for (int stream = 0; stream < streams; ++stream)
            std::memcpy(packed.data() + stream * bytes, t.data + (2 * stream + c.dev) * bytes, bytes);
        shard.data = packed.data();
        shard.nbytes = packed.size();
        return q8split(shard);
    }
    // whole rows of a quantized 2-D tensor (or of matrix `mat` of a 3-D one)
    DW rows(const Tensor& t, const std::vector<int>& rows) {
        DW w;
        w.type = t.type;
        w.n_in = (int) t.ne[0];
        w.n_out = (int) rows.size();
        w.row_bytes = t.row_bytes();
        if (host_q8s && t.type == T_Q8_0) {
            const size_t nblk = (rows.size() * w.row_bytes) / 34;
            int8_t* q = nullptr;
            uint16_t* d = nullptr;
            stage_q8s_buffers(nblk, q, d);
            conv::q8s_pack_rows(t, rows, q, d);
            w.s = upload_staged_q8s(q, d, nblk);
            return w;
        }
        std::vector<uint8_t> h(rows.size() * w.row_bytes);
        for (size_t i = 0; i < rows.size(); ++i) std::memcpy(&h[i * w.row_bytes], row_of(t, rows[i], w.row_bytes), w.row_bytes);
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
    DW draft_head(const Tensor& t, const std::vector<int>& ids) {
        if (t.type == T_Q8_0) return dense(rows(t, ids));
        auto data = draft_head_rows(t, ids);
        DW w;
        w.type = T_Q8_0;
        w.n_in = int(t.ne[0]);
        w.n_out = int(ids.size());
        w.row_bytes = w.n_in / 32 * 34;
        Tensor head;
        head.type = T_Q8_0;
        head.ne[0] = w.n_in;
        head.ne[1] = w.n_out;
        head.data = data.data();
        w.s = q8split(head);
        return w;
    }
    // rows r1 of t1 then rows r2 of t2 (same type and row width), one matrix
    DW rows2(const Tensor& t1, const std::vector<int>& r1, const Tensor& t2, const std::vector<int>& r2) {
        if (t1.type != t2.type || t1.ne[0] != t2.ne[0]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
        DW w;
        w.type = t1.type;
        w.n_in = (int) t1.ne[0];
        w.n_out = (int) (r1.size() + r2.size());
        w.row_bytes = t1.row_bytes();
        if (host_q8s && t1.type == T_Q8_0) {
            const size_t nblk = ((size_t) w.n_out * w.row_bytes) / 34;
            int8_t* q = nullptr;
            uint16_t* d = nullptr;
            stage_q8s_buffers(nblk, q, d);
            conv::q8s_pack_rows2(t1, r1, t2, r2, q, d);
            w.s = upload_staged_q8s(q, d, nblk);
            return w;
        }
        std::vector<uint8_t> h((size_t) w.n_out * w.row_bytes);
        size_t o = 0;
        for (int r : r1) { std::memcpy(&h[o], row_of(t1, r, w.row_bytes), w.row_bytes); o += w.row_bytes; }
        for (int r : r2) { std::memcpy(&h[o], row_of(t2, r, w.row_bytes), w.row_bytes); o += w.row_bytes; }
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
#if FNX_27B
    // rows r1 of t1, r2 of t2, then r3 of t3, one matrix
    DW rows3(const Tensor& t1, const std::vector<int>& r1, const Tensor& t2, const std::vector<int>& r2, const Tensor& t3,
             const std::vector<int>& r3) {
        for (const Tensor* t : {&t2, &t3})
            if (t1.type != t->type || t1.ne[0] != t->ne[0]) throw std::runtime_error(t1.name + " and " + t->name + " do not stack");
        DW w;
        w.type = t1.type;
        w.n_in = (int) t1.ne[0];
        w.n_out = (int) (r1.size() + r2.size() + r3.size());
        w.row_bytes = t1.row_bytes();
        if (host_q8s && t1.type == T_Q8_0) {
            const size_t rblk = w.row_bytes / 34, nblk = (size_t) w.n_out * rblk;
            int8_t* q = nullptr;
            uint16_t* d = nullptr;
            stage_q8s_buffers(nblk, q, d);
            size_t off_rows = 0;
            for (const auto& [t, rs] : {std::pair{&t1, &r1}, std::pair{&t2, &r2}, std::pair{&t3, &r3}}) {
                conv::q8s_pack_rows(*t, *rs, q + off_rows * rblk * 32, d + off_rows * rblk);
                off_rows += rs->size();
            }
            w.s = upload_staged_q8s(q, d, nblk);
            return w;
        }
        std::vector<uint8_t> h((size_t) w.n_out * w.row_bytes);
        size_t o = 0;
        for (const auto& [t, rs] : {std::pair{&t1, &r1}, std::pair{&t2, &r2}, std::pair{&t3, &r3}})
            for (int r : *rs) { std::memcpy(&h[o], row_of(*t, r, w.row_bytes), w.row_bytes); o += w.row_bytes; }
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
#endif
    // rows `rows` of t1 then of t2 as f32 (F32 rows as they are, Q8_0 rows dequantized)
    float* f32_rows2(const Tensor& t1, const Tensor& t2, const std::vector<int>& rows, size_t row_floats) {
        std::vector<float> h;
        for (const Tensor* t : {&t1, &t2}) {
            const size_t n = (size_t) t->ne[0];
            if (n != row_floats)
                throw std::runtime_error(t->name + " is " + std::to_string(n) + " floats a row, not the " + std::to_string(row_floats) +
                                         " its reader takes");
            for (int r : rows) {
                if (t->type == T_F32) {
                    const float* row = (const float*) row_of(*t, r, n * 4);
                    h.insert(h.end(), row, row + n);
                } else if (t->type == T_Q8_0 && n % 32 == 0) {
                    const uint8_t* row = row_of(*t, r, t->row_bytes());
                    for (size_t b = 0; b < n / 32; ++b) {
                        uint16_t dh;
                        std::memcpy(&dh, row + b * 34, 2);
                        const float d = f16_to_f32(dh);
                        for (int j = 0; j < 32; ++j) h.push_back(d * (float) (int8_t) row[b * 34 + 2 + j]);
                    }
                } else {
                    throw std::runtime_error(t->name + " is neither F32 nor Q8_0");
                }
            }
        }
        return put<float>(h.data(), h.size() * 4);
    }
    // every row, keeping input blocks `blocks` (block indices along ne0) of each: a column slice
    DW cols(const Tensor& t, const std::vector<int>& blocks) {
        const TypeInfo ti = type_info(t.type);
        if (ti.block != 32 && ti.block != 64 && ti.block != 256) throw std::runtime_error(t.name + ": unsupported column block");
        const size_t step = ti.block / 32;
        std::vector<int> selected;
        for (size_t i = 0; i < blocks.size(); i += step) {
            if (i + step > blocks.size() || blocks[i] % step)
                throw std::runtime_error(t.name + ": unaligned column slice");
            for (size_t j = 1; j < step; ++j)
                if (blocks[i+j] != blocks[i] + int(j)) throw std::runtime_error(t.name + ": split quant block");
            selected.push_back(blocks[i] / int(step));
        }
        DW w;
        w.type = t.type;
        w.n_in = (int) selected.size() * ti.block;
        w.n_out = (int) t.ne[1];
        w.row_bytes = selected.size() * ti.bytes;
        const size_t src_row = t.row_bytes();
        for (int b : selected)
            if (b < 0 || (size_t) (b + 1) * ti.bytes > src_row)
                throw std::runtime_error(t.name + ": block " + std::to_string(b) + " asked for, a row has " + std::to_string(src_row / ti.bytes));
        if (host_q8s && t.type == T_Q8_0) {
            const size_t nblk = (size_t) w.n_out * selected.size();
            int8_t* q = nullptr;
            uint16_t* d = nullptr;
            stage_q8s_buffers(nblk, q, d);
            conv::q8s_pack_cols(t, selected, q, d);
            w.s = upload_staged_q8s(q, d, nblk);
            return w;
        }
        std::vector<uint8_t> h((size_t) w.n_out * w.row_bytes);
        for (int r = 0; r < w.n_out; ++r)
            for (size_t b = 0; b < selected.size(); ++b)
                std::memcpy(&h[(size_t) r * w.row_bytes + b * ti.bytes], t.data + (size_t) r * src_row + (size_t) selected[b] * ti.bytes, ti.bytes);
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
    // per expert: rows [r0, r1) (gate / up), expert-major
    static void row_range(const Tensor& t, int r0, int r1) {
        if (r0 < 0 || r1 <= r0 || r1 > t.ne[1])
            throw std::runtime_error(t.name + ": rows [" + std::to_string(r0) + ", " + std::to_string(r1) + ") asked for, it has " +
                                     std::to_string(t.ne[1]) + " a matrix");
    }
    DW expert_rows(const Tensor& t, int r0, int r1, size_t& stride) {
        row_range(t, r0, r1);
        DW w;
        w.type = t.type;
        w.n_in = (int) t.ne[0];
        w.n_out = r1 - r0;
        w.row_bytes = t.row_bytes();
        stride = (size_t) w.n_out * w.row_bytes;
        const size_t src_mat = (size_t) t.ne[1] * w.row_bytes;
        std::vector<uint8_t> h((size_t) t.ne[2] * stride);
        for (int64_t e = 0; e < t.ne[2]; ++e) std::memcpy(&h[e * stride], t.data + e * src_mat + (size_t) r0 * w.row_bytes, stride);
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
    // per expert: rows [r0, r1) of t1 then of t2 (gate; up), expert-major
    DW expert_rows2(const Tensor& t1, const Tensor& t2, int r0, int r1, size_t& stride, const char** host_of = nullptr) {
        if (t1.type != t2.type || t1.ne[0] != t2.ne[0] || t1.ne[2] != t2.ne[2]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
        row_range(t1, r0, r1);
        row_range(t2, r0, r1);
        DW w;
        w.type = t1.type;
        w.n_in = (int) t1.ne[0];
        w.n_out = 2 * (r1 - r0);
        w.row_bytes = t1.row_bytes();
        stride = (size_t) w.n_out * w.row_bytes;
        const size_t half = (size_t) (r1 - r0) * w.row_bytes, src_mat = (size_t) t1.ne[1] * w.row_bytes;
        std::vector<uint8_t> tmp;
        const size_t bytes = (size_t) t1.ne[2] * stride;
        const ExpertBuf eb = expert_buf(bytes, host_of, tmp);
        uint8_t* h = eb.hp;
        for (int64_t e = 0; e < t1.ne[2]; ++e) {
            std::memcpy(&h[e * stride], t1.data + e * src_mat + (size_t) r0 * w.row_bytes, half);
            std::memcpy(&h[e * stride + half], t2.data + e * src_mat + (size_t) r0 * w.row_bytes, half);
        }
        place(w, eb, bytes, stride, host_of);
        return w;
    }
    // f32 tensors' rows one after another
    float* f32_cat(const Tensor& t1, const Tensor& t2, size_t row_floats) {
        if (t1.type != T_F32 || t2.type != T_F32 || t1.ne[0] != t2.ne[0]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
        if ((size_t) t1.ne[0] != row_floats)
            throw std::runtime_error(t1.name + " is " + std::to_string(t1.ne[0]) + " floats a row, not the " + std::to_string(row_floats) +
                                     " its reader takes");
        std::vector<float> h((const float*) t1.data, (const float*) t1.data + t1.ne[0] * t1.ne[1]);
        h.insert(h.end(), (const float*) t2.data, (const float*) t2.data + t2.ne[0] * t2.ne[1]);
        return put<float>(h.data(), h.size() * 4);
    }
    // per expert: every row, input columns [c0, c1) along ne0, aligned to the tensor's block size (e.g. 32 or 256)
    DW expert_cols(const Tensor& t, int c0, int c1, size_t& stride, const char** host_of = nullptr) {
        const TypeInfo ti = type_info(t.type);
        if (c0 < 0 || c1 <= c0 || c0 % ti.block || c1 % ti.block)
            throw std::runtime_error(t.name + ": sliced by columns [" + std::to_string(c0) + ", " + std::to_string(c1) +
                                     "), which must be multiples of its " + std::to_string(ti.block) + "-value block");
        const int b0 = c0 / ti.block, b1 = c1 / ti.block;
        DW w;
        w.type = t.type;
        w.n_in = c1 - c0;
        w.n_out = (int) t.ne[1];
        w.row_bytes = (size_t) (b1 - b0) * ti.bytes;
        stride = (size_t) w.n_out * w.row_bytes;
        const size_t src_row = t.row_bytes(), src_mat = (size_t) t.ne[1] * src_row;
        if ((size_t) b1 * ti.bytes > src_row)
            throw std::runtime_error(t.name + ": blocks [" + std::to_string(b0) + ", " + std::to_string(b1) + ") asked for, a row has " +
                                     std::to_string(src_row / ti.bytes));
        std::vector<uint8_t> tmp;
        const size_t bytes = (size_t) t.ne[2] * stride;
        const ExpertBuf eb = expert_buf(bytes, host_of, tmp);
        uint8_t* h = eb.hp;
        for (int64_t e = 0; e < t.ne[2]; ++e)
            for (int r = 0; r < w.n_out; ++r)
                std::memcpy(&h[e * stride + (size_t) r * w.row_bytes], t.data + e * src_mat + (size_t) r * src_row + (size_t) b0 * ti.bytes, w.row_bytes);
        place(w, eb, bytes, stride, host_of);
        return w;
    }
};

std::vector<int> range(int a, int b) {
    std::vector<int> v;
    for (int i = a; i < b; ++i) v.push_back(i);
    return v;
}

#if FNX_27B
// The 27B's layers on a card, from load_card's channel lists: the recurrent layers as Flash-Next's; attention split by
// heads (K/V too: each card keeps its own heads' cache, src/s27_attn.cuh), q | gate, K and V stacked in one matrix;
// the dense FFN by FF width; then the head, and the draft layer (blk.NL, stage group NL + 1). Every matrix q8s reads
// is Q8_0: the 27B's path has no other matvec
void load_layers_27b(Stager& st, CardW& c, Up& up, const std::vector<int>& conv_rows, const std::vector<int>& zrows,
                     const std::vector<int>& vblocks, const std::vector<int>& qrows, const std::vector<int>& kvrows,
                     const std::vector<int>& woblocks) {
    auto L = [&](int l, const char* s) -> const Tensor& { return st.t(l, "blk." + std::to_string(l) + "." + s); };
    const std::vector<int>& vheads = c.vheads;
    auto q8 = [](const DW& d, const std::string& what) {
        if (!d.s.q) throw std::runtime_error("27b: " + what + " is not Q8_0 (the 27B's matvecs read Q8_0 only)");
    };
    // the shape the window writes and reads it at (rows are the output stride; a wrong one would land at another)
    auto shape = [](const DW& d, int out, int in, const std::string& what) {
        if (d.n_out != out || d.n_in != in)
            throw std::runtime_error("27b: " + what + " is " + std::to_string(d.n_out) + " x " + std::to_string(d.n_in) + ", not " +
                                     std::to_string(out) + " x " + std::to_string(in));
    };
    const int ffs = c.fd1 - c.fd0, qkv = c.nq * 2 * HD + 2 * c.nkv * HD;
    auto attn = [&](LayerW& w, auto&& T) {
        w.wq = up.dense(up.rows3(T("attn_q.weight"), qrows, T("attn_k.weight"), kvrows, T("attn_v.weight"), kvrows));
        w.wo = up.dense(up.cols(T("attn_output.weight"), woblocks));
        w.q_norm = up.f32(T("attn_q_norm.weight"), HD);
        w.k_norm = up.f32(T("attn_k_norm.weight"), HD);
    };
    auto ffn = [&](LayerW& w, auto&& T) {
        w.attn_norm = up.f32(T("attn_norm.weight"), N);
        w.ffn_norm = up.f32(T("post_attention_norm.weight"), N);
        w.ffn_gu = up.dense(up.rows2(T("ffn_gate.weight"), range(c.fd0, c.fd1), T("ffn_up.weight"), range(c.fd0, c.fd1)));
        w.ffn_down = up.dense(up.cols(T("ffn_down.weight"), range(c.fd0 / 32, c.fd1 / 32)));
    };
    c.L.resize(NL);
    for (int l = 0; l < NL; ++l) {
        LayerW& w = c.L[l];
        auto T = [&](const char* s) -> const Tensor& { return L(l, s); };
        if (!is_attn(l)) {
            w.qkvz = up.dense(up.rows2(T("attn_qkv.weight"), conv_rows, T("attn_gate.weight"), zrows));
            w.ab = up.f32_rows2(T("ssm_alpha.weight"), T("ssm_beta.weight"), vheads, N);
            w.ssm_out = up.dense(up.cols(T("ssm_out.weight"), vblocks));
            w.conv = up.f32_rows(T("ssm_conv1d.weight"), conv_rows, 4);
            std::vector<float> a, dt;
            const size_t nh = (size_t) *std::max_element(vheads.begin(), vheads.end()) + 1;
            const float* af = f32_data(T("ssm_a"), nh);
            const float* df = f32_data(T("ssm_dt.bias"), nh);
            for (int h : vheads) { a.push_back(af[h]); dt.push_back(df[h]); }
            w.ssm_a = up.put<float>(a.data(), a.size() * 4);
            w.dt_bias = up.put<float>(dt.data(), dt.size() * 4);
            w.ssm_norm = up.f32(T("ssm_norm.weight"), HS);
            q8(w.qkvz, "layer " + std::to_string(l) + "'s qkv | gate"), q8(w.ssm_out, "layer " + std::to_string(l) + "'s ssm_out");
            shape(w.qkvz, c.conv_ch() + c.nv() * HS, N, "layer " + std::to_string(l) + "'s qkv | gate");
            shape(w.ssm_out, N, c.nv() * HS, "layer " + std::to_string(l) + "'s ssm_out");
        } else {
            attn(w, T);
            q8(w.wq, "layer " + std::to_string(l) + "'s q | k | v"), q8(w.wo, "layer " + std::to_string(l) + "'s attn_output");
            shape(w.wq, qkv, N, "layer " + std::to_string(l) + "'s q | k | v");
            shape(w.wo, N, c.nq * HD, "layer " + std::to_string(l) + "'s attn_output");
        }
        ffn(w, T);
        q8(w.ffn_gu, "layer " + std::to_string(l) + "'s gate | up"), q8(w.ffn_down, "layer " + std::to_string(l) + "'s down");
        shape(w.ffn_gu, 2 * ffs, N, "layer " + std::to_string(l) + "'s gate | up");
        shape(w.ffn_down, N, ffs, "layer " + std::to_string(l) + "'s down");
        st.done(l);
    }
    c.out_norm = up.f32(st.t(NL, "output_norm.weight"), N);
    c.out = up.dense(up.rows(st.t(NL, "output.weight"), range(c.v0, c.v1)));
    q8(c.out, "output.weight");
    shape(c.out, c.v1 - c.v0, N, "output.weight's rows");
    st.done(NL);
    {
        auto T = [&](const char* s) -> const Tensor& { return st.t(NL + 1, "blk." + std::to_string(NL) + "." + s); };
        attn(c.mtp, T);
        ffn(c.mtp, T);
        c.mtp_eh = up.dense(up.rows(T("nextn.eh_proj.weight"), range(0, N)));   // every card the whole of it
        c.mtp_enorm = up.f32(T("nextn.enorm.weight"), N);
        c.mtp_hnorm = up.f32(T("nextn.hnorm.weight"), N);
        c.mtp_head_norm = up.f32(T("nextn.shared_head_norm.weight"), N);
        for (const DW* d : {&c.mtp.wq, &c.mtp.wo, &c.mtp.ffn_gu, &c.mtp.ffn_down, &c.mtp_eh}) q8(*d, "a draft layer matrix");
        shape(c.mtp.wq, qkv, N, "the draft layer's q | k | v");
        shape(c.mtp.wo, N, c.nq * HD, "the draft layer's attn_output");
        shape(c.mtp.ffn_gu, 2 * ffs, N, "the draft layer's gate | up");
        shape(c.mtp.ffn_down, N, ffs, "the draft layer's down");
        shape(c.mtp_eh, N, 2 * N, "the draft layer's eh_proj");
        st.done(NL + 1);
    }
}
#endif

#if !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75 && !FNX_HIP
}  // namespace

// Loaded trunk weights, including HC, shared FFN and the output head.
// Excludes routed experts, vmap, KV, scratch, allocator overhead and draft.
// Use the descriptors (also restored by the holder), never process globals.
static size_t dense_account(const CardW& c, bool savings) {
    size_t bytes = 0;
    auto add = [&](const DW& w) {
        if (!w.p && !w.s.q) return;
        const bool packed = w.p && w.s.d && !w.s.q;
        const size_t prefix = packed ? uintptr_t(w.p)-uintptr_t(w.s.d) : 0;
        const size_t actual = prefix+size_t(w.n_out)*w.row_bytes;
        const size_t baseline = size_t(w.n_out)*w.n_in/32*34;
        if (!savings) bytes += actual;
        else if (packed && baseline > actual) bytes += baseline-actual;
    };
    auto floats = [&](const void* p, size_t n, size_t width=4) {
        if (!savings && p) bytes += n*width;
    };
    auto hc = [&](const Q8S& s) { floats(s.q, size_t(D)*LR/(c.hc_tp2 ? 2 : 1)/32, 34); };
    for (const LayerW& w : c.L) {
        for (auto d : {&w.qkvz,&w.qkv,&w.z,&w.ssm_out,&w.wq,&w.wk,&w.wv,&w.wo,&w.sh_gu,&w.sh_down}) add(*d);
        if (savings) continue;
        for (int h=0; h<2; ++h) {
            hc(w.hc_down[h]); hc(w.hc_up[h]);
            floats(w.hc_norm[h],D); floats(w.hc_inj[h],size_t(HC)*D,2);
        }
        floats(w.router,(NEXP+1)*N);
        floats(w.ab,2*c.nv()*N); floats(w.conv,4*c.conv_ch());
        floats(w.ssm_a,c.nv()); floats(w.dt_bias,c.nv()); floats(w.ssm_norm,HS);
        floats(w.q_norm,HD); floats(w.k_norm,HD);
        floats(w.idx_wq,N*QSA_HEADS*QSA_KEY,2); floats(w.idx_wk,N*QSA_KEY,2);
        floats(w.idx_qn,QSA_KEY); floats(w.idx_kn,QSA_KEY);
    }
    add(c.out); add(c.ple_key); add(c.ple_value);
    hc(c.head_down); hc(c.head_up); floats(c.head_norm,D);
    floats(c.ple_norm_key,D); floats(c.ple_norm_query,D); floats(c.ple_norm_conv,D); floats(c.ple_conv,4*D);
    return bytes;
}
size_t dense_vram_bytes(const CardW& card) { return dense_account(card,false); }

// Apply once to a Q8-based estimate only. cudaMemGetInfo after loading
// already reflects the savings. Never reduce the prefill staging reserve.
size_t dense_residency_credit(const CardW& card) {
    return env_flag("FNX_DENSE_RESIDENCY_AUTO") ? dense_account(card,true) : 0;
}
bool dense_compact_wired();

namespace {
#endif

// The tensors come from st: group l is layer l's, group NL the output head's (stage_groups); each group is given back
// once this card is through with it.
// host_experts: every routed expert to a host copy (an ExpertCache, or the lab's holder); store: the holder's shared memory
void load_card(Stager& st, CardW& c, int card_idx, const std::vector<std::vector<char>>& resident, const std::vector<double>* arena_score,
               Store* store, HostPinArena* pin_arena, bool host_experts, bool defer_experts) {
    ck(cudaSetDevice(c.dev), "cudaSetDevice");
    Up up{c, store, nullptr, pin_arena, card_idx};
    auto L = [&](int l, const char* s) -> const Tensor& { return st.t(l, "blk." + std::to_string(l) + "." + s); };
    // recurrent channel lists: q, k for this card's key heads; v for its value heads (s * NKH + k)
    std::vector<int> qch, kch, vch, vblocks;
    const std::vector<int>& vheads = c.vheads;
    for (int k = c.k0; k < c.k0 + c.nk; ++k)
        for (int i = 0; i < HS; ++i) { qch.push_back(k * HS + i); kch.push_back(NKH * HS + k * HS + i); }
    {
        std::vector<int> vmap;
        std::vector<bool> seen(c.nk, false);
        for (int h : vheads) {
            const int kl = h % NKH - c.k0;
            if (kl < 0 || kl >= c.nk) throw std::runtime_error("fnx: a value head whose key head is not on its card");
            vmap.push_back(kl | (seen[kl] ? 0 : 1 << 8));
            seen[kl] = true;
            for (int i = 0; i < HS; ++i) vch.push_back(2 * NKH * HS + h * HS + i);
            for (int b = 0; b < HS / 32; ++b) vblocks.push_back(h * HS / 32 + b);
        }
        for (int kl = 0; kl < c.nk; ++kl)
            if (!seen[kl]) throw std::runtime_error("fnx: a key head with no value head on its card");
        c.vmap = up.put<int>(vmap.data(), vmap.size() * 4);
    }
    std::vector<int> conv_rows = qch;
    conv_rows.insert(conv_rows.end(), kch.begin(), kch.end());
    conv_rows.insert(conv_rows.end(), vch.begin(), vch.end());
    std::vector<int> zrows;
    for (int ch : vch) zrows.push_back(ch - 2 * NKH * HS);
    // attention rows: q heads (q + gate, 2 * HD rows each), KV heads; wo input blocks of the q heads
    std::vector<int> qrows, kvrows, woblocks;
    for (int h = c.q0; h < c.q0 + c.nq; ++h) {
        for (int i = 0; i < 2 * HD; ++i) qrows.push_back(h * 2 * HD + i);
        for (int b = 0; b < HD / 32; ++b) woblocks.push_back(h * HD / 32 + b);
    }
    for (int h = c.kv0; h < c.kv0 + c.nkv; ++h)
        for (int i = 0; i < HD; ++i) kvrows.push_back(h * HD + i);
#if FNX_27B
    (void) resident, (void) arena_score, (void) host_experts, (void) defer_experts;
    load_layers_27b(st, c, up, conv_rows, zrows, vblocks, qrows, kvrows, woblocks);
    return;
#endif
    auto projection = [&](const Tensor& t, const std::vector<int>& indices, bool columns=false,
                          const Tensor* other=nullptr, const std::vector<int>* tail=nullptr) {
        auto legacy = [&](const Tensor& a, const Tensor* b) {
            if (b) return up.dense(up.rows2(a,indices,*b,*tail));
            return up.dense(columns ? up.cols(a,indices) : up.rows(a,indices));
        };
#if !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75 && !FNX_HIP
        const auto mode = conv::dense_mode(t.type);
        if (mode != conv::DenseMode::off) {
            if (!dense_compact_wired()) throw std::runtime_error("fnx: compact dense dispatch not linked");
            const int cols = columns ? int(indices.size())*32 : int(t.ne[0]);
            const int rows = columns ? int(t.ne[1]) : int(indices.size()+(tail ? tail->size() : 0));
            conv::DensePack pack(t.type,cols,mode);
            pack.data.reserve(rows*pack.stride);
            if (pack.slice(t,indices,columns) && (!other || pack.slice(*other,*tail,false)) &&
                pack.bytes() < size_t(rows)*cols/32*34) {
                // A single allocation. s.q stays null (dispatch via native DW).
                // s.d marks the allocation base; p follows the dictionary,
                // equal to s.d for native codes. Both relocate with the holder.
                const size_t prefix = pack.prefix();
                pack.tables.resize(prefix);
                pack.tables.insert(pack.tables.end(),pack.data.begin(),pack.data.end());
                auto* base = up.put<uint8_t>(pack.tables.data(),pack.tables.size());
                DW w{base+prefix,t.type,cols,rows,pack.stride};
                w.s.d = reinterpret_cast<uint16_t*>(base);
                return w;
            }
            Tensor a=t, b;
            std::vector<uint8_t> qa, qb;
            conv::convert(a,T_Q8_0,qa);
            if (other) { b=*other; conv::convert(b,T_Q8_0,qb); }
            return legacy(a,other ? &b : nullptr);
        }
#endif
        return legacy(t,other);
    };
    // the K/V cache is split by position: every card projects q for every head and k/v for both KV heads
    std::vector<int> qrows_all, kvrows_all;
    for (int i = 0; i < NQH * 2 * HD; ++i) qrows_all.push_back(i);
    for (int i = 0; i < NKVH * HD; ++i) kvrows_all.push_back(i);
    c.L.resize(NL);
    std::vector<const char*> hgu(host_experts ? (size_t) NL * NEXP : 0), hdn(hgu.size());   // the experts' host copies
    for (int l = 0; l < NL; ++l) {
        LayerW& w = c.L[l];
        const char** hg = host_experts ? hgu.data() + (size_t) l * NEXP : nullptr;
        const char** hd = host_experts ? hdn.data() + (size_t) l * NEXP : nullptr;
        const char* hp[2] = {"hc_attn_", "hc_ffn_"};
        for (int h = 0; h < 2; ++h) {
            w.hc_norm[h] = up.f32(L(l, (std::string(hp[h]) + "norm.weight").c_str()), D);
            w.hc_down[h] = up.hc_weight(L(l, (std::string(hp[h]) + "down.weight").c_str()), 1, LR, D);
            w.hc_up[h] = up.hc_weight(L(l, (std::string(hp[h]) + "up.weight").c_str()), HC, N, LR);
            w.hc_inj[h] = up.bf16(L(l, (std::string(hp[h]) + "inject.weight").c_str()));
        }
        const Tensor& gi = L(l, "ffn_gate_inp.weight");
        const Tensor& gs = L(l, "ffn_gate_inp_shexp.weight");
        if (gi.ne[1] != NEXP || gs.ne[1] != 1)
            throw std::runtime_error("fnx: " + gi.name + " holds " + std::to_string(gi.ne[1]) + " rows and " + gs.name + " " +
                                     std::to_string(gs.ne[1]) + ", not the " + std::to_string(NEXP) +
                                     " gate rows and 1 shared row k_router_route reads");
        w.router = up.f32_cat(gi, gs, N);
        if (!is_attn(l)) {
            const auto &qkv = L(l, "attn_qkv.weight"), &gate = L(l, "attn_gate.weight");
            if (qkv.type == gate.type) w.qkvz = projection(qkv,conv_rows,false,&gate,&zrows);
            else {
                w.qkv = projection(qkv,conv_rows);
                w.z = projection(gate,zrows);
            }
            w.ab = up.f32_rows2(L(l, "ssm_alpha.weight"), L(l, "ssm_beta.weight"), vheads, N);
            w.ssm_out = projection(L(l, "ssm_out.weight"),vblocks,true);
            w.conv = up.f32_rows(L(l, "ssm_conv1d.weight"), conv_rows, 4);
            std::vector<float> a, dt;
            const size_t nh = (size_t) *std::max_element(vheads.begin(), vheads.end()) + 1;
            const float* af = f32_data(L(l, "ssm_a"), nh);
            const float* df = f32_data(L(l, "ssm_dt.bias"), nh);
            for (int h : vheads) { a.push_back(af[h]); dt.push_back(df[h]); }
            w.ssm_a = up.put<float>(a.data(), a.size() * 4);
            w.dt_bias = up.put<float>(dt.data(), dt.size() * 4);
            w.ssm_norm = up.f32(L(l, "ssm_norm.weight"), HS);
        } else {
            w.wq = projection(L(l, "attn_q.weight"),qrows_all);
            w.wk = projection(L(l, "attn_k.weight"),kvrows_all);
            w.wv = projection(L(l, "attn_v.weight"),kvrows_all);
            w.wo = projection(L(l, "attn_output.weight"),woblocks,true);
            w.q_norm = up.f32(L(l, "attn_q_norm.weight"), HD);
            w.k_norm = up.f32(L(l, "attn_k_norm.weight"), HD);
            const Tensor& iq = L(l, "indexer.q_proj.weight");
            const Tensor& ik = L(l, "indexer.k_proj.weight");
            if (iq.ne[1] != QSA_HEADS * QSA_KEY || iq.ne[0] != N || ik.ne[1] != QSA_KEY || ik.ne[0] != N)
                throw std::runtime_error("fnx: " + iq.name + " is " + std::to_string(iq.ne[0]) + " by " + std::to_string(iq.ne[1]) +
                                         " and " + ik.name + " is " + std::to_string(ik.ne[0]) + " by " + std::to_string(ik.ne[1]) +
                                         ", not the " + std::to_string(N) + " by " + std::to_string(QSA_HEADS * QSA_KEY) + " and " +
                                         std::to_string(N) + " by " + std::to_string(QSA_KEY) + " k_idx_proj reads");
            w.idx_wq = up.bf16(iq);
            w.idx_wk = up.bf16(ik);
            w.idx_qn = up.f32(L(l, "indexer.q_norm.weight"), QSA_KEY);
            w.idx_kn = up.f32(L(l, "indexer.k_norm.weight"), QSA_KEY);
        }
        w.gu_e = up.expert_rows2(L(l, "ffn_gate_exps.weight"), L(l, "ffn_up_exps.weight"), c.ff0, c.ff1, w.gu_e_stride, hg);
        w.down_e = up.expert_cols(L(l, "ffn_down_exps.weight"), c.ff0, c.ff1, w.down_e_stride, hd);
        w.sh_gu = up.dense(up.rows2(L(l, "ffn_gate_shexp.weight"), range(c.ff0, c.ff1), L(l, "ffn_up_shexp.weight"), range(c.ff0, c.ff1)));
        w.sh_down = up.dense(up.cols(L(l, "ffn_down_shexp.weight"), range(c.ff0 / 32, c.ff1 / 32)));
        if (!w.sh_gu.s.q || !w.sh_down.s.q) throw std::runtime_error("fnx: the shared expert is not Q8_0");
        if (l == PLE_LAYER) {
            const Tensor& pk = L(l, "ple_key.weight");
            const Tensor& pv = L(l, "ple_value.weight");
            // dense() reads N-wide xq rows and writes D-float rows into b->ple_key, N-float into b->ple_val
            if (pk.ne[0] != N || pk.ne[1] != D)
                throw std::runtime_error("fnx: " + pk.name + " is " + std::to_string(pk.ne[0]) + " by " + std::to_string(pk.ne[1]) +
                                         ", not the " + std::to_string(N) + " by " + std::to_string(D) + " its dense into the ple_key rows reads");
            if (pv.ne[0] != N || pv.ne[1] != N)
                throw std::runtime_error("fnx: " + pv.name + " is " + std::to_string(pv.ne[0]) + " by " + std::to_string(pv.ne[1]) +
                                         ", not the " + std::to_string(N) + " by " + std::to_string(N) + " its dense into the ple_val rows reads");
            c.ple_key = projection(pk, range(0, (int) pk.ne[1]));
            c.ple_value = projection(pv, range(0, (int) pv.ne[1]));
            c.ple_norm_key = up.f32(L(l, "ple_norm_key.weight"), D);
            c.ple_norm_query = up.f32(L(l, "ple_norm_query.weight"), D);
            c.ple_norm_conv = up.f32(L(l, "ple_norm_conv.weight"), D);
            const Tensor& pc = L(l, "ple_conv1d.weight");   // k_ple_conv reads w[ch * 4 + k]: 4 a row, D of them
            if (pc.ne[0] != 4 || pc.ne[1] != D)
                throw std::runtime_error("fnx: " + pc.name + " is " + std::to_string(pc.ne[0]) + " by " + std::to_string(pc.ne[1]) +
                                         ", not the 4 by " + std::to_string(D) + " k_ple_conv reads");
            c.ple_conv = up.f32(pc, 4 * D);
        }
        st.done(l);
    }
    c.head_norm = up.f32(st.t(NL, "output_hc_norm.weight"), D);
    c.head_down = up.hc_weight(st.t(NL, "output_hc_down.weight"), 1, LR, D);
    c.head_up = up.hc_weight(st.t(NL, "output_hc_up.weight"), HC, N, LR);
    c.out = up.dense(up.rows(st.t(NL, "output.weight"), range(c.v0, c.v1)));
    st.done(NL);
    if (!resident.empty()) {   // tracked, so the engine can place them again with more in RAM (Engine: VRAM short)
        if (defer_experts) {
            c.ec_host_gu = std::move(hgu);
            c.ec_host_dn = std::move(hdn);
            plan_expert_cache(c, resident, arena_score);
        } else {
            const size_t before = c.bytes;
            Up ue{c, store, &c.expert_mem};
            ue.expert_cache(resident, hgu, hdn, arena_score, false);
            c.expert_bytes = c.bytes - before;
        }
    } else if (host_experts) c.ec_host_gu = hgu, c.ec_host_dn = hdn;   // the holder: placed by a worker
}

// ---------------------------------------------------------------- the draft layer
// Strata's runtime files: dense.txt lines "name kind rows cols offset bytes" into dense.bin (kind q8_0 | bf16 | f32)
struct MtpFiles {
    std::map<std::string, Tensor> t;
    void* base = nullptr;
    size_t size = 0;
#ifdef _WIN32
    void* hfile = nullptr;
    void* hmap = nullptr;
#endif
    std::vector<uint8_t> gate_b, up_b, down_b;   // the experts' blocks: [512][640][2560], [512][640][2560], [512][2560][640]
    uint32_t etype = T_Q4_0, down_type = T_Q4_0;
    Tensor gate, up, down;
    explicit MtpFiles(const std::string& dir) {
#ifdef _WIN32
        HANDLE hf = CreateFileA((dir + "/dense.bin").c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) throw std::runtime_error("mtp: cannot open " + dir + "/dense.bin");
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart <= 0) {
            CloseHandle(hf);
            throw std::runtime_error("mtp: cannot stat " + dir + "/dense.bin");
        }
        HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hm) {
            CloseHandle(hf);
            throw std::runtime_error("mtp: cannot map dense.bin");
        }
        base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
        if (!base) {
            CloseHandle(hm);
            CloseHandle(hf);
            throw std::runtime_error("mtp: cannot map dense.bin");
        }
        hfile = (void*) hf;
        hmap = (void*) hm;
        size = (size_t) fsz.QuadPart;
#else
        const int fd = ::open((dir + "/dense.bin").c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("mtp: cannot open " + dir + "/dense.bin");
        size = (size_t) lseek(fd, 0, SEEK_END);
        base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (base == MAP_FAILED) throw std::runtime_error("mtp: cannot map dense.bin");
#endif
        std::ifstream idx(dir + "/dense.txt");
        if (!idx) throw std::runtime_error("mtp: cannot open " + dir + "/dense.txt");
        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            std::string name, kind;
            int64_t rows, cols;
            uint64_t off, bytes;
            if (!(is >> name >> kind >> rows >> cols >> off >> bytes)) throw std::runtime_error("mtp: dense.txt: " + line);
            Tensor x;
            x.name = name;
            x.type = kind == "q8_0" ? T_Q8_0 : kind == "bf16" ? T_BF16 : kind == "f32" ? T_F32 : 0xffffffffu;
            if (x.type == 0xffffffffu) throw std::runtime_error("mtp: dense.txt: kind " + kind);
            x.ne[0] = cols;
            x.ne[1] = rows;
            x.n_dims = 2;
            x.data = (const uint8_t*) base + off;
            x.nbytes = bytes;
            if (off + bytes > size || x.row_bytes() * rows != bytes) throw std::runtime_error("mtp: dense.txt: " + name + " does not fit");
            t[name] = x;
        }
        // FNX_MTP_EXPERTS: q2_0 is Strata's experts.bin, q4_0 is tools/mtp_experts.py's
        // experts-q4_0.bin, made from the BF16 checkpoint. Q8_0 drafted exactly as Q4_0 did
        // for ~420 MiB more a card, which the arena's reserve does not count: not offered.
        const char* ex_s = std::getenv("FNX_MTP_EXPERTS");
        const std::string ex = ex_s ? ex_s : "q2_0";   // strata-split: Strata's draft-layer files (mtp/rt), no download; FNX_MTP_EXPERTS=q4_0 for sFNX's
        if (ex == "q2_0") experts(dir + "/experts.bin");
        else if (ex == "q4_0") experts_blocks(dir + "/experts-q4_0.bin", T_Q4_0, 18);
        else throw std::runtime_error("mtp: FNX_MTP_EXPERTS=" + ex + ": q2_0 or q4_0");
        std::fprintf(stderr, "fnx: draft layer experts %s\n", ex.c_str());
        views();
    }
    ~MtpFiles() {
#ifdef _WIN32
        if (base) UnmapViewOfFile(base);
        if (hmap) CloseHandle((HANDLE) hmap);
        if (hfile && hfile != INVALID_HANDLE_VALUE) CloseHandle((HANDLE) hfile);
#else
        if (base) munmap(base, size);
#endif
    }
    const Tensor& operator[](const std::string& n) const {
        const auto it = t.find(n);
        if (it == t.end()) throw std::runtime_error("mtp: " + n + " is missing");
        return it->second;
    }
    // experts.bin: per expert codes (gate/up rows interleaved, 640 B each; then 2560 down rows of 160 B), then the
    // fp16 scales (gate/up rows, 40 each; down rows, 10 each). Q2_0: value j of a 64-value block is code j (byte j / 4,
    // bits 2 (j % 4)) minus one, times the scale. Q4_0 keeps 32 values per block: nibble = code + 7 (value i low,
    // i + 16 high), the same scale for both halves of a Q2_0 block.
    void experts(const std::string& path) {
        constexpr int H = N, F = FF, NE = NEXP;
        constexpr size_t ROW_GU = H / 4, ROW_D = F / 4, SC_GU = H / 64, SC_D = F / 64;
        constexpr size_t O_D = 2ull * F * ROW_GU, O_GS = O_D + (size_t) H * ROW_D, O_DS = O_GS + 2ull * F * SC_GU * 2;
        constexpr size_t BLOB = O_DS + (size_t) H * SC_D * 2;
#if !FNX_27B && !FNX_Q4_35B
        static_assert(BLOB == 1382400, "Strata's Q2_0 expert blob");
#endif
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + path);
        const size_t qrow_gu = (size_t) H / 64 * 18, qrow_d = (size_t) F / (native_q2_down() ? 64 : 32) * 18;
        gate_b.resize((size_t) NE * F * qrow_gu);
        up_b.resize((size_t) NE * F * qrow_gu);
        down_b.resize((size_t) NE * H * qrow_d);
        etype = T_Q2_0;
        down_type = native_q2_down() ? T_Q2_0 : T_Q4_0;
        std::vector<uint8_t> blob(BLOB);
        auto row = [](const uint8_t* codes, const uint8_t* scales, int n, uint8_t* out, uint32_t type = T_Q2_0) {
            if (type == T_Q2_0) {
                for (int b = 0; b < n / 64; ++b) {
                    std::memcpy(out + b * 18, scales + b * 2, 2);
                    std::memcpy(out + b * 18 + 2, codes + b * 16, 16);
                }
                return;
            }
            for (int b = 0; b < n / 64; ++b) {
                uint16_t d;
                std::memcpy(&d, scales + b * 2, 2);
                const uint8_t* c = codes + b * 16;
                auto code = [&](int j) { return (c[j / 4] >> (2 * (j % 4))) & 3; };
                for (int h = 0; h < 2; ++h) {
                    uint8_t* o = out + (size_t) (2 * b + h) * 18;
                    std::memcpy(o, &d, 2);
                    for (int i = 0; i < 16; ++i)
                        o[2 + i] = (uint8_t) ((code(32 * h + i) + 7) | ((code(32 * h + 16 + i) + 7) << 4));
                }
            }
        };
        for (int e = 0; e < NE; ++e) {
            if (std::fread(blob.data(), 1, BLOB, f) != BLOB) {
                std::fclose(f);
                throw std::runtime_error("mtp: experts.bin is truncated");
            }
            for (int r = 0; r < F; ++r) {
                row(&blob[(2 * r) * ROW_GU], &blob[O_GS + (2 * r) * SC_GU * 2], H, &gate_b[((size_t) e * F + r) * qrow_gu]);
                row(&blob[(2 * r + 1) * ROW_GU], &blob[O_GS + (2 * r + 1) * SC_GU * 2], H, &up_b[((size_t) e * F + r) * qrow_gu]);
            }
            for (int r = 0; r < H; ++r)
                row(&blob[O_D + r * ROW_D], &blob[O_DS + r * SC_D * 2], F, &down_b[((size_t) e * H + r) * qrow_d], down_type);
        }
        std::fclose(f);
    }
    // experts-q4_0.bin / experts-q8_0.bin: gate, up, down, each [512][rows] rows of 32-value blocks of `bb` bytes
    void experts_blocks(const std::string& path, uint32_t type, size_t bb) {
        const size_t qrow_gu = (size_t) N / 32 * bb, qrow_d = (size_t) FF / 32 * bb;
        gate_b.resize((size_t) NEXP * FF * qrow_gu);
        up_b.resize((size_t) NEXP * FF * qrow_gu);
        down_b.resize((size_t) NEXP * N * qrow_d);
        etype = down_type = type;
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + path + " (tools/mtp_experts.py makes it)");
        const bool ok = std::fread(gate_b.data(), 1, gate_b.size(), f) == gate_b.size() &&
                        std::fread(up_b.data(), 1, up_b.size(), f) == up_b.size() &&
                        std::fread(down_b.data(), 1, down_b.size(), f) == down_b.size() && std::fgetc(f) == EOF;
        std::fclose(f);
        if (!ok) throw std::runtime_error("mtp: " + path + " is not " + std::to_string(gate_b.size() * 2 + down_b.size()) + " bytes");
    }
    void views() {
        constexpr int H = N, F = FF;
        auto view = [this](const char* name, std::vector<uint8_t>& v, int64_t cols, int64_t rows) {
            Tensor x;
            x.name = name;
            x.type = etype;
            x.ne[0] = cols;
            x.ne[1] = rows;
            x.ne[2] = NEXP;
            x.n_dims = 3;
            x.data = v.data();
            x.nbytes = v.size();
            return x;
        };
        gate = view("mtp gate", gate_b, H, F);
        up = view("mtp up", up_b, H, F);
        down = view("mtp down", down_b, F, H);
        down.type = down_type;
    }
};

void free_mtp_cards(std::vector<MtpCard>& cards) {
    for (MtpCard& mc : cards) {
        if (mc.allocs.empty()) continue;
        if (cudaSetDevice(mc.dev) != cudaSuccess) std::fprintf(stderr, "mtp: cudaSetDevice(%d) failed while freeing\n", mc.dev);
        for (size_t i = 0; i < mc.allocs.size(); ++i) {
            const cudaError_t e = cudaFree(mc.allocs[i]);
            if (e == cudaSuccess) continue;
            cudaGetLastError();
            cudaPointerAttributes at{};
            const cudaError_t ea = cudaPointerGetAttributes(&at, mc.allocs[i]);
            cudaGetLastError();
            std::fprintf(stderr, "mtp: card %d: cudaFree of allocation %zu of %zu (%p) failed: %s (%s); the pointer: %s, type %d, device %d\n",
                         mc.dev, i, mc.allocs.size(), mc.allocs[i], cudaGetErrorName(e), cudaGetErrorString(e),
                         ea == cudaSuccess ? "known" : cudaGetErrorName(ea), (int) at.type, at.device);
        }
        mc.allocs.clear();
    }
}

void load_mtp_card(const Model& m, const MtpFiles& f, const CardW& c, const std::vector<int>& vocab, MtpCard& mc) {
    ck(cudaSetDevice(c.dev), "cudaSetDevice");
    CardW sink;   // Up counts bytes into a CardW
    sink.dev = c.dev;
    mc.dev = c.dev;
    Up up{sink, nullptr, &mc.allocs};
    auto bf16_of = [&](const Tensor& t) {
        if (t.type != T_BF16) throw std::runtime_error("mtp: " + t.name + " is not bf16");
        return (const uint16_t*) t.data;
    };
    auto q8 = [&](const char* name) { return up.q8split_bf16(bf16_of(f[name]), (size_t) f[name].ne[0] * f[name].ne[1]); };
    std::vector<int> qrows, kvrows, woblocks;
    for (int h = c.q0; h < c.q0 + c.nq; ++h) {
        for (int i = 0; i < 2 * HD; ++i) qrows.push_back(h * 2 * HD + i);
        for (int b = 0; b < HD / 32; ++b) woblocks.push_back(h * HD / 32 + b);
    }
    for (int h = c.kv0; h < c.kv0 + c.nkv; ++h)
        for (int i = 0; i < HD; ++i) kvrows.push_back(h * HD + i);
    // the K/V cache is split by position: every card projects q for every head and k/v for both KV heads
    std::vector<int> qrows_all, kvrows_all;
    for (int i = 0; i < NQH * 2 * HD; ++i) qrows_all.push_back(i);
    for (int i = 0; i < NKVH * HD; ++i) kvrows_all.push_back(i);
    LayerW& w = mc.L;
    const char* hp[2] = {"attn_hyper_connection.", "mlp_hyper_connection."};
    for (int h = 0; h < 2; ++h) {
        const std::string p = hp[h];
        w.hc_norm[h] = up.f32(f[p + "hc_norm.weight"], D);
        w.hc_down[h] = q8((p + "input_mix_weight_down.weight").c_str());
        w.hc_up[h] = q8((p + "input_mix_weight_up.weight").c_str());
        const Tensor& inj = f[p + "block_inject_weight.weight"];
        w.hc_inj[h] = up.put<uint16_t>(bf16_of(inj), inj.nbytes);
    }
    {   // the router's rows, then the shared expert's gate, as f32
        const Tensor &r = f["mlp.gate.weight"], &sg = f["mlp.shared_expert_gate.weight"];
        if (r.ne[1] != NEXP || r.ne[0] != N)
            throw std::runtime_error("mtp: mlp.gate.weight is " + std::to_string(r.ne[0]) + " by " + std::to_string(r.ne[1]) +
                                     ", not the " + std::to_string(N) + " by " + std::to_string(NEXP) + " the router reads");
        if (sg.ne[0] != N || sg.ne[1] != 1)
            throw std::runtime_error("mtp: mlp.shared_expert_gate.weight is " + std::to_string(sg.ne[0]) + " by " +
                                     std::to_string(sg.ne[1]) + ", not the " + std::to_string(N) + " by 1 it reads");
        std::vector<float> h((size_t) (NEXP + 1) * N);
        const uint16_t* a = bf16_of(r);
        for (size_t i = 0; i < (size_t) NEXP * N; ++i) { const uint32_t u = (uint32_t) a[i] << 16; std::memcpy(&h[i], &u, 4); }
        const uint16_t* b = bf16_of(sg);
        for (size_t i = 0; i < (size_t) N; ++i) { const uint32_t u = (uint32_t) b[i] << 16; std::memcpy(&h[(size_t) NEXP * N + i], &u, 4); }
        w.router = up.put<float>(h.data(), h.size() * 4);
    }
    w.wq = up.dense(up.rows(f["self_attn.q_proj.weight"], qrows_all));
    w.wk = up.dense(up.rows(f["self_attn.k_proj.weight"], kvrows_all));
    w.wv = up.dense(up.rows(f["self_attn.v_proj.weight"], kvrows_all));
    w.wo = up.dense(up.cols(f["self_attn.o_proj.weight"], woblocks));
    w.q_norm = up.f32(f["self_attn.q_norm.weight"], HD);
    w.k_norm = up.f32(f["self_attn.k_norm.weight"], HD);
    const Tensor& iqk = f["self_attn.indexer.index_qk_proj.weight"];
    if (iqk.ne[1] != (QSA_HEADS + 1) * QSA_KEY || iqk.ne[0] != N)
        throw std::runtime_error("mtp: " + iqk.name + " is " + std::to_string(iqk.ne[0]) + " by " + std::to_string(iqk.ne[1]) + ", not the " +
                                 std::to_string(N) + " by " + std::to_string((QSA_HEADS + 1) * QSA_KEY) + " (queries then key) it reads");
    w.idx_qk = up.dense(up.rows(iqk, range(0, (QSA_HEADS + 1) * QSA_KEY)));
    w.idx_qn = up.f32(f["self_attn.indexer.q_layernorm.weight"], QSA_KEY);
    w.idx_kn = up.f32(f["self_attn.indexer.k_layernorm.weight"], QSA_KEY);
    w.gu_e = up.expert_rows2(f.gate, f.up, c.ff0, c.ff1, w.gu_e_stride);
    w.down_e = up.expert_cols(f.down, c.ff0, c.ff1, w.down_e_stride);
    w.sh_gu = up.dense(up.rows2(f["mlp.shared_expert.gate_proj.weight"], range(c.ff0, c.ff1), f["mlp.shared_expert.up_proj.weight"],
                                range(c.ff0, c.ff1)));
    w.sh_down = up.dense(up.cols(f["mlp.shared_expert.down_proj.weight"], range(c.ff0 / 32, c.ff1 / 32)));
    mc.fc_emb = up.dense(up.rows(f["fc_embedding.weight"], range(0, N)));
    mc.fc_hid = up.dense(up.rows(f["fc_hidden.weight"], range(0, N)));
    mc.norm_emb = up.f32(f["pre_fc_norm_embedding.weight"], N);
    mc.norm_hid = up.f32(f["pre_fc_norm_hidden.weight"], D);
    mc.mix_norm = up.f32(f["hyper_connection_mixer.hc_norm.weight"], D);
    mc.mix_down = q8("hyper_connection_mixer.input_mix_weight_down.weight");
    mc.mix_up = q8("hyper_connection_mixer.input_mix_weight_up.weight");
    std::vector<int> rows(vocab.begin() + mc.dv0, vocab.begin() + mc.dv1);
    mc.head = up.draft_head(*m.g.find("output.weight"), rows);
    for (const DW* d : {&mc.head, &w.wq, &w.wk, &w.wv, &w.wo, &w.idx_qk, &w.sh_gu, &w.sh_down, &mc.fc_emb, &mc.fc_hid})
        if (!d->s.q) throw std::runtime_error("mtp: a projection is not Q8_0");
}

// In-file MTP layer (blk.<NL>.* inside the model GGUF, e.g. Qwen4-35B-A3B blk.40.*): loaded directly with zero external
// runtime files, byte-exact Q8_0 column slicing of eh_proj, native BF16 indexer, and native routed experts.
void load_mtp_nextn_card(const Gguf& draft, const CardW& c, const std::vector<int>& vocab, MtpCard& mc) {
    ck(cudaSetDevice(c.dev), "cudaSetDevice");
    CardW sink;
    sink.dev = c.dev;
    mc.dev = c.dev;
    Up up{sink, nullptr, &mc.allocs};
    const std::string p = "blk." + std::to_string(NL) + ".";
    auto T = [&](const std::string& s) -> const Tensor& { return draft.t(p + s); };
    std::vector<int> woblocks;
    for (int h = c.q0; h < c.q0 + c.nq; ++h)
        for (int b = 0; b < HD / 32; ++b) woblocks.push_back(h * HD / 32 + b);
    std::vector<int> qrows_all, kvrows_all;
    for (int i = 0; i < NQH * 2 * HD; ++i) qrows_all.push_back(i);
    for (int i = 0; i < NKVH * HD; ++i) kvrows_all.push_back(i);
    LayerW& w = mc.L;
    const char* hp[2] = {"hc_attn_", "hc_ffn_"};
    for (int h = 0; h < 2; ++h) {
        const std::string k = hp[h];
        w.hc_norm[h] = up.f32(T(k + "norm.weight"), D);
        w.hc_down[h] = up.q8split(T(k + "down.weight"));
        w.hc_up[h] = up.q8split(T(k + "up.weight"));
        w.hc_inj[h] = up.bf16(T(k + "inject.weight"));
    }
    {
        const Tensor &gi = T("ffn_gate_inp.weight"), &gs = T("ffn_gate_inp_shexp.weight");
        if (gi.ne[1] != NEXP || gs.ne[1] != 1)
            throw std::runtime_error("mtp: " + gi.name + " / " + gs.name + " do not match NEXP=" + std::to_string(NEXP));
        w.router = up.f32_cat(gi, gs, N);
    }
    w.wq = up.dense(up.rows(T("attn_q.weight"), qrows_all));
    w.wk = up.dense(up.rows(T("attn_k.weight"), kvrows_all));
    w.wv = up.dense(up.rows(T("attn_v.weight"), kvrows_all));
    w.wo = up.dense(up.cols(T("attn_output.weight"), woblocks));
    w.q_norm = up.f32(T("attn_q_norm.weight"), HD);
    w.k_norm = up.f32(T("attn_k_norm.weight"), HD);
    {
        const Tensor &iq = T("indexer.q_proj.weight"), &ik = T("indexer.k_proj.weight");
        if (iq.ne[1] != QSA_HEADS * QSA_KEY || iq.ne[0] != N || ik.ne[1] != QSA_KEY || ik.ne[0] != N)
            throw std::runtime_error("mtp: indexer q/k proj shape mismatch");
        w.idx_wq = up.bf16(iq);
        w.idx_wk = up.bf16(ik);
        w.idx_qn = up.f32(T("indexer.q_norm.weight"), QSA_KEY);
        w.idx_kn = up.f32(T("indexer.k_norm.weight"), QSA_KEY);
    }
    w.gu_e = up.expert_rows2(T("ffn_gate_exps.weight"), T("ffn_up_exps.weight"), c.ff0, c.ff1, w.gu_e_stride);
    w.down_e = up.expert_cols(T("ffn_down_exps.weight"), c.ff0, c.ff1, w.down_e_stride);
    w.sh_gu = up.dense(up.rows2(T("ffn_gate_shexp.weight"), range(c.ff0, c.ff1), T("ffn_up_shexp.weight"), range(c.ff0, c.ff1)));
    w.sh_down = up.dense(up.cols(T("ffn_down_shexp.weight"), range(c.ff0 / 32, c.ff1 / 32)));
    {
        const Tensor& eh = T("nextn.eh_proj.weight");
        if (eh.ne[0] != 2 * N || eh.ne[1] != N)
            throw std::runtime_error("mtp: " + eh.name + " is " + std::to_string(eh.ne[0]) + " by " + std::to_string(eh.ne[1]) +
                                     ", expected " + std::to_string(2 * N) + " by " + std::to_string(N));
        mc.fc_emb = up.dense(up.cols(eh, range(0, N / 32)));
        mc.fc_hid = up.dense(up.cols(eh, range(N / 32, 2 * N / 32)));
    }
    mc.norm_emb = up.f32(T("nextn.enorm.weight"), N);
    mc.norm_hid = up.f32(T("nextn.hnorm.weight"), D);
    mc.mix_norm = up.f32(T("nextn.hc_head_norm.weight"), D);
    mc.mix_down = up.q8split(T("nextn.hc_head_down.weight"));
    mc.mix_up = up.q8split(T("nextn.hc_head_up.weight"));
    std::vector<int> rows(vocab.begin() + mc.dv0, vocab.begin() + mc.dv1);
    mc.head = up.draft_head(draft.t("output.weight"), rows);
    for (const DW* d : {&w.wq, &w.wk, &w.wv, &w.wo})
        if (!d->s.q && !(d->p && native_dense_type(d->type))) throw std::runtime_error("mtp: unsupported attention projection");
    for (const DW* d : {&mc.head, &w.sh_gu, &w.sh_down, &mc.fc_emb, &mc.fc_hid})
        if (!d->s.q) throw std::runtime_error("mtp: a projection is not Q8_0");
}

}  // namespace

#if FNX_27B
// the 27B's draft head: this card's rows of output.weight for its share of the draft vocabulary (the layer itself came
// with the model). dir names where the layer comes from, so a Flash-Next runtime directory in a 27B config fails here
Mtp::Mtp(const Model& m, const std::string& dir, const std::string& vocab_file) {
    if (dir != "nextn") throw std::runtime_error("mtp: the 27B's draft layer is the GGUF's own: its directory is \"nextn\", not \"" + dir + "\"");
    if (vocab_file.empty()) throw std::runtime_error("mtp: the 27B needs a draft vocabulary file");
    {
        std::FILE* f = std::fopen(vocab_file.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + vocab_file);
#ifdef _WIN32
        struct _stat64 stb{};
        const int st_ok = _fstat64(_fileno(f), &stb);
#else
        struct stat stb{};
        const int st_ok = fstat(fileno(f), &stb);
#endif
        if (st_ok != 0 || stb.st_size % 4 != 0) {
            std::fclose(f);
            throw std::runtime_error("mtp: " + vocab_file + " is not whole int32 token ids (" + std::to_string((long long) stb.st_size) + " bytes)");
        }
        int32_t id;
        while (std::fread(&id, 4, 1, f) == 1) vocab.push_back(id);
        const bool io_bad = std::ferror(f) != 0;
        std::fclose(f);
        if (io_bad || vocab.size() * 4 != (size_t) stb.st_size)
            throw std::runtime_error("mtp: " + vocab_file + " stopped at " + std::to_string(vocab.size() * 4) +
                                     " of its " + std::to_string((long long) stb.st_size) + " bytes");
        if (vocab.empty()) throw std::runtime_error("mtp: " + vocab_file + " is empty");
        for (int id2 : vocab)
            if (id2 < 0 || id2 >= m.vocab) throw std::runtime_error("mtp: " + vocab_file + " holds a token outside the vocabulary");
    }
    cards.resize(NCARD);
    const int step = ((int) vocab.size() + NCARD - 1) / NCARD;
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        cards[c].dv0 = std::min((int) vocab.size(), c * step);
        cards[c].dv1 = std::min((int) vocab.size(), (c + 1) * step);
        th.emplace_back([&, c] {
            try {
                MtpCard& mc = cards[c];
                ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
                CardW sink;   // Up counts bytes into a CardW
                sink.dev = mc.dev = m.cards[c].dev;
                Up up{sink, nullptr, &mc.allocs};
                mc.head = up.draft_head(*m.g.find("output.weight"), std::vector<int>(vocab.begin() + mc.dv0, vocab.begin() + mc.dv1));
                if (!mc.head.s.q) throw std::runtime_error("mtp: output.weight is not Q8_0");
            } catch (const std::exception& e) { errs[c] = e.what(); }
        });
    }
    for (auto& t : th) t.join();
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) {
            free_mtp_cards(cards);
            throw std::runtime_error("mtp card " + std::to_string(c) + ": " + errs[c]);
        }
}
#else
Mtp::Mtp(const Model& m, const std::string& dir, const std::string& vocab_file) {
    const bool external_gguf = dir.size() >= 5 && dir.compare(dir.size() - 5, 5, ".gguf") == 0;
    const bool in_file = dir == "nextn" || external_gguf;
    if (in_file && vocab_file.empty()) {
        vocab.resize((size_t) m.vocab);
        for (int i = 0; i < m.vocab; ++i) vocab[(size_t) i] = i;
    } else {
        const std::string vf = vocab_file.empty() ? dir + "/draft_vocab.bin" : vocab_file;
        std::FILE* f = std::fopen(vf.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + vf);
#ifdef _WIN32
        struct _stat64 stb{};
        const int st_ok = _fstat64(_fileno(f), &stb);
#else
        struct stat stb{};
        const int st_ok = fstat(fileno(f), &stb);
#endif
        if (st_ok != 0 || stb.st_size % 4 != 0) {
            std::fclose(f);
            throw std::runtime_error("mtp: " + vf + " is not whole int32 token ids (" + std::to_string((long long) stb.st_size) + " bytes)");
        }
        int32_t id;
        while (std::fread(&id, 4, 1, f) == 1) vocab.push_back(id);
        const bool io_bad = std::ferror(f) != 0;
        std::fclose(f);
        if (io_bad || vocab.size() * 4 != (size_t) stb.st_size)
            throw std::runtime_error("mtp: " + vf + " stopped at " + std::to_string(vocab.size() * 4) +
                                     " of its " + std::to_string((long long) stb.st_size) + " bytes");
        if (vocab.empty()) throw std::runtime_error("mtp: " + vf + " is empty");
        for (int id2 : vocab)
            if (id2 < 0 || id2 >= m.vocab) throw std::runtime_error("mtp: " + vf + " holds a token outside the vocabulary");
    }
    cards.resize(NCARD);
    const int step = ((int) vocab.size() + NCARD - 1) / NCARD;
    for (int c = 0; c < NCARD; ++c) {
        cards[c].dv0 = std::min((int) vocab.size(), c * step);
        cards[c].dv1 = std::min((int) vocab.size(), (c + 1) * step);
    }
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    if (in_file) {
        std::unique_ptr<Gguf> external;
        if (external_gguf) external = std::make_unique<Gguf>(dir, native_q2_down());
        const Gguf& draft = external ? *external : m.g;
        std::fprintf(stderr, "fnx: loading blk.%d from %s (vocab=%zu)\n", NL, dir.c_str(), vocab.size());
        for (int c = 0; c < NCARD; ++c)
            th.emplace_back([&, c] {
                try { load_mtp_nextn_card(draft, m.cards[c], vocab, cards[c]); } catch (const std::exception& e) { errs[c] = e.what(); }
            });
        for (auto& t : th) t.join();
    } else {
        const MtpFiles files(dir);
        for (int c = 0; c < NCARD; ++c)
            th.emplace_back([&, c] {
                try { load_mtp_card(m, files, m.cards[c], vocab, cards[c]); } catch (const std::exception& e) { errs[c] = e.what(); }
            });
        for (auto& t : th) t.join();
    }
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) {
            free_mtp_cards(cards);   // no destructor runs for a constructor that throws
            throw std::runtime_error("mtp card " + std::to_string(c) + ": " + errs[c]);
        }
    layout_token = m.mtp_layout_token.lock();
    if (!layout_token) m.mtp_layout_token = layout_token = std::make_shared<const int>(0);
}
#endif

Mtp::~Mtp() { free_mtp_cards(cards); }

// A file whose routed experts the engine has no kernel for is refused here, in one plain line, before anything is read into RAM or placed on
// the cards (the app's rule, strata_control/split_engine.py, refuses it earlier; this is the same check for a start that skipped the rule). The
// server then starts the normal layer split.
static void check_supported(const Gguf& g) {
    const uint32_t ok[] = {T_Q4_K, T_Q5_K, T_Q6_K, T_Q5_1, T_Q8_0, T_Q4_0, T_IQ4_NL, T_IQ4_XS, T_IQ3_S, T_IQ3_XXS, T_IQ2_S, T_Q2_0, T_IQ2_XXS, T_IQ2_XS};
    for (const auto& kv : g.tensors()) {
        const std::string& n = kv.first;
        if (n.find("_exps.weight") == std::string::npos || n.find("shexp") != std::string::npos) continue;
        if (std::find(std::begin(ok), std::end(ok), kv.second.type) == std::end(ok))
            throw std::runtime_error("the all-cards split engine does not read this model's routed experts (" + n + " is ggml type " +
                                     std::to_string(kv.second.type) + "); use the normal layer split");
    }
}

static bool single_4k_enabled() {
    const long long value = env_int("FNX_PF_SINGLE_4K", 0);
    if (value != 0 && value != 1)
        throw std::runtime_error("FNX_PF_SINGLE_4K: want 0 or 1, got " + std::to_string(value));
    return value != 0;
}

Model::Model(const std::string& path, Load how, Store* store, const std::string* image) : g(path, native_q2_down()) {
    // the cards first: reading the embeddings into RAM below takes seconds on a cold cache
    {
        int ndev = 0;
        ck(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount");
        // a build for another count than the cards it is given is a config or build mistake (a 2-card binary on
        // prod's three would serve, slower): CUDA_VISIBLE_DEVICES (the config's "gpu") must name exactly NCARD
        if (ndev != NCARD)
            throw std::runtime_error("fnx: built for " + std::to_string(NCARD) + " cards (FNX_NCARD), " + std::to_string(ndev) +
                                     " visible: set CUDA_VISIBLE_DEVICES (a config's \"gpu\") to " + std::to_string(NCARD) +
                                     " of them, or build for " + std::to_string(ndev) + " (make FNX_NCARD=" + std::to_string(ndev) + ")");
        check_cards();
    }
    check_supported(g);
#if !FNX_Q4_35B && !FNX_27B
    (void) single_4k_enabled();  // Reject invalid prompt geometry before reading the embeddings.
#endif
#if FNX_27B
    const std::string p = "qwen35.";
    // block_count holds the draft (nextn) layer too
    if (g.i(p + "block_count") != NL + g.i(p + "nextn_predict_layers") || g.i(p + "nextn_predict_layers") != 1 ||
        g.i(p + "embedding_length") != N || g.i(p + "feed_forward_length") != FFD || g.i(p + "ssm.group_count") != NKH ||
        g.i(p + "ssm.time_step_rank") != NVH || g.i(p + "attention.head_count") != NQH ||
        g.i(p + "attention.head_count_kv") != NKVH || g.i(p + "full_attention_interval") != 4 ||
        g.i(p + "attention.key_length") != HD || g.i(p + "attention.value_length") != HD || g.i(p + "ssm.state_size") != HS ||
        g.i(p + "ssm.inner_size") != NVH * HS || g.i(p + "ssm.conv_kernel") != 4 || g.i(p + "rope.dimension_count") != NROT)
        throw std::runtime_error("27b: this GGUF's geometry is not Qwen3.8-27B's");
#else
    const std::string p = "qwen4exp.";
    const int64_t bc = g.i(p + "block_count");
    const int64_t n_nextn = g.has(p + "nextn_predict_layers") ? g.i(p + "nextn_predict_layers") : 0;
    const bool bc_ok = bc == NL || (n_nextn > 0 && bc == NL + n_nextn);
    if (!bc_ok || g.i(p + "embedding_length") != N || g.i(p + "expert_count") != NEXP ||
        g.i(p + "ssm.group_count") != NKH || g.i(p + "ssm.time_step_rank") != NVH || g.i(p + "attention.head_count") != NQH ||
        g.i(p + "attention.head_count_kv") != NKVH || g.i(p + "hyper_connection.count") != HC ||
        g.i(p + "hyper_connection.low_rank") != LR || g.i(p + "expert_feed_forward_length") != FF ||
        g.i(p + "attention.indexer.head_count") != QSA_HEADS || g.i(p + "attention.indexer.key_length") != QSA_KEY ||
        g.i(p + "attention.indexer.top_k") != QSA_TOP_K || g.i(p + "expert_used_count") != TOPK ||
        g.i(p + "rope.dimension_count") != NROT)
        throw std::runtime_error(FNX_Q4_35B ? "fnx: this GGUF's geometry is not Qwen4-35B-A3B's" : "fnx: this GGUF's geometry is not Flash-Next's");
    // the shared expert is split by the routed experts' ff ranges (CardW ff0, ff1)
    for (int l = 0; l < NL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        if (g.t(b + "ffn_gate_shexp.weight").ne[1] != FF || g.t(b + "ffn_up_shexp.weight").ne[1] != FF || g.t(b + "ffn_down_shexp.weight").ne[0] != FF)
            throw std::runtime_error("fnx: layer " + std::to_string(l) + "'s shared expert is not " + std::to_string(FF) + " wide");
    }
#endif
    eps = (float) g.f(p + "attention.layer_norm_rms_epsilon");
    rope_base = (float) g.f(p + "rope.freq_base");
    // the trained length bounds the context (Engine refuses past it, or past it x FNX_ROPE_SCALE), so a model must name it
    {
        const int64_t n = g.i(p + "context_length");
        if (n <= 0 || n > INT32_MAX) throw std::runtime_error("fnx: " + p + "context_length " + std::to_string(n) + " is not a context length");
        ctx_train = (int) n;
    }
    // the model's own rotary scaling, which Engine runs by default (choose_rope); what sFNX cannot follow throws here
    {
        const ModelRope mr = model_rope(g, p);
        yarn_factor = mr.yarn_factor;
        yarn_orig = mr.yarn_orig;
    }
    tok_embd = &g.t("token_embd.weight");
#if FNX_27B
    if (tok_embd->type != T_Q8_0) throw std::runtime_error("27b: token_embd.weight is not Q8_0 (the host's embedding reads Q8_0)");
    vocab = (int) tok_embd->ne[1];
    if (g.t("output.weight").ne[1] != vocab || g.t("output.weight").ne[0] != N)
        throw std::runtime_error("27b: output.weight is not [" + std::to_string(N) + "][" + std::to_string(vocab) + "] (token_embd's vocabulary)");
    {   // the host gathers its rows every window: a row read from the disk costs milliseconds, so keep it in RAM
        const auto t0 = std::chrono::steady_clock::now();
        const bool all = lock_tables({tok_embd}).empty();
        std::fprintf(stderr, "27b: %s (%.1f GB) %s in RAM in %.1f s\n", tok_embd->name.c_str(), tok_embd->nbytes / 1e9, all ? "locked" : "read",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
#else
    ple_table = &g.t("per_layer_token_embd.weight");
    if (tok_embd->type != T_Q8_0) throw std::runtime_error("fnx: token_embd.weight is not Q8_0 (the host's embedding reads Q8_0)");
    if (ple_table->type != T_IQ4_NL && ple_table->type != T_Q8_0 && ple_table->type != T_BF16)
        throw std::runtime_error("fnx: per_layer_token_embd.weight is not IQ4_NL, Q8_0 or BF16 (the host's PLE rows read those)");
    vocab = (int) tok_embd->ne[1];
    // the host gathers rows of these two every window: a row read from the disk costs milliseconds, so keep them in RAM
    {
        const auto t0 = std::chrono::steady_clock::now();
        // the PLE table first: the host reads about 24 scattered rows of it a token against one row of the token embedding, so when only part fits it is the part
        // that matters (measured on 2x A6000: with the unlocked pages dropped, locking the token embedding alone left prompts at 160 tokens/s, 4K, against 2,996 locked)
        const bool all = lock_tables({ple_table, tok_embd}).empty();
        std::fprintf(stderr, "fnx: %s and %s (%.1f GB) %s in RAM in %.1f s\n", tok_embd->name.c_str(), ple_table->name.c_str(),
                     (tok_embd->nbytes + ple_table->nbytes) / 1e9, all ? "locked" : "read",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    for (int64_t v : g.ia(p + "ple.layer_multipliers")) ple_mult.push_back((uint64_t) v);
    for (int64_t v : g.ia(p + "ple.head_offsets")) ple_off.push_back((uint64_t) v);
    for (int64_t v : g.ia(p + "ple.head_vocab_sizes")) ple_vocab.push_back((uint64_t) v);
    // the gather reads ple_mult[0..PLE_ORDERS) and a head h at mixed % ple_vocab[h] + ple_off[h]: the arrays must be that
    // long and every head's range must stay inside the table, or the gather reads rows (or zero-modulo) the metadata invented
    if (ple_mult.size() != PLE_ORDERS || ple_off.size() != PLE_HEADS || ple_vocab.size() != PLE_HEADS)
        throw std::runtime_error("fnx: the PLE metadata holds " + std::to_string(ple_mult.size()) + " multipliers and " +
                                 std::to_string(ple_off.size()) + " offsets and " + std::to_string(ple_vocab.size()) +
                                 " vocab sizes, want " + std::to_string(PLE_ORDERS) + " and " + std::to_string(PLE_HEADS) + " and " +
                                 std::to_string(PLE_HEADS));
    {
        // a zero multiplier drops its n-gram from the hash silently: the gather still runs, on fewer orders than the model trained with
        for (int j = 0; j < PLE_ORDERS; ++j)
            if (!ple_mult[j]) throw std::runtime_error("fnx: PLE multiplier " + std::to_string(j) + " is 0, which drops that n-gram from the hash");
        static_assert(PLE_HEADS * PLE_DIM == N, "the gather tiles PLE_HEADS rows of PLE_DIM into one embedding row");
        if (ple_table->ne[0] != PLE_DIM)
            throw std::runtime_error("fnx: " + ple_table->name + " is " + std::to_string(ple_table->ne[0]) + " a row, not the " +
                                     std::to_string(PLE_DIM) + " the gather tiles into the embedding");
        const uint64_t rows = (uint64_t) ple_table->ne[1];   // the gather reads rows of per_layer_token_embd, not the layer's key table
        for (int h = 0; h < PLE_HEADS; ++h) {
            // head h gathers rows [off, off+vocab): bound each side on its own so a negative offset (which wraps huge)
            // trips the check instead of slipping past a summed top
            if (!ple_vocab[h]) throw std::runtime_error("fnx: PLE head " + std::to_string(h) + " has an empty vocabulary");
            if (ple_off[h] >= rows || ple_vocab[h] > rows - ple_off[h])
                throw std::runtime_error("fnx: PLE head " + std::to_string(h) + " gathers from row " + std::to_string((int64_t) ple_off[h]) +
                                         " for " + std::to_string(ple_vocab[h]) + ", past " + ple_table->name + "'s " + std::to_string(rows));
        }
    }
    ple_eos = g.i(p + "ple.eos_token_id");
    ple_image = g.i(p + "ple.image_token_id");
#endif
    cards.resize(NCARD);
    // key heads per card (their q and k), value heads (numbered s * NKH + k, listed ascending: the order the card's
    // slices are laid out in) and FF slices, by card_split.hpp's rule
    int kparts[NCARD][2], ffparts[NCARD][2];
    std::vector<std::vector<int>> vparts(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        kparts[c][0] = khead_first(NCARD, c);
        kparts[c][1] = khead_count(NCARD, c);
        ffparts[c][0] = ff_lo(NCARD, c);
        ffparts[c][1] = ff_hi(NCARD, c);
    }
    for (int v = 0; v < NVH; ++v) vparts[(size_t) vhead_card(NCARD, v)].push_back(v);
    for (int c = 0; c < NCARD; ++c) {
        const std::string slice = "card " + std::to_string(c) + "'s FF slice [" + std::to_string(ffparts[c][0]) + ", " +
                                  std::to_string(ffparts[c][1]) + ")";
        if (ffparts[c][0] % 32 || ffparts[c][1] % 32) throw std::runtime_error("fnx: " + slice + " is not whole 32-value blocks");
        if (ffparts[c][1] - ffparts[c][0] > FF_CARD_MAX)
            throw std::runtime_error("fnx: " + slice + " is wider than FF_CARD_MAX (" + std::to_string(FF_CARD_MAX) + ")");
        if (ffparts[c][0] != (c ? ffparts[c - 1][1] : 0)) throw std::runtime_error("fnx: " + slice + " does not start where the last ended");
    }
    if (ffparts[NCARD - 1][1] != FF) throw std::runtime_error("fnx: the cards' FF slices do not cover the FF width");
    {   // every value head on exactly one card, beside its key head (value head v belongs to key head v % NKH)
        std::vector<int> seen(NVH, 0);
        for (int c = 0; c < NCARD; ++c)
            for (const int v : vparts[(size_t) c]) {
                if (v < 0 || v >= NVH) throw std::runtime_error("fnx: card " + std::to_string(c) + " lists value head " + std::to_string(v));
                ++seen[(size_t) v];
                const int k = v % NKH;
                if (k < kparts[c][0] || k >= kparts[c][0] + kparts[c][1])
                    throw std::runtime_error("fnx: card " + std::to_string(c) + " has value head " + std::to_string(v) + " without its key head " +
                                             std::to_string(k));
            }
        for (int v = 0; v < NVH; ++v)
            if (seen[(size_t) v] != 1)
                throw std::runtime_error("fnx: value head " + std::to_string(v) + " is on " + std::to_string(seen[(size_t) v]) + " cards");
    }
    hc_tp2 = hc_tp2_enabled();
    const int vstep = (vocab + NCARD - 1) / NCARD;
    for (int c = 0; c < NCARD; ++c) {
        CardW& cw = cards[c];
        cw.hc_tp2 = hc_tp2;
        cw.dev = c;
        cw.k0 = kparts[c][0];
        cw.nk = kparts[c][1];
        cw.vheads = vparts[c];
        cw.q0 = c * (NQH / NCARD);
        cw.nq = NQH / NCARD;
        cw.kv0 = cw.q0 / (NQH / NKVH);
        cw.nkv = (cw.q0 + cw.nq - 1) / (NQH / NKVH) - cw.kv0 + 1;
        cw.ff0 = ffparts[c][0];
        cw.ff1 = ffparts[c][1];
        cw.v0 = c * vstep;
        cw.v1 = std::min(vocab, (c + 1) * vstep);
    }
#if FNX_27B
    for (int c = 0; c < NCARD; ++c) cards[c].fd0 = ffd_lo(NCARD, c), cards[c].fd1 = ffd_lo(NCARD, c + 1);
    if (cards[NCARD - 1].fd1 != FFD) throw std::runtime_error("27b: the cards' dense FF slices do not cover its width");
    {   // the image-pad token, whose runs in a prompt are a picture's cells (tools/sfnx.cpp, GENI)
        const std::vector<std::string>& toks = g.tokens();
        const auto it = std::find(toks.begin(), toks.end(), "<|image_pad|>");
        if (it == toks.end()) throw std::runtime_error("27b: the tokenizer has no <|image_pad|> token");
        ple_image = it - toks.begin();
        // the ids the engine process stops and starts turns on (tools/sfnx.cpp's EOS and 248045, front/engine_limits.py's
        // EOS_IDS), which are Flash-Next's tokenizer's: a GGUF tokenized otherwise would run past its turns' ends
        for (const auto& [id, want] : {std::pair{248044, "<|endoftext|>"}, std::pair{248045, "<|im_start|>"}, std::pair{248046, "<|im_end|>"}})
            if ((size_t) id >= toks.size() || toks[(size_t) id] != want)
                throw std::runtime_error("27b: token " + std::to_string(id) + " is '" + ((size_t) id < toks.size() ? toks[(size_t) id] : "") +
                                         "', the engine stops on it as " + want);
    }
    if (how != Load::PLAIN) throw std::runtime_error("27b: plain loads only (the lab's holder does not hold the 27B)");
#endif
    single_pass_load = single_pass_load_enabled();
    if (how == Load::ATTACH) {   // a lab worker: the holder's weights are mapped already; take its tables, place the experts
        if (!image) throw std::runtime_error("fnx: attaching needs the holder's image");
        if (!store) throw std::runtime_error("fnx: attaching needs the store the holder's memory is mapped in");
        restore(*image, *store);
        choose_residency();
        if (single_pass_load && arena && !resident.empty()) {
            plan_experts();
            experts_placed_ = false;
        } else {
            place_experts();
        }
        return;
    }
    if (how == Load::HOLD && !store) throw std::runtime_error("fnx: holding needs a store");
#if !FNX_27B
    if (how == Load::PLAIN) choose_residency();   // the holder leaves that to its workers: every expert to a host copy
#endif
    const bool host_experts = !FNX_27B && (how == Load::HOLD || !resident.empty());
    const bool defer_experts = !FNX_27B && how == Load::PLAIN && single_pass_load && arena && !resident.empty();
#if !FNX_27B
    if (how == Load::PLAIN && host_experts) {
        const size_t slab_unit = pin_slab_unit_bytes();
        pin_arena_ = std::make_shared<HostPinArena>(NCARD, slab_unit);
        if (slab_unit > 0) {
            // Size only. Each card pins one slab at a time as it consumes staged layers.
            for (int c = 0; c < NCARD; ++c) {
                const int ffs = cards[c].ff1 - cards[c].ff0;
                std::vector<size_t> reqs;
                reqs.reserve((size_t) 2 * NL);
                for (int l = 0; l < NL; ++l) {
                    const std::string b = "blk." + std::to_string(l) + ".";
                    const Tensor& tg = g.t(b + "ffn_gate_exps.weight");
                    const Tensor& td = g.t(b + "ffn_down_exps.weight");
                    const TypeInfo ti_d = type_info(td.type);
                    const size_t gu_stride = 2 * (size_t) ffs * tg.row_bytes();
                    const size_t dn_row_bytes = (size_t) (ffs / ti_d.block) * ti_d.bytes;
                    const size_t dn_stride = (size_t) td.ne[1] * dn_row_bytes;
                    reqs.push_back((size_t) tg.ne[2] * gu_stride);
                    reqs.push_back((size_t) td.ne[2] * dn_stride);
                }
                pin_arena_->plan_card(c, cards[c].dev, reqs);
            }
        }
    }
#endif
    const auto t0 = std::chrono::steady_clock::now();
    Stager st(g, stage_groups(g), NCARD);
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c)
        th.emplace_back([&, c] {
            try {
                load_card(st, cards[c], c, resident, arena ? &score : nullptr, how == Load::HOLD ? store : nullptr,
                          pin_arena_.get(), host_experts, defer_experts);
            } catch (const std::exception& e) {
                errs[c] = e.what();
                st.abort("card " + std::to_string(c) + " failed");   // the other cards wait on groups no one gives back
            }
        });
    for (auto& t : th) t.join();
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) throw std::runtime_error("card " + std::to_string(c) + ": " + errs[c]);
#if !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75 && !FNX_HIP
    if (how == Load::PLAIN && (env_flag("FNX_DENSE_Q8_COMPACT") || env_flag("FNX_DENSE_IMMA_LOWQ") ||
                               env_flag("FNX_EXPERT_PLACEMENT_STATS"))) {
        for (const CardW& card : cards)
            std::fprintf(stderr, "fnx: dense card %d: %zu bytes, saved %zu bytes\n",
                         card.dev, dense_vram_bytes(card), dense_account(card, true));
    }
#endif
    if (pin_arena_) {
        for (const auto& card : pin_arena_->cards) {
            size_t allocated = 0, used = 0;
            for (const auto& slab : card.slabs) {
                allocated += slab.size;
                used += slab.used;
            }
            std::fprintf(stderr, "fnx: expert pins on card %d: %zu raw, %zu slabs, %zu/%zu slab bytes used, %zu unconsumed\n",
                         card.dev, card.raw.size(), card.slabs.size(), used, allocated, card.planned_sizes.size());
        }
    }
    experts_placed_ = (how != Load::HOLD) && !defer_experts;
    // the disk rate only when the disk gave nearly all of it (tools/lab.sh estimates its next cold loads from it)
    const double disk = st.disk_bytes() / 1e9, cache = st.cache_bytes() / 1e9;
    char rate[64] = "";
    if (cache < 0.05 * (disk + cache)) std::snprintf(rate, sizeof rate, " at %.2f GB/s", disk / st.read_seconds());
    std::fprintf(stderr, "fnx: weights read in %.1f s of reading (%.1f GB from the disk%s, %.1f GB from the page cache), placed in %.1f s\n",
                 st.read_seconds(), disk, rate, cache, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

}  // namespace fnx

#include "pf_pick.hpp"

namespace fnx {

void Model::choose_residency(bool log) {
    resident.clear();
    score.clear();
    // prod's settings are the defaults: the arena, the coldest 3 GiB of experts in RAM, ranked by
    // data/expert-routes.bin (expert use tallied over an agentic code-review panel).
    // FNX_ARENA=0 and FNX_EXPERT_RAM_GIB=off together: every expert in VRAM, no expert cache
    const char* ram_s = std::getenv("FNX_EXPERT_RAM_GIB");
    const char* arena_s = std::getenv("FNX_ARENA");
    if (arena_s && std::strcmp(arena_s, "0") && std::strcmp(arena_s, "1"))
        throw std::runtime_error(std::string("fnx: FNX_ARENA: 0 or 1, not '") + arena_s + "'");
    arena = !arena_s || !std::strcmp(arena_s, "1");
    const bool cache = !(ram_s && !std::strcmp(ram_s, "off"));
    double ram_gib = FNX_Q4_35B ? 0.0 : 3.0;
    if (ram_s && cache) {
        char* end = nullptr;
        ram_gib = std::strtod(ram_s, &end);
        if (end == ram_s || *end || ram_gib < 0)
            throw std::runtime_error(std::string("fnx: FNX_EXPERT_RAM_GIB: GiB (0 or more) or off, not '") + ram_s + "'");
    }
    if (arena && !cache) throw std::runtime_error("fnx: FNX_EXPERT_RAM_GIB=off needs FNX_ARENA=0 (the arena lends the cache's slots)");
    if (cache) {
        const char* prof_s = std::getenv("FNX_EXPERT_PROFILE");
        const std::string prof_d = std::string(FNX_DIR) + "/data/expert-routes.bin";
        const char* prof = prof_s ? prof_s : prof_d.c_str();
        std::vector<unsigned> cnt((size_t) 2 * NL * NEXP, 1u);
        bool have_prof = false;
        {
            std::FILE* f = std::fopen(prof, "rb");
            if (f) {
                have_prof = std::fread(cnt.data(), sizeof(unsigned), cnt.size(), f) == cnt.size() && std::fgetc(f) == EOF;
                std::fclose(f);
            }
            if (!have_prof) {
                if (prof_s || !FNX_Q4_35B)
                    throw std::runtime_error(std::string("fnx: FNX_EXPERT_PROFILE ") + prof + ": not " + std::to_string(cnt.size()) + " tallies");
                cnt.assign((size_t) 2 * NL * NEXP, 1u);
            }
        }
        // decode and prompt picks weighted equally (each kind's share of its total), per byte; the coldest go to RAM
        double td = 0, tp = 0;
        for (int i = 0; i < NL * NEXP; ++i) { td += cnt[(size_t) i]; tp += cnt[(size_t) (NL * NEXP + i)]; }
        std::vector<double> bytes(NL);
        std::vector<std::pair<size_t, size_t>> sizes(NL);
        score.assign((size_t) NL * NEXP, 0.0);
        int q2_layers = 0;
        for (int l = 0; l < NL; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            const Tensor& tg = g.t(b + "ffn_gate_exps.weight");
            if (tg.type == T_Q2_0) ++q2_layers;
            sizes[(size_t) l] = {(tg.nbytes + g.t(b + "ffn_up_exps.weight").nbytes) / NEXP,
                                g.t(b + "ffn_down_exps.weight").nbytes / NEXP};
            bytes[(size_t) l] = (double) sizes[(size_t) l].first + sizes[(size_t) l].second;
            for (int e = 0; e < NEXP; ++e) {
                const size_t i = (size_t) l * NEXP + e;
                score[i] = (cnt[i] / std::max(1.0, td) + cnt[(size_t) NL * NEXP + i] / std::max(1.0, tp)) / bytes[(size_t) l];
            }
        }
        const bool is_q2_experts = NL > 0 && q2_layers * 2 >= NL;
        const long long q2_dyn_sw = FNX_Q4_35B ? 0 : env_int("FNX_Q2_DYNAMIC_RAM", 0);
        if (q2_dyn_sw != 0 && q2_dyn_sw != 1)
            throw std::runtime_error("FNX_Q2_DYNAMIC_RAM: want 0 or 1, got " + std::to_string(q2_dyn_sw));
        const long long auto_full_sw = FNX_Q4_35B ? 0 : env_int("FNX_RESIDENCY_AUTO_FULL", 0);
        if (auto_full_sw != 0 && auto_full_sw != 1)
            throw std::runtime_error("FNX_RESIDENCY_AUTO_FULL: want 0 or 1, got " + std::to_string(auto_full_sw));
        const long long snap_trim_sw = env_int("FNX_SNAP_TRIM", 0);
        if (snap_trim_sw != 0 && snap_trim_sw != 1)
            throw std::runtime_error("FNX_SNAP_TRIM: want 0 or 1, got " + std::to_string(snap_trim_sw));
        const long long q2_max_pass = FNX_Q4_35B ? 2 : env_int("FNX_PF_Q2_MAX_PASS", 2);
        if (q2_max_pass != 1 && q2_max_pass != 2 && q2_max_pass != 4)
            throw std::runtime_error("FNX_PF_Q2_MAX_PASS: want 1, 2 or 4, got " + std::to_string(q2_max_pass));
        const bool use_q2_auto_full = auto_full_sw != 0 && is_q2_experts && arena;
        const bool use_q2_dyn = !ram_s && !FNX_Q4_35B && (use_q2_auto_full || q2_dyn_sw != 0);
        if (use_q2_dyn) {
            if (auto_ram_gib < 0) {
                constexpr double gib = 1ull << 30;
                const double expert_bytes = std::accumulate(bytes.begin(), bytes.end(), 0.0) * NEXP;
                size_t free_min = SIZE_MAX, tot_min = SIZE_MAX;
                for (const CardW& card : cards) {
                    ck(cudaSetDevice(card.dev), "expert budget device");
                    size_t free = 0, total = 0;
                    ck(cudaMemGetInfo(&free, &total), "expert budget memory");
                    free_min = std::min(free_min, free);
                    tot_min = std::min(tot_min, total);
                }
                std::vector<std::string> args;
#ifdef _WIN32
                if (const char* cl = GetCommandLineA()) pf_tokenize_cmdline(cl, args);
#else
                if (std::ifstream cmd("/proc/self/cmdline", std::ios::binary); cmd) {
                    std::string tok;
                    while (std::getline(cmd, tok, '\0'))
                        if (!tok.empty()) args.push_back(tok);
                }
#endif
                const PfCliSnapHints hints = pf_parse_cli_snap_hints(args, std::getenv("FNX_DRAFT"));
                const int cli_lanes = hints.lanes;
                const int cli_spec = hints.spec < 0 ? 6 : hints.spec;
                const bool with_mtp = !hints.is_df2 && cli_spec > 0 && hints.has_mtp;
                const bool s4k = single_4k_enabled();
                const size_t pf_mib = s4k ? 1034ull
                                          : (use_q2_auto_full ? (q2_max_pass == 4 ? 874ull : (q2_max_pass == 1 ? 313ull : 594ull))
                                                              : 1314ull);
                const size_t tot_mib = tot_min >> 20;
                const long long def_res = (FNX_ARCH == 75 && tot_mib >= 20480 && tot_mib <= 23552)
                                              ? (cli_lanes <= 1 ? 320 : 384) : 512;
                const long long res_mib = std::clamp(env_int("FNX_ARENA_RESERVE_MIB", def_res), 0ll, 65536ll);
                const long long step_mib = std::clamp(env_int("FNX_ARENA_STEP_MIB", 64), 0ll, 65536ll);
                const size_t extra_lanes_mib = (size_t) std::max(cli_lanes - 1, 0) * (with_mtp ? 41ull : 38ull);
                size_t pending_card = 0;
                if (!cards.front().bytes) {
                    // Dense GPU weights (replicated HC/router/QSA/PLE + split projections/head) + decode state/snap + drafter.
                    const size_t dense_mib = 2920ull;
                    size_t decode_mib = 1150ull;
                    const bool rotate_on = env_int("FNX_GDN_POINTER_ROLLBACK", FNX_ARCH == 75 ? 1 : 0) != 0;
                    if (snap_trim_sw != 0 && rotate_on && NCARD == 2) {
                        constexpr size_t full_snap = 810ull << 20, row_b = 54ull << 20;
                        const PfBorrowGeom bg = pf_default_borrow_geom(s4k ? 4096 : 2048, false, NCARD, 65536);
                        const size_t pf_borrow = pf_prefill_borrow_bytes(bg, full_snap);
                        const int max_rb = pf_max_rollback_rows(cli_lanes, hints.spec, hints.lookup, hints.is_df2, hints.serve_mode, MAXT);
                        const size_t trimmed = pf_snap_trim_bytes(full_snap, row_b, pf_borrow, max_rb, true, true);
                        const size_t saved_mib = (full_snap > trimmed) ? ((full_snap - trimmed) >> 20) : 0;
                        decode_mib = decode_mib > saved_mib ? decode_mib - saved_mib : 340ull;
                    }
                    const size_t draft_mib = with_mtp ? 520ull : (hints.is_df2 ? 100ull : 0ull);
                    pending_card = (dense_mib + decode_mib + draft_mib) << 20;
                }
                const size_t expert_per_card = (size_t) (expert_bytes / NCARD);
                const size_t base_overhead = pending_card +
                    ((pf_mib + (size_t) res_mib + extra_lanes_mib + (use_q2_auto_full ? 16ull : 32ull)) << 20);
                // Under FNX_RESIDENCY_AUTO_FULL, avoid charging step_mib upfront when all experts fit;
                // single-pass Engine placement re-verifies against exact post-allocation free VRAM.
                const bool fits_full = use_q2_auto_full &&
                    ((single_pass_load && arena && !cards.front().bytes) ||
                     (free_min >= base_overhead && free_min - base_overhead >= expert_per_card));
                const size_t non_expert_need = fits_full ? base_overhead : (base_overhead + ((size_t) step_mib << 20));
                const size_t avail_exp = fits_full ? expert_per_card
                                                   : (free_min > non_expert_need ? free_min - non_expert_need : 0);
                const size_t spill_card = expert_per_card > avail_exp ? expert_per_card - avail_exp : 0;
                auto_ram_gib = (double) spill_card * (double) NCARD / gib;
                if (log)
                    std::fprintf(stderr, "fnx: dynamic Q2 expert RAM %.2f GiB (lanes=%d, mtp=%d, pf_mib=%zu, auto_full=%d)\n",
                                 auto_ram_gib, cli_lanes, int(with_mtp), pf_mib, int(use_q2_auto_full));
            }
            ram_gib = auto_ram_gib;
        } else if (!ram_s && !FNX_Q4_35B && env_int("FNX_AUTO_RAM_GIB", 0)) {
            if (auto_ram_gib < 0) {
                constexpr double gib = 1ull << 30;
                const double expert_bytes = std::accumulate(bytes.begin(), bytes.end(), 0.0) * NEXP;
                size_t free_min = SIZE_MAX;
                for (const CardW& card : cards) {
                    ck(cudaSetDevice(card.dev), "expert budget device");
                    size_t free = 0, total = 0;
                    ck(cudaMemGetInfo(&free, &total), "expert budget memory");
                    free_min = std::min(free_min, free);
                }
                // Plain loads still need the non-expert tensors. On attach they already occupy VRAM.
                double pending = 0;
                if (!cards.front().bytes) {
                    for (const auto& tensor : g.tensors()) pending += tensor.second.nbytes;
                    pending = std::max(0.0, pending - expert_bytes - tok_embd->nbytes - ple_table->nbytes);
                }
                const auto pools = std::set<std::pair<size_t, size_t>>(sizes.begin(), sizes.end()).size();
                const double available = (free_min / gib - 2.0) * NCARD - pending / gib;
                auto_ram_gib = expert_auto_ram_gib(pools, expert_bytes / gib, available);
                std::fprintf(stderr, "fnx: auto expert RAM %.2f GiB (%zu pools, %.2f GiB estimated expert capacity)\n", auto_ram_gib, pools, available);
            }
            ram_gib = auto_ram_gib;
        }
#if !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75 && !FNX_HIP
        // Adjust only the fixed, whole-model 3 GiB target. The engine's
        // free-memory probe includes the savings already. Keep slack for
        // allocation granularity and leave the prompt staging reserve intact.
        if (!ram_s && !use_q2_dyn && !env_int("FNX_AUTO_RAM_GIB", 0) && arena && single_pass_load &&
            residency_ready_ && env_flag("FNX_DENSE_RESIDENCY_AUTO")) {
            size_t credit = SIZE_MAX;
            int width = 0;
            for (const CardW& card : cards) width += card.ff1 - card.ff0;
            for (const CardW& card : cards) {
                const size_t saved = dense_residency_credit(card);
                constexpr size_t slack = 32ull << 20;
                const size_t usable = saved > slack ? saved - slack : 0;
                credit = std::min(credit, usable * width / (card.ff1 - card.ff0));
            }
            ram_gib = std::max(0.0, ram_gib - double(credit) / (1ull << 30));
        }
#endif
        const double want = ram_gib * (1ull << 30);
        auto plan = expert_residency(sizes, score, NEXP, EXPERT_WINDOW_SLOTS, want, ram_extra);
        resident = std::move(plan.resident);
        if (log)
            std::fprintf(stderr, "fnx: %d of %d routed experts (%.1f GiB) in RAM, ranked by %s%s\n", plan.count, NL * NEXP, plan.moved / (1ull << 30),
                         have_prof ? prof : "uniform",
                         ram_extra ? (" (" + std::to_string(ram_extra) + " of them because VRAM was short)").c_str() : "");
        if (log && env_flag("FNX_EXPERT_PLACEMENT_STATS")) {
            constexpr double gib = 1ull << 30;
            const double total = std::accumulate(bytes.begin(), bytes.end(), 0.0) * NEXP;
            std::fprintf(stderr, "fnx: expert placement: %.3f GiB resident, %.3f GiB RAM-only, %.3f GiB host backing\n",
                         (total - plan.moved) / gib, plan.moved / gib, total / gib);
        }
    }
    residency_ready_ = true;
    planned_ram_extra_ = ram_extra;
}

namespace {
template <typename F>
void each_card(std::vector<CardW>& cards, F f) {
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c)
        th.emplace_back([&, c] {
            try {
                ck(cudaSetDevice(cards[c].dev), "cudaSetDevice");
                f(cards[c]);
            } catch (const std::exception& e) { errs[c] = e.what(); }
        });
    for (auto& t : th) t.join();
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) throw std::runtime_error("card " + std::to_string(c) + ": " + errs[c]);
}
}  // namespace

size_t Model::unplaced_non_arena_bytes(int card) const {
    if (experts_placed_ || card < 0 || card >= (int) cards.size()) return 0;
    const CardW& cw = cards[(size_t) card];
    if (resident.empty()) {
        size_t total = 0;
        for (const LayerW& L : cw.L)
            total += (size_t) NEXP * (L.gu_e_stride + L.down_e_stride) + (4ull << 20);
        return total;
    }
    const ExpertCache& ec = cw.ec;
    if (ec.n_slots <= 0) return 0;
    constexpr size_t kDriverAlign = 2ull << 20;
    auto align_up = [](size_t b, size_t a) { return (b + a - 1) / a * a; };
    size_t bytes = 0;
    for (int p = 0; p < ec.n_pools; ++p) {
        if (p == ec.arena_pool || ec.pool[p] != nullptr) continue;
        bytes += align_up((size_t) ec.n[p] * ec.slot_bytes[p], kDriverAlign) + kDriverAlign;
    }
    const size_t n_all = (size_t) NL * NEXP;
    const size_t tables = 4 * n_all * sizeof(char*) + n_all * sizeof(int) +
                          (size_t) ec.n_slots * (sizeof(int) + 1) + 2 * sizeof(ec.s0);
    bytes += align_up(tables, kDriverAlign);
    return bytes;
}

void Model::plan_experts() {
    if (!residency_ready_ || planned_ram_extra_ != ram_extra) choose_residency();
    for (CardW& c : cards) {
        if (!resident.empty()) plan_expert_cache(c, resident, arena ? &score : nullptr);
    }
}

void Model::place_experts_single_pass(const size_t* card_free, const size_t* card_base_need, size_t step_bytes,
                                      const std::function<size_t(int)>& stage_bytes_fn) {
#if !FNX_Q4_35B && !FNX_27B && FNX_ARCH == 75 && !FNX_HIP
    // Engine has already picked and allocated the prompt buffers. Revisit
    // the fixed RAM target now, before the first upload. The loop below
    // still checks actual free memory and can trim the proposed slot count.
    if (!std::getenv("FNX_EXPERT_RAM_GIB") && !env_int("FNX_AUTO_RAM_GIB", 0) &&
        !env_int("FNX_Q2_DYNAMIC_RAM", 0) && dense_residency_credit(cards.front()))
        choose_residency();
#endif
    // Pool geometry is fixed by the layers; only the slot counts change.
    const int n_pools = cards[0].ec.n_pools;
    std::vector<std::vector<size_t>> slot_bytes(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        const auto& ec = cards[c].ec;
        slot_bytes[c].assign(ec.slot_bytes, ec.slot_bytes + n_pools);
    }
    const int before = ram_extra;
    const int rounds = settle_expert_budget(ram_extra, NCARD, card_free, card_base_need, stage_bytes_fn,
        [&] {
            if (planned_ram_extra_ != ram_extra) choose_residency(false);
            plan_experts();
        },
        [&](int c) {
            const auto& ec = cards[c].ec;
            const int p = ec.arena_pool;
            return add_expert_bytes((size_t) ec.n[p] * ec.slot_bytes[p], unplaced_non_arena_bytes(c));
        },
        [&](const std::vector<size_t>& deficit, size_t margin) {
            return plan_single_pass_eviction(NCARD, n_pools, NEXP, EXPERT_WINDOW_SLOTS, cards[0].ec.pool_of,
                                             NL, slot_bytes, resident, score, deficit, margin);
        }, step_bytes);
    std::fprintf(stderr, "fnx: single-pass plan: %d rounds, %d extra, %d of %d routed experts in RAM\n",
                 rounds, ram_extra - before, NL * NEXP - cards[0].ec.n_slots, NL * NEXP);
    place_experts();
}

void Model::place_experts() {
    if (!residency_ready_ || planned_ram_extra_ != ram_extra) choose_residency();
    const bool async_dma = single_pass_load;
    each_card(cards, [&](CardW& c) {
        if (c.ec_host_gu.size() != (size_t) NL * NEXP) throw std::runtime_error("fnx: placing experts needs their host copies");
        const size_t before = c.bytes;
        Up up{c, nullptr, &c.expert_mem};
        if (resident.empty()) {   // every expert in VRAM: each layer's host copy is one block
            if (!async_dma) {
                for (int l = 0; l < NL; ++l) {
                    LayerW& L = c.L[(size_t) l];
                    L.gu_e.p = up.put<uint8_t>(c.ec_host_gu[(size_t) l * NEXP], (size_t) NEXP * L.gu_e_stride);
                    L.down_e.p = up.put<uint8_t>(c.ec_host_dn[(size_t) l * NEXP], (size_t) NEXP * L.down_e_stride);
                }
            } else {
                StreamGuard sg;
                ck(cudaStreamCreateWithFlags(&sg.st, cudaStreamNonBlocking), "place experts: stream");
                for (int l = 0; l < NL; ++l) {
                    LayerW& L = c.L[(size_t) l];
                    const size_t gu_b = (size_t) NEXP * L.gu_e_stride, dn_b = (size_t) NEXP * L.down_e_stride;
                    const char *s_gu = nullptr, *s_dn = nullptr;
                    cudaMemcpyKind k_gu = cudaMemcpyDefault, k_dn = cudaMemcpyDefault;
                    resolve_host_copy_ptr(c.ec_host_gu[(size_t) l * NEXP], s_gu, k_gu);
                    resolve_host_copy_ptr(c.ec_host_dn[(size_t) l * NEXP], s_dn, k_dn);
                    L.gu_e.p = up.alloc_dev<uint8_t>(gu_b);
                    L.down_e.p = up.alloc_dev<uint8_t>(dn_b);
                    ck(cudaMemcpyAsync(L.gu_e.p, s_gu, gu_b, k_gu, sg.st), "place experts: async gu");
                    ck(cudaMemcpyAsync(L.down_e.p, s_dn, dn_b, k_dn, sg.st), "place experts: async down");
                }
                ck(cudaStreamSynchronize(sg.st), "place experts: async sync");
            }
        } else {
            const std::vector<const char*> hgu = c.ec_host_gu, hdn = c.ec_host_dn;
            up.expert_cache(resident, hgu, hdn, arena ? &score : nullptr, async_dma);
        }
        c.expert_bytes = c.bytes - before;
    });
    experts_placed_ = true;
}

void Model::free_experts() {
    each_card(cards, [&](CardW& c) {
        for (void* p : c.expert_mem) ck(cudaFree(p), "free experts");
        c.expert_mem.clear();
        c.bytes -= c.expert_bytes;
        c.expert_bytes = 0;
        c.ec = ExpertCache{};
        c.ec_owner0.clear();
        c.ec_slot0.clear();
        for (LayerW& L : c.L) {
            L.gu_e.p = L.down_e.p = nullptr;
            L.gu_e.ep = L.down_e.ep = nullptr;
        }
    });
    experts_placed_ = false;
}

// ---------------------------------------------------------------- the holder's tables for a worker
// Per card what load_card stored (the geometry the constructor sets again): its pointers, the layers, the experts'
// host copies. card_fields lists them once for both directions; a field added to CardW without it fails the size check.
namespace {
static_assert(std::is_trivially_copyable<LayerW>::value && std::is_trivially_copyable<DW>::value, "layers copied as bytes");
struct Img {
    std::string s;
    size_t at = 0;
    template <typename T> void put(const T& v) { s.append((const char*) &v, sizeof v); }
    template <typename T> void get(T& v) {
        if (at + sizeof v > s.size()) throw std::runtime_error("fnx: the holder's image is short");
        std::memcpy((void*) &v, s.data() + at, sizeof v);
        at += sizeof v;
    }
    template <typename T> void put_vec(const std::vector<T>& v) {
        put((uint64_t) v.size());
        s.append((const char*) v.data(), v.size() * sizeof(T));
    }
    template <typename T> void get_vec(std::vector<T>& v) {
        uint64_t n = 0;
        get(n);
        if (at + n * sizeof(T) > s.size()) throw std::runtime_error("fnx: the holder's image is short");
        v.resize(n);
        std::memcpy((void*) v.data(), s.data() + at, n * sizeof(T));
        at += n * sizeof(T);
    }
};
template <typename F>
void card_fields(CardW& c, F f) {
    f(c.vmap), f(c.head_norm), f(c.head_down), f(c.head_up), f(c.out), f(c.ple_key), f(c.ple_value), f(c.ple_norm_key),
        f(c.ple_norm_query), f(c.ple_norm_conv), f(c.ple_conv), f(c.bytes), f(c.host_bytes);
}
#if !FNX_27B   // the 27B has no holder (plain loads only)
static_assert(sizeof(CardW) == (FNX_Q4_35B ? 1248 : 1280), "CardW changed: put what load_card stores in card_fields, then update this size");
#endif
// every address load_card stores, in a card and in a layer: a worker moves them to where it mapped the holder's memory
template <typename F>
void card_ptrs(CardW& c, F f) {
    auto q8 = [&](Q8S& s) { f(s.q), f(s.d); };
    auto dw = [&](DW& d) { f(d.p), q8(d.s), f(d.ep); };
    f(c.vmap), f(c.head_norm), q8(c.head_down), q8(c.head_up), dw(c.out), dw(c.ple_key), dw(c.ple_value), f(c.ple_norm_key),
        f(c.ple_norm_query), f(c.ple_norm_conv), f(c.ple_conv);
    for (LayerW& w : c.L) {
        for (int h = 0; h < 2; ++h) f(w.hc_norm[h]), q8(w.hc_down[h]), q8(w.hc_up[h]), f(w.hc_inj[h]);
        f(w.router), dw(w.qkv), dw(w.z), dw(w.ssm_out), dw(w.qkvz), f(w.ab), f(w.conv), f(w.alpha), f(w.beta), f(w.ssm_a),
            f(w.dt_bias), f(w.ssm_norm);
        dw(w.wq), dw(w.wk), dw(w.wv), dw(w.wo), f(w.q_norm), f(w.k_norm), f(w.idx_wq), f(w.idx_wk), dw(w.idx_qk), f(w.idx_qn),
            f(w.idx_kn);
        dw(w.gu_e), dw(w.down_e), dw(w.sh_gu), dw(w.sh_down);
    }
    for (const char*& p : c.ec_host_gu) f(p);
    for (const char*& p : c.ec_host_dn) f(p);
}
#if !FNX_27B
static_assert(sizeof(LayerW) == 952, "LayerW changed: put its new addresses in card_ptrs, then update this size");
#endif
}  // namespace

std::string Model::image() const {
    Img m;
    m.put((uint32_t) (hc_tp2 ? 0x32474d49 : 0x31474d49));   // IMG2: HC shards; IMG1: replicated
    for (const CardW& cc : cards) {
        CardW& c = const_cast<CardW&>(cc);
        card_fields(c, [&](auto& v) { m.put(v); });
        m.put_vec(c.L);
        m.put_vec(c.ec_host_gu);
        m.put_vec(c.ec_host_dn);
    }
    return m.s;
}

void Model::restore(const std::string& image, const Store& store) {
    Img m{image};
    uint32_t magic = 0;
    m.get(magic);
    hc_tp2 = magic == 0x32474d49;
    if (hc_tp2 && !hc_tp2_enabled()) throw std::runtime_error("holder uses TP2 HC shards; restart holder for replicated HC");
    if (!hc_tp2 && magic != 0x31474d49) throw std::runtime_error("fnx: not a holder's image");
    for (CardW& c : cards) {
        c.hc_tp2 = hc_tp2;
        card_fields(c, [&](auto& v) { m.get(v); });
        m.get_vec(c.L);
        m.get_vec(c.ec_host_gu);
        m.get_vec(c.ec_host_dn);
        if (c.L.size() != (size_t) NL) throw std::runtime_error("fnx: the holder's image has another layer count");
        card_ptrs(c, [&](auto& p) { store.move_ptr(p); });
    }
    if (m.at != image.size()) throw std::runtime_error("fnx: the holder's image is longer than its cards");
}

}  // namespace fnx

// The hashes are the IEEE float bytes from gguf-py 0.19.0 on these deterministic blocks.
#include "../src/tensor_convert.hpp"
#include <cstdio>

using namespace fnx;

static bool check(uint32_t type, size_t stride, uint64_t golden) {
    std::vector<uint8_t> bytes(8 * stride);
    uint32_t rng = 1931;
    for (auto& b : bytes) {
        rng = 1664525u * rng + 1013904223u;
        b = rng >> 24;
    }
    for (size_t k = 0; k < 8; ++k) {
        bytes[k*stride] = 0;
        bytes[k*stride+1] = k ? 0x34 : 0;
    }
    float ref[2048], actual[2048];
    conv::dequantize(type, bytes.data(), 2048, ref);
    uint64_t hash = 14695981039346656037ull;
    for (auto b : reinterpret_cast<const unsigned char(&)[sizeof ref]>(ref)) hash = (hash ^ b) * 1099511628211ull;
    if (hash != golden) return false;
    Tensor t;
    t.type = type;
    t.ne[0] = 2048;
    t.nbytes = bytes.size();
    t.data = bytes.data();
    std::vector<uint8_t> out;
    auto convert = type == T_IQ2_XS ? conv::repack_iq2_xs_to_q4_0 : conv::repack_iq2_xxs_to_q4_0;
    --t.nbytes;
    try { convert(t,out); return false; } catch (const std::runtime_error&) {}
    ++t.nbytes;
    convert(t, out);
    if (t.nbytes != 64*18 || t.type != T_Q4_0 || t.data != out.data() || t.shard != -1) return false;
    conv::dequantize(t.type, t.data, 2048, actual);
    for (int i = 0; i < 2048; ++i) {
        uint16_t h;
        std::memcpy(&h, out.data() + (i/32)*18, 2);
        if (!(std::fabs(actual[i] - ref[i]) <= 0.5f*conv::h2f(h))) return false;
    }
    return true;
}

static bool check_flash_load_conversions() {
    uint8_t q5[22] = {};
    q5[1] = 0x3c;   // d = 1
    q5[2] = 1;
    q5[4] = 2;
    q5[6] = 0x21;
    q5[7] = 0x43;
    float values[256];
    conv::dequantize(T_Q5_0, q5, 32, values);
    if (values[0] != 1 || values[1] != -13 || values[16] != -14 || values[17] != 4) return false;

    uint8_t q3[110] = {};
    q3[109] = 0x3c;
    q3[96] = 0xf1; q3[97] = 0x02; q3[103] = 0x30;  // low scale bits
    q3[104] = 0x12; q3[105] = 2; q3[107] = 0x80;   // high scale bits
    q3[0] = 0x11;                                  // positive codes in groups 0 and 8
    q3[32] = 2; q3[48] = 3; q3[64] = 1; q3[80] = 0x80;
    conv::dequantize(T_Q3_K, q3, 256, values);
    if (values[0] != 2 || values[16] != -2 || values[128] != -1 || values[240] != -6) return false;

    uint8_t iq1[56] = {};
    // Scale 0x3c00, first two groups scaled by 3 and the next two by 7.
    iq1[48] = 1 | (3 << 3);
    iq1[53] = 0xc0;
    iq1[55] = 0x30;
    iq1[32] = 0x81;   // group 0 uses grid 256, group 1 uses negative delta
    iq1[0] = 1;       // grid 257
    conv::dequantize(T_IQ1_M, iq1, 256, values);
    if (values[8] != -3.375f || values[16] != -6.125f || values[32] != -0.875f) return false;

    Tensor t{};
    t.name = "routed IQ1_M";
    t.type = T_IQ1_M;
    t.ne[0] = 256;
    t.nbytes = sizeof iq1;
    t.data = iq1;
    std::vector<uint8_t> out;
    conv::repack_small_iq_to_q4_0(t, T_IQ1_M, out);
    float repacked[256];
    conv::dequantize(t.type, t.data, 256, repacked);
    return t.type == T_Q4_0 && out.size() == 144 && std::fabs(repacked[16] - values[16]) < 0.44f;
}

int main() {
    if (!check(T_IQ2_XXS, 66, 0xed8cb3e6aa9fe189ull)) return 1;
    if (!check(T_IQ2_XS, 74, 0xb7fb238a81cbb9ceull)) return 1;
    uint8_t iq3[110];
    for (int i = 0; i < 110; ++i) iq3[i] = (uint8_t)i;
    iq3[1] = 52;
    float ref[256];
    conv::dequantize(T_IQ3_S, iq3, 256, ref);
    uint64_t hash = 14695981039346656037ull;
    for (auto b : reinterpret_cast<const unsigned char(&)[sizeof ref]>(ref)) hash = (hash ^ b) * 1099511628211ull;
    if (hash != 0xaa91ec2cefafdc42ull) return 1;
    if (!check_flash_load_conversions()) return 1;
    std::puts("IQ2 repack and IQ3_S, Q3_K, Q5_0, IQ1_M conversion: PASS");
}

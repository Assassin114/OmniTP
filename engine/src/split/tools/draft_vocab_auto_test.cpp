// CPU only: compile as C++17 and run in any directory.
#include "draft_vocab_auto.hpp"

#include <chrono>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace fs = std::filesystem;

static void setting(const char* key, const char* value) {
#ifdef _WIN32
    _putenv_s(key, value);
#else
    if (*value) setenv(key, value, 1);
    else unsetenv(key);
#endif
}

static void write_ids(const fs::path& file, int count = 64000, int first = 0) {
    fs::create_directories(file.parent_path());
    std::vector<int32_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    ids.front() = first;
    std::ofstream out(file, std::ios::binary);
    if (!out.write(reinterpret_cast<const char*>(ids.data()), count * 4)) throw std::runtime_error("fixture");
}

struct Sandbox {
    fs::path previous = fs::current_path();
    fs::path root = fs::temp_directory_path() / ("df2-auto-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Sandbox() {
        if (!fs::create_directory(root)) throw std::runtime_error("sandbox");
        fs::current_path(root);
    }
    ~Sandbox() {
        fs::current_path(previous);
        fs::remove_all(root);
    }
};

int main() try {
    Sandbox sandbox;
    if (!sfnx::is_gguf_path("model.GgUf") || sfnx::is_gguf_path("dir") || sfnx::is_gguf_path("model.gguf.bak"))
        throw std::runtime_error("GGUF detection");
    setting("FNX_DF2_AUTO_VOCAB", "");
    setting("FNX_MTP_AUTO_VOCAB", "");
    const fs::path name = "draft_vocab_qwen_64k.bin";
    const fs::path model = "model", exe = "pack/engines", data = "data";
    const std::string old = (model / "draft_vocab.bin").string();
    auto expect = [](const std::string& result, const fs::path& wanted) {
        if (wanted.empty() ? !result.empty() : result.empty() || !fs::equivalent(result, wanted))
            throw std::runtime_error("got '" + result + "', wanted '" + wanted.string() + "'");
    };
    auto resolve = [&](bool mtp = false, const std::string& original = {}, int vocab = 248320) {
        return sfnx::resolve_auto_draft_vocab(mtp ? "model" : "model/test.pack", vocab, "pack/engines/sfnx", mtp, original);
    };
    fs::create_directories(exe);
#ifndef FNX_DIR
    expect(resolve(), {});
#endif
    write_ids(exe.parent_path() / data / name);
    expect(resolve(), {});
    expect(resolve(true), {});
    expect(sfnx::resolve_auto_draft_vocab("model/test.gguf", 248320, "pack/engines/sfnx", true, {}, true),
           exe.parent_path() / data / name);
    setting("FNX_DF2_AUTO_VOCAB", "1");
    setting("FNX_MTP_AUTO_VOCAB", "1");
    for (auto base : {exe.parent_path() / data, exe / data, exe, model / data, model, data, fs::path(".")}) {
        write_ids(base / name);
        expect(resolve(), base / name);
    }
    expect(resolve(false, {}, 248321), {});
    expect(sfnx::resolve_auto_draft_vocab("weights.bin", 248320, nullptr, true, {}), name);
    for (int first : {1, -1, 248320}) {
        write_ids(fs::path(".") / name, 64000, first);
        expect(resolve(), data / name);
    }
    write_ids(fs::path(".") / name, 63999);
    expect(resolve(), data / name);
    setting("FNX_DF2_AUTO_VOCAB", "0");
    expect(resolve(), {});
    expect(resolve(true, old), data / name);
    const auto custom = model / "custom.bin";
    write_ids(custom, 106299);
    expect(resolve(true, custom.string()), custom);
    for (int count : {64000, 65536, 65537, 106299}) {
        write_ids(old, count);
        expect(resolve(true, old), count > 65536 ? data / name : fs::path(old));
        expect(resolve(true), count > 65536 ? data / name : fs::path{});
    }
    setting("FNX_MTP_AUTO_VOCAB", "0");
    expect(sfnx::resolve_auto_draft_vocab("model", 248320, "pack/engines/sfnx", true, old, true), old);
    expect(resolve(true, old), old);
    expect(resolve(true), {});
    setting("FNX_DF2_AUTO_VOCAB", "1");
    expect(resolve(), data / name);
    setting("FNX_MTP_AUTO_VOCAB", "1");
    expect(resolve(true, old), data / name);
    std::ofstream(old, std::ios::app | std::ios::binary).put('x');
    expect(resolve(true, old), old);
    // V3-09: Bilingual union (96K..128K) auto vocab discovery, fallback to 64K, and "full" opt-out.
    const fs::path bi_name = "draft_vocab_qwen_bilingual.bin";
    const fs::path k128_name = "draft_vocab_qwen_128k.bin";
    const fs::path k96_name = "draft_vocab_qwen_96k.bin";
    setting("FNX_DF2_AUTO_VOCAB", "full");
    expect(resolve(), {});
    setting("FNX_DF2_AUTO_VOCAB", "bilingual");
    expect(resolve(), data / name);   // falls back to 64K when bilingual bin does not exist yet
    write_ids(data / bi_name, 112000);
    expect(resolve(), data / bi_name);
    write_ids(data / k128_name, 128000);
    setting("FNX_DF2_AUTO_VOCAB", "128k");
    expect(resolve(), data / k128_name);
    write_ids(data / k96_name, 96000);
    setting("FNX_DF2_AUTO_VOCAB", "96k");
    expect(resolve(), data / k96_name);
    // Reject invalid size (95999) and fall back to valid bilingual bin
    write_ids(data / k96_name, 95999);
    expect(resolve(), data / bi_name);
    std::cout << "draft_vocab_auto: OK\n";
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}

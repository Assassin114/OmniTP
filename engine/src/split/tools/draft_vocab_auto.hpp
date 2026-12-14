#pragma once

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace sfnx {

inline bool is_gguf_path(const std::string& path) {
    const auto ext = std::filesystem::path(path).extension().string();
    return ext.size() == 5 && (ext[1] == 'g' || ext[1] == 'G') && (ext[2] == 'g' || ext[2] == 'G') &&
           (ext[3] == 'u' || ext[3] == 'U') && (ext[4] == 'f' || ext[4] == 'F');
}

// Call only when --draft-vocab was omitted. existing_mtp_vocab is the
// implicit directory default, never a CLI override. An empty result leaves
// selection to the loader (full head or its usual directory default).
inline std::string resolve_auto_draft_vocab(const std::string& hint_path, int model_vocab, const char* argv0,
                                            bool is_mtp, const std::string& existing_mtp_vocab,
                                            bool auto_by_default = false) {
    namespace fs = std::filesystem;
    const char* setting = std::getenv(is_mtp ? "FNX_MTP_AUTO_VOCAB" : "FNX_DF2_AUTO_VOCAB");
    const bool enabled = setting && *setting ? *setting != '0' : auto_by_default;
    if (model_vocab != 248320 || !enabled) return existing_mtp_vocab;

    std::error_code ec;
    const fs::path hint(hint_path);
    const bool directory = fs::is_directory(hint, ec);
    const fs::path model = directory ? hint : hint.parent_path();
    const fs::path original = model / "draft_vocab.bin";
    if (!existing_mtp_vocab.empty() && (!is_mtp || !directory ||
        fs::path(existing_mtp_vocab).lexically_normal() != original.lexically_normal())) return existing_mtp_vocab;
    if (is_mtp && directory && fs::exists(original, ec)) {
        const auto bytes = fs::file_size(original, ec);
        // A small or malformed existing subset belongs to the original loader.
        if (ec || bytes % 4 || bytes <= 65536 * 4) return existing_mtp_vocab;
    }

    constexpr auto name = "draft_vocab_qwen_64k.bin";
    std::vector<fs::path> paths = {name, fs::path("data") / name};
    if (!model.empty()) {
        paths.push_back(model / name);
        paths.push_back(model / "data" / name);
    }
    if (argv0 && *argv0) {
        const auto exe = fs::absolute(argv0, ec).parent_path();
        if (!ec) {
            paths.push_back(exe / name);
            paths.push_back(exe / "data" / name);
            paths.push_back(exe.parent_path() / "data" / name);
        }
    }
    paths.emplace_back(fs::path("engine/src/split/data") / name);
#ifdef FNX_DIR
    paths.emplace_back(fs::path(FNX_DIR) / "data" / name);
#endif
    for (const auto& path : paths) {
        if (!fs::is_regular_file(path, ec) || fs::file_size(path, ec) != 64000 * 4) continue;
        std::ifstream file(path, std::ios::binary);
        std::vector<std::uint32_t> ids(64000);
        if (!file.read(reinterpret_cast<char*>(ids.data()), ids.size() * 4)) continue;
        std::vector<bool> seen(model_vocab);
        bool valid = true;
        for (auto id : ids) {
            if (id >= seen.size() || seen[id]) {
                valid = false;
                break;
            }
            seen[id] = true;
        }
        if (valid) return path.string();
    }
    return existing_mtp_vocab;
}

} // namespace sfnx

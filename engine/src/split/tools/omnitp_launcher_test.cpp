#define OMNITP_LAUNCHER_TEST
#include "omnitp_launcher.cpp"
#include <chrono>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void integer(std::ostream& out, uint64_t value, unsigned size) {
    for (unsigned i = 0; i < size; ++i) out.put(static_cast<char>(value >> (8 * i)));
}

void string(std::ostream& out, std::string_view value) {
    integer(out, value.size(), 8);
    out << value;
}

void gguf(const fs::path& path, unsigned version, unsigned blocks, unsigned embedding, unsigned experts) {
    std::ofstream out(path, std::ios::binary);
    out << "GGUF";
    integer(out, version, 4);
    integer(out, 0, 8);
    integer(out, 5, 8);
    for (const auto& pair : {std::pair{"block_count", blocks}, {"embedding_length", embedding},
                             {"expert_count", experts}}) {
        string(out, std::string("qwen4exp.") + pair.first);
        integer(out, 4, 4);
        integer(out, pair.second, 4);
    }
    string(out, "tokenizer.ggml.tokens");
    integer(out, 9, 4);
    integer(out, 8, 4);
    integer(out, 2, 8);
    string(out, "one");
    string(out, "two");
    string(out, "general.architecture");
    integer(out, 8, 4);
    string(out, "qwen4exp");
}

void invalid(const fs::path& path, std::string_view expected) {
    try {
        omnitp::identify_model(path);
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        require(message.find(expected) != std::string::npos && message.find("--omnitp-model") != std::string::npos,
                "invalid GGUF diagnostic");
        return;
    }
    throw std::runtime_error("accepted invalid GGUF");
}
}  // namespace

int main() {
    try {
        const auto temporary = fs::temp_directory_path() / ("omnitp-cpu-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        require(fs::create_directory(temporary), "could not create isolated temp directory");
        struct Temp {
            fs::path path;
            ~Temp() { std::error_code error; fs::remove_all(path, error); }
        } temp{temporary};
        const auto file = temp.path / "header.gguf";
        invalid(file, "cannot open GGUF");
        std::ofstream(file, std::ios::binary) << "TEST";
        invalid(file, "invalid GGUF magic");
        gguf(file, 2, 41, 2048, 256);
        require(omnitp::identify_model(file) == "q4_35b", "Qwen4 geometry");
        gguf(file, 3, 48, 2560, 512);
        require(omnitp::identify_model(file) == "fnx", "Flash-Next geometry");
        fs::resize_file(file, fs::file_size(file) - 4);
        invalid(file, "truncated");
        gguf(file, 3, 48, 2560, 256);
        invalid(file, "architecture=qwen4exp block_count=48 embedding_length=2560 expert_count=256");

        auto options = omnitp::parse({"--serve", "--omnitp-dry-run", "--native", "a b.gguf",
                                       "--omnitp-model", "q4_35b", "", "--kv", "int8", "--omnitp-cards", "2"},
                                      {{"model", "fnx"}, {"transport", "auto"}, {"arch", "75"}});
        require(options.info && options.cards == 2 && options.arch == "75" && options.model == "q4_35b",
                "launcher options or precedence");
        require(options.args == std::vector<std::string>{"--serve", "--native", "a b.gguf", "", "--kv", "int8"},
                "engine arguments changed");
        require(options.native == "a b.gguf", "native path");

        omnitp::Hardware hardware{2, "75", true, {}};
        const auto hr = omnitp::module_paths(temp.path, options, hardware, "hostring");
        fs::create_directories(hr[1].parent_path());
        std::ofstream{hr[1]};
        require(omnitp::route(temp.path, options, hardware).module == hr[1], "HostRing source-tree fallback");
        fs::create_directories(hr[0].parent_path());
        std::ofstream{hr[0]};
        require(omnitp::route(temp.path, options, hardware).module == hr[0], "flattened module takes precedence");
        const auto nv = omnitp::module_paths(temp.path, options, hardware, "nvlink");
        std::ofstream{nv[0]};
        require(omnitp::route(temp.path, options, hardware).module == nv[0], "P2P with NVLink installed");
        hardware.p2p = false;
        require(omnitp::route(temp.path, options, hardware).module == hr[0], "P2P unavailable");
        options.transport = "nvlink";
        require(omnitp::route(temp.path, options, hardware).module == nv[0], "explicit NVLink");
        options.arch = "86";
        require(omnitp::route(temp.path, options, hardware).paths[0].filename().u8string().find("-sm86-") !=
                std::string::npos, "explicit module architecture");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

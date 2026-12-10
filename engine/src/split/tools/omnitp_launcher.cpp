#ifndef _WIN32
#include <dlfcn.h>
#include <unistd.h>
#else
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
namespace omnitp {

#ifdef _WIN32
constexpr auto suffix = ".exe";
#else
constexpr auto suffix = "";
#endif

struct Options {
    std::string model = "auto";
    std::string transport = "auto";
    std::string arch;
    fs::path engines;
    int cards = 0;
    bool info = false;
    bool help = false;
    fs::path native;
    std::vector<std::string> args;
};

int number(std::string_view value, std::string_view option) {
    int result = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end || result < 0)
        throw std::runtime_error(std::string(option) + ": expected a nonnegative integer");
    return result;
}

Options parse(const std::vector<std::string>& args,
              const std::map<std::string, std::string>& environment = {}) {
    Options options;
    std::map<std::string, std::string> values{
        {"model", "auto"}, {"transport", "auto"}, {"cards", "0"},
        {"arch", ""}, {"engines-dir", ""}};
    for (auto& entry : values) {
        const auto it = environment.find(entry.first);
        if (it != environment.end() && !it->second.empty()) entry.second = it->second;
    }
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& arg = args[i];
        if (arg == "--omnitp-dry-run" || arg == "--omnitp-info") {
            options.info = true;
        } else if (arg == "--omnitp-help") {
            options.help = true;
        } else if (arg.rfind("--omnitp-", 0) == 0) {
            auto it = values.find(arg.substr(9));
            if (it == values.end()) throw std::runtime_error("unknown launcher option: " + arg);
            if (++i == args.size() || args[i].empty() || args[i].rfind("--", 0) == 0)
                throw std::runtime_error("missing value for " + arg);
            it->second = args[i];
        } else {
            options.args.push_back(arg);
            if (arg == "--native" && i + 1 < args.size() && args[i + 1].rfind("--", 0) != 0) {
                options.native = fs::u8path(args[++i]);
                options.args.push_back(args[i]);
            }
        }
    }
    if (options.help) return options;
    options.model = values.at("model");
    options.transport = values.at("transport");
    options.cards = number(values.at("cards"), "--omnitp-cards");
    options.arch = values.at("arch");
    options.engines = fs::u8path(values.at("engines-dir"));
    if (options.model != "auto" && options.model != "q4_35b" && options.model != "fnx")
        throw std::runtime_error("--omnitp-model expects auto, q4_35b, or fnx");
    if (options.transport != "auto" && options.transport != "nvlink" && options.transport != "hostring")
        throw std::runtime_error("--omnitp-transport expects auto, nvlink, or hostring");
    if (!options.arch.empty()) {
        const int arch = number(options.arch, "--omnitp-arch");
        if (arch < 10) throw std::runtime_error("--omnitp-arch expects a compute capability such as 75");
        options.arch = std::to_string(arch);
    }
    return options;
}

class Metadata {
    std::ifstream stream;
    uint64_t remaining = 0;

    void require(uint64_t count) {
        if (count > remaining) throw std::runtime_error("truncated GGUF metadata");
        remaining -= count;
    }

public:
    explicit Metadata(const fs::path& path) : stream(path, std::ios::binary | std::ios::ate) {
        if (!stream) throw std::runtime_error("cannot open GGUF: " + path.u8string());
        const auto size = stream.tellg();
        if (size < 0) throw std::runtime_error("cannot determine GGUF size");
        remaining = static_cast<uint64_t>(size);
        stream.seekg(0);
    }

    uint64_t integer(unsigned count) {
        require(count);
        uint64_t result = 0;
        for (unsigned i = 0; i < count; ++i) {
            const auto byte = stream.get();
            if (byte == EOF) throw std::runtime_error("truncated GGUF metadata");
            result |= static_cast<uint64_t>(byte) << (8 * i);
        }
        return result;
    }

    void skip(uint64_t count) {
        require(count);
        if (!stream.seekg(static_cast<std::streamoff>(count), std::ios::cur))
            throw std::runtime_error("cannot skip GGUF metadata");
    }

    std::string string() {
        const auto size = integer(8);
        if (size > 65536) throw std::runtime_error("oversized GGUF metadata key or architecture");
        require(size);
        std::string value(static_cast<size_t>(size), '\0');
        if (!stream.read(value.data(), static_cast<std::streamsize>(size)))
            throw std::runtime_error("truncated GGUF metadata string");
        return value;
    }

    void skip_value(uint64_t type) {
        const std::array<unsigned, 13> widths{1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        uint64_t count = 1;
        if (type == 9) {
            type = integer(4);
            count = integer(8);
        }
        if (type == 8) {
            while (count-- > 0) skip(integer(8));
        } else if (type < widths.size() && widths[type] != 0) {
            const auto width = widths[type];
            if (count > remaining / width) throw std::runtime_error("truncated GGUF metadata array");
            skip(count * width);
        } else {
            throw std::runtime_error("invalid GGUF metadata type");
        }
    }
};

struct Geometry {
    std::string arch;
    std::map<std::string, uint64_t> dimensions;

    std::string dimension(const char* name) const {
        const auto it = dimensions.find(arch + "." + name);
        return it == dimensions.end() ? "?" : std::to_string(it->second);
    }

    std::string describe() const {
        return "architecture=" + (arch.empty() ? "?" : arch)
             + " block_count=" + dimension("block_count")
             + " embedding_length=" + dimension("embedding_length")
             + " expert_count=" + dimension("expert_count");
    }
};

std::string identify_model(const fs::path& path) {
    Geometry geometry;
    try {
        if (path.empty()) throw std::runtime_error("missing --native <path>");
        Metadata meta(path);
        if (meta.integer(4) != 0x46554747) throw std::runtime_error("invalid GGUF magic");
        const auto version = meta.integer(4);
        if (version != 2 && version != 3) throw std::runtime_error("expected GGUF v2 or v3");
        meta.integer(8);  // tensor count
        const auto keys = meta.integer(8);
        for (uint64_t i = 0; i < keys; ++i) {
            const auto key = meta.string();
            const auto type = meta.integer(4);
            if (key == "general.architecture" && type == 8) {
                geometry.arch = meta.string();
            } else if (const auto dot = key.rfind('.'); dot != std::string::npos &&
                       (key.compare(dot, key.size(), ".block_count") == 0 ||
                        key.compare(dot, key.size(), ".embedding_length") == 0 ||
                        key.compare(dot, key.size(), ".expert_count") == 0) &&
                       (type == 4 || type == 5 || type == 10 || type == 11)) {
                geometry.dimensions[key] = meta.integer(type < 10 ? 4 : 8);
            } else {
                meta.skip_value(type);
            }
        }
        if (geometry.arch == "qwen4exp") {
            const auto blocks = geometry.dimension("block_count");
            const auto embedding = geometry.dimension("embedding_length");
            const auto experts = geometry.dimension("expert_count");
            if (blocks == "41" && embedding == "2048" && experts == "256") return "q4_35b";
            if (blocks == "48" && embedding == "2560" && experts == "512") return "fnx";
        }
        throw std::runtime_error("unsupported model geometry");
    } catch (const std::runtime_error& error) {
        throw std::runtime_error(std::string(error.what()) + " (" + geometry.describe()
                                 + "); use --omnitp-model q4_35b|fnx to select explicitly");
    }
}

struct Hardware {
    int cards = 0;
    std::string arch;
    bool p2p = false;
    std::vector<std::string> names;
};

class Driver {
#ifdef _WIN32
    HMODULE library = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
    void* library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
#endif

public:
    Driver() {
        if (!library) throw std::runtime_error("cannot load the NVIDIA CUDA driver");
    }
    ~Driver() {
#ifdef _WIN32
        FreeLibrary(library);
#else
        dlclose(library);
#endif
    }
    Driver(const Driver&) = delete;
    Driver& operator=(const Driver&) = delete;

    template <typename... Args>
    auto function(const char* name) const {
#ifdef _WIN32
        const auto symbol = GetProcAddress(library, name);
        using Function = int (WINAPI*)(Args...);
#else
        const auto symbol = dlsym(library, name);
        using Function = int (*)(Args...);
#endif
        if (!symbol) throw std::runtime_error(std::string("missing CUDA driver function ") + name);
        return reinterpret_cast<Function>(symbol);
    }
};

void check_cuda(int result, const char* function) {
    if (result)
        throw std::runtime_error(std::string(function) + " failed with CUDA error " + std::to_string(result));
}

Hardware probe(const Options& options) {
    const Driver driver;
    check_cuda(driver.function<unsigned>("cuInit")(0), "cuInit");
    int visible = 0;
    check_cuda(driver.function<int*>("cuDeviceGetCount")(&visible), "cuDeviceGetCount");
    Hardware hardware;
    hardware.cards = options.cards ? options.cards : visible;
    if (hardware.cards < 1 || hardware.cards > visible)
        throw std::runtime_error("requested " + std::to_string(hardware.cards) + " cards, visible "
                                 + std::to_string(visible));
    const auto get = driver.function<int*, int>("cuDeviceGet");
    const auto name = driver.function<char*, int, int>("cuDeviceGetName");
    const auto attr = driver.function<int*, int, int>("cuDeviceGetAttribute");
    const auto peer = driver.function<int*, int, int>("cuDeviceCanAccessPeer");
    std::vector<int> devices(hardware.cards);
    for (int i = 0; i < hardware.cards; ++i) {
        int& device = devices[i];
        check_cuda(get(&device, i), "cuDeviceGet");
        char buffer[256]{};
        check_cuda(name(buffer, sizeof(buffer), device), "cuDeviceGetName");
        hardware.names.emplace_back(buffer);
        int major = 0, minor = 0;
        check_cuda(attr(&major, 75, device), "cuDeviceGetAttribute(major)");
        check_cuda(attr(&minor, 76, device), "cuDeviceGetAttribute(minor)");
        const auto arch = std::to_string(major) + std::to_string(minor);
        if (i && hardware.arch != arch)
            throw std::runtime_error("mixed compute capabilities: sm_" + hardware.arch + " and sm_" + arch);
        hardware.arch = arch;
    }
    hardware.p2p = hardware.cards > 1;
    for (int from : devices) {
        for (int to : devices) {
            if (from == to) continue;
            int access = 0;
            if (peer(&access, from, to) != 0 || !access) hardware.p2p = false;
        }
    }
    return hardware;
}

std::array<fs::path, 2> module_paths(const fs::path& directory, const Options& options,
                                    const Hardware& hardware, const std::string& transport) {
    const auto engines = options.engines.empty() ? directory / "engines" : fs::absolute(options.engines);
    const auto& arch = options.arch.empty() ? hardware.arch : options.arch;
    const auto variant = options.model + "-sm" + arch;
    const auto tp = std::to_string(hardware.cards);
    return {engines / ("omnitp-" + variant + "-tp" + tp + "-" + transport + suffix),
            directory / (variant + "-" + transport) / "split" / ("omnitp-tp" + tp + suffix)};
}

fs::path find_module(const std::array<fs::path, 2>& paths) {
    for (const auto& path : paths) {
        std::error_code error;
        if (fs::is_regular_file(path, error)) return path;
    }
    return {};
}

struct Route {
    std::string transport;
    std::array<fs::path, 2> paths;
    fs::path module;
};

Route route(const fs::path& directory, const Options& options, const Hardware& hardware) {
    auto resolve = [&](const std::string& transport) {
        const auto paths = module_paths(directory, options, hardware, transport);
        return Route{transport, paths, find_module(paths)};
    };
    if (options.transport != "auto") return resolve(options.transport);
    if (hardware.p2p) {
        const auto nvlink = resolve("nvlink");
        if (!nvlink.module.empty()) return nvlink;
    }
    return resolve("hostring");
}

std::vector<fs::path> installed_modules(const fs::path& directory, const fs::path& engines) {
    const auto collect = [](const fs::path& root, const auto& add) {
        std::error_code error;
        for (fs::directory_iterator it(root, error), end; !error && it != end; it.increment(error))
            add(it->path());
    };
    std::vector<fs::path> modules;
    const auto add = [&](const fs::path& path) {
        std::error_code error;
        if (path.filename().u8string().rfind("omnitp-", 0) == 0 && fs::is_regular_file(path, error))
            modules.push_back(path);
    };
    collect(engines, add);
    collect(directory, [&](const fs::path& path) {
        const auto name = path.filename().u8string();
        if (name.rfind("q4_35b-sm", 0) == 0 || name.rfind("fnx-sm", 0) == 0)
            collect(path / "split", add);
    });
    std::sort(modules.begin(), modules.end());
    return modules;
}

#ifndef OMNITP_LAUNCHER_TEST
#ifdef _WIN32
std::wstring environment(const wchar_t* key) {
    const auto size = GetEnvironmentVariableW(key, nullptr, 0);
    if (!size) return {};
    std::wstring value(size, L'\0');
    const auto written = GetEnvironmentVariableW(key, value.data(), size);
    if (written >= size) throw std::runtime_error("environment changed while reading");
    value.resize(written);
    return value;
}

std::runtime_error win_error(const char* context, DWORD error = GetLastError()) {
    return std::runtime_error(std::string(context) + " failed with Windows error " + std::to_string(error));
}

struct Handle {
    HANDLE value = nullptr;
    ~Handle() { if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value); }
};

std::wstring quote(std::wstring_view arg) {
    std::wstring result = L"\"";
    size_t slashes = 0;
    for (wchar_t c : arg) {
        if (c == L'\\') {
            ++slashes;
            continue;
        }
        result.append(c == L'"' ? 2 * slashes + 1 : slashes, L'\\');
        result.push_back(c);
        slashes = 0;
    }
    result.append(2 * slashes, L'\\');
    result.push_back(L'"');
    return result;
}

fs::path executable_path() {
    std::wstring path(32768, L'\0');
    const auto length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (!length || length >= path.size()) throw win_error("GetModuleFileNameW");
    path.resize(length);
    return path;
}

int launch(const fs::path& directory, const fs::path& module, const std::vector<std::string>& args) {
    std::vector<fs::path> prefixes{directory / "runtime", directory};
    const auto cuda = environment(L"CUDA_PATH");
    if (!cuda.empty()) {
        prefixes.emplace_back(fs::path(cuda) / "bin" / "x64");
        prefixes.emplace_back(fs::path(cuda) / "bin");
    }
    std::wstring path;
    for (const auto& prefix : prefixes)
        if (fs::is_directory(prefix)) path += prefix.native() + L";";
    path += environment(L"PATH");
    if (!SetEnvironmentVariableW(L"PATH", path.c_str())) throw win_error("SetEnvironmentVariableW");

    std::wstring command = quote(module.native());
    for (const auto& arg : args) command += L" " + quote(fs::u8path(arg).native());
    Handle job{CreateJobObjectW(nullptr, nullptr)};
    if (!job.value) throw win_error("CreateJobObjectW");
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job.value, JobObjectExtendedLimitInformation, &limits, sizeof(limits)))
        throw win_error("SetInformationJobObject");

    // Attach to the job atomically at creation, even when the launcher is already in a parent job.
    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof(startup);
    const auto copy_std = [](DWORD kind, Handle& copy) {
        const auto original = GetStdHandle(kind);
        if (!original || original == INVALID_HANDLE_VALUE) {
            copy.value = CreateFileW(L"NUL", kind == STD_INPUT_HANDLE ? GENERIC_READ : GENERIC_WRITE,
                                     FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
            if (copy.value == INVALID_HANDLE_VALUE || !SetHandleInformation(copy.value, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT))
                throw win_error("open standard stream");
        } else if (!DuplicateHandle(GetCurrentProcess(), original, GetCurrentProcess(), &copy.value, 0,
                                    TRUE, DUPLICATE_SAME_ACCESS)) {
            throw win_error("DuplicateHandle");
        }
        return copy.value;
    };
    Handle input, output, errors;
    auto& stdio = startup.StartupInfo;
    stdio.hStdInput = copy_std(STD_INPUT_HANDLE, input);
    stdio.hStdOutput = copy_std(STD_OUTPUT_HANDLE, output);
    stdio.hStdError = copy_std(STD_ERROR_HANDLE, errors);
    stdio.dwFlags = STARTF_USESTDHANDLES;
    HANDLE handles[]{input.value, output.value, errors.value};
    SIZE_T bytes = 0;
    InitializeProcThreadAttributeList(nullptr, 2, 0, &bytes);
    std::vector<unsigned char> storage(bytes);
    startup.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
    if (!InitializeProcThreadAttributeList(startup.lpAttributeList, 2, 0, &bytes))
        throw win_error("InitializeProcThreadAttributeList");
    struct Attributes {
        LPPROC_THREAD_ATTRIBUTE_LIST value;
        ~Attributes() { DeleteProcThreadAttributeList(value); }
    } attributes{startup.lpAttributeList};
    if (!UpdateProcThreadAttribute(attributes.value, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST,
                                   &job.value, sizeof(job.value), nullptr, nullptr) ||
        !UpdateProcThreadAttribute(attributes.value, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                   handles, sizeof(handles), nullptr, nullptr))
        throw win_error("UpdateProcThreadAttribute");
    PROCESS_INFORMATION info{};
    DWORD flags = EXTENDED_STARTUPINFO_PRESENT;
    if (GetConsoleCP() == 0) flags |= CREATE_NO_WINDOW;
    if (!CreateProcessW(module.c_str(), command.data(), nullptr, nullptr, TRUE,
                        flags, nullptr, nullptr, &startup.StartupInfo, &info))
        throw win_error("CreateProcessW");
    Handle process{info.hProcess}, thread{info.hThread};
    DWORD code = 0;
    if (WaitForSingleObject(process.value, INFINITE) != WAIT_OBJECT_0 ||
        !GetExitCodeProcess(process.value, &code))
        throw win_error("waiting for engine");
    return static_cast<int>(code);
}
#else
fs::path executable_path() { return fs::read_symlink("/proc/self/exe"); }

int launch(const fs::path& directory, const fs::path& module, const std::vector<std::string>& args) {
    const auto runtime = directory / "runtime";
    if (fs::is_directory(runtime)) {
        const char* existing = std::getenv("LD_LIBRARY_PATH");
        auto path = runtime.string();
        if (existing && *existing) path += std::string(":") + existing;
        if (setenv("LD_LIBRARY_PATH", path.c_str(), 1) != 0)
            throw std::runtime_error("cannot set LD_LIBRARY_PATH");
    }
    auto name = module.string();
    std::vector<char*> argv{name.data()};
    for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
    argv.push_back(nullptr);
    execv(module.c_str(), argv.data());
    throw std::system_error(errno, std::generic_category(), "execv " + name);
}
#endif

void help() {
    std::cerr << u8"OmniTP 统一启动器 / model and transport launcher\n"
        "  omnitp --native <GGUF> [engine options / 引擎参数]\n"
        "  --omnitp-dry-run | --omnitp-info  显示路由 / inspect without starting\n"
        "  --omnitp-transport auto|nvlink|hostring  (OMNITP_TRANSPORT)\n"
        "  --omnitp-model auto|q4_35b|fnx  (OMNITP_MODEL)\n"
        "  --omnitp-cards <N>  (OMNITP_CARDS, 0 = all visible GPUs)\n"
        "  --omnitp-arch <CC>  (OMNITP_ARCH, e.g. 75)\n"
        "  --omnitp-engines-dir <dir>  (OMNITP_ENGINES_DIR)\n"
        "  --omnitp-help\n";
}

int run(const std::vector<std::string>& args) {
    const std::map<std::string, const char*> keys{{"model", "OMNITP_MODEL"}, {"transport", "OMNITP_TRANSPORT"},
        {"cards", "OMNITP_CARDS"}, {"arch", "OMNITP_ARCH"}, {"engines-dir", "OMNITP_ENGINES_DIR"}};
    std::map<std::string, std::string> values;
    for (const auto& key : keys) {
#ifdef _WIN32
        values[key.first] = fs::path(environment(fs::path(key.second).c_str())).u8string();
#else
        if (const auto* value = std::getenv(key.second)) values[key.first] = value;
#endif
    }
    auto options = parse(args, values);
    if (options.help) {
        help();
        return 0;
    }
    if (options.model == "auto") options.model = identify_model(options.native);
    const auto hardware = probe(options);
    const auto directory = executable_path().parent_path();
    const auto selected = route(directory, options, hardware);
    const auto& module_arch = options.arch.empty() ? hardware.arch : options.arch;
    std::cerr << "[omnitp] model=" << options.model << " cards=" << hardware.cards
              << " arch=sm_" << hardware.arch;
    if (module_arch != hardware.arch) std::cerr << " module_arch=sm_" << module_arch;
    std::cerr << " p2p=" << (hardware.p2p ? "yes" : "no") << " transport=" << selected.transport << " module="
              << (selected.module.empty() ? "<missing>" : selected.module.u8string()) << '\n';
    if (selected.module.empty()) {
        std::cerr << "[omnitp] expected module paths:\n";
        for (const auto& path : selected.paths) std::cerr << "  " << path.u8string() << '\n';
        const auto installed = installed_modules(directory, selected.paths.front().parent_path());
        std::cerr << "[omnitp] installed modules:" << (installed.empty() ? " (none)" : "") << '\n';
        for (const auto& path : installed) std::cerr << "  " << path.u8string() << '\n';
        std::cerr << "[omnitp] build from the repository root:\n  ";
#ifdef _WIN32
        std::cerr << ".\\scripts\\build_omnitp.ps1 -Model " << options.model << " -Arch " << module_arch
                  << " -Cards " << hardware.cards << " -Transport " << selected.transport << '\n';
#else
        std::cerr << "MODEL=" << options.model << " ARCH=" << module_arch << " CARDS=" << hardware.cards
                  << " TRANSPORT=" << selected.transport << " bash scripts/build_omnitp.sh\n";
#endif
        return 1;
    }
    if (options.info) {
        for (size_t i = 0; i < hardware.names.size(); ++i)
            std::cerr << "[omnitp] GPU " << i << ": " << hardware.names[i] << '\n';
        return 0;
    }
    return launch(directory, selected.module, options.args);
}
#endif
}  // namespace omnitp

#ifndef OMNITP_LAUNCHER_TEST
#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    try {
        std::vector<std::string> args;
        for (int i = 1; i < argc; ++i)
#ifdef _WIN32
            args.push_back(fs::path(argv[i]).u8string());
#else
            args.emplace_back(argv[i]);
#endif
        return omnitp::run(args);
    } catch (const std::exception& error) {
        std::cerr << "[omnitp] " << error.what() << '\n';
        return 1;
    }
}
#endif

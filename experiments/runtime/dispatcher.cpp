#include "backend.hpp"

#include <dlfcn.h>
#include <unistd.h>

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifndef LEV_ALGORITHMS_BUILT
#    define LEV_ALGORITHMS_BUILT "Myers"
#endif
#ifndef LEV_ALPAKA_RUNTIME_APIS
#    define LEV_ALPAKA_RUNTIME_APIS "host"
#endif

namespace {
using CountFn = int (*)() noexcept;
using NameFn = char const* (*)(int) noexcept;
using AvailableFn = int (*)(int) noexcept;
using ComputeFn = distances_result_t* (*)(int, char**, int) noexcept;

struct Entry {
    std::string name;
    int local;
    AvailableFn available;
    ComputeFn compute;
};

struct Algorithm {
    std::string name;
    std::vector<Entry> entries;
    std::vector<std::string> names;
};

struct State {
    std::vector<Algorithm> algorithms;
    std::string errors;
    std::string program;
    std::atomic<int> selectedAlgorithm{-1};
    std::atomic<int> selectedBackend{-1};
    std::once_flag once;
};

State& state() {
    static State value;
    return value;
}

std::string executableDirectory() {
    char buffer[4096];
    ssize_t const length = readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
    std::string path = length > 0 ? std::string(buffer, static_cast<std::size_t>(length)) : state().program;
    auto const slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    return slash == 0 ? "/" : path.substr(0, slash);
}

std::vector<std::string> splitList(std::string_view value) {
    std::vector<std::string> result;
    std::stringstream stream{std::string(value)};
    std::string item;
    while (std::getline(stream, item, ','))
        if (!item.empty()) result.push_back(item);
    return result;
}

void loadLibrary(std::string const& directory, std::string const& file, Algorithm& algorithm) {
    auto& current = state();
    std::string path = directory;
    if (path.empty() || path.back() != '/') path += '/';
    path += file;

    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        char const* error = dlerror();
        if (!current.errors.empty()) current.errors += '\n';
        current.errors += "Failed to load Alpaka backend library '" + path + "' for algorithm '"
            + algorithm.name + "': " + (error ? error : "unknown error");
        return;
    }

    auto count = reinterpret_cast<CountFn>(dlsym(handle, "lev_alpaka_backend_count"));
    auto name = reinterpret_cast<NameFn>(dlsym(handle, "lev_alpaka_backend_name"));
    auto available = reinterpret_cast<AvailableFn>(dlsym(handle, "lev_alpaka_backend_available"));
    auto compute = reinterpret_cast<ComputeFn>(dlsym(handle, "lev_alpaka_compute"));
    if (!count || !name || !available || !compute) {
        if (!current.errors.empty()) current.errors += '\n';
        current.errors += "Missing Alpaka backend symbol in '" + path + "' for algorithm '"
            + algorithm.name + "'";
        dlclose(handle);
        return;
    }

    for (int i = 0; i < count(); ++i) {
        char const* backend = name(i);
        if (!backend) continue;
        algorithm.entries.push_back({backend, i, available, compute});
        algorithm.names.emplace_back(backend);
    }
}

void loadLibraries() {
    auto& current = state();
    auto const directory = executableDirectory();
    auto const runtimeApis = splitList(LEV_ALPAKA_RUNTIME_APIS);

    for (auto const& algorithmName : splitList(LEV_ALGORITHMS_BUILT))
        current.algorithms.push_back({algorithmName, {}, {}});

    for (auto& algorithm : current.algorithms) {
        std::vector<std::string> files;
        if (algorithm.name == "WagnerFischer") {
            files.push_back("liblevenshtein_alpaka_host_wagner_fischer.so");
        } else if (algorithm.name == "Myers") {
            for (auto const& api : runtimeApis)
                files.push_back("liblevenshtein_alpaka_" + api + ".so");
        } else if (algorithm.name == "WagnerFischerTiled") {
            for (auto const& api : runtimeApis)
                files.push_back("liblevenshtein_alpaka_" + api + "_wagner_fischer_tiled.so");
        } else if (algorithm.name == "MyersPacked") {
            for (auto const& api : runtimeApis)
                files.push_back("liblevenshtein_alpaka_" + api + "_myers_packed.so");
        } else if (algorithm.name == "MyersPackedSplit") {
            for (auto const& api : runtimeApis)
                files.push_back("liblevenshtein_alpaka_" + api + "_myers_packed_split.so");
        } else {
            if (!current.errors.empty()) current.errors += '\n';
            current.errors += "Unknown Alpaka algorithm '" + algorithm.name + "'";
            continue;
        }
        for (auto const& file : files) loadLibrary(directory, file, algorithm);
    }
}

void ensureLoaded() noexcept {
    try {
        std::call_once(state().once, loadLibraries);
    } catch (...) {
        auto& errors = state().errors;
        if (!errors.empty()) errors += '\n';
        errors += "Failed to initialize Alpaka backend libraries";
    }
}

int findAlgorithmIndex(std::string_view name) noexcept {
    auto const& algorithms = state().algorithms;
    for (std::size_t i = 0; i < algorithms.size(); ++i)
        if (algorithms[i].name == name) return static_cast<int>(i);
    return -1;
}

int findBackendIndex(Algorithm const& algorithm, std::string_view name) noexcept {
    auto const& entries = algorithm.entries;
    for (std::size_t i = 0; i < entries.size(); ++i)
        if (entries[i].name == name) return static_cast<int>(i);
    return -1;
}

int resolveSelectedAlgorithm() noexcept {
    ensureLoaded();
    auto& current = state();
    int selected = current.selectedAlgorithm.load(std::memory_order_acquire);
    if (selected >= 0) return selected;

    char const* env = std::getenv("LEV_ALGORITHM");
    int resolved = -1;
    if (env && *env) {
        resolved = findAlgorithmIndex(env);
        if (resolved < 0) return -1;
    } else {
        if (current.algorithms.empty()) return -1;
        resolved = 0;
    }

    int expected = -1;
    if (current.selectedAlgorithm.compare_exchange_strong(
            expected,
            resolved,
            std::memory_order_acq_rel,
            std::memory_order_acquire))
        return resolved;
    return expected;
}

int resolveSelectedBackend() noexcept {
    int const algorithmIndex = resolveSelectedAlgorithm();
    if (algorithmIndex < 0) return -1;
    auto& current = state();
    int selected = current.selectedBackend.load(std::memory_order_acquire);
    if (selected >= 0) return selected;

    auto const& algorithm = current.algorithms[static_cast<std::size_t>(algorithmIndex)];
    char const* env = std::getenv("LEV_ALPAKA_BACKEND");
    int resolved = -1;
    if (env && *env) {
        resolved = findBackendIndex(algorithm, env);
        if (resolved < 0) return -1;
    } else {
        if (algorithm.entries.empty()) return -1;
        resolved = 0;
    }

    int expected = -1;
    if (current.selectedBackend.compare_exchange_strong(
            expected,
            resolved,
            std::memory_order_acq_rel,
            std::memory_order_acquire))
        return resolved;
    return expected;
}
} // namespace

namespace lev {
void initialize(char const* program) {
    if (program && *program) state().program = program;
    ensureLoaded();
}

std::string const& loadError() noexcept {
    ensureLoaded();
    return state().errors;
}

std::vector<std::string> const& algorithmNames() {
    ensureLoaded();
    static auto const names = [] {
        std::vector<std::string> result;
        for (auto const& algorithm : state().algorithms) result.push_back(algorithm.name);
        return result;
    }();
    return names;
}

bool selectAlgorithm(std::string_view name) noexcept {
    ensureLoaded();
    int const index = findAlgorithmIndex(name);
    if (index < 0) return false;
    state().selectedAlgorithm.store(index, std::memory_order_release);
    state().selectedBackend.store(-1, std::memory_order_release);
    return true;
}

std::string_view selectedAlgorithm() noexcept {
    int const index = resolveSelectedAlgorithm();
    if (index < 0) return {};
    return state().algorithms[static_cast<std::size_t>(index)].name;
}

std::vector<std::string> const& backendNames() {
    ensureLoaded();
    static std::vector<std::string> const empty;
    int const algorithmIndex = resolveSelectedAlgorithm();
    if (algorithmIndex < 0) return empty;
    return state().algorithms[static_cast<std::size_t>(algorithmIndex)].names;
}

bool selectBackend(std::string_view name) noexcept {
    ensureLoaded();
    int const algorithmIndex = resolveSelectedAlgorithm();
    if (algorithmIndex < 0) return false;
    auto const& algorithm = state().algorithms[static_cast<std::size_t>(algorithmIndex)];
    int const index = findBackendIndex(algorithm, name);
    if (index < 0) return false;
    state().selectedBackend.store(index, std::memory_order_release);
    return true;
}

std::string_view selectedBackend() noexcept {
    int const algorithmIndex = resolveSelectedAlgorithm();
    if (algorithmIndex < 0) return {};
    int const backendIndex = resolveSelectedBackend();
    if (backendIndex < 0) return {};
    auto const& algorithm = state().algorithms[static_cast<std::size_t>(algorithmIndex)];
    return algorithm.entries[static_cast<std::size_t>(backendIndex)].name;
}

bool backendAvailable(std::string_view name) noexcept {
    ensureLoaded();
    int const algorithmIndex = resolveSelectedAlgorithm();
    if (algorithmIndex < 0) return false;
    auto const& algorithm = state().algorithms[static_cast<std::size_t>(algorithmIndex)];
    int const index = findBackendIndex(algorithm, name);
    if (index < 0) return false;
    auto const& entry = algorithm.entries[static_cast<std::size_t>(index)];
    return entry.available(entry.local) != 0;
}
} // namespace lev

extern "C" distances_result_t* distances(char** words, int count) noexcept {
    int const algorithmIndex = resolveSelectedAlgorithm();
    if (algorithmIndex < 0) return nullptr;
    int const backendIndex = resolveSelectedBackend();
    if (backendIndex < 0) return nullptr;
    auto const& algorithm = state().algorithms[static_cast<std::size_t>(algorithmIndex)];
    auto const& entry = algorithm.entries[static_cast<std::size_t>(backendIndex)];
    return entry.compute(entry.local, words, count);
}

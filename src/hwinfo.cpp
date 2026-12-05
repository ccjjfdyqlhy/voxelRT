// Hardware monitoring for the Options > Infra tab.
//
// NVML is loaded at runtime (dlopen on Linux, LoadLibrary on Windows) so the
// binary never hard-depends on the NVIDIA driver stack; when the library is
// missing we simply report nvmlOk=false (RAM info still works). NVML device
// order follows PCI bus order and can differ from CUDA's runtime order; on
// identical-GPU machines the per-card numbers are interchangeable for display
// purposes.
//
// Windows notes:
//   * nvml.dll ships with the display driver (System32); the symbols have the
//     same names as on Linux, only the loader differs.
//   * RAM comes from GlobalMemoryStatusEx, the process' own resident set from
//     GetProcessMemoryInfo (psapi).

#include "hwinfo.h"
#include "platform.h"   // platPid, VOXELRT_OS_WINDOWS

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(VOXELRT_OS_WINDOWS)
    #include <windows.h>   // platform.h already pulls it in (NOMINMAX etc.)
    #include <psapi.h>
#else
    #include <dlfcn.h>
    #include <unistd.h>
#endif

namespace {

// ---------------------------------------------------------------- NVML shim
typedef int nvmlReturn_t;
typedef void* nvmlDevice_t;
struct nvmlMemory_t { unsigned long long total, free, used; };
struct nvmlUtilization_t { unsigned int gpu, memory; };
// v2/v3 layout (24 bytes): the driver writes whole structs, so the array
// stride MUST match even though we only read pid + usedGpuMemory
struct nvmlProcessInfo_t { unsigned int pid; unsigned long long usedGpuMemory;
                           unsigned int gpuInstanceId, computeInstanceId; };

typedef nvmlReturn_t (*nvmlInit_t)();
typedef nvmlReturn_t (*nvmlShutdown_t)();
typedef nvmlReturn_t (*nvmlDeviceGetCount_t)(unsigned int*);
typedef nvmlReturn_t (*nvmlDeviceGetHandleByIndex_t)(unsigned int, nvmlDevice_t*);
// NOTE: writes into a caller buffer, returns nvmlReturn_t (NOT a char*)
typedef nvmlReturn_t (*nvmlDeviceGetName_t)(nvmlDevice_t, char*, unsigned int);
typedef nvmlReturn_t (*nvmlDeviceGetMemoryInfo_t)(nvmlDevice_t, nvmlMemory_t*);
typedef nvmlReturn_t (*nvmlDeviceGetUtilizationRates_t)(nvmlDevice_t,
                                                        nvmlUtilization_t*);
typedef nvmlReturn_t (*nvmlDeviceGetComputeRunningProcesses_t)(
    nvmlDevice_t, unsigned int*, nvmlProcessInfo_t*);

struct Nvml {
    void* lib = nullptr;
    nvmlInit_t init = nullptr;
    nvmlShutdown_t shutdown = nullptr;
    nvmlDeviceGetCount_t getCount = nullptr;
    nvmlDeviceGetHandleByIndex_t getHandle = nullptr;
    nvmlDeviceGetName_t getName = nullptr;
    nvmlDeviceGetMemoryInfo_t getMem = nullptr;
    nvmlDeviceGetUtilizationRates_t getUtil = nullptr;
    nvmlDeviceGetComputeRunningProcesses_t getProcs = nullptr;
    bool ok = false;
};

Nvml g_nvml;
bool g_tried = false;
HwInfo g_info;
std::chrono::steady_clock::time_point g_last{};

// Resolve a symbol from the NVML library. The first name that exists wins,
// so a driver with only the older entry point still works.
template <class Fn>
Fn loadSym(const char* a, const char* b = nullptr, const char* c = nullptr) {
#if defined(VOXELRT_OS_WINDOWS)
    HMODULE mod = (HMODULE)g_nvml.lib;
    FARPROC p = GetProcAddress(mod, a);
    if (!p && b) p = GetProcAddress(mod, b);
    if (!p && c) p = GetProcAddress(mod, c);
    return reinterpret_cast<Fn>(p);
#else
    void* p = dlsym(g_nvml.lib, a);
    if (!p && b) p = dlsym(g_nvml.lib, b);
    if (!p && c) p = dlsym(g_nvml.lib, c);
    return reinterpret_cast<Fn>(p);
#endif
}

void nvmlTryInit() {
    if (g_tried) return;
    g_tried = true;
#if defined(VOXELRT_OS_WINDOWS)
    // the display driver installs nvml.dll into System32
    g_nvml.lib = (void*)LoadLibraryA("nvml.dll");
#else
    g_nvml.lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    if (!g_nvml.lib) g_nvml.lib = dlopen("libnvidia-ml.so", RTLD_LAZY);
#endif
    if (!g_nvml.lib) return;
    g_nvml.init      = loadSym<nvmlInit_t>("nvmlInit_v2", "nvmlInit");
    g_nvml.shutdown  = loadSym<nvmlShutdown_t>("nvmlShutdown");
    g_nvml.getCount  = loadSym<nvmlDeviceGetCount_t>("nvmlDeviceGetCount_v2",
                                                    "nvmlDeviceGetCount");
    g_nvml.getHandle = loadSym<nvmlDeviceGetHandleByIndex_t>(
        "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex");
    g_nvml.getName   = loadSym<nvmlDeviceGetName_t>("nvmlDeviceGetName");
    g_nvml.getMem    = loadSym<nvmlDeviceGetMemoryInfo_t>("nvmlDeviceGetMemoryInfo");
    g_nvml.getUtil   = loadSym<nvmlDeviceGetUtilizationRates_t>(
        "nvmlDeviceGetUtilizationRates");
    // only the versioned symbols: they guarantee the 24-byte struct layout
    g_nvml.getProcs  = loadSym<nvmlDeviceGetComputeRunningProcesses_t>(
        "nvmlDeviceGetComputeRunningProcesses_v3",
        "nvmlDeviceGetComputeRunningProcesses_v2");
    if (!g_nvml.init || !g_nvml.getCount || !g_nvml.getHandle ||
        !g_nvml.getName || !g_nvml.getMem || !g_nvml.getUtil)
        return;
    g_nvml.ok = g_nvml.init() == 0;
}

#if !defined(VOXELRT_OS_WINDOWS)
// kB value parser for /proc files ("MemTotal:  16384000 kB")
unsigned long long procKb(const char* path, const char* key) {
    FILE* f = fopen(path, "r");
    if (!f) return 0;
    char line[256];
    unsigned long long kb = 0;
    size_t klen = strlen(key);
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, klen) == 0) {
            kb = strtoull(line + klen, nullptr, 10);
            break;
        }
    }
    fclose(f);
    return kb * 1024ull;
}
#endif

void pollNow() {
    g_info = HwInfo{};
    // system RAM (always available)
#if defined(VOXELRT_OS_WINDOWS)
    MEMORYSTATUSEX memStat;
    memStat.dwLength = sizeof(memStat);
    if (GlobalMemoryStatusEx(&memStat)) {
        g_info.ramTotal = memStat.ullTotalPhys;
        g_info.ramAvail = memStat.ullAvailPhys;
    }
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        g_info.ramSelf = (unsigned long long)pmc.WorkingSetSize;
#else
    g_info.ramTotal = procKb("/proc/meminfo", "MemTotal:");
    g_info.ramAvail = procKb("/proc/meminfo", "MemAvailable:");
    g_info.ramSelf  = procKb("/proc/self/status", "VmRSS:");
#endif

    nvmlTryInit();
    if (!g_nvml.ok) return;
    g_info.nvmlOk = true;
    unsigned int n = 0;
    if (g_nvml.getCount(&n) != 0) return;
    if (n > 4) n = 4;
    g_info.gpuCount = (int)n;
    unsigned selfPid = (unsigned)platPid();
    for (unsigned i = 0; i < n; ++i) {
        HwGpu& g = g_info.gpu[i];
        nvmlDevice_t dev = nullptr;
        if (g_nvml.getHandle(i, &dev) != 0 || !dev) continue;
        g.valid = true;
        char nm[96];
        if (g_nvml.getName(dev, nm, sizeof(nm)) == 0)
            snprintf(g.name, sizeof(g.name), "%s", nm);
        nvmlMemory_t mem{};
        if (g_nvml.getMem(dev, &mem) == 0) {
            g.memTotal = mem.total;
            g.memUsed  = mem.used;
        }
        nvmlUtilization_t u{};
        if (g_nvml.getUtil(dev, &u) == 0) {
            g.utilGpu = (float)u.gpu;
            g.utilMem = (float)u.memory;
        }
        // per-process VRAM: find this process in the device process list
        // (a single fixed-size query: a desktop never has >64 compute apps)
        if (g_nvml.getProcs) {
            nvmlProcessInfo_t procs[64];
            unsigned cnt = 64;
            if (g_nvml.getProcs(dev, &cnt, procs) == 0)
                for (unsigned k = 0; k < cnt; ++k)
                    if (procs[k].pid == selfPid) {
                        g.memSelf = procs[k].usedGpuMemory;
                        break;
                    }
        }
    }
}

} // namespace

const HwInfo& hwinfoPoll(int minIntervalMs) {
    auto now = std::chrono::steady_clock::now();
    if (g_last == std::chrono::steady_clock::time_point{} ||
        std::chrono::duration_cast<std::chrono::milliseconds>(now - g_last)
                .count() >= minIntervalMs) {
        g_last = now;
        pollNow();
    }
    return g_info;
}

// Hardware monitoring for the Options > Infra tab.
//
// NVML is loaded with dlopen so the binary never hard-depends on the NVIDIA
// driver stack; when the library is missing we simply report nvmlOk=false
// (RAM info still works). NVML device order follows PCI bus order and can
// differ from CUDA's runtime order; on identical-GPU machines the per-card
// numbers are interchangeable for display purposes.

#include "hwinfo.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <unistd.h>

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

void* sym(const char* a, const char* b = nullptr, const char* c = nullptr) {
    void* p = dlsym(g_nvml.lib, a);
    if (!p && b) p = dlsym(g_nvml.lib, b);
    if (!p && c) p = dlsym(g_nvml.lib, c);
    return p;
}

void nvmlTryInit() {
    if (g_tried) return;
    g_tried = true;
    g_nvml.lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    if (!g_nvml.lib) g_nvml.lib = dlopen("libnvidia-ml.so", RTLD_LAZY);
    if (!g_nvml.lib) return;
    g_nvml.init      = (nvmlInit_t)sym("nvmlInit_v2", "nvmlInit");
    g_nvml.shutdown  = (nvmlShutdown_t)sym("nvmlShutdown");
    g_nvml.getCount  = (nvmlDeviceGetCount_t)sym("nvmlDeviceGetCount_v2",
                                                 "nvmlDeviceGetCount");
    g_nvml.getHandle = (nvmlDeviceGetHandleByIndex_t)sym(
        "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex");
    g_nvml.getName   = (nvmlDeviceGetName_t)sym("nvmlDeviceGetName");
    g_nvml.getMem    = (nvmlDeviceGetMemoryInfo_t)sym("nvmlDeviceGetMemoryInfo");
    g_nvml.getUtil   = (nvmlDeviceGetUtilizationRates_t)sym(
        "nvmlDeviceGetUtilizationRates");
    // only the versioned symbols: they guarantee the 24-byte struct layout
    g_nvml.getProcs  = (nvmlDeviceGetComputeRunningProcesses_t)sym(
        "nvmlDeviceGetComputeRunningProcesses_v3",
        "nvmlDeviceGetComputeRunningProcesses_v2");
    if (!g_nvml.init || !g_nvml.getCount || !g_nvml.getHandle ||
        !g_nvml.getName || !g_nvml.getMem || !g_nvml.getUtil)
        return;
    g_nvml.ok = g_nvml.init() == 0;
}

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

void pollNow() {
    g_info = HwInfo{};
    // system RAM (always available on Linux)
    g_info.ramTotal = procKb("/proc/meminfo", "MemTotal:");
    g_info.ramAvail = procKb("/proc/meminfo", "MemAvailable:");
    g_info.ramSelf  = procKb("/proc/self/status", "VmRSS:");

    nvmlTryInit();
    if (!g_nvml.ok) return;
    g_info.nvmlOk = true;
    unsigned int n = 0;
    if (g_nvml.getCount(&n) != 0) return;
    if (n > 4) n = 4;
    g_info.gpuCount = (int)n;
    unsigned selfPid = (unsigned)getpid();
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

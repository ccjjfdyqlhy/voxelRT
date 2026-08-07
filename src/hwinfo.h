#pragma once
// Hardware monitoring for the Options > Infra tab: per-GPU model,
// utilization and VRAM usage via NVML (dlopened at runtime, so the game
// still works on systems without NVIDIA drivers), plus system RAM usage
// parsed from /proc.

struct HwGpu {
    bool  valid = false;
    char  name[96] = "";
    float utilGpu = 0.f;   // SM utilization %
    float utilMem = 0.f;   // memory-controller utilization %
    unsigned long long memTotal = 0; // bytes
    unsigned long long memUsed  = 0; // bytes (driver view: all processes)
    unsigned long long memSelf  = 0; // bytes used by THIS process
};

struct HwInfo {
    int    gpuCount = 0;   // NVIDIA GPUs visible through NVML
    HwGpu  gpu[4];
    unsigned long long ramTotal = 0; // bytes
    unsigned long long ramAvail = 0; // bytes (free + reclaimable)
    unsigned long long ramSelf  = 0; // bytes resident for THIS process
    bool   nvmlOk = false; // false -> only gpuCount==0, RAM still valid
};

// Cached: NVML//proc are re-queried at most every minIntervalMs, so callers
// may poll once per frame for free.
const HwInfo& hwinfoPoll(int minIntervalMs = 500);

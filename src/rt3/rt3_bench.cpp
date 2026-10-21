// rt3_bench.cpp - M0 spike for the VoxelRT3 RT-core engine.
//
// See docs/rt-core-engine-plan.md (M0 in §3, R1/R2/R3 in §4).
//
// The scene is a chunked heightfield terrain built the way RT3 plans to
// build it: one GAS per 64-block cell, cells grouped into cluster IAS
// instances, clusters instanced by a single TLAS. Every cell keeps its
// geometry in cell space and the world position lives in the instance
// transforms - the "world fixed AS" layout of §1.1.
//
// Measured here:
//   R1  ray throughput against triangle count (cost-per-triangle curve)
//   R2  build time per granularity, whether the multi-level topology
//       (TLAS -> cluster IAS -> cell GAS) is accepted by OptiX 9.0, and
//       whether it resolves to the same geometry as a flat single level AS
//   R3  the cost of a LOD swap (cluster IAS rebuild / TLAS rebuild)
//
// Usage:
//   rt3bench [--gpu N] [--width N] [--height N] [--spp N] [--frames N]
//            [--tris 1M,5M,10M] [--quads N] [--cluster N] [--lod 0|1]
//            [--flat 0|1] [--csv FILE]

#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <limits.h>
#include <unistd.h>

#define CUDA_CHECK(x)                                                        \
    do {                                                                     \
        cudaError_t e_ = (x);                                                \
        if (e_ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                      \
                    cudaGetErrorString(e_), __FILE__, __LINE__);              \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

#define OPTIX_CHECK(x)                                                       \
    do {                                                                     \
        OptixResult r_ = (x);                                                \
        if (r_ != OPTIX_SUCCESS) {                                           \
            fprintf(stderr, "OptiX error %d (%s) at %s:%d\n", (int)r_,        \
                    optixGetErrorName(r_), __FILE__, __LINE__);              \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

namespace {

// SBT record header: OptiX packs the program group header into the first
// OPTIX_SBT_RECORD_HEADER_SIZE bytes of the record.
struct alignas(OPTIX_SBT_RECORD_HEADER_SIZE) ShaderRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

// ------------------------------------------------------------------ config
struct Config {
    int   gpu = 0;
    int   width = 640;
    int   height = 360;
    int   spp = 2;
    int   frames = 31;
    int   quads = 32;     // quads per cell edge (cell footprint = 64 blocks)
    int   cluster = 8;    // cells per cluster edge
    int   lodQuads = 8;   // coarse LOD quads per cell edge
    int   doLod = 1;
    int   doFlat = 1;
    int   bounces = 1;      // rays per pixel (1 = primary only)
    int   doDirect = 1;     // also measure the TLAS -> cell GAS topology
    std::vector<unsigned long long> triTargets;
    std::string csv;
};

const float kCellFootprint = 64.f;   // blocks per cell edge
const float kClusterSpan = 512.f;    // blocks per cluster edge (8 cells)

// ------------------------------------------------------------------ timing
using Clock = std::chrono::steady_clock;
double msSince(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ------------------------------------------------------------------ terrain
// Deterministic smooth heightfield in block units, so measurements stay
// comparable between runs.
float heightAt(float wx, float wz) {
    return sinf(wx * 0.011f) * 14.f + cosf(wz * 0.009f) * 10.f +
           sinf((wx + wz) * 0.021f) * 6.f + cosf(wx * 0.047f) * 3.f;
}

struct CellMesh {
    std::vector<float3>   verts;
    std::vector<uint32_t> idx;
};

// local: emit cell-local vertices (the RT3 layout) instead of world ones.
CellMesh buildCellMesh(float cellOriginX, float cellOriginZ, int quads, bool local) {
    CellMesh m;
    const int n = quads + 1;
    const float step = kCellFootprint / (float)quads;
    m.verts.resize((size_t)n * n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const float lx = (float)i * step;
            const float lz = (float)j * step;
            const float wx = cellOriginX + lx;
            const float wz = cellOriginZ + lz;
            m.verts[(size_t)j * n + i] =
                make_float3(local ? lx : wx, heightAt(wx, wz), local ? lz : wz);
        }
    }
    m.idx.resize((size_t)quads * quads * 6);
    uint32_t* o = m.idx.data();
    for (int j = 0; j < quads; ++j) {
        for (int i = 0; i < quads; ++i) {
            const uint32_t v00 = (uint32_t)(j * n + i);
            const uint32_t v10 = v00 + 1;
            const uint32_t v01 = v00 + (uint32_t)n;
            const uint32_t v11 = v01 + 1;
            *o++ = v00; *o++ = v11; *o++ = v10;
            *o++ = v00; *o++ = v01; *o++ = v11;
        }
    }
    return m;
}

// ------------------------------------------------------------------ device
struct DeviceCell {
    CUdeviceptr verts = 0, idx = 0, storage = 0, lodStorage = 0;
    OptixTraversableHandle gas = {}, gasLod = {};
    unsigned triCount = 0;
};

struct DeviceCluster {
    OptixTraversableHandle ias = {};
    CUdeviceptr storage = 0, instances = 0;
    std::vector<OptixInstance> hostInsts;   // kept for LOD swaps
    unsigned cellCount = 0;
};

struct Ctx {
    OptixDeviceContext ctx = nullptr;
    OptixModule module = nullptr;
    OptixProgramGroup raygen = nullptr, miss = nullptr, hit = nullptr;
    OptixPipeline pipeline = nullptr;
    CUdeviceptr d_raygen = 0, d_miss = 0, d_hit = 0, d_params = 0;
    CUdeviceptr d_out = 0, d_hits = 0, d_checksum = 0, d_rays = 0, d_temp = 0;
    size_t tempCap = 0, outWords = 0;
    OptixShaderBindingTable sbt = {};
};

Ctx g;

// Acceleration structures and the vertex buffers they were built from are
// retired instead of freed immediately: the parent structure still
// references them until it has been rebuilt. Everything in here is released
// at the end of the run.
std::vector<CUdeviceptr> g_retired;

std::string findPtx() {
    std::vector<std::string> dirs;
    char exe[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = 0;
        std::string p = exe;
        size_t s = p.rfind('/');
        if (s != std::string::npos) {
            dirs.push_back(p.substr(0, s));
            dirs.push_back(p.substr(0, s) + "/..");
        }
    }
    dirs.push_back(".");
    for (const auto& d : dirs) {
        std::string f = d + "/rt3_kernels.ptx";
        FILE* fp = fopen(f.c_str(), "rb");
        if (fp) { fclose(fp); return f; }
    }
    return "";
}

bool allocTemp(size_t bytes) {
    if (bytes <= g.tempCap && g.d_temp) return true;
    if (g.d_temp) { cudaFree((void*)g.d_temp); g.d_temp = 0; g.tempCap = 0; }
    CUDA_CHECK(cudaMalloc((void**)&g.d_temp, bytes));
    g.tempCap = bytes;
    return true;
}

// Build a GAS from a triangle mesh already on the device. Returns the
// OptiX result so callers can report failures instead of aborting.
OptixResult buildGas(CUdeviceptr verts, CUdeviceptr idx, unsigned nv,
                      unsigned nt, CUdeviceptr* storage, bool allowUpdate,
                      OptixTraversableHandle* out) {
    *out = {};
    if (nt == 0) return OPTIX_SUCCESS;
    OptixBuildInput bi = {};
    bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    bi.triangleArray.vertexStrideInBytes = sizeof(float3);
    bi.triangleArray.numVertices = nv;
    bi.triangleArray.vertexBuffers = &verts;
    unsigned int geomFlags[1] = { OPTIX_GEOMETRY_FLAG_NONE };
    bi.triangleArray.flags = geomFlags;
    bi.triangleArray.numSbtRecords = 1;
    bi.triangleArray.sbtIndexOffsetBuffer = 0;
    bi.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    bi.triangleArray.indexStrideInBytes = 3 * sizeof(uint32_t);
    bi.triangleArray.numIndexTriplets = nt;
    bi.triangleArray.indexBuffer = idx;

    OptixAccelBuildOptions ao = {};
    ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    if (allowUpdate) ao.buildFlags |= OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes = {};
    OptixResult r = optixAccelComputeMemoryUsage(g.ctx, &ao, &bi, 1, &sizes);
    if (r != OPTIX_SUCCESS) return r;
    if (!allocTemp(sizes.tempSizeInBytes)) return OPTIX_ERROR_INTERNAL_ERROR;
    if (*storage) g_retired.push_back(*storage);
    *storage = 0;
    CUDA_CHECK(cudaMalloc((void**)storage, sizes.outputSizeInBytes));
    return optixAccelBuild(g.ctx, 0, &ao, &bi, 1, g.d_temp, sizes.tempSizeInBytes,
                           *storage, sizes.outputSizeInBytes, out, nullptr, 0);
}

// Build (or refit) an IAS from an instance array on the device.
OptixResult buildIas(CUdeviceptr instances, unsigned count, CUdeviceptr* storage,
                     bool update, bool allowUpdate, OptixTraversableHandle* out) {
    // A refit keeps the existing handle, so it must not be cleared here.
    if (!update) *out = {};
    if (count == 0) return OPTIX_SUCCESS;
    OptixBuildInput bi = {};
    bi.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    bi.instanceArray.instances = instances;
    bi.instanceArray.numInstances = count;
    bi.instanceArray.instanceStride = sizeof(OptixInstance);

    OptixAccelBuildOptions ao = {};
    ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    if (allowUpdate) ao.buildFlags |= OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes = {};
    OptixResult r = optixAccelComputeMemoryUsage(g.ctx, &ao, &bi, 1, &sizes);
    if (r != OPTIX_SUCCESS) return r;

    if (update) {
        // A refit reuses the existing structure: same output buffer, same
        // handle, and the build must have been made with ALLOW_UPDATE.
        if (!*storage || !*out) return OPTIX_ERROR_INVALID_VALUE;
        const size_t scratch = sizes.tempUpdateSizeInBytes;
        if (!allocTemp(scratch)) return OPTIX_ERROR_INTERNAL_ERROR;
        ao.operation = OPTIX_BUILD_OPERATION_UPDATE;
        return optixAccelBuild(g.ctx, 0, &ao, &bi, 1, g.d_temp, scratch, *storage,
                                sizes.outputSizeInBytes, out, nullptr, 0);
    }

    if (!allocTemp(sizes.tempSizeInBytes)) return OPTIX_ERROR_INTERNAL_ERROR;
    if (*storage) g_retired.push_back(*storage);
    *storage = 0;
    CUDA_CHECK(cudaMalloc((void**)storage, sizes.outputSizeInBytes));
    return optixAccelBuild(g.ctx, 0, &ao, &bi, 1, g.d_temp, sizes.tempSizeInBytes,
                            *storage, sizes.outputSizeInBytes, out, nullptr, 0);
}

void setTranslation(OptixInstance& inst, float x, float y, float z) {
    const float m[12] = { 1,0,0,x, 0,1,0,y, 0,0,1,z };
    memcpy(inst.transform, m, sizeof(m));
}

// ------------------------------------------------------------------ scene
struct Scene {
    int gx = 0, gz = 0, clusterX = 0, clusterZ = 0;
    float halfX = 0.f, halfZ = 0.f;
    std::vector<DeviceCell> cells;
    std::vector<DeviceCluster> clusters;
    OptixTraversableHandle tlas = {};
    CUdeviceptr tlasStorage = 0, tlasInstances = 0;
    std::vector<OptixInstance> tlasHostInsts;
    unsigned long long triCount = 0, vertCount = 0;
    unsigned tlasInstanceCount = 0;
};

void freeScene(Scene& s) {
    for (auto& c : s.cells) {
        if (c.verts) cudaFree((void*)c.verts);
        if (c.idx) cudaFree((void*)c.idx);
        if (c.storage) cudaFree((void*)c.storage);
        if (c.lodStorage) cudaFree((void*)c.lodStorage);
    }
    for (auto& c : s.clusters) {
        if (c.storage) cudaFree((void*)c.storage);
        if (c.instances) cudaFree((void*)c.instances);
    }
    if (s.tlasStorage) cudaFree((void*)s.tlasStorage);
    if (s.tlasInstances) cudaFree((void*)s.tlasInstances);
    s = Scene{};
}

// ------------------------------------------------------------------ runtime
struct Rt3Params {
    unsigned int       width;
    unsigned int       height;
    unsigned int       frame;
    unsigned int       bounces;
    unsigned long long tlas;
    unsigned long long out;
    unsigned long long hits;
    unsigned long long rays;
    unsigned long long checksum;
    float camX, camY, camZ;
    float dirX, dirY, dirZ;
    float rightX, rightY, rightZ;
    float upX, upY, upZ;
    float tanHalfFov;
    float aspect;
};

void launch(const Rt3Params& p) {
    CUDA_CHECK(cudaMemcpyAsync((void*)g.d_params, &p, sizeof(p),
                                cudaMemcpyHostToDevice, 0));
    OPTIX_CHECK(optixLaunch(g.pipeline, 0, g.d_params, sizeof(p), &g.sbt,
                             p.width, p.height, 1));
}

struct TraceResult {
    double medianMs = 0;
    double mrayPerS = 0;
    double nsPerRay = 0;
    unsigned hits = 0;
    unsigned long long checksum = 0;
    unsigned rays = 0;
};

// Two topologies resolve the same geometry when they hit the same number of
// triangles and accumulate the same total hit distance. The instance
// transforms are composed differently in each topology, so the comparison
// uses a tolerance instead of exact equality.
int sameGeometry(const TraceResult& a, const TraceResult& b) {
    if (a.hits == 0 || b.hits == 0) return 0;
    const double dh = std::fabs((double)a.hits - (double)b.hits) / (double)a.hits;
    const double ds = a.checksum ? std::fabs((double)a.checksum - (double)b.checksum) /
                                    (double)a.checksum : 0.0;
    return (dh < 1e-3 && ds < 1e-3) ? 1 : -1;
}


TraceResult traceScene(OptixTraversableHandle tlas, int width, int height,
                        int spp, int frames, int bounces, float camY, float camZ,
                        unsigned long long outWords) {
    Rt3Params p = {};
    p.width = (unsigned)width;
    p.height = (unsigned)height;
    p.tlas = (unsigned long long)tlas;
    p.out = (unsigned long long)g.d_out;
    p.hits = (unsigned long long)g.d_hits;
    p.rays = (unsigned long long)g.d_rays;
    p.checksum = (unsigned long long)g.d_checksum;
    p.bounces = (unsigned)bounces;
    p.camX = 0.f; p.camY = camY; p.camZ = camZ;
    p.dirX = 0.f; p.dirY = -0.18f; p.dirZ = 1.f;
    p.rightX = 1.f; p.rightY = 0.f; p.rightZ = 0.f;
    p.upX = 0.f; p.upY = 0.98f; p.upZ = 0.18f;
    p.tanHalfFov = 0.36f;
    p.aspect = (float)width / (float)height;

    CUDA_CHECK(cudaMemset((void*)g.d_hits, 0, sizeof(unsigned)));
    CUDA_CHECK(cudaMemset((void*)g.d_rays, 0, sizeof(unsigned)));
    CUDA_CHECK(cudaMemset((void*)g.d_checksum, 0, sizeof(unsigned long long)));

    for (int i = 0; i < 3; ++i) { p.frame = (unsigned)i; launch(p); }
    CUDA_CHECK(cudaDeviceSynchronize());
    // Counters are reset after the warmup so the throughput numbers only
    // cover the timed frames.
    CUDA_CHECK(cudaMemset((void*)g.d_hits, 0, sizeof(unsigned)));
    CUDA_CHECK(cudaMemset((void*)g.d_rays, 0, sizeof(unsigned)));
    CUDA_CHECK(cudaMemset((void*)g.d_checksum, 0, sizeof(unsigned long long)));

    std::vector<double> times;
    times.reserve((size_t)frames);
    for (int f = 0; f < frames; ++f) {
        const auto t0 = Clock::now();
        for (int s = 0; s < spp; ++s) {
            p.frame = (unsigned)(f * spp + s);
            launch(p);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        times.push_back(msSince(t0));
    }
    std::sort(times.begin(), times.end());

    TraceResult r;
    r.medianMs = times[times.size() / 2];
    unsigned raysTraced = 0;
    CUDA_CHECK(cudaMemcpy((void*)&raysTraced, (void*)g.d_rays, sizeof(raysTraced),
                          cudaMemcpyDeviceToHost));
    // The counter covers every timed frame, so convert to rays per frame
    // before dividing by the median frame time.
    const double raysPerFrame = (double)raysTraced / (double)frames;
    r.mrayPerS = raysPerFrame / (r.medianMs * 1e-3) / 1e6;
    r.nsPerRay = raysPerFrame > 0 ? r.medianMs * 1e6 / raysPerFrame : 0.0;
    CUDA_CHECK(cudaMemcpy((void*)&r.hits, (void*)g.d_hits, sizeof(r.hits),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy((void*)&r.checksum, (void*)g.d_checksum, sizeof(r.checksum),
                          cudaMemcpyDeviceToHost));
    r.rays = raysTraced;
    (void)outWords;
    return r;
}

}  // namespace

// ---------------------------------------------------------------------- main
int main(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        const char* key = argv[i];
        if (!strcmp(key, "--help")) {
            puts("rt3bench [--gpu N] [--width N] [--height N] [--spp N] "
                 "[--frames N] [--tris 1M,5M,10M] [--quads N] [--cluster N] "
                 "[--lod 0|1] [--flat 0|1] [--direct 0|1] [--bounces N] [--csv FILE]");
            return 0;
        }
        if (i + 1 == argc) { fprintf(stderr, "missing value for %s\n", key); return 2; }
        const char* v = argv[++i];
        if (!strcmp(key, "--gpu")) cfg.gpu = atoi(v);
        else if (!strcmp(key, "--width")) cfg.width = atoi(v);
        else if (!strcmp(key, "--height")) cfg.height = atoi(v);
        else if (!strcmp(key, "--spp")) cfg.spp = atoi(v);
        else if (!strcmp(key, "--frames")) cfg.frames = atoi(v);
        else if (!strcmp(key, "--quads")) cfg.quads = atoi(v);
        else if (!strcmp(key, "--cluster")) cfg.cluster = atoi(v);
        else if (!strcmp(key, "--lod")) cfg.doLod = atoi(v);
        else if (!strcmp(key, "--flat")) cfg.doFlat = atoi(v);
        else if (!strcmp(key, "--direct")) cfg.doDirect = atoi(v);
        else if (!strcmp(key, "--bounces")) cfg.bounces = atoi(v);
        else if (!strcmp(key, "--csv")) cfg.csv = v;
        else if (!strcmp(key, "--tris")) {
            std::string s = v;
            size_t pos = 0;
            while (pos <= s.size()) {
                size_t comma = s.find(',', pos);
                std::string tok = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                unsigned long long n = 0;
                if (!tok.empty() && (tok.back() == 'M' || tok.back() == 'm'))
                    n = strtoull(tok.substr(0, tok.size() - 1).c_str(), nullptr, 10) * 1000000ull;
                else
                    n = strtoull(tok.c_str(), nullptr, 10);
                if (n) cfg.triTargets.push_back(n);
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        } else { fprintf(stderr, "unknown option %s\n", key); return 2; }
    }
    if (cfg.triTargets.empty()) cfg.triTargets = { 1000000ull, 5000000ull, 10000000ull };

    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount < 1) {
        puts("SKIP: no CUDA device available");
        return 77;
    }
    if (cfg.gpu >= deviceCount) {
        printf("SKIP: gpu %d not available\n", cfg.gpu);
        return 77;
    }
    CUDA_CHECK(cudaSetDevice(cfg.gpu));
    CUDA_CHECK(cudaFree(0));  // create the context

    // ------------------------------------------------------------- OptiX
    if (optixInit() != OPTIX_SUCCESS) {
        puts("SKIP: OptiX unavailable (driver older than the vendored headers)");
        return 77;
    }
    OptixDeviceContextOptions dco = {};
    dco.logCallbackLevel = 3;
    OPTIX_CHECK(optixDeviceContextCreate(nullptr, &dco, &g.ctx));

    const std::string ptxPath = findPtx();
    if (ptxPath.empty()) {
        fprintf(stderr, "rt3bench: rt3_kernels.ptx not found\n");
        return 1;
    }
    FILE* f = fopen(ptxPath.c_str(), "rb");
    fseek(f, 0, SEEK_END);
    const long ptxSize = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> ptx((size_t)ptxSize + 1, 0);
    if (fread(ptx.data(), 1, (size_t)ptxSize, f) != (size_t)ptxSize) {
        fclose(f);
        return 1;
    }
    fclose(f);

    OptixPipelineCompileOptions pc = {};
    // OptiX 9.0 has no dedicated multi-level instancing flag; ALLOW_ANY is
    // the only option that accepts the TLAS -> cluster IAS -> cell GAS chain.
    pc.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY;
    pc.numPayloadValues = 3;
    pc.numAttributeValues = 0;
    pc.pipelineLaunchParamsVariableName = "launchParams";
    pc.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

    OptixModuleCompileOptions mc = {};
    mc.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    mc.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    mc.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;

    char log[4096];
    size_t logSize = sizeof(log);
    OPTIX_CHECK(optixModuleCreate(g.ctx, &mc, &pc, ptx.data(), ptx.size(),
                                  log, &logSize, &g.module));

    OptixProgramGroupOptions pgo = {};
    OptixProgramGroupDesc pgd = {};
    pgd.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    pgd.raygen.module = g.module;
    pgd.raygen.entryFunctionName = "__raygen__rt3";
    logSize = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g.ctx, &pgd, 1, &pgo, log, &logSize, &g.raygen));

    pgd = {};
    pgd.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    pgd.miss.module = g.module;
    pgd.miss.entryFunctionName = "__miss__rt3";
    logSize = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g.ctx, &pgd, 1, &pgo, log, &logSize, &g.miss));

    pgd = {};
    pgd.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    pgd.hitgroup.moduleCH = g.module;
    pgd.hitgroup.entryFunctionNameCH = "__closesthit__rt3";
    logSize = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g.ctx, &pgd, 1, &pgo, log, &logSize, &g.hit));

    OptixPipelineLinkOptions lp = {};
    lp.maxTraceDepth = 1;
    OptixProgramGroup programs[] = { g.raygen, g.miss, g.hit };
    logSize = sizeof(log);
    OPTIX_CHECK(optixPipelineCreate(g.ctx, &pc, &lp, programs, 3, log, &logSize, &g.pipeline));

    OptixStackSizes stack{};
    for (auto grp : programs) OPTIX_CHECK(optixUtilAccumulateStackSizes(grp, &stack, g.pipeline));
    uint32_t traversal = 0, state = 0, continuation = 0;
    OPTIX_CHECK(optixUtilComputeStackSizes(&stack, 1, 0, 0, &traversal, &state, &continuation));
    // TLAS -> cluster IAS -> cell GAS is three levels of traversal.
    OPTIX_CHECK(optixPipelineSetStackSize(g.pipeline, traversal, state, continuation, 3));

    // ------------------------------------------------------------- SBT
    ShaderRecord rec = {};
    OPTIX_CHECK(optixSbtRecordPackHeader(g.raygen, &rec));
    CUDA_CHECK(cudaMalloc((void**)&g.d_raygen, sizeof(rec)));
    CUDA_CHECK(cudaMemcpy((void*)g.d_raygen, &rec, sizeof(rec), cudaMemcpyHostToDevice));
    OPTIX_CHECK(optixSbtRecordPackHeader(g.miss, &rec));
    CUDA_CHECK(cudaMalloc((void**)&g.d_miss, sizeof(rec)));
    CUDA_CHECK(cudaMemcpy((void*)g.d_miss, &rec, sizeof(rec), cudaMemcpyHostToDevice));
    OPTIX_CHECK(optixSbtRecordPackHeader(g.hit, &rec));
    CUDA_CHECK(cudaMalloc((void**)&g.d_hit, sizeof(rec)));
    CUDA_CHECK(cudaMemcpy((void*)g.d_hit, &rec, sizeof(rec), cudaMemcpyHostToDevice));
    g.sbt = {};
    g.sbt.raygenRecord = g.d_raygen;
    g.sbt.missRecordBase = g.d_miss;
    g.sbt.missRecordStrideInBytes = sizeof(ShaderRecord);
    g.sbt.missRecordCount = 1;
    g.sbt.hitgroupRecordBase = g.d_hit;
    g.sbt.hitgroupRecordStrideInBytes = sizeof(ShaderRecord);
    g.sbt.hitgroupRecordCount = 1;

    CUDA_CHECK(cudaMalloc((void**)&g.d_params, sizeof(Rt3Params)));
    CUDA_CHECK(cudaMalloc((void**)&g.d_hits, sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc((void**)&g.d_rays, sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc((void**)&g.d_checksum, sizeof(unsigned long long)));

    // ------------------------------------------------------------- report
    FILE* csv = nullptr;
    if (!cfg.csv.empty()) csv = fopen(cfg.csv.c_str(), "w");
    if (csv)
        fprintf(csv, "tris,bounces,cells,clusters,gas_ms,ias_ms,tlas_ms,flat_gas_ms,"
                     "trace_ms,direct_ms,flat_ms,mray_per_s,ns_per_ray,hits,checksum,lod_ias_ms\n");

    printf("rt3bench: gpu=%d %dx%d spp=%d frames=%d bounces=%d quads=%d cluster=%d\n",
           cfg.gpu, cfg.width, cfg.height, cfg.spp, cfg.frames, cfg.bounces,
           cfg.quads, cfg.cluster);
    printf("OptiX headers: %d (ABI %d), traversable graph: ALLOW_ANY\n",
           OPTIX_VERSION, OPTIX_ABI_VERSION);

    g.outWords = (size_t)cfg.width * cfg.height * 2;
    CUDA_CHECK(cudaMalloc((void**)&g.d_out, g.outWords * sizeof(unsigned)));

    for (unsigned long long target : cfg.triTargets) {
        const unsigned trisPerCell = (unsigned)(2 * cfg.quads * cfg.quads);
        const unsigned cellsWanted = (unsigned)((target + trisPerCell - 1) / trisPerCell);
        const int gx = (int)std::ceil(std::sqrt((double)cellsWanted));
        const int gz = (cellsWanted + gx - 1) / gx;

        Scene scene;
        scene.gx = gx;
        scene.gz = gz;
        scene.halfX = gx * kCellFootprint * 0.5f;
        scene.halfZ = gz * kCellFootprint * 0.5f;
        scene.clusterX = (gx + cfg.cluster - 1) / cfg.cluster;
        scene.clusterZ = (gz + cfg.cluster - 1) / cfg.cluster;
        scene.cells.resize((size_t)gx * gz);
        scene.clusters.resize((size_t)scene.clusterX * scene.clusterZ);

        printf("\n== target %.2f Mtri: cells %dx%d (%d), clusters %dx%d (%d), %u tris/cell\n",
               (double)target / 1e6, gx, gz, gx * gz, scene.clusterX, scene.clusterZ,
               scene.clusterX * scene.clusterZ, trisPerCell);

        // ---- cell GAS
        auto t0 = Clock::now();
        for (int cz = 0; cz < gz; ++cz) {
            for (int cx = 0; cx < gx; ++cx) {
                const float ox = cx * kCellFootprint - scene.halfX;
                const float oz = cz * kCellFootprint - scene.halfZ;
                CellMesh m = buildCellMesh(ox, oz, cfg.quads, true);
                DeviceCell& dc = scene.cells[(size_t)cz * gx + cx];
                dc.triCount = (unsigned)(m.idx.size() / 3);
                scene.triCount += dc.triCount;
                scene.vertCount += m.verts.size();
                CUDA_CHECK(cudaMalloc((void**)&dc.verts, m.verts.size() * sizeof(float3)));
                CUDA_CHECK(cudaMalloc((void**)&dc.idx, m.idx.size() * sizeof(uint32_t)));
                CUDA_CHECK(cudaMemcpy((void*)dc.verts, m.verts.data(),
                                      m.verts.size() * sizeof(float3), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy((void*)dc.idx, m.idx.data(),
                                      m.idx.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
                OptixResult r = buildGas(dc.verts, dc.idx, (unsigned)m.verts.size(),
                                          dc.triCount, &dc.storage, false, &dc.gas);
                if (r != OPTIX_SUCCESS) {
                    fprintf(stderr, "cell GAS build failed: %s\n", optixGetErrorName(r));
                    return 1;
                }
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        const double gasMs = msSince(t0);
        printf("   gas_build      %9.1f ms total, %.3f ms/cell\n", gasMs,
               gasMs / (double)scene.cells.size());

        // ---- cluster IAS (one instance per cell)
        t0 = Clock::now();
        for (int ccz = 0; ccz < scene.clusterZ; ++ccz) {
            for (int ccx = 0; ccx < scene.clusterX; ++ccx) {
                DeviceCluster& dc = scene.clusters[(size_t)ccz * scene.clusterX + ccx];
                for (int j = 0; j < cfg.cluster; ++j) {
                    for (int i = 0; i < cfg.cluster; ++i) {
                        const int cx = ccx * cfg.cluster + i;
                        const int cz = ccz * cfg.cluster + j;
                        if (cx >= gx || cz >= gz) continue;
                        const DeviceCell& cell = scene.cells[(size_t)cz * gx + cx];
                        if (!cell.gas) continue;
                        OptixInstance inst = {};
                        inst.traversableHandle = cell.gas;
                        inst.flags = OPTIX_INSTANCE_FLAG_NONE;
                        inst.instanceId = (unsigned)((size_t)cz * gx + cx);
                        inst.sbtOffset = 0;
                        inst.visibilityMask = 0xFF;
                        setTranslation(inst, i * kCellFootprint, 0.f, j * kCellFootprint);
                        dc.hostInsts.push_back(inst);
                    }
                }
                if (dc.hostInsts.empty()) continue;
                dc.cellCount = (unsigned)dc.hostInsts.size();
                CUDA_CHECK(cudaMalloc((void**)&dc.instances,
                                      dc.hostInsts.size() * sizeof(OptixInstance)));
                CUDA_CHECK(cudaMemcpy((void*)dc.instances, dc.hostInsts.data(),
                                      dc.hostInsts.size() * sizeof(OptixInstance),
                                      cudaMemcpyHostToDevice));
                OptixResult r = buildIas(dc.instances, dc.cellCount, &dc.storage,
                                         false, true, &dc.ias);
                if (r != OPTIX_SUCCESS) {
                    fprintf(stderr, "cluster IAS build failed: %s\n", optixGetErrorName(r));
                    return 1;
                }
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        const double iasMs = msSince(t0);
        printf("   cluster_ias    %9.1f ms total, %.3f ms/cluster\n", iasMs,
               iasMs / (double)scene.clusters.size());

        // ---- TLAS (one instance per cluster)
        t0 = Clock::now();
        {
            std::vector<OptixInstance> insts;
            for (int ccz = 0; ccz < scene.clusterZ; ++ccz) {
                for (int ccx = 0; ccx < scene.clusterX; ++ccx) {
                    const DeviceCluster& dc = scene.clusters[(size_t)ccz * scene.clusterX + ccx];
                    if (!dc.ias) continue;
                    OptixInstance inst = {};
                    inst.traversableHandle = dc.ias;
                    inst.flags = OPTIX_INSTANCE_FLAG_NONE;
                    inst.instanceId = (unsigned)((size_t)ccz * scene.clusterX + ccx);
                    inst.sbtOffset = 0;
                    inst.visibilityMask = 0xFF;
                    setTranslation(inst, ccx * kClusterSpan - scene.halfX, 0.f,
                                   ccz * kClusterSpan - scene.halfZ);
                    insts.push_back(inst);
                }
            }
            scene.tlasInstanceCount = (unsigned)insts.size();
            scene.tlasHostInsts = insts;
            if (!insts.empty()) {
                CUDA_CHECK(cudaMalloc((void**)&scene.tlasInstances,
                                      insts.size() * sizeof(OptixInstance)));
                CUDA_CHECK(cudaMemcpy((void*)scene.tlasInstances, insts.data(),
                                      insts.size() * sizeof(OptixInstance),
                                      cudaMemcpyHostToDevice));
                OptixResult r = buildIas(scene.tlasInstances, scene.tlasInstanceCount,
                                         &scene.tlasStorage, false, true, &scene.tlas);
                if (r != OPTIX_SUCCESS) {
                    fprintf(stderr, "TLAS build failed: %s\n", optixGetErrorName(r));
                    return 1;
                }
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        const double tlasMs = msSince(t0);
        printf("   tlas_build     %9.3f ms (%u instances)\n", tlasMs, scene.tlasInstanceCount);

        // ---- trace the multi-level topology
        const float camY = 100.f;
        const float camZ = -scene.halfZ * 0.75f;
        const TraceResult multi = traceScene(scene.tlas, cfg.width, cfg.height,
                                             cfg.spp, cfg.frames, cfg.bounces,
                                             camY, camZ, g.outWords);
        printf("   trace          %9.3f ms/frame (%dx%d, %d spp) -> %.1f Mray/s, %.2f ns/ray\n",
               multi.medianMs, cfg.width, cfg.height, cfg.spp, multi.mrayPerS, multi.nsPerRay);
        printf("   hits           %u   sum_t %llu   rays %u (%.2f per pixel)\n",
               multi.hits, (unsigned long long)multi.checksum, multi.rays,
               (double)multi.rays / ((double)cfg.width * cfg.height * cfg.frames * cfg.spp));

        // ---- direct topology: TLAS -> cell GAS, no cluster level
        double directMs = -1;
        int directVerdict = 0;
        if (cfg.doDirect) {
            std::vector<OptixInstance> insts;
            for (int cz = 0; cz < gz; ++cz) {
                for (int cx = 0; cx < gx; ++cx) {
                    const DeviceCell& cell = scene.cells[(size_t)cz * gx + cx];
                    if (!cell.gas) continue;
                    OptixInstance inst = {};
                    inst.traversableHandle = cell.gas;
                    inst.flags = OPTIX_INSTANCE_FLAG_NONE;
                    inst.instanceId = (unsigned)((size_t)cz * gx + cx);
                    inst.sbtOffset = 0;
                    inst.visibilityMask = 0xFF;
                    setTranslation(inst, cx * kCellFootprint - scene.halfX, 0.f,
                                   cz * kCellFootprint - scene.halfZ);
                    insts.push_back(inst);
                }
            }
            CUdeviceptr dInst = 0, dStorage = 0;
            CUDA_CHECK(cudaMalloc((void**)&dInst, insts.size() * sizeof(OptixInstance)));
            CUDA_CHECK(cudaMemcpy((void*)dInst, insts.data(),
                                  insts.size() * sizeof(OptixInstance), cudaMemcpyHostToDevice));
            OptixTraversableHandle directTlas = {};
            OptixResult r = buildIas(dInst, (unsigned)insts.size(), &dStorage,
                                     false, true, &directTlas);
            if (r != OPTIX_SUCCESS) {
                fprintf(stderr, "direct TLAS build failed: %s\n", optixGetErrorName(r));
                return 1;
            }
            const TraceResult direct = traceScene(directTlas, cfg.width, cfg.height,
                                                  cfg.spp, cfg.frames, cfg.bounces,
                                                  camY, camZ, g.outWords);
            directMs = direct.medianMs;
            directVerdict = sameGeometry(multi, direct);
            printf("   direct_tlas    %9.3f ms/frame (TLAS -> %u cell GAS, no cluster level) "
                   "-> %.1f Mray/s  rays %u  hits %u  [%s]\n", direct.medianMs,
                   (unsigned)insts.size(), direct.mrayPerS, direct.rays, direct.hits,
                   directVerdict == 1 ? "same geometry" : "MISMATCH");
            cudaFree((void*)dInst);
            cudaFree((void*)dStorage);
        }

        // ---- flat single-level reference (R2 correctness + build time)
        double flatGasMs = 0, flatMs = -1;
        int flatVerdict = 0;  // 0 = not run, 1 = match, -1 = mismatch
        if (cfg.doFlat) {
            auto ft = Clock::now();
            std::vector<float3> allVerts;
            std::vector<uint32_t> allIdx;
            const unsigned vpc = (unsigned)((cfg.quads + 1) * (cfg.quads + 1));
            allVerts.reserve((size_t)scene.cells.size() * vpc);
            allIdx.reserve((size_t)scene.cells.size() * cfg.quads * cfg.quads * 6);
            for (int cz = 0; cz < gz; ++cz) {
                for (int cx = 0; cx < gx; ++cx) {
                    const float ox = cx * kCellFootprint - scene.halfX;
                    const float oz = cz * kCellFootprint - scene.halfZ;
                    CellMesh m = buildCellMesh(ox, oz, cfg.quads, false);  // world space
                    const uint32_t base = (uint32_t)allVerts.size();
                    allVerts.insert(allVerts.end(), m.verts.begin(), m.verts.end());
                    for (uint32_t i : m.idx) allIdx.push_back(base + i);
                }
            }
            CUdeviceptr dV = 0, dI = 0, dS = 0;
            CUDA_CHECK(cudaMalloc((void**)&dV, allVerts.size() * sizeof(float3)));
            CUDA_CHECK(cudaMalloc((void**)&dI, allIdx.size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpy((void*)dV, allVerts.data(),
                                  allVerts.size() * sizeof(float3), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy((void*)dI, allIdx.data(),
                                  allIdx.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            OptixTraversableHandle flatGas = {};
            OptixResult r = buildGas(dV, dI, (unsigned)allVerts.size(),
                                      (unsigned)(allIdx.size() / 3), &dS, false, &flatGas);
            if (r != OPTIX_SUCCESS) {
                fprintf(stderr, "flat GAS build failed: %s\n", optixGetErrorName(r));
                return 1;
            }
            OptixInstance inst = {};
            inst.traversableHandle = flatGas;
            inst.flags = OPTIX_INSTANCE_FLAG_NONE;
            inst.instanceId = 0;
            inst.sbtOffset = 0;
            inst.visibilityMask = 0xFF;
            setTranslation(inst, 0.f, 0.f, 0.f);
            CUdeviceptr dInst = 0, dTlasStorage = 0;
            CUDA_CHECK(cudaMalloc((void**)&dInst, sizeof(OptixInstance)));
            CUDA_CHECK(cudaMemcpy((void*)dInst, &inst, sizeof(OptixInstance),
                                  cudaMemcpyHostToDevice));
            OptixTraversableHandle flatTlas = {};
            r = buildIas(dInst, 1, &dTlasStorage, false, true, &flatTlas);
            if (r != OPTIX_SUCCESS) {
                fprintf(stderr, "flat TLAS build failed: %s\n", optixGetErrorName(r));
                return 1;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            flatGasMs = msSince(ft);
            const TraceResult flat = traceScene(flatTlas, cfg.width, cfg.height,
                                                cfg.spp, cfg.frames, cfg.bounces,
                                                camY, camZ, g.outWords);
            flatMs = flat.medianMs;
            flatVerdict = sameGeometry(multi, flat);
            printf("   flat_gas_build %9.1f ms for one AS with %llu tris (vs %d cell GAS + %d cluster IAS)\n",
                   flatGasMs, (unsigned long long)(allIdx.size() / 3), gx * gz,
                   scene.clusterX * scene.clusterZ);
            printf("   flat_trace     %9.3f ms/frame -> %.1f Mray/s   rays %u   hits %u   [topology check: %s]\n",
                   flat.medianMs, flat.mrayPerS, flat.rays, flat.hits,
                   flatVerdict == 1 ? "same geometry" : "MISMATCH");
            cudaFree((void*)dV); cudaFree((void*)dI); cudaFree((void*)dS);
            cudaFree((void*)dInst); cudaFree((void*)dTlasStorage);
        }

        // ---- LOD swap: coarse per-cell GAS swapped into the cluster IAS
        double lodIasMs = -1, lodTlasMs = -1;
        if (cfg.doLod) {
            auto lt = Clock::now();
            for (size_t ci = 0; ci < scene.cells.size(); ++ci) {
                DeviceCell& cell = scene.cells[ci];
                if (!cell.gas) continue;
                // Coarse version of the same cell, at 1/4 the quad count. The
                // heightfield is sampled at the cell's own world position so
                // the coarse mesh keeps the shape of the terrain.
                const int cq = std::max(2, cfg.quads / 4);
                const int cx = (int)(ci % (size_t)gx);
                const int cz = (int)(ci / (size_t)gx);
                const float ox = cx * kCellFootprint - scene.halfX;
                const float oz = cz * kCellFootprint - scene.halfZ;
                CellMesh cm = buildCellMesh(ox, oz, cq, true);
                if (cell.verts) g_retired.push_back(cell.verts);
                if (cell.idx) g_retired.push_back(cell.idx);
                cell.verts = 0;
                cell.idx = 0;
                CUDA_CHECK(cudaMalloc((void**)&cell.verts, cm.verts.size() * sizeof(float3)));
                CUDA_CHECK(cudaMalloc((void**)&cell.idx, cm.idx.size() * sizeof(uint32_t)));
                CUDA_CHECK(cudaMemcpy((void*)cell.verts, cm.verts.data(),
                                      cm.verts.size() * sizeof(float3), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy((void*)cell.idx, cm.idx.data(),
                                      cm.idx.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
                OptixResult r = buildGas(cell.verts, cell.idx, (unsigned)cm.verts.size(),
                                         (unsigned)(cm.idx.size() / 3), &cell.lodStorage,
                                         false, &cell.gasLod);
                if (r != OPTIX_SUCCESS) {
                    fprintf(stderr, "LOD GAS build failed: %s\n", optixGetErrorName(r));
                    return 1;
                }
            }
            const double lodBuildMs = msSince(lt);

            // swap every cell instance to its coarse GAS and rebuild the
            // cluster IAS: this is the LOD switch cost RT3 has to hit.
            lt = Clock::now();
            for (auto& cluster : scene.clusters) {
                if (!cluster.ias) continue;
                for (auto& inst : cluster.hostInsts) {
                    const size_t cellIndex = inst.instanceId;
                    if (cellIndex < scene.cells.size() && scene.cells[cellIndex].gasLod)
                        inst.traversableHandle = scene.cells[cellIndex].gasLod;
                }
                CUDA_CHECK(cudaMemcpy((void*)cluster.instances, cluster.hostInsts.data(),
                                      cluster.hostInsts.size() * sizeof(OptixInstance),
                                      cudaMemcpyHostToDevice));
                OptixTraversableHandle rebuilt = {};
                OptixResult r = buildIas(cluster.instances, cluster.cellCount,
                                         &cluster.storage, false, true, &rebuilt);
                if (r != OPTIX_SUCCESS) {
                    fprintf(stderr, "cluster IAS LOD rebuild failed: %s\n",
                            optixGetErrorName(r));
                    return 1;
                }
                cluster.ias = rebuilt;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            lodIasMs = msSince(lt);

            // The TLAS still references the old cluster IAS, so it has to be
            // rebuilt as well before the swap is usable.
            {
                const auto tt = Clock::now();
                for (size_t ci = 0; ci < scene.clusters.size(); ++ci) {
                    if (!scene.clusters[ci].ias) continue;
                    for (auto& inst : scene.tlasHostInsts) {
                        if (inst.instanceId == ci) inst.traversableHandle = scene.clusters[ci].ias;
                    }
                }
                if (!scene.tlasHostInsts.empty()) {
                    CUDA_CHECK(cudaMemcpy((void*)scene.tlasInstances, scene.tlasHostInsts.data(),
                                          scene.tlasHostInsts.size() * sizeof(OptixInstance),
                                          cudaMemcpyHostToDevice));
                    OptixTraversableHandle rebuilt = {};
                    OptixResult r = buildIas(scene.tlasInstances, scene.tlasInstanceCount,
                                             &scene.tlasStorage, false, true, &rebuilt);
                    if (r != OPTIX_SUCCESS) {
                        fprintf(stderr, "TLAS LOD rebuild failed: %s\n", optixGetErrorName(r));
                        return 1;
                    }
                    scene.tlas = rebuilt;
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                printf("   lod_tlas       %9.3f ms to repoint the TLAS at the rebuilt cluster IAS\n",
                       msSince(tt));
            }

            // Can the same swap be done with a refit (UPDATE) instead of a
            // full rebuild? This decides how cheap an in-place cell update is.
            // A refit only updates bounds, so the child handles have to stay
            // as they are: restore the fine GAS before probing it.
            printf("   lod_swap       %9.1f ms to build the coarse GAS, %.3f ms to swap "
                   "all %d cluster IAS\n", lodBuildMs, lodIasMs, scene.clusterX * scene.clusterZ);

            // Two refit questions, in this order:
            //   (a) can a refit change the child traversable handle?
            //   (b) does a refit with unchanged instances work at all?
            auto restoreHandles = [&](bool fine) {
                for (auto& cluster : scene.clusters) {
                    for (auto& inst : cluster.hostInsts) {
                        const size_t ci = inst.instanceId;
                        if (ci >= scene.cells.size()) continue;
                        const OptixTraversableHandle h = fine ? scene.cells[ci].gas
                                                               : scene.cells[ci].gasLod;
                        if (h) inst.traversableHandle = h;
                    }
                    if (cluster.hostInsts.empty()) continue;
                    CUDA_CHECK(cudaMemcpy((void*)cluster.instances, cluster.hostInsts.data(),
                                          cluster.hostInsts.size() * sizeof(OptixInstance),
                                          cudaMemcpyHostToDevice));
                }
            };
            auto refitAll = [&](double* ms, OptixResult* result) {
                const auto ut = Clock::now();
                OptixResult r = OPTIX_SUCCESS;
                for (auto& cluster : scene.clusters) {
                    if (!cluster.ias) continue;
                    OptixTraversableHandle refit = cluster.ias;
                    r = buildIas(cluster.instances, cluster.cellCount, &cluster.storage,
                                 true, true, &refit);
                    if (r != OPTIX_SUCCESS) break;
                    cluster.ias = refit;
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                *ms = msSince(ut);
                *result = r;
            };

            double msSwap = -1, msSame = -1;
            OptixResult rSwap = OPTIX_SUCCESS, rSame = OPTIX_SUCCESS;
            restoreHandles(true);
            refitAll(&msSwap, &rSwap);
            restoreHandles(false);
            refitAll(&msSame, &rSame);
            printf("   lod_refit      changed child handle: %s (%.3f ms)\n",
                   rSwap == OPTIX_SUCCESS ? "accepted" : optixGetErrorName(rSwap), msSwap);
            printf("   lod_refit      unchanged instances:  %s (%.3f ms)\n",
                   rSame == OPTIX_SUCCESS ? "accepted" : optixGetErrorName(rSame), msSame);
        }

        if (csv) {
            fprintf(csv, "%llu,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%.2f,%.3f,%u,%u,%.3f\n",
                    scene.triCount, cfg.bounces, gx * gz, scene.clusterX * scene.clusterZ,
                    gasMs, iasMs, tlasMs, flatGasMs, multi.medianMs, directMs, flatMs,
                    multi.mrayPerS, multi.nsPerRay, multi.hits, multi.checksum, lodIasMs);
        }

        freeScene(scene);
    }

    if (csv) fclose(csv);

    for (CUdeviceptr p : g_retired) cudaFree((void*)p);
    g_retired.clear();

    // teardown
    if (g.d_out) cudaFree((void*)g.d_out);
    if (g.d_hits) cudaFree((void*)g.d_hits);
    if (g.d_rays) cudaFree((void*)g.d_rays);
    if (g.d_checksum) cudaFree((void*)g.d_checksum);
    if (g.d_params) cudaFree((void*)g.d_params);
    if (g.d_raygen) cudaFree((void*)g.d_raygen);
    if (g.d_miss) cudaFree((void*)g.d_miss);
    if (g.d_hit) cudaFree((void*)g.d_hit);
    if (g.d_temp) cudaFree((void*)g.d_temp);
    if (g.pipeline) optixPipelineDestroy(g.pipeline);
    if (g.hit) optixProgramGroupDestroy(g.hit);
    if (g.miss) optixProgramGroupDestroy(g.miss);
    if (g.raygen) optixProgramGroupDestroy(g.raygen);
    if (g.module) optixModuleDestroy(g.module);
    if (g.ctx) optixDeviceContextDestroy(g.ctx);
    return 0;
}

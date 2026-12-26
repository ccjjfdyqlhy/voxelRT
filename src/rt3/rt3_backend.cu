// rt3_backend.cu - VoxelRT3 backend.
//
// Acceleration structure topology (docs/rt-core-engine-plan.md §1.2):
//
//   TLAS (1)  ->  cluster IAS (8x8x8 cells)  ->  cell GAS (64x64x64 blocks)
//
// The cells are anchored in the absolute world, so walking does not touch
// the structures: a cell keeps its geometry and its instance transform
// until the voxel data inside it changes. Only the cells that enter or
// leave the window are built or dropped.
//
// The camera is kept in the world with a floating origin: the instance
// transforms and the camera are both relative to a rebase point that only
// moves when the player walks more than 2^18 blocks away, which keeps
// every float32 coordinate small.
//
// The path tracer, the materials and the post processing are reused from
// the existing backend, so the images can be compared directly.

#include "rt3_backend.h"
#include "rt3_mesh.h"

#include "../world.h"
#include "../mesh.h"
#include "../water.h"
#include "../platform.h"   // platExecutableDir: the PTX sits next to the exe

#include <optix.h>
#include <optix_stubs.h>
#include <optix_stack_size.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#define CUDA_CHECK(x)                                                        \
    do {                                                                     \
        cudaError_t e_ = (x);                                                \
        if (e_ != cudaSuccess) {                                             \
            fprintf(stderr, "rt3: CUDA error %s at %s:%d\n",                 \
                    cudaGetErrorString(e_), __FILE__, __LINE__);              \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

#define OPTIX_CHECK(x)                                                       \
    do {                                                                     \
        OptixResult r_ = (x);                                                \
        if (r_ != OPTIX_SUCCESS) {                                           \
            fprintf(stderr, "rt3: OptiX error %d (%s) at %s:%d\n", (int)r_,   \
                    optixGetErrorName(r_), __FILE__, __LINE__);              \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

namespace {

using Clock = std::chrono::steady_clock;
double msSince(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

constexpr int kCellChunks = 8;                    // chunks per cell edge
constexpr int kChunksPerCell = kCellChunks * kCellChunks * kCellChunks;      // 512
constexpr int kClusterCells = 8;                  // cells per cluster edge
constexpr int kCellsPerCluster = kClusterCells * kClusterCells * kClusterCells;
// The floating origin follows the camera: it is moved once the camera
// walked this many blocks away from it. 256 blocks keeps every float32
// coordinate of the instance translations well below a thousandth of a block
// (float32 has ~7 decimal digits), while the rebase itself only rebuilds
// the TLAS (0.1 ms), never the geometry.
constexpr double kRebaseLimit = 256.0;            // blocks
constexpr int kCellBlocks = kCellChunks * 8;      // 64 blocks per cell edge

uint64_t cellKey(int64_t cx, int64_t cy, int64_t cz) {
    const uint64_t x = (uint64_t)(cx + 0x80000) & 0x1FFFFF;
    const uint64_t y = (uint64_t)(cy + 0x80000) & 0x1FFFFF;
    const uint64_t z = (uint64_t)(cz + 0x80000) & 0x1FFFFF;
    return x | (y << 21) | (z << 42);
}

int64_t floorDiv(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b) != 0 && ((a < 0) != (b < 0))) --q;
    return q;
}
int64_t modPos(int64_t a, int64_t n) { return ((a % n) + n) % n; }

// ------------------------------------------------------------------ state
struct Cell {
    int64_t cx = 0, cy = 0, cz = 0;      // the absolute cell index
    int64_t ox = 0, oy = 0, oz = 0;      // the absolute block origin
    int cluster = -1;
    int slot = -1;                       // the position in the SBT
    int chunkCount = 0;
    Rt3MeshBuffers mesh;
    OptixTraversableHandle gas = {};
    CUdeviceptr storage = 0;
    bool valid = false;
};

struct Cluster {
    int64_t cx = 0, cy = 0, cz = 0;
    OptixTraversableHandle ias = {};
    CUdeviceptr storage = 0;
    std::vector<OptixInstance> instances;
};

// The per frame plan, computed once on the CPU side.
struct Plan {
    bool valid = false;
    int cX = 0, cY = 0, cZ = 0;
    int ringX = 0, ringY = 0, ringZ = 0;
    int64_t originChunkX = 0, originChunkY = 0, originChunkZ = 0;
    int cellMinX = 0, cellMinY = 0, cellMinZ = 0;
    int cellMaxX = 0, cellMaxY = 0, cellMaxZ = 0;
    std::vector<uint64_t> keys;          // the cells in the window, in order
    std::vector<uint64_t> dirty;         // the cells whose content changed
    // The dirty cells ACCUMULATE over the plans of one frame. The world
    // clears its pending list after every sync, so a second sync before the
    // next render (a window slide, a render distance change) would drop the
    // cells that the first sync had marked - and the edited cell would keep
    // its old mesh forever (the placed block stayed invisible). Every entry
    // remembers the plan version that introduced it, so a device picks up
    // exactly the cells it has not applied yet.
    std::vector<std::pair<uint64_t, uint64_t>> dirtyQueue;   // (version, cell)
    bool fullRebuild = true;
    bool sceneChanged = false;
    uint64_t version = 0;                // bumped for every new plan
};

struct Device {
    std::vector<Cell> cells;
    std::map<uint64_t, int> cellIndex;
    std::vector<Cluster> clusters;
    std::map<uint64_t, int> clusterIndex;
    OptixTraversableHandle tlas = {};
    CUdeviceptr tlasStorage = 0;
    // streaming readiness mask (bit per cell, indexed window-relative); null
    // while every cell is valid
    CUdeviceptr readyMask = 0;
    size_t readyCap = 0;
    int readyModX = 0, readyModY = 0, readyModZ = 0;
    int readyDimX = 0, readyDimY = 0, readyDimZ = 0;
    CUdeviceptr tlasInstances = 0;
    std::vector<OptixInstance> tlasHost;

    // the sphere gas (analytic primitives), instanced in the TLAS
    OptixTraversableHandle sphereGas = {};
    CUdeviceptr sphereStorage = 0;
    CUdeviceptr sphereData = 0;
    CUdeviceptr sphereAabb = 0;
    unsigned sphereCount = 0;
    uint64_t sphereHash = 0;          // detects a change of the sphere set

    // the work this device still has to do
    uint64_t appliedVersion = 0;
    bool structuresDirty = true;   // cells or transforms changed
    std::vector<uint64_t> pendingDirty;
    bool pendingFull = true;

    // the shader binding table
    CUdeviceptr dRaygen = 0, dMiss = 0, dHit = 0;
    size_t dHitCap = 0;               // byte size of the dHit allocation
    std::vector<char> hitRecords;
    OptixShaderBindingTable sbt = {};
};

struct Runtime {
    OptixDeviceContext ctx = nullptr;
    OptixModule module = nullptr;
    OptixProgramGroup raygen = nullptr, miss = nullptr, hit = nullptr, hitSphere = nullptr;
    OptixPipeline pipeline = nullptr;
    CUdeviceptr dParams = 0;
    CUdeviceptr dTemp = 0;
    size_t tempCap = 0;
    bool ok = false;
};

Runtime g;
Plan g_plan;
std::vector<Device> g_devices;
int g_deviceCount = 0;
double g_rebaseX = 0, g_rebaseY = 0, g_rebaseZ = 0;   // the floating origin
bool g_rebaseSet = false;
Rt3Stats g_stats;
// The CPU-side world of the last plan. The small-block (MAT_SUBDIV) geometry
// is meshed on the CPU (see meshAppendSubdivChunk) because it is rare and
// needs the window pool; keep the pointer so the device sync can reach it.
World* g_planWorld = nullptr;

// the SBT record layout must match the device side VoxelHitRecord
struct VoxelRecord {
    const float3*   verts;
    const float2*   uv;
    const uint32_t* idx;
    const uint8_t*  mat;
    const uint32_t* normal;
};
template <typename T>
struct alignas(OPTIX_SBT_RECORD_HEADER_SIZE) SbtRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};
using VoxelSbtRecord = SbtRecord<VoxelRecord>;

std::string findPtx() {
    std::vector<std::string> dirs;
    if (const char* env = std::getenv("VOXELRT_PTX_DIR")) {
        if (*env) dirs.push_back(env);
    }
    const std::string exeDir = platExecutableDir();
    if (!exeDir.empty() && exeDir != ".") {
        dirs.push_back(exeDir);
        dirs.push_back(exeDir + "/..");
    }
    dirs.push_back(".");
    dirs.push_back("build");             // embedded host run from the repo root
    for (const auto& d : dirs) {
        std::string f = d + "/rt_optix_kernels.ptx";
        FILE* fp = fopen(f.c_str(), "rb");
        if (fp) { fclose(fp); return f; }
    }
    return "";
}

bool allocTemp(size_t bytes) {
    if (bytes <= g.tempCap && g.dTemp) return true;
    if (g.dTemp) { cudaFree((void*)g.dTemp); g.dTemp = 0; g.tempCap = 0; }
    CUDA_CHECK(cudaMalloc((void**)&g.dTemp, bytes));
    g.tempCap = bytes;
    return true;
}

// Synchronize and report the first failing stage, so a broken acceleration
// structure does not surface as an unrelated error later on.
void checkCuda(const char* where) {
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        fprintf(stderr, "rt3: CUDA error %s (%s) at %s\n", cudaGetErrorString(e), where,
                cudaGetErrorName(e));
        exit(1);
    }
}

void setTranslation(OptixInstance& inst, double x, double y, double z) {
    const float m[12] = { 1,0,0,(float)x, 0,1,0,(float)y, 0,0,1,(float)z };
    memcpy(inst.transform, m, sizeof(m));
}

// ------------------------------------------------------------------ AS build
// ---------------------------------------------------- subdiv (small blocks)
// The GPU mesher only produces large-block faces. Subdivided cells
// (MAT_SUBDIV) are meshed on the CPU instead - they are rare, and reusing the
// reference mesher guarantees the RT3 image has exactly the same small-block
// geometry as the CUDA/OptiX paths (including the 8x8 patch subdivision of a
// large face that borders a subdivided cell, which is what keeps the
// interface watertight).
//
// The extra triangles are appended to the cell's device mesh buffers after
// the GPU large-block pass with a plain host->device copy, and the cell's
// vertex/index counts are bumped so the GAS covers them.
bool appendSubdivGeometry(World& world, Cell& cell, const int* chunkList,
                          const float3* origins, unsigned chunkCount) {
    if (!g_planWorld) return true;
    std::vector<float3> vadd;
    std::vector<float2> uvadd;
    std::vector<uint32_t> iadd;
    std::vector<uint8_t> madd;
    std::vector<uint32_t> nadd;
    // The GPU large-block pass already wrote `cell.mesh.vertCount` vertices;
    // the small-block vertices land after them, so every appended index has to
    // be biased by that count (getting this wrong makes the new triangles
    // point at the large-block vertices and they never show up).
    const unsigned v0 = cell.mesh.vertCount;
    const unsigned i0 = cell.mesh.idxCount;
    ChunkMesh sub;
    for (unsigned ci = 0; ci < chunkCount; ++ci) {
        sub.clear();
        const bool any = meshAppendSubdivChunk(world, chunkList[ci], sub);
        if (!any || sub.idx.empty()) continue;
        const uint32_t base = v0 + (uint32_t)vadd.size();
        const float3 o = origins ? origins[ci] : make_float3(0.f, 0.f, 0.f);
        for (size_t k = 0; k < sub.verts.size(); ++k)
            vadd.push_back(sub.verts[k] + o);
        for (size_t k = 0; k < sub.uv.size(); ++k) uvadd.push_back(sub.uv[k]);
        for (size_t k = 0; k < sub.idx.size(); ++k) iadd.push_back(sub.idx[k] + base);
        for (size_t k = 0; k < sub.mat.size(); ++k) madd.push_back(sub.mat[k]);
        for (size_t k = 0; k < sub.normal.size(); ++k) nadd.push_back(sub.normal[k]);
    }
    if (iadd.empty()) return true;

    const unsigned extraVerts = (unsigned)vadd.size();
    const unsigned extraIdx = (unsigned)iadd.size();
    if (v0 + extraVerts > cell.mesh.vertCap || i0 + extraIdx > cell.mesh.idxCap) {
        // grow the buffers: copy the existing device content into a bigger one
        Rt3MeshBuffers bigger;
        if (!rt3_mesh_reserve(bigger, 1024,
                              std::max(cell.mesh.vertCap, v0 + extraVerts) * 2u,
                              std::max(cell.mesh.idxCap, i0 + extraIdx) * 2u))
            return false;
        auto copy = [](Rt3DevicePtr dst, Rt3DevicePtr src, size_t bytes) {
            return cudaMemcpy((void*)dst, (void*)src, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess;
        };
        bool ok = copy(bigger.verts, cell.mesh.verts, (size_t)v0 * sizeof(float3)) &&
                  copy(bigger.uvs, cell.mesh.uvs, (size_t)v0 * sizeof(float2)) &&
                  copy(bigger.idx, cell.mesh.idx, (size_t)i0 * sizeof(uint32_t)) &&
                  copy(bigger.mat, cell.mesh.mat, (size_t)(i0 / 3) * sizeof(uint8_t)) &&
                  copy(bigger.nrm, cell.mesh.nrm, (size_t)(i0 / 3) * sizeof(unsigned));
        if (!ok) { rt3_mesh_release(bigger); return false; }
        rt3_mesh_release(cell.mesh);
        cell.mesh = bigger;
    }
    CUDA_CHECK(cudaMemcpy((void*)(cell.mesh.verts + (size_t)v0 * sizeof(float3)),
                          vadd.data(), extraVerts * sizeof(float3), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy((void*)(cell.mesh.uvs + (size_t)v0 * sizeof(float2)),
                          uvadd.data(), extraVerts * sizeof(float2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy((void*)(cell.mesh.idx + (size_t)i0 * sizeof(uint32_t)),
                          iadd.data(), extraIdx * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy((void*)(cell.mesh.mat + (size_t)(i0 / 3) * sizeof(uint8_t)),
                          madd.data(), (extraIdx / 3) * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy((void*)(cell.mesh.nrm + (size_t)(i0 / 3) * sizeof(unsigned)),
                          nadd.data(), (extraIdx / 3) * sizeof(unsigned), cudaMemcpyHostToDevice));
    cell.mesh.vertCount = v0 + extraVerts;
    cell.mesh.idxCount = i0 + extraIdx;
    return true;
}

OptixTraversableHandle buildCellGas(Cell& cell) {
    if (cell.mesh.idxCount == 0) return {};
    OptixBuildInput bi = {};
    bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    bi.triangleArray.vertexStrideInBytes = sizeof(float3);
    bi.triangleArray.numVertices = cell.mesh.vertCount;
    // the array of vertex buffer pointers is host memory (see OptiX docs)
    bi.triangleArray.vertexBuffers = (const CUdeviceptr*)&cell.mesh.verts;
    unsigned int geomFlags[1] = { OPTIX_GEOMETRY_FLAG_NONE };
    bi.triangleArray.flags = geomFlags;
    bi.triangleArray.numSbtRecords = 1;
    bi.triangleArray.sbtIndexOffsetBuffer = 0;
    bi.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    bi.triangleArray.indexStrideInBytes = 3 * sizeof(uint32_t);
    bi.triangleArray.numIndexTriplets = cell.mesh.idxCount / 3;
    bi.triangleArray.indexBuffer = cell.mesh.idx;

    OptixAccelBuildOptions ao = {};
    ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes = {};
    OPTIX_CHECK(optixAccelComputeMemoryUsage(g.ctx, &ao, &bi, 1, &sizes));
    if (!allocTemp(sizes.tempSizeInBytes)) return {};
    if (cell.storage) cudaFree((void*)cell.storage);
    cell.storage = 0;
    CUDA_CHECK(cudaMalloc((void**)&cell.storage, sizes.outputSizeInBytes));
    OptixTraversableHandle out = {};
    OPTIX_CHECK(optixAccelBuild(g.ctx, 0, &ao, &bi, 1, g.dTemp, sizes.tempSizeInBytes,
                                cell.storage, sizes.outputSizeInBytes, &out, nullptr, 0));
    return out;
}

OptixTraversableHandle buildIas(const std::vector<OptixInstance>& insts,
                                 CUdeviceptr* storage, CUdeviceptr* deviceInstances,
                                 bool update) {
    if (insts.empty()) return {};
    if (*deviceInstances) cudaFree((void*)*deviceInstances);
    *deviceInstances = 0;
    CUDA_CHECK(cudaMalloc((void**)deviceInstances, insts.size() * sizeof(OptixInstance)));
    CUDA_CHECK(cudaMemcpy((void*)*deviceInstances, insts.data(),
                          insts.size() * sizeof(OptixInstance), cudaMemcpyHostToDevice));

    OptixBuildInput bi = {};
    bi.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    bi.instanceArray.instances = *deviceInstances;
    bi.instanceArray.numInstances = (unsigned)insts.size();
    bi.instanceArray.instanceStride = sizeof(OptixInstance);

    OptixAccelBuildOptions ao = {};
    ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes = {};
    OPTIX_CHECK(optixAccelComputeMemoryUsage(g.ctx, &ao, &bi, 1, &sizes));
    const size_t scratch = update ? sizes.tempUpdateSizeInBytes : sizes.tempSizeInBytes;
    if (!allocTemp(scratch)) return {};
    if (*storage) cudaFree((void*)*storage);
    *storage = 0;
    CUDA_CHECK(cudaMalloc((void**)storage, sizes.outputSizeInBytes));
    OptixTraversableHandle out = {};
    OPTIX_CHECK(optixAccelBuild(g.ctx, 0, &ao, &bi, 1, g.dTemp, scratch, *storage,
                                sizes.outputSizeInBytes, &out, nullptr, 0));
    return out;
}

// ------------------------------------------------------------------ runtime
bool initRuntime() {
    if (g.ok) return true;
    if (optixInit() != OPTIX_SUCCESS) {
        fprintf(stderr, "rt3: optixInit failed (driver too old for the vendored headers)\n");
        return false;
    }
    OptixDeviceContextOptions dco = {};
    dco.logCallbackLevel = 3;
    OPTIX_CHECK(optixDeviceContextCreate(0, &dco, &g.ctx));

    const std::string ptxPath = findPtx();
    if (ptxPath.empty()) {
        fprintf(stderr, "rt3: rt_optix_kernels.ptx not found\n");
        return false;
    }
    FILE* f = fopen(ptxPath.c_str(), "rb");
    fseek(f, 0, SEEK_END);
    const long ptxSize = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> ptx((size_t)ptxSize + 1, 0);
    if (fread(ptx.data(), 1, (size_t)ptxSize, f) != (size_t)ptxSize) { fclose(f); return false; }
    fclose(f);

    OptixPipelineCompileOptions pc = {};
    // the TLAS -> cluster IAS -> cell GAS chain needs the permissive flag
    pc.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY;
    pc.numPayloadValues = 4;
    pc.numAttributeValues = 2;
    pc.pipelineLaunchParamsVariableName = "launchParams";
    pc.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE |
                               OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;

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
    pgd.raygen.entryFunctionName = "__raygen__renderFrame";
    logSize = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g.ctx, &pgd, 1, &pgo, log, &logSize, &g.raygen));

    pgd = {};
    pgd.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    pgd.miss.module = g.module;
    pgd.miss.entryFunctionName = "__miss__radiance";
    logSize = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g.ctx, &pgd, 1, &pgo, log, &logSize, &g.miss));

    pgd = {};
    pgd.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    pgd.hitgroup.moduleCH = g.module;
    pgd.hitgroup.entryFunctionNameCH = "__closesthit__voxel";
    logSize = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g.ctx, &pgd, 1, &pgo, log, &logSize, &g.hit));

    pgd = {};
    pgd.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    pgd.hitgroup.moduleIS = g.module;
    pgd.hitgroup.entryFunctionNameIS = "__intersection__sphere";
    pgd.hitgroup.moduleCH = g.module;
    pgd.hitgroup.entryFunctionNameCH = "__closesthit__sphere";
    logSize = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g.ctx, &pgd, 1, &pgo, log, &logSize, &g.hitSphere));

    OptixPipelineLinkOptions lp = {};
    lp.maxTraceDepth = 1;
    OptixProgramGroup programs[] = { g.raygen, g.miss, g.hit, g.hitSphere };
    logSize = sizeof(log);
    OPTIX_CHECK(optixPipelineCreate(g.ctx, &pc, &lp, programs, 4, log, &logSize, &g.pipeline));

    OptixStackSizes stack{};
    for (auto grp : programs) OPTIX_CHECK(optixUtilAccumulateStackSizes(grp, &stack, g.pipeline));
    uint32_t traversal = 0, state = 0, continuation = 0;
    OPTIX_CHECK(optixUtilComputeStackSizes(&stack, 1, 0, 0, &traversal, &state, &continuation));
    OPTIX_CHECK(optixPipelineSetStackSize(g.pipeline, traversal, state, continuation, 3));

    CUDA_CHECK(cudaMalloc((void**)&g.dParams, sizeof(RtParams)));
    g.ok = true;
    return true;
}

// ------------------------------------------------------------------ spheres
// The spheres are analytic primitives in their own GAS. They live in the
// window-local mirror, so they are copied to the host and moved into the
// world relative frame before the GAS is built. The GAS is only rebuilt when
// the sphere set (or the frame offset, which a rebase changes) actually
// changed - otherwise every sync would rebuild it.
// Returns true when the GAS was rebuilt.
bool buildSphereGas(Device& dev, const WorldGPU& gpu, double offsetX, double offsetY,
                    double offsetZ) {
    const unsigned n = (unsigned)gpu.numSpheres;
    std::vector<SphereObj> spheres(n);
    if (n) {
        if (!gpu.spheres) return false;
        CUDA_CHECK(cudaMemcpy(spheres.data(), (void*)gpu.spheres,
                              (size_t)n * sizeof(SphereObj), cudaMemcpyDeviceToHost));
    }
    // The hash covers the count, the frame offset and every sphere, so a
    // rebase (which moves all of them) rebuilds the GAS as well.
    uint64_t hash = 1469598103934665603ull;
    auto mix = [&hash](uint64_t v) { hash ^= v; hash *= 1099511628211ull; };
    auto mixCoord = [&mix](double v) { mix((uint64_t)(int64_t)std::llround(v * 64.0)); };
    mix(n);
    mixCoord(offsetX); mixCoord(offsetY); mixCoord(offsetZ);
    for (unsigned i = 0; i < n; ++i) {
        mix((uint64_t)(uint32_t)spheres[i].mat);
        mixCoord(spheres[i].x); mixCoord(spheres[i].y); mixCoord(spheres[i].z);
        mixCoord(spheres[i].r);
    }
    if (hash == dev.sphereHash && dev.sphereCount == n) return false;
    dev.sphereHash = hash;

    if (dev.sphereData) cudaFree((void*)dev.sphereData);
    if (dev.sphereAabb) cudaFree((void*)dev.sphereAabb);
    if (dev.sphereStorage) cudaFree((void*)dev.sphereStorage);
    dev.sphereData = dev.sphereAabb = dev.sphereStorage = 0;
    dev.sphereGas = {};
    dev.sphereCount = n;
    if (n == 0) return true;

    // the sphere data lives on the device: bring it over, move it into the
    // world relative frame and upload it again
    for (unsigned i = 0; i < n; ++i) {
        spheres[i].x = (float)(spheres[i].x + offsetX);
        spheres[i].y = (float)(spheres[i].y + offsetY);
        spheres[i].z = (float)(spheres[i].z + offsetZ);
    }
    std::vector<float> aabb((size_t)n * 6);
    for (unsigned i = 0; i < n; ++i) {
        const SphereObj& s = spheres[i];
        aabb[i * 6 + 0] = s.x - s.r; aabb[i * 6 + 1] = s.y - s.r;
        aabb[i * 6 + 2] = s.z - s.r; aabb[i * 6 + 3] = s.x + s.r;
        aabb[i * 6 + 4] = s.y + s.r; aabb[i * 6 + 5] = s.z + s.r;
    }
    CUDA_CHECK(cudaMalloc((void**)&dev.sphereData, (size_t)n * sizeof(SphereObj)));
    CUDA_CHECK(cudaMalloc((void**)&dev.sphereAabb, aabb.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy((void*)dev.sphereData, spheres.data(),
                          (size_t)n * sizeof(SphereObj), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy((void*)dev.sphereAabb, aabb.data(),
                          aabb.size() * sizeof(float), cudaMemcpyHostToDevice));

    OptixBuildInput bi = {};
    bi.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    bi.customPrimitiveArray.aabbBuffers = &dev.sphereAabb;
    bi.customPrimitiveArray.numPrimitives = n;
    bi.customPrimitiveArray.strideInBytes = 6 * sizeof(float);
    unsigned int geomFlags[1] = { OPTIX_GEOMETRY_FLAG_NONE };
    bi.customPrimitiveArray.flags = geomFlags;
    bi.customPrimitiveArray.numSbtRecords = 1;
    bi.customPrimitiveArray.sbtIndexOffsetBuffer = 0;
    OptixAccelBuildOptions ao = {};
    ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes = {};
    OPTIX_CHECK(optixAccelComputeMemoryUsage(g.ctx, &ao, &bi, 1, &sizes));
    if (!allocTemp(sizes.tempSizeInBytes)) return false;
    if (dev.sphereStorage) cudaFree((void*)dev.sphereStorage);
    dev.sphereStorage = 0;
    CUDA_CHECK(cudaMalloc((void**)&dev.sphereStorage, sizes.outputSizeInBytes));
    OPTIX_CHECK(optixAccelBuild(g.ctx, 0, &ao, &bi, 1, g.dTemp, sizes.tempSizeInBytes,
                                dev.sphereStorage, sizes.outputSizeInBytes, &dev.sphereGas,
                                nullptr, 0));
    return true;
}

}  // namespace

// ---------------------------------------------------------------------- API
bool rt3_sync_world(World& w) {
    const bool sceneChanged = g_planWorld && g_planWorld != &w;
    if (sceneChanged) g_plan = Plan{}; // never reuse another scene's geometry
    g_planWorld = &w;
    Plan p;
    p.cX = w.winChunksX; p.cY = w.winChunksY; p.cZ = w.winChunksZ;
    p.ringX = w.ringX; p.ringY = w.ringY; p.ringZ = w.ringZ;
    p.originChunkX = w.winCX; p.originChunkY = w.winCY; p.originChunkZ = w.winCZ;

    // the cells that intersect the window, in absolute world coordinates
    const int64_t x0 = p.originChunkX, x1 = p.originChunkX + p.cX - 1;
    const int64_t y0 = p.originChunkY, y1 = p.originChunkY + p.cY - 1;
    const int64_t z0 = p.originChunkZ, z1 = p.originChunkZ + p.cZ - 1;
    p.cellMinX = (int)floorDiv(x0, kCellChunks); p.cellMaxX = (int)floorDiv(x1, kCellChunks);
    p.cellMinY = (int)floorDiv(y0, kCellChunks); p.cellMaxY = (int)floorDiv(y1, kCellChunks);
    p.cellMinZ = (int)floorDiv(z0, kCellChunks); p.cellMaxZ = (int)floorDiv(z1, kCellChunks);

    for (int cz = p.cellMinZ; cz <= p.cellMaxZ; ++cz)
        for (int cy = p.cellMinY; cy <= p.cellMaxY; ++cy)
            for (int cx = p.cellMinX; cx <= p.cellMaxX; ++cx)
                p.keys.push_back(cellKey(cx, cy, cz));

    // the cells whose content changed
    const bool sizeChanged = (p.cX != g_plan.cX || p.cY != g_plan.cY || p.cZ != g_plan.cZ);
    p.fullRebuild = !g_plan.valid || sizeChanged || sceneChanged;
    p.sceneChanged = sceneChanged;
    for (int slot : w.pendingMeshChunks()) {
        int wx, wy, wz;
        w.windowChunkCoords(slot, wx, wy, wz);
        const int64_t ax = p.originChunkX + wx, ay = p.originChunkY + wy, az = p.originChunkZ + wz;
        p.dirty.push_back(cellKey((int64_t)floorDiv(ax, kCellChunks),
                                   (int64_t)floorDiv(ay, kCellChunks),
                                   (int64_t)floorDiv(az, kCellChunks)));
    }
    std::sort(p.dirty.begin(), p.dirty.end());
    p.dirty.erase(std::unique(p.dirty.begin(), p.dirty.end()), p.dirty.end());
    p.valid = true;
    // The version only changes when the plan really changed: the set of
    // cells in the window, the cells that have to be re-meshed, or the
    // window geometry. Bumping it on every sync made the "nothing changed"
    // early-out in rt3_sync_device() unreachable, and the cluster IAS + TLAS
    // were rebuilt on every single frame.
    const bool planChanged =
        !g_plan.valid || !p.dirty.empty() || g_plan.keys != p.keys ||
        g_plan.cX != p.cX || g_plan.cY != p.cY || g_plan.cZ != p.cZ ||
        g_plan.ringX != p.ringX || g_plan.ringY != p.ringY || g_plan.ringZ != p.ringZ ||
        g_plan.originChunkX != p.originChunkX || g_plan.originChunkY != p.originChunkY ||
        g_plan.originChunkZ != p.originChunkZ;
    p.version = planChanged ? g_plan.version + 1 : g_plan.version;

    // The dirty cells go into the queue with the version that introduced
    // them. The world clears its pending list after every sync, so without
    // the queue the cells of an edit would be lost when a second sync (the
    // window slide of the same frame) recomputed the plan with an empty
    // pending list - the edited cell would keep its old mesh and a block
    // that was placed would stay invisible until the game was restarted.
    p.dirtyQueue = g_plan.dirtyQueue;
    for (uint64_t key : p.dirty)
        p.dirtyQueue.push_back({p.version, key});

    // Drop the entries that every device has applied.
    uint64_t oldest = UINT64_MAX;
    for (const auto& d : g_devices)
        if (d.appliedVersion > 0) oldest = std::min(oldest, d.appliedVersion);
    if (oldest != UINT64_MAX) {
        auto& q = p.dirtyQueue;
        q.erase(std::remove_if(q.begin(), q.end(),
                               [oldest](const std::pair<uint64_t, uint64_t>& e) {
                                   return e.first <= oldest;
                               }),
                q.end());
    }

    g_plan = p;
    return true;
}

bool rt3_sync_device(const WorldGPU& gpu, const CamParams& cam) {
    if (!initRuntime()) return false;
    rt_mirror_wait(); // the mesher reads the device mirror on the default
                      // stream: order it after the async window uploads
    const Plan& p = g_plan;
    if (!p.valid) return false;

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if ((int)g_devices.size() <= device) g_devices.resize(device + 1);
    Device& dev = g_devices[device];
    if (p.sceneChanged) {
        for (auto& c : dev.cells) {
            rt3_mesh_release(c.mesh);
            if (c.storage) cudaFree((void*)c.storage);
        }
        dev.cells.clear();
        dev.cellIndex.clear();
        for (auto& cl : dev.clusters) if (cl.storage) cudaFree((void*)cl.storage);
        dev.clusters.clear();
        dev.clusterIndex.clear();
        if (dev.tlasInstances) cudaFree((void*)dev.tlasInstances);
        dev.tlasInstances = 0;
        dev.tlas = {};
        dev.hitRecords.clear();
        dev.appliedVersion = 0;
        dev.pendingDirty.clear();
        dev.pendingFull = true;
        dev.structuresDirty = true;
    }

    // ---- the floating origin: the structures and the camera live in world
    // coordinates, relative to a rebase point that follows the camera. The
    // rebase keeps every float32 coordinate small (the cell geometry is
    // cell-local, so only the instance translations are large), which is what
    // makes the RT3 image match the DDA reference bit for bit.
    //
    // A rebase only changes the TLAS instance translations - the cell
    // geometry and the cluster IAS (whose cell transforms are relative to the
    // cluster origin) stay untouched, so nothing has to be re-meshed.
    bool rebaseMoved = false;
    {
        const double camWX = cam.originX + cam.pos.x;
        const double camWY = cam.originY + cam.pos.y;
        const double camWZ = cam.originZ + cam.pos.z;
        if (!g_rebaseSet) {
            // The first rebase centres the frame on the camera: from then on
            // the coordinates stay within a few hundred blocks, whatever the
            // absolute position in the (infinite) world is.
            g_rebaseX = camWX; g_rebaseY = camWY; g_rebaseZ = camWZ;
            g_rebaseSet = true;
            rebaseMoved = true;
        } else {
            const double dx = camWX - g_rebaseX, dy = camWY - g_rebaseY,
                         dz = camWZ - g_rebaseZ;
            if (std::fabs(dx) > kRebaseLimit || std::fabs(dy) > kRebaseLimit ||
                std::fabs(dz) > kRebaseLimit) {
                g_rebaseX = camWX; g_rebaseY = camWY; g_rebaseZ = camWZ;
                rebaseMoved = true;
            }
        }
        if (rebaseMoved) dev.structuresDirty = true;
    }

    // ---- the spheres: analytic primitives in their own GAS. They are not
    // part of the voxel plan, so they are updated before the early-out: a
    // sphere that is placed at runtime has to show up even when no voxel
    // changed (that is what the early-out would have skipped).
    const bool spheresChanged =
        buildSphereGas(dev, gpu, (double)p.originChunkX * 8.0 - g_rebaseX,
                       (double)p.originChunkY * 8.0 - g_rebaseY,
                       (double)p.originChunkZ * 8.0 - g_rebaseZ);
    if (spheresChanged) dev.structuresDirty = true;

    // Nothing changed since the last sync: the structures are still valid.
    if (!dev.structuresDirty && p.version == dev.appliedVersion) {
        g_stats.rebuiltCells = 0;
        g_stats.meshMs = g_stats.gasMs = g_stats.iasMs = g_stats.tlasMs = 0.0;
        g_stats.totalMs = 0.0;
        return true;
    }

    const auto t0 = Clock::now();
    Rt3Stats stats;

    // ---- the cells that the window covers
    // cellsChanged tracks whether the cell set or the cell geometry moved:
    // only then do the cluster IAS and the shader binding table have to be
    // rebuilt. A floating origin shift only changes the TLAS translations.
    bool cellsChanged = false;
    std::vector<uint64_t> wanted = p.keys;
    std::sort(wanted.begin(), wanted.end());
    // drop the cells that left the window. Erasing from the middle shifts
    // every later element, so rebuild cellIndex from scratch afterwards; the
    // old code kept the pre-erase indices and then wrote through an
    // out-of-range one during mesh/readiness updates.
    std::vector<size_t> leaving;
    for (size_t i = 0; i < dev.cells.size(); ++i) {
        const Cell& c = dev.cells[i];
        const uint64_t key = cellKey(c.cx, c.cy, c.cz);
        if (!std::binary_search(wanted.begin(), wanted.end(), key))
            leaving.push_back(i);
    }
    for (size_t k = leaving.size(); k-- > 0;) {
        const size_t i = leaving[k];
        Cell& c = dev.cells[i];
        rt3_mesh_release(c.mesh);
        if (c.storage) cudaFree((void*)c.storage);
        dev.cells[i] = Cell{};
        dev.cells.erase(dev.cells.begin() + (ptrdiff_t)i);
        dev.structuresDirty = true;
        cellsChanged = true;
    }
    dev.cellIndex.clear();
    for (size_t i = 0; i < dev.cells.size(); ++i)
        dev.cellIndex[cellKey(dev.cells[i].cx, dev.cells[i].cy, dev.cells[i].cz)] = (int)i;
    // add the cells that entered the window
    for (uint64_t key : p.keys) {
        if (dev.cellIndex.count(key)) continue;
        Cell c;
        c.cx = (int64_t)((key & 0x1FFFFF) - 0x80000);
        c.cy = (int64_t)(((key >> 21) & 0x1FFFFF) - 0x80000);
        c.cz = (int64_t)(((key >> 42) & 0x1FFFFF) - 0x80000);
        c.ox = c.cx * kCellBlocks; c.oy = c.cy * kCellBlocks; c.oz = c.cz * kCellBlocks;
        dev.cellIndex[key] = (int)dev.cells.size();
        dev.cells.push_back(c);
        dev.structuresDirty = true;
        cellsChanged = true;
    }

    // ---- the cells to rebuild. Every device applies every plan exactly
    // once, so a change is not repeated on every frame. The cells come from
    // the queue, so a cell that was marked by an earlier plan of the same
    // frame (an edit, followed by a window slide) is not lost.
    const uint64_t applied = dev.appliedVersion;
    if (p.version != applied) {
        dev.appliedVersion = p.version;
        if (p.fullRebuild) dev.pendingFull = true;
        for (const auto& e : g_plan.dirtyQueue)
            if (e.first > applied) dev.pendingDirty.push_back(e.second);
        std::sort(dev.pendingDirty.begin(), dev.pendingDirty.end());
        dev.pendingDirty.erase(std::unique(dev.pendingDirty.begin(), dev.pendingDirty.end()),
                               dev.pendingDirty.end());
        if (p.fullRebuild || !dev.pendingDirty.empty()) dev.structuresDirty = true;
    }
    std::vector<uint64_t> dirty;
    const bool fullBuild = dev.pendingFull;
    if (dev.pendingFull) {
        dirty = p.keys;
        for (auto& c : dev.cells) c.valid = false;
        dev.pendingFull = false;
    } else {
        dirty = dev.pendingDirty;
    }
    dev.pendingDirty.clear();
    for (uint64_t key : dirty) {
        auto it = dev.cellIndex.find(key);
        if (it != dev.cellIndex.end()) dev.cells[it->second].valid = false;
    }

    // ---- mesh and build the cells.
    // A window slide can make a whole slab of cells enter at once; meshing
    // and building every GAS in one frame stalled the game for seconds. The
    // initial (full) build runs to completion - the scene loader owns that
    // stall - but streaming builds stop after the per-frame budget and let
    // the still-invalid cells render through the far-LOD grid until their
    // turn comes (traceFar checks the readiness mask).
    const double buildBudgetMs = fullBuild ? 1e9 : 40.0;
    const auto tBuild = Clock::now();
    bool deferredCells = false;
    Rt3MeshWorld mw = {};
    mw.large = gpu.large;
    mw.cX = p.cX; mw.cY = p.cY; mw.cZ = p.cZ;
    mw.ringX = p.ringX; mw.ringY = p.ringY; mw.ringZ = p.ringZ;
    mw.mats = (Rt3DevicePtr)gpu.mats;

    std::vector<int> list;
    std::vector<float3> origins;
    for (size_t i = 0; i < dev.cells.size(); ++i) {
        Cell& c = dev.cells[i];
        if (c.valid) continue;
        if (!fullBuild && msSince(tBuild) > buildBudgetMs) {
            deferredCells = true; // stays invalid: rebuilt on a later frame
            continue;
        }
        list.clear();
        origins.clear();
        for (int k = 0; k < kCellChunks; ++k)
            for (int j = 0; j < kCellChunks; ++j)
                for (int ii = 0; ii < kCellChunks; ++ii) {
                    const int64_t ax = c.cx * kCellChunks + ii;
                    const int64_t ay = c.cy * kCellChunks + j;
                    const int64_t az = c.cz * kCellChunks + k;
                    const int64_t lx = ax - p.originChunkX;
                    const int64_t ly = ay - p.originChunkY;
                    const int64_t lz = az - p.originChunkZ;
                    if (lx < 0 || ly < 0 || lz < 0 || lx >= p.cX || ly >= p.cY || lz >= p.cZ)
                        continue;
                    const int wx = (int)lx, wy = (int)ly, wz = (int)lz;
                    const int slot = (int)(modPos(wz + p.ringZ, p.cZ) * p.cY +
                                           modPos(wy + p.ringY, p.cY)) * p.cX +
                                     modPos(wx + p.ringX, p.cX);
                    list.push_back(slot);
                    // the chunk's position inside the cell: the mesher adds
                    // it to the vertices so the 512 chunks do not overlap
                    origins.push_back(make_float3((float)(ii * 8), (float)(j * 8),
                                                   (float)(k * 8)));
                }
        c.chunkCount = (int)list.size();

        // mesh, growing the output if needed. The counters are reset: the
        // cell is re-meshed from scratch every time.
        c.mesh.vertCount = 0;
        c.mesh.idxCount = 0;
        bool ok = false;
        if (!c.mesh.chunkVertBase) {
            if (!rt3_mesh_reserve(c.mesh, 1024, 262144u, 393216u)) return false;
        }
        for (int attempt = 0; attempt < 8 && !ok; ++attempt) {
            unsigned needVerts = 0, needIdx = 0;
            ok = rt3_mesh_run(mw, list.data(), (unsigned)list.size(), c.mesh,
                              origins.data(), &needVerts, &needIdx);
            if (!ok) {
                // grow to exactly what the cell needs (with a little slack)
                const unsigned nv = std::max(needVerts + needVerts / 4u,
                                             c.mesh.vertCap ? c.mesh.vertCap * 2 : 262144u);
                const unsigned ni = std::max(needIdx + needIdx / 4u,
                                             c.mesh.idxCap ? c.mesh.idxCap * 2 : 393216u);
                if (!rt3_mesh_reserve(c.mesh, 1024, nv, ni)) return false;
            }
        }
        checkCuda("mesh run");
        if (!ok) {
            fprintf(stderr, "rt3: mesh of cell %lld,%lld,%lld failed\n",
                    (long long)c.cx, (long long)c.cy, (long long)c.cz);
            return false;
        }
        // Small-block (MAT_SUBDIV) geometry is appended on the CPU, using the
        // same reference mesher as the CUDA/OptiX paths. VOXELRT_RT3_NO_SUBDIV=1
        // disables the pass (bisecting aid, and the pre-fix behaviour).
        static const bool noSubdiv = std::getenv("VOXELRT_RT3_NO_SUBDIV") != nullptr;
        if (g_planWorld && !noSubdiv) {
            if (!appendSubdivGeometry(*g_planWorld, c, list.data(), origins.data(),
                                      (unsigned)list.size()))
                return false;
        }
        c.gas = buildCellGas(c);
        checkCuda("cell gas build");
        c.valid = true;
        cellsChanged = true;      // the geometry (and maybe the buffers) moved
        ++stats.rebuiltCells;
    }
    if (deferredCells) dev.structuresDirty = true; // keep building next frame
    stats.meshMs = msSince(t0);

    // ---- the readiness mask for traceFar's streaming fill (see WorldGPU)
    {
        const int dimX = p.cellMaxX - p.cellMinX + 1;
        const int dimY = p.cellMaxY - p.cellMinY + 1;
        const int dimZ = p.cellMaxZ - p.cellMinZ + 1;
        const size_t words = ((size_t)dimX * dimY * dimZ + 63) / 64;
        std::vector<uint64_t> mask(words, 0);
        bool allReady = true;
        for (const auto& c : dev.cells) {
            if (!c.valid) { allReady = false; continue; }
            size_t bit = ((size_t)(c.cz - p.cellMinZ) * dimY +
                          (size_t)(c.cy - p.cellMinY)) * dimX +
                         (size_t)(c.cx - p.cellMinX);
            mask[bit >> 6] |= 1ull << (bit & 63);
        }
        auto mod = [](int64_t v) { return (int)(((v % kCellChunks) + kCellChunks) % kCellChunks); };
        dev.readyModX = mod(p.originChunkX);
        dev.readyModY = mod(p.originChunkY);
        dev.readyModZ = mod(p.originChunkZ);
        dev.readyDimX = dimX; dev.readyDimY = dimY; dev.readyDimZ = dimZ;
        if (allReady) {
            if (dev.readyMask) { cudaFree((void*)dev.readyMask); dev.readyMask = 0; dev.readyCap = 0; }
        } else if (dev.readyMask || words <= (1u << 20)) {
            if (words > dev.readyCap) {
                if (dev.readyMask) cudaFree((void*)dev.readyMask);
                dev.readyMask = 0; dev.readyCap = 0;
                if (cudaMalloc((void**)&dev.readyMask, words * 8) == cudaSuccess)
                    dev.readyCap = words;
            }
            if (dev.readyMask)
                cudaMemcpy((void*)dev.readyMask, mask.data(), words * 8,
                           cudaMemcpyHostToDevice);
        }
    }

    // ---- the shader binding table slots of the cells
    int slot = 0;
    for (auto& c : dev.cells) c.slot = c.gas ? slot++ : -1;
    const unsigned hitCount = (unsigned)slot + 1u;   // the last record is for the spheres

    // ---- the clusters. Their instance transforms are relative to the
    // cluster origin, so a floating origin shift does not touch them.
    const auto t1 = Clock::now();
    if (cellsChanged) {
        for (auto& cl : dev.clusters)
            if (cl.storage) { cudaFree((void*)cl.storage); cl.storage = 0; }
        dev.clusters.clear();
        std::map<uint64_t, int> clusterOf;
        for (size_t i = 0; i < dev.cells.size(); ++i) {
            Cell& c = dev.cells[i];
            const int64_t clx = floorDiv(c.cx, kClusterCells);
            const int64_t cly = floorDiv(c.cy, kClusterCells);
            const int64_t clz = floorDiv(c.cz, kClusterCells);
            const uint64_t key = cellKey(clx, cly, clz);
            auto it = clusterOf.find(key);
            if (it == clusterOf.end()) {
                const int index = (int)dev.clusters.size();
                Cluster cl;
                cl.cx = clx; cl.cy = cly; cl.cz = clz;
                dev.clusters.push_back(cl);
                clusterOf[key] = index;
                c.cluster = index;
            } else {
                c.cluster = it->second;
            }
        }
        for (auto& cl : dev.clusters) cl.instances.clear();
        for (size_t i = 0; i < dev.cells.size(); ++i) {
            Cell& c = dev.cells[i];
            if (!c.gas || c.slot < 0) continue;
            OptixInstance inst = {};
            inst.traversableHandle = c.gas;
            inst.flags = OPTIX_INSTANCE_FLAG_NONE;
            inst.instanceId = (unsigned)i;
            inst.sbtOffset = (unsigned)c.slot;
            inst.visibilityMask = 0xFF;
            // The child instance of a multi-level IAS is positioned in its
            // PARENT's local space: OptiX composes these transforms, so a cell
            // has to be placed relative to its cluster origin - not at its
            // absolute world origin. Using the absolute origin double-counted
            // the translation and pushed the whole world twice as far from the
            // camera as soon as the window was anchored away from the origin
            // (= any real gameplay): every voxel ended up outside every ray,
            // while the sphere GAS (a separate TLAS instance) stayed visible.
            const Cluster& cl = dev.clusters[c.cluster];
            setTranslation(inst,
                           (double)c.ox - (double)cl.cx * (double)kClusterCells * (double)kCellBlocks,
                           (double)c.oy - (double)cl.cy * (double)kClusterCells * (double)kCellBlocks,
                           (double)c.oz - (double)cl.cz * (double)kClusterCells * (double)kCellBlocks);
            dev.clusters[c.cluster].instances.push_back(inst);
        }
        for (auto& cl : dev.clusters)
            cl.ias = buildIas(cl.instances, &cl.storage, &dev.tlasInstances, false);
        checkCuda("cluster ias build");
    }
    stats.iasMs = msSince(t1);

    // ---- the top level. Its instance transforms carry the floating origin,
    // so it has to be rebuilt when the clusters change AND when the origin
    // moves.
    const auto t2 = Clock::now();
    dev.tlasHost.clear();
    {
        for (size_t ci = 0; ci < dev.clusters.size(); ++ci) {
            const Cluster& cl = dev.clusters[ci];
            if (!cl.ias) continue;
            OptixInstance inst = {};
            inst.traversableHandle = cl.ias;
            inst.flags = OPTIX_INSTANCE_FLAG_NONE;
            inst.instanceId = (unsigned)ci;
            inst.sbtOffset = 0;             // the cell offsets live in the cluster level
            inst.visibilityMask = 0xFF;
            setTranslation(inst, (double)cl.cx * kClusterCells * kCellBlocks - g_rebaseX,
                           (double)cl.cy * kClusterCells * kCellBlocks - g_rebaseY,
                           (double)cl.cz * kClusterCells * kCellBlocks - g_rebaseZ);
            dev.tlasHost.push_back(inst);
        }
    }
    if (dev.sphereGas) {
        OptixInstance inst = {};
        inst.traversableHandle = dev.sphereGas;
        inst.flags = OPTIX_INSTANCE_FLAG_NONE;
        inst.instanceId = 0u;
        inst.sbtOffset = hitCount - 1u;     // the sphere record is the last one
        inst.visibilityMask = 0xFF;
        setTranslation(inst, 0, 0, 0);
        dev.tlasHost.push_back(inst);
    }
    if (cellsChanged || rebaseMoved || spheresChanged) {
        dev.tlas = buildIas(dev.tlasHost, &dev.tlasStorage, &dev.tlasInstances, false);
        checkCuda("tlas build");
    }
    stats.tlasMs = msSince(t2);

    // ---- the shader binding table
    if (cellsChanged || p.fullRebuild) {
        dev.hitRecords.assign(hitCount * sizeof(VoxelSbtRecord), 0);
        VoxelSbtRecord* records = (VoxelSbtRecord*)dev.hitRecords.data();
        for (size_t i = 0; i < dev.cells.size(); ++i) {
            Cell& c = dev.cells[i];
            if (c.slot < 0) continue;
            VoxelSbtRecord& rec = records[c.slot];
            memset(&rec, 0, sizeof(rec));
            optixSbtRecordPackHeader(g.hit, &rec);
            rec.data = { (const float3*)c.mesh.verts, (const float2*)c.mesh.uvs,
                         (const uint32_t*)c.mesh.idx, (const uint8_t*)c.mesh.mat,
                         (const uint32_t*)c.mesh.nrm };
        }
        VoxelSbtRecord& sphereRec = records[hitCount - 1];
        memset(&sphereRec, 0, sizeof(sphereRec));
        optixSbtRecordPackHeader(g.hitSphere, &sphereRec);

        if (!dev.dRaygen) {
            VoxelSbtRecord rg = {}, ms = {};
            optixSbtRecordPackHeader(g.raygen, &rg);
            optixSbtRecordPackHeader(g.miss, &ms);
            CUDA_CHECK(cudaMalloc((void**)&dev.dRaygen, sizeof(rg)));
            CUDA_CHECK(cudaMalloc((void**)&dev.dMiss, sizeof(ms)));
            CUDA_CHECK(cudaMemcpy((void*)dev.dRaygen, &rg, sizeof(rg), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy((void*)dev.dMiss, &ms, sizeof(ms), cudaMemcpyHostToDevice));
        }
        // The number of hit records follows the number of cells that carry
        // geometry, so it grows and shrinks whenever a cell enters or leaves
        // the window (a window slide, a scene change). The buffer therefore
        // has to grow with it - it used to be allocated exactly once, and the
        // copy below then failed with CUDA_ERROR_INVALID_VALUE as soon as
        // the record count grew (that killed the game on the first frame
        // after switching to the RT3 backend).
        if (!dev.dHit || dev.hitRecords.size() > dev.dHitCap) {
            if (dev.dHit) cudaFree((void*)dev.dHit);
            dev.dHit = 0;
            dev.dHitCap = 0;
            CUDA_CHECK(cudaMalloc((void**)&dev.dHit, dev.hitRecords.size()));
            dev.dHitCap = dev.hitRecords.size();
        }
        CUDA_CHECK(cudaMemcpy((void*)dev.dHit, dev.hitRecords.data(),
                              dev.hitRecords.size(), cudaMemcpyHostToDevice));
        dev.sbt = {};
        dev.sbt.raygenRecord = dev.dRaygen;
        dev.sbt.missRecordBase = dev.dMiss;
        dev.sbt.missRecordStrideInBytes = sizeof(VoxelSbtRecord);
        dev.sbt.missRecordCount = 1;
        dev.sbt.hitgroupRecordBase = dev.dHit;
        dev.sbt.hitgroupRecordStrideInBytes = sizeof(VoxelSbtRecord);
        dev.sbt.hitgroupRecordCount = hitCount;
    }

    stats.cells = 0;
    stats.clusters = 0;
    stats.triangles = 0;
    stats.vertices = 0;
    for (const auto& c : dev.cells) {
        if (!c.gas) continue;
        ++stats.cells;
        stats.triangles += (int)(c.mesh.idxCount / 3);
        stats.vertices += (int)c.mesh.vertCount;
    }
    for (const auto& cl : dev.clusters) if (cl.ias) ++stats.clusters;
    stats.totalMs = msSince(t0);
    g_stats = stats;
    // Keep the sync alive while the streaming build still has invalid cells:
    // clearing the flag unconditionally let the early-out swallow the next
    // frame, so a cell deferred by the budget was never retried and kept
    // rendering through the far grid until some unrelated change re-dirtied
    // the plan.
    dev.structuresDirty = deferredCells;
    return true;
}

bool rt3_launch(const CamParams& cam, const WorldGPU& world, float3* accum,
                float3* accumVar, float3* albedo, float3* normal, float* depth,
                cudaStream_t stream) {
    if (!g.ok || !g.pipeline) return false;
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if ((int)g_devices.size() <= device) return false;
    Device& dev = g_devices[device];
    // An all-air scene has no TLAS. The raygen still has to run so the sky
    // and far-LOD terrain are drawn; traceScene skips optixTrace when the
    // handle is zero.

    // the camera moves from window local to world coordinates, and from
    // there relative to the floating origin
    CamParams c = cam;
    const float3 rebaseShift = f3(cam.originX - (float)g_rebaseX,
                                  cam.originY - (float)g_rebaseY,
                                  cam.originZ - (float)g_rebaseZ);
    c.pos = cam.pos + rebaseShift;
    // Motion-blur history pose lives in the same window-local frame; shift it
    // into the RT3 rebase frame along with the current camera.
    c.prevPos = cam.prevPos + rebaseShift;
    // The cloud noise is sampled in ABSOLUTE world coordinates: the shader
    // adds cam.origin to the ray position, so cam.origin has to be the
    // offset that turns the (rebase relative) ray position back into the
    // absolute one - that is the rebase point itself. (Using the window
    // origin would shift the clouds by the rebase distance.)
    c.originX = (float)g_rebaseX;
    c.originY = (float)g_rebaseY;
    c.originZ = (float)g_rebaseZ;
    // the wave phase must be reduced against the SAME frame the RT3 traces in,
    // which is the floating origin rather than the window corner
    setWaterParams(c, (double)cam.dayTime, g_rebaseX, g_rebaseZ);

    RtParams p{};
    p.cam = c;
    p.world = world;
    // The RT3 traces in world space (absolute minus the floating origin), so
    // tell the shader where the fine window sits in that space; the far-LOD
    // skip uses it.
    p.world.windowOrigin = f3((float)cam.originX - (float)g_rebaseX,
                              (float)cam.originY - (float)g_rebaseY,
                              (float)cam.originZ - (float)g_rebaseZ);
    // The coarse far-LOD grid is uploaded in WINDOW-LOCAL coordinates (the
    // frame the DDA and OptiX paths trace in), but the RT3 backend traces in
    // world space. Without the shift the whole coarse terrain was offset by
    // the window origin - 128 blocks with the default 32 chunk window - so
    // the distant terrain floated far above the ground and the underground
    // part of the coarse columns showed up in the sky.
    // ... and every LOD band rides along with the same shift
    for(int i=0;i<3;++i)
        p.world.farBands[i].origin = p.world.farBands[i].origin + p.world.windowOrigin;
    p.accum = accum; p.albedo = albedo; p.normal = normal; p.depth = depth;
    p.handle = (uint64_t)dev.tlas;
    p.spheres = (const SphereObj*)dev.sphereData;
    p.numSpheres = dev.sphereCount;
    p.world.spheres = p.spheres;
    p.world.numSpheres = (int)dev.sphereCount;
    // atmospheric/volumetric entities are window-local in the mirror; RT3
    // traces in the window-origin-shifted rebase frame
    p.world.volOffset = p.world.windowOrigin;
    // streaming readiness: while cells are still building, traceFar fills
    // the unbuilt part of the fine window with far-LOD proxies
    p.world.cellReady = (const uint64_t*)dev.readyMask;
    p.world.cellReadyMod[0] = dev.readyModX;
    p.world.cellReadyMod[1] = dev.readyModY;
    p.world.cellReadyMod[2] = dev.readyModZ;
    p.world.cellReadyDim[0] = dev.readyDimX;
    p.world.cellReadyDim[1] = dev.readyDimY;
    p.world.cellReadyDim[2] = dev.readyDimZ;
    p.world.cellReadySpan = kCellChunks;
    CUDA_CHECK(cudaMemcpyAsync((void*)g.dParams, &p, sizeof(p), cudaMemcpyHostToDevice, stream));
    OPTIX_CHECK(optixLaunch(g.pipeline, stream, g.dParams, sizeof(p), &dev.sbt,
                             (unsigned)cam.width, (unsigned)cam.tileH, 1));
    return true;
}

void rt3_shutdown() {
    for (auto& dev : g_devices) {
        for (auto& c : dev.cells) {
            rt3_mesh_release(c.mesh);
            if (c.storage) cudaFree((void*)c.storage);
        }
        for (auto& cl : dev.clusters) if (cl.storage) cudaFree((void*)cl.storage);
        if (dev.tlasStorage) cudaFree((void*)dev.tlasStorage);
        if (dev.tlasInstances) cudaFree((void*)dev.tlasInstances);
        if (dev.sphereStorage) cudaFree((void*)dev.sphereStorage);
        if (dev.sphereData) cudaFree((void*)dev.sphereData);
        if (dev.sphereAabb) cudaFree((void*)dev.sphereAabb);
        if (dev.readyMask) cudaFree((void*)dev.readyMask);
        dev.readyMask = 0; dev.readyCap = 0;
        if (dev.dRaygen) cudaFree((void*)dev.dRaygen);
        if (dev.dMiss) cudaFree((void*)dev.dMiss);
        if (dev.dHit) cudaFree((void*)dev.dHit);
    }
    g_devices.clear();
    if (g.dParams) cudaFree((void*)g.dParams);
    if (g.dTemp) cudaFree((void*)g.dTemp);
    if (g.pipeline) optixPipelineDestroy(g.pipeline);
    if (g.hitSphere) optixProgramGroupDestroy(g.hitSphere);
    if (g.hit) optixProgramGroupDestroy(g.hit);
    if (g.miss) optixProgramGroupDestroy(g.miss);
    if (g.raygen) optixProgramGroupDestroy(g.raygen);
    if (g.module) optixModuleDestroy(g.module);
    if (g.ctx) optixDeviceContextDestroy(g.ctx);
    g = Runtime{};
    g_plan = Plan{};
    g_rebaseSet = false;
    g_stats = Rt3Stats{};
}

const Rt3Stats& rt3_stats() { return g_stats; }

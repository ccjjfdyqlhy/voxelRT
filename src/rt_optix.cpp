// rt_optix.cpp - host implementation of the hardware ray tracing backend.
//
// Voxel geometry is meshed into per-chunk triangle BLAS (see mesh.cpp) with
// vertices stored CHUNK-LOCAL, so the SAME acceleration structure survives a
// window re-center: only the TLAS instance transform (chunk position relative
// to the window origin) changes. Edits rebuild just the edited chunk's BLAS.
// Spheres keep their analytic intersection inside a custom AABB GAS.
//
// The renderer's public API (rt_init / rt_render / rt_pixels / rt_depth)
// delegates here while the OptiX backend is active.

#include "renderer.h"
#include "mesh.h"
#include <optix_stack_size.h>
#include <algorithm>
#include "world.h"
#include "textures.h"

#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#include <cuda_runtime.h>

#include "platform.h"   // platExecutableDir: the PTX sits next to the exe

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>

namespace {

// ------------------------------------------------------------------ checks
#define OPTIX_CHECK(x)                                                        \
    do { OptixResult r = (x);                                                 \
         if (r != OPTIX_SUCCESS) {                                            \
             fprintf(stderr, "OptiX error %d (%s) at %s:%d\n", (int)r,        \
                     optixGetErrorString(r), __FILE__, __LINE__);             \
             return false; } } while (0)
#define CUDA_CHECK(x)                                                         \
    do { cudaError_t e = (x);                                                 \
         if (e != cudaSuccess) {                                              \
             fprintf(stderr, "CUDA error %s at %s:%d\n",                      \
                     cudaGetErrorString(e), __FILE__, __LINE__);              \
             return false; } } while (0)

// ------------------------------------------------------------------ state
bool                g_ok = false;
cudaEvent_t         g_buildReady = nullptr; // default-stream AS/SBT/TLAS completion for render streams
OptixDeviceContext  g_ctx = nullptr;
OptixModule         g_module = nullptr;
OptixPipeline       g_pipeline = nullptr;
OptixPipelineCompileOptions g_pc{};
OptixProgramGroup   g_raygen = nullptr, g_miss = nullptr;
OptixProgramGroup   g_hitVoxel = nullptr, g_hitSphere = nullptr;

// frame buffers (full window, single device for now)
int        g_w = 0, g_h = 0;
uchar4*    d_out = nullptr;
float*     d_depth = nullptr;
uchar4*    g_hostfb = nullptr;   // pinned host copy (rt_optix_pixels)
float*     g_hostDepth = nullptr; // pinned host copy (rt_optix_depth)
CUdeviceptr d_params = 0;        // device buffer for optixLaunch pipelineParams

// ------------------------------------------------------------------ world
int  g_cX = 0, g_cY = 0, g_cZ = 0, g_nchunks = 0;

// SBT record data, layout MUST match the device-side VoxelHitRecord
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

struct ChunkAS {
    OptixTraversableHandle gas = {};
    CUdeviceptr storage = 0;
    CUdeviceptr dataStorage = 0; // packed mesh arrays, uploaded/freed as one allocation
    CUdeviceptr verts = 0, uv = 0, idx = 0, mat = 0, normal = 0;
    unsigned triCount = 0, vertCount = 0;
    bool valid = false;
    int lod = -1;
};
std::vector<ChunkAS> g_chunks;          // by window chunk index
std::vector<VoxelSbtRecord> g_hitRecords;

// spheres (window-local, one custom AABB primitive each)
CUdeviceptr g_sphereData = 0;           // SphereObj[]
CUdeviceptr g_sphereAabb = 0;           // 6 floats per sphere
unsigned    g_sphereCount = 0;
OptixTraversableHandle g_sphereGas = {};
CUdeviceptr g_sphereStorage = 0;

// TLAS
OptixTraversableHandle g_tlas = {};
CUdeviceptr g_tlasStorage = 0;
size_t g_tlasCap = 0, g_instancesCap = 0;
size_t g_sbtCapacity = 0;
CUdeviceptr g_dInstances = 0;
unsigned    g_nInstances = 0;

// SBT
OptixShaderBindingTable g_sbt{};
CUdeviceptr g_dRaygen = 0, g_dMiss = 0, g_dHitgroup = 0;
unsigned    g_hitRecordCount = 0;

// AS build scratch
CUdeviceptr g_dTemp = 0;
size_t      g_tempCap = 0;
cudaStream_t g_meshCopyStream = nullptr;
struct MeshStagingSlot { void* host=nullptr; size_t capacity=0; cudaEvent_t done=nullptr; };
MeshStagingSlot g_meshStaging[2];
unsigned g_meshStagingIndex = 0;
CUdeviceptr g_compactSizeTable = 0;
size_t g_compactSizeTableCap = 0;
struct PendingCompaction { ChunkAS* chunk; CUdeviceptr original; size_t originalBytes; size_t sizeIndex; };
std::vector<PendingCompaction> g_pendingCompactions;

bool ensureMeshStaging(MeshStagingSlot& slot, size_t bytes) {
    if (!slot.done) CUDA_CHECK(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming));
    if (bytes <= slot.capacity && slot.host) return true;
    if (slot.host) {
        CUDA_CHECK(cudaEventSynchronize(slot.done));
        CUDA_CHECK(cudaFreeHost(slot.host));
        slot.host=nullptr; slot.capacity=0;
    }
    CUDA_CHECK(cudaHostAlloc(&slot.host, bytes, cudaHostAllocDefault));
    slot.capacity=bytes;
    return true;
}

struct OptixSyncStats {
    double meshMs=0, uploadMs=0, allocMs=0, packMs=0, copyMs=0, blasHostMs=0, sbtMs=0, tlasMs=0;
    unsigned rebuilt=0, emptySkipped=0, blas=0, compacted=0;
    unsigned long long uploadedBytes=0, triangles=0;
};
OptixSyncStats g_syncStats;
bool g_statsEnabled() { static const bool enabled = std::getenv("VOXELRT_OPTIX_STATS") != nullptr; return enabled; }
double elapsedMs(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
}

// ------------------------------------------------------------------ helpers
std::string findPtx() {
    std::vector<std::string> dirs;
    if (const char* env = std::getenv("VOXELRT_PTX_DIR")) {
        if (*env) dirs.push_back(env);
    }
    const std::string exeDir = platExecutableDir();
    if (!exeDir.empty() && exeDir != ".") {
        dirs.push_back(exeDir);          // build/ (next to exe)
        dirs.push_back(exeDir + "/..");  // project root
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
    if (bytes <= g_tempCap && g_dTemp) return true;
    if (g_dTemp) { cudaFree((void*)g_dTemp); g_dTemp = 0; g_tempCap = 0; }
    CUDA_CHECK(cudaMalloc((void**)&g_dTemp, bytes));
    g_tempCap = bytes;
    return true;
}

void releaseChunkAS(ChunkAS& c) {
    if (c.dataStorage) cudaFree((void*)c.dataStorage);
    if (c.storage) cudaFree((void*)c.storage); // accel struct memory
    c = ChunkAS{};
}

bool finalizeCompactions();

bool buildChunkAS(const ChunkMesh& mesh, ChunkAS& out) {
    releaseChunkAS(out);
    if (mesh.idx.empty()) { out.valid = false; return true; } // empty chunk
    const unsigned nv = (unsigned)mesh.verts.size();
    const unsigned nt = (unsigned)mesh.idx.size() / 3;
    // Keep each array aligned, but place all mesh payloads in one allocation.
    // This replaces five cudaMallocs/five synchronous copies per chunk with
    // one of each; SBT still receives the same typed device pointers.
    const size_t vertsBytes = (size_t)nv * sizeof(float3);
    const size_t uvBytes = (size_t)nv * sizeof(float2);
    const size_t idxBytes = (size_t)nt * 3 * sizeof(uint32_t);
    const size_t matBytes = (size_t)nt;
    const size_t normalBytes = (size_t)nt * sizeof(uint32_t);
    auto alignUp = [](size_t n) { return (n + 15u) & ~size_t(15u); };
    const size_t vertsOffset = 0;
    const size_t uvOffset = alignUp(vertsOffset + vertsBytes);
    const size_t idxOffset = alignUp(uvOffset + uvBytes);
    const size_t matOffset = alignUp(idxOffset + idxBytes);
    const size_t normalOffset = alignUp(matOffset + matBytes);
    const size_t totalBytes = normalOffset + normalBytes;
    auto uploadStart = std::chrono::steady_clock::now();
    auto allocStart = uploadStart;
    CUDA_CHECK(cudaMalloc((void**)&out.dataStorage, totalBytes));
    const double allocMs = elapsedMs(allocStart);
    out.verts = out.dataStorage + vertsOffset;
    out.uv = out.dataStorage + uvOffset;
    out.idx = out.dataStorage + idxOffset;
    out.mat = out.dataStorage + matOffset;
    out.normal = out.dataStorage + normalOffset;
    MeshStagingSlot& staging = g_meshStaging[g_meshStagingIndex++ & 1u];
    ensureMeshStaging(staging, totalBytes);
    // A slot is recycled every second chunk; wait only for that slot's prior
    // DMA, allowing the other pinned buffer and CPU mesh generation to run on.
    CUDA_CHECK(cudaEventSynchronize(staging.done));
    auto* stagingBytes=static_cast<unsigned char*>(staging.host);
    auto packStart = std::chrono::steady_clock::now();
    memcpy(stagingBytes + vertsOffset, mesh.verts.data(), vertsBytes);
    memcpy(stagingBytes + uvOffset, mesh.uv.data(), uvBytes);
    memcpy(stagingBytes + idxOffset, mesh.idx.data(), idxBytes);
    memcpy(stagingBytes + matOffset, mesh.mat.data(), matBytes);
    memcpy(stagingBytes + normalOffset, mesh.normal.data(), normalBytes);
    const double packMs = elapsedMs(packStart);
    auto copyStart = std::chrono::steady_clock::now();
    if (!g_meshCopyStream) CUDA_CHECK(cudaStreamCreateWithFlags(&g_meshCopyStream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMemcpyAsync((void*)out.dataStorage, stagingBytes, totalBytes,
                               cudaMemcpyHostToDevice, g_meshCopyStream));
    CUDA_CHECK(cudaEventRecord(staging.done, g_meshCopyStream));
    CUDA_CHECK(cudaStreamWaitEvent(0, staging.done, 0));
    if (g_statsEnabled()) {
        g_syncStats.uploadMs += elapsedMs(uploadStart);
        g_syncStats.allocMs += allocMs; g_syncStats.packMs += packMs;
        g_syncStats.copyMs += elapsedMs(copyStart); g_syncStats.uploadedBytes += totalBytes;
    }
    out.vertCount = nv;
    out.triCount = nt;

    auto blasStart = std::chrono::steady_clock::now();
    OptixBuildInput bi = {};
    bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    bi.triangleArray.vertexStrideInBytes = sizeof(float3);
    bi.triangleArray.numVertices = nv;
    bi.triangleArray.vertexBuffers = &out.verts;
    unsigned int geomFlags[1] = { OPTIX_GEOMETRY_FLAG_NONE };
    bi.triangleArray.flags = geomFlags;
    bi.triangleArray.numSbtRecords = 1;          // one record per chunk
    bi.triangleArray.sbtIndexOffsetBuffer = 0;
    bi.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    bi.triangleArray.indexStrideInBytes = 3 * sizeof(uint32_t);
    bi.triangleArray.numIndexTriplets = nt;
    bi.triangleArray.indexBuffer = out.idx;

    OptixAccelBuildOptions ao = {};
    ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes = {};
    OPTIX_CHECK(optixAccelComputeMemoryUsage(g_ctx, &ao, &bi, 1, &sizes));
    if (!allocTemp(sizes.tempSizeInBytes)) return false;
    CUdeviceptr dAcc = 0;
    CUDA_CHECK(cudaMalloc((void**)&dAcc, sizes.outputSizeInBytes));
    OptixAccelEmitDesc emitted{};
    const bool compact=nt>=256;
    if(compact){
        const size_t index=g_pendingCompactions.size();
        emitted.type=OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
        emitted.result=g_compactSizeTable + index*sizeof(uint64_t);
        g_pendingCompactions.push_back({&out,dAcc,sizes.outputSizeInBytes,index});
    }
    OPTIX_CHECK(optixAccelBuild(g_ctx,0,&ao,&bi,1,g_dTemp,sizes.tempSizeInBytes,dAcc,sizes.outputSizeInBytes,&out.gas,compact?&emitted:nullptr,compact?1:0));
    out.storage=dAcc;
    // Bound the temporary peak: defer compact-size readbacks in small batches,
    // then reclaim uncompacted GAS buffers before building more chunks.
    if (g_pendingCompactions.size() >= 64 && !finalizeCompactions()) return false;
    out.valid = true;
    if (g_statsEnabled()) {
        g_syncStats.blasHostMs += elapsedMs(blasStart);
        ++g_syncStats.blas; g_syncStats.triangles += nt;
    }
    return true;
}

// spheres: one custom AABB primitive each; analytic intersection on device
bool buildSphereAS(const World& w) {
    const auto& ws = w.winSpheres;
    const unsigned n = (unsigned)ws.size();
    if (n > MAX_SPHERES) {
        fprintf(stderr, "rt_optix: too many spheres (%u)\n", n);
        return false;
    }
    if (g_sphereData) { cudaFree((void*)g_sphereData); g_sphereData = 0; }
    if (g_sphereAabb) { cudaFree((void*)g_sphereAabb); g_sphereAabb = 0; }
    if(g_sphereStorage){cudaFree((void*)g_sphereStorage);g_sphereStorage=0;g_sphereGas={};}
    g_sphereCount = n;
    if (n == 0) return true;

    CUDA_CHECK(cudaMalloc((void**)&g_sphereData, (size_t)n * sizeof(SphereObj)));
    CUDA_CHECK(cudaMemcpy((void*)g_sphereData, ws.data(),
                          (size_t)n * sizeof(SphereObj), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc((void**)&g_sphereAabb, (size_t)n * 6 * sizeof(float)));
    std::vector<float> aabb((size_t)n * 6);
    for (unsigned i = 0; i < n; ++i) {
        const SphereObj& s = ws[i];
        aabb[i * 6 + 0] = s.x - s.r; aabb[i * 6 + 1] = s.y - s.r;
        aabb[i * 6 + 2] = s.z - s.r; aabb[i * 6 + 3] = s.x + s.r;
        aabb[i * 6 + 4] = s.y + s.r; aabb[i * 6 + 5] = s.z + s.r;
    }
    CUDA_CHECK(cudaMemcpy((void*)g_sphereAabb, aabb.data(),
                          (size_t)n * 6 * sizeof(float), cudaMemcpyHostToDevice));

    OptixBuildInput bi = {};
    bi.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    bi.customPrimitiveArray.aabbBuffers = &g_sphereAabb;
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
    OPTIX_CHECK(optixAccelComputeMemoryUsage(g_ctx, &ao, &bi, 1, &sizes));
    if (!allocTemp(sizes.tempSizeInBytes)) return false;
    CUdeviceptr dAcc = 0;
    CUDA_CHECK(cudaMalloc((void**)&dAcc, sizes.outputSizeInBytes));
    OPTIX_CHECK(optixAccelBuild(g_ctx, 0, &ao, &bi, 1, g_dTemp,
                                sizes.tempSizeInBytes, dAcc,
                                sizes.outputSizeInBytes, &g_sphereGas, nullptr, 0));
    g_sphereStorage=dAcc;
    return true;
}

// TLAS: one instance per chunk with geometry + one for the sphere GAS.
// Instance transforms are chunk-local -> window-local (block coordinates);
// window re-centers only rewrite these transforms, the BLAS are reused.
bool buildTlas(const World& w) {
    unsigned previousCount=g_nInstances;
    std::vector<OptixInstance> insts;
    insts.reserve(g_nchunks + 1);
    for (int i = 0; i < g_nchunks; ++i) {
        const ChunkAS& c = g_chunks[i];
        if (!c.valid) continue;
        OptixInstance inst = {};
        inst.traversableHandle = c.gas;
        inst.flags = OPTIX_INSTANCE_FLAG_NONE;
        inst.instanceId = (unsigned)i;
        inst.sbtOffset = (unsigned)i;   // index into the hitgroup records
        inst.visibilityMask = 0xFF;
        int wx,wy,wz;w.windowChunkCoords(i,wx,wy,wz);
        const float tx = (float)(wx * CHUNK), ty = (float)(wy * CHUNK),
                    tz = (float)(wz * CHUNK);
        const float m[12] = { 1,0,0,tx, 0,1,0,ty, 0,0,1,tz };
        memcpy(inst.transform, m, sizeof(m));
        insts.push_back(inst);
    }
    if (g_sphereCount > 0) {
        OptixInstance inst = {};
        inst.traversableHandle = g_sphereGas;
        inst.flags = OPTIX_INSTANCE_FLAG_NONE;
        inst.instanceId = (unsigned)g_nchunks;
        inst.sbtOffset = (unsigned)g_nchunks; // sphere record is the last one
        inst.visibilityMask = 0xFF;
        const float m[12] = { 1,0,0,0, 0,1,0,0, 0,0,1,0 };
        memcpy(inst.transform, m, sizeof(m));
        insts.push_back(inst);
    }
    g_nInstances = (unsigned)insts.size();
    if(g_nInstances==0){g_tlas={};return true;} // nothing to trace (all air)

    size_t instanceBytes=(size_t)g_nInstances*sizeof(OptixInstance);
    if(instanceBytes>g_instancesCap){cudaFree((void*)g_dInstances);g_dInstances=0;
        CUDA_CHECK(cudaMalloc((void**)&g_dInstances,instanceBytes));g_instancesCap=instanceBytes;}
    CUDA_CHECK(cudaMemcpy((void*)g_dInstances, insts.data(),
                          (size_t)g_nInstances * sizeof(OptixInstance),
                          cudaMemcpyHostToDevice));

    OptixBuildInput bi = {};
    bi.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    bi.instanceArray.instances = g_dInstances;
    bi.instanceArray.numInstances = g_nInstances;
    OptixAccelBuildOptions ao = {};
    ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes = {};
    OPTIX_CHECK(optixAccelComputeMemoryUsage(g_ctx, &ao, &bi, 1, &sizes));
    if (!allocTemp(sizes.tempSizeInBytes)) return false;
    bool update=g_tlas && previousCount==g_nInstances && sizes.outputSizeInBytes<=g_tlasCap;
    if(sizes.outputSizeInBytes>g_tlasCap){cudaFree((void*)g_tlasStorage);g_tlasStorage=0;
        CUDA_CHECK(cudaMalloc((void**)&g_tlasStorage,sizes.outputSizeInBytes));g_tlasCap=sizes.outputSizeInBytes;}
    ao.operation=update?OPTIX_BUILD_OPERATION_UPDATE:OPTIX_BUILD_OPERATION_BUILD;
    size_t scratch=update?sizes.tempUpdateSizeInBytes:sizes.tempSizeInBytes;
    if(!allocTemp(scratch))return false;
    OPTIX_CHECK(optixAccelBuild(g_ctx, 0, &ao, &bi, 1, g_dTemp,
                                scratch, g_tlasStorage,
                                sizes.outputSizeInBytes, &g_tlas, nullptr, 0));
    return true;
}

// host SBT records -> GPU. All hitgroup records share one stride.
bool uploadSbt(const std::vector<int>* changed=nullptr) {
    VoxelSbtRecord rg={},ms={};
    if(!g_dRaygen) {
        OPTIX_CHECK(optixSbtRecordPackHeader(g_raygen,&rg));
        OPTIX_CHECK(optixSbtRecordPackHeader(g_miss,&ms));
        CUDA_CHECK(cudaMalloc((void**)&g_dRaygen,sizeof(rg)));
        CUDA_CHECK(cudaMalloc((void**)&g_dMiss,sizeof(ms)));
        CUDA_CHECK(cudaMemcpy((void*)g_dRaygen,&rg,sizeof(rg),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy((void*)g_dMiss,&ms,sizeof(ms),cudaMemcpyHostToDevice));
    }
    unsigned hc=(unsigned)g_chunks.size()+1;
    bool full=!changed || g_hitRecords.size()!=hc || (size_t)hc*sizeof(VoxelSbtRecord)>g_sbtCapacity;
    if(g_hitRecords.size()!=hc)g_hitRecords.assign(hc,VoxelSbtRecord{});
    auto fill=[&](int i) {
        auto& rec=g_hitRecords[i];const auto& c=g_chunks[i];rec={};
        optixSbtRecordPackHeader(g_hitVoxel,&rec);
        rec.data={(const float3*)c.verts,(const float2*)c.uv,(const uint32_t*)c.idx,(const uint8_t*)c.mat,(const uint32_t*)c.normal};
    };
    if(full)for(int i=0;i<g_nchunks;++i)fill(i);else for(int i:*changed)fill(i);
    OPTIX_CHECK(optixSbtRecordPackHeader(g_hitSphere,&g_hitRecords.back()));
    size_t bytes=(size_t)hc*sizeof(VoxelSbtRecord);
    if(bytes>g_sbtCapacity){cudaFree((void*)g_dHitgroup);g_dHitgroup=0;CUDA_CHECK(cudaMalloc((void**)&g_dHitgroup,bytes));g_sbtCapacity=bytes;}
    if(full)CUDA_CHECK(cudaMemcpy((void*)g_dHitgroup,g_hitRecords.data(),bytes,cudaMemcpyHostToDevice));
    else {
        for(size_t j=0;j<changed->size();) {
            int first=(*changed)[j],last=first;while(++j<changed->size()&&(*changed)[j]==last+1)last=(*changed)[j];
            CUDA_CHECK(cudaMemcpy((void*)(g_dHitgroup+(size_t)first*sizeof(VoxelSbtRecord)),g_hitRecords.data()+first,(size_t)(last-first+1)*sizeof(VoxelSbtRecord),cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemcpy((void*)(g_dHitgroup+(size_t)g_nchunks*sizeof(VoxelSbtRecord)),&g_hitRecords.back(),sizeof(VoxelSbtRecord),cudaMemcpyHostToDevice));
    }
    g_hitRecordCount=hc;g_sbt={};g_sbt.raygenRecord=g_dRaygen;g_sbt.missRecordBase=g_dMiss;
    g_sbt.missRecordStrideInBytes=sizeof(VoxelSbtRecord);g_sbt.missRecordCount=1;
    g_sbt.hitgroupRecordBase=g_dHitgroup;g_sbt.hitgroupRecordStrideInBytes=sizeof(VoxelSbtRecord);g_sbt.hitgroupRecordCount=hc;
    return true;
}

// one chunk: re-mesh + rebuild its BLAS (and its SBT record is refreshed by
// uploadSbt on the next sync)
bool rebuildChunk(const World& w, int wci) {
    // ChunkMeta is rebuilt from the exact window mirror before this backend
    // sync. An empty chunk cannot produce triangles at any LOD, so avoid
    // constructing/scanning a temporary ChunkMesh for the overwhelmingly
    // common empty slots in a large window. Still release old geometry and
    // stamp the LOD: empty -> non-empty edits will be queued as forced rebuilds.
    if (!w.winMeta[wci].nonempty) {
        releaseChunkAS(g_chunks[wci]);
        g_chunks[wci].lod = w.chunkLODLevel(wci);
        if (g_statsEnabled()) { ++g_syncStats.rebuilt; ++g_syncStats.emptySkipped; }
        return true;
    }
    // Reuse the host vector capacities across chunks. The old local mesh
    // destroyed five vectors after every BLAS, forcing allocator churn across
    // tens of thousands of terrain chunks; buildChunkAS has finished packing
    // before this scratch mesh is reused for the next chunk.
    thread_local ChunkMesh scratchMesh;
    auto meshStart = std::chrono::steady_clock::now();
    meshBuildChunk(w, wci, scratchMesh);
    if (g_statsEnabled()) { g_syncStats.meshMs += elapsedMs(meshStart); ++g_syncStats.rebuilt; }
    if (!buildChunkAS(scratchMesh, g_chunks[wci])) return false;
    g_chunks[wci].lod=w.chunkLODLevel(wci);
    return true;
}

bool finalizeCompactions() {
    if (g_pendingCompactions.empty()) return true;
    std::vector<uint64_t> sizes(g_pendingCompactions.size());
    CUDA_CHECK(cudaMemcpy(sizes.data(), (const void*)g_compactSizeTable,
                          sizes.size()*sizeof(uint64_t), cudaMemcpyDeviceToHost));
    std::vector<CUdeviceptr> originalsToFree;
    for (size_t i=0;i<g_pendingCompactions.size();++i) {
        const auto& pending=g_pendingCompactions[i];
        const uint64_t bytes=sizes[i];
        if (bytes && bytes < pending.originalBytes*9/10) {
            CUdeviceptr replacement=0;
            CUDA_CHECK(cudaMalloc((void**)&replacement,(size_t)bytes));
            OptixTraversableHandle compacted{};
            OPTIX_CHECK(optixAccelCompact(g_ctx,0,pending.chunk->gas,replacement,(size_t)bytes,&compacted));
            pending.chunk->gas=compacted;
            pending.chunk->storage=replacement;
            originalsToFree.push_back(pending.original);
            if (g_statsEnabled()) ++g_syncStats.compacted;
        }
    }
    // All compact operations are queued on stream 0; wait once, then reclaim sources.
    CUDA_CHECK(cudaStreamSynchronize(0));
    for (CUdeviceptr ptr:originalsToFree) CUDA_CHECK(cudaFree((void*)ptr));
    g_pendingCompactions.clear();
    return true;
}

} // namespace

// Loads the OptiX runtime and fills the function table.
//
// The vendored stubs (third_party/optix/include/optix_stubs.h) look for
// "nvoptix.dll"; the drivers of the last years ship the OptiX 7 runtime as
// "nvoptix_7.dll" (the old name is only kept as a copy in some installs).
// On Windows the DLL is therefore loaded here, and the table is filled the
// same way the stub does it.
#if defined(VOXELRT_OS_WINDOWS)
static OptixResult optixInitRuntime() {
    HMODULE mod = LoadLibraryA("nvoptix_7.dll");
    if (!mod) mod = LoadLibraryA("nvoptix.dll");
    if (!mod) {
        fprintf(stderr, "rt_optix: nvoptix_7.dll not found "
                        "(the NVIDIA driver has to be installed)\n");
        return OPTIX_ERROR_LIBRARY_NOT_FOUND;
    }
    auto query = (OptixQueryFunctionTable_t*)
        GetProcAddress(mod, "optixQueryFunctionTable");
    if (!query) {
        FreeLibrary(mod);
        return OPTIX_ERROR_ENTRY_SYMBOL_NOT_FOUND;
    }
    const OptixResult res = query(OPTIX_ABI_VERSION, 0, 0, 0,
                                  &OPTIX_FUNCTION_TABLE_SYMBOL,
                                  sizeof(OPTIX_FUNCTION_TABLE_SYMBOL));
    if (res != OPTIX_SUCCESS) {
        FreeLibrary(mod);
        return res;
    }
    return OPTIX_SUCCESS;
}
#else
static OptixResult optixInitRuntime() { return optixInit(); }
#endif

// ------------------------------------------------------------------ public
bool rt_optix_init(int w, int h) {
    if (g_ok) return true;
    g_w = w; g_h = h;

    CUDA_CHECK(cudaEventCreateWithFlags(&g_buildReady, cudaEventDisableTiming));
    CUDA_CHECK(cudaMalloc((void**)&d_params,sizeof(RtParams)));

    if (optixInitRuntime() != OPTIX_SUCCESS) {
        fprintf(stderr, "rt_optix: optixInit failed (driver too old?)\n");
        return false;
    }
    OptixDeviceContextOptions o = {};
    o.logCallbackLevel = 3; // errors/warnings
    if (optixDeviceContextCreate(0, &o, &g_ctx) != OPTIX_SUCCESS) {
        fprintf(stderr, "rt_optix: optixDeviceContextCreate failed\n");
        return false;
    }

    // module from the prebuilt PTX (must be NUL-terminated)
    const std::string ptxPath = findPtx();
    if (ptxPath.empty()) {
        fprintf(stderr, "rt_optix: rt_optix_kernels.ptx not found\n");
        return false;
    }
    FILE* f = fopen(ptxPath.c_str(), "rb");
    fseek(f, 0, SEEK_END);
    const long ptxSize = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> ptx((size_t)ptxSize + 1, 0);
    if (fread(ptx.data(), 1, (size_t)ptxSize, f) != (size_t)ptxSize) {
        fclose(f);
        return false;
    }
    fclose(f);

    OptixModuleCompileOptions mc = {};
    mc.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    mc.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    mc.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;

    g_pc = {};
    g_pc.usesMotionBlur = 0;
    g_pc.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    g_pc.numPayloadValues = 4;
    g_pc.numAttributeValues = 2;
    g_pc.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    g_pc.pipelineLaunchParamsVariableName = "launchParams";
    g_pc.usesPrimitiveTypeFlags =
        OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE | OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;

    char log[2048];
    size_t logSize = sizeof(log);
    OPTIX_CHECK(optixModuleCreate(g_ctx, &mc, &g_pc, ptx.data(),
                                  ptx.size(), log, &logSize, &g_module));

    // program groups
    OptixProgramGroupOptions pgo = {};
    OptixProgramGroupDesc pgd = {};
    pgd.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    pgd.raygen.module = g_module;
    pgd.raygen.entryFunctionName = "__raygen__renderFrame";
    logSize = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g_ctx, &pgd, 1, &pgo, log, &logSize,
                                        &g_raygen));

    pgd = {};
    pgd.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    pgd.miss.module = g_module;
    pgd.miss.entryFunctionName = "__miss__radiance";
    logSize = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g_ctx, &pgd, 1, &pgo, log, &logSize,
                                        &g_miss));

    pgd = {};
    pgd.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    pgd.hitgroup.moduleCH = g_module;
    pgd.hitgroup.entryFunctionNameCH = "__closesthit__voxel";
    logSize = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g_ctx, &pgd, 1, &pgo, log, &logSize,
                                        &g_hitVoxel));

    pgd = {};
    pgd.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    pgd.hitgroup.moduleIS = g_module;
    pgd.hitgroup.entryFunctionNameIS = "__intersection__sphere";
    pgd.hitgroup.moduleCH = g_module;
    pgd.hitgroup.entryFunctionNameCH = "__closesthit__sphere";
    logSize = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g_ctx, &pgd, 1, &pgo, log, &logSize,
                                        &g_hitSphere));

    // pipeline
    OptixPipelineLinkOptions lp = {};
    lp.maxTraceDepth = 1;
    OptixProgramGroup programs[] = { g_raygen, g_miss, g_hitVoxel, g_hitSphere };
    logSize = sizeof(log);
    OPTIX_CHECK(optixPipelineCreate(g_ctx, &g_pc, &lp, programs, 4, log,
                                    &logSize, &g_pipeline));

    OptixStackSizes stack{};
    for(auto group:programs) OPTIX_CHECK(optixUtilAccumulateStackSizes(group,&stack,g_pipeline));
    uint32_t traversal=0,state=0,continuation=0;
    OPTIX_CHECK(optixUtilComputeStackSizes(&stack,1,0,0,&traversal,&state,&continuation));
    OPTIX_CHECK(optixPipelineSetStackSize(g_pipeline,traversal,state,continuation,2));
    g_ok = true;
    return true;
}

void rt_optix_shutdown() {
    for (auto& c : g_chunks) releaseChunkAS(c);
    g_chunks.clear();
    if (g_sphereData) cudaFree((void*)g_sphereData);
    if (g_sphereAabb) cudaFree((void*)g_sphereAabb);
    if(g_sphereStorage)cudaFree((void*)g_sphereStorage);
    if (g_dInstances) cudaFree((void*)g_dInstances);
    if(g_tlasStorage)cudaFree((void*)g_tlasStorage);
    if (g_dRaygen) cudaFree((void*)g_dRaygen);
    if (g_dMiss) cudaFree((void*)g_dMiss);
    if (g_dHitgroup) cudaFree((void*)g_dHitgroup);
    if (g_dTemp) cudaFree((void*)g_dTemp);
    if (g_compactSizeTable) cudaFree((void*)g_compactSizeTable);
    cudaDeviceSynchronize();
    for (auto& staging : g_meshStaging) {
        if (staging.host) cudaFreeHost(staging.host);
        if (staging.done) cudaEventDestroy(staging.done);
        staging={};
    }
    if (g_meshCopyStream) cudaStreamDestroy(g_meshCopyStream);
    g_meshCopyStream=nullptr; g_meshStagingIndex=0;
    if (g_buildReady) cudaEventDestroy(g_buildReady);
    g_buildReady=nullptr;
    if (d_out) cudaFree((void*)d_out);
    if (d_depth) cudaFree((void*)d_depth);
    if (d_params) cudaFree((void*)d_params);
    if (g_hostfb) cudaFreeHost(g_hostfb);
    if (g_hostDepth) cudaFreeHost(g_hostDepth);
    if (g_pipeline) optixPipelineDestroy(g_pipeline);
    if (g_hitSphere) optixProgramGroupDestroy(g_hitSphere);
    if (g_hitVoxel) optixProgramGroupDestroy(g_hitVoxel);
    if (g_miss) optixProgramGroupDestroy(g_miss);
    if (g_raygen) optixProgramGroupDestroy(g_raygen);
    if (g_module) optixModuleDestroy(g_module);
    if (g_ctx) optixDeviceContextDestroy(g_ctx);
    g_pipeline = nullptr; g_module = nullptr; g_ctx = nullptr;
    g_ok = false;
    g_w=g_h=0;g_nchunks=g_cX=g_cY=g_cZ=0;g_chunks.clear();g_hitRecords.clear();
    g_sphereStorage=0;g_sphereData=0;g_sphereAabb=0;g_sphereGas={};g_sphereCount=0;
    g_tlasStorage=0;g_tlas={};g_tlasCap=g_instancesCap=g_sbtCapacity=0;g_nInstances=0;
    g_dInstances=g_dRaygen=g_dMiss=g_dHitgroup=g_dTemp=d_params=0;g_tempCap=0;
    g_compactSizeTable=0;g_compactSizeTableCap=0;g_pendingCompactions.clear();
    d_out=nullptr;d_depth=nullptr;g_hostfb=nullptr;g_hostDepth=nullptr;
}

bool rt_optix_sync(World& w) {
    if(!g_ok)return false;
    const bool reportStats = g_statsEnabled();
    if (reportStats) g_syncStats = OptixSyncStats{};
    auto syncStart = std::chrono::steady_clock::now();
    int nc=w.winChunksX*w.winChunksY*w.winChunksZ;
    bool resized=nc!=g_nchunks||w.winChunksX!=g_cX||w.winChunksY!=g_cY||w.winChunksZ!=g_cZ;
    if(!resized && w.pendingMeshChunks().empty() && !w.spheresDirty() && (!w.lodEnabled()||!w.viewChanged())) {
        // An older recorded event is still complete, but re-record so a
        // caller that waits on it never sees a never-recorded event after a
        // fresh init.
        if (g_buildReady) CUDA_CHECK(cudaEventRecord(g_buildReady, 0));
        return true;
    }
    // The rebuilds below release and re-allocate BLAS buffers that the
    // previous frame's trace may still be traversing on its stream.
    rt_wait();
    g_pendingCompactions.clear();
    if (g_compactSizeTableCap < (size_t)nc) {
        if (g_compactSizeTable) CUDA_CHECK(cudaFree((void*)g_compactSizeTable));
        CUDA_CHECK(cudaMalloc((void**)&g_compactSizeTable,(size_t)nc*sizeof(uint64_t)));
        g_compactSizeTableCap=(size_t)nc;
    }
    std::vector<int> changed; // chunks whose SBT record actually needs a copy
    if(resized) {
        for(auto& c:g_chunks)releaseChunkAS(c);
        g_chunks.assign(nc,ChunkAS{});g_cX=w.winChunksX;g_cY=w.winChunksY;g_cZ=w.winChunksZ;g_nchunks=nc;
        for(int i=0;i<nc;++i)if(!rebuildChunk(w,i))return false;
    } else {
        // A window slide pushes every chunk on the entering faces into the
        // pending-mesh list so their LOD level can be re-evaluated. Rebuilding
        // the mesh + BLAS of all of them was the 500 ms slide hitch: skip the
        // ones whose voxels and LOD level are both unchanged (the LOD loop
        // below still catches the ones that really changed).
        std::vector<char> voxelChanged(nc, 0), forcedMesh(nc, 0);
        for(int i:w.pendingChunks()) if(i>=0&&i<nc) voxelChanged[i]=1;
        for(int i:w.forcedMeshChunks()) if(i>=0&&i<nc) forcedMesh[i]=1;
        for(int i:w.pendingMeshChunks()) {
            if(i<0||i>=nc) continue;
            if(!voxelChanged[i] && !forcedMesh[i] &&
               g_chunks[i].lod==w.chunkLODLevel(i)) continue;
            if(!rebuildChunk(w,i))return false;
            changed.push_back(i);
            // rebuildChunk released and re-allocated the BLAS buffers: the
            // SBT record must be refreshed and the TLAS rebuilt, exactly like
            // the LOD-only rebuilds below.
        }
        for(int i=0;i<nc;++i)if(g_chunks[i].lod!=w.chunkLODLevel(i)) {
            if(!rebuildChunk(w,i))return false;
            changed.push_back(i);
            // Its SBT geometry pointers changed even though voxel data did not.
            // Rebuild the small record upload list without repacking voxels.
        }
    }
    if(!finalizeCompactions())return false;
    if(resized||w.spheresDirty()) {w.refreshWindowSpheres();if(!buildSphereAS(w))return false;}
    // Re-centering changes transforms even when no surviving mesh changed.
    if(resized||!changed.empty()||w.spheresDirty()) {
        std::sort(changed.begin(),changed.end());changed.erase(std::unique(changed.begin(),changed.end()),changed.end());
        auto sbtStart = std::chrono::steady_clock::now();
        if(!uploadSbt(resized?nullptr:&changed))return false;
        if (reportStats) g_syncStats.sbtMs += elapsedMs(sbtStart);
        auto tlasStart = std::chrono::steady_clock::now();
        if(!buildTlas(w))return false;
        if (reportStats) g_syncStats.tlasMs += elapsedMs(tlasStart);
    }
    // The render stream waits on this event in rt_optix_launch(). Without a
    // record, cudaStreamWaitEvent() is a no-op and the launch can traverse
    // an acceleration structure that the default stream is still building.
    if (g_buildReady) CUDA_CHECK(cudaEventRecord(g_buildReady, 0));
    if (reportStats) {
        CUDA_CHECK(cudaDeviceSynchronize()); // include asynchronous OptiX build work in the reported sync time
        unsigned valid=0; unsigned long long tris=0;
        for (const ChunkAS& c : g_chunks) if (c.valid) { ++valid; tris += c.triCount; }
        fprintf(stderr, "optix_sync_stats resized=%d rebuilt=%u empty_skipped=%u nonempty=%u triangles=%llu uploaded_bytes=%llu blas=%u compacted=%u mesh_ms=%.3f upload_host_ms=%.3f alloc_ms=%.3f pack_ms=%.3f copy_enqueue_ms=%.3f blas_host_ms=%.3f sbt_ms=%.3f tlas_ms=%.3f total_ms=%.3f\n",
                resized?1:0,g_syncStats.rebuilt,g_syncStats.emptySkipped,valid,tris,g_syncStats.uploadedBytes,g_syncStats.blas,g_syncStats.compacted,
                g_syncStats.meshMs,g_syncStats.uploadMs,g_syncStats.allocMs,g_syncStats.packMs,g_syncStats.copyMs,g_syncStats.blasHostMs,g_syncStats.sbtMs,g_syncStats.tlasMs,elapsedMs(syncStart));
    }
    return true;
}

bool rt_optix_launch(const CamParams& cam,const WorldGPU& world,float3* accum,
                     float3* accumVar,float3* albedo,float3* normal,float* depth,
                     cudaStream_t stream) {
    if(!g_ok||!g_pipeline)return false;
    if (g_buildReady) CUDA_CHECK(cudaStreamWaitEvent(stream, g_buildReady, 0));
    RtParams p{};p.cam=cam;p.world=world;p.accum=accum;p.accumVar=accumVar;p.albedo=albedo;p.normal=normal;p.depth=depth;
    p.handle=(uint64_t)g_tlas;p.spheres=(const SphereObj*)g_sphereData;p.numSpheres=g_sphereCount;
    p.world.spheres=p.spheres;p.world.numSpheres=(int)g_sphereCount;
    CUDA_CHECK(cudaMemcpyAsync((void*)d_params,&p,sizeof(p),cudaMemcpyHostToDevice,stream));
    OPTIX_CHECK(optixLaunch(g_pipeline,stream,d_params,sizeof(p),&g_sbt,(unsigned)cam.width,(unsigned)cam.tileH,1));
    return true;
}
void rt_optix_render(const CamParams& cam){rt_render(cam);}
const unsigned char* rt_optix_pixels(){return rt_pixels();}
const float* rt_optix_depth(){return rt_depth();}

// Test/debug visibility for the dynamic-geometry regression. Kept read-only so
// production behavior and acceleration structures are not affected.
bool rt_optix_debug_counts(unsigned* initialized, unsigned* nonEmpty,
                           unsigned long long* triangles, unsigned* instances) {
    if (!g_ok) return false;
    unsigned init = 0, valid = 0;
    unsigned long long tris = 0;
    for (const ChunkAS& c : g_chunks) {
        if (c.lod >= 0) ++init;
        if (c.valid) { ++valid; tris += c.triCount; }
    }
    if (initialized) *initialized = init;
    if (nonEmpty) *nonEmpty = valid;
    if (triangles) *triangles = tris;
    if (instances) *instances = g_nInstances;
    return true;
}

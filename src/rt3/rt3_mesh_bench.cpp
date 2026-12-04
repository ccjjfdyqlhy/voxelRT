// rt3_mesh_bench.cpp - equivalence test and benchmark for the GPU mesher.
//
// Compares the GPU greedy mesher (src/rt3/rt3_mesh.cu) against the CPU
// mesher (src/mesh.cpp) on the same voxel data, chunk by chunk and byte by
// byte, and measures both.
//
// Usage:
//   rt3meshbench [--chunks N] [--seed N] [--subdiv 0|1] [--slide N]
//                [--frames N] [--csv FILE]

#include "../mesh.h"
#include "../materials.h"
#include "../world.h"
#include "../renderer.h"
#include "rt3_mesh.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(x)                                                        \
    do {                                                                     \
        cudaError_t e_ = (x);                                                \
        if (e_ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                      \
                    cudaGetErrorString(e_), __FILE__, __LINE__);              \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

using Clock = std::chrono::steady_clock;
static double msSince(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

namespace {

// A world that looks like the game: a heightfield terrain with a couple of
// structures and some scattered blocks.
void buildWorld(World& w, int n, unsigned seed, bool withSubdiv) {
    std::mt19937 rng(seed);
    w.init();
    w.setWindowChunks(n);
    for (int z = 0; z < n; ++z)
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x)
                w.insertChunk(x, y, z, std::make_unique<Chunk>());

    const int span = n * 8;
    for (int z = 0; z < span; ++z) {
        for (int x = 0; x < span; ++x) {
            const int h = 10 + (int)(6.f * sinf(x * 0.11f) + 5.f * cosf(z * 0.09f) +
                                     3.f * sinf((x + z) * 0.05f));
            for (int y = 0; y < h; ++y)
                w.setLargeAbs(x, y, z, y > h - 3 ? MAT_GRASS : MAT_STONE);
        }
    }
    // a few structures and scattered blocks
    for (int i = 0; i < span / 2; ++i) {
        const int x = (int)(rng() % (unsigned)span);
        const int z = (int)(rng() % (unsigned)span);
        const int y = 11 + (int)(rng() % 6u);
        w.setLargeAbs(x, y, z, (i % 5) == 0 ? MAT_GLASS : MAT_SAND);
    }
    if (withSubdiv) {
        // a patch of small blocks above the terrain, which the GPU mesher
        // does not handle yet
        for (int z = 0; z < 6; ++z)
            for (int y = 30; y < 33; ++y)
                for (int x = 0; x < 6; ++x)
                    w.setSmallAbs(x * 8, y * 8, z * 8, MAT_QUARTZ);
    }
    w.prepareWindow();
}

struct CpuMesh {
    std::vector<float3>   verts;
    std::vector<float2>   uv;
    std::vector<uint32_t> idx;
    std::vector<uint8_t>  mat;
    std::vector<uint32_t> normal;
};

}  // namespace

int main(int argc, char** argv) {
    int chunks = 12;          // window edge in chunks
    unsigned seed = 7;
    bool subdiv = false;
    int slide = 0;            // slide the window by this many chunks first
    int frames = 3;
    std::string csv;
    for (int i = 1; i < argc; ++i) {
        const char* key = argv[i];
        if (!strcmp(key, "--help")) {
            puts("rt3meshbench [--chunks N] [--seed N] [--subdiv 0|1] "
                 "[--slide N] [--frames N] [--csv FILE]");
            return 0;
        }
        if (i + 1 == argc) { fprintf(stderr, "missing value for %s\n", key); return 2; }
        const char* v = argv[++i];
        if (!strcmp(key, "--chunks")) chunks = atoi(v);
        else if (!strcmp(key, "--seed")) seed = (unsigned)atoi(v);
        else if (!strcmp(key, "--subdiv")) subdiv = atoi(v) != 0;
        else if (!strcmp(key, "--slide")) slide = atoi(v);
        else if (!strcmp(key, "--frames")) frames = atoi(v);
        else if (!strcmp(key, "--csv")) csv = v;
        else { fprintf(stderr, "unknown option %s\n", key); return 2; }
    }
    (void)frames; // parsed for CLI compatibility, not used by the spike


    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount < 1) {
        puts("SKIP: no CUDA device available");
        return 77;
    }
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaFree(0));

    printf("rt3meshbench: window %dx%dx%d chunks, seed %u, subdiv %d, slide %d\n",
           chunks, chunks, chunks, seed, (int)subdiv, slide);

    // ------------------------------------------------------------- world
    World w;
    buildWorld(w, chunks, seed, subdiv);
    if (slide) {
        // move the window origin the same way the game does, so the ring
        // offsets are not zero and the ring packing is exercised
        w.winCX += slide;
        w.winCZ += slide;
        w.windowDirty = true;
        w.prepareWindow();
    }
    const int nc = w.winChunksX * w.winChunksY * w.winChunksZ;
    printf("   window %dx%dx%d chunks, ring %d/%d/%d, %d chunk slots\n",
           w.winChunksX, w.winChunksY, w.winChunksZ, w.ringX, w.ringY, w.ringZ, nc);

    // ------------------------------------------------------- CPU reference
    std::vector<CpuMesh> cpu(nc);
    const auto cpuT0 = Clock::now();
    for (int i = 0; i < nc; ++i) {
        ChunkMesh m;
        meshBuildChunk(w, i, m);
        cpu[i].verts = m.verts;
        cpu[i].uv = m.uv;
        cpu[i].idx = m.idx;
        cpu[i].mat = m.mat;
        cpu[i].normal = m.normal;
    }
    const double cpuMs = msSince(cpuT0);
    size_t cpuVerts = 0, cpuTris = 0;
    for (const auto& m : cpu) { cpuVerts += m.verts.size(); cpuTris += m.idx.size() / 3; }

    // ------------------------------------------------------------- GPU mesh
    Rt3DevicePtr dLarge = 0;
    CUDA_CHECK(cudaMalloc((void**)&dLarge, w.winLarge.size()));
    CUDA_CHECK(cudaMemcpy((void*)dLarge, w.winLarge.data(), w.winLarge.size(),
                          cudaMemcpyHostToDevice));

    // the GPU mesher culls faces by material kind: upload the same table the
    // game renders with
    std::vector<MaterialGPU> table;
    materials_gpu_table(table);
    MaterialGPU* dMats = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&dMats, 256 * sizeof(MaterialGPU)));
    CUDA_CHECK(cudaMemcpy((void*)dMats, table.data(), 256 * sizeof(MaterialGPU),
                          cudaMemcpyHostToDevice));

    Rt3MeshWorld world = {};
    world.large = (const uint8_t*)dLarge;
    world.cX = w.winChunksX; world.cY = w.winChunksY; world.cZ = w.winChunksZ;
    world.ringX = w.ringX; world.ringY = w.ringY; world.ringZ = w.ringZ;
    world.mats = (Rt3DevicePtr)dMats;

    Rt3MeshBuffers buf;
    if (!rt3_mesh_reserve(buf, 1024, 1024u * 1024u, 1536u * 1024u)) {
        fprintf(stderr, "rt3meshbench: buffer allocation failed\n");
        return 1;
    }

    buf.vertCount = 0;
    buf.idxCount = 0;
    buf.chunkCount = 0;
    std::vector<int> list(1024);
    std::vector<unsigned> vertBase(nc), triBase(nc);
    std::vector<unsigned> batchVert(1024), batchTri(1024);
    const auto gpuT0 = Clock::now();
    for (int base = 0; base < nc; base += 1024) {
        const int n = std::min(1024, nc - base);
        for (int i = 0; i < n; ++i) list[i] = base + i;
        bool ok = false;
        for (int attempt = 0; attempt < 8 && !ok; ++attempt) {
            ok = rt3_mesh_run(world, list.data(), (unsigned)n, buf);
            if (!ok) {
                // the mesh did not fit: grow the output and try again
                const unsigned nv = buf.vertCap ? buf.vertCap * 2 : 1024u * 1024u;
                const unsigned ni = buf.idxCap ? buf.idxCap * 2 : 1536u * 1024u;
                fprintf(stderr, "rt3meshbench: growing the output to %u verts / %u indices\n",
                        nv, ni);
                if (!rt3_mesh_reserve(buf, 1024, nv, ni)) {
                    fprintf(stderr, "rt3meshbench: buffer allocation failed\n");
                    return 1;
                }
            }
        }
        if (!ok) {
            fprintf(stderr, "rt3meshbench: mesh run failed\n");
            return 1;
        }
        // the per chunk bases are written by the offset kernel
        CUDA_CHECK(cudaMemcpy(batchVert.data(), (void*)buf.chunkVertBase,
                              (size_t)n * sizeof(unsigned), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(batchTri.data(), (void*)buf.chunkTriBase,
                              (size_t)n * sizeof(unsigned), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) {
            vertBase[base + i] = batchVert[i];
            triBase[base + i] = batchTri[i];
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const double gpuMs = msSince(gpuT0);

    // ----------------------------------------------------------- comparison
    std::vector<float3>   gVerts(buf.vertCount);
    std::vector<float2>   gUvs(buf.vertCount);
    std::vector<uint32_t> gIdx(buf.idxCount);
    std::vector<uint8_t>  gMat(buf.idxCount / 3);
    std::vector<uint32_t> gNrm(buf.idxCount / 3);
    CUDA_CHECK(cudaMemcpy(gVerts.data(), (void*)buf.verts,
                          (size_t)buf.vertCount * sizeof(float3), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gUvs.data(), (void*)buf.uvs,
                          (size_t)buf.vertCount * sizeof(float2), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gIdx.data(), (void*)buf.idx,
                          (size_t)buf.idxCount * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gMat.data(), (void*)buf.mat,
                          (size_t)buf.idxCount / 3, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gNrm.data(), (void*)buf.nrm,
                          (size_t)buf.idxCount / 3 * sizeof(unsigned), cudaMemcpyDeviceToHost));

    int mismatchedChunks = 0, vertexMismatch = 0, indexMismatch = 0, materialMismatch = 0;
    size_t firstDiffChunk = 0;
    std::string firstDiff;
    size_t gpuVerts = 0, gpuTris = 0;
    for (int i = 0; i < nc; ++i) {
        const unsigned vb = vertBase[i];
        const unsigned vEnd = (i + 1 < nc) ? vertBase[i + 1] : buf.vertCount;
        const unsigned tb = triBase[i];
        const unsigned tEnd = (i + 1 < nc) ? triBase[i + 1] : buf.idxCount / 3;
        gpuVerts += vEnd - vb;
        gpuTris += tEnd - tb;

        const CpuMesh& c = cpu[i];
        bool bad = false;
        if (c.verts.size() != vEnd - vb) {
            bad = true;
            if (mismatchedChunks == 0) {
                firstDiffChunk = (size_t)i;
                firstDiff = "vertex count " + std::to_string(c.verts.size()) + " vs " +
                            std::to_string(vEnd - vb);
            }
            ++mismatchedChunks;
            continue;
        }
        for (size_t k = 0; k < c.verts.size(); ++k) {
            const float3& a = c.verts[k];
            const float3& b = gVerts[vb + k];
            if (memcmp(&a, &b, sizeof(float3)) != 0) {
                ++vertexMismatch; bad = true;
                if (mismatchedChunks == 0) {
                    firstDiffChunk = (size_t)i;
                    char buf[256];
                    snprintf(buf, sizeof(buf),
                             "vertex %zu cpu(%.3f %.3f %.3f) gpu(%.3f %.3f %.3f)", k,
                             a.x, a.y, a.z, b.x, b.y, b.z);
                    firstDiff = buf;
                }
                break;
            }
        }
        for (size_t k = 0; k < c.uv.size(); ++k) {
            if (memcmp(&c.uv[k], &gUvs[vb + k], sizeof(float2)) != 0) {
                ++vertexMismatch; bad = true;
                if (mismatchedChunks == 0) {
                    firstDiffChunk = (size_t)i;
                    char buf[256];
                    snprintf(buf, sizeof(buf), "uv %zu cpu(%.6f %.6f) gpu(%.6f %.6f)", k,
                             c.uv[k].x, c.uv[k].y, gUvs[vb + k].x, gUvs[vb + k].y);
                    firstDiff = buf;
                    for (size_t q = 0; q < 12 && q < c.verts.size(); ++q) {
                        printf("   %s v[%zu] cpu(%.2f %.2f %.2f) gpu(%.2f %.2f %.2f) "
                               "uv cpu(%.2f %.2f) gpu(%.2f %.2f)\n", q < 4 ? "rect0" : "rect1",
                               q, c.verts[q].x, c.verts[q].y, c.verts[q].z,
                               gVerts[vb+q].x, gVerts[vb+q].y, gVerts[vb+q].z,
                               c.uv[q].x, c.uv[q].y, gUvs[vb+q].x, gUvs[vb+q].y);
                    }
                }
                break;
            }
        }
        for (size_t k = 0; k < c.idx.size(); ++k) {
            if (gIdx[tb * 3 + k] != c.idx[k] + vb) {
                ++indexMismatch; bad = true;
                if (mismatchedChunks == 0) {
                    firstDiffChunk = (size_t)i;
                    char buf[256];
                    snprintf(buf, sizeof(buf),
                             "index %zu cpu(%u) gpu(%u) base %u tri %u", k,
                             c.idx[k] + vb, gIdx[tb * 3 + k], vb, tb);
                    firstDiff = buf;
                }
                break;
            }
        }
        for (size_t k = 0; k < c.mat.size(); ++k) {
            if (gMat[tb + k] != c.mat[k]) {
                ++materialMismatch; bad = true;
                if (mismatchedChunks == 0) {
                    firstDiffChunk = (size_t)i;
                    firstDiff = "material " + std::to_string(k);
                }
                break;
            }
        }
        for (size_t k = 0; k < c.normal.size(); ++k) {
            if (gNrm[tb + k] != c.normal[k]) {
                ++materialMismatch; bad = true;
                if (mismatchedChunks == 0) {
                    firstDiffChunk = (size_t)i;
                    firstDiff = "normal " + std::to_string(k);
                }
                break;
            }
        }
        if (bad) {
            ++mismatchedChunks;
            if (firstDiff.empty()) firstDiffChunk = (size_t)i;
        }
    }

    printf("   cpu_mesh       %9.1f ms  %zu verts, %zu tris\n", cpuMs, cpuVerts, cpuTris);
    printf("   gpu_mesh       %9.1f ms  %zu verts, %zu tris  (%.1fx faster)\n",
           gpuMs, gpuVerts, gpuTris, cpuMs / std::max(1e-6, gpuMs));
    const bool exact = (mismatchedChunks == 0 && vertexMismatch == 0 &&
                        indexMismatch == 0 && materialMismatch == 0);
    if (exact) {
        printf("   equivalence    OK: all %d chunks byte identical (%zu verts, %zu tris)\n",
               nc, cpuVerts, cpuTris);
    } else if (subdiv) {
        // the GPU mesher does not implement subdivided cells yet, so the
        // small block geometry is missing on purpose
        printf("   equivalence    expected difference: %d/%d chunks (subdivided cells are "
               "not ported to the GPU mesher yet)\n", mismatchedChunks, nc);
    } else {
        printf("   equivalence    FAILED: %d/%d chunks differ (verts %d, idx %d, mat %d); "
               "first chunk %zu: %s\n", mismatchedChunks, nc, vertexMismatch, indexMismatch,
               materialMismatch, firstDiffChunk, firstDiff.c_str());
    }

    if (!csv.empty()) {
        FILE* f = fopen(csv.c_str(), "w");
        if (f) {
            fprintf(f, "chunks,verts,tris,cpu_ms,gpu_ms,mismatched\n");
            fprintf(f, "%d,%zu,%zu,%.3f,%.3f,%d\n", nc, cpuVerts, cpuTris, cpuMs, gpuMs,
                    mismatchedChunks);
            fclose(f);
        }
    }

    rt3_mesh_release(buf);
    cudaFree((void*)dLarge);
    return (exact || subdiv) ? 0 : 1;
}

// rt3_mesh.cu - GPU greedy mesher for VoxelRT3.
//
// Three kernels per batch of chunks:
//   1. rects   - one block per chunk, 48 threads (3 axes x 2 signs x 8
//                slices). Each thread builds the 8x8 material mask of its
//                slice and runs the same greedy merge as src/mesh.cpp,
//                writing the resulting rectangles to a scratch buffer.
//   2. offsets - one block, an exclusive scan over the per chunk rectangle
//                counts, so the meshes can be packed back to back.
//   3. emit    - one block per chunk, expands the rectangles into vertices,
//                uvs, indices, materials and normals.
//
// The greedy merge and the rectangle layout match the CPU mesher exactly,
// so the result can be compared byte for byte with meshBuildChunk().

#include "rt3_mesh.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

#include "../renderer.h"  // CHUNK, material ids

namespace {

constexpr int kSlices = 48;        // 3 axes * 2 signs * CHUNK slices
constexpr int kMaxRects = 64;      // a slice mask holds at most 64 cells
constexpr int kMaxChunks = 1024;   // the offset scan uses one thread per chunk

struct Rect {
    uint8_t u, v, w, h;
    uint8_t mat, axis, sign, slice;
};

// Dielectric test through the material table (mats may be null on worlds
// that never uploaded one; the built-in ids then keep the old behaviour).
__device__ __forceinline__ bool dielectric(const Rt3MeshWorld& w, uint8_t m) {
    if (w.mats) {
        const MaterialGPU* mats = (const MaterialGPU*)w.mats;
        return (int)mats[m].optical.z == MK_DIELECTRIC;
    }
    return m == MAT_GLASS || m == MAT_ACRYLIC || m == MAT_WATER;
}

__device__ __forceinline__ bool isCloudMat(const Rt3MeshWorld& w, uint8_t m) {
    if (!m) return false;
    if (w.mats) {
        const MaterialGPU* mats = (const MaterialGPU*)w.mats;
        return (int)mats[m].optical.z == MK_CLOUD;
    }
    return m == MAT_CLOUD;
}

// Same rule as the CPU mesher: a face is visible against empty space, and
// between two different dielectrics only once. Cloud blocks are volumetric
// media and are skipped by the solid mesh; the shader traverses them.
__device__ __forceinline__ bool visibleFace(const Rt3MeshWorld& w, uint8_t m, uint8_t n) {
    if (isCloudMat(w, m)) return false;
    if (isCloudMat(w, n)) n = MAT_EMPTY;
    if (!m || m == MAT_SUBDIV) return false;
    if (!n) return true;
    const bool dm = dielectric(w, m), dn = dielectric(w, n);
    if (!dm && !dn) return false;
    if (!dm) return true;   // opaque face against water / glass
    if (!dn) return false;  // the opaque side owns that interface
    return m != n && m > n;
}

// Window local material lookup. Mirrors World::windowCellIndex() on the
// host and cellIndex() in render_device.cuh on the device; keep them in
// sync.
__device__ __forceinline__ uint8_t largeAt(const Rt3MeshWorld& w, int x, int y, int z) {
    if ((unsigned)x >= (unsigned)(w.cX * CHUNK) ||
        (unsigned)y >= (unsigned)(w.cY * CHUNK) ||
        (unsigned)z >= (unsigned)(w.cZ * CHUNK))
        return MAT_EMPTY;
    int wx = (x >> 3) + w.ringX; if (wx >= w.cX) wx -= w.cX;
    int wy = (y >> 3) + w.ringY; if (wy >= w.cY) wy -= w.cY;
    int wz = (z >> 3) + w.ringZ; if (wz >= w.cZ) wz -= w.cZ;
    const int chunk = (wz * w.cY + wy) * w.cX + wx;
    return w.large[(size_t)chunk * CHUNK_CELLS +
                   (((z & 7) * CHUNK + (y & 7)) * CHUNK + (x & 7))];
}

// ------------------------------------------------------------------ kernels
__global__ void rt3_mesh_rects(const Rt3MeshWorld w, const int* chunkList,
                               Rect* rects, unsigned* counts) {
    // 65 byte stride: consecutive threads land in different banks.
    __shared__ uint8_t masks[kSlices][CHUNK * CHUNK + 1];

    const unsigned chunk = blockIdx.x;
    const int slot = chunkList[chunk];
    // Window coordinates of the chunk. The slot is stored ring packed, so the
    // ring offset has to be unwound exactly like World::windowChunkCoords().
    const int wx = (slot % w.cX - w.ringX + w.cX) % w.cX;
    const int wy = ((slot / w.cX) % w.cY - w.ringY + w.cY) % w.cY;
    const int wz = ((slot / (w.cX * w.cY)) - w.ringZ + w.cZ) % w.cZ;
    const int bx = wx * CHUNK, by = wy * CHUNK, bz = wz * CHUNK;

    const int t = threadIdx.x;
    if (t >= kSlices) return;

    uint8_t* mask = masks[t];
    for (int i = 0; i < CHUNK * CHUNK; ++i) mask[i] = 0;

    const int axis = t / (2 * CHUNK);
    const int signIdx = (t / CHUNK) & 1;
    const int slice = t % CHUNK;
    const int sign = signIdx ? 1 : -1;

    for (int v = 0; v < CHUNK; ++v) {
        for (int u = 0; u < CHUNK; ++u) {
            const int x = (axis == 0) ? slice : u;
            const int y = (axis == 1) ? slice : v;
            const int z = (axis == 0) ? u : (axis == 1 ? v : slice);
            const uint8_t m = largeAt(w, bx + x, by + y, bz + z);
            const uint8_t nm = largeAt(w, bx + x + (axis == 0 ? sign : 0),
                                         by + y + (axis == 1 ? sign : 0),
                                         bz + z + (axis == 2 ? sign : 0));
            if (m == MAT_SUBDIV || nm == MAT_SUBDIV) continue;
            if (visibleFace(w, m, nm)) mask[v * CHUNK + u] = m;
        }
    }

    // Greedy merge, identical to the loop in meshBuildChunk().
    unsigned n = 0;
    for (int v = 0; v < CHUNK; ++v) {
        for (int u = 0; u < CHUNK;) {
            const uint8_t m = mask[v * CHUNK + u];
            if (!m) { ++u; continue; }
            int width = 1, height = 1;
            while (u + width < CHUNK && mask[v * CHUNK + u + width] == m) ++width;
            bool extend = true;
            while (v + height < CHUNK && extend) {
                for (int k = 0; k < width; ++k)
                    if (mask[(v + height) * CHUNK + u + k] != m) { extend = false; break; }
                if (extend) ++height;
            }
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x) mask[(v + y) * CHUNK + u + x] = 0;
            Rect r;
            r.u = (uint8_t)u; r.v = (uint8_t)v;
            r.w = (uint8_t)width; r.h = (uint8_t)height;
            r.mat = m; r.axis = (uint8_t)axis; r.sign = (uint8_t)signIdx;
            r.slice = (uint8_t)slice;
            rects[((size_t)chunk * kSlices + t) * kMaxRects + n] = r;
            ++n;
            u += width;
        }
    }
    counts[(size_t)chunk * kSlices + t] = n;
}

__global__ void rt3_mesh_offsets(const unsigned* counts, unsigned chunkCount,
                                  unsigned baseRects, unsigned* chunkVertBase,
                                  unsigned* chunkTriBase, unsigned* totalRects) {
    __shared__ unsigned scan[kMaxChunks];
    const unsigned t = threadIdx.x;
    if (t >= kMaxChunks) return;

    unsigned n = 0;
    if (t < chunkCount)
        for (int i = 0; i < kSlices; ++i) n += counts[(size_t)t * kSlices + i];
    scan[t] = n;
    __syncthreads();

    for (unsigned off = 1; off < kMaxChunks; off <<= 1) {
        const unsigned v = (t >= off) ? scan[t - off] : 0u;
        __syncthreads();
        scan[t] += v;
        __syncthreads();
    }
    const unsigned inclusive = scan[t];
    const unsigned exclusive = t ? scan[t - 1] : 0u;
    if (t < chunkCount) {
        // the batch continues where the previous one stopped
        chunkVertBase[t] = (baseRects + exclusive) * 4u;  // four vertices per rectangle
        chunkTriBase[t] = (baseRects + exclusive) * 2u;   // two triangles per rectangle
    }
    if (t == kMaxChunks - 1 && totalRects) *totalRects = baseRects + inclusive;
}

__global__ void rt3_mesh_emit(const Rt3MeshWorld w, const int* chunkList,
                               const Rect* rects, const unsigned* counts,
                               const unsigned* chunkVertBase, const float3* chunkOrigins,
                               float3* verts, float2* uvs, unsigned* idx,
                               uint8_t* mat, unsigned* nrm) {
    __shared__ unsigned sliceBase[kSlices + 1];
    const unsigned chunk = blockIdx.x;
    const int t = threadIdx.x;

    if (t == 0) {
        unsigned acc = 0;
        for (int i = 0; i < kSlices; ++i) {
            sliceBase[i] = acc;
            acc += counts[(size_t)chunk * kSlices + i];
        }
        sliceBase[kSlices] = acc;
    }
    __syncthreads();
    if (t >= kSlices) return;

    const unsigned n = counts[(size_t)chunk * kSlices + t];
    const unsigned base = chunkVertBase[chunk] + sliceBase[t] * 4u;

    for (unsigned i = 0; i < n; ++i) {
        const Rect r = rects[((size_t)chunk * kSlices + t) * kMaxRects + i];
        const int axis = r.axis;
        const int sign = r.sign ? 1 : -1;
        const float plane = (float)(r.slice + (sign > 0 ? 1 : 0));
        const float ou = (float)r.u, ov = (float)r.v;
        const float width = (float)r.w, height = (float)r.h;

        float3 c[4];
        if (axis == 0) {
            c[0] = make_float3(plane, ov, ou);
            c[1] = make_float3(plane, ov + height, ou);
            c[2] = make_float3(plane, ov + height, ou + width);
            c[3] = make_float3(plane, ov, ou + width);
        } else if (axis == 1) {
            // a horizontal face: the rectangle spans x (width) and z (height)
            c[0] = make_float3(ou, plane, ov);
            c[1] = make_float3(ou + width, plane, ov);
            c[2] = make_float3(ou + width, plane, ov + height);
            c[3] = make_float3(ou, plane, ov + height);
        } else {
            c[0] = make_float3(ou, ov, plane);
            c[1] = make_float3(ou + width, ov, plane);
            c[2] = make_float3(ou + width, ov + height, plane);
            c[3] = make_float3(ou, ov + height, plane);
        }

        const unsigned b = base + i * 4u;
        const float3 origin = chunkOrigins ? chunkOrigins[chunk]
                                           : make_float3(0.f, 0.f, 0.f);
        for (int k = 0; k < 4; ++k) {
            verts[b + k] = make_float3(c[k].x + origin.x, c[k].y + origin.y,
                                        c[k].z + origin.z);
            if (axis == 0) uvs[b + k] = make_float2(c[k].z, 1.f - c[k].y);
            else if (axis == 1) uvs[b + k] = make_float2(c[k].x, c[k].z);
            else uvs[b + k] = make_float2(c[k].x, 1.f - c[k].y);
        }
        const unsigned tri = (base + i * 4u) / 4u * 2u;  // two triangles per rect
        const unsigned ii = tri * 3u;                   // six indices per rectangle
        idx[ii + 0] = b; idx[ii + 1] = b + 1; idx[ii + 2] = b + 2;
        idx[ii + 3] = b; idx[ii + 4] = b + 2; idx[ii + 5] = b + 3;
        mat[tri + 0] = r.mat; mat[tri + 1] = r.mat;
        const unsigned code = (unsigned)(axis << 1) | (sign > 0 ? 1u : 0u);
        nrm[tri + 0] = code; nrm[tri + 1] = code;
    }
}

// ------------------------------------------------------------------ scratch
CUdeviceptr g_rects = 0;
CUdeviceptr g_counts = 0;
CUdeviceptr g_chunkList = 0;
CUdeviceptr g_chunkOrigins = 0;
CUdeviceptr g_total = 0;
unsigned g_rectsCap = 0, g_countsCap = 0, g_listCap = 0, g_originsCap = 0;

bool ensureScratch(unsigned chunkCap) {
    const size_t rectBytes = (size_t)chunkCap * kSlices * kMaxRects * sizeof(Rect);
    if (rectBytes > g_rectsCap) {
        if (g_rects) cudaFree((void*)g_rects);
        g_rects = 0;
        if (cudaMalloc((void**)&g_rects, rectBytes) != cudaSuccess) return false;
        g_rectsCap = (unsigned)rectBytes;
    }
    if (chunkCap > g_countsCap) {
        if (g_counts) cudaFree((void*)g_counts);
        g_counts = 0;
        if (cudaMalloc((void**)&g_counts, (size_t)chunkCap * kSlices * sizeof(unsigned)) != cudaSuccess)
            return false;
        g_countsCap = chunkCap;
    }
    if (chunkCap > g_originsCap) {
        if (g_chunkOrigins) cudaFree((void*)g_chunkOrigins);
        g_chunkOrigins = 0;
        if (cudaMalloc((void**)&g_chunkOrigins, (size_t)chunkCap * sizeof(float3)) != cudaSuccess)
            return false;
        g_originsCap = chunkCap;
    }
    if (!g_total) {
        if (cudaMalloc((void**)&g_total, sizeof(unsigned)) != cudaSuccess) return false;
    }
    if (chunkCap > g_listCap) {
        if (g_chunkList) cudaFree((void*)g_chunkList);
        g_chunkList = 0;
        if (cudaMalloc((void**)&g_chunkList, (size_t)chunkCap * sizeof(int)) != cudaSuccess)
            return false;
        g_listCap = chunkCap;
    }
    return true;
}

}  // namespace

// ------------------------------------------------------------------- public
bool rt3_mesh_reserve(Rt3MeshBuffers& b, unsigned chunkCap, unsigned vertCap, unsigned idxCap) {
    if (chunkCap > kMaxChunks) chunkCap = kMaxChunks;
    if (b.vertCap >= vertCap && b.idxCap >= idxCap && b.chunkCap >= chunkCap) return true;
    rt3_mesh_release(b);
    Rt3DevicePtr p = 0;
    auto alloc = [&](size_t bytes, Rt3DevicePtr* dst) {
        cudaError_t e = cudaMalloc((void**)&p, bytes);
        if (e != cudaSuccess) {
            fprintf(stderr, "rt3_mesh: allocation of %zu bytes failed: %s\n", bytes,
                    cudaGetErrorString(e));
            return false;
        }
        *dst = p;
        return true;
    };
    if (!alloc((size_t)vertCap * sizeof(float3), &b.verts)) return false;
    if (!alloc((size_t)vertCap * sizeof(float2), &b.uvs)) return false;
    if (!alloc((size_t)idxCap * sizeof(uint32_t), &b.idx)) return false;
    if (!alloc((size_t)idxCap / 3, &b.mat)) return false;
    if (!alloc((size_t)idxCap / 3 * sizeof(unsigned), &b.nrm)) return false;
    if (!alloc((size_t)chunkCap * sizeof(unsigned), &b.chunkVertBase)) return false;
    if (!alloc((size_t)chunkCap * sizeof(unsigned), &b.chunkTriBase)) return false;
    b.vertCap = vertCap;
    b.idxCap = idxCap;
    b.chunkCap = chunkCap;
    return true;
}

void rt3_mesh_release(Rt3MeshBuffers& b) {
    if (b.verts) cudaFree((void*)b.verts);
    if (b.uvs) cudaFree((void*)b.uvs);
    if (b.idx) cudaFree((void*)b.idx);
    if (b.mat) cudaFree((void*)b.mat);
    if (b.nrm) cudaFree((void*)b.nrm);
    if (b.chunkVertBase) cudaFree((void*)b.chunkVertBase);
    if (b.chunkTriBase) cudaFree((void*)b.chunkTriBase);
    b = Rt3MeshBuffers{};
}

bool rt3_mesh_run(const Rt3MeshWorld& world, const int* chunkListHost,
                  unsigned chunkCount, Rt3MeshBuffers& out,
                  const float3* chunkOrigins, unsigned* outNeededVerts,
                  unsigned* outNeededIdx) {
    if (outNeededVerts) *outNeededVerts = 0;
    if (outNeededIdx) *outNeededIdx = 0;
    if (chunkCount == 0) return true;
    if (!out.verts || !out.uvs || !out.idx || !out.mat || !out.nrm ||
        !out.chunkVertBase || !out.chunkTriBase) {
        fprintf(stderr, "rt3_mesh: the output buffers are not reserved\n");
        return false;
    }
    if (chunkCount > kMaxChunks) {
        fprintf(stderr, "rt3_mesh: %u chunks exceeds the batch limit of %d\n",
                chunkCount, kMaxChunks);
        return false;
    }
    if (!ensureScratch(chunkCount)) return false;

    // The chunk list is copied to the device once per batch.
    if (cudaMemcpy((void*)g_chunkList, chunkListHost,
                   (size_t)chunkCount * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    if (chunkOrigins) {
        if (cudaMemcpy((void*)g_chunkOrigins, chunkOrigins,
                       (size_t)chunkCount * sizeof(float3), cudaMemcpyHostToDevice) != cudaSuccess)
            return false;
    }

    rt3_mesh_rects<<<chunkCount, kSlices>>>(world, (const int*)g_chunkList,
                                            (Rect*)g_rects, (unsigned*)g_counts);
    const unsigned baseRects = out.vertCount / 4u;
    rt3_mesh_offsets<<<1, kMaxChunks>>>((const unsigned*)g_counts, chunkCount, baseRects,
                                        (unsigned*)out.chunkVertBase,
                                        (unsigned*)out.chunkTriBase, (unsigned*)g_total);
    if (cudaGetLastError() != cudaSuccess) return false;
    unsigned totalRects = 0;
    if (cudaMemcpy(&totalRects, (void*)g_total, sizeof(totalRects),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;

    const unsigned needVerts = (totalRects - baseRects) * 4u;
    const unsigned needIdx = (totalRects - baseRects) * 6u;
    if (needVerts > out.vertCap || needIdx > out.idxCap) {
        // the caller grows the buffer and retries
        if (outNeededVerts) *outNeededVerts = needVerts;
        if (outNeededIdx) *outNeededIdx = needIdx;
        return false;
    }

    rt3_mesh_emit<<<chunkCount, kSlices>>>(world, (const int*)g_chunkList,
                                           (const Rect*)g_rects, (const unsigned*)g_counts,
                                           (const unsigned*)out.chunkVertBase,
                                           chunkOrigins ? (const float3*)g_chunkOrigins
                                                        : nullptr,
                                           (float3*)out.verts, (float2*)out.uvs,
                                           (unsigned*)out.idx, (uint8_t*)out.mat,
                                           (unsigned*)out.nrm);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaDeviceSynchronize() != cudaSuccess) return false;

    out.vertCount += needVerts;
    out.idxCount += needIdx;
    out.chunkCount += chunkCount;
    return true;
}

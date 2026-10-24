#pragma once
// rt3_mesh.h - GPU greedy mesher for VoxelRT3.
//
// Turns the device side voxel mirror into triangle meshes without the data
// ever going through the CPU. The greedy merge is the same as the CPU
// mesher in src/mesh.cpp (large block path): for every axis, sign and slice
// an 8x8 material mask is built and merged into maximal rectangles, in the
// same order. The output is therefore byte comparable with the CPU mesh of
// the same chunk, which is what the equivalence test checks.
//
// Subdivided large cells (MAT_SUBDIV) are skipped here: their small block
// geometry is a separate pass, like in the CPU mesher.

#include <cstdint>

// Device pointer type that does not drag the CUDA headers into every
// translation unit (cuda.h is only needed by the .cu file).
typedef unsigned long long Rt3DevicePtr;

// Voxel mirror as it lives on the device: ring packed chunks, exactly the
// layout the DDA renderer reads.
struct Rt3MeshWorld {
    const uint8_t* large = nullptr;  // device pointer, cX*cY*cZ*512 bytes
    int cX = 0, cY = 0, cZ = 0;       // window size in chunks
    int ringX = 0, ringY = 0, ringZ = 0;
    // device pointer to the 256-entry MaterialGPU table (renderer.h): the
    // face-culling rule needs the dielectric kind of a material. Null falls
    // back to the built-in dielectric ids (glass / acrylic / water).
    Rt3DevicePtr mats = 0;
};

// Persistent output buffers. The meshes of all chunks are packed back to
// back; chunkVertBase/chunkTriBase give the range of each chunk.
struct Rt3MeshBuffers {
    Rt3DevicePtr verts = 0;   // float3
    Rt3DevicePtr uvs = 0;     // float2
    Rt3DevicePtr idx = 0;     // uint32
    Rt3DevicePtr mat = 0;     // uint8 per triangle
    Rt3DevicePtr nrm = 0;     // uint32 per triangle
    Rt3DevicePtr chunkVertBase = 0;  // unsigned per chunk
    Rt3DevicePtr chunkTriBase = 0;   // unsigned per chunk
    unsigned vertCap = 0, idxCap = 0, chunkCap = 0;
    unsigned vertCount = 0, idxCount = 0;
    unsigned chunkCount = 0;
};

// Allocate the output buffers for at most `chunkCap` chunks.
bool rt3_mesh_reserve(Rt3MeshBuffers& b, unsigned chunkCap, unsigned vertCap, unsigned idxCap);
void rt3_mesh_release(Rt3MeshBuffers& b);

// Mesh the chunks listed in `chunkList` (a host array of window chunk slots,
// at most 1024 entries). Returns false when the output does not fit.
//
// `chunkOrigins` is optional and has one float3 per chunk: it is added to the
// vertices so that several chunks can be packed into one cell coordinate
// space. Pass nullptr to keep the vertices chunk local (one mesh per chunk).
bool rt3_mesh_run(const Rt3MeshWorld& world, const int* chunkList, unsigned chunkCount,
                  Rt3MeshBuffers& out, const float3* chunkOrigins = nullptr,
                  unsigned* outNeededVerts = nullptr, unsigned* outNeededIdx = nullptr);

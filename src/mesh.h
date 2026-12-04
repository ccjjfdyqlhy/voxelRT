#pragma once
// CPU-side voxel -> triangle meshing for the hardware ray tracing backend.
//
// One ChunkMesh per chunk, in CHUNK-LOCAL block coordinates (0..CHUNK). This
// makes a mesh reusable across window re-centers: only the TLAS instance
// transform changes when the render window slides, so edits rebuild just the
// edited chunk's mesh/BLAS.
//
// Opaque internal faces are culled. Dielectric interfaces retain one owner.
// Equal-material coplanar faces are greedily merged for large blocks and
// sub-grids; UVs retain their original per-block repeat frequency. Chunk LOD
// meshes use the same conservative 2/4-unit representatives as CUDA.

#include "core_types.h"
#include <cstdint>
#include <vector>

class World;

struct ChunkMesh {
    std::vector<float3>      verts;   // chunk-local block coords (0..CHUNK)
    std::vector<float2>      uv;      // 1 UV per vertex (texture sampling)
    std::vector<uint32_t>    idx;     // 3 indices per triangle
    std::vector<uint8_t>     mat;     // material per triangle
    std::vector<uint32_t>    normal;  // per triangle: (axis<<1)|sign, axis 0/1/2
    void clear() { verts.clear(); uv.clear(); idx.clear(); mat.clear(); normal.clear(); }
};

// Build the surface mesh of window chunk index wci (0..cX*cY*cZ-1) from the
// world's window mirrors (winLarge / winSubdiv / winPool). Neighbours are
// sampled in the full window so chunk borders are watertight; cells at the
// window edge see MAT_EMPTY outside.
void meshBuildChunk(const World& w, int wci, ChunkMesh& out);

// Append only the SUBDIV (small-block) geometry of window chunk `wci` to
// `out`, which must already hold the chunk's large-block geometry. Vertices
// are written in the same chunk-local block coordinates as meshBuildChunk(),
// so a caller that offsets the large pass by the chunk origin can offset this
// one by the same amount.
//
// This exists for the RT3 GPU mesher, which produces the large-block
// triangles on the device and then uses this CPU path for the small blocks
// (they are rare, so the CPU cost is negligible, and it guarantees the same
// geometry as the CPU reference mesher, including the 8x8 patch subdivision
// of a large face that borders a subdivided cell).
// Returns false if `out` was empty (nothing to append to).
bool meshAppendSubdivChunk(const World& w, int wci, ChunkMesh& out);

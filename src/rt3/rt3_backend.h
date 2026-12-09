#pragma once
// rt3_backend.h - VoxelRT3 backend.
//
// The RT3 backend replaces the per-chunk acceleration structures of the
// original OptiX backend with the topology the RT-core engine plan calls
// for (docs/rt-core-engine-plan.md):
//
//   TLAS -> cluster IAS -> cell GAS
//
// Cells are 64x64x64 blocks and are anchored in the absolute world, so the
// structures survive a window slide: only the cells that enter or leave
// the window change. The camera stays in the world (floating origin), so
// the instance transforms never have to be rewritten while walking.
//
// The path tracer, the materials and the shading are the ones of the
// existing backend: only the acceleration structures differ.

#include "renderer.h"

struct World;
struct WorldGPU;

// Plan the structures for a world. Called once per frame on the CPU side,
// before the pending mesh list is cleared.
bool rt3_sync_world(World& w);

// Build or update the structures on the current device. Called once per
// device before the launch.
bool rt3_sync_device(const WorldGPU& gpu, const CamParams& cam);

// Trace one frame with the RT3 acceleration structures.
bool rt3_launch(const CamParams& cam, const WorldGPU& world, float3* accum,
                float3* accumVar, float3* albedo, float3* normal, float* depth,
                cudaStream_t stream);

// Release everything (context, structures, buffers).
void rt3_shutdown();

// Statistics of the last sync, for the benchmark and the debug overlay.
struct Rt3Stats {
    int    cells = 0;
    int    clusters = 0;
    int    triangles = 0;
    int    vertices = 0;
    int    rebuiltCells = 0;
    double meshMs = 0;
    double gasMs = 0;
    double iasMs = 0;
    double tlasMs = 0;
    double totalMs = 0;
};
const Rt3Stats& rt3_stats();

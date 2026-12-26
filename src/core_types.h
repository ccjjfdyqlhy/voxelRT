#pragma once
// Core shared types: world dimensions, materials, water, math helpers.
// No renderer interface lives here, so host modules (world, UI, physics)
// can include this without pulling CamParams or the rt_* API.

#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>

class World;

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

// ---------------------------------------------------------------- dimensions
// The world is INFINITE along all three axes (int64 block coordinates,
// exact at any distance thanks to window-relative rendering; the absolute
// position is kept with GMP arbitrary precision on the CPU side). Terrain
// is generated for Y in [GEN_MIN_Y, GEN_MAX_Y] with the horizon (ground
// surface) at Y = 1; outside that range chunks simply generate as air/void.
// The GPU only ever sees a sliding window of chunks centered (with
// hysteresis) on the player; everything inside the engine works in
// window-local coordinates. The window is a CUBE of winChunksX x winChunksY
// x winChunksZ chunks (all three equal: the "render distance" applies to
// every axis, Y included), bounded by MAX_CHUNKS_XZ / MAX_CHUNKS_Y. World
// buffers (host mirrors + per-device GPU copies) are sized at RUNTIME for
// the configured window and grow on demand, so the 128-chunk maximum only
// costs memory when actually selected.
//
// Cubic chunks: a chunk is 8x8x8 large blocks (height == length == width);
// a "set" is 8x8x8 chunks (= 64x64x64 large blocks) and is stored as
// one save file per set. Voxel data uses chunk-linear layout: each
// chunk's 512 large cells are contiguous in memory.
static constexpr int   GEN_MIN_Y  = -128; // lowest generated block layer
static constexpr int   GEN_MAX_Y  = 8192; // highest generated block layer
static constexpr int   SUB_SCALE  = 8;    // small blocks per large-block edge
static constexpr int   CHUNK      = 8;    // large blocks per chunk edge (cubic)
static constexpr int   MAX_CHUNKS_XZ = 384; // max window chunks along X/Z
static constexpr int   MAX_CHUNKS_Y  = MAX_CHUNKS_XZ; // max window chunks Y
// Safety budget for the total chunk count of a (possibly rectangular) render
// window. Host mirrors cost ~2.6 KB/chunk and the GPU mirrors ~2.6 KB/chunk,
// so an unchecked 332x29x160 = 1.54M-chunk rectangle exhausts host RAM and
// VRAM on a teleport. 512K chunks allows an 80^3 cube (512000) and keeps a
// rectangular scene window bounded.
static constexpr uint64_t MAX_WINDOW_CHUNKS = 512ull * 1024ull;
static constexpr int   CHUNK_CELLS= CHUNK * CHUNK * CHUNK; // 512
static constexpr int   SET_CHUNKS = 8;    // chunks per set edge
static constexpr int   SET_LARGE  = CHUNK * SET_CHUNKS;    // 64 large blocks
static constexpr int   MAX_WIN_W  = MAX_CHUNKS_XZ * CHUNK; // 1024
static constexpr size_t MAX_LARGE_CELLS = (size_t)MAX_WIN_W * MAX_WIN_W * MAX_WIN_W;
static constexpr int   SUB_CELLS  = SUB_SCALE * SUB_SCALE * SUB_SCALE; // 512
// Irradiance probe cache: one probe per large block. A window chunk owns a
// PROBE_GRID^3 probe grid; probe (x,y,z) of a chunk sits at the CENTER of
// its large block (x,y,z). The CPU mirror (world.cpp winProbes/probeCache)
// and the device sampler (render_device.cuh) share this layout.
static constexpr int   PROBE_GRID = CHUNK;                             // 8
static constexpr int   PROBES_PER_CHUNK = PROBE_GRID * PROBE_GRID * PROBE_GRID; // 512
// Hard ceiling of the window sub-grid pool. The effective cap is the
// user-configurable subdiv_pool_slots setting (rt_pool_slots()); this only
// bounds what the setting may ask for.
static constexpr int   MAX_SUBDIV_CAP = 1 << 20; // max subdivided large cells in window
static constexpr int   DEFAULT_SUBDIV = 1 << 18; // 262144 slots = 128 MB per copy
static constexpr int   MAX_SPHERES= 1024;
static constexpr float SMALL_SIZE = 1.0f / SUB_SCALE; // 0.125

// near/far planes of the legacy GL overlay passes (drawVoxelOutline and
// drawParticles). The CUDA renderer outputs a matching per-pixel depth map so
// particles get occluded by the ray-traced scene. Must stay in sync.
static constexpr float GL_NEAR = 0.05f;
static constexpr float GL_FAR  = 4096.f;

// ---------------------------------------------------------------- materials
enum MatId : uint8_t {
    MAT_EMPTY   = 0,
    MAT_QUARTZ  = 1,  // white diffuse
    MAT_MIRROR  = 2,  // perfect specular
    MAT_GOLD    = 3,  // tinted metal
    MAT_GLASS   = 4,  // clear dielectric
    MAT_ACRYLIC = 5,  // frosted / tinted dielectric
    MAT_LIGHT   = 6,  // emissive
    MAT_STONE   = 7,  // gray diffuse (natural block)
    MAT_DIRT    = 8,  // brown diffuse (natural block)
    MAT_PLANT   = 9,  // green diffuse (natural block, small only)
    MAT_SUBDIV  = 10, // large cell subdivided into small blocks (not a real material)
    MAT_GRASS   = 11, // green diffuse terrain surface
    MAT_SAND    = 12, // light diffuse terrain surface
    MAT_SNOW    = 13, // white diffuse terrain surface
    MAT_WATER   = 14, // translucent blue dielectric (natural water)
    MAT_CLOUD   = 229, // pass-through volumetric cloud block
    MAT_COUNT   = 15,
    // ---- tree series (ids 230..238, see materials.cpp / materials.cfg):
    // one trunk material plus per-species foliage, so every biome's trees
    // read distinctly. MAT_SUBDIV (10) is the only other reserved id below.
    MAT_WOOD          = 230,
    MAT_LEAVES        = 231,
    MAT_SPRUCE_LEAVES = 232,
    MAT_BIRCH_WOOD    = 233,
    MAT_BIRCH_LEAVES  = 234,
    MAT_JUNGLE_LEAVES = 235,
    MAT_ACACIA_LEAVES = 236,
    MAT_PALM_LEAVES   = 237,
    MAT_CACTUS        = 238,
};

// Texture materials: material ids reserved for per-voxel textures. Each id
// MAT_TEX_BASE + i maps to the i-th loaded texture file (textures/*.ppm), so a
// texture is a first-class material that flows through the existing uint8
// storage (cells / sub-grids / spheres / journal) unchanged. Textures are
// diffuse surfaces sampled via per-face UV (blocks) or spherical UV (spheres).
// The range ends at 229: 230..239 is the tree series (wood + per-species
// foliage) and 246..255 the natural series of the extensible material table
// (materials.h / materials.cfg).
static constexpr uint8_t MAT_TEX_BASE = 16;
static constexpr uint8_t MAT_TEX_MAX  = 228; // last usable texture material id
static constexpr int     MAX_TEX      = MAT_TEX_MAX - MAT_TEX_BASE + 1; // 213
static constexpr uint8_t MAT_TREE_BASE = 230; // first tree-series material
static constexpr uint8_t MAT_NAT_BASE = 246;  // first natural-series material

HD inline bool matIsTexture(uint8_t m) { return m >= MAT_TEX_BASE && m <= MAT_TEX_MAX; }
HD inline int  matTexId(uint8_t m)     { return (int)m - MAT_TEX_BASE; }

// ---------------------------------------------------------------- water
// Number of directional waves in the shared wave field (the table itself lives
// in water.h). Declared here because WaterParams travels to the GPU inside
// CamParams, and water.h includes renderer.h -- so the struct must live here.
static constexpr int WATER_NWAVES = 4;

// Per-frame GPU-side water state. Each wave's origin phase is pre-reduced on
// the host in double precision so window-relative float coordinates stay exact
// even arbitrarily far from the world origin; see water.h for why.
struct WaterParams {
    float t;                    // absolute time, seconds
    float px[WATER_NWAVES];     // fmod(kx_i * originX, 2*pi)
    float pz[WATER_NWAVES];     // fmod(kz_i * originZ, 2*pi)
};

// ---------------------------------------------------------------- objects
struct SphereObj {
    float x, y, z, r;
    int   mat;
};

// material behaviour classes (optical) and flag bits (physical). Shared ABI:
// used by the shaders through MaterialGPU and by the host MaterialDef table.
enum MatKind : uint8_t {
    MK_DIFFUSE    = 0, // lambertian surface (quartz, stone, ...)
    MK_METAL      = 1, // perfect mirror with a per-bounce tint (mirror, gold)
    MK_DIELECTRIC = 2, // refractive, sun-transmitting (glass, acrylic, water)
    MK_EMISSIVE   = 3, // light source (light)
    MK_CLOUD      = 4, // pass-through volumetric cloud block (cloud)
};
enum MatFlags : uint8_t {
    MF_SOLID   = 1 << 0, // blocks movement / has AABB collision
    MF_LIQUID  = 1 << 1, // passable medium (fluid sim, swimming)
    MF_PLANT   = 1 << 2, // foliage: LOD may simplify, no unit break
    MF_NATURAL = 1 << 3, // natural category: terrain surface, block-only item
};

// Packed per-material optical/physical properties, uploaded to every device
// and indexed by material id (256 entries, undefined ids = quartz fallback).
// Built from the MaterialDef table (materials.h) -- the shader never
// hard-codes a material any more.
struct MaterialGPU {
    float4 albedo;   // rgb surface colour, w unused
    float4 emission; // rgb emission colour, w = emission strength
    float4 optical;  // x ior, y frost, z MatKind, w MatFlags bits
    float4 tint;     // rgb metal bounce / dielectric crossing tint
};

struct ChunkMeta {
    uint64_t occupied2 = 0; // one bit per 2x2x2 large-cell group
    uint8_t lod2[64]{};
    uint8_t lod4[8]{};
    uint8_t nonempty = 0;
    uint8_t uniform = 0;
    uint8_t lod8 = 0;   // whole-chunk dominant material: the 4th LOD level
                        // (the DDA renders the outer window shell at 8-unit
                        // steps, matching the far grid beyond the window)
    uint8_t occupied4 = 0; // one bit per 4x4x4 large-cell group: lets the DDA
                           // skip 4-unit empty space before falling back to 2
    uint8_t reserved[4]{};
};
// ---------------------------------------------------------------- math
HD inline float3 f3(float x, float y, float z) { return make_float3(x, y, z); }
HD inline float3 operator+(float3 a, float3 b) { return f3(a.x+b.x, a.y+b.y, a.z+b.z); }
HD inline float3 operator-(float3 a, float3 b) { return f3(a.x-b.x, a.y-b.y, a.z-b.z); }
HD inline float3 operator-(float3 a)           { return f3(-a.x, -a.y, -a.z); }
HD inline float3 operator*(float3 a, float3 b) { return f3(a.x*b.x, a.y*b.y, a.z*b.z); }
HD inline float3 operator*(float3 a, float  s) { return f3(a.x*s, a.y*s, a.z*s); }
HD inline float3 operator*(float  s, float3 a) { return a * s; }
HD inline float3 operator/(float3 a, float  s) { return a * (1.0f/s); }
HD inline float3& operator+=(float3& a, float3 b) { a = a + b; return a; }
HD inline float3& operator-=(float3& a, float3 b) { a = a - b; return a; }
HD inline float3& operator*=(float3& a, float  s) { a = a * s; return a; }
HD inline float  dot3(float3 a, float3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
HD inline float3 cross3(float3 a, float3 b) {
    return f3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}
HD inline float  len3(float3 a) { return sqrtf(dot3(a, a)); }
HD inline float3 norm3(float3 a) { float l = len3(a); return l > 1e-12f ? a / l : f3(0,0,0); }
HD inline float3 fmin3(float3 a, float3 b) { return f3(fminf(a.x,b.x), fminf(a.y,b.y), fminf(a.z,b.z)); }
HD inline float3 fmax3(float3 a, float3 b) { return f3(fmaxf(a.x,b.x), fmaxf(a.y,b.y), fmaxf(a.z,b.z)); }
HD inline float  clampf(float v, float lo, float hi) { return v != v ? lo : (v < lo ? lo : (v > hi ? hi : v)); }
HD inline float3 lerp3(float3 a, float3 b, float t) { return a * (1.0f - t) + b * t; }

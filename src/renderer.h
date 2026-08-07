#pragma once
// Shared header: constants, math helpers, world/render interfaces.
// Included by both CUDA (.cu) and C++ (.cpp) translation units.

#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

// ---------------------------------------------------------------- dimensions
// The world is INFINITE along X/Z (int64 block coordinates, exact at any
// distance thanks to window-relative rendering; the absolute position is
// kept with GMP arbitrary precision on the CPU side). Y is bounded to
// [0, WORLD_H). The GPU only ever sees a sliding window of
// WORLD_W x WORLD_H x WORLD_D blocks centered (with hysteresis) on the
// player; everything inside the engine works in window-local coordinates.
//
// Cubic chunks: a chunk is 8x8x8 large blocks (height == length == width);
// a "set" is 8x8x8 chunks (= 64x64x64 large blocks) and is stored as
// one save file per set. Voxel data uses chunk-linear layout: each
// chunk's 512 large cells are contiguous in memory.
static constexpr int   WORLD_W    = 256;  // window: large blocks along X
static constexpr int   WORLD_H    = 64;   // world height (bounded)
static constexpr int   WORLD_D    = 256;  // window: large blocks along Z
static constexpr int   SUB_SCALE  = 8;    // small blocks per large-block edge
static constexpr int   CHUNK      = 8;    // large blocks per chunk edge (cubic)
static constexpr int   CHUNKS_X   = WORLD_W / CHUNK;  // 32
static constexpr int   CHUNKS_Y   = WORLD_H / CHUNK;  // 8
static constexpr int   CHUNKS_Z   = WORLD_D / CHUNK;  // 32
static constexpr int   CHUNK_CELLS= CHUNK * CHUNK * CHUNK; // 512
static constexpr int   SET_CHUNKS = 8;    // chunks per set edge
static constexpr int   SET_LARGE  = CHUNK * SET_CHUNKS;    // 64 large blocks
static constexpr int   LARGE_CELLS= WORLD_W * WORLD_H * WORLD_D;
static constexpr int   SUB_CELLS  = SUB_SCALE * SUB_SCALE * SUB_SCALE; // 512
static constexpr int   MAX_SUBDIV = 32768; // max subdivided large cells in window
static constexpr int   MAX_SPHERES= 1024;
static constexpr float SMALL_SIZE = 1.0f / SUB_SCALE; // 0.125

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
    MAT_COUNT
};

inline const char* matName(uint8_t m) {
    switch (m) {
        case MAT_QUARTZ:  return "Quartz";
        case MAT_MIRROR:  return "Mirror";
        case MAT_GOLD:    return "Gold";
        case MAT_GLASS:   return "Glass";
        case MAT_ACRYLIC: return "Acrylic";
        case MAT_LIGHT:   return "Light";
        case MAT_STONE:   return "Stone";
        case MAT_DIRT:    return "Dirt";
        case MAT_PLANT:   return "Plant";
        default:          return "?";
    }
}

// ---------------------------------------------------------------- objects
struct SphereObj {
    float x, y, z, r;
    int   mat;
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
HD inline float  clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
HD inline float3 lerp3(float3 a, float3 b, float t) { return a * (1.0f - t) + b * t; }

// ---------------------------------------------------------------- render I/F
struct CamParams {
    float3 pos, fwd, right, up;   // window-local camera frame
    float  tanHalfFov, aspect;
    float  exposure;  // tonemap exposure (brightness)
    float  dayTime;   // seconds; drives sun position, sky, clouds
    float  blend;     // temporal blend factor (1 = replace, 1/N = accumulate,
                      // small const = EMA for smoothly changing scenes)
    float  originX, originZ; // absolute block coords of the window corner
                             // (only used to keep cloud noise continuous
                             // across window re-centers)
    int    width, height;
    int    spp = 1;   // paths per pixel per frame (averaged before blending)
    int    denoise = 1; // 0/1 ATrous edge-aware denoise before tonemap
    unsigned frame;   // temporal accumulation index (1 = first sample)
};

struct WorldGPU {
    const uint8_t*   large;      // LARGE_CELLS bytes (material or MAT_SUBDIV)
    const int32_t*   subdivIdx;  // LARGE_CELLS ints, -1 = none
    const uint8_t*   subpool;    // MAX_SUBDIV * SUB_CELLS bytes
    const SphereObj* spheres;
    int              numSpheres;
};

bool               rt_init(int w, int h);
bool               rt_resize(int w, int h); // reallocate frame buffers (render scale)
void               rt_shutdown();
void               rt_upload_world(const uint8_t* large, const int32_t* subdivIdx,
                                   const uint8_t* subpool);
// incremental uploads (one window chunk = 512 cells / 512 subdiv ints)
void               rt_upload_chunk(int chunkIdx, const uint8_t* cells,
                                   const int32_t* subdivIdx);
void               rt_upload_pool_slot(int slot, const uint8_t* data);
void               rt_upload_spheres(const SphereObj* s, int n);
void               rt_render(const CamParams& cam);
const unsigned char* rt_pixels(); // RGBA8, w*h*4, row 0 = top
int                rt_width();
int                rt_height();

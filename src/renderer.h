#pragma once
// Shared header: constants, math helpers, world/render interfaces.
// Included by both CUDA (.cu) and C++ (.cpp) translation units.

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
static constexpr int   MAX_CHUNKS_XZ = 128; // max window chunks along X/Z
static constexpr int   MAX_CHUNKS_Y  = MAX_CHUNKS_XZ; // max window chunks Y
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
static constexpr uint8_t MAT_TEX_MAX  = 229; // last usable texture material id
static constexpr int     MAX_TEX      = MAT_TEX_MAX - MAT_TEX_BASE + 1; // 214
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
// ---- Eclipse atmosphere parameters (ported from tempate_shader/)
enum AtmoModel {
    ATMO_CLASSIC = 0, // original VoxelRT analytic sky + clouds
    ATMO_ECLIPSE,     // Eclipse physical atmosphere (Rayleigh + Mie + Ozone)
    ATMO_COUNT
};
enum StarMode {
    STAR_OFF = 0,
    STAR_CLASSIC,     // Eclipse OLD_STARS (stable grid)
    STAR_BLACKBODY,   // Eclipse starbox with blackbody star temperatures
    STAR_COUNT
};
enum AuroraMode {
    AURORA_OFF = 0,
    AURORA_BIOME,     // cold biomes (polar / tundra / taiga / mountain)
    AURORA_ALWAYS,    // any biome at night
    AURORA_COUNT
};
enum CloudPhaseMode {
    CP_HG = 0,        // Henyey-Greenstein
    CP_CS,            // Cornette-Shanks
    CP_HGDRAINE,      // HG-Draine (Eclipse default)
    CP_COUNT
};
enum CumulonimbusMode {
    CB_OFF = 0,
    CB_WEATHER,       // storm / thunder weather
    CB_ALWAYS,        // always present
    CB_COUNT
};
enum RainbowMode {
    RB_OFF = 0,
    RB_RAIN,          // appears after rain clears
    RB_ALWAYS,        // always visible when sun is above horizon
    RB_COUNT
};

struct AtmoParams {
    // ---- physical sky scattering (lib/ROBOBO_sky.glsl)
    int   model         = ATMO_ECLIPSE;
    float skyBrightness = 1.0f;
    float rayleighR     = 5.8f;
    float rayleighG     = 1.35f;
    float rayleighB     = 3.31f;
    float mieR          = 3.0f;
    float mieG          = 3.0f;
    float mieB          = 3.0f;
    float mieAnisotropy = 0.80f;
    int   skyGround     = 1;
    int   skySteps      = 10;

    // ---- sun & moon (lib/sky_gradient.glsl, lib/settings.glsl)
    float sunTemp       = 6300.f;
    float sunSize       = 1.0f;
    float moonTemp      = 8000.f;
    float moonSize      = 1.0f;
    int   customMoon    = 1;
    float moonTilt      = 14.0f;
    float moonLatitude  = 40.0f;
    float moonOffset    = 0.042f;
    int   realMoon      = 1;

    // ---- stars (lib/stars.glsl)
    int   starMode        = STAR_BLACKBODY;
    float starsAmount     = 1.0f;
    float starsBrightness = 1.0f;

    // ---- aurora (lib/aurora.glsl)
    int   auroraMode       = AURORA_BIOME;
    float auroraBrightness = 1.0f;
    float auroraR          = 2.25f;
    float auroraG          = -0.5f;
    float auroraB          = 1.2f;
    int   auroraMoonFade   = 1;
    int   auroraSamples    = 14;

    // ---- multi-layer clouds (lib/volumetricClouds.glsl)
    int   cloudPhase          = CP_HGDRAINE;
    float cloudShadowAmount   = 1.0f;
    int   cloudL0Enabled      = 1;
    float cloudL0Coverage     = 1.0f;
    float cloudL0Height       = 128.0f;
    float cloudL0Tallness     = 36.0f;
    float cloudL0Scale        = 1.0f;
    int   cloudL1Enabled      = 1;
    float cloudL1Coverage     = 0.85f;
    float cloudL1Height       = 210.0f;
    float cloudL1Tallness     = 80.0f;
    int   cloudL2Enabled      = 1;
    float cloudL2Coverage     = 0.50f;
    float cloudL2Height       = 380.0f;
    int   cloudL3Enabled      = 1;
    float cloudL3Coverage     = 0.15f;
    float cloudL3Height       = 560.0f;
    int   cumulonimbusMode    = CB_WEATHER;
    int   lightningEnabled    = 1;
    float lightningBrightness = 1.0f;

    // ---- volumetric fog & atmospheric haze (lib/overworld_fog.glsl)
    int   vlFogEnabled   = 1;
    float hazeAmount     = 1.0f;
    int   todFogEnabled  = 1;
    float todFogMult     = 1.0f;
    float fogStartHeight = 16.0f;
    float fogMorning     = 0.05f;
    float fogNoon        = 0.01f;
    float fogEvening     = 0.05f;
    float fogNight       = 0.20f;
    float fogRainAmount  = 0.15f;
    float fogMieR        = 3.0f;
    float fogMieG        = 3.0f;
    float fogMieB        = 3.0f;

    // ---- rainbow (dimensions/composite4.fsh)
    int   rainbowMode       = RB_RAIN;
    float rainbowBrightness = 1.0f;
    float rainbowDistance   = 220.0f;

    // ---- per-frame climate/weather state (driven by host WeatherSystem)
    float rainStrength    = 0.0f;
    float thunderStrength = 0.0f;
    float sandStorm       = 0.0f;
    float snowStorm       = 0.0f;
    float biomeAurora     = 0.0f;
    float rainbowAmount   = 0.0f;
};

struct CamParams {
    float3 pos, fwd, right, up;   // window-local camera frame
    float  tanHalfFov, aspect;
    float  exposure;  // tonemap exposure (brightness)
    float  dayTime;   // seconds; drives sun position, sky, clouds
    float  blend;     // temporal blend factor (1 = replace, 1/N = accumulate,
                      // small const = EMA for smoothly changing scenes)
    float  originX, originY, originZ; // absolute block coords of the window
                      // corner (keep cloud noise + cloud altitude continuous
                      // across window re-centers)
    float  contrast = 1.f; // tonemap contrast (shadow strength)
    int    width, height;
    int    spp = 1;   // paths per pixel per frame (averaged before blending)
    int    denoise = 1; // 0/1 ATrous edge-aware denoise before tonemap
    // ---- quality options (Renderer tab)
    int    bounces = 6;      // max path bounce depth (>= 1)
    int    shadows = 1;      // 0/1 sun shadow rays
    int    gi = 1;           // 0/1 indirect ambient light
    int    ao = 0;           // 0/1 contact occlusion sampling
    int    cloudQuality = 2; // 0 off / 1 planar / 2 volumetric (CQ_*)
    float  cloudDensity = 1.f; // cloud density multiplier
    float  windSpeed = 1.f;    // cloud wind speed multiplier
    float  cloudTowers = 0.f;  // cumulonimbus vertical development 0..1
    float  overcast = 0.f;     // sky desaturation + sun dimming 0..1
    float  fogDensity = 0.f;   // aerial fog extinction (1/m)
    int    tonemapCurve = 0; // 0 reinhard / 1 aces / 2 agx (TM_*)
    float  denoiseStrength = 1.f; // ATrous edge sigma scale
    int    denoiseRadius = 4;     // ATrous iterations (0..4)
    unsigned rngSeed = 0;    // 0 = animated per-frame seed, else fixed
    unsigned frame;   // temporal accumulation index (1 = first sample)
    // ---- multi-GPU frame split (set by rt_render per device; do not touch)
    int    reference = 0; // test-only: brute-force traversal and original launch layout
    int    reproject = 0; // retain validated history on camera motion
    int    cloudCache = 0; // optional lower-frequency directional cloud cache
    int    resetHistory = 0; // scene edits / lighting discontinuities
    int    tileY0 = 0;  // first absolute frame row rendered by this device
    int    tileH  = 0;  // rows rendered by this device (includes denoise halo)
    // ---- water: built on the host from the double absolute window origin, so
    // the shared wave field stays exact far from the world origin (water.h)
    WaterParams water{};
    // the eye is below the water surface: the primary ray then starts inside
    // the water body, so the whole path is attenuated and tinted by it
    int    underwater = 0;
    // ---- Eclipse atmosphere & climate settings
    AtmoParams atmo{};
};

// Occupancy is conservative. Coarse materials are used only for explicit LOD.
struct ChunkMeta {
    uint64_t occupied2 = 0; // one bit per 2x2x2 large-cell group
    uint8_t lod2[64]{};
    uint8_t lod4[8]{};
    uint8_t nonempty = 0;
    uint8_t uniform = 0;
    uint8_t lod8 = 0;   // whole-chunk dominant material: the 4th LOD level
                        // (the DDA renders the outer window shell at 8-unit
                        // steps, matching the far grid beyond the window)
    uint8_t reserved[5]{};
};
struct SphereBVHNode { float3 lo, hi; int first, count, next; };
// one LOD band of the far terrain: a uint8 grid of `cellBlocks`-sized
// voxels. The X and Z axes cover the whole square of the band; the Y axis
// is a SLAB: only the rows that carry something are stored (row0 is the
// first of them). The finest band uses half-chunk cells (4 blocks) for the
// ring just outside the render window, the next one a cell per chunk and
// the outermost one two chunks per cell.
struct FarBandGPU {
    const uint8_t* cells = nullptr;
    float3 origin{};       // window-local, chunk-aligned
    int size = 0;          // cells per axis (X and Z)
    int rows = 0;          // the Y rows kept
    int row0 = 0;          // the first kept row (band-local)
    float cellBlocks = 8.f;
    int minY = 0, maxY = -1; // inclusive occupied cell rows; -1 = empty
};
// the upload side of one band
struct FarBandUpload {
    const uint8_t* cells = nullptr;
    float3 origin{};
    int size = 0, rows = 0, row0 = 0, cellBlocks = 8, minY = 0, maxY = -1;
};
struct WorldGPU {
    const uint8_t*   large;      // cX*cY*cZ*CHUNK_CELLS bytes
    const int32_t*   subdivIdx;  // same count, -1 = none
    const uint8_t*   subpool;    // pool slots * SUB_CELLS bytes
    const uint8_t*   submask;    // pool slots * 1 byte: 8-bit medium-group
                                 // occupancy per slot (bit = (mz*2+my)*2+mx);
                                 // the sub-cell DDA skips empty groups
    const SphereObj* spheres;
    int              numSpheres;
    int              cX, cY, cZ; // window size in chunks
    // Origin of the fine window in the same coordinate space as the ray
    // origins: (0,0,0) for the window-local CUDA / OptiX paths, the absolute
    // window origin minus the RT3 rebase for the world-anchored RT3 path.
    float3           windowOrigin{};
    const float4* cloudMap = nullptr;
    int cloudMapW = 0, cloudMapH = 0;
    const ChunkMeta* meta = nullptr;
    int ringX = 0, ringY = 0, ringZ = 0;
    float3 lodCenter{};
    float3 cloudCenter{};
    float lodStart = 0.f;
    const SphereBVHNode* sphereBvh = nullptr;
    int sphereNodeCount = 0;
    FarBandGPU farBands[3]; // the LOD bands, finest first
    int farBandCount = 0;
    float farDistance = 0.f;  // the far radius, in blocks
    int reference = 0;
    float            traceDist;  // primary/specular budget, extended for far LOD
    float            nearTraceDist; // diffuse secondary-ray budget
    // ---- per-voxel textures (RGBA8, one file per texture material)
    const uchar4*    texData;    // concatenated texture pixels
    const int*       texOffset;  // per-texture start offset (count + 1)
    const int*       texSize;    // per-texture packed w | (h << 16)
    int              texCount;
    // ---- material table (256 entries, device memory, indexed by material id)
    const MaterialGPU* mats = nullptr;
    // ---- RT3 streaming readiness: one bit per acceleration cell, 1 = the
    // fine geometry of that cell is built. While cells stream in after a
    // window slide, traceFar keeps rendering the far-LOD proxies for the
    // not-yet-built part of the fine window instead of leaving a hole.
    // Null = every cell is built (the common, settled case: the shader then
    // skips the whole fine window in the far grid with one box test).
    const uint64_t* cellReady = nullptr;
    int cellReadyMod[3] = {};   // windowOriginChunk mod span, per axis
    int cellReadyDim[3] = {};   // cells per axis of the masked grid
    int cellReadySpan = 0;      // window chunks per cell edge (kCellChunks)
// ---- irradiance probe cache (the stable-light cache): one probe per
// large block (an 8x8x8 grid per window chunk, PROBES_PER_CHUNK entries),
// each probe float4 = accumulated indirect-light RGB sum + sample weight.
// The path tracer reads converged probes instead of tracing a fresh bounce
// and keeps refreshing them at a low rate; the DIRECT sun light and the
// analytic sky ambient stay live (the "changing light"). Neighbouring
// probes are blended trilinearly across chunk borders, so the field is
// smooth at block level. Null until the first upload.
const float4* probes = nullptr;
    // capacity of the probes buffer in window chunks: probeLocate indexes it
    // by ring-packed window slot, and the buffer only grows on the upload
    // paths - without this bound a window larger than the buffer reads past
    // its end (mapped VRM garbage, or a fault when the layout leaves a hole)
    int probeCap = 0;
};

bool               rt_init(int w, int h);
struct TestRay { float3 origin, direction; };
struct TestHit { float t; float3 normal; int material; };
int rt_debug_history_reuse();
// OptiX regression counters: initialized chunk slots, non-empty BLASes, total BLAS triangles, TLAS instances.
bool rt_optix_debug_counts(unsigned* initialized, unsigned* nonEmpty, unsigned long long* triangles, unsigned* instances);
bool rt_debug_trace(const TestRay* rays,TestHit* hits,int count,bool reference=false);
void rt_wait();
void rt_set_window(int x, int y, int z, int rx, int ry, int rz,
                   float lodStart, float shiftX = 0, float shiftY = 0, float shiftZ = 0);
void rt_upload_meta(const ChunkMeta* meta, int count);
void rt_upload_updates(const int* chunks, int n, const uint8_t* large,
                       const int32_t* subdiv, const ChunkMeta* meta,
                       const int* slots, int ns, const uint8_t* pool,
                       const uint8_t* mask);
// both LOD bands in one upload; nearCells may be null (no near band).
// distance is informational (the LOD grids trace without a radius).
void rt_upload_far(const FarBandUpload* bands, int count, float distance);
void rt_set_far_origin(int index, float3 origin); // slides one band with the window
// Streaming readiness of the fine window for traceFar's LOD fallback (see
// WorldGPU::cellReady). bits=nullptr clears it (every cell built, the fast
// whole-window skip). span is window chunks per mask cell edge; mod is the
// window chunk origin mod span, per axis.
void rt_set_cell_ready(const uint64_t* bits, int dimX, int dimY, int dimZ,
                       int span, const int mod[3]);
void rt_postprocess(const CamParams& cam);
bool rt_gl_register_buffers(unsigned color, unsigned depth);
void rt_gl_unregister_buffers();
bool rt_gl_active();
uint64_t rt_frame_serial();
bool               rt_resize(int w, int h); // reallocate frame buffers (render scale)
void               rt_shutdown();
void               rt_mirror_wait(); // order other streams against mirror uploads
void               rt_upload_world(const uint8_t* large, const int32_t* subdivIdx,
                                   const uint8_t* subpool, const uint8_t* submask,
                                   int chunksX, int chunksY, int chunksZ,
                                   int poolSlots);
// the sub-grid pool is sized at runtime (subdiv_pool_slots); changing it
// reallocates the device buffers and must be followed by a full window
// rebuild on every World
void               rt_set_pool_slots(int slots);
int                rt_pool_slots();
void               rt_set_trace_dist(float d); // GPU ray budget (blocks)
// The stable-light (irradiance probe) cache can be switched off at runtime:
// every GI bounce then runs fresh. The CPU side (world.cpp probe mirror and
// uploads) gates on the same flag, so no probe traffic happens while off.
void               rt_enable_light_cache(bool on);
bool               rt_light_cache_enabled();
// incremental uploads (one window chunk = 512 cells / 512 subdiv ints)
void               rt_upload_chunk(int chunkIdx, const uint8_t* cells,
                                   const int32_t* subdivIdx);
void               rt_upload_pool_slot(int slot, const uint8_t* data,
                                      uint8_t mask);
void               rt_upload_spheres(const SphereObj* s, int n);
// irradiance probe cache: upload the whole window grid or just the given
// window chunk slots; rt_read_probes pulls the GPU-accumulated sums back
// (used to persist probe progress across a window slide)
void               rt_upload_probes(const float4* data, int chunkCount,
                                    const int* slots = nullptr, int n = 0);
void               rt_read_probes(float4* dst, int chunkCount);
void               rt_upload_textures(const unsigned char* data,
                                      const int* offset, const int* size,
                                      int count);
void               rt_render(const CamParams& cam);
const unsigned char* rt_pixels(); // RGBA8, w*h*4, row 0 = top
const float*         rt_depth();  // per-pixel scene depth for GL occlusion,
                                  // w*h floats, rows bottom-first, in [0,1]
int                rt_width();
int                rt_height();

// ---------------------------------------------------------------- pass timing
// Per-pass GPU timings, off by default. Enable with VOXELRT_PASS_TIMING=1 or
// rt_set_pass_timing(true). While off no CUDA events are recorded, so the
// cost is zero. The values are averages over the last ~120 rendered frames,
// in milliseconds. Multi-GPU reports the slowest device per pass, because the
// frame waits for it. `denoise` includes the tonemap. Uploads and streaming
// hitches are not part of it. The profiler synchronizes on the frame, so
// `cpu` is inflated by its own wait; compare the GPU passes against each
// other, not `cpu` against the game's frame counter.
struct RtPassTimes {
    float trace = 0.f;    // cloud cache + path trace (or OptiX / RT3 launch)
    float history = 0.f;  // temporal reprojection and history commit
    float denoise = 0.f;  // ATrous iterations and tonemap
    float present = 0.f;  // GL interop copy; 0 on the host-readback path
    float cpu = 0.f;      // wall time of rt_render, including the profiler sync
    int   frames = 0;     // samples in the average, 0 = no data yet
};
void        rt_set_pass_timing(bool on);
bool        rt_pass_timing_enabled();
RtPassTimes rt_pass_times();

// ------------------------------------------------------------- multi-GPU
int          rt_gpu_count();       // CUDA devices visible to the runtime
const char*  rt_gpu_name(int i);   // device marketing name ("" when invalid)
// Select the render strategy: mode 0 = GPU0 only, 1 = GPU1 only,
// 2 = dual split-frame (split = fraction of frame rows rendered by GPU0,
// clamped to [0.25, 0.75]). May be called before rt_init (just recorded) or
// live (reallocates every device buffer; the caller MUST re-upload the world
// afterwards). Returns the effective mode (falls back to 0 without a 2nd GPU).
int          rt_apply_gpu_config(int mode, float split);
int          rt_gpu_mode(); // effective strategy currently in use
uint64_t     rt_world_epoch(); // advances only when device world storage is recreated

// ------------------------------------------------------------- backends
// 0 = software DDA path (default), 1 = hardware ray tracing (OptiX / RT Cores)
#define RT_BACKEND_DDA   0
#define RT_BACKEND_OPTIX 1
#define RT_BACKEND_RT3   2   // VoxelRT3: cell GAS -> cluster IAS -> TLAS
int rt_set_backend(int backend);   // call before rt_init
int rt_backend();
int rt_apply_backend(int backend); // switch at runtime (rebuilds the devices)

// OptiX launch params (shared host/device layout; the device symbol MUST be
// named "launchParams"). OptixTraversableHandle is stored as uint64_t so this
// header does not pull in optix.h.
struct RtParams {
    CamParams cam;
    WorldGPU world;
    float3* accum = nullptr;
    float3* albedo = nullptr;
    float3* normal = nullptr;
    float3 camPos, camFwd, camRight, camUp;
    float  tanHalfFov;
    float  aspect;
    float  exposure;   // tonemap exposure
    float  dayTime;    // drives sun position / sky
    float  winScale;   // window block scale (1.0; reserved)
    int    width, height;
    uint64_t handle;   // OptixTraversableHandle
    uchar4*      out;         // RGBA8, row 0 = top
    float*       depth;       // per-pixel, rows bottom-first, 1 = sky
    const SphereObj* spheres;
    unsigned     numSpheres;
    const uchar4* texData;
    const int*    texOffset;
    const int*    texSize;
    int           texCount;
};

// OptiX backend implementation (rt_optix.cpp). rt_init calls rt_optix_init
// when the OptiX backend is active; rt_render / rt_pixels / rt_depth then
// delegate here.
bool rt_optix_init(int w, int h);
void rt_optix_shutdown();
// Full rebuild (window moved / resized) or incremental upload of the chunks
// edited since the last call, using the World's window mirrors.
bool rt_optix_sync(World& w);
void rt_optix_render(const CamParams& cam);
bool rt_optix_launch(const CamParams& cam,const WorldGPU& world,float3* accum,
                     float3* albedo,float3* normal,float* depth,cudaStream_t stream);
const unsigned char* rt_optix_pixels();
const float*         rt_optix_depth();

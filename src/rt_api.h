#pragma once
// Renderer API: the camera, the GPU world description, pass timing, the
// multi-GPU strategy and every rt_* entry point.
//
// Include this from the host code that actually drives the renderer. Device
// code gets the same types through renderer.h or through this header.

#include "core_types.h"
#include "atmo.h"
#include "vol_entities.h"

struct CamParams {
    float3 pos, fwd, right, up;   // window-local camera frame
    float  tanHalfFov, aspect;
    float  exposure;  // tonemap exposure (brightness)
    float  dayTime;   // seconds; drives the sun/moon and daylight
    float  animTime = 0.f; // continuous animation clock (waves, clouds, weather)
    float  windTime = 0.f; // cloud drift clock: the INTEGRAL of the wind speed
                      // over time, integrated by the host (main.cpp). The
                      // clouds move by THIS, never by animTime * speed: the
                      // wind speed changes at run time (weather blends, the
                      // WIND SPEED option) while animTime is thousands of
                      // seconds old, so the product would jump by
                      // (delta speed * animTime) and the sky would race for
                      // as long as the speed kept changing.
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
    int    lowSpec = 0;      // 0/1 low-spec route: the path ends at the first
                             // diffuse hit, ambient is a hemisphere term instead
                             // of a traced bounce, and the frame gets the bloom
                             // chain instead of the ATrous denoiser
    float  bloom = 0.f;      // bloom strength (0 = off); the low-spec profile sets it
    int    ao = 0;           // 0/1 contact occlusion sampling
    int    cloudQuality = 2; // 0 off / 1 planar / 2 volumetric (CQ_*)
    float  cloudDensity = 1.f; // cloud density multiplier
    float  cloudTowers = 0.f;  // cumulonimbus vertical development 0..1
    float  overcast = 0.f;     // sky desaturation + sun dimming 0..1
    float  fogDensity = 0.f;   // aerial fog extinction (1/m)
    int    tonemapCurve = 0; // 0 reinhard / 1 aces / 2 agx (TM_*)
    float  denoiseStrength = 1.f; // ATrous edge sigma scale
    int    denoiseRadius = 4;     // ATrous iterations (0..4)
    // How many paths the accumulator effectively averages. The denoiser
    // scales its own strength with it (see effectiveDenoiseStrength in
    // renderer.cu): a fixed filter strength puts a fixed bias on the
    // picture, and once the sampling noise has fallen below that bias every
    // further sample is paid for and then thrown away again.
    float  accumSamples = 1.f;
    // The sample count at which the filter starts to weaken, and the floor
    // of the decaying strength (0 = the picture hands back completely to the
    // raw accumulation).
    float  denoiseFalloff = 16.f;
    float  denoiseMinStrength = 0.f;
    // The filter width follows the noise of the accumulated mean when this
    // is on: a converged pixel gets a narrow filter, an aliasing edge a wide
    // one. The gain scales the measured noise, the maximum caps the width
    // against the constant one.
    float  denoiseVarianceGain = 1.f;
    float  denoiseVarianceMax = 2.f;
    unsigned rngSeed = 0;    // 0 = animated per-frame seed, else fixed
    unsigned frame;   // temporal accumulation index (1 = first sample)
    // ---- multi-GPU frame split (set by rt_render per device; do not touch)
    int    reference = 0; // test-only: brute-force traversal and original launch layout
    int    reproject = 0; // retain validated history on camera motion
    int    deterministic = 0; // Plan B: no stochastic shading, 1 spp clean frames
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
    // ---- lens & camera effects (shared by the game and the embedded engine)
    // Thin-lens depth of field: focusDist is the distance in world blocks to
    // the focal plane (perpendicular to fwd); aperture is the lens radius in
    // world blocks. aperture <= 0 or focusDist <= 0 = pinhole (disabled).
    float  focusDist = 0.f;
    float  aperture = 0.f;
    // Camera motion blur: shutter is the fraction of the previous frame
    // interval the virtual shutter stays open (0 = off, 1 = whole interval).
    // prev* is the camera pose at the previous rendered frame, in the same
    // window-local coordinates as pos/fwd/right/up. prevValid = 0 disables
    // the blur for this frame (first frame, teleport, scene reset).
    float  shutter = 0.f;
    float3 prevPos{}, prevFwd{}, prevRight{}, prevUp{};
    float  prevTanHalfFov = 0.f;
    int    prevValid = 0;
    // ---- Eclipse atmosphere & climate settings
    AtmoParams atmo{};
};

// The number of paths the accumulator effectively averages, given the
// temporal blend weight, the paths per frame and the accumulated sample
// counter.
//
//   - a hard replace (blend = 1) wrote one frame: the accumulator holds the
//     paths of that frame;
//   - a true accumulation blends with spp/N, so the accumulator holds N
//     paths;
//   - an EMA blends with a constant weight and holds about spp/weight of
//     them.
//
// The game and the benchmark both go through this, so the denoiser sees the
// same sample count in both.
inline float rt_effective_samples(float blend, float spp, float accumSamples) {
    if (blend >= 0.999f) return spp;
    if (blend <= 0.f) return accumSamples;
    const float byBlend = (1.f / blend) * spp;
    return accumSamples < byBlend ? accumSamples : byBlend;
}

// Occupancy is conservative. Coarse materials are used only for explicit LOD.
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
    // Revelation atmospheric / volumetric entities, window-local mirror.
    // volOffset shifts the centers into a backend's tracing frame (0 for
    // DDA/OptiX, windowOrigin for RT3's rebased world frame).
    const VolEntityGPU* volEntities = nullptr;
    int                 numVolEntities = 0;
    float3              volOffset{};
    int              cX, cY, cZ; // window size in chunks
    // Origin of the fine window in the same coordinate space as the ray
    // origins: (0,0,0) for the window-local CUDA / OptiX paths, the absolute
    // window origin minus the RT3 rebase for the world-anchored RT3 path.
    float3           windowOrigin{};
    const float4* cloudMap = nullptr;
    int cloudMapW = 0, cloudMapH = 0;
    // Directional clear-sky LUT: skyGradient is expensive per ray, so it is
    // baked into this map and sampled like the cloud cache.
    const float4* skyMap = nullptr;
    int skyMapW = 0, skyMapH = 0;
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
    int cloudActive = 0; // 1 when the window contains MAT_CLOUD blocks
    const uint8_t* cloudCells = nullptr; // optional window cell mirror for cloud lookup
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

// The low-spec render route. Applied on top of a camera that was already
// filled from the config: it leaves the user's settings alone in g_cfg and
// only overrides what this frame does, so switching the mode off restores the
// previous look exactly. What it changes:
//   - one deterministic sample, no temporal history and no reprojection: the
//     frame is complete as drawn, so nothing has to converge
//   - no denoiser: a deterministic frame carries no noise to remove
//   - no traced bounce (gi off, depth 1): the diffuse path ends at the first
//     hit and the shader lights it with a hemisphere ambient + cheap AO
//   - planar clouds instead of the volumetric slab
//   - the bloom pyramid instead of the ATrous pass
void               rt_apply_low_spec(CamParams& cam);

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
void rt_upload_meta_slots(const ChunkMeta* meta, const int* slots, int n);
void rt_upload_updates(const int* chunks, int n, const uint8_t* large,
                       const int32_t* subdiv, const ChunkMeta* meta,
                       const int* slots, int ns, const uint8_t* pool,
                       const uint8_t* mask);
// both LOD bands in one upload; nearCells may be null (no near band).
// distance is informational (the LOD grids trace without a radius).
void rt_upload_far(const FarBandUpload* bands, int count, float distance);
void rt_set_far_origin(int index, float3 origin); // slides one band with the window
// Whether the currently uploaded window contains pass-through cloud blocks
// (MAT_CLOUD / MK_CLOUD); the ray tracer skips the cloud volume traversal
// entirely when false.
void rt_set_cloud_active(bool on);
// Upload the window's cell mirror used for cloud-volume lookup (only needed
// when cloudActive is true; passed as nullptr to release the buffer).
void rt_upload_cloud_cells(const uint8_t* cells, int chunksX, int chunksY, int chunksZ);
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
// Revelation atmospheric/volumetric entities: absolute double positions are
// converted to window-local floats against the current window origin.
void               rt_upload_vol_entities(const VolEntityD* list, int n,
                                          double originX, double originY,
                                          double originZ);
// irradiance probe cache: upload the whole window grid or just the given
// window chunk slots; rt_read_probes pulls the GPU-accumulated sums back
// (used to persist probe progress across a window slide)
void               rt_upload_probes(const float4* data, int chunkCount,
                                    const int* slots = nullptr, int n = 0);
// zero a sparse list of window-chunk probe slots in one device pass;
// used when a sliding chunk slot is cleared (much cheaper than one
// H2D copy per chunk)
void               rt_clear_probes(const int* slots, int n);
// zero the whole device probe cache (daylight reset) without a
// 256 MB host->device copy
void               rt_reset_probes();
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
// The identifiers and names live in backend.h so the UI can use them
// without pulling this header.
#include "backend.h"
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
    float3* accumVar = nullptr;  // the mean of the squared radiance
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
                     float3* accumVar,float3* albedo,float3* normal,float* depth,
                     cudaStream_t stream);
const unsigned char* rt_optix_pixels();
const float*         rt_optix_depth();

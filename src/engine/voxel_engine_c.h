#pragma once
// Embeddable real-time voxel rendering engine - stable C ABI.
//
// A host (C++/C/Python/Rust/...) links libvoxel_engine and drives a headless
// path tracer without any window, OpenGL context or game loop. The engine owns
// the CUDA renderer, a camera-centred World and the streaming policy; the
// host only pushes a camera/time and consumes RGBA8 frames.
//
// Threading model:
//   * one engine per process (the renderer keeps process-global GPU state);
//   * synchronous use: call voxel_engine_render() from your render thread and
//     read voxel_engine_frame_rgba() before the next render;
//   * asynchronous use: voxel_engine_start_async() starts a render thread and
//     invokes a callback for every frame; camera/time/quality setters are
//     thread-safe and take effect on the next frame. A host that wants to
//     upload the frame in its own GL/UI thread should either render
//     synchronously or use the callback to copy into a host-owned buffer.
//   * load_scene / resize / warmup / destroy and GL-buffer registration must
//     not race an active async stream: stop async mode first. set_block() is
//     serialized against rendering and may be called while async is running.

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(VOXEL_ENGINE_BUILD)
#    define VOXEL_ENGINE_API __declspec(dllexport)
#  else
#    define VOXEL_ENGINE_API __declspec(dllimport)
#  endif
#else
#  define VOXEL_ENGINE_API __attribute__((visibility("default")))
#endif

#define VOXEL_ENGINE_ABI_VERSION 2

typedef struct VoxelEngine VoxelEngine;

// Scene kinds for voxel_engine_load_scene().
enum VoxelEngineSceneKind {
    VOXEL_ENGINE_SCENE_PROCEDURAL = 0, // infinite procedural terrain
    VOXEL_ENGINE_SCENE_VOID       = 1, // empty world (no terrain)
    VOXEL_ENGINE_SCENE_DEMO       = 2, // procedural terrain + demo structures
    VOXEL_ENGINE_SCENE_SAVE       = 3  // saves/<name>/ from the game save format
};

enum VoxelEngineQuality {
    VOXEL_ENGINE_QUALITY_REALTIME = 0, // deterministic 1 spp low-spec route
    VOXEL_ENGINE_QUALITY_BALANCED = 1, // 1 spp + denoise/GI + temporal history
    VOXEL_ENGINE_QUALITY_QUALITY  = 2  // multi-spp progressive accumulation
};

enum VoxelEngineBackend {
    VOXEL_ENGINE_BACKEND_DDA   = 0, // CUDA DDA path (works on any CUDA GPU)
    VOXEL_ENGINE_BACKEND_OPTIX = 1, // OptiX per-chunk BLAS/TLAS
    VOXEL_ENGINE_BACKEND_RT3   = 2  // VoxelRT3 cell GAS / cluster IAS
};

enum VoxelEngineTonemap {
    VOXEL_ENGINE_TONEMAP_REINHARD = 0,
    VOXEL_ENGINE_TONEMAP_ACES     = 1,
    VOXEL_ENGINE_TONEMAP_AGX      = 2
};

typedef struct VoxelEngineConfig {
    int abi_version;              // set to VOXEL_ENGINE_ABI_VERSION
    int width, height;            // output frame size in pixels
    int render_distance_chunks;   // cubic window edge in chunks (8..128)
    int window_chunks_x;          // optional rectangular window; 0 = cubic
    int window_chunks_y;
    int window_chunks_z;
    int lod_enabled;              // far LOD bands / distance proxies
    int lod_start_chunks;
    int far_lod_radius_chunks;    // outer radius in chunks (0 disables LOD)
    int subdiv_pool_slots;        // sub-grid pool capacity (32768..524288)
    int backend;                  // VoxelEngineBackend
    int gpu_mode;                 // 0 GPU0, 1 GPU1, 2 dual split-frame
    float gpu_split;              // dual split fraction [0.25,0.75]
    int quality;                  // VoxelEngineQuality
    int visible_only_streaming;   // 1: park chunks outside the camera frustum
    int history_reprojection;     // temporal reprojection (balanced/quality)
    int light_cache;              // stable-light irradiance probe cache
    float trace_distance;         // ray budget in blocks (<=0 = quality default)
    float fov_deg;                // vertical field of view, degrees
    float exposure;               // tonemap exposure (1.0 neutral)
    float contrast;               // tonemap contrast (1.0 neutral)
    float day_time;               // world clock in seconds (210 = morning)
    float anim_time;              // initial wave/cloud animation clock
    int animate_time;             // 1: advance anim_time with wall time
    float day_time_speed;         // world-clock multiplier (0 = frozen)
    int cloud_quality;            // 0 off, 1 planar, 2 volumetric
    float cloud_density;
    float fog_density;
    int tonemap_curve;            // VoxelEngineTonemap
    int max_fps;                  // async pacing; 0 = unlimited
    // ---- lens & camera effects
    float lens_zoom;              // optical zoom multiplier (FOV / lens_zoom; 1 = normal)
    int dof_enabled;              // 1: thin-lens depth of field
    float dof_aperture;           // lens radius in blocks (larger = stronger bokeh)
    float dof_focus_distance;     // focal plane distance in blocks (<=0 = auto focus)
    float motion_blur_shutter;    // shutter fraction of frame interval [0..1] (0 = off)
} VoxelEngineConfig;

typedef struct VoxelEngineStats {
    int width, height;
    uint64_t frame_serial;
    double last_frame_ms;
    double last_warmup_ms;
    int backend;                  // effective backend
    int scene_kind;
    int loaded_chunks;            // chunks in the World CPU cache
    size_t stream_queue;          // visible chunks still streaming in
    size_t deferred_chunks;       // non-visible chunks parked by visible-only mode
    uint64_t render_version;      // bumps on uploads / scene changes
    double pass_trace_ms;
    double pass_history_ms;
    double pass_denoise_ms;
    double pass_present_ms;
    int passes_valid;             // pass timings collected
} VoxelEngineStats;

typedef void (*VoxelEngineFrameCallback)(void* user,
                                         const unsigned char* rgba,
                                         int width, int height,
                                         uint64_t serial,
                                         double timestamp_seconds);

// ---------------------------------------------------------------- lifecycle
VOXEL_ENGINE_API VoxelEngineConfig voxel_engine_config_default(void);

VOXEL_ENGINE_API VoxelEngine* voxel_engine_create(const VoxelEngineConfig* cfg);
VOXEL_ENGINE_API void voxel_engine_destroy(VoxelEngine* engine);
VOXEL_ENGINE_API int voxel_engine_abi_version(void);

// Successful scene load returns 1, failure 0 (details on stderr). `scene_name`
// is used only for VOXEL_ENGINE_SCENE_SAVE and must name a scene under the
// process working directory's saves/ folder (same layout as the game).
VOXEL_ENGINE_API int voxel_engine_load_scene(VoxelEngine* engine,
                                             int scene_kind,
                                             const char* scene_name);

// ---------------------------------------------------------------- camera/time
// Absolute block coordinates. fov_deg <= 0 keeps the current field of view.
VOXEL_ENGINE_API void voxel_engine_set_camera_lookat(VoxelEngine* engine,
                                                     double px, double py, double pz,
                                                     double tx, double ty, double tz,
                                                     float fov_deg);
VOXEL_ENGINE_API void voxel_engine_set_camera_yaw_pitch(VoxelEngine* engine,
                                                        double px, double py, double pz,
                                                        float yaw_rad, float pitch_rad,
                                                        float fov_deg);
VOXEL_ENGINE_API void voxel_engine_get_camera(VoxelEngine* engine,
                                              double* pos_xyz,
                                              double* target_xyz,
                                              float* fov_deg);
VOXEL_ENGINE_API void voxel_engine_set_fov(VoxelEngine* engine, float fov_deg);
VOXEL_ENGINE_API void voxel_engine_set_time(VoxelEngine* engine,
                                            float day_time, float anim_time);
VOXEL_ENGINE_API void voxel_engine_set_animate_time(VoxelEngine* engine, int on,
                                                    float day_time_speed);
VOXEL_ENGINE_API void voxel_engine_set_exposure(VoxelEngine* engine,
                                                float exposure, float contrast);
VOXEL_ENGINE_API void voxel_engine_set_quality(VoxelEngine* engine, int quality);
VOXEL_ENGINE_API void voxel_engine_set_visible_only_streaming(VoxelEngine* engine,
                                                              int on);
VOXEL_ENGINE_API void voxel_engine_set_atmosphere(VoxelEngine* engine,
                                                  int cloud_quality,
                                                  float cloud_density,
                                                  float fog_density);

// ---------------------------------------------------------------- lens effects
// Optical zoom multiplies the field of view (fov / zoom; >1 zooms in).
VOXEL_ENGINE_API void voxel_engine_set_zoom(VoxelEngine* engine, float zoom);
// Thin-lens depth of field. aperture is the lens radius in world blocks;
// focus_distance <= 0 auto-focuses on the center view ray.
VOXEL_ENGINE_API void voxel_engine_set_lens(VoxelEngine* engine,
                                            int dof_enabled,
                                            float aperture,
                                            float focus_distance);
// Camera motion blur across the previous frame interval (0 = off, 1 = full).
VOXEL_ENGINE_API void voxel_engine_set_motion_blur(VoxelEngine* engine,
                                                   float shutter);
VOXEL_ENGINE_API void voxel_engine_get_lens(VoxelEngine* engine,
                                            float* out_zoom,
                                            int* out_dof_enabled,
                                            float* out_aperture,
                                            float* out_focus_distance,
                                            float* out_shutter);

// ---------------------------------------------------------------- rendering
// Render one frame synchronously (does not start a thread).
VOXEL_ENGINE_API int voxel_engine_render(VoxelEngine* engine);

// Advance the streaming window without waiting for a full 60 Hz frame. Loops
// syncGPU(true) until the frustum-visible stream queue drains or budget_ms
// expires. Returns 1 when the visible queue is empty.
VOXEL_ENGINE_API int voxel_engine_warmup(VoxelEngine* engine, double budget_ms);

// Frame from the last synchronous render, valid until the next render call.
// RGBA8, row 0 = top, tightly packed (width * height * 4 bytes).
VOXEL_ENGINE_API const unsigned char* voxel_engine_frame_rgba(VoxelEngine* engine);
VOXEL_ENGINE_API const float* voxel_engine_depth(VoxelEngine* engine);
VOXEL_ENGINE_API int voxel_engine_width(VoxelEngine* engine);
VOXEL_ENGINE_API int voxel_engine_height(VoxelEngine* engine);
VOXEL_ENGINE_API uint64_t voxel_engine_frame_serial(VoxelEngine* engine);
VOXEL_ENGINE_API double voxel_engine_last_frame_ms(VoxelEngine* engine);
VOXEL_ENGINE_API int voxel_engine_resize(VoxelEngine* engine,
                                         int width, int height);

// ---------------------------------------------------------------- async mode
// Starts a dedicated render thread. `callback` runs ON that thread for every
// frame with the RGBA8 buffer; the pointer is valid during the callback only.
// Stop it (join) with voxel_engine_stop_async() before destroying or loading a
// new scene. Returns 1 on success.
VOXEL_ENGINE_API int voxel_engine_start_async(VoxelEngine* engine,
                                              VoxelEngineFrameCallback callback,
                                              void* user,
                                              int max_fps);
VOXEL_ENGINE_API void voxel_engine_stop_async(VoxelEngine* engine);

// Copy the most recent async/sync frame into a host buffer. `dst` must have
// capacity bytes; returns bytes written (0 when no frame is available yet or
// the buffer is too small). Thread-safe.
VOXEL_ENGINE_API size_t voxel_engine_copy_latest_frame(VoxelEngine* engine,
                                                       unsigned char* dst,
                                                       size_t capacity,
                                                       int* out_width,
                                                       int* out_height,
                                                       uint64_t* out_serial);

// ---------------------------------------------------------------- world edits
// Absolute block coordinates. Material id 0 clears the block. Returns 1 when
// the edit was accepted. Not journalled to saves (engine edits are in-memory).
VOXEL_ENGINE_API int voxel_engine_set_block(VoxelEngine* engine,
                                            int64_t x, int64_t y, int64_t z,
                                            int material_id);
VOXEL_ENGINE_API int voxel_engine_material_id(const char* name);
VOXEL_ENGINE_API int voxel_engine_material_count(void);
VOXEL_ENGINE_API const char* voxel_engine_material_name(int material_id);

// ---------------------------------------------------------------- stats / gl
VOXEL_ENGINE_API void voxel_engine_get_stats(VoxelEngine* engine,
                                             VoxelEngineStats* out);
VOXEL_ENGINE_API const char* voxel_engine_backend_name(VoxelEngine* engine);

// Optional zero-copy presentation: wrap the engine around host OpenGL color /
// depth buffer objects (CUDA-GL interop). Must be called with the GL context
// current; unregister before destroying or resizing. In this mode the renderer
// writes straight to the GL buffers and no host RGBA callback frame is
// produced.
VOXEL_ENGINE_API int voxel_engine_register_gl_buffers(VoxelEngine* engine,
                                                      unsigned color_buffer,
                                                      unsigned depth_buffer);
VOXEL_ENGINE_API void voxel_engine_unregister_gl_buffers(VoxelEngine* engine);
VOXEL_ENGINE_API int voxel_engine_gl_active(VoxelEngine* engine);

#ifdef __cplusplus
} // extern "C"
#endif

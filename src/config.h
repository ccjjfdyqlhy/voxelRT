#pragma once
// Persistent configuration (config.cfg): graphics options + key bindings.
// Saved immediately whenever an option is changed.

// bindable actions (order is stable; used in config file)
enum Action {
    ACT_FORWARD = 0,
    ACT_BACK,
    ACT_LEFT,
    ACT_RIGHT,
    ACT_JUMP,
    ACT_SPRINT,
    ACT_FLYUP,
    ACT_FLYDOWN,
    ACT_FLY,
    ACT_CATALOG,
    ACT_CLEARSLOT,
    ACT_ZOOM,
    ACT_TOOL,     // cycle the edit tool (single / brush / define)
    ACT_COUNT
};

// render quality presets (config file + options UI)
enum RenderPreset {
    RP_LOW = 0,
    RP_MEDIUM,
    RP_HIGH,   // default
    RP_XHIGH,
    RP_MAX,
    RP_ULTRA,
    RP_CUSTOM, // auto: any manual option override
    RP_COUNT
};

// temporal filtering strategies
enum RenderTemporal {
    TEMP_CLASSIC = 0, // original: EMA 0.12 while time flows, 1/N accumulate
                      // when paused; never fully converges while moving
    TEMP_FAST,        // burst accumulation + small EMA + optional freeze
    TEMP_COUNT
};

// cloud rendering quality (renderer tab)
enum CloudQuality {
    CQ_OFF = 0,    // no clouds (fastest)
    CQ_PLANAR,     // planar cirrus layer only
    CQ_VOLUME,     // volumetric cloud slab (default)
    CQ_COUNT
};

// tonemapping operator (renderer tab)
enum TonemapCurve {
    TM_REINHARD = 0, // original exponential soft-clip (default)
    TM_ACES,         // ACES filmic fit
    TM_AGX,          // AgX minimal look
    TM_COUNT
};

// Config is grouped to match the Options UI tabs:
//   Graphics tab - display & appearance (camera, tonemap, render window, UI)
//   Renderer tab - path-tracing pipeline (preset, samples, ray budget,
//                  temporal filtering, denoising)
//   Keybind tab  - bind[] (see Action)
struct Config {
    // ---- Graphics (display & appearance)
    float fov;              // camera field of view (degrees)
    float brightness;       // tonemap exposure multiplier
    float contrast;         // tonemap contrast (1 = neutral)
    float renderScale;      // internal render resolution scale (the ceiling of
                            // the adaptive resolution)
    float resMultiplier;    // manual internal resolution multiplier; only used
                            // while adaptiveRes is off (its own key so toggling
                            // the adaptive mode restores the manual setting)
    float renderDistChunks; // the render window: world window size in chunks
                            // (8 blocks each) that the GPU sees around the player
    float lodStartChunks;   // full detail radius, then 2/4-unit chunk LOD
    float farDistChunks;    // outer coarse radius (0 disables all LOD)
    int   lodEnabled;       // master switch for the whole LOD system: off keeps
                            // farDistChunks so turning it back on restores the
                            // configured radius
    float subdivPoolSlots;  // sub-grid pool capacity in slots (one 512-byte
                            // sub-grid each); powers of two, 32768..524288
    int historyReprojection;
    int cloudCache;         // optional angular cloud cache
    int lightCache;         // 0/1 stable-light (irradiance probe) cache
    float timeSpeed;        // day/night cycle speed multiplier
    int   maxFps;           // frame cap: 0 = unlimited, else 24..300
    int   vsync;            // 0 = off (frame pacer owns timing), 1 = on
    int   renderBackend;    // 0 = CUDA DDA, 1 = OptiX per chunk, 2 = RT3 cells
    int   adaptiveRes;      // 1 = scale the internal resolution to hold the fps
    // ---- Overlay (screen-space crosshair + world-space outlines/previews)
    int   crosshairEnabled;    // 0/1 draw the center crosshair
    float crosshairSize;       // crosshair pixel size
    float crosshairBrightness; // 0..1 crosshair colour scale
    float crosshairOpacity;    // 0..1 crosshair alpha
    int   outlineEnabled;      // 0/1 draw the aimed-voxel outline
    float outlineThickness;    // voxel outline line width (px)
    float outlineBrightness;   // 0..1 outline colour scale
    float outlineOpacity;      // 0..1 outline alpha
    int   previewEnabled;      // 0/1 draw the placement preview ghost
    float previewThickness;    // preview wire border width (px)
    float previewBrightness;   // 0..1 preview colour scale
    float previewOpacity;      // 0..1 preview fill alpha
    // ---- Renderer (path-tracing pipeline)
    int   renderPreset;     // RenderPreset
    int   renderSamples;    // paths per pixel per frame
    float traceDist;        // GPU ray trace distance (blocks)
    int   renderBounces;    // max path bounce depth (>= 1)
    int   shadowsEnabled;   // 0/1 sun shadow rays
    int   giEnabled;        // 0/1 indirect ambient light
    int   aoEnabled;        // 0/1 contact occlusion sampling
    int   cloudQuality;     // CloudQuality
    float cloudDensity;     // cloud density multiplier (0.2..1.6)
    float windSpeed;        // cloud wind speed multiplier (0..3)
    int   tonemapCurve;     // TonemapCurve
    float denoiseStrength;  // ATrous edge sigma scale (0.4..2)
    int   denoiseRadius;    // ATrous iterations (0..4)
    unsigned rngSeed;       // 0 = animated per-frame seed, else fixed
    float maxAccumFrames;   // caps the effective accumulated sample count
                            // (230 = optimal; noise grows past it)
    int   renderTemporal;   // RenderTemporal
    int   renderDenoise;    // 0/1 ATrous edge-aware denoiser
    int   renderBurst;      // burst samples before EMA (TEMP_FAST); 0 = off
    int   renderFreeze;     // 0/1 freeze frame when converged (TEMP_FAST)
    // ---- Infra (hardware / multi-GPU strategy)
    int   gpuMode;          // 0 = single GPU0, 1 = single GPU1, 2 = dual split
    float gpuSplit;         // dual: fraction of frame rows rendered by GPU0
    // ---- Keybind
    int   bind[ACT_COUNT];  // X11 keysyms
};

// ---------------------------------------------------------------------------
// Implemented render options (config.cfg keys; see config.cpp):
//   render_preset, render_samples, trace_distance, render_bounces,
//   shadows_enabled, gi_enabled, ao_enabled, cloud_quality, cloud_density,
//   wind_speed, tonemap_curve, denoise_strength, denoise_radius, rng_seed,
//   max_accum_frames, render_temporal, render_denoise, render_burst,
//   render_freeze, gpu_mode, gpu_split, max_fps, render_backend

// Frame cap presets, in the order the Graphics tab cycles through them.
// 0 means "no cap". The list always ends at 24 so the UI can step down.
extern const int  kMaxFpsOptions[];
extern const int  kMaxFpsCount;
int maxFpsNext(int current, int dir);   // cycle the cap list (+1 / -1)
//
// Future render options (candidates, not implemented yet. Many already have
// matching GLSL reference shaders under shader/.)
//
//   Renderer tab:
//     render_bounces_gi       separate bounce budget for indirect light
//     atmosphere_steps        atmospheric scattering integration steps
//     clouds_step_count       volumetric cloud march steps (quality tiers)
//     gi_bounces              true multi-bounce global illumination
//     reflections_depth       specular recursion limit (reflection.glsl)
//     refraction_depth        refraction recursion limit (refraction.glsl)
//     water_waves             water wave animation (water/waves.glsl)
//     water_fog               water depth fog (water/water_fog.glsl)
//     rain_enabled            rain streaks / splash (surface/rain.glsl)
//     parallax_enabled        parallax occlusion mapping (surface/parallax.glsl)
//     dof_enabled, dof_focus  depth of field (post/dof.glsl)
//     motion_blur_enabled     camera motion blur (post/motion_blur.glsl)
//     aurora_enabled          night aurora (atmosphere/aurora.glsl)
//
//   Graphics tab:
//     vsync, frame_limit      present rate control
//     fullscreen, borderless  window mode
//     window_width, window_height   window resolution
//     hud_scale               HUD / text scale
//     crosshair_style         crosshair shape
// ---------------------------------------------------------------------------

extern Config g_cfg;

void config_load();    // load config.cfg (defaults when missing)
void config_save();    // rewrite config.cfg with current values
const char* actionName(int a);

// apply a preset's values to the render options (also sets renderPreset)
void renderPresetApply(int p);
const char* renderPresetName(int p);
const char* renderTemporalName(int t);
const char* cloudQualityName(int q);
const char* tonemapCurveName(int t);

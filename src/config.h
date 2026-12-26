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
    float lensZoom;         // optical zoom multiplier (FOV / lensZoom; >1 zooms in)
    int   dofEnabled;       // 0/1 thin-lens depth of field
    float dofAperture;      // lens radius in blocks (larger = stronger bokeh)
    float dofFocus;         // focus distance in blocks (0 = auto focus at center)
    int   motionBlurEnabled; // 0/1 camera motion blur
    float motionBlurShutter; // shutter fraction of the previous frame [0..1]
    float brightness;       // tonemap exposure multiplier
    float contrast;         // tonemap contrast (1 = neutral)
    float renderScale;      // internal render resolution scale (the ceiling of
                            // the adaptive resolution)
    float resMultiplier;    // manual internal resolution multiplier; only used
                            // while adaptiveRes is off (its own key so toggling
                            // the adaptive mode restores the manual setting)
    float renderDistChunks; // the render window: world window size in chunks
                            // (8 blocks each) that the GPU sees around the player
    float windowChunksX;    // optional rectangular render window (chunks per
    float windowChunksY;    // axis); 0 on every axis keeps the cubic window
    float windowChunksZ;    // that renderDistChunks describes
    float weatherLock;      // -1 = the biome picks the weather, 0..6 pins it
                            // (0 = clear, 3 = rain, ...) so a scene keeps the
                            // sky it was rendered with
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
    // ---- Menu background (Interface tab)
    int   menuMode;           // 0 = ray-traced sandbox, 1 = image slideshow
    float slideshowSeconds;   // seconds per slideshow image
    int   slideshowRandom;    // 0 = sequential, 1 = random order
    // ---- Renderer (path-tracing pipeline)
    int   renderPreset;     // RenderPreset
    int   lowSpec;          // 0/1 low-spec route: no path-traced GI, hemisphere
                            // ambient + cheap AO + bloom (see main.cpp)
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
    float denoiseFalloff;   // samples at which the filter starts to weaken
    float denoiseMinStrength; // floor of the decaying filter strength
    float denoiseVarianceGain; // the filter width follows the measured noise
    float denoiseVarianceMax;  // cap of that width against the constant one
    unsigned rngSeed;       // 0 = animated per-frame seed, else fixed
    float maxAccumFrames;   // caps the effective accumulated sample count
                            // (230 = optimal; noise grows past it)
    int   renderTemporal;   // RenderTemporal
    int   renderDenoise;    // 0/1 ATrous edge-aware denoiser
    int   renderBurst;      // burst samples before EMA (TEMP_FAST); 0 = off
    int   renderFreeze;     // 0/1 freeze frame when converged (TEMP_FAST)
    int   cleanMode;        // 0/1 Plan B: deterministic 1-spp frames
    // ---- Atmosphere (Eclipse port, Atmosphere tab)
    int   atmoModel;             // 0 = Classic, 1 = Eclipse (default)
    float atmoSkyBrightness;     // 0.2..4.0
    float atmoRayleighR;         // 0.0..12.0 (default 5.8)
    float atmoRayleighG;         // 0.0..12.0 (default 1.35)
    float atmoRayleighB;         // 0.0..12.0 (default 3.31)
    float atmoMieR;              // 0.0..12.0 (default 3.0)
    float atmoMieG;              // 0.0..12.0 (default 3.0)
    float atmoMieB;              // 0.0..12.0 (default 3.0)
    float atmoMieGPhase;         // 0.0..0.98 (default 0.80)
    int   atmoSkyGround;         // 0/1 darken ground hemisphere
    int   atmoSkySteps;          // 4..24 integration steps
    float atmoSunTemp;           // 1500..12000 K (default 6300)
    float atmoSunSize;           // 0.2..5.0 (default 1.0)
    float atmoMoonTemp;          // 2000..15000 K (default 8000)
    float atmoMoonSize;          // 0.2..5.0 (default 1.0)
    int   atmoCustomMoon;        // 0/1 tilted independent moon orbit + eclipse
    float atmoMoonTilt;          // -45..45 deg (default 14)
    float atmoMoonLat;           // -89..89 deg (default 40)
    float atmoMoonOffset;        // 0..1 cycle offset (default 0.042)
    int   atmoRealMoon;          // 0/1 craters + lunar phases
    int   atmoStarMode;          // 0 Off / 1 Classic / 2 Blackbody Starbox
    float atmoStarsAmount;       // 0.2..3.0
    float atmoStarsBrightness;   // 0.0..5.0
    int   atmoAuroraMode;        // 0 Off / 1 Cold Biomes / 2 Always
    float atmoAuroraBrightness;  // 0.0..5.0
    float atmoAuroraR;           // -3.0..5.0
    float atmoAuroraG;           // -3.0..5.0
    float atmoAuroraB;           // -3.0..5.0
    int   atmoAuroraMoonFade;    // 0/1
    int   atmoAuroraSamples;     // 6..24
    int   atmoCloudPhase;        // 0 HG / 1 CS / 2 HG-Draine
    float atmoCloudShadows;      // 0.0..1.0
    int   atmoCloudL0;           // 0/1 small cumulus
    float atmoCloudL0Cov;        // 0.0..2.0
    float atmoCloudL0Height;     // 80..500
    float atmoCloudL0Tall;       // 10..200
    float atmoCloudL0Scale;      // 0.2..3.0
    int   atmoCloudL1;           // 0/1 large cumulus
    float atmoCloudL1Cov;        // 0.0..2.0
    float atmoCloudL1Height;     // 120..800
    float atmoCloudL1Tall;       // 20..300
    int   atmoCloudL2;           // 0/1 altostratus
    float atmoCloudL2Cov;        // 0.0..2.0
    float atmoCloudL2Height;     // 200..1200
    int   atmoCloudL3;           // 0/1 cirrus
    float atmoCloudL3Cov;        // 0.0..1.0
    float atmoCloudL3Height;     // 300..2000
    int   atmoCumulonimbus;      // 0 Off / 1 Weather / 2 Always
    int   atmoLightning;         // 0/1 internal cloud lightning
    float atmoLightningBright;   // 0.0..3.0
    int   atmoVlFog;             // 0/1 volumetric fog & light shafts
    float atmoHaze;              // 0.0..5.0 atmospheric haze
    int   atmoTodFog;            // 0/1 time-of-day fog
    float atmoTodFogMult;        // 0.0..5.0
    float atmoFogHeight;         // -64..200
    float atmoFogMorning;        // 0.0..1.0
    float atmoFogNoon;           // 0.0..1.0
    float atmoFogEvening;        // 0.0..1.0
    float atmoFogNight;          // 0.0..1.0
    float atmoFogRain;           // 0.0..1.0
    float atmoFogMieR;           // 0.0..12.0
    float atmoFogMieG;           // 0.0..12.0
    float atmoFogMieB;           // 0.0..12.0
    int   atmoRainbowMode;       // 0 Off / 1 After Rain / 2 Always
    float atmoRainbowBright;     // 0.0..3.0
    float atmoRainbowDist;       // 50..1000
    // ---- Revelation Shaders (temp/shaders) atmosphere/fog tuning
    float atmoRevTurbidity;      // 0..5, Preetham aerosol turbidity
    float atmoRevThickness;      // 10000..200000, atmosphere shell thickness (m)
    float atmoRevFogMie;         // 0..10, volumetric fog Mie density
    float atmoRevFogRayleigh;    // 0..10, volumetric fog Rayleigh density
    float atmoRevFogRainMult;    // 0..10, rain Mie density multiplier
    int   atmoRevFogSteps;       // 2..32, volumetric fog march samples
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
void config_set_path(const char* path); // tests: use an alternate file
const char* actionName(int a);

// apply a preset's values to the render options (also sets renderPreset)
void renderPresetApply(int p);
const char* renderPresetName(int p);
const char* renderTemporalName(int t);
const char* cloudQualityName(int q);
const char* tonemapCurveName(int t);
void atmoResetDefaults();
const char* atmoModelName(int m);
const char* starModeName(int m);
const char* auroraModeName(int m);
const char* cloudPhaseName(int m);
const char* cumulonimbusModeName(int m);
const char* rainbowModeName(int m);


#include "config.h"
#include "materials.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <X11/keysym.h>

Config g_cfg;

// Frame cap presets shown in Graphics > MAX FPS: unlimited, then 300 down
// to 24 (the order the UI steps through).
const int kMaxFpsOptions[] = { 0, 300, 240, 180, 144, 120, 90, 75, 60, 50,
                               45, 40, 36, 30, 27, 24 };
const int kMaxFpsCount = (int)(sizeof(kMaxFpsOptions) / sizeof(kMaxFpsOptions[0]));

int maxFpsNext(int current, int dir) {
    int idx = 0;
    for (int i = 0; i < kMaxFpsCount; ++i)
        if (kMaxFpsOptions[i] == current) { idx = i; break; }
    idx += dir > 0 ? 1 : -1;
    if (idx < 0) idx = kMaxFpsCount - 1;
    if (idx >= kMaxFpsCount) idx = 0;
    return kMaxFpsOptions[idx];
}


namespace {

const char* CONFIG_FILE = "config.cfg";

const char* ACTION_NAMES[ACT_COUNT] = {
    "MOVE FORWARD", "MOVE BACK", "MOVE LEFT", "MOVE RIGHT",
    "JUMP", "SPRINT", "FLY UP", "FLY DOWN",
    "TOGGLE FLY", "ITEM CATALOG", "CLEAR SLOT", "ZOOM (HOLD)",
    "SWITCH TOOL",
};

// config file keys for bindings (same order as Action)
const char* BIND_KEYS[ACT_COUNT] = {
    "bind_forward", "bind_back", "bind_left", "bind_right",
    "bind_jump", "bind_sprint", "bind_flyup", "bind_flydown",
    "bind_fly", "bind_catalog", "bind_clearslot", "bind_zoom",
    "bind_tool",
};

// render quality presets (RP_LOW..RP_ULTRA): spp, denoise, temporal, burst, freeze
struct PresetDef { int spp, denoise, temporal, burst, freeze; };

const PresetDef PRESETS[RP_CUSTOM] = {
    { 1,  0, TEMP_FAST,    64,  0 }, // LOW    - fast & dirty
    { 1,  0, TEMP_CLASSIC,  0,  0 }, // MEDIUM - the original scheme
    { 4,  1, TEMP_FAST,   256,  1 }, // HIGH   - default
    { 6,  1, TEMP_FAST,   256,  1 }, // XHIGH
    { 8,  1, TEMP_FAST,   256,  1 }, // MAX    - the current scheme
    { 16, 1, TEMP_FAST,   512,  1 }, // ULTRA
};

void setDefaults() {
    // ---- Graphics
    g_cfg.fov = 70.f;
    g_cfg.brightness = 1.0f;
    g_cfg.contrast = 1.0f;
    g_cfg.renderScale = 1.0f;
    g_cfg.resMultiplier = 1.0f; // manual multiplier (adaptive off)
    g_cfg.renderDistChunks = 32.f; // render window (chunks)
    g_cfg.lodStartChunks=12.f;g_cfg.farDistChunks=96.f;g_cfg.lodEnabled=1;
    g_cfg.subdivPoolSlots=262144.f; // 128 MB of sub-grids per copy (GPU+host)
    g_cfg.historyReprojection=1;g_cfg.cloudCache=0;
    g_cfg.lightCache=1;
    g_cfg.timeSpeed = 4.0f;
    g_cfg.maxFps = 0;          // unlimited by default
    g_cfg.vsync = 0;           // off: the frame pacer keeps 30/60 from halving
    g_cfg.renderBackend = 0;   // CUDA DDA, the safe default
    g_cfg.adaptiveRes = 1;     // keep the frame rate smooth on heavy settings
    // ---- Overlay
    g_cfg.crosshairEnabled = 1;
    g_cfg.crosshairSize = 14.f;
    g_cfg.crosshairBrightness = 1.0f;
    g_cfg.crosshairOpacity = 1.0f;
    g_cfg.outlineEnabled = 1;
    g_cfg.outlineThickness = 2.0f; // was cursor_thickness in older configs
    g_cfg.outlineBrightness = 1.0f;
    g_cfg.outlineOpacity = 1.0f;
    g_cfg.previewEnabled = 1;
    g_cfg.previewThickness = 2.0f;
    g_cfg.previewBrightness = 1.0f;
    g_cfg.previewOpacity = 0.25f;
    // ---- Renderer
    renderPresetApply(RP_HIGH); // sets all render options to the default preset
    g_cfg.traceDist = 256.f;
    g_cfg.renderBounces = 6;    // matches the original 7-step path loop
    g_cfg.shadowsEnabled = 1;
    g_cfg.giEnabled = 1;
    g_cfg.aoEnabled = 0;        // off by default: new effect
    g_cfg.cloudQuality = CQ_VOLUME; // original behaviour
    g_cfg.cloudDensity = 1.0f;
    g_cfg.windSpeed = 1.0f;
    g_cfg.tonemapCurve = TM_REINHARD; // original tonemap
    g_cfg.denoiseStrength = 1.0f;
    g_cfg.denoiseRadius = 4;    // original: 4 ATrous iterations
    g_cfg.rngSeed = 0;          // 0 = animated per-frame seed
    g_cfg.maxAccumFrames = 230.f; // empirical sweet spot: noise grows past 230
    atmoResetDefaults();
    // ---- Infra
    g_cfg.gpuMode = 0;            // single GPU0 (dual = split-frame)
    g_cfg.gpuSplit = 0.5f;        // dual: GPU0 renders the top half
    g_cfg.bind[ACT_FORWARD]   = XK_w;
    g_cfg.bind[ACT_BACK]      = XK_s;
    g_cfg.bind[ACT_LEFT]      = XK_a;
    g_cfg.bind[ACT_RIGHT]     = XK_d;
    g_cfg.bind[ACT_JUMP]      = XK_space;
    g_cfg.bind[ACT_SPRINT]    = XK_Shift_L;
    g_cfg.bind[ACT_FLYUP]     = XK_space;
    g_cfg.bind[ACT_FLYDOWN]   = XK_c;
    g_cfg.bind[ACT_FLY]       = XK_f;
    g_cfg.bind[ACT_CATALOG]   = XK_e;
    g_cfg.bind[ACT_CLEARSLOT] = XK_x;
    g_cfg.bind[ACT_ZOOM]      = XK_v;
    g_cfg.bind[ACT_TOOL]      = XK_Tab;
}

void applyPair(const char* k, double v) {
    // ---- Graphics
    if (!strcmp(k, "fov"))               g_cfg.fov = (float)v;
    else if (!strcmp(k, "brightness"))   g_cfg.brightness = (float)v;
    else if (!strcmp(k, "contrast"))     g_cfg.contrast = (float)v;
    else if (!strcmp(k, "render_scale")) g_cfg.renderScale = (float)v;
    else if (!strcmp(k, "resolution_multiplier")) g_cfg.resMultiplier = (float)v;
    else if (!strcmp(k, "render_distance")) g_cfg.renderDistChunks = (float)v;
    else if(!strcmp(k,"lod_start_chunks"))g_cfg.lodStartChunks=(float)v;
    else if(!strcmp(k,"far_lod_radius"))g_cfg.farDistChunks=(float)v;
    else if(!strcmp(k,"lod_enabled"))g_cfg.lodEnabled=(int)v;
    else if(!strcmp(k,"subdiv_pool_slots"))g_cfg.subdivPoolSlots=(float)v;
    else if(!strcmp(k,"history_reprojection"))g_cfg.historyReprojection=(int)v;
    else if(!strcmp(k,"cloud_cache"))g_cfg.cloudCache=(int)v;
    else if(!strcmp(k,"light_cache"))g_cfg.lightCache=(int)v;
    else if (!strcmp(k, "time_speed"))   g_cfg.timeSpeed = (float)v;
    else if (!strcmp(k, "max_fps"))      g_cfg.maxFps = (int)v;
    else if (!strcmp(k, "vsync"))        g_cfg.vsync = (int)v;
    else if (!strcmp(k, "render_backend")) g_cfg.renderBackend = (int)v;
    else if (!strcmp(k, "adaptive_res"))   g_cfg.adaptiveRes = (int)v;
    // ---- Overlay
    else if (!strcmp(k, "crosshair_enabled"))    g_cfg.crosshairEnabled = (int)v;
    else if (!strcmp(k, "crosshair_size"))       g_cfg.crosshairSize = (float)v;
    else if (!strcmp(k, "crosshair_brightness")) g_cfg.crosshairBrightness = (float)v;
    else if (!strcmp(k, "crosshair_opacity"))    g_cfg.crosshairOpacity = (float)v;
    else if (!strcmp(k, "outline_enabled"))      g_cfg.outlineEnabled = (int)v;
    else if (!strcmp(k, "outline_thickness"))    g_cfg.outlineThickness = (float)v;
    else if (!strcmp(k, "outline_brightness"))   g_cfg.outlineBrightness = (float)v;
    else if (!strcmp(k, "outline_opacity"))      g_cfg.outlineOpacity = (float)v;
    else if (!strcmp(k, "preview_enabled"))      g_cfg.previewEnabled = (int)v;
    else if (!strcmp(k, "preview_thickness"))    g_cfg.previewThickness = (float)v;
    else if (!strcmp(k, "preview_brightness"))   g_cfg.previewBrightness = (float)v;
    else if (!strcmp(k, "preview_opacity"))      g_cfg.previewOpacity = (float)v;
    // legacy key: renamed to outline_thickness
    else if (!strcmp(k, "cursor_thickness"))     g_cfg.outlineThickness = (float)v;
    // ---- Renderer
    else if (!strcmp(k, "render_preset"))  g_cfg.renderPreset = (int)v;
    else if (!strcmp(k, "render_samples")) g_cfg.renderSamples = (int)v;
    else if (!strcmp(k, "trace_distance"))  g_cfg.traceDist = (float)v;
    else if (!strcmp(k, "render_bounces")) g_cfg.renderBounces = (int)v;
    else if (!strcmp(k, "shadows_enabled")) g_cfg.shadowsEnabled = (int)v;
    else if (!strcmp(k, "gi_enabled"))      g_cfg.giEnabled = (int)v;
    else if (!strcmp(k, "ao_enabled"))      g_cfg.aoEnabled = (int)v;
    else if (!strcmp(k, "cloud_quality"))   g_cfg.cloudQuality = (int)v;
    else if (!strcmp(k, "cloud_density"))   g_cfg.cloudDensity = (float)v;
    else if (!strcmp(k, "wind_speed"))      g_cfg.windSpeed = (float)v;
    else if (!strcmp(k, "tonemap_curve"))   g_cfg.tonemapCurve = (int)v;
    else if (!strcmp(k, "denoise_strength")) g_cfg.denoiseStrength = (float)v;
    else if (!strcmp(k, "denoise_radius"))  g_cfg.denoiseRadius = (int)v;
    else if (!strcmp(k, "rng_seed"))        g_cfg.rngSeed = (unsigned)v;
    else if (!strcmp(k, "max_accum_frames")) g_cfg.maxAccumFrames = (float)v;
    else if (!strcmp(k, "render_temporal")) g_cfg.renderTemporal = (int)v;
    else if (!strcmp(k, "render_denoise")) g_cfg.renderDenoise = (int)v;
    else if (!strcmp(k, "render_burst"))   g_cfg.renderBurst = (int)v;
    else if (!strcmp(k, "render_freeze"))  g_cfg.renderFreeze = (int)v;
    // ---- Atmosphere
    else if (!strcmp(k, "atmo_model"))           g_cfg.atmoModel = (int)v;
    else if (!strcmp(k, "atmo_sky_brightness"))  g_cfg.atmoSkyBrightness = (float)v;
    else if (!strcmp(k, "atmo_rayleigh_r"))      g_cfg.atmoRayleighR = (float)v;
    else if (!strcmp(k, "atmo_rayleigh_g"))      g_cfg.atmoRayleighG = (float)v;
    else if (!strcmp(k, "atmo_rayleigh_b"))      g_cfg.atmoRayleighB = (float)v;
    else if (!strcmp(k, "atmo_mie_r"))           g_cfg.atmoMieR = (float)v;
    else if (!strcmp(k, "atmo_mie_g"))           g_cfg.atmoMieG = (float)v;
    else if (!strcmp(k, "atmo_mie_b"))           g_cfg.atmoMieB = (float)v;
    else if (!strcmp(k, "atmo_mie_g_phase"))     g_cfg.atmoMieGPhase = (float)v;
    else if (!strcmp(k, "atmo_sky_ground"))      g_cfg.atmoSkyGround = (int)v;
    else if (!strcmp(k, "atmo_sky_steps"))       g_cfg.atmoSkySteps = (int)v;
    else if (!strcmp(k, "atmo_sun_temp"))        g_cfg.atmoSunTemp = (float)v;
    else if (!strcmp(k, "atmo_sun_size"))        g_cfg.atmoSunSize = (float)v;
    else if (!strcmp(k, "atmo_moon_temp"))       g_cfg.atmoMoonTemp = (float)v;
    else if (!strcmp(k, "atmo_moon_size"))       g_cfg.atmoMoonSize = (float)v;
    else if (!strcmp(k, "atmo_custom_moon"))     g_cfg.atmoCustomMoon = (int)v;
    else if (!strcmp(k, "atmo_moon_tilt"))       g_cfg.atmoMoonTilt = (float)v;
    else if (!strcmp(k, "atmo_moon_lat"))        g_cfg.atmoMoonLat = (float)v;
    else if (!strcmp(k, "atmo_moon_offset"))     g_cfg.atmoMoonOffset = (float)v;
    else if (!strcmp(k, "atmo_real_moon"))       g_cfg.atmoRealMoon = (int)v;
    else if (!strcmp(k, "atmo_star_mode"))       g_cfg.atmoStarMode = (int)v;
    else if (!strcmp(k, "atmo_stars_amount"))    g_cfg.atmoStarsAmount = (float)v;
    else if (!strcmp(k, "atmo_stars_brightness"))g_cfg.atmoStarsBrightness = (float)v;
    else if (!strcmp(k, "atmo_aurora"))          g_cfg.atmoAuroraMode = (int)v;
    else if (!strcmp(k, "atmo_aurora_brightness")) g_cfg.atmoAuroraBrightness = (float)v;
    else if (!strcmp(k, "atmo_aurora_r"))        g_cfg.atmoAuroraR = (float)v;
    else if (!strcmp(k, "atmo_aurora_g"))        g_cfg.atmoAuroraG = (float)v;
    else if (!strcmp(k, "atmo_aurora_b"))        g_cfg.atmoAuroraB = (float)v;
    else if (!strcmp(k, "atmo_aurora_moon_fade")) g_cfg.atmoAuroraMoonFade = (int)v;
    else if (!strcmp(k, "atmo_aurora_samples"))  g_cfg.atmoAuroraSamples = (int)v;
    else if (!strcmp(k, "atmo_cloud_phase"))     g_cfg.atmoCloudPhase = (int)v;
    else if (!strcmp(k, "atmo_cloud_shadows"))   g_cfg.atmoCloudShadows = (float)v;
    else if (!strcmp(k, "atmo_cloud_l0"))        g_cfg.atmoCloudL0 = (int)v;
    else if (!strcmp(k, "atmo_cloud_l0_cov"))    g_cfg.atmoCloudL0Cov = (float)v;
    else if (!strcmp(k, "atmo_cloud_l0_height")) g_cfg.atmoCloudL0Height = (float)v;
    else if (!strcmp(k, "atmo_cloud_l0_tall"))   g_cfg.atmoCloudL0Tall = (float)v;
    else if (!strcmp(k, "atmo_cloud_l0_scale"))  g_cfg.atmoCloudL0Scale = (float)v;
    else if (!strcmp(k, "atmo_cloud_l1"))        g_cfg.atmoCloudL1 = (int)v;
    else if (!strcmp(k, "atmo_cloud_l1_cov"))    g_cfg.atmoCloudL1Cov = (float)v;
    else if (!strcmp(k, "atmo_cloud_l1_height")) g_cfg.atmoCloudL1Height = (float)v;
    else if (!strcmp(k, "atmo_cloud_l1_tall"))   g_cfg.atmoCloudL1Tall = (float)v;
    else if (!strcmp(k, "atmo_cloud_l2"))        g_cfg.atmoCloudL2 = (int)v;
    else if (!strcmp(k, "atmo_cloud_l2_cov"))    g_cfg.atmoCloudL2Cov = (float)v;
    else if (!strcmp(k, "atmo_cloud_l2_height")) g_cfg.atmoCloudL2Height = (float)v;
    else if (!strcmp(k, "atmo_cloud_l3"))        g_cfg.atmoCloudL3 = (int)v;
    else if (!strcmp(k, "atmo_cloud_l3_cov"))    g_cfg.atmoCloudL3Cov = (float)v;
    else if (!strcmp(k, "atmo_cloud_l3_height")) g_cfg.atmoCloudL3Height = (float)v;
    else if (!strcmp(k, "atmo_cumulonimbus"))    g_cfg.atmoCumulonimbus = (int)v;
    else if (!strcmp(k, "atmo_cloud_lightning")) g_cfg.atmoLightning = (int)v;
    else if (!strcmp(k, "atmo_lightning_bright"))g_cfg.atmoLightningBright = (float)v;
    else if (!strcmp(k, "atmo_vl_fog"))          g_cfg.atmoVlFog = (int)v;
    else if (!strcmp(k, "atmo_haze"))            g_cfg.atmoHaze = (float)v;
    else if (!strcmp(k, "atmo_tod_fog"))         g_cfg.atmoTodFog = (int)v;
    else if (!strcmp(k, "atmo_tod_fog_mult"))    g_cfg.atmoTodFogMult = (float)v;
    else if (!strcmp(k, "atmo_fog_height"))      g_cfg.atmoFogHeight = (float)v;
    else if (!strcmp(k, "atmo_fog_morning"))     g_cfg.atmoFogMorning = (float)v;
    else if (!strcmp(k, "atmo_fog_noon"))        g_cfg.atmoFogNoon = (float)v;
    else if (!strcmp(k, "atmo_fog_evening"))     g_cfg.atmoFogEvening = (float)v;
    else if (!strcmp(k, "atmo_fog_night"))       g_cfg.atmoFogNight = (float)v;
    else if (!strcmp(k, "atmo_fog_rain"))        g_cfg.atmoFogRain = (float)v;
    else if (!strcmp(k, "atmo_fog_mie_r"))       g_cfg.atmoFogMieR = (float)v;
    else if (!strcmp(k, "atmo_fog_mie_g"))       g_cfg.atmoFogMieG = (float)v;
    else if (!strcmp(k, "atmo_fog_mie_b"))       g_cfg.atmoFogMieB = (float)v;
    else if (!strcmp(k, "atmo_rainbow"))         g_cfg.atmoRainbowMode = (int)v;
    else if (!strcmp(k, "atmo_rainbow_bright"))  g_cfg.atmoRainbowBright = (float)v;
    else if (!strcmp(k, "atmo_rainbow_dist"))    g_cfg.atmoRainbowDist = (float)v;
    // ---- Infra
    else if (!strcmp(k, "gpu_mode"))       g_cfg.gpuMode = (int)v;
    else if (!strcmp(k, "gpu_split"))      g_cfg.gpuSplit = (float)v;
    else {
        for (int i = 0; i < ACT_COUNT; ++i)
            if (!strcmp(k, BIND_KEYS[i])) { g_cfg.bind[i] = (int)v; return; }
    }
}

} // namespace

const char* actionName(int a) {
    return (a >= 0 && a < ACT_COUNT) ? ACTION_NAMES[a] : "?";
}

void config_load() {
    setDefaults();
    FILE* f = fopen(CONFIG_FILE, "r");
    if (!f) return;
    // Read the file twice: the first pass only learns which preset is saved,
    // so that preset's values can be laid down BEFORE the individual keys.
    // (The preset used to be applied after the file, which silently threw
    // away every per-option tweak - e.g. a saved "render_samples 1" was
    // overwritten with the preset's 4.)
    int savedPreset = -1;
    {
        char k[64];
        double v;
        while (fscanf(f, "%63s %lf", k, &v) == 2)
            if (!strcmp(k, "render_preset")) { savedPreset = (int)v; break; }
        rewind(f);
    }
    if (savedPreset >= RP_LOW && savedPreset < RP_CUSTOM)
        renderPresetApply(savedPreset);
    char k[64];
    double v;
    while (fscanf(f, "%63s %lf", k, &v) == 2) applyPair(k, v);
    fclose(f);
    materials_load();   // the extensible voxel table (materials.cfg)
    g_cfg.renderScale=std::max(.35f,std::min(1.5f,g_cfg.renderScale));
    // the manual multiplier is applied on top of nothing else: 50%..100% of
    // the window (RENDER SCALE is the separate ceiling of the adaptive mode)
    g_cfg.resMultiplier=std::max(.5f,std::min(1.f,g_cfg.resMultiplier));
    g_cfg.renderDistChunks=std::max(8.f,std::min(128.f,g_cfg.renderDistChunks));
    g_cfg.lodStartChunks=std::max(2.f,std::min(128.f,g_cfg.lodStartChunks));
    g_cfg.farDistChunks=std::max(0.f,std::min(1024.f,g_cfg.farDistChunks));
    g_cfg.lodEnabled=g_cfg.lodEnabled?1:0;
    { // snap the pool capacity onto its power-of-two ladder (UI cycles it)
        static const float kSlots[]={32768.f,65536.f,131072.f,262144.f,524288.f};
        float best=kSlots[2];float bd=1e30f;
        for(float s:kSlots){float d=fabsf(s-g_cfg.subdivPoolSlots);if(d<bd){bd=d;best=s;}}
        g_cfg.subdivPoolSlots=best;
    }
    if(g_cfg.maxFps<0)g_cfg.maxFps=0;
    g_cfg.vsync = g_cfg.vsync ? 1 : 0;
    if(g_cfg.maxFps>300)g_cfg.maxFps=300;
    // RT3 left the options UI (it crashed for players and OptiX covers the
    // hardware path); it stays reachable for development through
    // VOXELRT_BACKEND=rt3. Migrate stale selections to the DDA.
    if(g_cfg.renderBackend<0||g_cfg.renderBackend>1)g_cfg.renderBackend=0;
    g_cfg.adaptiveRes = g_cfg.adaptiveRes ? 1 : 0;
    auto clampf = [](float& x, float lo, float hi) {
        if (x < lo) x = lo; else if (x > hi) x = hi;
    };
    auto clampi = [](int& x, int lo, int hi) {
        if (x < lo) x = lo; else if (x > hi) x = hi;
    };
    clampi(g_cfg.atmoModel, 0, 1);
    clampf(g_cfg.atmoSkyBrightness, 0.2f, 4.0f);
    clampf(g_cfg.atmoRayleighR, 0.f, 12.f);
    clampf(g_cfg.atmoRayleighG, 0.f, 12.f);
    clampf(g_cfg.atmoRayleighB, 0.f, 12.f);
    clampf(g_cfg.atmoMieR, 0.f, 12.f);
    clampf(g_cfg.atmoMieG, 0.f, 12.f);
    clampf(g_cfg.atmoMieB, 0.f, 12.f);
    clampf(g_cfg.atmoMieGPhase, 0.f, 0.98f);
    g_cfg.atmoSkyGround = g_cfg.atmoSkyGround ? 1 : 0;
    clampi(g_cfg.atmoSkySteps, 4, 24);
    clampf(g_cfg.atmoSunTemp, 1500.f, 12000.f);
    clampf(g_cfg.atmoSunSize, 0.2f, 5.f);
    clampf(g_cfg.atmoMoonTemp, 2000.f, 15000.f);
    clampf(g_cfg.atmoMoonSize, 0.2f, 5.f);
    g_cfg.atmoCustomMoon = g_cfg.atmoCustomMoon ? 1 : 0;
    clampf(g_cfg.atmoMoonTilt, -45.f, 45.f);
    clampf(g_cfg.atmoMoonLat, -89.f, 89.f);
    clampf(g_cfg.atmoMoonOffset, 0.f, 1.f);
    g_cfg.atmoRealMoon = g_cfg.atmoRealMoon ? 1 : 0;
    clampi(g_cfg.atmoStarMode, 0, 2);
    clampf(g_cfg.atmoStarsAmount, 0.2f, 3.f);
    clampf(g_cfg.atmoStarsBrightness, 0.f, 5.f);
    clampi(g_cfg.atmoAuroraMode, 0, 2);
    clampf(g_cfg.atmoAuroraBrightness, 0.f, 5.f);
    clampf(g_cfg.atmoAuroraR, -3.f, 5.f);
    clampf(g_cfg.atmoAuroraG, -3.f, 5.f);
    clampf(g_cfg.atmoAuroraB, -3.f, 5.f);
    g_cfg.atmoAuroraMoonFade = g_cfg.atmoAuroraMoonFade ? 1 : 0;
    clampi(g_cfg.atmoAuroraSamples, 6, 24);
    clampi(g_cfg.atmoCloudPhase, 0, 2);
    clampf(g_cfg.atmoCloudShadows, 0.f, 1.f);
    g_cfg.atmoCloudL0 = g_cfg.atmoCloudL0 ? 1 : 0;
    clampf(g_cfg.atmoCloudL0Cov, 0.f, 2.f);
    clampf(g_cfg.atmoCloudL0Height, 80.f, 500.f);
    clampf(g_cfg.atmoCloudL0Tall, 10.f, 200.f);
    clampf(g_cfg.atmoCloudL0Scale, 0.2f, 3.f);
    g_cfg.atmoCloudL1 = g_cfg.atmoCloudL1 ? 1 : 0;
    clampf(g_cfg.atmoCloudL1Cov, 0.f, 2.f);
    clampf(g_cfg.atmoCloudL1Height, 120.f, 800.f);
    clampf(g_cfg.atmoCloudL1Tall, 20.f, 300.f);
    g_cfg.atmoCloudL2 = g_cfg.atmoCloudL2 ? 1 : 0;
    clampf(g_cfg.atmoCloudL2Cov, 0.f, 2.f);
    clampf(g_cfg.atmoCloudL2Height, 200.f, 1200.f);
    g_cfg.atmoCloudL3 = g_cfg.atmoCloudL3 ? 1 : 0;
    clampf(g_cfg.atmoCloudL3Cov, 0.f, 1.f);
    clampf(g_cfg.atmoCloudL3Height, 300.f, 2000.f);
    clampi(g_cfg.atmoCumulonimbus, 0, 2);
    g_cfg.atmoLightning = g_cfg.atmoLightning ? 1 : 0;
    clampf(g_cfg.atmoLightningBright, 0.f, 3.f);
    g_cfg.atmoVlFog = g_cfg.atmoVlFog ? 1 : 0;
    clampf(g_cfg.atmoHaze, 0.f, 5.f);
    g_cfg.atmoTodFog = g_cfg.atmoTodFog ? 1 : 0;
    clampf(g_cfg.atmoTodFogMult, 0.f, 5.f);
    clampf(g_cfg.atmoFogHeight, -64.f, 200.f);
    clampf(g_cfg.atmoFogMorning, 0.f, 1.f);
    clampf(g_cfg.atmoFogNoon, 0.f, 1.f);
    clampf(g_cfg.atmoFogEvening, 0.f, 1.f);
    clampf(g_cfg.atmoFogNight, 0.f, 1.f);
    clampf(g_cfg.atmoFogRain, 0.f, 1.f);
    clampf(g_cfg.atmoFogMieR, 0.f, 12.f);
    clampf(g_cfg.atmoFogMieG, 0.f, 12.f);
    clampf(g_cfg.atmoFogMieB, 0.f, 12.f);
    clampi(g_cfg.atmoRainbowMode, 0, 2);
    clampf(g_cfg.atmoRainbowBright, 0.f, 3.f);
    clampf(g_cfg.atmoRainbowDist, 50.f, 1000.f);

}

void config_save() {
    FILE* f = fopen(CONFIG_FILE, "w");
    if (!f) return;
    // ---- Graphics
    fprintf(f, "fov %.2f\n", g_cfg.fov);
    fprintf(f, "brightness %.3f\n", g_cfg.brightness);
    fprintf(f, "contrast %.3f\n", g_cfg.contrast);
    fprintf(f, "render_scale %.3f\n", g_cfg.renderScale);
    fprintf(f, "resolution_multiplier %.3f\n", g_cfg.resMultiplier);
    fprintf(f, "render_distance %.1f\n", g_cfg.renderDistChunks);
    fprintf(f,"lod_start_chunks %.0f\nfar_lod_radius %.0f\nlod_enabled %d\nsubdiv_pool_slots %.0f\nhistory_reprojection %d\ncloud_cache %d\nlight_cache %d\n",g_cfg.lodStartChunks,g_cfg.farDistChunks,g_cfg.lodEnabled,g_cfg.subdivPoolSlots,g_cfg.historyReprojection,g_cfg.cloudCache,g_cfg.lightCache);
    fprintf(f, "time_speed %.2f\n", g_cfg.timeSpeed);
    fprintf(f, "max_fps %d\n", g_cfg.maxFps);
    fprintf(f, "vsync %d\n", g_cfg.vsync);
    fprintf(f, "render_backend %d\n", g_cfg.renderBackend);
    fprintf(f, "adaptive_res %d\n", g_cfg.adaptiveRes);
    // ---- Overlay
    fprintf(f, "crosshair_enabled %d\n", g_cfg.crosshairEnabled);
    fprintf(f, "crosshair_size %.0f\n", g_cfg.crosshairSize);
    fprintf(f, "crosshair_brightness %.2f\n", g_cfg.crosshairBrightness);
    fprintf(f, "crosshair_opacity %.2f\n", g_cfg.crosshairOpacity);
    fprintf(f, "outline_enabled %d\n", g_cfg.outlineEnabled);
    fprintf(f, "outline_thickness %.2f\n", g_cfg.outlineThickness);
    fprintf(f, "outline_brightness %.2f\n", g_cfg.outlineBrightness);
    fprintf(f, "outline_opacity %.2f\n", g_cfg.outlineOpacity);
    fprintf(f, "preview_enabled %d\n", g_cfg.previewEnabled);
    fprintf(f, "preview_thickness %.2f\n", g_cfg.previewThickness);
    fprintf(f, "preview_brightness %.2f\n", g_cfg.previewBrightness);
    fprintf(f, "preview_opacity %.2f\n", g_cfg.previewOpacity);
    // ---- Renderer
    fprintf(f, "render_preset %d\n", g_cfg.renderPreset);
    fprintf(f, "render_samples %d\n", g_cfg.renderSamples);
    fprintf(f, "trace_distance %.1f\n", g_cfg.traceDist);
    fprintf(f, "render_bounces %d\n", g_cfg.renderBounces);
    fprintf(f, "shadows_enabled %d\n", g_cfg.shadowsEnabled);
    fprintf(f, "gi_enabled %d\n", g_cfg.giEnabled);
    fprintf(f, "ao_enabled %d\n", g_cfg.aoEnabled);
    fprintf(f, "cloud_quality %d\n", g_cfg.cloudQuality);
    fprintf(f, "cloud_density %.2f\n", g_cfg.cloudDensity);
    fprintf(f, "wind_speed %.2f\n", g_cfg.windSpeed);
    fprintf(f, "tonemap_curve %d\n", g_cfg.tonemapCurve);
    fprintf(f, "denoise_strength %.2f\n", g_cfg.denoiseStrength);
    fprintf(f, "denoise_radius %d\n", g_cfg.denoiseRadius);
    fprintf(f, "rng_seed %u\n", g_cfg.rngSeed);
    fprintf(f, "max_accum_frames %.0f\n", g_cfg.maxAccumFrames);
    fprintf(f, "render_denoise %d\n", g_cfg.renderDenoise);
    fprintf(f, "render_temporal %d\n", g_cfg.renderTemporal);
    fprintf(f, "render_burst %d\n", g_cfg.renderBurst);
    fprintf(f, "render_freeze %d\n", g_cfg.renderFreeze);
    // ---- Atmosphere
    fprintf(f, "atmo_model %d\n", g_cfg.atmoModel);
    fprintf(f, "atmo_sky_brightness %.2f\n", g_cfg.atmoSkyBrightness);
    fprintf(f, "atmo_rayleigh_r %.2f\n", g_cfg.atmoRayleighR);
    fprintf(f, "atmo_rayleigh_g %.2f\n", g_cfg.atmoRayleighG);
    fprintf(f, "atmo_rayleigh_b %.2f\n", g_cfg.atmoRayleighB);
    fprintf(f, "atmo_mie_r %.2f\n", g_cfg.atmoMieR);
    fprintf(f, "atmo_mie_g %.2f\n", g_cfg.atmoMieG);
    fprintf(f, "atmo_mie_b %.2f\n", g_cfg.atmoMieB);
    fprintf(f, "atmo_mie_g_phase %.2f\n", g_cfg.atmoMieGPhase);
    fprintf(f, "atmo_sky_ground %d\n", g_cfg.atmoSkyGround);
    fprintf(f, "atmo_sky_steps %d\n", g_cfg.atmoSkySteps);
    fprintf(f, "atmo_sun_temp %.0f\n", g_cfg.atmoSunTemp);
    fprintf(f, "atmo_sun_size %.2f\n", g_cfg.atmoSunSize);
    fprintf(f, "atmo_moon_temp %.0f\n", g_cfg.atmoMoonTemp);
    fprintf(f, "atmo_moon_size %.2f\n", g_cfg.atmoMoonSize);
    fprintf(f, "atmo_custom_moon %d\n", g_cfg.atmoCustomMoon);
    fprintf(f, "atmo_moon_tilt %.1f\n", g_cfg.atmoMoonTilt);
    fprintf(f, "atmo_moon_lat %.1f\n", g_cfg.atmoMoonLat);
    fprintf(f, "atmo_moon_offset %.3f\n", g_cfg.atmoMoonOffset);
    fprintf(f, "atmo_real_moon %d\n", g_cfg.atmoRealMoon);
    fprintf(f, "atmo_star_mode %d\n", g_cfg.atmoStarMode);
    fprintf(f, "atmo_stars_amount %.2f\n", g_cfg.atmoStarsAmount);
    fprintf(f, "atmo_stars_brightness %.2f\n", g_cfg.atmoStarsBrightness);
    fprintf(f, "atmo_aurora %d\n", g_cfg.atmoAuroraMode);
    fprintf(f, "atmo_aurora_brightness %.2f\n", g_cfg.atmoAuroraBrightness);
    fprintf(f, "atmo_aurora_r %.2f\n", g_cfg.atmoAuroraR);
    fprintf(f, "atmo_aurora_g %.2f\n", g_cfg.atmoAuroraG);
    fprintf(f, "atmo_aurora_b %.2f\n", g_cfg.atmoAuroraB);
    fprintf(f, "atmo_aurora_moon_fade %d\n", g_cfg.atmoAuroraMoonFade);
    fprintf(f, "atmo_aurora_samples %d\n", g_cfg.atmoAuroraSamples);
    fprintf(f, "atmo_cloud_phase %d\n", g_cfg.atmoCloudPhase);
    fprintf(f, "atmo_cloud_shadows %.2f\n", g_cfg.atmoCloudShadows);
    fprintf(f, "atmo_cloud_l0 %d\n", g_cfg.atmoCloudL0);
    fprintf(f, "atmo_cloud_l0_cov %.2f\n", g_cfg.atmoCloudL0Cov);
    fprintf(f, "atmo_cloud_l0_height %.0f\n", g_cfg.atmoCloudL0Height);
    fprintf(f, "atmo_cloud_l0_tall %.0f\n", g_cfg.atmoCloudL0Tall);
    fprintf(f, "atmo_cloud_l0_scale %.2f\n", g_cfg.atmoCloudL0Scale);
    fprintf(f, "atmo_cloud_l1 %d\n", g_cfg.atmoCloudL1);
    fprintf(f, "atmo_cloud_l1_cov %.2f\n", g_cfg.atmoCloudL1Cov);
    fprintf(f, "atmo_cloud_l1_height %.0f\n", g_cfg.atmoCloudL1Height);
    fprintf(f, "atmo_cloud_l1_tall %.0f\n", g_cfg.atmoCloudL1Tall);
    fprintf(f, "atmo_cloud_l2 %d\n", g_cfg.atmoCloudL2);
    fprintf(f, "atmo_cloud_l2_cov %.2f\n", g_cfg.atmoCloudL2Cov);
    fprintf(f, "atmo_cloud_l2_height %.0f\n", g_cfg.atmoCloudL2Height);
    fprintf(f, "atmo_cloud_l3 %d\n", g_cfg.atmoCloudL3);
    fprintf(f, "atmo_cloud_l3_cov %.2f\n", g_cfg.atmoCloudL3Cov);
    fprintf(f, "atmo_cloud_l3_height %.0f\n", g_cfg.atmoCloudL3Height);
    fprintf(f, "atmo_cumulonimbus %d\n", g_cfg.atmoCumulonimbus);
    fprintf(f, "atmo_cloud_lightning %d\n", g_cfg.atmoLightning);
    fprintf(f, "atmo_lightning_bright %.2f\n", g_cfg.atmoLightningBright);
    fprintf(f, "atmo_vl_fog %d\n", g_cfg.atmoVlFog);
    fprintf(f, "atmo_haze %.2f\n", g_cfg.atmoHaze);
    fprintf(f, "atmo_tod_fog %d\n", g_cfg.atmoTodFog);
    fprintf(f, "atmo_tod_fog_mult %.2f\n", g_cfg.atmoTodFogMult);
    fprintf(f, "atmo_fog_height %.0f\n", g_cfg.atmoFogHeight);
    fprintf(f, "atmo_fog_morning %.2f\n", g_cfg.atmoFogMorning);
    fprintf(f, "atmo_fog_noon %.2f\n", g_cfg.atmoFogNoon);
    fprintf(f, "atmo_fog_evening %.2f\n", g_cfg.atmoFogEvening);
    fprintf(f, "atmo_fog_night %.2f\n", g_cfg.atmoFogNight);
    fprintf(f, "atmo_fog_rain %.2f\n", g_cfg.atmoFogRain);
    fprintf(f, "atmo_fog_mie_r %.2f\n", g_cfg.atmoFogMieR);
    fprintf(f, "atmo_fog_mie_g %.2f\n", g_cfg.atmoFogMieG);
    fprintf(f, "atmo_fog_mie_b %.2f\n", g_cfg.atmoFogMieB);
    fprintf(f, "atmo_rainbow %d\n", g_cfg.atmoRainbowMode);
    fprintf(f, "atmo_rainbow_bright %.2f\n", g_cfg.atmoRainbowBright);
    fprintf(f, "atmo_rainbow_dist %.0f\n", g_cfg.atmoRainbowDist);
    // ---- Infra
    fprintf(f, "gpu_mode %d\n", g_cfg.gpuMode);
    fprintf(f, "gpu_split %.2f\n", g_cfg.gpuSplit);
    for (int i = 0; i < ACT_COUNT; ++i)
        fprintf(f, "%s %d\n", BIND_KEYS[i], g_cfg.bind[i]);
    fclose(f);
}

void renderPresetApply(int p) {
    if (p < RP_LOW || p >= RP_CUSTOM) return;
    g_cfg.renderSamples  = PRESETS[p].spp;
    g_cfg.renderDenoise  = PRESETS[p].denoise;
    g_cfg.renderTemporal = PRESETS[p].temporal;
    g_cfg.renderBurst    = PRESETS[p].burst;
    g_cfg.renderFreeze   = PRESETS[p].freeze;
    g_cfg.renderPreset   = p;
}

const char* renderPresetName(int p) {
    switch (p) {
        case RP_LOW:    return "LOW";
        case RP_MEDIUM: return "MEDIUM";
        case RP_HIGH:   return "HIGH";
        case RP_XHIGH:  return "XHIGH";
        case RP_MAX:    return "MAX";
        case RP_ULTRA:  return "ULTRA";
        case RP_CUSTOM: return "CUSTOM";
        default:        return "?";
    }
}

const char* renderTemporalName(int t) {
    switch (t) {
        case TEMP_CLASSIC: return "CLASSIC";
        case TEMP_FAST:    return "FAST";
        default:           return "?";
    }
}

const char* cloudQualityName(int q) {
    switch (q) {
        case CQ_OFF:    return "OFF";
        case CQ_PLANAR: return "PLANAR";
        case CQ_VOLUME: return "VOLUME";
        default:        return "?";
    }
}

const char* tonemapCurveName(int t) {
    switch (t) {
        case TM_REINHARD: return "REINHARD";
        case TM_ACES:     return "ACES";
        case TM_AGX:      return "AGX";
        default:          return "?";
    }
}

void atmoResetDefaults() {
    g_cfg.atmoModel = 1; // ATMO_ECLIPSE
    g_cfg.atmoSkyBrightness = 1.0f;
    g_cfg.atmoRayleighR = 5.8f;
    g_cfg.atmoRayleighG = 1.35f;
    g_cfg.atmoRayleighB = 3.31f;
    g_cfg.atmoMieR = 3.0f;
    g_cfg.atmoMieG = 3.0f;
    g_cfg.atmoMieB = 3.0f;
    g_cfg.atmoMieGPhase = 0.80f;
    g_cfg.atmoSkyGround = 1;
    g_cfg.atmoSkySteps = 10;

    g_cfg.atmoSunTemp = 6300.f;
    g_cfg.atmoSunSize = 1.0f;
    g_cfg.atmoMoonTemp = 8000.f;
    g_cfg.atmoMoonSize = 1.0f;
    g_cfg.atmoCustomMoon = 1;
    g_cfg.atmoMoonTilt = 14.0f;
    g_cfg.atmoMoonLat = 40.0f;
    g_cfg.atmoMoonOffset = 0.042f;
    g_cfg.atmoRealMoon = 1;

    g_cfg.atmoStarMode = 2; // STAR_BLACKBODY
    g_cfg.atmoStarsAmount = 1.0f;
    g_cfg.atmoStarsBrightness = 1.0f;

    g_cfg.atmoAuroraMode = 1; // AURORA_BIOME
    g_cfg.atmoAuroraBrightness = 1.0f;
    g_cfg.atmoAuroraR = 2.25f;
    g_cfg.atmoAuroraG = -0.5f;
    g_cfg.atmoAuroraB = 1.2f;
    g_cfg.atmoAuroraMoonFade = 1;
    g_cfg.atmoAuroraSamples = 14;

    g_cfg.atmoCloudPhase = 2; // CP_HGDRAINE
    g_cfg.atmoCloudShadows = 1.0f;
    g_cfg.atmoCloudL0 = 1;
    g_cfg.atmoCloudL0Cov = 1.0f;
    g_cfg.atmoCloudL0Height = 128.0f;
    g_cfg.atmoCloudL0Tall = 36.0f;
    g_cfg.atmoCloudL0Scale = 1.0f;
    g_cfg.atmoCloudL1 = 1;
    g_cfg.atmoCloudL1Cov = 0.85f;
    g_cfg.atmoCloudL1Height = 210.0f;
    g_cfg.atmoCloudL1Tall = 80.0f;
    g_cfg.atmoCloudL2 = 1;
    g_cfg.atmoCloudL2Cov = 0.50f;
    g_cfg.atmoCloudL2Height = 380.0f;
    g_cfg.atmoCloudL3 = 1;
    g_cfg.atmoCloudL3Cov = 0.15f;
    g_cfg.atmoCloudL3Height = 560.0f;
    g_cfg.atmoCumulonimbus = 1; // CB_WEATHER
    g_cfg.atmoLightning = 1;
    g_cfg.atmoLightningBright = 1.0f;

    g_cfg.atmoVlFog = 1;
    g_cfg.atmoHaze = 1.0f;
    g_cfg.atmoTodFog = 1;
    g_cfg.atmoTodFogMult = 1.0f;
    g_cfg.atmoFogHeight = 16.0f;
    g_cfg.atmoFogMorning = 0.05f;
    g_cfg.atmoFogNoon = 0.01f;
    g_cfg.atmoFogEvening = 0.05f;
    g_cfg.atmoFogNight = 0.20f;
    g_cfg.atmoFogRain = 0.15f;
    g_cfg.atmoFogMieR = 3.0f;
    g_cfg.atmoFogMieG = 3.0f;
    g_cfg.atmoFogMieB = 3.0f;

    g_cfg.atmoRainbowMode = 1; // RB_RAIN
    g_cfg.atmoRainbowBright = 1.0f;
    g_cfg.atmoRainbowDist = 220.0f;
}

const char* atmoModelName(int m) {
    switch (m) {
        case 0:  return "CLASSIC";
        case 1:  return "ECLIPSE";
        default: return "?";
    }
}
const char* starModeName(int m) {
    switch (m) {
        case 0:  return "OFF";
        case 1:  return "CLASSIC";
        case 2:  return "BLACKBODY";
        default: return "?";
    }
}
const char* auroraModeName(int m) {
    switch (m) {
        case 0:  return "OFF";
        case 1:  return "COLD BIOMES";
        case 2:  return "ALWAYS";
        default: return "?";
    }
}
const char* cloudPhaseName(int m) {
    switch (m) {
        case 0:  return "HENYEY-G";
        case 1:  return "CORNETTE-S";
        case 2:  return "HG-DRAINE";
        default: return "?";
    }
}
const char* cumulonimbusModeName(int m) {
    switch (m) {
        case 0:  return "OFF";
        case 1:  return "WEATHER";
        case 2:  return "ALWAYS";
        default: return "?";
    }
}
const char* rainbowModeName(int m) {
    switch (m) {
        case 0:  return "OFF";
        case 1:  return "AFTER RAIN";
        case 2:  return "ALWAYS";
        default: return "?";
    }
}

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

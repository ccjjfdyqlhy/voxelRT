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

struct Config {
    float fov;              // degrees
    float brightness;       // exposure multiplier
    float contrast;         // tonemap contrast (1 = neutral)
    float renderScale;      // internal render resolution scale
    float renderDistChunks; // world window size in chunks (8 blocks each)
    float traceDist;        // GPU ray trace distance (blocks)
    float cursorThickness;  // voxel outline line width (px)
    float timeSpeed;        // day/night cycle speed multiplier
    int   renderSamples;    // paths per pixel per frame
    int   renderDenoise;    // 0/1 ATrous edge-aware denoiser
    int   renderTemporal;   // RenderTemporal
    int   renderBurst;      // burst samples before EMA (TEMP_FAST); 0 = off
    int   renderFreeze;     // 0/1 freeze frame when converged (TEMP_FAST)
    int   renderPreset;     // RenderPreset
    int   bind[ACT_COUNT];  // X11 keysyms
};

extern Config g_cfg;

void config_load();    // load config.cfg (defaults when missing)
void config_save();    // rewrite config.cfg with current values
const char* actionName(int a);

// apply a preset's values to the render options (also sets renderPreset)
void renderPresetApply(int p);
const char* renderPresetName(int p);
const char* renderTemporalName(int t);

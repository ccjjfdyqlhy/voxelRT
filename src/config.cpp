#include "config.h"
#include "config_fields.h"
#include "materials.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include "platform/keycodes.h"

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

// Overridable so the round-trip test never reads or writes the player's file.
std::string g_configPath = "config.cfg";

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
    // The defaults live in config_fields.h, one row per key.
#define CFG_DEFAULT_F(field, key, def, lo, hi, fmt) g_cfg.field = (def);
    CONFIG_FLOATS(CFG_DEFAULT_F)
#undef CFG_DEFAULT_F
#define CFG_DEFAULT_I(field, key, def, lo, hi, fmt) g_cfg.field = (def);
    CONFIG_INTS(CFG_DEFAULT_I)
#undef CFG_DEFAULT_I
#define CFG_DEFAULT_U(field, key, def, fmt) g_cfg.field = (def);
    CONFIG_UINTS(CFG_DEFAULT_U)
#undef CFG_DEFAULT_U
    renderPresetApply(RP_HIGH); // the preset owns the temporal sample settings
    g_cfg.bind[ACT_FORWARD]   = KEY_w;
    g_cfg.bind[ACT_BACK]      = KEY_s;
    g_cfg.bind[ACT_LEFT]      = KEY_a;
    g_cfg.bind[ACT_RIGHT]     = KEY_d;
    g_cfg.bind[ACT_JUMP]      = KEY_SPACE;
    g_cfg.bind[ACT_SPRINT]    = KEY_SHIFT_L;
    g_cfg.bind[ACT_FLYUP]     = KEY_SPACE;
    g_cfg.bind[ACT_FLYDOWN]   = KEY_c;
    g_cfg.bind[ACT_FLY]       = KEY_f;
    g_cfg.bind[ACT_CATALOG]   = KEY_e;
    g_cfg.bind[ACT_CLEARSLOT] = KEY_x;
    g_cfg.bind[ACT_ZOOM]      = KEY_v;
    g_cfg.bind[ACT_TOOL]      = KEY_TAB;
}

bool applyPair(const char* k, double v) {
#define CFG_PARSE_F(field, key, def, lo, hi, fmt) \
    if (!strcmp(k, key)) { g_cfg.field = (float)v; return true; }
    CONFIG_FLOATS(CFG_PARSE_F)
#undef CFG_PARSE_F
#define CFG_PARSE_I(field, key, def, lo, hi, fmt) \
    if (!strcmp(k, key)) { g_cfg.field = (int)v; return true; }
    CONFIG_INTS(CFG_PARSE_I)
#undef CFG_PARSE_I
#define CFG_PARSE_U(field, key, def, fmt) \
    if (!strcmp(k, key)) { g_cfg.field = (unsigned)v; return true; }
    CONFIG_UINTS(CFG_PARSE_U)
#undef CFG_PARSE_U
    // legacy key: renamed to outline_thickness
    if (!strcmp(k, "cursor_thickness")) { g_cfg.outlineThickness = (float)v; return true; }
    for (int i = 0; i < ACT_COUNT; ++i)
        if (!strcmp(k, BIND_KEYS[i])) { g_cfg.bind[i] = (int)v; return true; }
    return false;
}
} // namespace

const char* actionName(int a) {
    return (a >= 0 && a < ACT_COUNT) ? ACTION_NAMES[a] : "?";
}

void config_set_path(const char* path) {
    if (path && *path) g_configPath = path;
}

void config_load() {
    setDefaults();
    FILE* f = fopen(g_configPath.c_str(), "r");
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
    while (fscanf(f, "%63s %lf", k, &v) == 2)
        if (!applyPair(k, v))
            fprintf(stderr, "config: unknown key '%s'\n", k);
    fclose(f);
    materials_load();   // the extensible voxel table (materials.cfg)
    // Plain clamps come from the table; only the fixups that are not a
    // simple range stay here.
#define CFG_CLAMP_F(field, key, def, lo, hi, fmt) \
    if ((lo) != CFG_NO_F) { \
        if (g_cfg.field < (lo)) g_cfg.field = (lo); \
        else if (g_cfg.field > (hi)) g_cfg.field = (hi); \
    }
    CONFIG_FLOATS(CFG_CLAMP_F)
#undef CFG_CLAMP_F
#define CFG_CLAMP_I(field, key, def, lo, hi, fmt) \
    if ((lo) != CFG_NO_I) { \
        if (g_cfg.field < (lo)) g_cfg.field = (lo); \
        else if (g_cfg.field > (hi)) g_cfg.field = (hi); \
    }
    CONFIG_INTS(CFG_CLAMP_I)
#undef CFG_CLAMP_I
    { // snap the pool capacity onto its power-of-two ladder (UI cycles it)
        static const float kSlots[]={32768.f,65536.f,131072.f,262144.f,524288.f};
        float best=kSlots[2];float bd=1e30f;
        for(float s:kSlots){float d=fabsf(s-g_cfg.subdivPoolSlots);if(d<bd){bd=d;best=s;}}
        g_cfg.subdivPoolSlots=best;
    }

}

void config_save() {
    FILE* f = fopen(g_configPath.c_str(), "w");
    if (!f) return;
    // The table owns the key, the format and the order. One line per key
    // keeps config.cfg diffs readable.
#define CFG_SAVE_F(field, key, def, lo, hi, fmt) \
    fprintf(f, key " " fmt "\n", g_cfg.field);
    CONFIG_FLOATS(CFG_SAVE_F)
#undef CFG_SAVE_F
#define CFG_SAVE_I(field, key, def, lo, hi, fmt) \
    fprintf(f, key " " fmt "\n", g_cfg.field);
    CONFIG_INTS(CFG_SAVE_I)
#undef CFG_SAVE_I
#define CFG_SAVE_U(field, key, def, fmt) \
    fprintf(f, key " " fmt "\n", g_cfg.field);
    CONFIG_UINTS(CFG_SAVE_U)
#undef CFG_SAVE_U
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
    // The atmo_ rows of the same table. Keeps the UI RESET button in sync
    // with setDefaults without a second list of values.
#define CFG_ATMO_F(field, key, def, lo, hi, fmt) \
    if (!strncmp(key, "atmo_", 5)) g_cfg.field = (def);
    CONFIG_FLOATS(CFG_ATMO_F)
#undef CFG_ATMO_F
#define CFG_ATMO_I(field, key, def, lo, hi, fmt) \
    if (!strncmp(key, "atmo_", 5)) g_cfg.field = (def);
    CONFIG_INTS(CFG_ATMO_I)
#undef CFG_ATMO_I
}

const char* atmoModelName(int m) {
    switch (m) {
        case 0:  return "CLASSIC";
        case 1:  return "ECLIPSE";
        case 2:  return "REVELATION";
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

#include "ui.h"
#include "ui_engine.h"
#include "config.h"
#include "rt_api.h"
#include "slideshow.h"
#include "hwinfo.h"
#include "third_party_notices.h" // generated from THIRD_PARTY_NOTICES.md
#include "platform/gl.h"
#include "platform/keycodes.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// Tabs run render core -> world content -> overlay -> hardware -> system.
// The indexes are part of the VOXELRT_SMOKE_UI contract, so they are named.
enum OptTab { TAB_RENDER = 0, TAB_WORLD, TAB_INTERFACE, TAB_HARDWARE, TAB_CONTROLS, TAB_LEGAL };
constexpr int OPT_TAB_COUNT = 6;

// ------------------------------------------------------------ options state
int  g_optTab = TAB_RENDER;
int  g_bindWait = -1;
int  g_dragSlider = -1;
float g_sideSelY = 0.f;
float g_tabAnim = 1.f;
float g_contentShiftX = 0.f;
char  g_tipShown[160] = "";
float g_tipAlpha = 0.f;
// tooltip line (options footer): set by hovered controls while drawing
char g_tooltip[160];

void setTip(const char* s) {
    snprintf(g_tooltip, sizeof(g_tooltip), "%s", s);
}


// options
constexpr int OP_W = 780, OP_H = 660, OP_SIDE = 180;
// Header and footer bands are symmetric: the header carries the option
// range line, the footer carries the tooltip.
constexpr int OP_HEADER_H = 56;
constexpr int OP_FOOTER_H = 56;
int opX() { return (g_winW - OP_W) / 2 + (int)g_uiShiftX; }
int opY() { return (g_winH - OP_H) / 2 + (int)g_uiShiftY; }
int opContentX() { return opX() + OP_SIDE + 24 + (int)g_contentShiftX; }
int opContentW() { return OP_W - OP_SIDE - 48; }

// ---- options content scrolling -------------------------------------------
// The panel keeps a fixed size; the tab content scrolls inside it. The wheel
// moves a target offset and the drawn offset eases towards it every frame,
// which gives the smooth (inertial-looking) motion.
float g_optScroll = 0.f;       // pixels actually applied this frame
float g_optScrollTarget = 0.f; // where the wheel wants to be
float g_optScrollMax = 0.f;    // content height - viewport height
[[maybe_unused]] int g_optScrollDrag = -1;    // dragging the scrollbar: 0 none, 1 active

int   opScroll() { return (int)lroundf(g_optScroll); }
int   opViewTop() { return opY() + OP_H - OP_HEADER_H; }     // clip: below the header band
int   opViewBottom() { return opY() + OP_FOOTER_H; }         // above the tooltip footer
int   opViewH() { return opViewTop() - opViewBottom(); }
// A row is anchored at its baseline, but the ink (the 16 px font cell) and
// the control boxes reach UP to 28 px above that anchor. The viewport is
// clipped to [opViewBottom(), opViewTop()], so the content needs that much
// headroom - otherwise the scissor cuts the top row (and the first half row
// of the keybind list) in half.
constexpr int OP_HEAD = 30;      // headroom above the first row anchor
constexpr int OP_TAIL = 16;      // padding below the last row
// content rows are laid out from the top of the viewport and shifted up by
// the scroll amount
int   opRowY(int fromTop) { return opViewTop() - OP_HEAD - fromTop + opScroll(); }

// Switch the options tab. The content fades in again and the scroll goes
// back to the top: every path that changes the tab goes through here.
void setOptTab(int tab) {
    if (tab < 0) tab = 0;
    if (tab > OPT_TAB_COUNT - 1) tab = OPT_TAB_COUNT - 1;
    if (tab != g_optTab) { g_optTab = tab; g_tabAnim = 0.f; }
    g_optScroll = g_optScrollTarget = 0.f;
    g_bindWait = -1;
}

// keybind rows (ACT_FLY is hidden: fly is toggled by double-tapping jump)
int keybindRows(int* rows) {
    int n = 0;
    for (int i = 0; i < ACT_COUNT; ++i)
        if (i != ACT_FLY) rows[n++] = i;
    return n;
}
constexpr int KB_ROW = 32, KB_BTN_W = 170, KB_BTN_H = 24;
void keybindRowRect(int i, int& x, int& y, int& w, int& h) {
    x = opContentX(); y = opRowY(6 + i * KB_ROW); w = opContentW(); h = KB_ROW;
}

// ---------------------------------------------------------------- render tab
// One table for the whole render pipeline, ordered by how much each row
// changes the renderer: trace mode first, then resolution and path budget,
// then lighting, then the sky/cloud branches, then fog, the world geometry
// and finally the output. Adding a setting means adding one row here.
enum RowKind {
    RK_HDR = 0, RK_CYCLE, RK_TOGGLE, RK_SLIDER_F, RK_SLIDER_I, RK_SLIDER_U,
    RK_RESET, RK_TRACE, RK_PRESET, RK_MAXFPS, RK_ENGINE, RK_POOL
};

struct RowDef {
    RowKind kind;
    const char* label;
    void* ptr;
    float lo, hi, step;
    const char* fmt;
    int cycleCount;
    const char* (*cycleName)(int);
    const char* tip;
    bool core = false; // RT Preference Settings row: edits mark the preset CUSTOM
};

constexpr int RN_ROWS = 160;
constexpr int RN_ROW = 30;
constexpr int RN_HDR_GAP = 12; // extra gap after a section header row
float g_rnAnim[RN_ROWS] = {};
float g_toggleAnim[RN_ROWS] = {};
int rnRowY(int i); // defined after the row tables (needs header spacing)
constexpr int RN_LBL_W = 170;
constexpr int RN_CTRL_W = 300;
constexpr int RN_CTRL_H = 24;
int rnCtrlX() { return opContentX() + RN_LBL_W; }

void rnSliderRect(int i, int& x, int& y, int& w, int& h) {
    x = rnCtrlX(); y = rnRowY(i) + 2; w = RN_CTRL_W; h = 12;
}
void rnToggleRect(int i, int& x, int& y, int& w, int& h) {
    x = rnCtrlX(); y = rnRowY(i) + 4; w = 64; h = RN_CTRL_H;
}
void rnCycleRect(int i, int& x, int& y, int& w, int& h) {
    x = rnCtrlX(); y = rnRowY(i) + 2; w = RN_CTRL_W; h = RN_CTRL_H;
}
void rnLabel(int i, const char* s) {
    setCol(0.95f, 0.95f, 0.95f, 1.f);
    drawText((float)opContentX(), (float)rnRowY(i) + 6.f, 1.0f, s);
}

// RowDef.core marks the RT Preference Settings rows: changing one switches
// the quality preset to CUSTOM. The General Graphics / World rows do not touch
// the preset.
static const RowDef RENDER_ROWS[] = {
    // ---- general graphics: output, pacing and lens/camera effects
    { RK_HDR,       "GENERAL GRAPHICS", nullptr, 0,0,0, nullptr, 0, nullptr, "" },
    { RK_CYCLE,     "TONEMAP",             &g_cfg.tonemapCurve, 0,0,0, nullptr, TM_COUNT, tonemapCurveName,
      "Tonemapping operator (tone curve)" },
    { RK_SLIDER_F,  "FOV",                 &g_cfg.fov, 40.f, 110.f, 1.f, "%.0f DEG", 0, nullptr,
      "Camera field of view" },
    { RK_SLIDER_F,  "LENS ZOOM",           &g_cfg.lensZoom, 0.5f, 8.f, 0.1f, "%.1fX", 0, nullptr,
      "Optical zoom multiplier (narrows the field of view; hold V to zoom too)" },
    { RK_SLIDER_F,  "BRIGHTNESS",          &g_cfg.brightness, 0.25f, 2.5f, 0.05f, "%.2fX", 0, nullptr,
      "Tone mapper exposure multiplier" },
    { RK_SLIDER_F,  "CONTRAST",            &g_cfg.contrast, 0.5f, 2.f, 0.05f, "%.2f", 0, nullptr,
      "Shadow strength / contrast (1 = neutral)" },
    { RK_TOGGLE,    "DEPTH OF FIELD",      &g_cfg.dofEnabled, 0,0,0, nullptr, 0, nullptr,
      "Thin-lens depth of field: blur away from the focal plane" },
    { RK_SLIDER_F,  "APERTURE",            &g_cfg.dofAperture, 0.01f, 0.6f, 0.01f, "%.2f", 0, nullptr,
      "Lens radius in blocks; larger = shallower focus / stronger bokeh" },
    { RK_SLIDER_F,  "FOCUS DIST",          &g_cfg.dofFocus, 0.f, 128.f, 0.5f, "%.1f BLK", 0, nullptr,
      "Focal plane distance in blocks (0 = auto focus on the center view ray)" },
    { RK_TOGGLE,    "MOTION BLUR",         &g_cfg.motionBlurEnabled, 0,0,0, nullptr, 0, nullptr,
      "Camera motion blur across the exposure interval" },
    { RK_SLIDER_F,  "SHUTTER",             &g_cfg.motionBlurShutter, 0.05f, 1.f, 0.05f, "%.2f", 0, nullptr,
      "Shutter open fraction of the previous frame interval (1 = full frame exposure)" },
    { RK_SLIDER_F,  "TIME SPEED",          &g_cfg.timeSpeed, 0.f, 64.f, 1.f, "%.0fX", 0, nullptr,
      "Day/night cycle speed (0 pauses time)" },
    { RK_MAXFPS,    "MAX FPS",             &g_cfg.maxFps, 0,0,0, nullptr, 0, nullptr,
      "Frame rate cap; UNLIMITED lets the game run as fast as it can" },
    { RK_TOGGLE,    "VSYNC",               &g_cfg.vsync, 0,0,0, nullptr, 0, nullptr,
      "Vertical sync (off lets MAX FPS pace the frames)" },
    { RK_ENGINE,    "RENDER ENGINE",       &g_cfg.renderBackend, 0,0,0, nullptr, 0, nullptr,
      "CUDA DDA (default) or OptiX hardware tracing; takes effect on restart" },

    // ---- ray-tracing preference settings (preset-driven pipeline rows)
    { RK_HDR,       "RT PREFERENCE SETTINGS", nullptr, 0,0,0, nullptr, 0, nullptr, "" },
    { RK_TRACE,     "TRACE MODE",          &g_cfg.cleanMode, 0,0,0, nullptr, 0, nullptr,
      "CLEAN: one deterministic sample per frame (no noise, no temporal history). RANDOM: path-traced samples accumulated over time", true },
    { RK_TOGGLE,    "LOW SPEC",            &g_cfg.lowSpec, 0,0,0, nullptr, 0, nullptr,
      "Low-spec route: one deterministic frame, no traced GI (hemisphere ambient + contact occlusion instead), bloom instead of the denoiser. Everything else in this tab is overridden while it is on", true },
    { RK_PRESET,    "QUALITY PRESET",      &g_cfg.renderPreset, 0,0,0, nullptr, RP_CUSTOM, renderPresetName,
      "Preset for samples / denoiser / temporal scheme; any manual change switches it to CUSTOM", true },
    { RK_SLIDER_F,  "RENDER SCALE",        &g_cfg.renderScale, 0.35f, 1.5f, 0.05f, "%.2fX", 0, nullptr,
      "Internal render resolution; the largest cost/quality lever in the pipeline", true },
    { RK_TOGGLE,    "ADAPTIVE RES",        &g_cfg.adaptiveRes, 0,0,0, nullptr, 0, nullptr,
      "Scale the internal resolution to hold the frame budget", true },
    { RK_SLIDER_F,  "RESOLUTION MULT",     &g_cfg.resMultiplier, 0.5f, 1.f, 0.05f, "%.2fX", 0, nullptr,
      "Manual internal scale; only used when ADAPTIVE RES is off", true },
    { RK_SLIDER_F,  "TRACE DIST",          &g_cfg.traceDist, 64.f, 1024.f, 64.f, "%.0f BLK", 0, nullptr,
      "Near ray budget in blocks; the far LOD extends the view beyond it", true },
    { RK_SLIDER_I,  "SAMPLES",             &g_cfg.renderSamples, 1, 64, 1, "%.0f", 0, nullptr,
      "Paths per pixel per frame (RANDOM mode; CLEAN always uses one)", true },
    { RK_SLIDER_I,  "BOUNCES",             &g_cfg.renderBounces, 1, 16, 1, "%.0f", 0, nullptr,
      "Maximum path depth (more bounces = more indirect detail and cost)", true },
    { RK_TOGGLE,    "SHADOWS",             &g_cfg.shadowsEnabled, 0,0,0, nullptr, 0, nullptr,
      "Sun shadow rays", true },
    { RK_TOGGLE,    "GI",                  &g_cfg.giEnabled, 0,0,0, nullptr, 0, nullptr,
      "Indirect global illumination", true },
    { RK_TOGGLE,    "AO",                  &g_cfg.aoEnabled, 0,0,0, nullptr, 0, nullptr,
      "Contact occlusion sampling in corners and creases", true },
    { RK_TOGGLE,    "LIGHT CACHE",         &g_cfg.lightCache, 0,0,0, nullptr, 0, nullptr,
      "Irradiance probe cache for indirect light", true },
    { RK_TOGGLE,    "DENOISER",            &g_cfg.renderDenoise, 0,0,0, nullptr, 0, nullptr,
      "Edge-aware denoiser pass before the tonemap", true },
    { RK_SLIDER_F,  "DENOISE STRENGTH",    &g_cfg.denoiseStrength, 0.4f, 2.f, 0.1f, "%.1fX", 0, nullptr,
      "Denoiser edge sensitivity (higher = smoother)", true },
    { RK_SLIDER_I,  "DENOISE RADIUS",      &g_cfg.denoiseRadius, 0, 4, 1, "%.0f", 0, nullptr,
      "Denoiser iterations", true },
    { RK_SLIDER_I,  "DENOISE FALLOFF",     &g_cfg.denoiseFalloff, 0, 256, 1, "%.0f", 0, nullptr,
      "Samples at which the denoiser starts to weaken. A fixed strength puts a fixed bias on the picture, so the filter steps aside once the accumulation has converged (0 = never weaken)", true },
    { RK_SLIDER_F,  "DENOISE MIN",         &g_cfg.denoiseMinStrength, 0.f, 1.f, 0.05f, "%.2f", 0, nullptr,
      "Floor of the weakening denoiser (0 = the picture hands back completely to the raw accumulation)", true },
    { RK_SLIDER_F,  "DENOISE VARIANCE",    &g_cfg.denoiseVarianceGain, 0.f, 4.f, 0.1f, "%.1fX", 0, nullptr,
      "The filter width follows the noise measured at each pixel (0 = a constant width)", true },
    { RK_SLIDER_F,  "DENOISE VAR MAX",     &g_cfg.denoiseVarianceMax, 1.f, 8.f, 0.5f, "%.1fX", 0, nullptr,
      "Cap of the per-pixel filter width against the constant one", true },
    { RK_CYCLE,     "TEMPORAL",            &g_cfg.renderTemporal, 0,0,0, nullptr, TEMP_COUNT, renderTemporalName,
      "Temporal filter used by RANDOM mode", true },
    { RK_TOGGLE,    "REPROJECT",           &g_cfg.historyReprojection, 0,0,0, nullptr, 0, nullptr,
      "Reuse motion history with depth/normal rejection and neighbourhood clipping", true },
    { RK_SLIDER_I,  "BURST SAMPLES",       &g_cfg.renderBurst, 0, 1024, 32, "%.0f", 0, nullptr,
      "Accumulation samples after a camera move", true },
    { RK_TOGGLE,    "FREEZE",              &g_cfg.renderFreeze, 0,0,0, nullptr, 0, nullptr,
      "Freeze the frame once the view converges (time paused)", true },
    { RK_SLIDER_F,  "MAX ACCUM",           &g_cfg.maxAccumFrames, 32.f, 1024.f, 1.f, "%.0f S", 0, nullptr,
      "Hard cap on the accumulated samples", true },
    { RK_SLIDER_U,  "RNG SEED",            &g_cfg.rngSeed, 0, 999, 1, "%.0f", 0, nullptr,
      "Animated per-frame seed when 0, fixed when non-zero", true },
};
constexpr int RT_ROW_COUNT = (int)(sizeof(RENDER_ROWS) / sizeof(RENDER_ROWS[0]));

// World tab: world geometry, atmosphere/sky, clouds/weather, fog/rainbow and
// celestial bodies. Same row widgets as the Render tab; no row here changes
// the render quality preset.
static const RowDef WORLD_ROWS[] = {
    // ---- world geometry
    { RK_HDR,       "WORLD & GEOMETRY", nullptr, 0,0,0, nullptr, 0, nullptr, "" },
    { RK_SLIDER_F,  "RENDER DISTANCE",     &g_cfg.renderDistChunks, 16.f, 128.f, 8.f, "%.0f CH", 0, nullptr,
      "Render window around the player (chunks)" },
    { RK_TOGGLE,    "LOD",                 &g_cfg.lodEnabled, 0,0,0, nullptr, 0, nullptr,
      "Distant 2/4/8-block proxies and the far grid; off renders only the exact window" },
    { RK_SLIDER_F,  "LOD START",           &g_cfg.lodStartChunks, 2.f, 128.f, 2.f, "%.0f CH", 0, nullptr,
      "Full-detail radius before the 2/4-block LOD starts" },
    { RK_SLIDER_F,  "FAR LOD RADIUS",      &g_cfg.farDistChunks, 0.f, 1024.f, 8.f, "%.0f CH", 0, nullptr,
      "Distant coarse proxy radius; 0 disables the far grid" },
    { RK_POOL,      "SUBDIV POOL",         &g_cfg.subdivPoolSlots, 0,0,0, nullptr, 0, nullptr,
      "Fine sub-grid pool capacity (half-block terrain detail, leaf fringes, plants)" },

    // ---- sky and atmosphere
    { RK_HDR,       "SKY & ATMOSPHERE", nullptr, 0,0,0, nullptr, 0, nullptr, "" },
    { RK_CYCLE,     "ATMOS MODEL",         &g_cfg.atmoModel, 0,0,0, nullptr, ATMO_COUNT, atmoModelName,
      "Classic analytic sky / Eclipse physical sky / Revelation (temp/shaders) port" },
    { RK_SLIDER_I,  "SKY STEPS",           &g_cfg.atmoSkySteps, 4, 24, 1, "%.0f", 0, nullptr,
      "Ray-march steps through the planetary atmosphere" },
    { RK_SLIDER_F,  "SKY BRIGHTNESS",      &g_cfg.atmoSkyBrightness, 0.2f, 4.f, 0.05f, "%.2fX", 0, nullptr,
      "Overall Eclipse sky luminance multiplier" },
    { RK_SLIDER_F,  "RAYLEIGH R",          &g_cfg.atmoRayleighR, 0.f, 12.f, 0.1f, "%.2f", 0, nullptr,
      "Red Rayleigh scattering coefficient (x1e-6)" },
    { RK_SLIDER_F,  "RAYLEIGH G",          &g_cfg.atmoRayleighG, 0.f, 12.f, 0.05f, "%.2f", 0, nullptr,
      "Green Rayleigh scattering coefficient (x1e-5)" },
    { RK_SLIDER_F,  "RAYLEIGH B",          &g_cfg.atmoRayleighB, 0.f, 12.f, 0.05f, "%.2f", 0, nullptr,
      "Blue Rayleigh scattering coefficient (x1e-5)" },
    { RK_SLIDER_F,  "MIE R",               &g_cfg.atmoMieR, 0.f, 12.f, 0.1f, "%.2f", 0, nullptr,
      "Red aerosol Mie scattering coefficient (x1e-6)" },
    { RK_SLIDER_F,  "MIE G",               &g_cfg.atmoMieG, 0.f, 12.f, 0.05f, "%.2f", 0, nullptr,
      "Green aerosol Mie scattering coefficient (x1e-6)" },
    { RK_SLIDER_F,  "MIE B",               &g_cfg.atmoMieB, 0.f, 12.f, 0.05f, "%.2f", 0, nullptr,
      "Blue aerosol Mie scattering coefficient (x1e-6)" },
    { RK_SLIDER_F,  "MIE PHASE G",         &g_cfg.atmoMieGPhase, 0.f, 0.98f, 0.02f, "%.2f", 0, nullptr,
      "Forward scattering anisotropy around the sun and moon" },
    { RK_TOGGLE,    "SKY GROUND",          &g_cfg.atmoSkyGround, 0,0,0, nullptr, 0, nullptr,
      "Darken the lower hemisphere below the horizon" },
    { RK_SLIDER_F,  "ATMOS HAZE",          &g_cfg.atmoHaze, 0.f, 5.f, 0.05f, "%.2f", 0, nullptr,
      "Rayleigh+Mie aerial perspective haze on distant terrain" },
    { RK_SLIDER_F,  "REV TURBIDITY",       &g_cfg.atmoRevTurbidity, 0.f, 5.f, 0.05f, "%.2f", 0, nullptr,
      "Revelation Preetham aerosol turbidity" },
    { RK_SLIDER_F,  "REV SHELL",           &g_cfg.atmoRevThickness, 10000.f, 200000.f, 1000.f, "%.0f", 0, nullptr,
      "Revelation atmosphere shell thickness (m)" },

    // ---- clouds and weather
    { RK_HDR,       "CLOUDS & WEATHER", nullptr, 0,0,0, nullptr, 0, nullptr, "" },
    { RK_CYCLE,     "CLOUD QUALITY",       &g_cfg.cloudQuality, 0,0,0, nullptr, CQ_COUNT, cloudQualityName,
      "Cloud rendering: off / planar cirrus / volumetric slab" },
    { RK_TOGGLE,    "CLOUD CACHE",         &g_cfg.cloudCache, 0,0,0, nullptr, 0, nullptr,
      "Lower-frequency directional cloud cache (softer edges, faster)" },
    { RK_SLIDER_F,  "CLOUD DENSITY",       &g_cfg.cloudDensity, 0.2f, 1.6f, 0.05f, "%.2f", 0, nullptr,
      "Cloud density multiplier" },
    { RK_SLIDER_F,  "WIND SPEED",          &g_cfg.windSpeed, 0.f, 3.f, 0.1f, "%.1fX", 0, nullptr,
      "Cloud wind drift speed multiplier" },
    { RK_SLIDER_F,  "CLOUD SHADOWS",       &g_cfg.atmoCloudShadows, 0.f, 1.f, 0.05f, "%.2f", 0, nullptr,
      "Strength of cloud shadows cast onto terrain and fog" },
    { RK_CYCLE,     "CLOUD PHASE",         &g_cfg.atmoCloudPhase, 0,0,0, nullptr, CP_COUNT, cloudPhaseName,
      "Cloud scattering phase function (HG / Cornette-Shanks / HG-Draine)" },
    { RK_TOGGLE,    "L0 SMALL CUMULUS",    &g_cfg.atmoCloudL0, 0,0,0, nullptr, 0, nullptr,
      "Enable the lower cumulus layer" },
    { RK_SLIDER_F,  "L0 COVERAGE",         &g_cfg.atmoCloudL0Cov, 0.f, 2.f, 0.05f, "%.2f", 0, nullptr,
      "Small cumulus coverage" },
    { RK_SLIDER_F,  "L0 HEIGHT",           &g_cfg.atmoCloudL0Height, 80.f, 500.f, 4.f, "%.0f", 0, nullptr,
      "Small cumulus base altitude" },
    { RK_SLIDER_F,  "L0 TALLNESS",         &g_cfg.atmoCloudL0Tall, 10.f, 200.f, 2.f, "%.0f", 0, nullptr,
      "Small cumulus vertical thickness" },
    { RK_SLIDER_F,  "L0 SCALE",            &g_cfg.atmoCloudL0Scale, 0.2f, 3.f, 0.05f, "%.2f", 0, nullptr,
      "Cumulus horizontal noise scale" },
    { RK_TOGGLE,    "L1 LARGE CUMULUS",    &g_cfg.atmoCloudL1, 0,0,0, nullptr, 0, nullptr,
      "Enable the mid-altitude large cumulus layer" },
    { RK_SLIDER_F,  "L1 COVERAGE",         &g_cfg.atmoCloudL1Cov, 0.f, 2.f, 0.05f, "%.2f", 0, nullptr,
      "Large cumulus coverage" },
    { RK_SLIDER_F,  "L1 HEIGHT",           &g_cfg.atmoCloudL1Height, 120.f, 800.f, 10.f, "%.0f", 0, nullptr,
      "Large cumulus base altitude" },
    { RK_SLIDER_F,  "L1 TALLNESS",         &g_cfg.atmoCloudL1Tall, 20.f, 300.f, 5.f, "%.0f", 0, nullptr,
      "Large cumulus vertical thickness" },
    { RK_TOGGLE,    "L2 ALTOSTRATUS",      &g_cfg.atmoCloudL2, 0,0,0, nullptr, 0, nullptr,
      "Enable the mid-high altostratus sheet" },
    { RK_SLIDER_F,  "L2 COVERAGE",         &g_cfg.atmoCloudL2Cov, 0.f, 2.f, 0.05f, "%.2f", 0, nullptr,
      "Altostratus coverage" },
    { RK_SLIDER_F,  "L2 HEIGHT",           &g_cfg.atmoCloudL2Height, 200.f, 1200.f, 10.f, "%.0f", 0, nullptr,
      "Altostratus altitude" },
    { RK_TOGGLE,    "L3 CIRRUS",           &g_cfg.atmoCloudL3, 0,0,0, nullptr, 0, nullptr,
      "Enable the high-altitude curl-noise cirrus filaments" },
    { RK_SLIDER_F,  "L3 COVERAGE",         &g_cfg.atmoCloudL3Cov, 0.f, 1.f, 0.02f, "%.2f", 0, nullptr,
      "Cirrus filament coverage" },
    { RK_SLIDER_F,  "L3 HEIGHT",           &g_cfg.atmoCloudL3Height, 300.f, 2000.f, 20.f, "%.0f", 0, nullptr,
      "Cirrus altitude" },
    { RK_CYCLE,     "CUMULONIMBUS",        &g_cfg.atmoCumulonimbus, 0,0,0, nullptr, CB_COUNT, cumulonimbusModeName,
      "Giant storm anvil towers: Off / Weather / Always" },
    { RK_TOGGLE,    "CLOUD LIGHTNING",     &g_cfg.atmoLightning, 0,0,0, nullptr, 0, nullptr,
      "Internal storm cloud lightning flashes" },
    { RK_SLIDER_F,  "LIGHTNING BRIGHT",    &g_cfg.atmoLightningBright, 0.f, 3.f, 0.1f, "%.1fX", 0, nullptr,
      "Cloud lightning flash intensity" },

    // ---- fog and rainbow
    { RK_HDR,       "FOG & RAINBOW", nullptr, 0,0,0, nullptr, 0, nullptr, "" },
    { RK_TOGGLE,    "VOLUMETRIC FOG",      &g_cfg.atmoVlFog, 0,0,0, nullptr, 0, nullptr,
      "Volumetric light shafts and ground fog" },
    { RK_TOGGLE,    "TIME-OF-DAY FOG",     &g_cfg.atmoTodFog, 0,0,0, nullptr, 0, nullptr,
      "Modulate fog density across morning/noon/evening/night" },
    { RK_SLIDER_F,  "TOD FOG MULT",        &g_cfg.atmoTodFogMult, 0.f, 5.f, 0.05f, "%.2fX", 0, nullptr,
      "Global multiplier for time-of-day fog" },
    { RK_SLIDER_F,  "FOG HEIGHT",          &g_cfg.atmoFogHeight, -64.f, 200.f, 2.f, "%.0f", 0, nullptr,
      "Base altitude for the ground fog falloff" },
    { RK_SLIDER_F,  "MORNING FOG",         &g_cfg.atmoFogMorning, 0.f, 1.f, 0.01f, "%.2f", 0, nullptr,
      "Morning mist density" },
    { RK_SLIDER_F,  "NOON FOG",            &g_cfg.atmoFogNoon, 0.f, 1.f, 0.01f, "%.2f", 0, nullptr,
      "Noon fog density" },
    { RK_SLIDER_F,  "EVENING FOG",         &g_cfg.atmoFogEvening, 0.f, 1.f, 0.01f, "%.2f", 0, nullptr,
      "Evening fog density" },
    { RK_SLIDER_F,  "NIGHT FOG",           &g_cfg.atmoFogNight, 0.f, 1.f, 0.01f, "%.2f", 0, nullptr,
      "Night fog density" },
    { RK_SLIDER_F,  "RAIN FOG",            &g_cfg.atmoFogRain, 0.f, 1.f, 0.01f, "%.2f", 0, nullptr,
      "Extra fog density during rain" },
    { RK_SLIDER_F,  "FOG MIE R",           &g_cfg.atmoFogMieR, 0.f, 12.f, 0.1f, "%.2f", 0, nullptr,
      "Aerial haze Mie red extinction" },
    { RK_SLIDER_F,  "FOG MIE G",           &g_cfg.atmoFogMieG, 0.f, 12.f, 0.1f, "%.2f", 0, nullptr,
      "Aerial haze Mie green extinction" },
    { RK_SLIDER_F,  "FOG MIE B",           &g_cfg.atmoFogMieB, 0.f, 12.f, 0.1f, "%.2f", 0, nullptr,
      "Aerial haze Mie blue extinction" },
    { RK_CYCLE,     "RAINBOW",             &g_cfg.atmoRainbowMode, 0,0,0, nullptr, RB_COUNT, rainbowModeName,
      "Anti-solar rainbow: Off / After Rain / Always" },
    { RK_SLIDER_F,  "RAINBOW BRIGHT",      &g_cfg.atmoRainbowBright, 0.f, 3.f, 0.05f, "%.2fX", 0, nullptr,
      "Rainbow arc intensity" },
    { RK_SLIDER_F,  "RAINBOW DIST",        &g_cfg.atmoRainbowDist, 50.f, 1000.f, 10.f, "%.0f", 0, nullptr,
      "Distance threshold for the rainbow" },
    { RK_SLIDER_F,  "REV FOG MIE",         &g_cfg.atmoRevFogMie, 0.f, 10.f, 0.05f, "%.2f", 0, nullptr,
      "Revelation volumetric fog Mie density" },
    { RK_SLIDER_F,  "REV FOG RAYLEIGH",    &g_cfg.atmoRevFogRayleigh, 0.f, 10.f, 0.05f, "%.2f", 0, nullptr,
      "Revelation volumetric fog Rayleigh density" },
    { RK_SLIDER_F,  "REV FOG RAIN MULT",   &g_cfg.atmoRevFogRainMult, 0.f, 10.f, 0.1f, "%.1fX", 0, nullptr,
      "Revelation volumetric fog rain density multiplier" },
    { RK_SLIDER_I,  "REV FOG STEPS",       &g_cfg.atmoRevFogSteps, 2, 32, 1, "%.0f", 0, nullptr,
      "Revelation volumetric fog march steps" },

    // ---- sun, moon, stars and aurora
    { RK_HDR,       "SUN, MOON & STARS", nullptr, 0,0,0, nullptr, 0, nullptr, "" },
    { RK_SLIDER_F,  "SUN TEMP",            &g_cfg.atmoSunTemp, 1500.f, 12000.f, 100.f, "%.0f K", 0, nullptr,
      "Solar blackbody colour temperature (Kelvin)" },
    { RK_SLIDER_F,  "SUN SIZE",            &g_cfg.atmoSunSize, 0.2f, 5.f, 0.1f, "%.1fX", 0, nullptr,
      "Solar disk angular size multiplier" },
    { RK_SLIDER_F,  "MOON TEMP",           &g_cfg.atmoMoonTemp, 2000.f, 15000.f, 100.f, "%.0f K", 0, nullptr,
      "Lunar blackbody colour temperature (Kelvin)" },
    { RK_SLIDER_F,  "MOON SIZE",           &g_cfg.atmoMoonSize, 0.2f, 5.f, 0.1f, "%.1fX", 0, nullptr,
      "Lunar disk angular size multiplier" },
    { RK_TOGGLE,    "CUSTOM MOON",         &g_cfg.atmoCustomMoon, 0,0,0, nullptr, 0, nullptr,
      "Independent tilted moon orbit (phases and solar eclipses)" },
    { RK_SLIDER_F,  "MOON TILT",           &g_cfg.atmoMoonTilt, -45.f, 45.f, 1.f, "%.0f DEG", 0, nullptr,
      "Moon orbital plane axial tilt" },
    { RK_SLIDER_F,  "MOON LATITUDE",       &g_cfg.atmoMoonLat, -89.f, 89.f, 1.f, "%.0f DEG", 0, nullptr,
      "Moon orbital latitude inclination" },
    { RK_SLIDER_F,  "MOON OFFSET",         &g_cfg.atmoMoonOffset, 0.f, 1.f, 0.01f, "%.2f", 0, nullptr,
      "Moon orbital phase offset (cycles)" },
    { RK_TOGGLE,    "REAL MOON",           &g_cfg.atmoRealMoon, 0,0,0, nullptr, 0, nullptr,
      "Procedural lunar craters, maria and sun-lit phases" },
    { RK_CYCLE,     "STAR MODE",           &g_cfg.atmoStarMode, 0,0,0, nullptr, STAR_COUNT, starModeName,
      "Off / Classic grid / Blackbody Starbox" },
    { RK_SLIDER_F,  "STARS AMOUNT",        &g_cfg.atmoStarsAmount, 0.2f, 3.f, 0.05f, "%.2f", 0, nullptr,
      "Star field density" },
    { RK_SLIDER_F,  "STARS BRIGHT",        &g_cfg.atmoStarsBrightness, 0.f, 5.f, 0.1f, "%.1fX", 0, nullptr,
      "Star field brightness multiplier" },

    { RK_HDR,       "AURORA", nullptr, 0,0,0, nullptr, 0, nullptr, "" },
    { RK_CYCLE,     "AURORA",              &g_cfg.atmoAuroraMode, 0,0,0, nullptr, AURORA_COUNT, auroraModeName,
      "Night aurora curtains: Off / Cold biomes / Always" },
    { RK_SLIDER_F,  "AURORA BRIGHT",       &g_cfg.atmoAuroraBrightness, 0.f, 5.f, 0.1f, "%.1fX", 0, nullptr,
      "Aurora intensity multiplier" },
    { RK_SLIDER_F,  "AURORA R",            &g_cfg.atmoAuroraR, -3.f, 5.f, 0.05f, "%.2f", 0, nullptr,
      "Aurora colour phase R" },
    { RK_SLIDER_F,  "AURORA G",            &g_cfg.atmoAuroraG, -3.f, 5.f, 0.05f, "%.2f", 0, nullptr,
      "Aurora colour phase G" },
    { RK_SLIDER_F,  "AURORA B",            &g_cfg.atmoAuroraB, -3.f, 5.f, 0.05f, "%.2f", 0, nullptr,
      "Aurora colour phase B" },
    { RK_TOGGLE,    "AURORA MOON FADE",    &g_cfg.atmoAuroraMoonFade, 0,0,0, nullptr, 0, nullptr,
      "Dim the aurora when the moon is high in the sky" },
    { RK_SLIDER_I,  "AURORA SAMPLES",      &g_cfg.atmoAuroraSamples, 6, 24, 1, "%.0f", 0, nullptr,
      "Ray-march steps for the aurora curtains" },

    { RK_RESET,     "RESET SKY & CLOUD DEFAULTS", nullptr, 0,0,0, nullptr, 0, nullptr,
      "Restore every Eclipse atmosphere/cloud/fog setting to its default" },
};
constexpr int WORLD_ROW_COUNT = (int)(sizeof(WORLD_ROWS) / sizeof(WORLD_ROWS[0]));

const RowDef* activeRows(int& count) {
    if (g_optTab == TAB_RENDER) { count = RT_ROW_COUNT; return RENDER_ROWS; }
    if (g_optTab == TAB_WORLD)  { count = WORLD_ROW_COUNT; return WORLD_ROWS; }
    count = 0;
    return nullptr;
}

int rowHeadersExtra(const RowDef* rows, int count, int before) {
    int extra = 0;
    for (int k = 0; k < before && k < count; ++k)
        if (rows[k].kind == RK_HDR) extra += RN_HDR_GAP;
    return extra;
}

int rnRowY(int i) {
    int count = 0;
    const RowDef* rows = activeRows(count);
    const int extra = rows ? rowHeadersExtra(rows, count, i) : 0;
    return opRowY(6 + i * RN_ROW + extra);
}

// sub-grid pool ladder (slots; one slot = one 512-byte sub-grid, mirrored on
// the GPU and the host)
const float kPoolSlots[] = {32768.f, 65536.f, 131072.f, 262144.f, 524288.f};
constexpr int kPoolSlotsCount = 5;
int poolSlotsIndex(float v) {
    for (int i = 0; i < kPoolSlotsCount; ++i)
        if (kPoolSlots[i] == v) return i;
    return 3;
}

void rnValueText(int i, const char* v) {
    setCol(0.85f, 0.85f, 0.60f, 1.f);
    drawText((float)(rnCtrlX() + RN_CTRL_W + 14), (float)rnRowY(i) + 6.f, 1.0f, v);
}

void rnToggleDraw(int i, bool on, const char* tip) {
    int x, y, w, h;
    rnToggleRect(i, x, y, w, h);
    bool hover = inRect(g_mx, g_my, x, y, w, h);
    if (hover) setTip(tip);
    const float hv = hoverAnim(widgetKeyId(2000 + i, widgetX(x), widgetY(y)), hover);
    const float k = on ? 1.f : 0.f;
    const float o = g_toggleAnim[i] = smoothTo(g_toggleAnim[i], k, 0.07f, g_dt);
    if (o > 0.002f)
        rect((float)x, (float)y, (float)w, (float)h,
             0.10f + (0.30f - 0.10f) * o, 0.10f + (0.55f - 0.10f) * o,
             0.14f + (0.90f - 0.14f) * o, 0.85f + 0.05f * o);
    if (hv > 0.002f && o < 0.5f)
        rect((float)x, (float)y, (float)w, (float)h,
             0.35f, 0.55f, 0.85f, 0.9f * hv * (1.f - o * 2.f));
    borderRect((float)x, (float)y, (float)w, (float)h, 1.f,
               0.6f + 0.4f * hv, 0.6f + 0.4f * hv, 0.65f + 0.35f * hv, 1.f);
    setCol(1.f, 1.f, 1.f, 1.f);
    drawTextCentered(x + w * 0.5f, y + h * 0.5f, 1.0f, on ? "ON" : "OFF");
}

void rnSliderDraw(int i, float value, float lo, float hi, const char* fmt,
                  const char* tip, float mark = -1.f) {
    int x, y, w, h;
    rnSliderRect(i, x, y, w, h);
    if (inRect(g_mx, g_my, x - 6, y - 8, w + 12, h + 16)) setTip(tip);
    char val[32];
    snprintf(val, sizeof(val), fmt, value);
    rnValueText(i, val);
    rect((float)x, (float)y, (float)w, (float)h, 0.08f, 0.08f, 0.10f, 0.9f);
    float t = (value - lo) / (hi - lo);
    if (t < 0.f) t = 0.f;
    if (t > 1.f) t = 1.f;
    g_rnAnim[i] = smoothTo(g_rnAnim[i], t, 0.05f, g_dt);
    const float ta = g_rnAnim[i];
    rect((float)x, (float)y, w * ta, (float)h, 0.30f, 0.55f, 0.90f, 1.f);
    borderRect((float)x, (float)y, (float)w, (float)h, 1.f, 0.6f, 0.6f, 0.65f, 1.f);
    if (mark > lo && mark < hi) {
        float mx = x + w * (mark - lo) / (hi - lo);
        rect(mx - 1.f, (float)(y - 7), 2.f, h + 14.f, 0.95f, 0.75f, 0.20f, 1.f);
    }
    float kx = x + w * ta;
    rect(kx - 4.f, y - 4.f, 8.f, h + 8.f, 0.95f, 0.95f, 0.95f, 1.f);
}

// manual option override -> preset becomes CUSTOM (caller then saves)
void markRenderCustom() {
    if (g_cfg.renderPreset != RP_CUSTOM) g_cfg.renderPreset = RP_CUSTOM;
}

const char* rowText(const RowDef& d, char* buf, int n) {
    switch (d.kind) {
        case RK_TRACE:  return *(int*)d.ptr ? "CLEAN" : "RANDOM";
        case RK_PRESET: return renderPresetName(*(int*)d.ptr);
        case RK_CYCLE:  return d.cycleName(*(int*)d.ptr);
        case RK_MAXFPS: {
            const int v = *(int*)d.ptr;
            if (v == 0) return "UNLIMITED";
            snprintf(buf, n, "%d", v);
            return buf;
        }
        case RK_ENGINE: return *(int*)d.ptr ? "OPTIX" : "CUDA DDA";
        case RK_POOL: {
            const float s = *(float*)d.ptr;
            const int mb = (int)(s * 512.f / (1024.f * 1024.f));
            snprintf(buf, n, "%dK / %d MB", (int)(s / 1024.f), mb);
            return buf;
        }
        default: return "";
    }
}

void rnCycleDraw(int i, const char* txt, const char* tip, bool restartHint) {
    int x, y, w, h;
    rnCycleRect(i, x, y, w, h);
    const bool hover = inRect(g_mx, g_my, x, y, w, h);
    if (hover) setTip(tip);
    const float hv = hoverAnim(widgetKeyId(4000 + i, widgetX(x), widgetY(y)), hover);
    const float ly = (float)(y + (h - LP_EM) / 2);
    rect((float)x, (float)y, (float)w, (float)h,
         0.08f + 0.04f * hv, 0.08f + 0.07f * hv, 0.10f + 0.10f * hv, 0.9f);
    borderRect((float)x, (float)y, (float)w, (float)h, 1.f,
               0.60f + 0.20f * hv, 0.60f + 0.25f * hv,
               0.60f + 0.30f * hv, 1.f);
    setCol(1.f, 1.f, 1.f, hover && g_mx < x + w / 2 ? 1.f : 0.55f);
    drawText((float)x + 10.f, ly, 1.0f, "<");
    setCol(1.f, 1.f, 1.f, hover && g_mx >= x + w / 2 ? 1.f : 0.55f);
    drawText((float)(x + w - 10 - textW(">", 1.0f)), ly, 1.0f, ">");
    setCol(0.85f, 0.85f, 0.60f, 1.f);
    drawText((float)x + (w - textW(txt, 1.0f)) * 0.5f, ly, 1.0f, txt);
    if (restartHint) {
        setCol(0.70f, 0.70f, 0.75f, 1.f);
        drawText((float)(x + w - 84), ly, 1.0f, "(restart)");
    }
}

void rnActionDraw(int i, const char* label, const char* tip) {
    int x, y, w, h;
    rnCycleRect(i, x, y, w, h);
    const bool hover = inRect(g_mx, g_my, x, y, w, h);
    if (hover) setTip(tip);
    const float hv = hoverAnim(widgetKeyId(6000 + i, widgetX(x), widgetY(y)), hover);
    rect((float)x, (float)y, (float)w, (float)h,
         0.12f + 0.10f * hv, 0.30f + 0.20f * hv, 0.55f + 0.25f * hv, 0.9f);
    borderRect((float)x, (float)y, (float)w, (float)h, 1.f,
               0.60f + 0.30f * hv, 0.70f + 0.25f * hv, 0.85f + 0.15f * hv, 1.f);
    setCol(1.f, 1.f, 1.f, 1.f);
    drawTextCentered(x + w * 0.5f, y + h * 0.5f, 1.0f, label);
}

void rnHeaderDraw(int i, const char* label) {
    const int y = rnRowY(i);
    setCol(0.55f, 0.80f, 0.95f, 1.f);
    drawText((float)opContentX(), (float)y + 6.f, 1.0f, label);
    // Separator sits between the title and the first option below it (the
    // header row now carries RN_HDR_GAP of extra space underneath).
    rect((float)opContentX(), (float)(y - 2), (float)opContentW(), 1.f,
         0.40f, 0.50f, 0.60f, 0.55f);
}

void rnResetDraw(int i, const char* label, const char* tip) {
    int x, y, w, h;
    rnCycleRect(i, x, y, w, h);
    const bool hover = inRect(g_mx, g_my, x, y, w, h);
    if (hover) setTip(tip);
    const float hv = hoverAnim(widgetKeyId(5000 + i, widgetX(x), widgetY(y)), hover);
    rect((float)x, (float)y, (float)w, (float)h,
         0.45f + 0.15f * hv, 0.18f + 0.15f * hv, 0.12f + 0.10f * hv, 0.9f);
    borderRect((float)x, (float)y, (float)w, (float)h, 1.f,
               0.75f, 0.45f, 0.40f, 1.f);
    setCol(1.f, 1.f, 1.f, 1.f);
    drawText((float)x + 10.f, (float)(y + (h - LP_EM) / 2), 1.0f, label);
}

void rowsTabDraw(const RowDef* rows, int count) {
    for (int i = 0; i < count; ++i) {
        const RowDef& d = rows[i];
        if (d.kind == RK_HDR) { rnHeaderDraw(i, d.label); continue; }
        if (d.kind == RK_RESET) { rnResetDraw(i, d.label, d.tip); continue; }
        rnLabel(i, d.label);
        if (d.kind == RK_TOGGLE) {
            rnToggleDraw(i, *(int*)d.ptr != 0, d.tip);
        } else if (d.kind == RK_SLIDER_F) {
            rnSliderDraw(i, *(float*)d.ptr, d.lo, d.hi, d.fmt, d.tip);
        } else if (d.kind == RK_SLIDER_I) {
            rnSliderDraw(i, (float)*(int*)d.ptr, d.lo, d.hi, d.fmt, d.tip);
        } else if (d.kind == RK_SLIDER_U) {
            rnSliderDraw(i, (float)*(unsigned*)d.ptr, d.lo, d.hi, d.fmt, d.tip);
        } else {
            char buf[40];
            rnCycleDraw(i, rowText(d, buf, sizeof(buf)), d.tip,
                        d.kind == RK_ENGINE);
        }
    }
}

void renderTabSliderApply(int i, int mouseX) {
    int count = 0;
    const RowDef* rows = activeRows(count);
    if (!rows || i < 0 || i >= count) return;
    const RowDef& d = rows[i];
    if (d.kind != RK_SLIDER_F && d.kind != RK_SLIDER_I && d.kind != RK_SLIDER_U)
        return;
    int x, y, w, h;
    rnSliderRect(i, x, y, w, h);
    float t = (float)(mouseX - x) / (float)w;
    t = t < 0.f ? 0.f : (t > 1.f ? 1.f : t);
    float v = d.lo + t * (d.hi - d.lo);
    if (d.step > 0.f) v = roundf(v / d.step) * d.step;
    if (v < d.lo) v = d.lo;
    if (v > d.hi) v = d.hi;
    bool changed = false;
    if (d.kind == RK_SLIDER_F) {
        if (fabsf(*(float*)d.ptr - v) > 1e-4f) { *(float*)d.ptr = v; changed = true; }
    } else if (d.kind == RK_SLIDER_I) {
        const int nv = (int)lroundf(v);
        if (*(int*)d.ptr != nv) { *(int*)d.ptr = nv; changed = true; }
    } else {
        const unsigned nv = (unsigned)lroundf(v);
        if (*(unsigned*)d.ptr != nv) { *(unsigned*)d.ptr = nv; changed = true; }
    }
    if (changed) {
        if (d.core) markRenderCustom();
        config_save();
    }
}

void renderTabClick(int x, int y) {
    int count = 0;
    const RowDef* rows = activeRows(count);
    if (!rows) return;
    for (int i = 0; i < count; ++i) {
        const RowDef& d = rows[i];
        int rx, ry, rw, rh;
        if (d.kind == RK_HDR) continue;
        if (d.kind == RK_SLIDER_F || d.kind == RK_SLIDER_I || d.kind == RK_SLIDER_U) {
            rnSliderRect(i, rx, ry, rw, rh);
            if (inRect(x, y, rx - 6, ry - 8, rw + 12, rh + 16)) {
                g_dragSlider = i;
                renderTabSliderApply(i, x);
                return;
            }
            continue;
        }
        if (d.kind == RK_TOGGLE) rnToggleRect(i, rx, ry, rw, rh);
        else                     rnCycleRect(i, rx, ry, rw, rh);
        if (!inRect(x, y, rx, ry, rw, rh)) continue;
        const int dir = (x < rx + rw / 2) ? -1 : 1;
        if (d.kind == RK_TOGGLE) {
            int* p = (int*)d.ptr;
            *p = *p ? 0 : 1;
            // LOW SPEC overrides the whole pipeline rather than tweaking it,
            // so it is not a preset change: the preset the user picked comes
            // back untouched when the mode is switched off.
            if (d.core && d.ptr != &g_cfg.lowSpec) markRenderCustom();
            // a few toggles own runtime state beyond the config value
            if (d.ptr == &g_cfg.lightCache)
                rt_enable_light_cache(g_cfg.lightCache != 0);
            if (d.ptr == &g_cfg.lodEnabled && g_cfg.lodEnabled &&
                g_cfg.farDistChunks < 16.f)
                g_cfg.farDistChunks = 96.f;
        } else if (d.kind == RK_TRACE) {
            g_cfg.cleanMode = g_cfg.cleanMode ? 0 : 1;
            rt_set_trace_dist(g_cfg.cleanMode ? fminf(g_cfg.traceDist, 160.f)
                                              : g_cfg.traceDist);
        } else if (d.kind == RK_PRESET) {
            int p = g_cfg.renderPreset + dir;
            if (p < 0) p = RP_CUSTOM - 1;
            if (p >= RP_CUSTOM) p = 0;
            renderPresetApply(p);
        } else if (d.kind == RK_MAXFPS) {
            g_cfg.maxFps = maxFpsNext(g_cfg.maxFps, dir);
        } else if (d.kind == RK_ENGINE) {
            g_cfg.renderBackend = dir > 0 ? 1 : 0;
        } else if (d.kind == RK_POOL) {
            int k = poolSlotsIndex(*(float*)d.ptr) + dir;
            if (k < 0) k = kPoolSlotsCount - 1;
            if (k >= kPoolSlotsCount) k = 0;
            *(float*)d.ptr = kPoolSlots[k];
        } else if (d.kind == RK_CYCLE) {
            int* p = (int*)d.ptr;
            if (d.cycleCount > 0) *p = (*p + dir + d.cycleCount) % d.cycleCount;
        } else if (d.kind == RK_RESET) {
            atmoResetDefaults();
        }
        config_save();
        return;
    }
}

// ---------------------------------------------------------------- infra tab
// Interactive control rects are recorded while drawing (the layout is
// dynamic: it depends on the GPU count), and consumed by uiClick/uiSetMouse.
int  g_ifModeRect[4] = {};   // GPU MODE cycle box
int  g_ifSplitRect[4] = {};  // dual-mode split slider track
bool g_ifSplitShown = false;
constexpr int IF_DRAG_SPLIT = 100; // g_dragSlider id for the split slider

void fmtSize(unsigned long long bytes, char* out, int n) {
    double mib = (double)bytes / 1048576.0;
    if (mib >= 1024.0) snprintf(out, (size_t)n, "%.1f GiB", mib / 1024.0);
    else               snprintf(out, (size_t)n, "%.0f MiB", mib);
}

// composition bar: [ other apps | VoxelRT | free ]
void compBar(float x, float y, float w, float h, float fOther, float fSelf) {
    if (fOther < 0.f) fOther = 0.f;
    if (fSelf < 0.f) fSelf = 0.f;
    if (fOther + fSelf > 1.f) fOther = 1.f - fSelf;
    rect(x, y, w, h, 0.08f, 0.08f, 0.10f, 0.9f);              // free
    float wo = w * fOther;
    rect(x, y, wo, h, 0.42f, 0.44f, 0.48f, 1.f);              // other apps
    rect(x + wo, y, w * fSelf, h, 0.13f, 0.72f, 0.62f, 1.f);  // VoxelRT
    borderRect(x, y, w, h, 1.f, 0.6f, 0.6f, 0.65f, 1.f);
}

float legendChip(float x, float y, float r, float g, float b,
                 const char* label) {
    rect(x, y, 10.f, 10.f, r, g, b, 1.f);
    borderRect(x, y, 10.f, 10.f, 1.f, 0.5f, 0.5f, 0.55f, 0.8f);
    setCol(0.80f, 0.80f, 0.85f, 1.f);
    drawText(x + 15.f, y + 1.f, 1.0f, label);
    return x + 15.f + (float)textW(label, 1.0f) + 22.f;
}

void compLegend(float x, float y) {
    x = legendChip(x, y, 0.42f, 0.44f, 0.48f, "OTHER APPS");
    x = legendChip(x, y, 0.13f, 0.72f, 0.62f, "VOXELRT");
    legendChip(x, y, 0.10f, 0.10f, 0.13f, "FREE");
}

const char* gpuModeName(int m) {
    switch (m) {
        case 0:  return "SINGLE GPU 0";
        case 1:  return "SINGLE GPU 1";
        case 2:  return "DUAL SPLIT";
        default: return "?";
    }
}

void infraSplitApply(int mouseX) {
    float t = (float)(mouseX - g_ifSplitRect[0]) / (float)g_ifSplitRect[2];
    t = t < 0.f ? 0.f : (t > 1.f ? 1.f : t);
    float v = 0.25f + t * 0.5f; // GPU0 row share: 25%..75%
    v = roundf(v / 0.05f) * 0.05f;
    if (v < 0.25f) v = 0.25f;
    if (v > 0.75f) v = 0.75f;
    if (fabsf(v - g_cfg.gpuSplit) > 1e-4f) {
        g_cfg.gpuSplit = v;
        config_save();
    }
}

void infraTabDraw() {
    const HwInfo& hw = hwinfoPoll();
    int ngpu = rt_gpu_count();
    int mode = rt_gpu_mode();
    float x = (float)opContentX();
    float w = (float)opContentW();
    float y = (float)opRowY(0); // baseline cursor, walks downward
    char buf[160], bTot[24], bUsed[24];
    g_ifSplitShown = false;

    if (ngpu <= 0) {
        setCol(0.9f, 0.9f, 0.92f, 1.f);
        drawText(x, y, 1.0f, "no CUDA-capable GPU found");
        return;
    }
    for (int k = 0; k < ngpu; ++k) {
        const HwGpu* g = (k < hw.gpuCount) ? &hw.gpu[k] : nullptr;
        bool active = (mode == 2) || (mode == k);
        // header: GPU k, marketing name, ACTIVE tag
        setCol(0.95f, 0.95f, 0.95f, 1.f);
        snprintf(buf, sizeof(buf), "GPU %d", k);
        drawText(x, y, 1.0f, buf);
        setCol(0.85f, 0.85f, 0.60f, 1.f);
        const char* nm = (g && g->name[0]) ? g->name : rt_gpu_name(k);
        drawText(x + 56.f, y, 1.0f, nm);
        if (active) {
            setCol(0.30f, 0.85f, 0.70f, 1.f);
            drawText(x + w - textW("RENDERING", 1.0f), y, 1.0f, "RENDERING");
        }
        y -= 22.f;
        // utilization
        if (g && g->valid) {
            snprintf(buf, sizeof(buf), "UTIL %3.0f%%    MEM CTRL %3.0f%%",
                     g->utilGpu, g->utilMem);
        } else {
            snprintf(buf, sizeof(buf), "utilization unavailable (no NVML)");
        }
        setCol(0.80f, 0.80f, 0.85f, 1.f);
        drawText(x, y, 1.0f, buf);
        y -= 18.f;
        // VRAM composition bar + sizes
        unsigned long long total = g ? g->memTotal : 0;
        unsigned long long used  = g ? g->memUsed : 0;
        unsigned long long self  = g ? g->memSelf : 0;
        if (self > used) self = used;
        compBar(x, y, w, 16.f,
                total ? (float)(used - self) / (float)total : 0.f,
                total ? (float)self / (float)total : 0.f);
        y -= 20.f;
        if (total) {
            fmtSize(used, bUsed, sizeof(bUsed));
            fmtSize(total, bTot, sizeof(bTot));
            snprintf(buf, sizeof(buf), "VRAM  %s / %s", bUsed, bTot);
        } else {
            snprintf(buf, sizeof(buf), "VRAM  unavailable");
        }
        setCol(0.70f, 0.70f, 0.75f, 1.f);
        drawText(x, y, 1.0f, buf);
        y -= 16.f;
        compLegend(x, y);
        y -= 36.f;
    }
    // system RAM
    {
        setCol(0.95f, 0.95f, 0.95f, 1.f);
        drawText(x, y, 1.0f, "SYSTEM RAM");
        y -= 18.f;
        unsigned long long used = hw.ramTotal > hw.ramAvail
                                      ? hw.ramTotal - hw.ramAvail : 0;
        unsigned long long self = hw.ramSelf < used ? hw.ramSelf : used;
        compBar(x, y, w, 16.f,
                hw.ramTotal ? (float)(used - self) / (float)hw.ramTotal : 0.f,
                hw.ramTotal ? (float)self / (float)hw.ramTotal : 0.f);
        y -= 20.f;
        fmtSize(used, bUsed, sizeof(bUsed));
        fmtSize(hw.ramTotal, bTot, sizeof(bTot));
        snprintf(buf, sizeof(buf), "RAM  %s / %s", bUsed, bTot);
        setCol(0.70f, 0.70f, 0.75f, 1.f);
        drawText(x, y, 1.0f, buf);
        y -= 16.f;
        compLegend(x, y);
        y -= 38.f;
    }
    // GPU strategy: click the box to cycle SINGLE GPU 0 / 1 / DUAL SPLIT
    setCol(0.95f, 0.95f, 0.95f, 1.f);
    drawText(x, y + 6.f, 1.0f, "GPU MODE");
    {
        int bx = (int)x + RN_LBL_W, by = (int)y, bw = RN_CTRL_W, bh = RN_CTRL_H;
        g_ifModeRect[0] = bx; g_ifModeRect[1] = by;
        g_ifModeRect[2] = bw; g_ifModeRect[3] = bh;
        bool hover = inRect(g_mx, g_my, bx, by, bw, bh);
        if (hover)
            setTip("Render strategy: one card, or split the frame across two");
        if (hover) rect((float)bx, (float)by, (float)bw, (float)bh,
                        0.35f, 0.55f, 0.85f, 0.9f);
        else       rect((float)bx, (float)by, (float)bw, (float)bh,
                        0.10f, 0.10f, 0.14f, 0.85f);
        borderRect((float)bx, (float)by, (float)bw, (float)bh, 1.f,
                   0.6f, 0.6f, 0.65f, 1.f);
        setCol(1.f, 1.f, 1.f, 1.f);
        drawTextCentered(bx + bw * 0.5f, by + bh * 0.5f, 1.0f,
                         gpuModeName(mode));
        y -= 34.f;
    }
    // dual split ratio (only meaningful in DUAL mode)
    if (mode == 2) {
        setCol(0.95f, 0.95f, 0.95f, 1.f);
        drawText(x, y + 6.f, 1.0f, "GPU 0 SHARE");
        int sx = (int)x + RN_LBL_W, sy = (int)y + 4;
        g_ifSplitRect[0] = sx; g_ifSplitRect[1] = sy;
        g_ifSplitRect[2] = RN_CTRL_W; g_ifSplitRect[3] = 12;
        g_ifSplitShown = true;
        if (inRect(g_mx, g_my, sx - 6, sy - 8, RN_CTRL_W + 12, 28))
            setTip("Fraction of frame rows rendered by GPU 0 (dual mode)");
        float t = (g_cfg.gpuSplit - 0.25f) / 0.5f;
        rect((float)sx, (float)sy, (float)RN_CTRL_W, 12.f,
             0.08f, 0.08f, 0.10f, 0.9f);
        rect((float)sx, (float)sy, RN_CTRL_W * t, 12.f,
             0.13f, 0.72f, 0.62f, 1.f);
        borderRect((float)sx, (float)sy, (float)RN_CTRL_W, 12.f, 1.f,
                   0.6f, 0.6f, 0.65f, 1.f);
        rect((float)sx + RN_CTRL_W * t - 4.f, (float)sy - 4.f, 8.f, 20.f,
             0.95f, 0.95f, 0.95f, 1.f);
        snprintf(buf, sizeof(buf), "%.0f%%", g_cfg.gpuSplit * 100.f);
        setCol(0.85f, 0.85f, 0.60f, 1.f);
        drawText((float)(sx + RN_CTRL_W + 14), (float)sy + 2.f, 1.0f, buf);
    }
}

// ---------------------------------------------------------------- overlay tab
// Row layout reuses the renderer tab rows (rnRowY / rnSliderRect /
// rnToggleRect / rnLabel / rnValueText). Rows:
//   0 CROSSHAIR toggle        1 size        2 brightness    3 opacity
//   4 VOXEL OUTLINE toggle    5 width       6 brightness    7 opacity
//   8 PLACEMENT PREVIEW toggle 9 width      10 brightness   11 opacity
constexpr int OV_SLIDERS[9] = { 1, 2, 3, 5, 6, 7, 10, 11, 13 };
constexpr int OV_TOGGLES[3] = { 0, 4, 8 };

void overlayToggleApply(int i) {
    if (i == 0)      g_cfg.crosshairEnabled = g_cfg.crosshairEnabled ? 0 : 1;
    else if (i == 4) g_cfg.outlineEnabled   = g_cfg.outlineEnabled   ? 0 : 1;
    else             g_cfg.previewEnabled   = g_cfg.previewEnabled   ? 0 : 1;
    config_save();
}

void overlaySliderApply(int i, int mouseX) {
    int x, y, w, h;
    rnSliderRect(i, x, y, w, h);
    float t = (float)(mouseX - x) / (float)w;
    t = t < 0.f ? 0.f : (t > 1.f ? 1.f : t);
    float v = t;
    if (i == 1)       v = roundf(4.f + t * 36.f);               // crosshair size 4..40
    else if (i == 5)  v = roundf((1.f + t * 7.f) * 0.5f) * 0.5f; // outline width 1..8
    else if (i == 9)  v = roundf((1.f + t * 5.f) * 0.5f) * 0.5f; // preview width 1..6
    else if (i == 11) v = roundf((0.05f + t * 0.95f) / 0.05f) * 0.05f; // preview opacity 0.05..1
    else if (i == 13) v = roundf((1.f + t * 59.f) * 2.f) * 0.5f;       // slide seconds 1..60
    else              v = roundf((0.1f + t * 0.9f) / 0.05f) * 0.05f; // brightness/opacity 0.1..1
    bool changed = false;
    switch (i) {
        case 1:  if (v != g_cfg.crosshairSize)       { g_cfg.crosshairSize = v; changed = true; } break;
        case 2:  if (v != g_cfg.crosshairBrightness) { g_cfg.crosshairBrightness = v; changed = true; } break;
        case 3:  if (v != g_cfg.crosshairOpacity)    { g_cfg.crosshairOpacity = v; changed = true; } break;
        case 5:  if (v != g_cfg.outlineThickness)    { g_cfg.outlineThickness = v; changed = true; } break;
        case 6:  if (v != g_cfg.outlineBrightness)   { g_cfg.outlineBrightness = v; changed = true; } break;
        case 7:  if (v != g_cfg.outlineOpacity)      { g_cfg.outlineOpacity = v; changed = true; } break;
        case 9:  if (v != g_cfg.previewThickness)    { g_cfg.previewThickness = v; changed = true; } break;
        case 10: if (v != g_cfg.previewBrightness)   { g_cfg.previewBrightness = v; changed = true; } break;
        case 11: if (v != g_cfg.previewOpacity)      { g_cfg.previewOpacity = v; changed = true; } break;
        case 13: if (v != g_cfg.slideshowSeconds)    { g_cfg.slideshowSeconds = v; changed = true; } break;
    }
    if (changed) config_save();
}

void overlayTabDraw() {
    // ---- crosshair
    rnLabel(0, "CROSSHAIR");
    rnToggleDraw(0, g_cfg.crosshairEnabled != 0, "Center crosshair (on/off)");
    rnLabel(1, "CROSSHAIR SIZE");
    rnSliderDraw(1, g_cfg.crosshairSize, 4.f, 40.f, "%.0f PX",
                 "Crosshair size in pixels");
    rnLabel(2, "CROSSHAIR BRIGHTNESS");
    rnSliderDraw(2, g_cfg.crosshairBrightness, 0.1f, 1.f, "%.2f",
                 "Crosshair colour strength (white scale)");
    rnLabel(3, "CROSSHAIR OPACITY");
    rnSliderDraw(3, g_cfg.crosshairOpacity, 0.1f, 1.f, "%.2f",
                 "Crosshair transparency (0.1 = faint)");
    // ---- voxel outline
    rnLabel(4, "VOXEL OUTLINE");
    rnToggleDraw(4, g_cfg.outlineEnabled != 0,
                 "Wire outline around the voxel under the crosshair");
    rnLabel(5, "OUTLINE WIDTH");
    rnSliderDraw(5, g_cfg.outlineThickness, 1.f, 8.f, "%.1f PX",
                 "Outline line width (pixels)");
    rnLabel(6, "OUTLINE BRIGHTNESS");
    rnSliderDraw(6, g_cfg.outlineBrightness, 0.1f, 1.f, "%.2f",
                 "Outline colour strength (white scale)");
    rnLabel(7, "OUTLINE OPACITY");
    rnSliderDraw(7, g_cfg.outlineOpacity, 0.1f, 1.f, "%.2f",
                 "Outline transparency (0.1 = faint)");
    // ---- placement preview
    rnLabel(8, "PLACEMENT PREVIEW");
    rnToggleDraw(8, g_cfg.previewEnabled != 0,
                 "Ghost of the block that would be placed (Shift+wheel place size)");
    rnLabel(9, "PREVIEW WIDTH");
    rnSliderDraw(9, g_cfg.previewThickness, 1.f, 6.f, "%.1f PX",
                 "Preview wire border width (pixels)");
    rnLabel(10, "PREVIEW BRIGHTNESS");
    rnSliderDraw(10, g_cfg.previewBrightness, 0.1f, 1.f, "%.2f",
                 "Preview colour strength (white scale)");
    rnLabel(11, "PREVIEW OPACITY");
    rnSliderDraw(11, g_cfg.previewOpacity, 0.05f, 1.f, "%.2f",
                 "Preview ghost transparency (0.05 = barely visible)");
    // ---- main menu background
    rnLabel(12, "HOME BACKGROUND");
    rnCycleDraw(12, g_cfg.menuMode ? "SLIDESHOW" : "SANDBOX",
                "Main menu background: the ray-traced sandbox, or a slideshow "
                "of the PNGs in config/slideshow next to the executable", false);
    rnLabel(13, "SLIDE SECONDS");
    rnSliderDraw(13, g_cfg.slideshowSeconds, 1.f, 60.f, "%.1f S",
                 "Seconds each slideshow image stays on screen");
    rnLabel(14, "SLIDE ORDER");
    rnCycleDraw(14, g_cfg.slideshowRandom ? "RANDOM" : "SEQUENTIAL",
                "Play the slideshow in file-name order or at random", false);
    rnLabel(15, "SLIDES");
    {
        char scan[48];
        snprintf(scan, sizeof(scan), "RESCAN (%d FILES)", slideshowCount());
        rnActionDraw(15, scan, "Rescan config/slideshow and restart the slideshow");
    }
}


// ---------------------------------------------------------------- legal tab
// Third-party notices (THIRD_PARTY_NOTICES.md, compiled in through
// src/third_party_notices.h). The body is plain wrapped text; the rows are
// laid out once and cached, so both the drawing code and optContentHeight()
// measure exactly the same thing.
struct NoticeLine { int section; bool title; std::string text; };
std::vector<NoticeLine> g_noticeLines;   // built lazily, cache key = width

constexpr int LG_TITLE_H = 22;   // section title row
constexpr int LG_LINE_H  = 16;   // body text line
constexpr int LG_GAP     = 18;   // gap after a section
constexpr int LG_CHAR_W  = 6;    // approximate advance at scale 1

int noticeMaxCells() {
    int cells = (opContentW() - 6) / LG_CHAR_W;
    return cells < 24 ? 24 : cells;
}

// Greedy word wrap of one paragraph into `cells` cells per line.
void wrapNoticeParagraph(const char* text, int cells, int section,
                         std::vector<NoticeLine>& out) {
    std::string line;
    const char* p = text;
    while (*p) {
        while (*p == ' ') ++p;
        const char* w = p;
        while (*w && *w != ' ') ++w;
        if (w == p) break;
        std::string word(p, w);
        if (!line.empty() && (int)(line.size() + 1 + word.size()) > cells) {
            out.push_back({ section, false, line });
            line.clear();
        }
        if (!line.empty()) line += ' ';
        line += word;
        p = w;
    }
    if (!line.empty()) out.push_back({ section, false, line });
}

// Build (or rebuild after a resize) the wrapped notices. The body text is
// plain text with '-' bullets and blank lines, so blank lines become a
// small gap and lines starting with '-' keep their bullet.
void buildNoticeLines() {
    static int cachedWidth = -1;
    const int cells = noticeMaxCells();
    if (cachedWidth == cells && !g_noticeLines.empty()) return;
    cachedWidth = cells;
    g_noticeLines.clear();
    for (int i = 0; i < NOTICE_COUNT; ++i) {
        g_noticeLines.push_back({ i, true, NOTICES[i].title });
        std::string body = NOTICES[i].body;
        // split into paragraphs on newlines, wrapping each
        size_t pos = 0;
        std::string para;
        auto flushPara = [&]() {
            if (para.empty()) return;
            wrapNoticeParagraph(para.c_str(), cells, i, g_noticeLines);
            para.clear();
        };
        while (pos <= body.size()) {
            size_t nl = body.find('\n', pos);
            if (nl == std::string::npos) nl = body.size();
            std::string ln = body.substr(pos, nl - pos);
            if (ln.empty() || ln == "---") {
                flushPara();
            } else if (ln.compare(0, 2, "- ") == 0) {
                flushPara();
                // a bullet: keep the marker, wrap the rest with an indent
                wrapNoticeParagraph(ln.c_str(), cells, i, g_noticeLines);
            } else if (ln.size() >= 2 && ln[0] == ' ' && ln[1] == ' ') {
                // indented continuation: wrap as its own paragraph
                flushPara();
                wrapNoticeParagraph(ln.c_str(), cells, i, g_noticeLines);
            } else {
                if (!para.empty()) para += ' ';
                para += ln;
            }
            if (nl == body.size()) break;
            pos = nl + 1;
        }
        flushPara();
        g_noticeLines.push_back({ i, false, "" }); // gap marker
    }
}

void legalTabDraw() {
    buildNoticeLines();
    char buf[192];
    float x = (float)opContentX();
    float y = (float)opRowY(0);
    setCol(0.92f, 0.92f, 0.97f, 1.f);
    drawText(x, y, 1.0f, "Third-party notices");
    y -= LG_TITLE_H;
    setCol(0.62f, 0.62f, 0.70f, 1.f);
    snprintf(buf, sizeof(buf), "%d bundled components  -  full text: THIRD_PARTY_NOTICES.md",
             NOTICE_COUNT);
    drawText(x, y, 1.0f, buf);
    y -= LG_TITLE_H;
    for (const NoticeLine& ln : g_noticeLines) {
        if (ln.title) {
            setCol(0.88f, 0.86f, 0.55f, 1.f);
            drawText(x, y, 1.0f, ln.text.c_str());
            y -= LG_TITLE_H;
        } else if (ln.text.empty()) {
            y -= LG_GAP;
        } else {
            setCol(0.76f, 0.76f, 0.83f, 1.f);
            drawText(x, y, 1.0f, ln.text.c_str());
            y -= LG_LINE_H;
        }
        // stop drawing well below the viewport; the scissor clips anyway
        if (y < (float)opViewBottom() - 200.f) break;
    }
}

// Height of the legal tab content, in pixels (for the scroll range).
// Declared at namespace scope below, next to optContentHeight().
static int legalContentHeightImpl() {
    buildNoticeLines();
    int h = LG_TITLE_H * 2;   // header + subtitle
    for (const NoticeLine& ln : g_noticeLines)
        h += ln.title ? LG_TITLE_H : (ln.text.empty() ? LG_GAP : LG_LINE_H);
    return h;
}

// ---------------------------------------------------------------- draw
// ---------------------------------------------------------------- options scroll
// Content height of the active tab, in pixels. The rows are laid out from
// opRowY(0): the last row's anchor is `last` below that origin and reaches
// `below` pixels past it. OP_HEAD reserves the room the first row needs
// above its anchor (the scissor would otherwise cut it), OP_TAIL leaves a
// gap under the last row when the content is scrolled to the end.
// legal-tab content height lives in the anonymous namespace (it needs the
// wrapped-line cache); expose it where optContentHeight() can see it.
int uiLegalContentHeight() { return legalContentHeightImpl(); }

int optContentHeight() {
    int last = 0, below = 0;
    switch (g_optTab) {
        case TAB_LEGAL: return uiLegalContentHeight();
        case TAB_RENDER:
            last = 6 + (RT_ROW_COUNT - 1) * RN_ROW +
                   rowHeadersExtra(RENDER_ROWS, RT_ROW_COUNT, RT_ROW_COUNT - 1);
            below = 10; break;
        case TAB_WORLD:
            last = 6 + (WORLD_ROW_COUNT - 1) * RN_ROW +
                   rowHeadersExtra(WORLD_ROWS, WORLD_ROW_COUNT, WORLD_ROW_COUNT - 1);
            below = 10; break;
        case TAB_INTERFACE: last = 6 + 15 * RN_ROW;           below = 8;  break;
        case TAB_HARDWARE:
            below = (int)(rt_gpu_count() > 0 ? rt_gpu_count() : 1) * 180 + 40;
            break;
        default: {
            int rows[ACT_COUNT];
            int n = keybindRows(rows);
            last = 6 + (n - 1) * KB_ROW;                     below = 0;
            break;
        }
    }
    return OP_HEAD + last + below + OP_TAIL;
}

// Ease the drawn offset towards the wheel target. Called once per frame.
void optScrollStep() {
    g_optScrollMax = (float)(optContentHeight() - opViewH());
    if (g_optScrollMax < 0.f) g_optScrollMax = 0.f;
    if (g_optScrollTarget > g_optScrollMax) g_optScrollTarget = g_optScrollMax;
    if (g_optScrollTarget < 0.f) g_optScrollTarget = 0.f;
    // Frame-rate independent easing: the same feel at 24 or 144 fps. tau is
    // the time constant; ~40 ms settles in about 3 frames at 60 fps.
    const float tau = 0.040f;
    const float k = 1.f - expf(-g_dt / tau);
    g_optScroll += (g_optScrollTarget - g_optScroll) * k;
    if (fabsf(g_optScrollTarget - g_optScroll) < 0.35f) g_optScroll = g_optScrollTarget;
}

// Clip the tab content to the viewport so rows never spill over the panel
// border, the sidebar or the Back button.
void optContentClipBegin() {
    glEnable(GL_SCISSOR_TEST);
    const int x = opContentX();
    const int y = opViewBottom();
    const int w = opContentW();
    const int h = opViewH();
    glScissor(x, y, w, h);
}
void optContentClipEnd() { glDisable(GL_SCISSOR_TEST); }

// Scrollbar on the right edge of the content area: track + thumb + arrows.
void optScrollbarDraw() {
    if (g_optScrollMax <= 0.5f) return;
    const float x = (float)(opX() + OP_W - 18);
    const float top = (float)opViewTop();
    const float bot = (float)opViewBottom();
    const float h = top - bot;
    rect(x, bot, 6.f, h, 1.f, 1.f, 1.f, 0.06f);
    const float vis = (float)opViewH() / (float)(opViewH() + g_optScrollMax);
    float th = h * vis;
    if (th < 24.f) th = 24.f;
    const float t = g_optScrollMax > 0.f ? g_optScroll / g_optScrollMax : 0.f;
    const float ty = top - th - t * (h - th);
    rect(x, ty, 6.f, th, 0.62f, 0.68f, 0.78f, 0.95f);
}

// The label of a bound key. The names come from the neutral key table
// (the X11 ones), so they read the same as before the port.
void keyLabel(int ks, char* out, int outSize) {
    const char* s = keyName((KeyId)ks);
    if (!s) s = "?";
    int i = 0;
    for (; s[i] && i < outSize - 1; ++i) out[i] = s[i]; // keep case now
    out[i] = 0;
}

} // namespace

// Wrap the footer tooltip into at most maxLines lines that fit maxW pixels.
// Words are kept whole when possible; an over-long word is broken by
// characters. If it still overflows, the last line ends with "...".
static std::vector<std::string> wrapTipLines(const char* text, int maxW, int maxLines) {
    std::vector<std::string> lines;
    if (!text || !*text) return lines;
    if (maxW < 16) maxW = 16;
    if (maxLines < 1) maxLines = 1;
    auto fits = [&](const std::string& s) {
        return textW(s.c_str(), 1.f) <= maxW;
    };

    const std::string src(text);
    std::string line;
    bool truncated = false;
    size_t i = 0;
    while (i < src.size()) {
        while (i < src.size() && src[i] == ' ') ++i;
        if (i >= src.size()) break;
        if (line.empty() && (int)lines.size() >= maxLines) { truncated = true; break; }
        size_t j = i;
        while (j < src.size() && src[j] != ' ') ++j;
        std::string word = src.substr(i, j - i);
        i = j;

        std::string cand = line.empty() ? word : (line + " " + word);
        if (fits(cand)) { line = cand; continue; }

        // Start a new line for this word; no room left = truncated.
        const int used = (int)lines.size() + (line.empty() ? 0 : 1);
        if (used >= maxLines) { truncated = true; break; }
        if (!line.empty()) { lines.push_back(line); line.clear(); }

        if (fits(word)) { line = word; continue; }

        // A single word wider than the panel: break it by characters.
        while (!word.empty()) {
            if ((int)lines.size() >= maxLines) { truncated = true; break; }
            size_t cut = word.size();
            while (cut > 1 && !fits(word.substr(0, cut))) --cut;
            lines.push_back(word.substr(0, cut));
            word.erase(0, cut);
            if (!word.empty() && (int)lines.size() >= maxLines) truncated = true;
        }
        if (truncated) break;
    }
    if (!truncated && !line.empty()) {
        if ((int)lines.size() >= maxLines) truncated = true;
        else lines.push_back(line);
    }
    if (lines.empty()) {
        if (truncated) lines.push_back("...");
        return lines;
    }
    if (truncated) {
        std::string& last = lines.back();
        while (!last.empty() && !fits(last + "...")) last.pop_back();
        last += "...";
    }
    return lines;
}

// Number of the first/last currently visible options and the tab total,
// for the "DISPLAYING X-Y OF N TOTAL OPTIONS" header line.
static void optionRangeForTab(int& first, int& last, int& total) {
    first = last = total = 0;
    const int top = opViewTop(), bottom = opViewBottom();
    auto rowVisible = [&](int y, int h) {
        return y + h > bottom && y < top;
    };
    if (g_optTab == TAB_RENDER || g_optTab == TAB_WORLD) {
        int count = 0;
        const RowDef* rows = activeRows(count);
        int idx = 0;
        for (int i = 0; i < count; ++i) {
            if (rows[i].kind == RK_HDR || rows[i].kind == RK_RESET) continue;
            ++idx;
            if (rowVisible(rnRowY(i), 36)) {
                if (first == 0) first = idx;
                last = idx;
            }
        }
        total = idx;
    } else if (g_optTab == TAB_INTERFACE) {
        total = 16;
        for (int i = 0; i < total; ++i)
            if (rowVisible(rnRowY(i), 36)) {
                if (first == 0) first = i + 1;
                last = i + 1;
            }
    } else if (g_optTab == TAB_CONTROLS) {
        int rows[ACT_COUNT];
        const int n = keybindRows(rows);
        total = n;
        for (int r = 0; r < n; ++r) {
            const int y = opRowY(6 + r * KB_ROW);
            if (rowVisible(y, KB_ROW)) {
                if (first == 0) first = r + 1;
                last = r + 1;
            }
        }
    } else if (g_optTab == TAB_HARDWARE) {
        total = 1 + (rt_gpu_count() >= 2 ? 1 : 0);
        first = 1;
        last = total;
    }
    if (total > 0 && first == 0) { first = 1; last = total; }
}

// ---- options screen
void uiOptionsDraw() {
    g_tooltip[0] = 0; // rebuilt from hover every frame
    if (const char* t = std::getenv("VOXELRT_SMOKE_TIP")) setTip(t); // smoke
    optScrollStep();
    rect(0, 0, (float)g_winW, (float)g_winH, 0.f, 0.f, 0.f, 0.55f);
    rect((float)opX(), (float)opY(), OP_W, OP_H, 0.05f, 0.05f, 0.08f, 0.92f);
    borderRect((float)opX(), (float)opY(), OP_W, OP_H, 2.f,
               0.7f, 0.7f, 0.75f, 1.f);
    // sidebar
    rect((float)opX(), (float)opY(), OP_SIDE, OP_H, 0.03f, 0.03f, 0.05f, 0.5f);
    setCol(1.f, 1.f, 1.f, 1.f);
    drawText(opX() + 16.f, opY() + OP_H - 44.f, 1.5f, "Options");
    // same order as the enum: render, world, overlay, hardware, controls, legal
    const char* tabs[OPT_TAB_COUNT] = { "Render", "World", "Interface", "Hardware", "Controls", "Legal" };
    // the selected tab keeps a bar that slides between the rows
    {
        const float want = (float)(opY() + OP_H - 90 - g_optTab * 46);
        // the first frame: the bar is where it belongs, it does not sweep in
        if (g_sideSelY <= 0.f) g_sideSelY = want;
        else g_sideSelY = smoothTo(g_sideSelY, want, 0.075f, g_dt);
        const int ry = (int)lroundf(g_sideSelY);
        rect(opX() + 12.f, (float)ry, OP_SIDE - 24.f, 38.f,
             0.30f, 0.55f, 0.90f, 0.9f);
        // the leading edge of the bar
        rect(opX() + 12.f, (float)ry, 3.f, 38.f,
             0.55f, 0.85f, 1.f, 0.95f);
    }
    for (int i = 0; i < OPT_TAB_COUNT; ++i) {
        int ry = opY() + OP_H - 90 - i * 46;
        const bool selTab = (i == g_optTab);
        const bool hover = inRect(g_mx, g_my, opX() + 12, ry, OP_SIDE - 24, 38);
        const float hv = hoverAnim(widgetKey(tabs[i], widgetX(opX() + 12),
                                             widgetY(ry)), hover);
        if (!selTab && hv > 0.002f)
            rect(opX() + 12.f, (float)ry, OP_SIDE - 24.f, 38.f,
                 1.f, 1.f, 1.f, 0.10f * hv);
        borderRect(opX() + 12.f, (float)ry, OP_SIDE - 24.f, 38.f, 1.f,
                   0.5f, 0.5f, 0.55f, 0.8f);
        setCol(1.f, 1.f, 1.f, 1.f);
        drawText(opX() + 24.f, ry + 13.f, 1.0f, tabs[i]);
    }
    button(opX() + 12.f, opY() + 12.f, 120, 34, "Back", g_mx, g_my, 1.0f);

    // Header status line: small, dark, near the bottom of the 56 px header
    // band (same font size as the footer tooltip).
    {
        int first = 0, last = 0, total = 0;
        optionRangeForTab(first, last, total);
        if (total > 0) {
            char status[96];
            snprintf(status, sizeof(status),
                     "DISPLAYING %d-%d OF %d TOTAL OPTIONS", first, last, total);
            setCol(0.38f, 0.42f, 0.50f, 1.f);
            drawText((float)opContentX(), (float)(opViewTop() + 8), 1.0f, status);
        }
    }

    const char* defaultTip = "";
    // the content of a tab fades and slides in when the tab is switched
    const float saveFade = g_fade;
    g_fade = saveFade * g_tabAnim;
    optContentClipBegin();
    if (g_optTab == TAB_RENDER) {
        rowsTabDraw(RENDER_ROWS, RT_ROW_COUNT);
        defaultTip = "General graphics, lens effects and the ray-tracing preference settings  -  wheel scrolls";
    } else if (g_optTab == TAB_WORLD) {
        rowsTabDraw(WORLD_ROWS, WORLD_ROW_COUNT);
        defaultTip = "World geometry, sky and atmosphere, clouds, fog and celestial bodies  -  wheel scrolls";
    } else if (g_optTab == TAB_INTERFACE) {
        overlayTabDraw();
        defaultTip = "Crosshair, outline, preview and the main-menu background - changes apply instantly";
    } else if (g_optTab == TAB_HARDWARE) {
        infraTabDraw();
        defaultTip = "GPU strategy applies instantly (the world re-uploads)";
    } else if (g_optTab == TAB_LEGAL) {
        legalTabDraw();
        defaultTip = "Third-party licenses of everything bundled or linked";
    } else {
        defaultTip = "Click a binding, then press a key  (double-tap JUMP toggles fly)";
        int rows[ACT_COUNT];
        int n = keybindRows(rows);
        char btnLabel[32];
        for (int r = 0; r < n; ++r) {
            int i = rows[r];
            int rx, ry, rw, rh;
            keybindRowRect(r, rx, ry, rw, rh);
            const unsigned key = widgetKey(actionName(i), widgetX(rx),
                                            widgetY(ry));
            if (inRect(g_mx, g_my, rx, ry, rw, rh))
                setTip("Click, then press a key (Esc cancels)");
            setCol(0.9f, 0.9f, 0.92f, 1.f);
            drawText((float)rx, ry + (rh - LP_EM) * 0.5f, 1.0f, actionName(i));
            if (g_bindWait == i) snprintf(btnLabel, sizeof(btnLabel), "...");
            else keyLabel(g_cfg.bind[i], btnLabel, sizeof(btnLabel));
            float bx = rx + rw - KB_BTN_W;
            float by = ry + (rh - KB_BTN_H) * 0.5f;
            const bool hover = inRect(g_mx, g_my, (int)bx, (int)by, KB_BTN_W, KB_BTN_H);
            const float hv = hoverAnim(key, hover);
            if (g_bindWait == i) rect(bx, by, KB_BTN_W, KB_BTN_H,
                                      0.85f, 0.60f, 0.20f, 0.95f);
            else               rect(bx, by, KB_BTN_W, KB_BTN_H,
                                      0.10f + 0.25f * hv, 0.10f + 0.45f * hv,
                                      0.14f + 0.71f * hv, 0.85f + 0.05f * hv);
            borderRect(bx, by, KB_BTN_W, KB_BTN_H, 1.f,
                       0.6f + 0.4f * hv, 0.6f + 0.4f * hv, 0.65f + 0.35f * hv, 1.f);
            setCol(1.f, 1.f, 1.f, 1.f);
            drawTextCentered(bx + KB_BTN_W * 0.5f, by + KB_BTN_H * 0.5f,
                             1.0f, btnLabel);
        }
        if (g_bindWait >= 0) defaultTip = "Press a key  (Esc cancel)";
    }
    optContentClipEnd();
    g_fade = saveFade;
    optScrollbarDraw();
    // tooltip / hint line (replaces the old per-tab footers): the text fades
    // in when it changes, so moving between controls does not pop
    {
        const char* tipText = g_tooltip[0] ? g_tooltip : defaultTip;
        if (strcmp(tipText, g_tipShown) != 0) {
            snprintf(g_tipShown, sizeof(g_tipShown), "%s", tipText);
            g_tipAlpha = 0.f;
        }
        g_tipAlpha = smoothTo(g_tipAlpha, 1.f, 0.06f, g_dt);
        int tx = opContentX() < 8 ? 8 : opContentX();
        const int panelRight = opX() + OP_W - 14;
        const int winRight = g_winW - 10;
        const int right = panelRight < winRight ? panelRight : winRight;
        constexpr int TIP_LINE_H = 18;
        const int maxLines = std::max(1, (OP_FOOTER_H - 16) / TIP_LINE_H + 1);
        std::vector<std::string> lines =
            wrapTipLines(g_tipShown, right - tx, maxLines);
        if (!lines.empty()) {
            const int n = (int)lines.size();
            const int blockH = 16 + (n - 1) * TIP_LINE_H;
            float ty = (float)(opY() + (OP_FOOTER_H - blockH) / 2);
            if (ty < 4.f) ty = 4.f;
            if (ty > (float)(g_winH - LP_EM - 4)) ty = (float)(g_winH - LP_EM - 4);
            setCol(0.85f, 0.85f, 0.60f, g_tipAlpha);
            for (int k = 0; k < n; ++k) {
                const float ly = ty + (float)((n - 1 - k) * TIP_LINE_H);
                drawText((float)tx, ly, 1.0f, lines[(size_t)k].c_str());
            }
        }
    }

}

void uiOptionsClick(int x, int y) {
    for (int i = 0; i < OPT_TAB_COUNT; ++i) {
        int ry = opY() + OP_H - 90 - i * 46;
        if (inRect(x, y, opX() + 12, ry, OP_SIDE - 24, 38)) {
            setOptTab(i);
            return;
        }
    }
    if (inRect(x, y, opX() + 12, opY() + 12, 120, 34)) {
        uiBackToPause();
        return;
    }

    if (g_optTab == TAB_HARDWARE) {
        if (inRect(x, y, g_ifModeRect[0], g_ifModeRect[1],
                   g_ifModeRect[2], g_ifModeRect[3])) {
            int nModes = rt_gpu_count() >= 2 ? 3 : 1;
            g_cfg.gpuMode = (g_cfg.gpuMode + 1) % nModes;
            config_save();
            return;
        }
        if (g_ifSplitShown &&
            inRect(x, y, g_ifSplitRect[0] - 6, g_ifSplitRect[1] - 8,
                   g_ifSplitRect[2] + 12, g_ifSplitRect[3] + 16)) {
            g_dragSlider = IF_DRAG_SPLIT;
            infraSplitApply(x);
            return;
        }
        return;
    }

    if (g_optTab == TAB_RENDER || g_optTab == TAB_WORLD) {
        renderTabClick(x, y);
        return;
    }

    if (g_optTab == TAB_INTERFACE) {
        int bx, by, bw, bh;
        for (int k = 0; k < 9; ++k) {
            int i = OV_SLIDERS[k];
            rnSliderRect(i, bx, by, bw, bh);
            if (inRect(x, y, bx - 6, by - 8, bw + 12, bh + 16)) {
                g_dragSlider = i;
                overlaySliderApply(i, x);
                return;
            }
        }
        for (int k = 0; k < 3; ++k) {
            int i = OV_TOGGLES[k];
            rnToggleRect(i, bx, by, bw, bh);
            if (inRect(x, y, bx, by, bw, bh)) {
                overlayToggleApply(i);
                return;
            }
        }
        // menu background cycles + rescan button
        for (int i = 12; i <= 14; ++i) {
            if (i == 13) continue; // slider handled above
            rnCycleRect(i, bx, by, bw, bh);
            if (!inRect(x, y, bx, by, bw, bh)) continue;
            if (i == 12) g_cfg.menuMode = g_cfg.menuMode ? 0 : 1;
            else         g_cfg.slideshowRandom = g_cfg.slideshowRandom ? 0 : 1;
            config_save();
            return;
        }
        rnCycleRect(15, bx, by, bw, bh);
        if (inRect(x, y, bx, by, bw, bh)) {
            slideshowReload();
            return;
        }
    } else if (g_optTab == TAB_CONTROLS) {
        int rows[ACT_COUNT];
        int n = keybindRows(rows);
        for (int r = 0; r < n; ++r) {
            int rx, ry, rw, rh;
            keybindRowRect(r, rx, ry, rw, rh);
            if (inRect(x, y, rx + rw - KB_BTN_W, ry + (rh - KB_BTN_H) / 2,
                       KB_BTN_W, KB_BTN_H)) {
                g_bindWait = rows[r];
                return;
            }
        }
    }
    return;
}

// ------------------------------------------------------------ screen hooks
void uiOptionsInit() {}  // the notices build lazily in legalTabDraw

void uiOptionsAnimStep() {
// the options tab content fades in again after a tab switch
g_tabAnim = smoothTo(g_tabAnim, 1.f, 0.065f, g_dt);
// and slides in from the right while it fades
g_contentShiftX = (g_screen == SCR_OPTIONS) ? (1.f - g_tabAnim) * 8.f : 0.f;
}

// a slider drag follows the mouse (called from uiSetMouse while the
// button is held)
void uiOptionsMouseDrag() {
    if (g_dragSlider < 0) return;
    if (g_optTab == TAB_RENDER || g_optTab == TAB_WORLD)
        renderTabSliderApply(g_dragSlider, g_mx);
    else if (g_optTab == TAB_INTERFACE) overlaySliderApply(g_dragSlider, g_mx);
    else if (g_optTab == TAB_HARDWARE && g_dragSlider == IF_DRAG_SPLIT)
        infraSplitApply(g_mx);
}
void uiOptionsMouseUp() { g_dragSlider = -1; }
void uiOptionsEndInteract() { g_bindWait = -1; g_dragSlider = -1; }
void uiOptionsCloseOverlay() { g_bindWait = -1; g_dragSlider = -1; }
void uiOptionsSetTab(int tab) { setOptTab(tab); }
bool uiOptionsWaitingForKey() { return g_bindWait >= 0; }

void uiOptionsBindKeySym(int ks) {
if (g_bindWait < 0) return;
if (ks != KEY_ESCAPE) {
    g_cfg.bind[g_bindWait] = ks;
    config_save();               // dynamic save on change
}
g_bindWait = -1;
}

void uiOptionsScrollBy(int dir) {
const float step = 64.f; // one wheel notch
// measure the content here as well: the first wheel event can arrive
// before uiDraw has computed the limits
const float maxScroll = (float)(optContentHeight() - opViewH());
g_optScrollMax = maxScroll > 0.f ? maxScroll : 0.f;
g_optScrollTarget += (dir > 0 ? -step : step);
if (g_optScrollTarget < 0.f) g_optScrollTarget = 0.f;
if (g_optScrollTarget > g_optScrollMax) g_optScrollTarget = g_optScrollMax;
}

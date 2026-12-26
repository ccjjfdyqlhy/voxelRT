// V2RT (Vivid Voxels Ray Traced) - voxel engine with CUDA path tracing.
// Window/display: X11 + GLX (legacy GL blit of the ray-traced frame).
//
// Infinite world: the world extends without bounds along all three axes
// (terrain generates for Y in [-128, 8192], horizon at Y = 1). The player
// position is kept in window-local float coordinates (see world.h), so
// rendering/physics precision never degrades; the ABSOLUTE position is
// reconstructed exactly with GMP arbitrary-precision arithmetic
// (window origin int64 + local offset) and shown in the HUD (F3 toggles,
// off by default).
//
// The app starts in a main menu (ray-traced demo world as the animated
// background): Continue / Scenes (create, rename, delete, open) / Options /
// Quit. ESC in game: pause menu (resume / options / save & menu).
//
// Controls (defaults; rebindable in ESC -> OPTIONS -> KEYBIND):
//   WASD move, Space jump, double-tap Space toggle fly, Shift sprint,
//   E item catalog, X clear slot, F3 HUD, Shift+F3 all debug overlays,
//   F1 hide/show all gameplay UI, F2 screenshot, 1..9 / wheel select slot,
//   LMB break, RMB place, T or / command console (Tab completes, `help`
//   lists ~50 commands: mv, time, weather, give, set/fill, sel, preset...),
//   Enter fullscreen map, M corner minimap
// Startup: the splash card and the title intro are click/key-to-skip.
//
// Persistence:
//   config.cfg             - graphics options + keybinds (saved on change)
//   saves/<scene>/set_*    - per-set chunk snapshots (grow with exploration)
//   saves/<scene>/journal.bin - incremental edit journal
//   saves/<scene>/state.bin   - world/player state
//   saves/<scene>/meta.bin    - scene metadata (name, dates, play time)
//   saves/last.txt            - last opened scene (Continue button)

// The OpenGL extension prototypes (the buffer objects of the CUDA/GL
// interop): the Mesa headers declare them with this macro.
#define GL_GLEXT_PROTOTYPES

#include <array>
#include <atomic>
#include <vector>
#include <algorithm>
#include <chrono>
#include <thread>
#include <future>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <system_error>

#include "platform.h"     // platLocalTime, platMkdir (Windows port groundwork)
#include "platform/gl.h"  // the OpenGL headers (windows.h first on Windows)
#include "platform/window.h"  // the window / GL / input layer
#include "platform/keycodes.h"
#include "platform/coords.h"
#include "renderer.h"
#include "materials.h"
#include "water.h"
#include "terrain.h"
#include "rt3/rt3_backend.h"
#include "world.h"
#include "physics.h"
#include "physics/physics_world.h"
#include "ui.h"
#include "ui_engine.h"      // g_gameUiHidden (F1 hides the game hotbar)
#include "tools.h"
#include "vol_entities.h"
#include "entities.h"
#include "weather.h"
#include "title_intro.h"   // startup title sequence clock
#include "splash.h"         // studio card while the device initialises
#include "config.h"
#include "adaptive.h"
#include "app_state.h"
#include "savegame.h"
#include "particles.h"
#include "fluid.h"
#include "textures.h"
#include "console.h"        // in-game command console (T or /)
#include "slideshow.h"      // main-menu slideshow background
#include "mapui.h"          // minimap + fullscreen map (Enter)

namespace {

constexpr int WIN_W = 1280;
constexpr int WIN_H = 720;
constexpr float PICK_DIST = 7.f;

// ------------------------------------------------------------------ globals
bool       g_running = true;
bool       g_fullscreen = false;     // F11: fullscreen is currently on
bool       g_windowResized = false;  // ConfigureNotify: retarget the tracer
std::array<bool, 65536> g_keys{};


World  g_world;
World  g_menuWorld;      // static demo background behind the main menu
bool   g_menuReady = false;
bool   g_worldReady = false;   // g_world.init() has run (safe to syncGPU)
int    g_appliedGpuMode = 0;
int    g_appliedBackend = 0;   // renderer backend actually in use
int    g_appliedVsync = -1;    // swap interval we last pushed to GLX
float  g_appliedGpuSplit = 0.5f;
double g_menuDayTime = 210.0;
double g_animTime = 210.0;   // continuous animation clock; not reset at midnight
double g_windTime = 210.0;   // cloud drift clock: the INTEGRAL of the wind speed
unsigned g_menuAccum = 1;
Player g_player;
ParticleSystem g_particles;
// The water the player places flows: see fluid.h.
FluidSim g_fluid;
// One fixed-step clock and one contact solver for the player, the rigid
// bodies, the debris and the fluid (src/physics/physics_world.h).
phys::PhysicsWorld g_physics;

unsigned g_accumFrame = 1;
unsigned g_accumSamples = 0; // effective path samples since last camera reset
bool     g_frozen = false;   // converged + time paused: stop re-rendering
bool     g_forceRender = false; // the buffers were just re-allocated (a
                                // resolution change): render once even if
                                // the frame is frozen, otherwise the fresh
                                // (black) buffer would never be filled
bool     g_needReset  = true;
float    g_appliedScale = -1.f;
float g_frameWorkMs = 0.f;   // the last frame's work time (excludes the cap)
float    g_appliedTrace = -1.f;
// cap for the RNG frame sequence. It must stay independent of max_accum_frames:
// the frame index drives the per-pixel RNG seed, so a frozen frame would make
// every continued frame re-sample the SAME noise pattern, which an EMA then
// blends toward -> noise suddenly grows once accumulation stops.
constexpr unsigned FRAME_CAP = 1u << 22;
float    g_zoom = 1.f;        // smoothed zoom factor (1 = normal view)
float    g_zoomLevel = 0.22f; // zoom depth, wheel-adjustable while zooming
float    g_prevEffFov = -1.f;
double   g_dayTime = 210.0;   // solar clock (s); 600 s per full day at 1X
                              // kept continuous so the 8-day moon cycle and
                              // the diurnal animations never jump at midnight
double   g_playSeconds = 0.0; // total time this world has been open
float    g_sphereRadius = 0.5f; // sphere placement radius (Shift+wheel)
int      g_blockSize = BSIZE_LARGE; // block placement size (Shift+wheel)
float3   g_prevEye { 0, 0, 0 }, g_prevFwd { 0, 0, 0 };
// Previous rendered camera pose for motion blur (window-local, shifted on
// recenter like g_prevEye).
float3   g_lensPrevEye { 0, 0, 0 }, g_lensPrevFwd { 0, 0, -1 };
float3   g_lensPrevRight { 1, 0, 0 }, g_lensPrevUp { 0, 1, 0 };
float    g_lensPrevTanHalf = 0.f;
bool     g_lensPrevValid = false;
float    g_prevExposure = -1.f; // frozen-frame invalidation
float    g_prevContrast = -1.f;
bool     g_prevTimeFlowing = true;
int      g_prevSpp = -1, g_prevDenoise = -1, g_prevTemporal = -1;
int      g_prevBurst = -1, g_prevFreeze = -1;
int      g_prevBounces = -1, g_prevShadows = -1, g_prevGi = -1, g_prevAo = -1;
int      g_prevCloudQ = -1, g_prevTonemap = -1, g_prevDenoiseR = -1;
float    g_prevCloudDensity = -1.f, g_prevDenoiseS = -1.f;
float    g_prevMaxAccum = -1.f;
bool     g_showHud = false;    // F3 toggles the info overlay
// Shift+F3: every debug overlay at once (the F3 HUD + the frame, world and
// simulation panels + the minimap).
bool     g_dbgFrame = false;
bool     g_dbgWorld = false;
bool     g_dbgSim   = false;
// F1: hide ALL gameplay UI (hotbar, HUD, crosshair, outlines, previews,
// tool overlay, minimap). Menus and the console stay. A short toast tells
// the player how to get the UI back.
bool     g_uiHidden = false;
char     g_uiToast[96] = "";
float    g_uiToastT = 0.f;    // seconds the toast still shows
int      g_fpsShown = 0;      // the main loop's smoothed fps (HUD + panels)
// Startup click-to-skip: while the splash card is up, any click (or key)
// skips the remaining hold and fades the card out at once. The title intro
// has its own skip (titleIntroSkip).
bool     g_splashActive = false;
bool     g_splashSkip = false;
float    g_frameMs = 0.f;      // the real duration of the last frame
double   g_lastSpaceTap = -1.0; // double-tap jump -> toggle fly

// ---- tools (tools.h declares the state)
WeatherSystem g_weather;       // biome-driven weather state machine

// The wind speed multiplier the sky is drifting at right now: the WIND SPEED
// option times the weather's gale factor. The menu background is not driven
// by the weather state machine (and the loading pre-render is, like the game).
static float currentWindSpeed() {
    const bool weather = g_app == APP_GAME || g_loading;
    return g_cfg.windSpeed * (weather ? g_weather.windMul : 1.f);
}
int      g_weatherBiome = -1;  // biome id sampled every 0.5 s
float    g_rainbowAmount = 0.f;
float    g_prevRain = 0.f;

static AtmoParams buildAtmoFromConfig(bool withWeather) {
    AtmoParams a{};
    a.model = g_cfg.atmoModel;
    a.skyBrightness = g_cfg.atmoSkyBrightness;
    a.rayleighR = g_cfg.atmoRayleighR;
    a.rayleighG = g_cfg.atmoRayleighG;
    a.rayleighB = g_cfg.atmoRayleighB;
    a.mieR = g_cfg.atmoMieR;
    a.mieG = g_cfg.atmoMieG;
    a.mieB = g_cfg.atmoMieB;
    a.mieAnisotropy = g_cfg.atmoMieGPhase;
    a.skyGround = g_cfg.atmoSkyGround;
    a.skySteps = g_cfg.atmoSkySteps;

    a.sunTemp = g_cfg.atmoSunTemp;
    a.sunSize = g_cfg.atmoSunSize;
    a.moonTemp = g_cfg.atmoMoonTemp;
    a.moonSize = g_cfg.atmoMoonSize;
    a.customMoon = g_cfg.atmoCustomMoon;
    a.moonTilt = g_cfg.atmoMoonTilt;
    a.moonLatitude = g_cfg.atmoMoonLat;
    a.moonOffset = g_cfg.atmoMoonOffset;
    a.realMoon = g_cfg.atmoRealMoon;

    a.starMode = g_cfg.atmoStarMode;
    a.starsAmount = g_cfg.atmoStarsAmount;
    a.starsBrightness = g_cfg.atmoStarsBrightness;

    a.auroraMode = g_cfg.atmoAuroraMode;
    a.auroraBrightness = g_cfg.atmoAuroraBrightness;
    a.auroraR = g_cfg.atmoAuroraR;
    a.auroraG = g_cfg.atmoAuroraG;
    a.auroraB = g_cfg.atmoAuroraB;
    a.auroraMoonFade = g_cfg.atmoAuroraMoonFade;
    a.auroraSamples = g_cfg.atmoAuroraSamples;

    a.cloudPhase = g_cfg.atmoCloudPhase;
    a.cloudShadowAmount = g_cfg.atmoCloudShadows;
    a.cloudL0Enabled = g_cfg.atmoCloudL0;
    a.cloudL0Coverage = g_cfg.atmoCloudL0Cov;
    a.cloudL0Height = g_cfg.atmoCloudL0Height;
    a.cloudL0Tallness = g_cfg.atmoCloudL0Tall;
    a.cloudL0Scale = g_cfg.atmoCloudL0Scale;
    a.cloudL1Enabled = g_cfg.atmoCloudL1;
    a.cloudL1Coverage = g_cfg.atmoCloudL1Cov;
    a.cloudL1Height = g_cfg.atmoCloudL1Height;
    a.cloudL1Tallness = g_cfg.atmoCloudL1Tall;
    a.cloudL2Enabled = g_cfg.atmoCloudL2;
    a.cloudL2Coverage = g_cfg.atmoCloudL2Cov;
    a.cloudL2Height = g_cfg.atmoCloudL2Height;
    a.cloudL3Enabled = g_cfg.atmoCloudL3;
    a.cloudL3Coverage = g_cfg.atmoCloudL3Cov;
    a.cloudL3Height = g_cfg.atmoCloudL3Height;
    a.cumulonimbusMode = g_cfg.atmoCumulonimbus;
    a.lightningEnabled = g_cfg.atmoLightning;
    a.lightningBrightness = g_cfg.atmoLightningBright;

    a.vlFogEnabled = g_cfg.atmoVlFog;
    a.hazeAmount = g_cfg.atmoHaze;
    a.todFogEnabled = g_cfg.atmoTodFog;
    a.todFogMult = g_cfg.atmoTodFogMult;
    a.fogStartHeight = g_cfg.atmoFogHeight;
    a.fogMorning = g_cfg.atmoFogMorning;
    a.fogNoon = g_cfg.atmoFogNoon;
    a.fogEvening = g_cfg.atmoFogEvening;
    a.fogNight = g_cfg.atmoFogNight;
    a.fogRainAmount = g_cfg.atmoFogRain;
    a.fogMieR = g_cfg.atmoFogMieR;
    a.fogMieG = g_cfg.atmoFogMieG;
    a.fogMieB = g_cfg.atmoFogMieB;

    a.rainbowMode = g_cfg.atmoRainbowMode;
    a.rainbowBrightness = g_cfg.atmoRainbowBright;
    a.rainbowDistance = g_cfg.atmoRainbowDist;

    a.revTurbidity = g_cfg.atmoRevTurbidity;
    a.revThickness = g_cfg.atmoRevThickness;
    a.revFogMie = g_cfg.atmoRevFogMie;
    a.revFogRayleigh = g_cfg.atmoRevFogRayleigh;
    a.revFogRainMult = g_cfg.atmoRevFogRainMult;
    a.revFogSteps = g_cfg.atmoRevFogSteps;

    if (withWeather) {
        a.rainStrength = (g_weather.precip == 1)
            ? clampf(g_weather.precipRate / 200.f, 0.f, 1.f) : 0.f;
        a.thunderStrength = g_weather.cloudTowers;
        a.sandStorm = (g_weatherBiome == BIOME_DESERT &&
                       (g_weather.cur == W_STORM || g_weather.cur == W_FOG))
            ? clampf(g_weather.overcast, 0.f, 1.f) : 0.f;
        a.snowStorm = (g_weather.precip == 2)
            ? clampf(g_weather.precipRate / 80.f, 0.f, 1.f) : 0.f;
        a.biomeAurora = (g_weatherBiome == BIOME_ICE_SHEET ||
                         g_weatherBiome == BIOME_TUNDRA ||
                         g_weatherBiome == BIOME_TAIGA ||
                         g_weatherBiome == BIOME_PEAK) ? 1.0f
                      : (g_weatherBiome == BIOME_MOUNTAIN ? 0.5f : 0.0f);
        a.rainbowAmount = g_rainbowAmount;
    }
    return a;
}
double   g_weatherBiomeAt = 0.0;
int      g_paintHeld = 0;      // 0 none, 1 painting (LMB), 2 erasing (RMB)
char     g_selChord = 0;       // pending R/M transform chord
float    g_brushTimer = 0.f;   // dab pacing while the button is held
float    g_precipCarry = 0.f;  // fractional raindrop carry between frames
int      g_grabBody = -1;      // held body index
bool     g_handHeld = false;   // LMB is down on the hand tool (grip pose)
constexpr float SHOVE_J = 9.f;   // hand-tool tap impulse (velocity change)
// the hand tool's tap bookkeeping: how far the mouse travelled since the
// press (a tap moves less than a few pixels) and where the press hit
float    g_mouseTravel = 0.f;    // the mouse travel, accumulated per frame
float    g_handTravel = 0.f;     // the travel at the moment of the press
double   g_handHitX = 0, g_handHitY = 0, g_handHitZ = 0;
float3   g_handShove{};

inline int64_t floorDivM(int64_t v, int64_t d) {
    return v >= 0 ? v / d : -(((-v) + d - 1) / d);
}

WorldState collectState() {
    WorldState ws{};
    ws.playSeconds = g_playSeconds;
    ws.dayTime = g_dayTime;
    ws.winCX = g_world.winCX; ws.winCY = g_world.winCY; ws.winCZ = g_world.winCZ;
    ws.px = g_player.pos.x; ws.py = g_player.pos.y; ws.pz = g_player.pos.z;
    ws.vx = g_player.vel.x; ws.vy = g_player.vel.y; ws.vz = g_player.vel.z;
    ws.yaw = g_player.yaw; ws.pitch = g_player.pitch;
    ws.fly = g_player.fly ? 1 : 0;
    ws.onGround = g_player.onGround ? 1 : 0;
    Item slots[9];
    uiGetSlots(slots);
    for (int i = 0; i < 9; ++i) {
        ws.slotMat[i] = slots[i].mat;
        ws.slotShape[i] = (uint8_t)slots[i].shape;
    }
    Item inv[36];
    uiGetInventory(inv);
    for (int i = 0; i < 36; ++i) {
        ws.invMat[i] = inv[i].mat;
        ws.invShape[i] = (uint8_t)inv[i].shape;
    }
    ws.selected = (uint8_t)uiSelectedSlot();
    ws.sphereRadius = g_sphereRadius;
    ws.zoomLevel = g_zoomLevel;
    ws.blockSize = (uint8_t)g_blockSize;
    return ws;
}

// Write the world's pending set snapshots in small time slices. Dynamic
// fluid/body cells are lifted out exactly like the synchronous flush so a
// derived state is never frozen into a snapshot. Called only while the
// player is settled, so it cannot compound a slide/fall frame.
static void flushWorldSetsBudgeted(World& w, double budgetMs) {
    if (w.touchedSets.empty()) return;
    struct SavedCell { int sx, sy, sz; uint8_t m; };
    std::vector<SavedCell> dynamic;
    const int64_t oxs = w.originBlockX() * SUB_SCALE;
    const int64_t oys = w.originBlockY() * SUB_SCALE;
    const int64_t ozs = w.originBlockZ() * SUB_SCALE;
    auto addCell = [&](int64_t ax, int64_t ay, int64_t az) {
        const int sx = (int)(ax - oxs), sy = (int)(ay - oys),
                  sz = (int)(az - ozs);
        const uint8_t m = w.voxelAtSmall(sx, sy, sz);
        if (m != MAT_EMPTY) dynamic.push_back({sx, sy, sz, m});
    };
    for (const I64Key& k : g_fluid.ownedCells()) addCell(k.x, k.y, k.z);
    for (size_t bi = 0; bi < entityCount(); ++bi) {
        const VoxelBody* b = entityGet(bi);
        if (!b) continue;
        for (int64_t k : b->stamped) {
            int64_t x = (k >> 42) & 0x1FFFFF, y = (k >> 21) & 0x1FFFFF,
                    z = k & 0x1FFFFF;
            if (x & 0x100000) x |= ~0x1FFFFFLL;
            if (y & 0x100000) y |= ~0x1FFFFFLL;
            if (z & 0x100000) z |= ~0x1FFFFFLL;
            addCell(x, y, z);
        }
    }
    w.setTransientWrites(true);
    for (const SavedCell& c : dynamic)
        w.setSmallLocal(c.sx, c.sy, c.sz, MAT_EMPTY);
    save_flush_pending_sets(w, budgetMs);
    for (const SavedCell& c : dynamic)
        w.setSmallLocal(c.sx, c.sy, c.sz, c.m);
    w.setTransientWrites(false);
}

void applyState(const WorldState& ws) {
    g_playSeconds = ws.playSeconds;
    g_dayTime = ws.dayTime;
    // Resume the continuous animation clock for wave, wind and cloud motion.
    // Play time is the closest thing the old save format stores; dayTime
    // alone would rewind waves to morning every load.
    g_animTime = ws.playSeconds > 0.0 ? ws.playSeconds : ws.dayTime;
    g_windTime = g_animTime; // the cloud field resumes where it was saved
    g_world.winCX = ws.winCX; g_world.winCY = ws.winCY; g_world.winCZ = ws.winCZ;
    g_player.pos = f3(ws.px, ws.py, ws.pz);
    g_player.vel = f3(ws.vx, ws.vy, ws.vz);
    g_player.yaw = ws.yaw;
    g_player.pitch = clampf(ws.pitch, -1.55f, 1.55f);
    g_player.fly = ws.fly != 0;
    g_player.onGround = ws.onGround != 0;
    Item slots[9];
    for (int i = 0; i < 9; ++i) {
        slots[i].mat = ws.slotMat[i];
        // legacy saves: SHAPE_LARGE (0) and SHAPE_SMALL (1) both load as blocks
        slots[i].shape = ws.slotShape[i] == (uint8_t)SHAPE_SPHERE
                             ? SHAPE_SPHERE : SHAPE_BLOCK;
    }
    uiSetSlots(slots);
    uiSelectSlot(ws.selected < 9 ? ws.selected : 0);
    Item inv[36];
    for (int i = 0; i < 36; ++i) {
        inv[i].mat = ws.invMat[i];
        inv[i].shape = ws.invShape[i] == (uint8_t)SHAPE_SPHERE
                         ? SHAPE_SPHERE : SHAPE_BLOCK;
    }
    uiSetInventory(inv);
    if (ws.sphereRadius >= 0.1f) g_sphereRadius = ws.sphereRadius;
    if (ws.zoomLevel > 0.01f) g_zoomLevel = ws.zoomLevel;
    if (ws.blockSize <= (uint8_t)BSIZE_LARGE) g_blockSize = ws.blockSize;
}

// ------------------------------------------------------------------ app flow
// The render window: a cube of renderDistChunks chunks around the player, or
// - when window_chunks_x/y/z are set - a rectangular window. A scene that
// reaches far in one direction (a valley seen from its edge, a coastline)
// needs a window that is wide in X and deep in Z instead of a cube: the
// cube would have to grow to the far corner and blow up the memory.
void applyRenderWindow(World& w) {
    int cx = (int)g_cfg.windowChunksX;
    int cy = (int)g_cfg.windowChunksY;
    int cz = (int)g_cfg.windowChunksZ;
    if (cx > 0 && cy > 0 && cz > 0) w.setWindowChunks3(cx, cy, cz);
    else w.setWindowChunks((int)g_cfg.renderDistChunks);
}

// main-menu background: a static demo world rendered behind the menu,
// built once at startup (before any scene dir is active)
void ensureMenuWorld() {
    if (g_menuReady) return;
    g_menuWorld.init();
    g_menuWorld.setWindowChunks((int)g_cfg.renderDistChunks);
    g_menuWorld.winCX = 0; g_menuWorld.winCY = 0; g_menuWorld.winCZ = 0;
    g_menuWorld.setViewPosition(f3(24,9,92));
    // The title scene never uses LOD: the menu is a fixed showcase view over a
    // small demo world, so the far grid only costs frame time and shows coarse
    // proxy edges right where the eye sits. Exact voxels only, and the
    // options' LOD switch applies to the game world only.
    g_menuWorld.setLOD(false,(int)g_cfg.lodStartChunks,(int)g_cfg.farDistChunks);
    g_menuWorld.buildDemo();
    g_menuWorld.beginFarLOD();
    g_menuWorld.windowDirty = true;
    g_menuWorld.syncGPU();
    g_menuReady = true;
    g_menuAccum = 1;
}

// Release the sandbox world behind the main menu. It is only a backdrop:
// while the game runs it would hold a second window mirror, chunk cache and
// probe cache - as big as the game's - for nothing. The menu rebuilds it
// on demand (ensureMenuWorld), so it only exists while the menu is up.
void unloadMenuWorld() {
    if (!g_menuReady) return;
    g_menuWorld.unload();
    g_menuReady = false;
}

// ------------------------------------------------------------------ loading
// Scene loading runs as a state machine inside the main loop so a progress
// bar can be shown while the journal replays and the window is uploaded:
//   0 init world + start journal   1 incremental journal replay
//   2 demo build (fresh) + GPU sync 3 hold bar (min display time) + finish
int    g_loadStage = 0;
//   0 init + journal start   1 journal replay   2 demo build (fresh)
//   3 CPU window prepare     4 GPU upload      5 far-LOD build (+ first
//   game-view frames)          6 light pre-render (probe warm)   7 enter
float  g_loadProgress = 0.f;   // true 0..1 (phase-weighted)
float  g_loadShown = 0.f;      // displayed percent: eased towards the true
                               // value with a minimum rate, so it grows at a
                               // near-constant speed whatever the phases cost
double g_loadStart = 0.0;
double g_loadShownAt = 0.0;
bool   g_loadNeedDemo = false;
bool   g_loadNeedVoid = false;
bool   g_loadJournalAfterSeed = false;
int    g_loadPreset = SCENE_PRESET_DEMO;
char   g_loadScene[64] = "";
JournalReader g_loadJournal;
std::future<void> g_loadWindowTask;
bool g_loadPreparing=false;
std::chrono::steady_clock::time_point g_loadWindowStarted;
std::chrono::steady_clock::time_point g_loadStageStarted;
float  g_loadZoom = 0.f;       // 0 = window view, 1 = far-region view (eased)
int    g_loadLightFrames = 0;  // game-view frames rendered during the load
bool   g_loadUploaded = false; // stage 4 one-shot guard
double g_loadSpinStart = -1.0;   // when the window->LOD 1-turn spin began
constexpr int LOAD_LIGHT_FRAMES = 42; // probe-warm length (~0.5 s of frames)
// The chunks just OUTSIDE the render distance are prefetched while the
// loading screen is up. The far-LOD grid covers that region with coarse
// proxies, but the real chunks are still built when the window slides over
// them: two chunks of shell cover the walk out of the render distance, and
// the budget keeps the loading from growing without bounds.
constexpr int LOAD_PREFETCH_RADIUS = 2;        // chunks
constexpr double LOAD_PREFETCH_BUDGET_MS = 1200.0;
// The saved camera: the far grid is centred on it, so it has to be known
// before the far prefetch starts.
WorldState g_loadState;
bool g_loadHaveState = false;
std::atomic<int> g_loadPreloadDone{0};
std::atomic<int> g_loadPreloadTotal{0};
static bool g_autosaveSetFlushArmed = false;
void loadPreloadProgress(int done, int total) {
    g_loadPreloadTotal.store(total, std::memory_order_relaxed);
    g_loadPreloadDone.store(done, std::memory_order_relaxed);
}

double nowSeconds(); // defined in the input section below
void maybeRecenter(bool syncGPU = true);
static void renderLoadingGameFrame(); // the pre-render behind the loading UI

void startLoadingScene(const char* scene) {
    if (g_loading) return; // ignore re-entry (stray clicks during a load)
    snprintf(g_loadScene, sizeof(g_loadScene), "%s", scene);
    g_loading = true;
    g_loadStage = 0;
    g_loadProgress = 0.f;
    g_loadShown = 0.f;
    g_loadShownAt = nowSeconds();
    g_loadZoom = 0.f;
    g_loadLightFrames = 0;
    g_loadUploaded = false;
    g_loadSpinStart = -1.0;
    g_loadStart = nowSeconds();
    g_loadNeedDemo = false;
    g_loadNeedVoid = false;
    g_loadJournalAfterSeed = false;
    g_loadPreset = SCENE_PRESET_DEMO;
    g_loadJournal = JournalReader{};
    g_loadPreparing=false;
    g_loadPreloadDone.store(0, std::memory_order_relaxed);
    g_loadPreloadTotal.store(0, std::memory_order_relaxed);
}

// advance the loading state machine; returns true once the game is entered
bool stepLoading() {
    switch (g_loadStage) {
        case 0: { // init the world + decide preset/demo vs journal replay
            save_set_scene(g_loadScene);
            save_set_last_scene(g_loadScene);
            g_loadPreset = save_scene_preset(g_loadScene);
            g_fluid = FluidSim{};      // drop the old scene's particles/cells
            entitiesClear();           // drop the old scene's rigid bodies
            g_world.init();
            g_world.setTerrainEnabled(g_loadPreset != SCENE_PRESET_VOID);
            g_particles.clear();
            g_physics.clear();
            g_grabBody = -1;
            g_worldReady = true;
            applyRenderWindow(g_world);
            // The saved camera decides where the far grid - the region
            // BEYOND the render distance - is centred, so the state has to
            // be restored before the far prefetch starts. Otherwise the
            // whole loading phase prefetched the region around the camera
            // of the previous scene and had to do it again later.
            g_player=Player{};
            g_player.pos=f3(64.f,1.f,90.f);
            g_player.yaw=0.f;g_player.pitch=-.05f;
            g_loadHaveState = save_state_load(g_loadState);
            if(g_loadHaveState) {
                applyState(g_loadState);
            } else if (g_loadPreset == SCENE_PRESET_VOID) {
                // Void has no ground to stand on: start flying near the
                // single Light block, looking toward (0,0,0).
                g_player.pos = f3(4.f, 4.f, 8.f);
                g_player.yaw = -0.4636f;
                g_player.pitch = -0.45f;
                g_player.fly = true;
                g_player.onGround = false;
            }
            g_world.setViewPosition(g_player.pos+f3(0,Player::EYE,0));
            g_world.setLOD(g_cfg.lodEnabled && g_cfg.farDistChunks>0,(int)g_cfg.lodStartChunks,(int)g_cfg.farDistChunks);
            // The far grid is the region beyond the render distance. It is
            // prefetched from the very START of the loading, so its build
            // overlaps the journal replay and the preset seed - the two
            // long phases - instead of only the window preparation.
            g_world.beginFarLOD();
            const bool fresh = !save_world_exists();
            save_vol_entities_load(g_world);
            g_loadNeedDemo = fresh && g_loadPreset == SCENE_PRESET_DEMO;
            g_loadNeedVoid = fresh && g_loadPreset == SCENE_PRESET_VOID;
            const bool haveJournal = save_journal_begin(g_loadJournal);
            g_loadJournalAfterSeed = haveJournal && (g_loadNeedDemo || g_loadNeedVoid);
            if (g_loadNeedDemo || g_loadNeedVoid || !haveJournal) {
                g_loadStage = 2;
                g_loadProgress = g_loadNeedDemo ? 0.42f : 0.72f;
            } else {
                g_loadStage = 1;
                g_loadProgress = 0.02f;
            }
            return false;
        }
        case 1: { // incremental journal replay (time-budgeted per frame)
            bool done = false;
            double t0 = nowSeconds();
            while (!done && nowSeconds() - t0 < 0.004)
                save_journal_step(g_world, g_loadJournal, 512, done);
            g_loadProgress = 0.02f + 0.38f * save_journal_progress(g_loadJournal);
            if (done) { g_loadProgress = 0.40f; g_loadStage = 2; }
            return false;
        }
        case 2: { // preset seed (fresh world)
            if (g_loadNeedDemo) {
                g_world.buildDemo();
                g_loadNeedDemo = false;
                g_loadProgress = 0.43f;
                return false;
            }
            if (g_loadNeedVoid) {
                g_world.setLargeAbs(0, 0, 0, MAT_LIGHT);
                g_loadNeedVoid = false;
                g_loadProgress = 0.43f;
                return false;
            }
            // Fresh demo/void saves can still carry MCP journal edits (e.g.
            // spawned atmospheric entities). Seeds go first, then replay.
            if (g_loadJournalAfterSeed) {
                bool done = false;
                double t0 = nowSeconds();
                while (!done && nowSeconds() - t0 < 0.004)
                    save_journal_step(g_world, g_loadJournal, 512, done);
                g_loadProgress = 0.43f + 0.17f * save_journal_progress(g_loadJournal);
                if (!done) return false;
                g_loadJournalAfterSeed = false;
                g_loadProgress = 0.60f;
                g_loadStage = 3;
                g_loadStageStarted = std::chrono::steady_clock::now();
                return false;
            }
            g_loadProgress = 0.44f;
            g_loadStage = 3;
            g_loadStageStarted = std::chrono::steady_clock::now();
            return false;
        }
        case 3: { // prepare the restored window while the menu keeps rendering
            if(!g_loadPreparing) {
                // The camera was restored in stage 0 (the far prefetch needs
                // it); only the recentring is left: centering before
                // preparing avoids another large rebuild on the first
                // gameplay frame. Only CPU data is touched below.
                maybeRecenter(false);
                g_world.setViewPosition(g_player.pos+f3(0,Player::EYE,0));
                g_world.windowDirty=true;
                g_world.beginFarLOD(); // overlaps the expensive CPU terrain build
                g_loadWindowStarted=std::chrono::steady_clock::now();
                g_loadWindowTask=std::async(std::launch::async,[](){
                    g_world.prepareWindow();
                    // Every saved chunk in the scene is warmed into the
                    // cache, not just the first render-distance window.
                    // Empty snapshots are skipped by the preloader; the
                    // lazy set path still restores them on approach.
                    save_preload_scene_chunks(g_world, loadPreloadProgress);
                    // The chunks just outside the render distance are
                    // generated too, so walking out of the window does not
                    // have to build the terrain on the spot.
                    g_world.prefetchBeyondWindow(LOAD_PREFETCH_RADIUS,
                                                 LOAD_PREFETCH_BUDGET_MS);
                });
                g_loadPreparing=true;
                return false;
            }
            if(g_loadWindowTask.wait_for(std::chrono::seconds(0))!=std::future_status::ready) {
                // window preparation -> saved-chunk preload -> procedural
                // prefetch just beyond the render distance
                const float prep=g_world.preparationProgress();
                const int total=g_loadPreloadTotal.load(std::memory_order_relaxed);
                const int done=g_loadPreloadDone.load(std::memory_order_relaxed);
                const float saveP=total>0?std::min(1.f,(float)done/(float)total):1.f;
                float phase;
                if(prep<1.f)phase=0.55f*prep;
                else if(saveP<1.f)phase=0.55f+0.30f*saveP;
                else phase=0.85f+0.15f*g_world.prefetchProgress();
                g_loadProgress=.44f+.26f*phase;
                return false;
            }
            g_loadWindowTask.get();g_loadPreparing=false;
            double cpuMs=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-g_loadWindowStarted).count();
            fprintf(stderr,"load: CPU window prepared in background %.1f ms\n",cpuMs);
            g_loadProgress=0.70f;
            g_loadStage=4;
            g_loadStageStarted=std::chrono::steady_clock::now();
            return false;
        }
        case 4: { // GPU upload (main thread owns the CUDA resources), then a
                  // short hold so the cube sweep is visible
            if(!g_loadUploaded) {
                auto uploadStarted=std::chrono::steady_clock::now();
                g_world.syncGPU(); // GPU resource ownership stays on the main thread
                double uploadMs=std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-uploadStarted).count();
                fprintf(stderr,"load: GPU submission %.1f ms; far grid %d³\n",
                        uploadMs,g_world.farLOD().size);
                g_loadUploaded=true;
                g_loadStageStarted=std::chrono::steady_clock::now();
                return false;
            }
            float held=std::chrono::duration<float>(
                std::chrono::steady_clock::now()-g_loadStageStarted).count();
            g_loadProgress=0.70f+0.08f*fminf(held/0.45f,1.f);
            if(held>=0.45f){g_loadUploaded=false;g_loadProgress=0.78f;g_loadStage=5;
                            g_loadStageStarted=std::chrono::steady_clock::now();
                            if(g_loadSpinStart<0)g_loadSpinStart=nowSeconds();}
            return false;
        }
        case 5: { // far-LOD build: the blue LOD cube fills from the save's
                  // cached proxies + the procedural columns; game frames
                  // render so the stable-light probes warm behind the UI
            g_world.tickFarLOD();
            // the far grid counts as ready once it is applied to the GPU and
            // no rebuild is in flight -- NOT when a version number moves:
            // the async build often lands inside an earlier syncGPU(), long
            // before this stage begins
            bool ready = g_world.farLODReady();
            g_loadProgress=0.78f+0.14f*(ready?1.f:g_world.farBuildProgress());
            renderLoadingGameFrame();
            if(ready){
                // hold a beat after the sweep completes so the cube settles
                float held=std::chrono::duration<float>(
                    std::chrono::steady_clock::now()-g_loadStageStarted).count();
                if(held>=0.25f){
                    g_loadProgress=0.92f;g_loadStage=6;
                    g_loadStageStarted=std::chrono::steady_clock::now();
                }
            }
            return false;
        }
        case 6: { // light pre-render: keep tracing the saved camera's view so
                  // the stable-light probes converge before the player takes
                  // over; the converged frame is the one the game starts on
            renderLoadingGameFrame();
            g_loadProgress=0.92f+0.08f*fminf((float)g_loadLightFrames/(float)LOAD_LIGHT_FRAMES,1.f);
            // don't cut the window->LOD handover animation short: the spin
            // (0.9 s) and the zoom out (0.8 s) play out before the game takes
            // over -- the whole point of this schematic
            bool handoverDone = g_loadSpinStart < 0 ||
                nowSeconds() - g_loadSpinStart >= 0.9 + 0.8;
            if(g_loadLightFrames>=LOAD_LIGHT_FRAMES && handoverDone){
                g_loadProgress=1.f;g_loadStage=7;
                g_loadStageStarted=std::chrono::steady_clock::now();
            }
            return false;
        }
        default: { // hold the finished view a beat, then enter the game
            g_loadProgress = 1.f;
            renderLoadingGameFrame();
            if (nowSeconds() - g_loadStart < 0.30) return false;
            // the loading pre-render left a converged frame from the exact
            // game camera: keep it instead of restarting the accumulation
            g_frozen = false;
            g_zoom = 1.f;
            g_lensPrevValid = false;
            g_prevExposure = -1.f; // force invalidation-state refresh
            g_lastSpaceTap = -1.0;
            g_prevEye = g_player.pos; g_prevFwd = playerForward(g_player);
            consoleSetOpen(false);   // the new scene starts with clean overlays
            mapSetFullscreen(false);
            mapReset();              // the sampled maps showed the old world
            g_uiHidden = false;      // F1/Shift+F3 states never carry over
            g_dbgFrame = g_dbgWorld = g_dbgSim = false;
            g_uiToastT = 0.f;
            uiResume();
            g_app = APP_GAME;
            g_loading = false;
            // The sandbox world behind the main menu is only a backdrop. In
            // SANDBOX mode it would hold a second window mirror, chunk
            // cache and probe cache next to the game world's - it is
            // released here, and the menu rebuilds it when it is shown
            // again.
            if (g_cfg.menuMode == 0) unloadMenuWorld();
            return true;
        }
    }
    return true;
}

// one game-view frame rendered behind the loading UI: the saved camera, the
// configured quality. Warms the stable-light probe cache and converges the
// temporal accumulation, so entering the game hands over a finished image.
static void renderLoadingGameFrame() {
    g_world.syncGPU(); // active world: probes + any pending slots stream in
    CamParams cam{};
    float3 eye = g_player.pos + f3(0, Player::EYE, 0);
    float3 cfwd = playerForward(g_player);
    float3 cr = norm3(cross3(cfwd, f3(0, 1, 0)));
    cam.pos = eye; cam.fwd = cfwd; cam.right = cr; cam.up = norm3(cross3(cr, cfwd));
    cam.tanHalfFov = tanf(g_cfg.fov * 0.5f * 3.14159265f / 180.f);
    cam.aspect = (float)rt_width() / (float)rt_height();
    cam.exposure = 1.15f * g_cfg.brightness;
    cam.contrast = g_cfg.contrast;
    cam.dayTime = (float)g_dayTime;
    cam.animTime = (float)g_animTime;
    cam.blend = 0.12f; // EMA: converges towards the clean frame
    cam.originX = (float)g_world.originX();
    cam.originY = (float)g_world.originY();
    cam.originZ = (float)g_world.originZ();
    cam.width = rt_width(); cam.height = rt_height();
    cam.spp = 1;
    cam.denoise = g_cfg.renderDenoise;
    cam.bounces = g_cfg.renderBounces;
    cam.shadows = g_cfg.shadowsEnabled;
    cam.gi = g_cfg.giEnabled;
    cam.ao = g_cfg.aoEnabled;
    cam.cloudQuality = g_cfg.cloudQuality;
    cam.cloudDensity = g_cfg.cloudDensity * g_weather.cloudMul;
    cam.windTime = (float)g_windTime;
    cam.cloudTowers = g_weather.cloudTowers;
    cam.overcast = g_weather.overcast;
    cam.fogDensity = g_weather.fog;
    cam.atmo = buildAtmoFromConfig(true);
    cam.tonemapCurve = g_cfg.tonemapCurve;
    cam.denoiseStrength = g_cfg.denoiseStrength;
    cam.denoiseRadius = g_cfg.denoiseRadius;
    cam.denoiseFalloff = g_cfg.denoiseFalloff;
    cam.denoiseMinStrength = g_cfg.denoiseMinStrength;
        cam.denoiseVarianceGain = g_cfg.denoiseVarianceGain;
        cam.denoiseVarianceMax = g_cfg.denoiseVarianceMax;
    // An EMA of weight 0.12 holds about 1/0.12 paths: the filter stays at
    // its full strength here, the frame never converges.
    cam.accumSamples = rt_effective_samples(cam.blend, 1.f, 8.f);
    cam.rngSeed = g_cfg.rngSeed;
    cam.cloudCache = g_cfg.cloudCache;
    static int frame = 0;
    cam.frame = ++frame;
    setWaterParams(cam, g_animTime, g_world.originX(), g_world.originZ());
    if (g_cfg.lowSpec) rt_apply_low_spec(cam);
    rt_render(cam);
    ++g_loadLightFrames;
}

// ---------------------------------------------------------------- isometric
// The loading screen's schematic: a rotating glass cube of the render window
// (a mathematically regular hexagon -- all three edge families project to
// the same length), whose translucent cells light up with the load state
// (grey pending, teal generated, green on the GPU, gold lit), painter-sorted
// so the rotation reads through the glass. The first half second shows only
// the white wireframe, slowly turning. When loading hands over from the
// window to the far LOD the cube spins one fast full turn, then the view
// eases out: the window cube shrinks to its share of the far region while a
// larger blue LOD cube fades in AROUND it, concentric and proportional --
// the blue cube spans exactly the area the window cube used to fill, so the
// schematic's overall footprint never changes size. Every animation runs
// through cubic/quintic eases.
static float lerpf2(float a, float b, float t) { return a + (b - a) * t; }
static float easeInOutCubic(float t) {
    t = t < 0.f ? 0.f : (t > 1.f ? 1.f : t);
    return t < 0.5f ? 4.f * t * t * t : 1.f - powf(-2.f * t + 2.f, 3.f) * 0.5f;
}
static float smoothStep01(float a, float b, float x) {
    float t = (x - a) / (b - a);
    t = t < 0.f ? 0.f : (t > 1.f ? 1.f : t);
    return t * t * (3.f - 2.f * t);
}
static void isoPt(float rx, float rz, float y, float s, float ox, float oy,
                  float* px, float* py) {
    *px = ox + (rx - rz) * s * 0.8660254f;
    *py = oy + y * s - (rx + rz) * s * 0.5f;
}
static void isoQuad(const float* c /*4x3 rotated cube coords*/, float s,
                    float ox, float oy, float r, float g, float b, float a) {
    float X[4], Y[4];
    for (int i = 0; i < 4; ++i)
        isoPt(c[i * 3], c[i * 3 + 2], c[i * 3 + 1], s, ox, oy, &X[i], &Y[i]);
    glBegin(GL_QUADS);
    glColor4f(r, g, b, a);
    for (int i = 0; i < 4; ++i) glVertex2f(X[i], Y[i]);
    glEnd();
}

void drawLoadingScreen() {
    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    glOrtho(0, g_winW, 0, g_winH, -1, 1);
    glMatrixMode(GL_MODELVIEW);  glLoadIdentity();
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    // the world being loaded renders behind (from the far-LOD stage on): a
    // lighter veil lets it show through
    uiHudRect(0.f, 0.f, (float)g_winW, (float)g_winH, 0.f, 0.f, 0.f,
              g_loadStage >= 5 ? 0.35f : 0.60f);
    char title[96];
    snprintf(title, sizeof(title), "Loading %s", g_loadScene);
    float tw = (float)uiHudTextW(title, 2.f);
    uiHudText((g_winW - tw) * 0.5f, g_winH - 96.f, 2.f, title);

    // ---- the displayed percent: eased with a minimum climb rate, so it
    // grows at a near-constant speed whatever the phases cost
    double now = nowSeconds();
    float dt = (float)fmax(0.0, now - g_loadShownAt);
    g_loadShownAt = now;
    float gap = g_loadProgress - g_loadShown;
    if (gap > 0.f)
        g_loadShown += fminf(gap, fmaxf(gap * 4.f, 0.13f) * fmaxf(dt, 1.f / 120.f));
    else
        g_loadShown = g_loadProgress;

    // ---- geometry of the schematic
    const int N = g_world.winChunksX;
    const int agg = N > 20 ? (N + 19) / 20 : 1;   // chunks per schematic cell
    const int NC = (N + agg - 1) / agg;           // cells per cube axis
    const int farSize = g_world.farLOD().size > 0
                            ? g_world.farLOD().size : N;
    // far-cube cells, aggregated so one face stays under ~40x40 quads
    const int farAgg = farSize > 40 ? (farSize + 39) / 40 : 1;
    const int FC = (farSize + farAgg - 1) / farAgg;

    // ---- animations (all non-linear)
    double tStart = now - g_loadStart;
    // the window->LOD handover: one fast full turn (0.9 s, cubic ease)
    // followed by the zoom out (0.8 s)
    float spin = 0.f, zoomT = 0.f;
    if (g_loadSpinStart > 0) {
        double st = now - g_loadSpinStart;
        spin = 6.2831853f * easeInOutCubic((float)(st / 0.9));
        zoomT = easeInOutCubic((float)((st - 0.9) / 0.8));
    }
    float yaw = 0.22f * (float)tStart + spin;     // the slow base rotation
    // the cells only fade in after the half-second wireframe introduction
    float cellAlpha = 0.42f * smoothStep01(0.5, 0.9, tStart);

    // scales: the window cube fills the schematic at the start; zoomed out,
    // the far cube spans exactly that original area while the window cube
    // shrinks to its share of it (both stay concentric: the iso projection
    // of a cube's centre is exactly (ox, oy), whatever its size)
    float sBase = fminf((float)g_winH * 0.36f / ((float)N * 2.42f),
                        (float)g_winW * 0.40f / ((float)N * 2.45f));
    float sWin = sBase * lerpf2(1.f, (float)N / (float)farSize, zoomT);
    float sFar = sBase * (float)N / (float)farSize; // constant footprint
    float ox = (float)g_winW * 0.5f, oy = (float)g_winH * 0.46f;
    float cy = (float)N * 0.5f;                   // rotation pivot (cube centre)
    float cosY = cosf(yaw), sinY = sinf(yaw);
    // rotate a cube-space point about the vertical axis through the centre
    auto rot = [&](float x, float z, float* rx, float* rz) {
        float dx = x - cy, dz = z - cy;
        *rx = dx * cosY + dz * sinY + cy;
        *rz = -dx * sinY + dz * cosY + cy;
    };
    // face order for the painter sorts: fixed axis + coordinate
    const int faceAxis[5] = {1, 0, 0, 2, 2};       // 0=x 1=y 2=z
    const int facePos[5]  = {1, 1, 0, 1, 0};       // 1 = high side

    // ---- the far LOD cube: a larger translucent blue cube around the
    // window cube -- the far region with the detail window nested in its
    // centre. Its cells sweep in with the builder's column order and it
    // fades in with the zoom, spanning exactly the area the window cube
    // started with. All five faces draw BEFORE the golden window cube, so
    // the detail window stays clearly readable inside the blue shell.
    const bool farCubeOn = g_world.lodEnabled() && zoomT > 0.01f;
    int farOrder[5]; float farDepth[5];
    auto drawFarFace = [&](int f) {
        const int axis = faceAxis[f], hi = facePos[f];
        const float Ff = (float)farSize;
        const float fcy = Ff * 0.5f;
        auto frot = [&](float x, float z, float* rx, float* rz) {
            float dx = x - fcy, dz = z - fcy;
            *rx = dx * cosY + dz * sinY + fcy;
            *rz = -dx * sinY + dz * cosY + fcy;
        };
        // the builder sweeps the coarse band z-major: each face cell lights
        // with the far-grid column its footprint starts in (the near band's
        // half-chunk columns are counted in the percent, not in this sweep)
        float fp = g_world.farCoarseProgress();
        long cols = (long)(fp * Ff * Ff);
        float shade = axis == 1 ? 1.f : (axis == 0 ? 0.80f : 0.66f);
        for (int a = 0; a < FC; ++a)
            for (int b = 0; b < FC; ++b) {
                float u0 = (float)(a * farAgg), v0 = (float)(b * farAgg);
                float u1 = fminf(Ff, u0 + (float)farAgg);
                float v1 = fminf(Ff, v0 + (float)farAgg);
                // the builder sweeps columns z-major: each face cell lights
                // with the far-grid column its footprint starts in
                float colX = axis == 0 ? (hi ? Ff : 0.f) : u0;
                float colZ = axis == 2 ? (hi ? Ff : 0.f) : (axis == 1 ? v0 : u0);
                bool done = (long)colZ * (long)farSize + (long)colX < cols;
                float p[4][3];
                if (axis == 1) { // top: corners (x,z) at y=F
                    float xx[4] = {u0, u1, u1, u0}, zz[4] = {v0, v0, v1, v1};
                    for (int i = 0; i < 4; ++i) { p[i][0] = xx[i]; p[i][1] = Ff; p[i][2] = zz[i]; }
                } else if (axis == 0) { // x plane: (z,y)
                    float zz[4] = {u0, u1, u1, u0}, yy[4] = {v0, v0, v1, v1};
                    for (int i = 0; i < 4; ++i) { p[i][0] = hi ? Ff : 0.f; p[i][1] = yy[i]; p[i][2] = zz[i]; }
                } else { // z plane: (x,y)
                    float xx[4] = {u0, u1, u1, u0}, yy[4] = {v0, v0, v1, v1};
                    for (int i = 0; i < 4; ++i) { p[i][0] = xx[i]; p[i][1] = yy[i]; p[i][2] = hi ? Ff : 0.f; }
                }
                float rc[12];
                for (int i = 0; i < 4; ++i) {
                    frot(p[i][0], p[i][2], &rc[i * 3], &rc[i * 3 + 2]);
                    rc[i * 3 + 1] = p[i][1];
                }
                isoQuad(rc, sFar, ox, oy,
                        (done ? 0.13f : 0.06f) * shade,
                        (done ? 0.33f : 0.10f) * shade,
                        (done ? 0.44f : 0.17f) * shade,
                        zoomT * (done ? 0.45f : 0.20f));
            }
    };
    if (farCubeOn) {
        for (int f = 0; f < 5; ++f) {
            farOrder[f] = f;
            float Ff = (float)farSize;
            float mx[3] = {Ff * 0.5f, Ff * 0.5f, Ff * 0.5f};
            mx[faceAxis[f]] = facePos[f] ? Ff : 0.f;
            float dx = mx[0] - Ff * 0.5f, dz = mx[2] - Ff * 0.5f;
            float rx = dx * cosY + dz * sinY + Ff * 0.5f;
            float rz = -dx * sinY + dz * cosY + Ff * 0.5f;
            farDepth[f] = rx + rz;                  // larger = closer
        }
        for (int i = 1; i < 5; ++i) {               // insertion sort, back first
            int o = farOrder[i]; float d = farDepth[i];
            int j = i - 1;
            while (j >= 0 && farDepth[j] > d) { farOrder[j + 1] = farOrder[j]; farDepth[j + 1] = farDepth[j]; --j; }
            farOrder[j + 1] = o; farDepth[j + 1] = d;
        }
        for (int fi = 0; fi < 5; ++fi) drawFarFace(farOrder[fi]);
    }

    // ---- the window cube: five faces (the bottom is never seen from above),
    // painter-sorted back to front so the rotation reads through the glass
    float total = (float)(N * N * N);
    float prepFront = g_loadStage >= 4 ? 1e9f
                          : g_world.preparationProgress() * total;
    float uploadFront = g_loadStage >= 5
                            ? 1e9f
                            : (g_loadStage == 4
                                   ? fminf(std::chrono::duration<float>(
                                         std::chrono::steady_clock::now() -
                                         g_loadStageStarted).count() / 0.35f,
                                       1.f)
                                   : 0.f) * total;
    float litFront = g_loadStage >= 7
                         ? 1e9f
                         : (float)g_loadLightFrames / (float)LOAD_LIGHT_FRAMES *
                               total;
    auto slotOf = [&](int cx, int cy, int cz) {
        return ((int64_t)cz * agg * N + (int64_t)cy * agg) * N +
               (int64_t)cx * agg; // first slot of the aggregated group
    };
    auto stateColor = [&](long slot, float* r, float* g, float* b) {
        if (slot < litFront)      { *r = 0.85f; *g = 0.66f; *b = 0.20f; }
        else if (slot < uploadFront) { *r = 0.16f; *g = 0.68f; *b = 0.45f; }
        else if (slot < prepFront)   { *r = 0.16f; *g = 0.45f; *b = 0.62f; }
        else                         { *r = 0.10f; *g = 0.12f; *b = 0.19f; }
    };
    // face order for the painter sort: fixed axis + coordinate (declared
    // above with the geometry, shared with the far cube)
    int order[5];
    float depth[5];
    for (int f = 0; f < 5; ++f) {
        order[f] = f;
        float mx[3] = {cy, cy, cy};
        mx[faceAxis[f]] = facePos[f] ? (float)N : 0.f;
        float rx, rz; rot(mx[0], mx[2], &rx, &rz);
        depth[f] = rx + rz;                        // larger = closer
    }
    // insertion sort ascending (back first)
    for (int i = 1; i < 5; ++i) {
        int o = order[i]; float d = depth[i];
        int j = i - 1;
        while (j >= 0 && depth[j] > d) { order[j + 1] = order[j]; depth[j + 1] = depth[j]; --j; }
        order[j + 1] = o; depth[j + 1] = d;
    }
    for (int fi = 0; fi < 5; ++fi) {
        int f = order[fi];
        int axis = faceAxis[f], hi = facePos[f];
        for (int a = 0; a < NC; ++a)
            for (int b = 0; b < NC; ++b) {
                // cell coordinates per face, z-y-x slot order preserved
                int cx, cy2, cz;
                if (axis == 1) { cx = a; cy2 = NC - 1; cz = b; }
                else if (axis == 0) { cx = hi ? NC - 1 : 0; cy2 = a; cz = b; }
                else { cx = a; cy2 = b; cz = hi ? NC - 1 : 0; }
                float r, g, b2;
                stateColor(slotOf(cx, cy2, cz), &r, &g, &b2);
                float shade = axis == 1 ? 1.f : (axis == 0 ? 0.80f : 0.66f);
                float u0 = (float)(axis == 2 ? cx : (axis == 1 ? cx : cz)) * agg;
                float v0 = (float)(axis == 2 ? cy2 : cz) * agg;
                float u1 = u0 + (float)fmin(N, (u0 > 0.f ? 0 : 0) + agg);
                u1 = fminf((float)N, u0 + (float)agg);
                float v1 = fminf((float)N, v0 + (float)agg);
                float y0 = (float)cy2 * agg;
                float y1 = (float)fmin(N, (cy2 + 1) * agg);
                float p[4][3];
                if (axis == 1) { // top: corners (u,v) at y=N
                    float xx[4] = {u0, u1, u1, u0}, zz[4] = {v0, v0, v1, v1};
                    for (int i = 0; i < 4; ++i) { p[i][0] = xx[i]; p[i][1] = (float)N; p[i][2] = zz[i]; }
                } else if (axis == 0) { // x plane: (z,y)
                    float zz[4] = {v0, v0, v1, v1}, yy[4] = {y0, y1, y1, y0};
                    for (int i = 0; i < 4; ++i) { p[i][0] = hi ? (float)N : 0.f; p[i][1] = yy[i]; p[i][2] = zz[i]; }
                } else { // z plane: (x,y)
                    float xx[4] = {u0, u0, u1, u1}, yy[4] = {y0, y1, y1, y0};
                    for (int i = 0; i < 4; ++i) { p[i][0] = xx[i]; p[i][1] = yy[i]; p[i][2] = hi ? (float)N : 0.f; }
                }
                float rc[12];
                for (int i = 0; i < 4; ++i) {
                    rot(p[i][0], p[i][2], &rc[i * 3], &rc[i * 3 + 2]);
                    rc[i * 3 + 1] = p[i][1];
                }
                isoQuad(rc, sWin, ox, oy, r * shade, g * shade, b2 * shade,
                        cellAlpha);
            }
    }
    // cube edges: the white wireframe, always visible (it IS the intro)
    float e = (float)N;
    float E[12][6] = {
        {0,e,0, e,e,0}, {e,e,0, e,e,e},
        {e,e,e, 0,e,e}, {0,e,e, 0,e,0},
        {0,0,0, e,0,0}, {e,0,0, e,0,e},
        {e,0,e, 0,0,e}, {0,0,e, 0,0,0},
        {0,0,0, 0,e,0}, {e,0,0, e,e,0},
        {e,0,e, e,e,e}, {0,0,e, 0,e,e},
    };
    glBegin(GL_LINES);
    glColor4f(0.92f, 0.94f, 0.98f, 0.75f);
    for (auto& ed : E) {
        for (int k = 0; k < 2; ++k) {
            float rx, rz, X, Y;
            rot(ed[k * 3], ed[k * 3 + 2], &rx, &rz);
            isoPt(rx, rz, ed[k * 3 + 1], sWin, ox, oy, &X, &Y);
            if (k == 0) glVertex2f(X, Y); else glVertex2f(X, Y);
        }
    }
    glEnd();

    // ---- the far cube's blue wireframe, on top of everything so the LOD
    // shell reads as one cube around the golden window
    if (farCubeOn) {
        float fe = (float)farSize, fcy = fe * 0.5f;
        auto frot = [&](float x, float z, float* rx, float* rz) {
            float dx = x - fcy, dz = z - fcy;
            *rx = dx * cosY + dz * sinY + fcy;
            *rz = -dx * sinY + dz * cosY + fcy;
        };
        float FE[12][6] = {
            {0,fe,0, fe,fe,0}, {fe,fe,0, fe,fe,fe},
            {fe,fe,fe, 0,fe,fe}, {0,fe,fe, 0,fe,0},
            {0,0,0, fe,0,0}, {fe,0,0, fe,0,fe},
            {fe,0,fe, 0,0,fe}, {0,0,fe, 0,0,0},
            {0,0,0, 0,fe,0}, {fe,0,0, fe,fe,0},
            {fe,0,fe, fe,fe,fe}, {0,0,fe, 0,fe,fe},
        };
        glBegin(GL_LINES);
        glColor4f(0.32f, 0.58f, 0.80f, 0.40f * zoomT);
        for (auto& ed : FE) {
            for (int k = 0; k < 2; ++k) {
                float rx, rz, X, Y;
                frot(ed[k * 3], ed[k * 3 + 2], &rx, &rz);
                isoPt(rx, rz, ed[k * 3 + 1], sFar, ox, oy, &X, &Y);
                glVertex2f(X, Y);
            }
        }
        glEnd();
    }

    // ---- percent + phase label, under the schematic
    // the lowest vertex of the rotated OUTER cube (worst case over the yaw);
    // the far cube keeps the original footprint, so this never moves
    float bottom = oy - (float)N * sBase * 1.21f;
    char pct[16];
    snprintf(pct, sizeof(pct), "%d%%", (int)(g_loadShown * 100.f + 0.5f));
    float pw = (float)uiHudTextW(pct, 2.f);
    uiHudText((g_winW - pw) * 0.5f, bottom - 66.f, 2.f, pct);
    const char* phase =
        g_loadStage == 0 ? "opening scene" :
        g_loadStage == 1 ? "replaying edit journal" :
        g_loadStage == 2 ? (g_loadNeedVoid ? "preparing void world" :
                            g_loadPreset == SCENE_PRESET_DEMO ? "building demo world" :
                            "preparing random world") :
        g_loadStage == 3 ? "generating window" :
        g_loadStage == 4 ? "uploading to GPU" :
        g_loadStage == 5 ? "building far LOD" :
        g_loadStage == 6 ? "computing lighting" : "ready";
    float lw = (float)uiHudTextW(phase, 1.f);
    glColor4f(0.65f, 0.70f, 0.78f, 1.f);
    uiHudText((g_winW - lw) * 0.5f, bottom - 98.f, 1.f, phase);
}

void backToMenu() {
    if(g_loading)return; // the preparing world is owned by the load worker
    save_flush(g_world, collectState());
    config_save();
    consoleSetOpen(false);      // overlays never survive a scene switch
    mapSetFullscreen(false);
    mapReset();                 // the sampled maps show the old world
    g_uiHidden = false;
    g_dbgFrame = g_dbgWorld = g_dbgSim = false;
    g_uiToastT = 0.f;
    g_app = APP_MENU;
    uiEnterMenu();
    ensureMenuWorld();   // it was released when the game took over
    if((int)g_cfg.renderDistChunks!=g_menuWorld.winChunksX)
        g_menuWorld.setWindowChunks((int)g_cfg.renderDistChunks);
    else g_menuWorld.markGpuStale();
    g_menuWorld.setLOD(false,(int)g_cfg.lodStartChunks,(int)g_cfg.farDistChunks); // the title scene: no LOD
    if(g_menuWorld.poolSlots()!=(int)g_cfg.subdivPoolSlots)
        g_menuWorld.setPoolSlots((int)g_cfg.subdivPoolSlots);
    g_menuWorld.syncGPU();
    g_menuAccum = 1;
}

// ------------------------------------------------------------------ window
// ---------------------------------------------------------------- pacing
// Vsync is switched off by default: the loop paces itself, so the MAX FPS
// option (Graphics tab) is the only thing that limits the frame rate. This
// also stops a 60 Hz display from halving the rate to 30 when a frame takes
// slightly longer than one refresh.
// The window, the OpenGL context and the input live in the platform layer
// (src/platform/window.h): the X11 backend on Linux, the Win32 backend on
// Windows. The game only calls that interface.

// Sleep until the next frame is due. fpsCap 0 means "as fast as possible".
void paceFrame(std::chrono::steady_clock::time_point frameStart, int fpsCap) {
    if (fpsCap <= 0) return;
    const double budget = 1.0 / (double)fpsCap; // seconds
    const double spent = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - frameStart).count();
    double wait = budget - spent;
    if (wait <= 0.0) return;
    // Keep a small margin so the sleep does not overshoot the deadline.
    if (wait > 0.002) {
        std::this_thread::sleep_for(std::chrono::duration<double>(wait - 0.0015));
    }
    while (std::chrono::duration<double>(
               std::chrono::steady_clock::now() - frameStart).count() < budget) {
        std::this_thread::yield();
    }
}

// F11: fullscreen. The platform asks the window manager (Linux) or the
// monitor (Windows); the new size arrives as a Resize event.
void setFullscreen(bool on) {
    if (g_fullscreen == on) return;
    g_fullscreen = on;
    windowSetFullscreen(on);
}

// keep the pointer grab in sync with UI overlay state (called every frame)
void ensureGrabState() {
    if (std::getenv("VOXELRT_HIDDEN_WINDOW")) {
        windowGrabPointer(false);
        uiSetMouse(-1, -1);
        return;
    }
    const bool wantFree = uiAnyOverlayOpen() || consoleIsOpen() || mapFullscreenOpen();
    const bool grabbed = windowPointerGrabbed();
    if (wantFree == !grabbed) return;   // already in the right state
    windowGrabPointer(!wantFree);
    if (wantFree) {
        // the pointer is the user's again: tell the UI where it is
        int mx = -1, my = -1;
        windowPointerPosition(mx, my);
        uiSetMouse(mx, my);
    }
}

// ------------------------------------------------------------------ streaming
// The stable-light probe cache is only valid for the daylight it was
// accumulated under; a significant change re-accumulates it.
static float daylightOf(float t) {
    float a = t * 6.2831853f / 600.f;
    float3 sd = norm3(f3(cosf(a) * 0.71f, sinf(a), 0.32f));
    float dl = clampf((sd.y + 0.08f) / 0.30f, 0.f, 1.f);
    return dl * dl * (3.f - 2.f * dl);
}
static float g_probeDaylight = -1.f;
static double g_probeResetAt = 0.0;
static void probeDaylightTick(World& w, float dayTime) {
    float dl = daylightOf(dayTime);
    if (g_probeDaylight < 0.f) { g_probeDaylight = dl; return; }
    // A significant daylight change re-accumulates the cache. The threshold
    // alone is not enough: dl sweeps 0..1 through a dusk/dawn, so a raw
    // 0.02 threshold fires every ~0.8 s and wipes the cache ~50x per
    // transition (each reset is a full re-zero + upload) while never
    // letting it converge. The debounce gives each rebuild ~3 s, enough
    // for the view's probes to re-accumulate real means.
    if (fabsf(dl - g_probeDaylight) > 0.02f &&
        nowSeconds() - g_probeResetAt > 3.0) {
        g_probeDaylight = dl;
        g_probeResetAt = nowSeconds();
        w.resetProbes();
    }
}

// Re-center the render window when the player strays too far from its
// center (all three axes). All coordinates shift by whole chunks, which is
// exact in float.
void maybeRecenter(bool syncGPU) {
    int64_t absBX = g_world.originBlockX() + (int64_t)floorf(g_player.pos.x);
    int64_t absBY = g_world.originBlockY() + (int64_t)floorf(g_player.pos.y);
    int64_t absBZ = g_world.originBlockZ() + (int64_t)floorf(g_player.pos.z);
    int64_t pcx = floorDivM(absBX, CHUNK);
    int64_t pcy = floorDivM(absBY, CHUNK);
    int64_t pcz = floorDivM(absBZ, CHUNK);
    int mx = g_world.winChunksX / 4; if (mx < 2) mx = 2; if (mx > 8) mx = 8;
    int my = g_world.winChunksY / 4; if (my < 2) my = 2; if (my > 8) my = 8;
    int mz = g_world.winChunksZ / 4; if (mz < 2) mz = 2; if (mz > 8) mz = 8;
    if (pcx >= g_world.winCX + mx &&
        pcx <  g_world.winCX + g_world.winChunksX - mx &&
        pcy >= g_world.winCY + my &&
        pcy <  g_world.winCY + g_world.winChunksY - my &&
        pcz >= g_world.winCZ + mz &&
        pcz <  g_world.winCZ + g_world.winChunksZ - mz)
        return; // still comfortably inside
    // Re-center in steps of at most 2 chunks per axis: a slide's cost is
    // proportional to the entering volume, so one big jump (up to a quarter
    // of the window per axis after a long flight) stalls the frame while
    // the same total work spread over a few frames is invisible. The next
    // frames re-center again until the player is comfortably inside.
    constexpr int64_t kMaxSlideChunks = 2;
    auto step = [&](int64_t target, int64_t current) {
        int64_t d = target - current;
        if (d > kMaxSlideChunks) d = kMaxSlideChunks;
        if (d < -kMaxSlideChunks) d = -kMaxSlideChunks;
        return current + d;
    };
    int64_t ncx = step(pcx - g_world.winChunksX / 2, g_world.winCX);
    int64_t ncy = step(pcy - g_world.winChunksY / 2, g_world.winCY);
    int64_t ncz = step(pcz - g_world.winChunksZ / 2, g_world.winCZ);
    float sx = (float)((ncx - g_world.winCX) * CHUNK);
    float sy = (float)((ncy - g_world.winCY) * CHUNK);
    float sz = (float)((ncz - g_world.winCZ) * CHUNK);
    g_player.pos.x -= sx;
    g_player.pos.y -= sy;
    g_player.pos.z -= sz;
    g_prevEye.x -= sx;
    g_prevEye.y -= sy;
    g_prevEye.z -= sz; // no accumulation reset: the scene is identical
    g_lensPrevEye.x -= sx;
    g_lensPrevEye.y -= sy;
    g_lensPrevEye.z -= sz;
    g_particles.translate(-sx, -sy, -sz); // debris stays in world space
    // The define-tool selection is window-local like everything else in
    // the edit layer. Without this shift it stayed at the old screen spot
    // and pointed at a different part of the world after a slide.
    if (g_sel.active) {
        g_sel.x0 -= (int)sx; g_sel.x1 -= (int)sx; g_sel.ax -= (int)sx;
        g_sel.y0 -= (int)sy; g_sel.y1 -= (int)sy; g_sel.ay -= (int)sy;
        g_sel.z0 -= (int)sz; g_sel.z1 -= (int)sz; g_sel.az -= (int)sz;
    }
    g_world.winCX = ncx;
    g_world.winCY = ncy;
    g_world.winCZ = ncz;
    // The player local coordinates just changed with the window; refresh the
    // exact eye before the slide's sync so the frustum test is in the new
    // frame.
    g_world.setViewPosition(g_player.pos + f3(0, Player::EYE, 0));
    g_world.windowDirty = true;
    if(syncGPU)g_world.syncGPU(true); // a recenter slides: stream it in
}

// Fill the shared lens-effect fields of CamParams (depth of field, motion
// blur) from the config. Focus distance 0 = auto-focus on the center ray.
// Call before rt_apply_low_spec()/cleanMode so they can see the lens flags.
static void applyLensEffects(CamParams& cam, World& world,
                             const float3& eye, const float3& fwd,
                             const float3& right, const float3& up,
                             float tanHalfFov, bool allowPrev, bool updatePrev) {
    if (g_cfg.dofEnabled && g_cfg.dofAperture > 0.001f) {
        float focus = g_cfg.dofFocus;
        if (focus <= 0.f) {
            Pick pk;
            const float maxDist = fmaxf(8.f, g_cfg.traceDist);
            if (worldRaycast(world, eye, fwd, maxDist, pk) && pk.hit)
                focus = pk.t;
            else
                focus = 128.f;
            focus = fmaxf(0.5f, focus);
        }
        cam.focusDist = focus;
        cam.aperture = g_cfg.dofAperture;
    } else {
        cam.focusDist = 0.f;
        cam.aperture = 0.f;
    }
    const float shutter = g_cfg.motionBlurEnabled
        ? clampf(g_cfg.motionBlurShutter, 0.f, 1.f) : 0.f;
    cam.shutter = shutter;
    if (shutter > 0.f && allowPrev && g_lensPrevValid) {
        cam.prevPos = g_lensPrevEye;
        cam.prevFwd = g_lensPrevFwd;
        cam.prevRight = g_lensPrevRight;
        cam.prevUp = g_lensPrevUp;
        cam.prevTanHalfFov = g_lensPrevTanHalf;
        cam.prevValid = 1;
    } else {
        cam.prevValid = 0;
    }
    if (updatePrev) {
        g_lensPrevEye = eye;
        g_lensPrevFwd = fwd;
        g_lensPrevRight = right;
        g_lensPrevUp = up;
        g_lensPrevTanHalf = tanHalfFov;
        g_lensPrevValid = true;
    }
}

// ------------------------------------------------------------------ HUD
const char* blockSizeName(int s) {
    switch (s) {
        case BSIZE_SMALL:  return "SMALL 0.125";
        case BSIZE_MEDIUM: return "MEDIUM 0.5";
        default:           return "LARGE 1.0";
    }
}

// Top-left overlay (F3): absolute coordinates plus all the info that used
// to be in the window title.
void drawHud(int fps) {
    // absolute position: window origin (int64, exact) + local offset (float,
    // exactly representable in mpf) -> the sum is exact at ANY distance
    static char l1[256], l2[192], l3[128], l4[128], l5[192];
    static int tick = 0;
    if ((tick++ & 7) == 0) { // refresh text ~8x/s, draw every frame
        // the window origin is exact (int64), the local offset is added
        // with two decimals
        char sx[80], sy[80], sz[80];
        formatAbsCoord(sx, sizeof(sx), g_world.originBlockX(), (double)g_player.pos.x);
        formatAbsCoord(sy, sizeof(sy), g_world.originBlockY(), (double)g_player.pos.y);
        formatAbsCoord(sz, sizeof(sz), g_world.originBlockZ(), (double)g_player.pos.z);
        snprintf(l1, sizeof(l1), "XYZ %s / %s / %s", sx, sy, sz);

        int64_t absBX = g_world.originBlockX() + (int64_t)floorf(g_player.pos.x);
        int64_t absBY = g_world.originBlockY() + (int64_t)floorf(g_player.pos.y);
        int64_t absBZ = g_world.originBlockZ() + (int64_t)floorf(g_player.pos.z);
        int64_t pcx = floorDivM(absBX, CHUNK);
        int64_t pcy = floorDivM(absBY, CHUNK);
        int64_t pcz = floorDivM(absBZ, CHUNK);
        int64_t sx8 = floorDivM(pcx, SET_CHUNKS);
        int64_t sy8 = floorDivM(pcy, SET_CHUNKS);
        int64_t sz8 = floorDivM(pcz, SET_CHUNKS);
        snprintf(l2, sizeof(l2), "Chunk %lld %lld %lld   Set %lld %lld %lld",
                 (long long)pcx, (long long)pcy, (long long)pcz,
                 (long long)sx8, (long long)sy8, (long long)sz8);
        // The frame time shown is the WORK time (without the frame-cap
        // sleep), so the adaptive resolution's figure is what is on screen;
        // the raw frame interval follows in brackets when the cap is on.
        if (g_cfg.maxFps > 0)
            snprintf(l3, sizeof(l3), "%d fps   %.1f ms (%.1f)   %dx%d   samples %u%s   chunks %zu",
                     fps, g_frameWorkMs, g_frameMs, rt_width(), rt_height(), g_accumSamples,
                     g_frozen ? "  FROZEN" : "", g_world.cache().size());
        else
            snprintf(l3, sizeof(l3), "%d fps   %.1f ms   %dx%d   samples %u%s   chunks %zu",
                     fps, g_frameMs, rt_width(), rt_height(), g_accumSamples,
                     g_frozen ? "  FROZEN" : "", g_world.cache().size());

        int mins = (int)(g_dayTime / 600.0 * 24.0 * 60.0) % (24 * 60);
        int ph = (int)(g_playSeconds / 3600.0);
        int pm = ((int)(g_playSeconds / 60.0)) % 60;
        int ps = ((int)g_playSeconds) % 60;
        snprintf(l4, sizeof(l4), "Day %02d:%02d   speed %dx   play %dh%02dm%02ds",
                 mins / 60, mins % 60, (int)g_cfg.timeSpeed, ph, pm, ps);

        const Item* sel = uiSelectedItem();
        char extra[80] = "";
        if (sel && sel->shape == SHAPE_SPHERE)
            snprintf(extra, sizeof(extra), "   ball R %.2f (Shift+wheel)",
                     g_sphereRadius);
        else if (sel)
            snprintf(extra, sizeof(extra), "   %s (Shift+wheel)",
                     blockSizeName(g_blockSize));
        snprintf(l5, sizeof(l5), "slot %d: %s%s   %s   [1-9]slot [E]items [ESC]menu",
                 uiSelectedSlot() + 1, uiSelectedLabel(), extra,
                 g_player.fly ? "FLY" : "WALK");
    }

    const char* lines[5] = { l1, l2, l3, l4, l5 };
    const float scale = 1.0f;
    const int lineH = uiHudLineH();
    int maxW = 0;
    for (const char* s : lines) {
        int w = uiHudTextW(s, scale);
        if (w > maxW) maxW = w;
    }
    const float x0 = 8.f;
    const int topPad = 6;
    float boxH = (float)(5 * lineH) + 10.f;
    uiHudRect(x0 - 6.f, g_winH - topPad - boxH, (float)maxW + 16.f, boxH,
              0.f, 0.f, 0.f, 0.45f);
    float y = g_winH - topPad - lineH;
    for (int i = 0; i < 5; ++i) {
        uiHudText(x0, y, scale, lines[i]);
        y -= (float)lineH;
    }
}


// bottom-right overlay: the held item plus the current placement size (blocks)
// or radius (spheres) — the size is what Shift+wheel adjusts
// ------------------------------------------------------------------ editing
void worldEdited(bool sync = true) {
    // Fluid voxels change almost every physics tick. Uploading them with the
    // full non-streaming budget inside the tick stalled the frame and also
    // defeated the sliding-window streaming budget. The per-frame
    // syncGPU(true) below takes care of the queued edits.
    if (sync) g_world.syncGPU();
    g_needReset = true;
}

// small slots per edge of the placed block (1 / 4 / 8)
inline int blockSpan(int size) {
    return size == BSIZE_LARGE ? SUB_SCALE : (size == BSIZE_MEDIUM ? 4 : 1);
}

void brushTick();
void selDragPress();
void handGrabPress();
void handGrabRelease();
void handPhysicalize();
void toolTick(float dt);
void drawToolOverlay(const CamParams& cam);   // selection box + brush ghost
void drawToolHud();                          // tool name + shortcuts (screen)

// floor-to-multiple-of-4 (arithmetic shift: correct for negative coords)
inline int align4(int v) { return (v >> 2) << 2; }

// Where a block of the current size would land for a given pick. tx/ty/tz is
// the large cell for BSIZE_LARGE, else the small-slot origin (window-local,
// aligned to the size's own grid); min/max give the target AABB.
struct PlaceTarget {
    int   tx, ty, tz;
    float minx, miny, minz, maxx, maxy, maxz;
};

void blockPlaceTarget(const Pick& pk, int size, PlaceTarget& t) {
    float3 n = f3(pk.nx, pk.ny, pk.nz);
    if (size == BSIZE_LARGE) {
        if (pk.sphereIdx >= 0 || pk.isSmall) {
            float3 p = f3(pk.px, pk.py, pk.pz) + n * 0.51f;
            t.tx = (int)floorf(p.x); t.ty = (int)floorf(p.y); t.tz = (int)floorf(p.z);
        } else {
            t.tx = pk.cx + (int)lrintf(n.x);
            t.ty = pk.cy + (int)lrintf(n.y);
            t.tz = pk.cz + (int)lrintf(n.z);
        }
        t.minx = (float)t.tx; t.miny = (float)t.ty; t.minz = (float)t.tz;
        t.maxx = t.minx + 1.f; t.maxy = t.miny + 1.f; t.maxz = t.minz + 1.f;
        return;
    }
    const int span = blockSpan(size);
    float3 p = f3(pk.px, pk.py, pk.pz) + n * (span * SMALL_SIZE * 0.5f + 1e-3f);
    int gx = (int)floorf(p.x * (float)SUB_SCALE);
    int gy = (int)floorf(p.y * (float)SUB_SCALE);
    int gz = (int)floorf(p.z * (float)SUB_SCALE);
    if (size == BSIZE_MEDIUM) { gx = align4(gx); gy = align4(gy); gz = align4(gz); }
    t.tx = gx; t.ty = gy; t.tz = gz;
    t.minx = gx * SMALL_SIZE; t.miny = gy * SMALL_SIZE; t.minz = gz * SMALL_SIZE;
    t.maxx = (gx + span) * SMALL_SIZE; t.maxy = (gy + span) * SMALL_SIZE;
    t.maxz = (gz + span) * SMALL_SIZE;
}

// all target voxels free + not overlapping the player
bool canPlaceBlock(const PlaceTarget& t, int size) {
    if (blockOverlapsPlayer(g_player, t.minx, t.miny, t.minz,
                            t.maxx, t.maxy, t.maxz))
        return false;
    if (size == BSIZE_LARGE) return g_world.largeCellEmpty(t.tx, t.ty, t.tz);
    return g_world.smallRegionEmpty(t.tx, t.ty, t.tz, blockSpan(size));
}

inline float frand(uint32_t& s) {
    s = s * 747796405u + 2891336453u;
    uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return ((w >> 22u) ^ w) * (1.f / 4294967296.f);
}

// base colour of a broken voxel: the material table's flat icon colour --
// the debris particles carry NO raytracing properties; only emissive
// materials (the light block) mark the particles as emissive.
static float3 breakColor(uint8_t m) {
    if (tex_is_texture(m)) {
        float r, g, b;
        tex_color(m, r, g, b);
        return f3(r, g, b);
    }
    float r, g, b;
    matIconColor(m, r, g, b);   // flat colour from the material table
    return f3(r, g, b);
}

// scatter break-debris from a destroyed voxel / sphere. Fragments are laid out
// in a square grid across the source's footprint (extent = block side or sphere
// diameter), with heights spread through its thickness, so a block visibly
// breaks apart instead of bursting from one point. upBias tunes the initial
// upward burst (kept low for the light small-block debris); round clips the
// grid back onto the sphere's circular footprint.
// Splash: droplets thrown up when the player crosses the water surface.
// The wet fraction of the previous frame decides whether this is an entry or
// an exit; a jump into a pool throws more water than walking out of it.
static void splashOnWaterCrossing(const Player& p) {
    static float prevSub = 0.f;
    const float wet = 0.02f;
    const bool nowWet = p.submerged > wet;
    const bool wasWet = prevSub > wet;
    prevSub = p.submerged;
    if (nowWet == wasWet) return;

    const int   n = nowWet ? 12 : 6;
    const float up = nowWet ? 3.0f : 1.6f;
    // the surface is roughly at the feet when entering, at the hips when
    // leaving the water
    const float surf = nowWet ? p.pos.y + 0.05f : p.pos.y + 0.35f;
    const float3 tint = f3(0.78f, 0.90f, 1.00f);
    for (int i = 0; i < n; ++i) {
        const float a = (float)i * 2.3999632f;     // golden angle spread
        const float r = 0.16f + 0.10f * (float)((i * 7) % 5) / 5.f;
        const float j = (float)((i * 3) % 4) / 4.f;
        g_particles.spawn(f3(p.pos.x + cosf(a) * r, surf, p.pos.z + sinf(a) * r),
                          f3(cosf(a) * 1.2f, up + j * 1.6f, sinf(a) * 1.2f),
                          tint, 0.085f, 0.55f, false);
    }
}

static void spawnBreakParticles(float3 center, float3 color, bool emissive,
                                int count, float extent, float cubeSize,
                                float upBias, bool round) {
    uint32_t seed = (uint32_t)(g_accumFrame * 2654435761u) ^ 0x9E3779B9u;
    int n = (int)ceilf(sqrtf((float)count)); // square grid side (>= 1)
    float half = extent * 0.5f;
    float cell = extent / n;
    for (int i = 0; i < count; ++i) {
        int row = i / n, col = i % n;
        float gx = ((col + 0.5f) / n - 0.5f) * extent;
        float gz = ((row + 0.5f) / n - 0.5f) * extent;
        gx += (frand(seed) - 0.5f) * cell; // jitter inside each cell
        gz += (frand(seed) - 0.5f) * cell;
        if (round) { // pull the outer grid cells onto the sphere's circle
            float r = sqrtf(gx * gx + gz * gz);
            if (r > half) { gx *= half / r; gz *= half / r; }
        }
        float3 p = f3(gx, (frand(seed) - 0.5f) * extent, gz);
        // outward tilt from the grid cell + a tuned upward burst
        float3 v = f3(gx * 1.2f + (frand(seed) - 0.5f),
                      upBias + frand(seed) * 0.6f,
                      gz * 1.2f + (frand(seed) - 0.5f));
        float3 vel = norm3(v) * (1.8f + frand(seed) * 1.8f);
        float size = cubeSize * (0.65f + frand(seed) * 0.7f);
        g_particles.spawn(center + p, vel, color, size,
                          0.8f + frand(seed) * 0.6f, emissive); // short life
    }
}

// leaf and plant materials break as one clump: hitting any small block of a
// leaf-fringe or plant-tuft sub-grid clears the whole large cell it grew
// from (see doBreak). Wood and the cactus stem stay structural.
static bool isFoliageMat(uint8_t m) {
    return m == MAT_PLANT || m == MAT_LEAVES || m == MAT_SPRUCE_LEAVES ||
           m == MAT_BIRCH_LEAVES || m == MAT_JUNGLE_LEAVES ||
           m == MAT_ACACIA_LEAVES || m == MAT_PALM_LEAVES;
}

void doBreak() {
    float3 eye = g_player.pos + f3(0, Player::EYE, 0);
    Pick pk;
    if (!worldRaycast(g_world, eye, playerForward(g_player), PICK_DIST, pk)) return;
    bool changed = false;
    if (pk.sphereIdx >= 0) {
        SphereD obj = g_world.spheres[pk.sphereIdx];
        changed = g_world.removeSphere(pk.sphereIdx);
        if (changed) {
            save_journal_sphere_remove(obj);
            float3 c = f3((float)(obj.x - g_world.originX()),
                          (float)(obj.y - g_world.originY()),
                          (float)(obj.z - g_world.originZ()));
            spawnBreakParticles(c, breakColor((uint8_t)obj.mat),
                                matIsEmissive(obj.mat),
                                6 + (int)(obj.r * 8.f), obj.r * 2.f, 0.05f,
                                0.8f, true);
        }
    } else if (pk.isSmall) {
        int sx = pk.cx * 8 + pk.sx, sy = pk.cy * 8 + pk.sy, sz = pk.cz * 8 + pk.sz;
        uint8_t m = g_world.voxelAtSmall(sx, sy, sz);
        bool foliage = isFoliageMat(m);
        // a complete aligned 4x4x4 same-material group is a medium block:
        // break it as a unit; anything else breaks one small block at a time
        int gx = align4(sx), gy = align4(sy), gz = align4(sz);
        bool full = !foliage && m != MAT_EMPTY;
        for (int dz = 0; dz < 4 && full; ++dz)
            for (int dy = 0; dy < 4 && full; ++dy)
                for (int dx = 0; dx < 4 && full; ++dx)
                    if (g_world.voxelAtSmall(gx + dx, gy + dy, gz + dz) != m)
                        full = false;
        if (foliage) {
            // the fuzzy part grown from a large block takes the whole block
            // with it: one journal record clears the cell and its sub-grid
            changed = g_world.setLargeLocal(pk.cx, pk.cy, pk.cz, MAT_EMPTY);
            if (changed) {
                save_journal_large(g_world.originBlockX() + pk.cx,
                                   g_world.originBlockY() + pk.cy,
                                   g_world.originBlockZ() + pk.cz, MAT_EMPTY);
                spawnBreakParticles(f3((float)pk.cx + 0.5f, (float)pk.cy + 0.5f,
                                       (float)pk.cz + 0.5f),
                                    breakColor(m), matIsEmissive(m), 16,
                                    1.f, 0.09f, 1.0f, false);
            }
        } else if (full) {
            for (int dz = 0; dz < 4; ++dz)
                for (int dy = 0; dy < 4; ++dy)
                    for (int dx = 0; dx < 4; ++dx) {
                        g_world.setSmallLocal(gx + dx, gy + dy, gz + dz, MAT_EMPTY);
                        save_journal_small(g_world.originBlockX() * 8 + gx + dx,
                                           g_world.originBlockY() * 8 + gy + dy,
                                           g_world.originBlockZ() * 8 + gz + dz,
                                           MAT_EMPTY);
                    }
            changed = true;
            float3 c = f3((gx + 2) * SMALL_SIZE, (gy + 2) * SMALL_SIZE,
                          (gz + 2) * SMALL_SIZE);
            spawnBreakParticles(c, breakColor(m), matIsEmissive(m), 12,
                                0.5f, 0.045f, 0.7f, false);
        } else {
            changed = g_world.setSmallLocal(sx, sy, sz, MAT_EMPTY);
            if (changed) {
                save_journal_small(g_world.originBlockX() * 8 + sx,
                                   g_world.originBlockY() * 8 + sy,
                                   g_world.originBlockZ() * 8 + sz, MAT_EMPTY);
                float3 c = f3((float)sx * SMALL_SIZE + SMALL_SIZE * 0.5f,
                              (float)sy * SMALL_SIZE + SMALL_SIZE * 0.5f,
                              (float)sz * SMALL_SIZE + SMALL_SIZE * 0.5f);
                spawnBreakParticles(c, breakColor(m), matIsEmissive(m), 4,
                                    SMALL_SIZE, 0.02f, 0.5f, false);
            }
        }
    } else {
        uint8_t m = g_world.largeAtLocal(pk.cx, pk.cy, pk.cz);
        changed = g_world.setLargeLocal(pk.cx, pk.cy, pk.cz, MAT_EMPTY);
        if (changed) {
            const int64_t ax = g_world.originBlockX() + pk.cx;
            const int64_t ay = g_world.originBlockY() + pk.cy;
            const int64_t az = g_world.originBlockZ() + pk.cz;
            save_journal_large(ax, ay, az, MAT_EMPTY);
            // breaking a source removes it; the water that flowed out of it
            // is not a source and dries up over the following ticks
            if ((m == MAT_WATER || m == MAT_SAND) &&
                g_world.isWaterSource(ax, ay, az)) {
                g_world.removeWaterSourceAbs(ax, ay, az);
                save_journal_water_source(ax, ay, az, false);
                g_fluid.invalidateSources();
            }
            spawnBreakParticles(f3(pk.cx + 0.5f, pk.cy + 0.5f, pk.cz + 0.5f),
                                breakColor(m), matIsEmissive(m), 16,
                                1.f, 0.09f, 1.0f, false);
        }
    }
    if (changed) worldEdited();
}

void doPlace() {
    const Item* item = uiSelectedItem();
    if (!item) return;

    float3 eye = g_player.pos + f3(0, Player::EYE, 0);
    float3 fwd = playerForward(g_player);
    Pick pk;
    if (!worldRaycast(g_world, eye, fwd, PICK_DIST, pk)) return;
    float3 n = f3(pk.nx, pk.ny, pk.nz);
    bool changed = false;

    if (item->shape == SHAPE_SPHERE) {
        float r = g_sphereRadius;
        float3 c = f3(pk.px, pk.py, pk.pz) + n * (r + 0.05f);
        double ax = g_world.originX() + c.x;
        double ay = g_world.originY() + c.y;
        double az = g_world.originZ() + c.z;
        SphereD s{ ax, ay, az, r, item->mat };
        changed = g_world.addSphereAbs(s.x, s.y, s.z, s.r, s.mat);
        if (changed) save_journal_sphere_add(s);
    } else { // block: one item, size from Shift+wheel (large / medium / small)
        // Cloud blocks are volumetric cells: they are always placed as full
        // large blocks so the cloud layer can merge adjacent cells cleanly.
        const int placeSize = (item->mat == MAT_CLOUD) ? BSIZE_LARGE : g_blockSize;
        PlaceTarget t;
        blockPlaceTarget(pk, placeSize, t);
        if (canPlaceBlock(t, placeSize)) {
            if (placeSize == BSIZE_LARGE) {
                changed = g_world.setLargeLocal(t.tx, t.ty, t.tz, item->mat);
                if (changed) {
                    const int64_t ax = g_world.originBlockX() + t.tx;
                    const int64_t ay = g_world.originBlockY() + t.ty;
                    const int64_t az = g_world.originBlockZ() + t.tz;
                    save_journal_large(ax, ay, az, item->mat);
                    // water the player places is a source for the fluid
                    // simulation: it flows and it never runs dry
                    // Water and sand large blocks are poured: the fluid
                    // simulation converts them into 8^3 small particles.
                    if (item->mat == MAT_WATER || item->mat == MAT_SAND) {
                        g_world.addWaterSourceAbs(ax, ay, az);
                        save_journal_water_source(ax, ay, az, true);
                        g_fluid.invalidateSources();
                    }
                }
            } else if (placeSize == BSIZE_MEDIUM) {
                for (int dz = 0; dz < 4; ++dz)
                    for (int dy = 0; dy < 4; ++dy)
                        for (int dx = 0; dx < 4; ++dx)
                            changed |= g_world.setSmallLocal(t.tx + dx, t.ty + dy,
                                                             t.tz + dz, item->mat);
                if (changed)
                    save_journal_medium(g_world.originBlockX() * 8 + t.tx,
                                        g_world.originBlockY() * 8 + t.ty,
                                        g_world.originBlockZ() * 8 + t.tz,
                                        item->mat);
            } else {
                changed = g_world.setSmallLocal(t.tx, t.ty, t.tz, item->mat);
                if (changed)
                    save_journal_small(g_world.originBlockX() * 8 + t.tx,
                                       g_world.originBlockY() * 8 + t.ty,
                                       g_world.originBlockZ() * 8 + t.tz, item->mat);
            }
        }
    }

    if (changed) worldEdited();
}

// ------------------------------------------------------------------ tools
// one brush step: called on press and every frame while a button is held.
// LMB paints with the selected material, RMB erases. Dabs pace at 12 Hz so
// a drag lays a continuous stroke instead of one blob per press.
void brushTick() {
    const Item* item = uiSelectedItem();
    float3 eye = g_player.pos + f3(0, Player::EYE, 0);
    Pick pk;
    if (!worldRaycast(g_world, eye, playerForward(g_player), PICK_DIST + 3.f, pk))
        return;
    uint8_t mat = g_paintHeld == 2 ? (uint8_t)MAT_EMPTY
                : (item && item->shape != SHAPE_SPHERE ? item->mat : (uint8_t)MAT_EMPTY);
    if (mat == MAT_EMPTY && g_paintHeld == 1) return; // no block item held
    if (brushDab(g_world, pk, mat)) worldEdited();
}

// ---- the define tool: the cursor (a box selection) and the hand
// (rigid bodies).
//
// The cursor: LMB press anchors the box on the cell under the crosshair
// right now; the box then grows with the crosshair until the button is
// released. The anchor never moves, so the start point of the drag is the
// point the drag started at.
// The define tools reach further than a hand pick (a region is selected
// from a distance), and they accept a ray that hits nothing: the box then
// walks through the air. Requiring a hit within 10 blocks is what made the
// START point of a drag fail so often that only the end ever landed.
constexpr float DEFINE_REACH = 64.f;

static bool defineCell(int& cx, int& cy, int& cz) {
    float3 eye = g_player.pos + f3(0, Player::EYE, 0);
    float3 fwd = playerForward(g_player);
    Pick pk;
    if (!worldRaycast(g_world, eye, fwd, DEFINE_REACH, pk)) {
        pk.hit = false;
        pk.px = eye.x + fwd.x * DEFINE_REACH;
        pk.py = eye.y + fwd.y * DEFINE_REACH;
        pk.pz = eye.z + fwd.z * DEFINE_REACH;
    }
    return pickLargeCell(g_world, pk, cx, cy, cz);
}

void selDragPress() {
    int cx, cy, cz;
    if (!defineCell(cx, cy, cz)) return;
    g_sel.beginDrag(cx, cy, cz);
    g_selDragging = true;
}

// The hand tool.
//   LMB press  : grab the rigid body under the crosshair (it is held in
//                front of the camera while the button is down)
//   LMB release: let it go. A press that did not move the mouse is a TAP:
//                the body is shoved along the view ray instead of carried.
//   RMB press  : turn the current selection into a new rigid body.
void handGrabPress() {
    // the cursor switches to its gripping pose for the length of the press
    g_handHeld = true;
    // the tap test measures the travel of THIS press: start from zero so a
    // long session cannot drift the accumulated counter
    g_mouseTravel = 0.f;
    g_handTravel = 0.f;
    if (g_grabBody >= 0) {          // already holding one: let it go
        entitySetGrab(g_grabBody, false);
        g_grabBody = -1;
        return;
    }
    float3 eye = g_player.pos + f3(0, Player::EYE, 0);
    float3 fwd = playerForward(g_player);
    Pick pk;
    if (!worldRaycast(g_world, eye, fwd, PICK_DIST + 3.f, pk)) return;
    // the press point, for the tap test and for the shove's contact point
    g_handTravel = g_mouseTravel;
    g_handHitX = g_world.originX() + (double)pk.px;
    g_handHitY = g_world.originY() + (double)pk.py;
    g_handHitZ = g_world.originZ() + (double)pk.pz;
    g_handShove = fwd;
    // the body under the crosshair: grab it. Move the probe just inside the
    // hit block (the pick point lies on the outer face) and use floorf, not
    // a truncating cast, so negative local coordinates do not land outside.
    const float probe = 0.02f;
    int idx = entityAtCell(
        g_world.originBlockX() * SUB_SCALE +
            (int)floorf((pk.px - pk.nx * probe) * SUB_SCALE),
        g_world.originBlockY() * SUB_SCALE +
            (int)floorf((pk.py - pk.ny * probe) * SUB_SCALE),
        g_world.originBlockZ() * SUB_SCALE +
            (int)floorf((pk.pz - pk.nz * probe) * SUB_SCALE));
    if (idx >= 0) {
        g_grabBody = idx;
        entitySetGrab(idx, true);
        return;
    }
    // no body on the hit cell, but one inside the hit point: shove it
    // (momentum-conserving: dv = J/m and the offset torque spins it)
    int tap = entityAtPoint(g_handHitX, g_handHitY, g_handHitZ);
    if (tap >= 0) entityImpulse(tap, g_handHitX, g_handHitY, g_handHitZ,
                                g_handShove * SHOVE_J);
}

// LMB release: drop the body. A press that barely moved the mouse was a
// tap, so the body gets the shove impulse as well.
void handGrabRelease() {
    g_handHeld = false;
    if (g_grabBody < 0) return;
    const bool tap = (g_mouseTravel - g_handTravel) < 6.f;
    int idx = g_grabBody;
    entitySetGrab(idx, false);
    g_grabBody = -1;
    if (tap) entityImpulse(idx, g_handHitX, g_handHitY, g_handHitZ,
                           g_handShove * SHOVE_J);
}

// RMB: physicalize the current selection into a rigid body.
void handPhysicalize() {
    if (!g_sel.active) return;                      // nothing to lift
    if (g_grabBody >= 0) {                          // release the old grab first
        entitySetGrab(g_grabBody, false);
        g_grabBody = -1;
    }
    // keepPhysical: the body the player lifted stays a physical entity. It
    // is never baked into static terrain when it comes to rest, so it can
    // be grabbed and shoved again as long as it lives.
    int idx = entityPhysicalize(g_world, g_sel, true);
    if (idx >= 0) g_sel.active = false;
}

// ---- precipitation: rain / snow spawned around the player through the
// break-particle pool. Drops only spawn in air (a cave roof stops them).
void weatherPrecip(float dt) {
    if (!g_weather.precip || g_weather.precipRate <= 0.f) return;
    float acc = g_weather.precipRate * dt + g_precipCarry;
    int n = (int)acc;
    g_precipCarry = acc - (float)n;
    if (n <= 0) return;
    bool snow = g_weather.precip == 2;
    float3 pc = g_player.pos;
    float windX = 2.2f * g_weather.windMul, windZ = 0.8f * g_weather.windMul;
    for (int i = 0; i < n; ++i) {
        float a = (float)(rand() & 1023) * (6.2831853f / 1024.f);
        float r = sqrtf((float)(rand() & 1023) / 1024.f) * 16.f;
        float x = pc.x + cosf(a) * r, z = pc.z + sinf(a) * r;
        float y = pc.y + 8.f + (float)(rand() & 63) * 0.08f;
        int sx = (int)floorf(x * SUB_SCALE), sy = (int)floorf(y * SUB_SCALE),
            sz = (int)floorf(z * SUB_SCALE);
        if (g_world.voxelAtSmall(sx, sy, sz) != MAT_EMPTY) continue;
        // A single point at the spawn height was not enough: drops spawned
        // above a roof and fell straight through it. Check the column from
        // the player's head to the spawn point instead.
        bool indoors = false;
        const int headY = (int)floorf((pc.y + 1.6f) * SUB_SCALE);
        for (int yy = headY; yy <= sy; ++yy)
            if (g_world.voxelAtSmall(sx, yy, sz) != MAT_EMPTY) {
                indoors = true;
                break;
            }
        if (indoors) continue;
        if (snow)
            g_particles.spawn(f3(x, y, z),
                              f3(windX * 0.4f + ((rand() & 7) - 3) * 0.12f,
                                 -1.6f, windZ * 0.4f + ((rand() & 7) - 3) * 0.12f),
                              f3(0.92f, 0.94f, 0.98f), 0.09f, 7.f, false,
                              false, true);
        else
            g_particles.spawn(f3(x, y, z),
                              f3(windX, -17.f, windZ),
                              f3(0.88f, 0.92f, 0.97f), 0.045f, 1.1f, false, true);
    }
}

// per-frame: continuous paint + the hand tool's grab/shove tap semantics
void toolTick(float dt) {
    if (g_tool != TOOL_BRUSH || !g_paintHeld) return;
    g_brushTimer -= dt;
    if (g_brushTimer <= 0.f) {
        g_brushTimer = 1.f / 12.f;
        brushTick();
    }
}

// ------------------------------------------------------------------ input
bool keyDown(KeyId ks) { return ks >= 0 && ks < (KeyId)g_keys.size() && g_keys[ks]; }

double nowSeconds() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------ PNG writer
// Small self-contained PNG encoder (8-bit RGB, filter 0, zlib stored blocks):
// no libpng/zlib dependency is needed, so screenshots and headless captures
// work on every platform the game builds for.
static unsigned pngCrc32(const unsigned char* data, size_t n, unsigned crc = 0xffffffffu) {
    static unsigned table[256];
    static bool init = false;
    if (!init) {
        for (unsigned i = 0; i < 256; ++i) {
            unsigned c = i;
            for (int k = 0; k < 8; ++k)
                c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
        init = true;
    }
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ data[i]) & 0xffu] ^ (crc >> 8);
    return crc;
}
static unsigned pngAdler32(const unsigned char* data, size_t n) {
    unsigned a = 1, b = 0;
    for (size_t i = 0; i < n; ++i) {
        a = (a + data[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}
static void pngWriteBE32(FILE* f, unsigned v) {
    unsigned char b[4] = {(unsigned char)(v >> 24), (unsigned char)(v >> 16),
                          (unsigned char)(v >> 8), (unsigned char)v};
    fwrite(b, 1, 4, f);
}
static void pngWriteChunk(FILE* f, const char type[4], const unsigned char* data, size_t n) {
    pngWriteBE32(f, (unsigned)n);
    fwrite(type, 1, 4, f);
    if (n) fwrite(data, 1, n, f);
    unsigned crc = pngCrc32((const unsigned char*)type, 4);
    if (n) crc = pngCrc32(data, n, crc);
    pngWriteBE32(f, crc ^ 0xffffffffu);
}
// rgbBottomUp is row 0 = screen bottom (what glReadPixels returns).
static bool writePngRGB(const char* path, int w, int h,
                        const unsigned char* rgbBottomUp) {
    if (w <= 0 || h <= 0 || !rgbBottomUp) return false;
    FILE* f = fopen(path, "wb");
    if (!f) return false;
    static const unsigned char sig[8] = {137,80,78,71,13,10,26,10};
    fwrite(sig, 1, 8, f);
    unsigned char ihdr[13] = {
        (unsigned char)(w >> 24), (unsigned char)(w >> 16), (unsigned char)(w >> 8), (unsigned char)w,
        (unsigned char)(h >> 24), (unsigned char)(h >> 16), (unsigned char)(h >> 8), (unsigned char)h,
        8, 2, 0, 0, 0};
    pngWriteChunk(f, "IHDR", ihdr, 13);
    const size_t rowBytes = (size_t)w * 3;
    const size_t rawBytes = (rowBytes + 1) * (size_t)h;
    std::vector<unsigned char> raw(rawBytes);
    for (int y = 0; y < h; ++y) {
        unsigned char* dst = &raw[(size_t)y * (rowBytes + 1)];
        dst[0] = 0; // filter None
        memcpy(dst + 1, rgbBottomUp + (size_t)(h - 1 - y) * rowBytes, rowBytes);
    }
    // zlib stream with stored deflate blocks (max 65535 bytes each)
    std::vector<unsigned char> z;
    z.reserve(rawBytes + rawBytes / 65535 * 5 + 16);
    z.push_back(0x78); z.push_back(0x01);
    size_t off = 0;
    while (off < rawBytes) {
        size_t n = rawBytes - off;
        if (n > 65535) n = 65535;
        bool last = (off + n >= rawBytes);
        z.push_back(last ? 1 : 0);
        z.push_back((unsigned char)(n & 0xff));
        z.push_back((unsigned char)((n >> 8) & 0xff));
        z.push_back((unsigned char)((~n) & 0xff));
        z.push_back((unsigned char)(((~n) >> 8) & 0xff));
        z.insert(z.end(), raw.begin() + off, raw.begin() + off + n);
        off += n;
    }
    unsigned adler = pngAdler32(raw.data(), raw.size());
    z.push_back((unsigned char)(adler >> 24));
    z.push_back((unsigned char)(adler >> 16));
    z.push_back((unsigned char)(adler >> 8));
    z.push_back((unsigned char)adler);
    pngWriteChunk(f, "IDAT", z.data(), z.size());
    pngWriteChunk(f, "IEND", nullptr, 0);
    fclose(f);
    return true;
}
static bool hasPpmExt(const char* path) {
    size_t n = strlen(path);
    if (n < 4) return false;
    const char* e = path + n - 4;
    return e[0] == '.' &&
           (e[1] == 'p' || e[1] == 'P') &&
           (e[2] == 'p' || e[2] == 'P') &&
           (e[3] == 'm' || e[3] == 'M');
}

// Save the current frame to screenshots/ (F2 and the `screenshot` command).
void takeScreenshot() {
    std::vector<unsigned char> pixels((size_t)g_winW * g_winH * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, g_winW, g_winH, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
    {
        std::error_code ec;
        std::filesystem::create_directories("screenshots", ec);
    }
    time_t now = time(nullptr);
    struct tm tmNow{};
    platLocalTime(now, tmNow);
    char path[128];
    snprintf(path, sizeof(path), "screenshots/screenshot_%04d%02d%02d_%02d%02d%02d.png",
             tmNow.tm_year + 1900, tmNow.tm_mon + 1, tmNow.tm_mday,
             tmNow.tm_hour, tmNow.tm_min, tmNow.tm_sec);
    if (writePngRGB(path, g_winW, g_winH, pixels.data())) {
        fprintf(stderr, "screenshot saved: %s\n", path);
        consoleLogf(3, "screenshot saved: %s", path);
    } else {
        consoleLogf(1, "screenshot: cannot write %s", path);
    }
}

void handleKey(KeyId ks, bool down) {
    if (ks >= 0 && ks < (KeyId)g_keys.size()) g_keys[ks] = down;

    // Alt (hold) lifts the inventory column above the selected hotbar slot;
    // the wheel walks the cursor and the release swaps (see ui_game.cpp).
    // The RELEASE has to be handled here, before the "key up is ignored"
    // shortcut below: otherwise the column stays open forever and, worse,
    // the open column keeps swallowing every mouse click in the game.
    if (ks == KEY_ALT_L || ks == KEY_ALT_R) { uiAltHold(down); return; }

    if (!down) return;

    // the console swallows every key while it is open (printable text
    // arrives through consoleTextKey in processEvents, which has the
    // XLookupString output; here only the editing keys are handled)
    if (consoleIsOpen()) { consoleTextKey((int)ks, nullptr); return; }

    // the fullscreen map owns every other key while it is open
    // (Escape/Enter close it, R recenters, WASD pans, +- zoom)
    if (mapFullscreenOpen()) { mapKey((int)ks); return; }

    // keybind capture has top priority
    if (uiWaitingForKey()) { uiBindKeySym((int)ks); return; }

    // ESC hierarchy: catalog -> options -> scenes -> pause -> open pause
    if (ks == KEY_ESCAPE) {
        if (uiMenuOpen())         uiSetMenuOpen(false);
        else if (uiOptionsOpen()) uiBackToPause();
        else if (uiScenesOpen())  uiEnterMenu();
        else if (uiMainOpen())    { /* stay on the main menu */ }
        else if (uiPauseOpen())   uiResume();
        else                      uiOpenPause();
        return;
    }

    // menu screens are mouse-driven; no game keys there
    if (uiMenuMode()) return;

    // while suspended (pause/options), ignore game keys
    if (uiPauseOpen() || uiOptionsOpen()) return;

    if (ks == KEY_F2) { takeScreenshot(); return; }
    if (ks == KEY_F1) {                     // hide every gameplay overlay
        g_uiHidden = !g_uiHidden;
        snprintf(g_uiToast, sizeof(g_uiToast), "%s",
                 g_uiHidden ? "UI hidden  -  press F1 to show it again"
                            : "UI shown");
        g_uiToastT = 2.2f;
        return;
    }
    if (ks == KEY_F3) {
        const bool shift = keyDown(KEY_SHIFT_L) || keyDown(KEY_SHIFT_R);
        if (shift) {                       // Shift+F3: all debug overlays
            const bool allOn = g_showHud && g_dbgFrame && g_dbgWorld && g_dbgSim;
            const bool on = !allOn;
            g_showHud = on; g_dbgFrame = on; g_dbgWorld = on; g_dbgSim = on;
            if (on && !mapMinimapEnabled()) mapToggleMinimap();
        } else {
            g_showHud = !g_showHud;
        }
        return;
    }
    if (ks >= KEY_1 && ks <= KEY_9) { uiSelectSlot((int)(ks - KEY_1)); return; }
    if (ks == (KeyId)g_cfg.bind[ACT_CATALOG])   { uiSetMenuOpen(!uiMenuOpen()); return; }
    if (ks == (KeyId)g_cfg.bind[ACT_CLEARSLOT]) { uiClearSlot(); return; }

    // ---- tools (game keys)
    if (ks == (KeyId)g_cfg.bind[ACT_TOOL]) {
        g_tool = (g_tool + 1) % TOOL_COUNT;
        return;
    }
    if (g_tool == TOOL_BRUSH && (ks == KEY_b || ks == KEY_B)) {
        g_brushKind = 1 - g_brushKind;
        return;
    }
    if (g_tool == TOOL_DEFINE && (ks == KEY_b || ks == KEY_B)) {
        g_defineKind = 1 - g_defineKind;
        return;
    }
    if (g_tool == TOOL_DEFINE && g_defineKind == DEFINE_CURSOR && g_sel.active) {
        // the transform chords, mirroring the Python SDK's ops. Single keys
        // act immediately; an axis key right after R/M applies to that axis.
        if (g_selChord == 'r' || g_selChord == 'm') {
            int axis = ks == KEY_x ? 0 : ks == KEY_y ? 1 : ks == KEY_z ? 2 : -1;
            if (axis >= 0) {
                if (g_selChord == 'r') selectionTransform(g_world, SEL_ROTATE, axis, 1);
                else                   selectionTransform(g_world, SEL_MIRROR, axis);
                g_selChord = 0;
                return;
            }
            g_selChord = 0; // any other key cancels the chord
        }
        if (ks == KEY_r || ks == KEY_R) { g_selChord = 'r'; return; }
        if (ks == KEY_m || ks == KEY_M) { g_selChord = 'm'; return; }
        if (ks == KEY_g || ks == KEY_G) { // nudge one cell towards the crosshair
            Pick pk;
            float3 eye = g_player.pos + f3(0, Player::EYE, 0);
            if (worldRaycast(g_world, eye, playerForward(g_player), PICK_DIST, pk)) {
                float3 n = f3(pk.nx, pk.ny, pk.nz);
                selectionTransform(g_world, SEL_TRANSLATE,
                                   (int)roundf(n.x), (int)roundf(n.y),
                                   (int)roundf(n.z));
            }
            return;
        }
        if (ks == KEY_s || ks == KEY_S) { selectionTransform(g_world, SEL_SCALE, 0,0,0, 2); return; }
        if (ks == KEY_p || ks == KEY_P) { selectionTransform(g_world, SEL_STAMP); return; }
        if (ks == KEY_DELETE || ks == KEY_BACKSPACE) {
            selectionTransform(g_world, SEL_FILL, 0,0,0, MAT_EMPTY);
            return;
        }
        if (ks == KEY_ESCAPE) { g_sel.active = false; return; }
    }

    // console + maps: T or / opens the console, Enter toggles the fullscreen
    // map, M toggles the corner minimap. After the define-tool chords so the
    // tool's M (mirror) keeps priority there, before the jump double-tap.
    if (!uiAnyOverlayOpen()) {
        if (ks == KEY_t || ks == KEY_T) { consoleSetOpen(true); return; }
        if (ks == KEY_SLASH) {
            consoleSetOpen(true);
            consoleTextKey((int)KEY_SLASH, "/");   // prefill the prompt
            return;
        }
        if (ks == KEY_RETURN || ks == KEY_KP_ENTER) { mapSetFullscreen(true); return; }
        if ((ks == KEY_m || ks == KEY_M) && g_tool != TOOL_DEFINE) {
            mapToggleMinimap();
            return;
        }
    }

    // double-tap JUMP (Space by default) toggles fly mode
    if (ks == (KeyId)g_cfg.bind[ACT_JUMP]) {
        double now = nowSeconds();
        if (now - g_lastSpaceTap < 0.30) {
            g_player.fly = !g_player.fly;
            g_player.vel = f3(0, 0, 0);
            g_lastSpaceTap = -1.0;
        } else {
            g_lastSpaceTap = now;
        }
    }
}

void processEvents() {
    // The platform layer turns the system events into the neutral ones
    // (src/platform/window.h); the game reacts to those.
    std::vector<WindowEvent> events;
    windowPollEvents(events);
    for (const WindowEvent& ev : events) {
        // The splash card and the title intro are click-to-skip: while they
        // run, a press jumps to the end instead of reaching the UI.
        if (g_splashActive &&
            (ev.type == WindowEventType::MouseDown ||
             ev.type == WindowEventType::MouseUp ||
             ev.type == WindowEventType::KeyDown)) {
            g_splashSkip = true;
            continue;
        }
        if (g_app == APP_MENU && titleIntroRunning() &&
            (ev.type == WindowEventType::MouseDown ||
             ev.type == WindowEventType::KeyDown)) {
            titleIntroSkip();
            continue;
        }
        switch (ev.type) {
            case WindowEventType::KeyDown: {
                // F11 toggles fullscreen before any surface claims the key:
                // it works in game, in the menus, while the console is open
                // and while typing a scene name.
                if (ev.key == KEY_F11) { setFullscreen(!g_fullscreen); break; }
                const char* text = ev.text.empty() ? nullptr : ev.text.c_str();
                // the console owns the keyboard while it is open
                if (consoleIsOpen()) {
                    consoleTextKey((int)ev.key, text);
                    break;
                }
                if (uiTextKey((int)ev.key, text)) break;
                handleKey(ev.key, true);
                break;
            }
            case WindowEventType::KeyUp:
                handleKey(ev.key, false);
                break;
            case WindowEventType::MouseDown: {
                // the fullscreen map: LMB pans
                if (mapFullscreenOpen()) {
                    if (ev.button == 0) mapClick(ev.mouseX, ev.mouseY);
                    break;
                }
                if (consoleIsOpen()) break;  // clicks do nothing while typing
                // F1 hides the gameplay UI: the (invisible) hotbar must not
                // swallow the click into a hidden slot; menus re-enable it
                if (!g_uiHidden || uiAnyOverlayOpen())
                    if (ev.button == 0)
                        uiClick(ev.mouseX, ev.mouseY);
                bool gameKeys = g_app == APP_GAME && !uiPauseOpen() &&
                                !uiOptionsOpen() && !uiMenuMode();
                if (uiAnyOverlayOpen()) break; // overlays swallow game clicks
                if (gameKeys && uiInvPeek()) break; // the Alt column owns them
                if (ev.button == 0) {
                    if (gameKeys && g_app == APP_GAME) {
                        if (g_tool == TOOL_BRUSH)  { g_paintHeld = 1; brushTick(); }
                        else if (g_tool == TOOL_DEFINE && g_defineKind == DEFINE_CURSOR)
                            selDragPress();
                        else if (g_tool == TOOL_DEFINE && g_defineKind == DEFINE_HAND)
                            handGrabPress();
                        else doBreak();
                    } else doBreak();
                }
                else if (ev.button == 2) {
                    if (gameKeys && g_app == APP_GAME) {
                        if (g_tool == TOOL_BRUSH) { g_paintHeld = 2; brushTick(); }
                        else if (g_tool == TOOL_DEFINE && g_defineKind == DEFINE_HAND)
                            handPhysicalize();
                        else doPlace();
                    } else doPlace();
                }
                break;
            }
            case WindowEventType::MouseUp: {
                if (mapFullscreenOpen()) {
                    mapRelease(ev.mouseX, ev.mouseY);
                    break;
                }
                if (ev.button == 0) {
                    uiMouseUp(ev.mouseX, ev.mouseY);
                    g_selDragging = false;
                    if (g_paintHeld == 1) g_paintHeld = 0;
                    // the hand tool drops the body it holds (a press that
                    // did not move the mouse is a tap: it shoves instead)
                    if (g_tool == TOOL_DEFINE && g_defineKind == DEFINE_HAND)
                        handGrabRelease();
                }
                if (ev.button == 2 && g_paintHeld == 2) g_paintHeld = 0;
                break;
            }
            case WindowEventType::Wheel: {
                // the fullscreen map zooms with the wheel
                if (mapFullscreenOpen()) {
                    mapWheel(ev.wheel);
                    break;
                }
                // the scene list is its own scroll viewport
                if (g_screen == SCR_SCENES) {
                    uiScenesScroll(ev.wheel > 0 ? 1 : -1);
                    break;
                }
                bool gameKeys = g_app == APP_GAME && !uiPauseOpen() &&
                                !uiOptionsOpen() && !uiMenuMode();
                bool zoomB = gameKeys && keyDown((KeyId)g_cfg.bind[ACT_ZOOM]);
                bool shiftB = keyDown(KEY_SHIFT_L) || keyDown(KEY_SHIFT_R);
                const Item* selItem = uiSelectedItem();
                bool sphereSel = selItem && selItem->shape == SHAPE_SPHERE;
                bool blockSel = selItem && selItem->shape != SHAPE_SPHERE;
                // wheel priority: the open item window owns the wheel (it
                // scrolls the catalog) > the Alt column > Shift+wheel =
                // sphere radius (when a sphere item is selected) or block
                // size (when a block item is selected) > zoom-wheel > hotbar
                // cycle
                // the item window is only on the game screen: the options
                // screen keeps the wheel when the catalog is open behind it
                const bool catalogOpen = uiMenuOpen() && g_screen == SCR_GAME;
                if (ev.wheel > 0) {
                    // the item window owns the wheel while it is open
                    if (catalogOpen) { uiCatalogScroll(-1); break; }
                    // the Alt column owns the wheel while it is open
                    if (gameKeys && uiInvPeek()) { uiInvNav(1); break; }
                    if (gameKeys && shiftB && sphereSel)
                        g_sphereRadius = fminf(2.0f, g_sphereRadius * 1.1f);
                    else if (gameKeys && shiftB && blockSel)
                        g_blockSize = (g_blockSize + 1) % 3; // up = larger
                    else if (zoomB) g_zoomLevel = fmaxf(0.06f, g_zoomLevel / 1.2f);
                    else if (uiOptionsOpen()) uiOptionsScroll(1);
                    else if (gameKeys) uiCycleSlot(-1);
                } else {
                    if (catalogOpen) { uiCatalogScroll(1); break; }
                    if (gameKeys && uiInvPeek()) { uiInvNav(-1); break; }
                    if (gameKeys && shiftB && sphereSel)
                        g_sphereRadius = fmaxf(0.125f, g_sphereRadius / 1.1f);
                    else if (gameKeys && shiftB && blockSel)
                        g_blockSize = (g_blockSize + 2) % 3; // down = smaller
                    else if (zoomB) g_zoomLevel = fminf(0.8f, g_zoomLevel * 1.2f);
                    else if (uiOptionsOpen()) uiOptionsScroll(-1);
                    else if (gameKeys) uiCycleSlot(1);
                }
                break;
            }
            case WindowEventType::MouseMove:
                uiSetMouse(ev.mouseX, ev.mouseY);
                if (mapFullscreenOpen()) mapMotion(ev.mouseX, ev.mouseY);
                break;
            case WindowEventType::Resize:
                // The window was resized (F11 fullscreen or a manual
                // resize). Follow the new client size everywhere: the UI
                // engine reads g_winW/g_winH, and the frame loop retargets
                // the ray tracer to the new aspect.
                if (ev.width > 0 && ev.height > 0 &&
                    (ev.width != g_winW || ev.height != g_winH)) {
                    g_winW = ev.width; g_winH = ev.height;
                    g_windowResized = true;
                    // the freshly allocated buffers are black: make sure
                    // this frame renders even if the view was frozen
                    g_frozen = false;
                    g_forceRender = true;
                }
                break;
            case WindowEventType::FocusLost: {
                // The window lost the focus: no key release arrives for the
                // keys that were held, so they are released by hand. Without
                // this the Alt column would stay open (and keep swallowing
                // every mouse click) until Alt is pressed again.
                for (size_t i = 0; i < g_keys.size(); ++i) g_keys[i] = false;
                uiAltHold(false);
                g_paintHeld = 0;
                g_selDragging = false;
                mapFocusOut();   // a hanging map drag would not get a release
                break;
            }
            case WindowEventType::Close:
                if (g_app == APP_GAME) save_flush(g_world, collectState());
                config_save();
                g_running = false;
                break;
            default: break;
        }
    }
}

void pollMouse(float& dxOut, float& dyOut) {
    if (std::getenv("VOXELRT_HIDDEN_WINDOW")) {
        dxOut = dyOut = 0.f;
        return; // no phantom pointer motion in GL smoke tests
    }
    windowPointerDelta(dxOut, dyOut);
}

// ------------------------------------------------------------------ GL blit
GLuint g_tex = 0;
GLuint g_pixelBuffers[2]{};
uint64_t g_uploadedSerial=~uint64_t(0),g_depthUploadSerial=~uint64_t(0);
// Serial of the frame the GL depth attachment currently holds. A frozen frame
// does not render, so its scene depth is unchanged and the (several megabyte)
// re-upload must not happen every idle frame - that upload alone costs ~2.5 ms.
uint64_t g_depthBlitSerial = ~uint64_t(0);
void refreshInterop(bool allocate=false) {
    rt_gl_unregister_buffers();
    if(!g_pixelBuffers[0])glGenBuffers(2,g_pixelBuffers);
    if(allocate)for(auto buffer:g_pixelBuffers){glBindBuffer(GL_PIXEL_UNPACK_BUFFER,buffer);glBufferData(GL_PIXEL_UNPACK_BUFFER,(size_t)rt_width()*rt_height()*4,nullptr,GL_STREAM_DRAW);}
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER,0);
    bool enabled=rt_gl_register_buffers(g_pixelBuffers[0],g_pixelBuffers[1]);
    fprintf(stderr,"display: CUDA/GL interop %s\n",enabled?"enabled":"unavailable, using host readback");
    // A dual-GPU frame split needs both devices to be usable for presentation.
    // Without GL interop a stale/dual config can otherwise launch a kernel on
    // an invalid device ordinal and abort right after the splash. Fall back to
    // the safe single-GPU path instead.
    if (!enabled && g_cfg.gpuMode == 2) {
        g_cfg.gpuMode = 0;
        g_cfg.gpuSplit = 0.5f;
        rt_apply_gpu_config(0, g_cfg.gpuSplit);
        g_appliedGpuMode = 0;
        g_appliedGpuSplit = g_cfg.gpuSplit;
        fprintf(stderr, "display: dual GPU needs GL interop; using single GPU0\n");
    }
    g_uploadedSerial=g_depthUploadSerial=~uint64_t(0);
}
int    g_texW = 0, g_texH = 0;

void ensureTexture(int w, int h) {
    if (w == g_texW && h == g_texH) return;
    g_texW = w; g_texH = h;
    glBindTexture(GL_TEXTURE_2D, g_tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA,
                 GL_UNSIGNED_BYTE, nullptr);
    refreshInterop(true);
}

void initGL(int rw, int rh) {
    fprintf(stderr,"display: GL renderer %s\n",(const char*)glGetString(GL_RENDERER));
    glViewport(0, 0, g_winW, g_winH);
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glGenTextures(1, &g_tex);
    glBindTexture(GL_TEXTURE_2D, g_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    ensureTexture(rw, rh);
}

void captureSmokeFrame() {
    const char* path=std::getenv("VOXELRT_SMOKE_OUTPUT");if(!path)return;
    std::vector<unsigned char> pixels((size_t)g_winW*g_winH*3);
    glPixelStorei(GL_PACK_ALIGNMENT,1);glReadPixels(0,0,g_winW,g_winH,GL_RGB,GL_UNSIGNED_BYTE,pixels.data());
    // Screenshots are always PNG now; a legacy .ppm path is converted
    // automatically to the matching .png filename.
    std::string outPath = path;
    if (hasPpmExt(path)) {
        outPath.resize(outPath.size() - 4);
        outPath += ".png";
    }
    if (!writePngRGB(outPath.c_str(), g_winW, g_winH, pixels.data())) {
        perror(outPath.c_str());
        return;
    }
    fprintf(stderr, "smoke: GL capture (PNG) %s\n", outPath.c_str());
}

void blitFrame(const unsigned char* pixels) {
    glMatrixMode(GL_PROJECTION); glLoadIdentity(); glOrtho(0, 1, 0, 1, -1, 1);
    glMatrixMode(GL_MODELVIEW);  glLoadIdentity();
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, g_tex);
    glColor4f(1, 1, 1, 1);
    if(g_uploadedSerial!=rt_frame_serial()) {
        if(rt_gl_active())glBindBuffer(GL_PIXEL_UNPACK_BUFFER,g_pixelBuffers[0]);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,g_texW,g_texH,GL_RGBA,GL_UNSIGNED_BYTE,rt_gl_active()?nullptr:pixels);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER,0);g_uploadedSerial=rt_frame_serial();
    }
    glClear(GL_COLOR_BUFFER_BIT);
    glBegin(GL_QUADS);
    glTexCoord2f(0, 0); glVertex2f(0, 1);
    glTexCoord2f(1, 0); glVertex2f(1, 1);
    glTexCoord2f(1, 1); glVertex2f(1, 0);
    glTexCoord2f(0, 1); glVertex2f(0, 0);
    glEnd();
    glDisable(GL_TEXTURE_2D);
}

// Blit the ray-traced scene's per-pixel depth into the GL depth buffer so
// world-space overlays (break debris, voxel outline, placement preview) are
// occluded correctly by blocks. Called once per game frame, right after the
// frame blit; the overlays then draw with a real depth test.
// Two legacy-GL pitfalls: depth is only written while the depth test is
// ENABLED (blit with GL_ALWAYS so every pixel passes), and glDrawPixels also
// paints the current raster color into the color buffer, so color writes must
// be masked off or the whole window gets overdrawn white.
// depthSerial: serial of the frame the depth buffer belongs to. When it
// equals the serial of the last successful blit and nothing drew into the GL
// depth buffer since, the attachment is already correct and only the depth
// range (which no overlay changes) is restored.
static void blitSceneDepth(const float* depth, uint64_t depthSerial) {
    // The depth attachment is cleared unconditionally and re-rasterised
    // below. Clearing it and then skipping the blit is what let overlay
    // geometry punch through walls on a frozen frame.
    glClearDepth(1.0);
    glClear(GL_DEPTH_BUFFER_BIT);
    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    glOrtho(0, g_winW, 0, g_winH, -1, 1);
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPushAttrib(GL_ENABLE_BIT | GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);
    glDepthMask(GL_TRUE);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glPixelZoom((float)g_winW / rt_width(), (float)g_winH / rt_height());
    glRasterPos2i(0, 0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER,g_pixelBuffers[1]);
    // The depth attachment is not guaranteed to survive glXSwapBuffers, and
    // this function clears it above. Always rasterise the frame's depth (also
    // on a frozen frame) or the overlays lose all scene occlusion.
    if (depth || rt_gl_active()) {
        if (!rt_gl_active() && g_depthUploadSerial != depthSerial) {
            glBufferSubData(GL_PIXEL_UNPACK_BUFFER,0,(size_t)rt_width()*rt_height()*sizeof(float),depth);
            g_depthUploadSerial=depthSerial;
        }
        glDrawPixels(rt_width(),rt_height(),GL_DEPTH_COMPONENT,GL_FLOAT,nullptr);
    }
    g_depthBlitSerial = depthSerial;
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER,0);
    glPixelZoom(1.f, 1.f);
    glPopAttrib(); // restores depth-test/color-mask state
}

// shared camera matrices for the world-space overlays (voxel outline,
// placement preview, particle cubes); must match the rt_depth projection
static void overlayCamMatrices(const CamParams& cam, float m[16], float pr[16]) {
    float3 r = cam.right, u = cam.up, f = cam.fwd;
    for (int i = 0; i < 16; ++i) { m[i] = 0.f; pr[i] = 0.f; }
    m[0] = r.x;  m[4] = r.y;  m[8]  = r.z;   m[12] = -dot3(r, cam.pos);
    m[1] = u.x;  m[5] = u.y;  m[9]  = u.z;   m[13] = -dot3(u, cam.pos);
    m[2] = -f.x; m[6] = -f.y; m[10] = -f.z;  m[14] =  dot3(f, cam.pos);
    m[15] = 1.f;
    const float nearP = GL_NEAR, farP = GL_FAR;
    pr[0] = 1.f / (cam.tanHalfFov * cam.aspect);
    pr[5] = 1.f / cam.tanHalfFov;
    pr[10] = (farP + nearP) / (nearP - farP);
    pr[11] = -1.f;
    pr[14] = 2.f * farP * nearP / (nearP - farP);
}

// Colour-tinted outline around the voxel/sphere under the crosshair
// (brightness/opacity/width configurable in OPTIONS → OVERLAY). Depth-tested
// against the ray-traced scene depth (blitSceneDepth) so edges hidden behind
// blocks are not drawn through them.
void drawVoxelOutline(const CamParams& cam, const Pick& pk) {
    if (!g_cfg.outlineEnabled) return;
    float m[16], pr[16];
    overlayCamMatrices(cam, m, pr);
    glMatrixMode(GL_PROJECTION); glLoadMatrixf(pr);
    glMatrixMode(GL_MODELVIEW);  glLoadMatrixf(m);

    glDisable(GL_TEXTURE_2D);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_FALSE);
    glLineWidth(g_cfg.outlineThickness);
    float b = g_cfg.outlineBrightness;
    glColor4f(b, b, b, g_cfg.outlineOpacity);

    if (pk.sphereIdx >= 0 && pk.sphereIdx < (int)g_world.spheres.size()) {
        const SphereD& sd = g_world.spheres[pk.sphereIdx];
        // sphere center in window-local coordinates
        float3 sc = f3((float)(sd.x - g_world.originX()),
                       (float)(sd.y - g_world.originY()),
                       (float)(sd.z - g_world.originZ()));
        float rad = sd.r + 0.012f;
        // single camera-facing circle through the sphere center (silhouette);
        // only the near side is ever visible, no see-through wrapping
        float3 vf = norm3(sc - cam.pos);
        float3 vt = norm3(cross3(fabsf(vf.y) < 0.99f ? f3(0, 1, 0) : f3(1, 0, 0), vf));
        float3 vb = cross3(vf, vt);
        glBegin(GL_LINE_LOOP);
        for (int i = 0; i < 48; ++i) {
            float a = i / 48.f * 6.2831853f;
            float3 p = sc + vt * (cosf(a) * rad) + vb * (sinf(a) * rad);
            glVertex3f(p.x, p.y, p.z);
        }
        glEnd();
    } else {
        float minx, miny, minz, maxx, maxy, maxz;
        if (pk.isSmall) {
            minx = pk.cx + pk.sx * SMALL_SIZE; maxx = minx + SMALL_SIZE;
            miny = pk.cy + pk.sy * SMALL_SIZE; maxy = miny + SMALL_SIZE;
            minz = pk.cz + pk.sz * SMALL_SIZE; maxz = minz + SMALL_SIZE;
        } else {
            minx = (float)pk.cx; maxx = minx + 1.f;
            miny = (float)pk.cy; maxy = miny + 1.f;
            minz = (float)pk.cz; maxz = minz + 1.f;
        }
        const float e = 0.002f;
        minx -= e; miny -= e; minz -= e; maxx += e; maxy += e; maxz += e;
        // back-face culling: an edge is drawn only when the eye is on the
        // outer side of at least one of its two adjacent faces, so the far
        // side of the voxel never shows through
        float ex = cam.pos.x, ey = cam.pos.y, ez = cam.pos.z;
        bool xm = ex < minx, xp = ex > maxx;
        bool ym = ey < miny, yp = ey > maxy;
        bool zm = ez < minz, zp = ez > maxz;
        glBegin(GL_LINES);
        if (ym || zm) { glVertex3f(minx,miny,minz); glVertex3f(maxx,miny,minz); }
        if (ym || zp) { glVertex3f(minx,miny,maxz); glVertex3f(maxx,miny,maxz); }
        if (yp || zm) { glVertex3f(minx,maxy,minz); glVertex3f(maxx,maxy,minz); }
        if (yp || zp) { glVertex3f(minx,maxy,maxz); glVertex3f(maxx,maxy,maxz); }
        if (xm || zm) { glVertex3f(minx,miny,minz); glVertex3f(minx,maxy,minz); }
        if (xm || zp) { glVertex3f(minx,miny,maxz); glVertex3f(minx,maxy,maxz); }
        if (xp || zm) { glVertex3f(maxx,miny,minz); glVertex3f(maxx,maxy,minz); }
        if (xp || zp) { glVertex3f(maxx,miny,maxz); glVertex3f(maxx,maxy,maxz); }
        if (xm || ym) { glVertex3f(minx,miny,minz); glVertex3f(minx,miny,maxz); }
        if (xm || yp) { glVertex3f(minx,maxy,minz); glVertex3f(minx,maxy,maxz); }
        if (xp || ym) { glVertex3f(maxx,miny,minz); glVertex3f(maxx,miny,maxz); }
        if (xp || yp) { glVertex3f(maxx,maxy,minz); glVertex3f(maxx,maxy,maxz); }
        glEnd();
    }
    glLineWidth(1.f);
    glDepthMask(GL_TRUE);
    glDisable(GL_DEPTH_TEST);
}

// placement preview: a translucent ghost of the block that would be placed at
// the current size's grid position (material tint; red when the target is
// blocked or overlaps the player). Depth-tested against the scene like the
// voxel outline, so the ghost hides behind geometry.
void drawPlacementPreview(const CamParams& cam, const Pick& pk) {
    const Item* item = uiSelectedItem();
    if (!item || item->shape == SHAPE_SPHERE || !g_cfg.previewEnabled) return;
    PlaceTarget t;
    blockPlaceTarget(pk, g_blockSize, t);
    bool ok = canPlaceBlock(t, g_blockSize);

    float m[16], pr[16];
    overlayCamMatrices(cam, m, pr);
    glMatrixMode(GL_PROJECTION); glLoadMatrixf(pr);
    glMatrixMode(GL_MODELVIEW);  glLoadMatrixf(m);

    const float e = 0.002f;
    float minx = t.minx - e, miny = t.miny - e, minz = t.minz - e;
    float maxx = t.maxx + e, maxy = t.maxy + e, maxz = t.maxz + e;

    glDisable(GL_TEXTURE_2D);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_FALSE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    // translucent fill (alpha scaled by preview opacity, tint by brightness)
    float3 c = breakColor(item->mat);
    float br = g_cfg.previewBrightness, op = g_cfg.previewOpacity;
    if (ok) glColor4f(c.x * br, c.y * br, c.z * br, 0.22f * op);
    else    glColor4f(0.90f * br, 0.25f * br, 0.20f * br, 0.30f * op);
    glBegin(GL_QUADS);
    glVertex3f(maxx, miny, minz); glVertex3f(maxx, miny, maxz);
    glVertex3f(maxx, maxy, maxz); glVertex3f(maxx, maxy, minz);
    glVertex3f(minx, miny, maxz); glVertex3f(minx, miny, minz);
    glVertex3f(minx, maxy, minz); glVertex3f(minx, maxy, maxz);
    glVertex3f(minx, maxy, minz); glVertex3f(maxx, maxy, minz);
    glVertex3f(maxx, maxy, maxz); glVertex3f(minx, maxy, maxz);
    glVertex3f(minx, miny, maxz); glVertex3f(maxx, miny, maxz);
    glVertex3f(maxx, miny, minz); glVertex3f(minx, miny, minz);
    glVertex3f(minx, miny, maxz); glVertex3f(maxx, miny, maxz);
    glVertex3f(maxx, maxy, maxz); glVertex3f(minx, maxy, maxz);
    glVertex3f(maxx, miny, minz); glVertex3f(minx, miny, minz);
    glVertex3f(minx, maxy, minz); glVertex3f(minx, miny, maxz);
    glEnd();

    // white/red wire border on top of the fill (brightness/width configurable)
    float br2 = g_cfg.previewBrightness;
    if (ok) glColor4f(br2, br2, br2, 0.85f);
    else    glColor4f(br2, 0.35f * br2, 0.30f * br2, 0.9f);
    glLineWidth(g_cfg.previewThickness);
    glBegin(GL_LINES);
    glVertex3f(minx,miny,minz); glVertex3f(maxx,miny,minz);
    glVertex3f(minx,miny,maxz); glVertex3f(maxx,miny,maxz);
    glVertex3f(minx,maxy,minz); glVertex3f(maxx,maxy,minz);
    glVertex3f(minx,maxy,maxz); glVertex3f(maxx,maxy,maxz);
    glVertex3f(minx,miny,minz); glVertex3f(minx,miny,maxz);
    glVertex3f(minx,maxy,minz); glVertex3f(minx,maxy,maxz);
    glVertex3f(maxx,miny,minz); glVertex3f(maxx,miny,maxz);
    glVertex3f(maxx,maxy,minz); glVertex3f(maxx,maxy,maxz);
    glVertex3f(minx,miny,minz); glVertex3f(minx,maxy,minz);
    glVertex3f(maxx,miny,minz); glVertex3f(maxx,maxy,minz);
    glVertex3f(minx,miny,maxz); glVertex3f(minx,maxy,maxz);
    glVertex3f(maxx,miny,maxz); glVertex3f(maxx,maxy,maxz);
    glEnd();
    glLineWidth(1.f);
    glDepthMask(GL_TRUE);
    glDisable(GL_DEPTH_TEST);
}

// ------------------------------------------------------------------ particles
// sun/ambient state for particle lighting, mirrored from renderer.cu (makeSky
// + the diffuse ambient term) so debris is lit consistently with the scene
struct ParticleLight {
    float3 sunDir, sunCol, amb;
    float  sunI;
    float  exposure;
};

static ParticleLight particleLight(float dayTime) {
    const float DAY_LEN = 600.f;
    float a = dayTime * 6.2831853f / DAY_LEN;
    ParticleLight L;
    L.sunDir = norm3(f3(cosf(a) * 0.71f, sinf(a), 0.32f));
    float dl = clampf((L.sunDir.y + 0.08f) / 0.30f, 0.f, 1.f);
    dl = dl * dl * (3.f - 2.f * dl); // smoothstep daylight
    L.sunI = 2.6f * dl;
    L.sunCol = lerp3(f3(1.0f, 0.96f, 0.88f), f3(1.0f, 0.50f, 0.22f),
                     clampf(1.f - L.sunDir.y * 2.5f, 0.f, 1.f) * 0.8f);
    L.amb = lerp3(f3(0.05f, 0.06f, 0.10f), f3(0.30f, 0.36f, 0.46f), dl);
    L.exposure = 1.15f * g_cfg.brightness;
    return L;
}

// one opaque particle cube lit by the scene sun + ambient (+ optional shadow),
// through the same Reinhard curve the renderer applies, so debris obeys the
// world's lighting instead of a flat tint. lit=false keeps the plain tint
// (self-luminous emissive fragments).
static void drawParticleCube(const Particle& pt, float3 tint,
                             const ParticleLight& L, float shadow, bool lit) {
    float s = pt.size * 0.5f;
    float x0 = pt.pos.x - s, x1 = pt.pos.x + s;
    float y0 = pt.pos.y - s, y1 = pt.pos.y + s;
    float z0 = pt.pos.z - s, z1 = pt.pos.z + s;
    auto faceCol = [&](float nx, float ny, float nz) {
        float3 c = tint;
        if (lit) {
            float ndl = dot3(L.sunDir, f3(nx, ny, nz));
            float3 irr = L.amb + L.sunCol * (L.sunI * fmaxf(ndl, 0.f) * shadow);
            irr = f3(1.f - expf(-irr.x * L.exposure),
                     1.f - expf(-irr.y * L.exposure),
                     1.f - expf(-irr.z * L.exposure));
            c = tint * irr;
        }
        return fmin3(c, f3(1, 1, 1));
    };
    float3 px = faceCol( 1, 0, 0), nx = faceCol(-1, 0, 0);
    float3 py = faceCol( 0, 1, 0), ny = faceCol( 0,-1, 0);
    float3 pz = faceCol( 0, 0, 1), nz = faceCol( 0, 0,-1);
    glBegin(GL_QUADS);
    // +X / -X
    glColor3f(px.x, px.y, px.z);
    glVertex3f(x1, y0, z0); glVertex3f(x1, y0, z1);
    glVertex3f(x1, y1, z1); glVertex3f(x1, y1, z0);
    glColor3f(nx.x, nx.y, nx.z);
    glVertex3f(x0, y0, z1); glVertex3f(x0, y0, z0);
    glVertex3f(x0, y1, z0); glVertex3f(x0, y1, z1);
    // top / bottom
    glColor3f(py.x, py.y, py.z);
    glVertex3f(x0, y1, z0); glVertex3f(x1, y1, z0);
    glVertex3f(x1, y1, z1); glVertex3f(x0, y1, z1);
    glColor3f(ny.x, ny.y, ny.z);
    glVertex3f(x0, y0, z1); glVertex3f(x1, y0, z1);
    glVertex3f(x1, y0, z0); glVertex3f(x0, y0, z0);
    // +Z / -Z
    glColor3f(pz.x, pz.y, pz.z);
    glVertex3f(x0, y0, z1); glVertex3f(x1, y0, z1);
    glVertex3f(x1, y1, z1); glVertex3f(x0, y1, z1);
    glColor3f(nz.x, nz.y, nz.z);
    glVertex3f(x1, y0, z0); glVertex3f(x0, y0, z0);
    glVertex3f(x0, y1, z0); glVertex3f(x1, y1, z0);
    glEnd();
}

// break-debris overlay: opaque pass (far -> near, depth-tested against the
// ray-traced scene) then an additive glow pass for emissive particles
static void drawParticles(const CamParams& cam) {
    const Particle* p = g_particles.data();
    const int cap = g_particles.capacity();
    int idx[ParticleSystem::MAX_PARTICLES];
    float dist[ParticleSystem::MAX_PARTICLES];
    int cnt = 0;
    for (int i = 0; i < cap; ++i) {
        if (!p[i].active) continue;
        float3 d = p[i].pos - cam.pos;
        idx[cnt] = i;
        dist[cnt] = dot3(d, d);
        ++cnt;
    }
    if (!cnt) return;
    // insertion sort, far -> near (opaque painter's order)
    for (int i = 1; i < cnt; ++i) {
        float di = dist[i]; int pi = idx[i];
        int j = i - 1;
        while (j >= 0 && dist[j] < di) { dist[j + 1] = dist[j]; idx[j + 1] = idx[j]; --j; }
        dist[j + 1] = di; idx[j + 1] = pi;
    }

    float m[16], pr[16];
    overlayCamMatrices(cam, m, pr);
    // Save the caller's GL state: the ray-traced frame and every UI overlay
    // drawn after us assume the default state (GL_BLEND on, blend func
    // SRC_ALPHA/ONE_MINUS_SRC_ALPHA). Leaving our temporary additive/disabled
    // state behind made overlays opaque-black and fonts render as white blocks.
    glPushAttrib(GL_ENABLE_BIT | GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT |
                 GL_CURRENT_BIT | GL_LINE_BIT);
    glDisable(GL_TEXTURE_2D);
    // the scene depth was already blitted by blitSceneDepth this frame
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    glMatrixMode(GL_PROJECTION); glLoadMatrixf(pr);
    glMatrixMode(GL_MODELVIEW);  glLoadMatrixf(m);
    glDepthFunc(GL_LESS);

    const ParticleLight L = particleLight(g_dayTime);
    // Rain is rendered as pale, fine, alpha-blended streaks rather than
    // opaque cubes. Motion determines the short silk-like tail.
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glLineWidth(1.15f);
    glBegin(GL_LINES);
    for (int k = 0; k < cnt; ++k) {
        const Particle& pt = p[idx[k]];
        if (!pt.rainStreak) continue;
        float3 tail = pt.pos - pt.vel * 0.022f;
        glColor4f(pt.color.x, pt.color.y, pt.color.z, 0.62f);
        glVertex3f(pt.pos.x, pt.pos.y, pt.pos.z);
        glVertex3f(tail.x, tail.y, tail.z);
    }
    glEnd();
    // opaque debris pass (per-particle sun shadow: raycast toward the sun)
    glDisable(GL_BLEND);
    for (int k = 0; k < cnt; ++k) {
        const Particle& pt = p[idx[k]];
        if (pt.emissive || pt.rainStreak) continue;
        // The CPU raycast used to run for every debris cube every frame and
        // could generate high-altitude chunks just to find out nobody was
        // there. A shadow ray that long is only worth tracing for blocks
        // close to the eye; everything else gets the cheap analytic term.
        float shadow = 1.f;
        if (L.sunI > 0.02f && len3(pt.pos - cam.pos) < 24.f) {
            Pick pk;
            float3 o = pt.pos + L.sunDir * 0.1f + f3(0, 0.05f, 0);
            if (worldRaycast(g_world, o, L.sunDir, 12.f, pk)) shadow = 0.f;
        }
        drawParticleCube(pt, pt.color, L, shadow, true);
    }
    // additive glow pass (emissive debris from MAT_LIGHT voxels)
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE);
    for (int k = 0; k < cnt; ++k) {
        const Particle& pt = p[idx[k]];
        if (!pt.emissive || pt.rainStreak) continue;
        drawParticleCube(pt, fmin3(pt.color * 1.35f, f3(1, 1, 1)), L, 1.f, false);
    }
    glPopAttrib(); // restores blend enable/func + depth/texture/current state
}

// small cross at screen center, always drawn with color inversion
void drawCrosshair() {
    if (!g_cfg.crosshairEnabled) return;
    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    glOrtho(0, g_winW, 0, g_winH, -1, 1);
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    glDisable(GL_TEXTURE_2D);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    float cx = g_winW * 0.5f, cy = g_winH * 0.5f;
    // ---- the hand tool's cursor: an open hand that closes into a grip
    // while the button is held, the way a hand reads in VR menus
    if (g_app == APP_GAME && g_tool == TOOL_DEFINE &&
        g_defineKind == DEFINE_HAND) {
        const float s = fmaxf(14.f, g_cfg.crosshairSize * 0.95f);
        const float b = g_cfg.crosshairBrightness;
        const float a = g_cfg.crosshairOpacity * 0.92f;
        // eased 0..1 grip: the eased value keeps the curl smooth even when
        // the button is tapped for a single frame
        // (a fixed per-frame ease: this overlay has no access to the UI
        // engine's frame clock, and the pose only needs to read smoothly)
        static float grip = 0.f;
        const float want = g_handHeld ? 1.f : 0.f;
        grip += (want - grip) * 0.35f;
        if (fabsf(grip - want) < 0.002f) grip = want;
        glColor4f(b, b, b, a);
        // the palm: a rounded block, a touch smaller when gripping
        const float pw = s * (0.62f - 0.04f * grip);
        const float ph = s * (0.56f - 0.06f * grip);
        const float py = cy - s * 0.30f + s * 0.04f * grip;
        glBegin(GL_QUADS);
        glVertex2f(cx - pw, py - ph); glVertex2f(cx + pw, py - ph);
        glVertex2f(cx + pw, py + ph); glVertex2f(cx - pw, py + ph);
        glEnd();
        // four fingers standing up out of the palm; the curl shortens them
        // and bends them slightly back
        const float fw = pw * 0.34f;
        const float open = s * 0.62f, closed = s * 0.20f;
        const float fh = open + (closed - open) * grip;
        const float spread = pw * 0.72f;
        for (int i = 0; i < 4; ++i) {
            const float fx = cx - spread + (float)i * (spread * 2.f / 3.f);
            const float lean = (float)(i - 2) * 0.06f * grip;   // curl inward
            glBegin(GL_QUADS);
            glVertex2f(fx - fw + lean * s, py + ph - 2.f);
            glVertex2f(fx + fw + lean * s, py + ph - 2.f);
            glVertex2f(fx + fw * 0.86f + lean * s, py + ph + fh);
            glVertex2f(fx - fw * 0.86f + lean * s, py + ph + fh);
            glEnd();
        }
        // the thumb, folded against the palm while gripping
        const float tw = pw * 0.36f;
        const float tx = cx - pw - tw * 0.4f - s * 0.10f * grip;
        const float ty0 = py - ph * 0.25f;
        const float ty1 = ty0 + s * (0.42f - 0.20f * grip);
        glBegin(GL_QUADS);
        glVertex2f(tx - tw, ty0); glVertex2f(tx + tw, ty0);
        glVertex2f(tx + tw, ty1); glVertex2f(tx - tw, ty1);
        glEnd();
        return;
    }
    // the define-cursor replaces the cross with the modern pointer: a solid
    // arrow head without a tail (a selection cursor, not an aim reticle)
    if (g_app == APP_GAME && g_tool == TOOL_DEFINE &&
        g_defineKind == DEFINE_CURSOR) {
        float s = g_cfg.crosshairSize * 0.55f;
        glColor4f(g_cfg.crosshairBrightness, g_cfg.crosshairBrightness,
                  g_cfg.crosshairBrightness, g_cfg.crosshairOpacity);
        glBegin(GL_TRIANGLES);
        glVertex2f(cx - s * 0.45f, cy + s * 0.5f);
        glVertex2f(cx - s * 0.45f, cy - s * 0.5f);
        glVertex2f(cx + s * 0.62f, cy);
        glEnd();
        return;
    }
    float half = g_cfg.crosshairSize * 0.5f;
    float th = fmaxf(1.f, g_cfg.crosshairSize / 7.f);
    float b = g_cfg.crosshairBrightness;
    glColor4f(b, b, b, g_cfg.crosshairOpacity);
    glBegin(GL_QUADS);
    glVertex2f(cx - half, cy - th); glVertex2f(cx + half, cy - th);
    glVertex2f(cx + half, cy + th); glVertex2f(cx - half, cy + th);
    glVertex2f(cx - th, cy - half); glVertex2f(cx + th, cy - half);
    glVertex2f(cx + th, cy + half); glVertex2f(cx - th, cy + half);
    glEnd();
}

// ---- tool world overlays: the brush ghost + the define-tool selection
// box. Same matrix/frame contract as the voxel outline: overlayCamMatrices
// + window-local block coordinates + depth-tested lines.
static void toolWireBox(float minx, float miny, float minz,
                        float maxx, float maxy, float maxz,
                        float r, float g, float b, float a, float w,
                        bool fill) {
    glLineWidth(w);
    if (fill) { // translucent faces so the footprint reads as a volume
        glColor4f(r, g, b, a * 0.25f);
        glBegin(GL_QUADS);
        glVertex3f(maxx, miny, minz); glVertex3f(maxx, miny, maxz);
        glVertex3f(maxx, maxy, maxz); glVertex3f(maxx, maxy, minz);
        glVertex3f(minx, miny, maxz); glVertex3f(minx, miny, minz);
        glVertex3f(minx, maxy, minz); glVertex3f(minx, maxy, maxz);
        glVertex3f(minx, maxy, minz); glVertex3f(maxx, maxy, minz);
        glVertex3f(maxx, maxy, maxz); glVertex3f(minx, maxy, maxz);
        glVertex3f(minx, miny, maxz); glVertex3f(maxx, miny, maxz);
        glVertex3f(maxx, miny, minz); glVertex3f(minx, miny, minz);
        glEnd();
    }
    glColor4f(r, g, b, a);
    glBegin(GL_LINES);
    glVertex3f(minx,miny,minz); glVertex3f(maxx,miny,minz);
    glVertex3f(minx,miny,maxz); glVertex3f(maxx,miny,maxz);
    glVertex3f(minx,maxy,minz); glVertex3f(maxx,maxy,minz);
    glVertex3f(minx,maxy,maxz); glVertex3f(maxx,maxy,maxz);
    glVertex3f(minx,miny,minz); glVertex3f(minx,miny,maxz);
    glVertex3f(minx,maxy,minz); glVertex3f(minx,maxy,maxz);
    glVertex3f(maxx,miny,minz); glVertex3f(maxx,miny,maxz);
    glVertex3f(maxx,maxy,minz); glVertex3f(maxx,maxy,maxz);
    glVertex3f(minx,miny,minz); glVertex3f(minx,maxy,minz);
    glVertex3f(maxx,miny,minz); glVertex3f(maxx,maxy,minz);
    glVertex3f(minx,miny,maxz); glVertex3f(minx,maxy,maxz);
    glVertex3f(maxx,miny,maxz); glVertex3f(maxx,maxy,maxz);
    glEnd();
}

void drawToolOverlay(const CamParams& cam) {
    if (g_app != APP_GAME || uiAnyOverlayOpen()) return;
    float3 eye = g_player.pos + f3(0, Player::EYE, 0);
    float3 fwd = playerForward(g_player);

    // the brush ghost needs a live pick; the selection box does not
    Pick pk;
    bool havePick = worldRaycast(g_world, eye, fwd, PICK_DIST + 3.f, pk);
    bool brushBox = g_tool == TOOL_BRUSH && havePick && pk.hit;
    // the selection box is drawn in both define modes: in CURSOR it
    // shows what the drag selects, in HAND it shows the region that the
    // right button turns into a rigid body
    bool selBox = g_tool == TOOL_DEFINE && g_sel.active;
    if (!brushBox && !selBox) return;

    float m[16], pr[16];
    overlayCamMatrices(cam, m, pr);
    glMatrixMode(GL_PROJECTION); glLoadMatrixf(pr);
    glMatrixMode(GL_MODELVIEW);  glLoadMatrixf(m);
    glDisable(GL_TEXTURE_2D);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_FALSE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    if (brushBox) {
        int cx, cy, cz;
        pickLargeCell(g_world, pk, cx, cy, cz);
        const int lo = -(g_brushSize / 2);
        float x0 = (float)(cx + lo), y0 = (float)(cy + lo), z0 = (float)(cz + lo);
        float s = (float)g_brushSize;
        // erase reads red, paint reads cyan-white
        float er = g_paintHeld == 2 ? 1.f : 0.45f;
        float eg = g_paintHeld == 2 ? 0.35f : 0.85f;
        float eb = g_paintHeld == 2 ? 0.30f : 0.95f;
        const float e = 0.01f;
        toolWireBox(x0 - e, y0 - e, z0 - e, x0 + s + e, y0 + s + e, z0 + s + e,
                    er, eg, eb, 0.85f, 1.5f, true);
    }
    if (selBox) {
        const float e = 0.01f;
        // yellow while the cursor selects, cyan while the hand is about to
        // lift the region
        const bool hand = g_defineKind == DEFINE_HAND;
        toolWireBox((float)g_sel.x0 - e, (float)g_sel.y0 - e, (float)g_sel.z0 - e,
                    (float)(g_sel.x1 + 1) + e, (float)(g_sel.y1 + 1) + e,
                    (float)(g_sel.z1 + 1) + e,
                    hand ? 0.35f : 0.98f, hand ? 0.90f : 0.85f,
                    hand ? 0.95f : 0.20f, 0.95f, 2.f, true);
    }
    glLineWidth(1.f);
    glDepthMask(GL_TRUE);
    glDisable(GL_DEPTH_TEST);
}

// ---- the bottom-right status panel: one box, always visible in the game,
// holding (bottom to top) the selected item + its placement size, the
// active tool, and the current weather. It replaces the old held-item box,
// which used to paint over the tool text.
void drawToolHud() {
    if (g_app != APP_GAME) return;
    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    glOrtho(0, g_winW, 0, g_winH, -1, 1);
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    const Item* item = uiSelectedItem();
    char lines[6][96];
    int n = 0;
    if (item && (item->mat || item->shape == SHAPE_SPHERE)) {
        snprintf(lines[n++], 96, "%s", uiSelectedLabel());
        if (item->shape == SHAPE_SPHERE)
            snprintf(lines[n++], 96, "SPHERE r=%.2f", g_sphereRadius);
        else
            snprintf(lines[n++], 96, "SIZE %s",
                     g_blockSize == BSIZE_LARGE ? "LARGE" :
                     g_blockSize == BSIZE_MEDIUM ? "MEDIUM" : "SMALL");
    }
    // the tool line
    if (g_tool == TOOL_SINGLE)
        snprintf(lines[n++], 96, "TOOL SINGLE");
    else if (g_tool == TOOL_BRUSH)
        snprintf(lines[n++], 96, "TOOL BRUSH %s x%d",
                 brushKindName(g_brushKind), g_brushSize);
    else if (g_defineKind == DEFINE_CURSOR)
        snprintf(lines[n++], 96, "TOOL DEFINE CURSOR");
    else
        snprintf(lines[n++], 96, "TOOL DEFINE HAND");
    // the shortcut line: the define tools need their keys spelled out
    if (g_tool == TOOL_DEFINE) {
        if (g_defineKind == DEFINE_CURSOR)
            snprintf(lines[n++], 96, "LMB drag box  G nudge  R/M rot  S scale");
        else if (g_sel.active)
            snprintf(lines[n++], 96, "LMB grab / tap shove  RMB lift box");
        else
            snprintf(lines[n++], 96, "LMB grab / tap shove  B: cursor to pick");
    }
    snprintf(lines[n++], 96, "WEATHER %s", g_weather.name());

    const int lineH = uiHudLineH();
    float boxH = (float)(n * lineH) + 10.f;
    int wMax = 0;
    for (int i = 0; i < n; ++i)
        wMax = std::max(wMax, (int)uiHudTextW(lines[i], 1.f));
    float boxW = (float)wMax + 16.f;
    float x0 = (float)g_winW - boxW - 8.f, y0 = 8.f;
    uiHudRect(x0 - 6.f, y0, boxW + 6.f, boxH, 0.f, 0.f, 0.f, 0.45f);
    float ty = y0 + 4.f;
    for (int i = 0; i < n; ++i) {
        if (i == 0)                       glColor4f(0.95f, 0.95f, 0.98f, 1.f);
        else if (i == 1)                  glColor4f(0.85f, 0.88f, 0.70f, 1.f);
        else if (i == n - 1)               glColor4f(0.65f, 0.80f, 0.95f, 1.f);
        else if (i == n - 2 && g_tool == TOOL_DEFINE)
                                         glColor4f(0.70f, 0.90f, 0.75f, 1.f);
        else                              glColor4f(0.92f, 0.94f, 0.98f, 1.f);
        uiHudText(x0 + 3.f, ty, 1.f, lines[i]);
        ty += lineH;
    }
}

// menu background: static camera over the demo world, time flowing
void renderMenuFrame() {
    ensureMenuWorld();   // it was released when the game took over
    uint64_t previous=g_menuWorld.renderVersion();
    g_menuWorld.setViewPosition(f3(24,9,92));
    g_menuWorld.setLOD(false,(int)g_cfg.lodStartChunks,(int)g_cfg.farDistChunks); // no LOD on the title scene
    g_menuWorld.syncGPU();
    if(previous!=g_menuWorld.renderVersion())g_menuAccum=1;
    int rd = (int)g_cfg.renderDistChunks;
    if (g_menuWorld.winChunksX != rd) {
        g_menuWorld.setWindowChunks(rd);
        g_menuWorld.syncGPU();
        g_menuAccum = 1;
    }
    if (g_menuWorld.poolSlots() != (int)g_cfg.subdivPoolSlots) {
        g_menuWorld.setPoolSlots((int)g_cfg.subdivPoolSlots);
        g_menuWorld.syncGPU();
        g_menuAccum = 1;
    }
    CamParams cam{};
    float3 mf = norm3(f3(58.f, 3.f, 46.f) - f3(24.f, 9.f, 92.f));
    float3 mr = norm3(cross3(mf, f3(0, 1, 0)));
    cam.pos = f3(24.f, 9.f, 92.f);
    cam.fwd = mf;
    cam.right = mr;
    cam.up = norm3(cross3(mr, mf));
    cam.tanHalfFov = tanf(clampf(g_cfg.fov / clampf(g_cfg.lensZoom, 0.25f, 16.f), 1.f, 170.f) * 0.5f * 3.14159265f / 180.f);
    cam.aspect = (float)rt_width() / (float)rt_height();
    cam.exposure = 1.15f * g_cfg.brightness;
    cam.contrast = g_cfg.contrast;
    cam.dayTime = (float)g_menuDayTime;
    cam.animTime = (float)g_animTime;
    cam.blend = g_menuAccum==1?1.f:0.12f; // EMA: tracks the moving sun
    cam.originX = (float)g_menuWorld.originX();
    cam.originY = (float)g_menuWorld.originY();
    cam.originZ = (float)g_menuWorld.originZ();
    cam.width = rt_width(); cam.height = rt_height();
    cam.spp = 1;
    cam.denoise = g_cfg.renderDenoise;
    cam.bounces = g_cfg.renderBounces;
    cam.shadows = g_cfg.shadowsEnabled;
    cam.gi = g_cfg.giEnabled;
    cam.ao = g_cfg.aoEnabled;
    cam.cloudQuality = g_cfg.cloudQuality;
    cam.cloudDensity = g_cfg.cloudDensity;
    cam.windTime = (float)g_windTime;
    cam.atmo = buildAtmoFromConfig(false);
    cam.tonemapCurve = g_cfg.tonemapCurve;
    cam.denoiseStrength = g_cfg.denoiseStrength;
    cam.denoiseRadius = g_cfg.denoiseRadius;
    cam.denoiseFalloff = g_cfg.denoiseFalloff;
    cam.denoiseMinStrength = g_cfg.denoiseMinStrength;
        cam.denoiseVarianceGain = g_cfg.denoiseVarianceGain;
        cam.denoiseVarianceMax = g_cfg.denoiseVarianceMax;
    // The menu runs an EMA (or a hard replace on the first frame): the
    // effective sample count stays small, so the filter keeps its strength.
    cam.accumSamples = rt_effective_samples(cam.blend, 1.f, (float)g_menuAccum);
    cam.rngSeed = g_cfg.rngSeed;
    cam.cloudCache=g_cfg.cloudCache;
    cam.frame = g_menuAccum;
    if (g_menuAccum < FRAME_CAP) g_menuAccum++; // keep RNG patterns fresh
    if (g_cfg.lowSpec) rt_apply_low_spec(cam);
    rt_render(cam);
}

// ---- Shift+F3 debug panels --------------------------------------------------
// Three extra overlays alongside the F3 HUD: FRAME (render pipeline + the
// adaptive-resolution controller), WORLD (window/streaming/far-LOD state)
// and SIM (weather, fluid, rigid bodies, particles). Shift+F3 toggles them
// all at once (plus the HUD and the minimap); the console's `perf`/`stats`
// print the same numbers.
static void debugPanel(const char* title, const char* const* lines, int n,
                       bool right, float topY) {
    const float scale = 1.0f;
    const int lineH = uiHudLineH();
    int maxW = uiHudTextW(title, scale);
    for (int i = 0; i < n; ++i) {
        int w = uiHudTextW(lines[i], scale);
        if (w > maxW) maxW = w;
    }
    float boxH = (float)((n + 1) * lineH) + 10.f;
    float boxW = (float)maxW + 16.f;
    float x0 = right ? (float)g_winW - boxW - 8.f : 8.f;
    uiHudRect(x0 - 6.f, topY - boxH, boxW + 6.f, boxH, 0.f, 0.f, 0.f, 0.45f);
    float y = topY - lineH - 5.f;
    setCol(0.35f, 0.90f, 0.80f, 1.f);
    drawText(x0, y, scale, title);
    setCol(0.86f, 0.90f, 0.93f, 1.f);
    y -= (float)lineH;
    for (int i = 0; i < n; ++i) {
        uiHudText(x0, y, scale, lines[i]);
        y -= (float)lineH;
    }
}

void drawDebugPanels() {
    static char fr[9][160], wd[9][160], sm[9][160];
    static int tick = 0;
    if ((tick++ & 15) == 0) {   // refresh the text ~4x/s, draw every frame
        snprintf(fr[0], 160, "fps %d   frame %.1f ms (work %.1f)",
                 g_fpsShown, g_frameMs, g_frameWorkMs);
        snprintf(fr[1], 160, "res %dx%d  scale %.2f  adaptive %.2f%s",
                 rt_width(), rt_height(), g_appliedScale, g_adaptiveScale,
                 g_cfg.adaptiveRes ? "" : " (off)");
        snprintf(fr[2], 160, "spp %d  samples %u/%.0f  %s",
                 g_cfg.renderSamples > 0 ? g_cfg.renderSamples : 1,
                 g_accumSamples, (double)g_cfg.maxAccumFrames,
                 g_frozen ? "FROZEN" : "accumulating");
        snprintf(fr[3], 160, "temporal %s  burst %d  freeze %s  bounces %d",
                 renderTemporalName(g_cfg.renderTemporal), g_cfg.renderBurst,
                 g_cfg.renderFreeze ? "on" : "off", g_cfg.renderBounces);
        snprintf(fr[4], 160, "shadows %d  gi %d  ao %d  denoise %d  clouds %s",
                 g_cfg.shadowsEnabled, g_cfg.giEnabled, g_cfg.aoEnabled,
                 g_cfg.renderDenoise, cloudQualityName(g_cfg.cloudQuality));
        snprintf(fr[5], 160, "backend %s  gpu mode %d  split %.2f",
                 rt_backend_name(rt_backend()),
                 rt_gpu_mode(), g_cfg.gpuSplit);
        snprintf(fr[6], 160, "budget %.1f ms  host floor %.1f  cap %d vsync %d",
                 (double)adaptiveBudgetMs(), (double)g_costFloor, g_cfg.maxFps,
                 g_cfg.vsync);
        if (g_costModel.a >= 0.f)
            snprintf(fr[7], 160, "cost a %.1f  b %.1f  model %.1f ms  %s",
                     (double)g_costModel.a, (double)g_costModel.b,
                     (double)g_costModel.at(g_appliedScale * g_adaptiveScale),
                     g_adaptiveParked ? "PARKED" : "measuring");
        else
            snprintf(fr[7], 160, "cost model: needs two settled sizes");
        if (rt_pass_timing_enabled()) {
            RtPassTimes t = rt_pass_times();
            if (t.frames > 0)
                snprintf(fr[8], 160,
                         "gpu trace %.1f  hist %.1f  dn %.1f  present %.1f  cpu %.1f ms",
                         (double)t.trace, (double)t.history, (double)t.denoise,
                         (double)t.present, (double)t.cpu);
            else
                snprintf(fr[8], 160, "gpu pass timing: collecting...");
        }

        snprintf(wd[0], 160, "origin ch %lld %lld %lld  window %d^3 chunks",
                 (long long)g_world.winCX, (long long)g_world.winCY,
                 (long long)g_world.winCZ, g_world.winChunksX);
        int64_t abx = g_world.originBlockX() + (int64_t)floorf(g_player.pos.x);
        int64_t aby = g_world.originBlockY() + (int64_t)floorf(g_player.pos.y);
        int64_t abz = g_world.originBlockZ() + (int64_t)floorf(g_player.pos.z);
        snprintf(wd[1], 160, "player abs %lld %lld %lld  ch %lld %lld %lld",
                 (long long)abx, (long long)aby, (long long)abz,
                 (long long)floorDivM(abx, CHUNK), (long long)floorDivM(aby, CHUNK),
                 (long long)floorDivM(abz, CHUNK));
        snprintf(wd[2], 160, "cache %d chunks  %d sets touched  %d spheres",
                 (int)g_world.cache().size(), (int)g_world.touchedSets.size(),
                 (int)g_world.spheres.size());
        snprintf(wd[3], 160, "lod %s  start %.0f  far %.0f  grid %d^3  bands %d",
                 g_world.lodEnabled() ? "on" : "off", (double)g_cfg.lodStartChunks,
                 (double)g_cfg.farDistChunks, g_world.farLOD().size,
                 g_world.farLOD().bandCount);
        snprintf(wd[4], 160, "far radius %lld  %s  build %.0f%%",
                 (long long)g_world.farLOD().radius,
                 g_world.farLODReady() ? "ready" : "BUILDING",
                 (double)g_world.farBuildProgress() * 100.f);
        snprintf(wd[5], 160, "pool %d slots  probes %d  version %llu",
                 g_world.poolSlots(), (int)g_world.probeCacheSize(),
                 (unsigned long long)g_world.renderVersion());
        snprintf(wd[6], 160, "pending upload %d chunks  last upload %d",
                 (int)g_world.pendingChunks().size(),
                 (int)g_world.lastUploadedChunks());
        snprintf(wd[7], 160, "window dirty %d  prepared %.0f%%",
                 g_world.windowDirty ? 1 : 0,
                 (double)g_world.preparationProgress() * 100.f);
        snprintf(wd[8], 160, "play %.0f s  day clock %.1f/600  speed %.2fx",
                 g_playSeconds, g_dayTime, (double)g_cfg.timeSpeed);

        int mins = (int)(g_dayTime / 600.0 * 24.0 * 60.0) % (24 * 60);
        snprintf(sm[0], 160, "weather %s -> %s (%d%%)  biome %d",
                 g_weather.name(), g_weather.name(g_weather.next),
                 (int)(g_weather.blend * 100.f), g_weatherBiome);
        snprintf(sm[1], 160, "clouds %.2fx  towers %.2f  fog %.4f  overcast %.2f",
                 (double)g_weather.cloudMul, (double)g_weather.cloudTowers,
                 (double)g_weather.fog, (double)g_weather.overcast);
        snprintf(sm[2], 160, "wind %.2fx  precip %d at %.0f/s  day %02d:%02d",
                 (double)g_weather.windMul, g_weather.precip,
                 (double)g_weather.precipRate, mins / 60, mins % 60);
        snprintf(sm[3], 160, "fluid %d cells  %d sources  %d ticks%s%s",
                 (int)g_fluid.cellCount(), (int)g_fluid.sourceCount(),
                 (int)g_fluid.ticksDone(), g_fluid.active() ? "" : " (idle)",
                 g_fluid.settled() ? " (settled)" : "");
        snprintf(sm[4], 160, "particles %d/%d  bodies %d",
                 g_particles.activeCount(), ParticleSystem::MAX_PARTICLES,
                 (int)entityCount());
        for (int i = 0; i < 4; ++i) {
            if ((int)entityCount() <= i) break;
            const VoxelBody* b = entityGet((size_t)i);
            snprintf(sm[5 + i], 160, "body[%d] m %.1f at %.1f %.1f %.1f %s",
                     i, b->mass, b->px, b->py, b->pz,
                     b->grabbed ? "GRABBED" : (b->asleep ? "asleep" : "awake"));
        }
    }
    const int lineH = uiHudLineH();
    // left column: HUD (5 lines) -> FRAME panel below it
    float yLeft = (float)g_winH - 6.f;
    if (g_showHud) yLeft -= (float)(5 * lineH + 16);
    const char* frLines[9] = { fr[0], fr[1], fr[2], fr[3], fr[4], fr[5],
                               fr[6], fr[7], fr[8] };
    debugPanel("FRAME", frLines, rt_pass_timing_enabled() ? 9 : 8, false, yLeft);
    // right column: below the corner minimap (176 px + padding)
    float yRight = (float)g_winH - (26.f + 176.f + 22.f);
    if (g_dbgWorld) {
        const char* wdLines[9] = { wd[0], wd[1], wd[2], wd[3], wd[4], wd[5],
                                   wd[6], wd[7], wd[8] };
        debugPanel("WORLD", wdLines, 9, true, yRight);
        yRight -= (float)(10 * lineH + 18.f);
    }
    if (g_dbgSim) {
        int n = 5;
        for (int i = 0; i < 4 && (int)entityCount() > i; ++i) ++n;
        const char* smLines[9] = { sm[0], sm[1], sm[2], sm[3], sm[4],
                                   sm[5], sm[6], sm[7], sm[8] };
        debugPanel("SIM", smLines, n, true, yRight);
    }
}

// F1 toast: a short centered line that fades out, so the hidden state is
// discoverable (the player pressed a key and the screen went quiet).
void drawUiToast() {
    const float a = clampf(g_uiToastT / 0.5f, 0.f, 1.f);   // fade the last 0.5 s
    const float scale = 1.3f;
    const float w = (float)uiHudTextW(g_uiToast, scale);
    const float x = ((float)g_winW - w) * 0.5f;
    const float y = (float)g_winH - 44.f;
    uiHudRect(x - 10.f, y - 6.f, w + 20.f, (float)uiHudLineH() * scale + 10.f,
              0.f, 0.f, 0.f, 0.6f * a);
    setCol(0.35f, 0.90f, 0.80f, a);
    drawText(x, y, scale, g_uiToast);
}

// ------------------------------------------------------------------ console
// The console command layer. The console engine (console.cpp) owns input,
// history, drawing and the built-ins; every game command is registered here
// once at startup, where the player, the world and the config live. All
// feedback goes through consoleLogf (0 normal, 1 error, 2 echo, 3 success).

// ASCII case-insensitive prefix test for argument completion.
bool ciPrefix(const char* s, const char* prefix) {
    while (*prefix) {
        unsigned char a = (unsigned char)*s++;
        unsigned char b = (unsigned char)*prefix++;
        if (a >= 'A' && a <= 'Z') a = (unsigned char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (unsigned char)(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

// on/off/1/0/toggle for the boolean commands; returns false on junk
bool parseOnOff(const char* s, int cur, int& out) {
    if (platCaseInsensitiveEqual(s, "on") ||
        platCaseInsensitiveEqual(s, "1") ||
        platCaseInsensitiveEqual(s, "true") ||
        platCaseInsensitiveEqual(s, "yes")) { out = 1; return true; }
    if (platCaseInsensitiveEqual(s, "off") ||
        platCaseInsensitiveEqual(s, "0") ||
        platCaseInsensitiveEqual(s, "false") ||
        platCaseInsensitiveEqual(s, "no")) { out = 0; return true; }
    if (platCaseInsensitiveEqual(s, "toggle") ||
        platCaseInsensitiveEqual(s, "t")) { out = cur ? 0 : 1; return true; }
    return false;
}

// ---- completers (Tab over arguments) -------------------------------------
int completeMat(const char* word, const char** out, int maxOut) {
    const size_t n = strlen(word);
    int k = 0;
    for (int i = 0; i < materialCount() && k < maxOut; ++i)
        if (!strncmp(materialAt(i)->name, word, n)) out[k++] = materialAt(i)->name;
    return k;
}
int completeOnOff(const char* word, const char** out, int maxOut) {
    const char* opts[] = { "on", "off", "toggle" };
    int k = 0;
    for (const char* o : opts)
        if (ciPrefix(o, word) && k < maxOut) out[k++] = o;
    return k;
}
int completeWeather(const char* word, const char** out, int maxOut) {
    int k = 0;
    for (int i = 0; i < W_COUNT && k < maxOut; ++i)
        if (ciPrefix(weatherName(i), word)) out[k++] = weatherName(i);
    if (ciPrefix("auto", word) && k < maxOut) out[k++] = "auto";
    if (ciPrefix("list", word) && k < maxOut) out[k++] = "list";
    if (ciPrefix("set", word) && k < maxOut) out[k++] = "set";
    return k;
}
int completeTime(const char* word, const char** out, int maxOut) {
    const char* opts[] = { "set", "speed", "dawn", "morning", "noon", "dusk",
                           "evening", "night", "midnight" };
    int k = 0;
    for (const char* o : opts)
        if (!strncmp(o, word, strlen(word)) && k < maxOut) out[k++] = o;
    return k;
}
int completeTool(const char* word, const char** out, int maxOut) {
    const char* opts[] = { "single", "brush", "define", "next" };
    int k = 0;
    for (const char* o : opts)
        if (!strncmp(o, word, strlen(word)) && k < maxOut) out[k++] = o;
    return k;
}
int completeDefine(const char* word, const char** out, int maxOut) {
    const char* opts[] = { "cursor", "hand" };
    int k = 0;
    for (const char* o : opts)
        if (!strncmp(o, word, strlen(word)) && k < maxOut) out[k++] = o;
    return k;
}
int completeSize(const char* word, const char** out, int maxOut) {
    const char* opts[] = { "small", "medium", "large" };
    int k = 0;
    for (const char* o : opts)
        if (!strncmp(o, word, strlen(word)) && k < maxOut) out[k++] = o;
    return k;
}
int completeBrush(const char* word, const char** out, int maxOut) {
    const char* opts[] = { "free", "shape" };
    int k = 0;
    for (const char* o : opts)
        if (!strncmp(o, word, strlen(word)) && k < maxOut) out[k++] = o;
    return k;
}
int completeSelSub(const char* word, const char** out, int maxOut) {
    const char* opts[] = { "info", "translate", "rotate", "mirror", "scale",
                           "stamp", "fill", "clear" };
    int k = 0;
    for (const char* o : opts)
        if (!strncmp(o, word, strlen(word)) && k < maxOut) out[k++] = o;
    return k;
}
int completeBackends(const char* word, const char** out, int maxOut) {
    const char* opts[] = { "dda", "optix", "rt3" };
    int k = 0;
    for (const char* o : opts)
        if (!strncmp(o, word, strlen(word)) && k < maxOut) out[k++] = o;
    return k;
}

// ---- player ----------------------------------------------------------------
void cmdPos(int, char**) {
    int64_t bx, by, bz;
    gameAbsBlock(bx, by, bz);
    consoleLogf(0, "position %lld %lld %lld   chunk %lld %lld %lld   set %lld %lld %lld",
                (long long)bx, (long long)by, (long long)bz,
                (long long)floorDivM(bx, CHUNK), (long long)floorDivM(by, CHUNK),
                (long long)floorDivM(bz, CHUNK),
                (long long)floorDivM(floorDivM(bx, CHUNK), SET_CHUNKS),
                (long long)floorDivM(floorDivM(by, CHUNK), SET_CHUNKS),
                (long long)floorDivM(floorDivM(bz, CHUNK), SET_CHUNKS));
}

void cmdMv(int argc, char** argv) {
    // mv self X Y Z  |  mv X Y Z  (self is the only target for now)
    char** a = argv + 1;
    int n = argc - 1;
    if (n >= 1 && (!strcmp(a[0], "self") || !strcmp(a[0], "player"))) {
        ++a; --n;
    }
    if (n != 3) {
        consoleLog("usage: mv self <x> <y> <z>   (~ = relative, e.g. ~ ~10 ~)", 1);
        return;
    }
    int64_t cbx, cby, cbz;
    gameAbsBlock(cbx, cby, cbz);
    int64_t bx, by, bz;
    double fx, fy, fz;
    if (!consoleParseCoord(a[0], cbx, bx, fx) ||
        !consoleParseCoord(a[1], cby, by, fy) ||
        !consoleParseCoord(a[2], cbz, bz, fz)) {
        consoleLog("mv: bad coordinate (expected 128, -3.5, ~, ~10, ~-4.5)", 1);
        return;
    }
    if (gameTeleportAbs(bx, by, bz, fx, fy, fz)) {
        auto blk = [](char* o, size_t n, int64_t b, double f) {
            if (f > 1e-9) snprintf(o, n, "%lld%+.2f", (long long)b, f);
            else          snprintf(o, n, "%lld", (long long)b);
        };
        char xs[40], ys[40], zs[40];
        blk(xs, sizeof(xs), bx, fx);
        blk(ys, sizeof(ys), by, fy);
        blk(zs, sizeof(zs), bz, fz);
        consoleLogf(3, "moved to %s %s %s", xs, ys, zs);
    }
}

void cmdFly(int argc, char** argv) {
    if (argc >= 2) {
        int v;
        if (!parseOnOff(argv[1], g_player.fly ? 1 : 0, v)) {
            consoleLog("usage: fly [on|off|toggle]", 1);
            return;
        }
        g_player.fly = v != 0;
    } else {
        g_player.fly = !g_player.fly;
    }
    g_player.vel = f3(0, 0, 0);
    consoleLogf(3, "fly %s", g_player.fly ? "ON" : "OFF");
}

void cmdLook(int argc, char** argv) {
    if (argc != 3) {
        consoleLogf(0, "yaw %.1f  pitch %.1f   (usage: look <yaw> <pitch> degrees; 0 = north, 90 = east)",
                    g_player.yaw * 180.f / 3.14159265f,
                    g_player.pitch * 180.f / 3.14159265f);
        return;
    }
    float yaw = (float)atof(argv[1]) * (3.14159265f / 180.f);
    float pitch = (float)atof(argv[2]) * (3.14159265f / 180.f);
    g_player.yaw = yaw;
    g_player.pitch = clampf(pitch, -1.55f, 1.55f);
    consoleLogf(3, "looking yaw %.1f  pitch %.1f", yaw * 180.f / 3.14159265f,
                g_player.pitch * 180.f / 3.14159265f);
}

// ---- items / tools ----------------------------------------------------------
void cmdGive(int argc, char** argv) {
    if (argc < 2) {
        consoleLog("usage: give <material> [slot 1-9] [block|sphere]", 1);
        return;
    }
    uint8_t mat;
    if (!strcmp(argv[1], "empty") || !strcmp(argv[1], "air")) {
        mat = MAT_EMPTY;
    } else {
        mat = matIdByName(argv[1]);
        if (mat == 0) {
            consoleLogf(1, "give: unknown material '%s' (Tab completes)", argv[1]);
            return;
        }
    }
    int slot = uiSelectedSlot();
    if (argc >= 3) {
        int s = atoi(argv[2]);
        if (s < 1 || s > 9) { consoleLog("give: slot is 1..9", 1); return; }
        slot = s - 1;
    }
    int shape = SHAPE_BLOCK;
    if (argc >= 4) {
        if (!strcmp(argv[3], "sphere")) shape = SHAPE_SPHERE;
        else if (strcmp(argv[3], "block")) {
            consoleLog("give: shape is block|sphere", 1);
            return;
        }
    }
    Item slots[9];
    uiGetSlots(slots);
    slots[slot] = Item{ mat, shape };
    uiSetSlots(slots);
    uiSelectSlot(slot);
    consoleLogf(3, "slot %d: %s", slot + 1,
                mat == MAT_EMPTY ? "EMPTY" : matDefName(mat));
}

void cmdSlot(int argc, char** argv) {
    if (argc != 2) { consoleLogf(0, "selected slot %d", uiSelectedSlot() + 1); return; }
    int s = atoi(argv[1]);
    if (s < 1 || s > 9) { consoleLog("usage: slot <1..9>", 1); return; }
    uiSelectSlot(s - 1);
    consoleLogf(3, "slot %d: %s", s, uiSelectedLabel());
}

void cmdClearSlotCmd(int, char**) {
    uiClearSlot();
    consoleLogf(3, "slot %d cleared", uiSelectedSlot() + 1);
}

void cmdTool(int argc, char** argv) {
    if (argc >= 2) {
        if (!strcmp(argv[1], "single"))        g_tool = TOOL_SINGLE;
        else if (!strcmp(argv[1], "brush"))    g_tool = TOOL_BRUSH;
        else if (!strcmp(argv[1], "define"))   g_tool = TOOL_DEFINE;
        else if (!strcmp(argv[1], "next"))     g_tool = (g_tool + 1) % TOOL_COUNT;
        else { consoleLog("usage: tool [single|brush|define|next]", 1); return; }
    } else {
        g_tool = (g_tool + 1) % TOOL_COUNT;
    }
    consoleLogf(3, "tool %s", toolName(g_tool));
}

void cmdBrush(int argc, char** argv) {
    if (argc >= 2) {
        if (!strcmp(argv[1], "free") || !strcmp(argv[1], "blob"))
            g_brushKind = BRUSH_FREE;
        else if (!strcmp(argv[1], "shape") || !strcmp(argv[1], "sphere"))
            g_brushKind = BRUSH_SHAPE;
        else { consoleLog("usage: brush [free|shape]", 1); return; }
    } else {
        g_brushKind = 1 - g_brushKind;
    }
    consoleLogf(3, "brush %s (size %d)", brushKindName(g_brushKind), g_brushSize);
}

void cmdBrushSize(int argc, char** argv) {
    if (argc >= 2) {
        int s = atoi(argv[1]);
        if (s < 1 || s > 8) { consoleLog("brushsize is 1..8", 1); return; }
        g_brushSize = s;
    }
    consoleLogf(3, "brush size %d", g_brushSize);
}

void cmdDefine(int argc, char** argv) {
    if (argc >= 2) {
        if (!strcmp(argv[1], "cursor"))      g_defineKind = DEFINE_CURSOR;
        else if (!strcmp(argv[1], "hand"))   g_defineKind = DEFINE_HAND;
        else { consoleLog("usage: define [cursor|hand]", 1); return; }
    } else {
        g_defineKind = 1 - g_defineKind;
    }
    consoleLogf(3, "define tool: %s", defineKindName(g_defineKind));
}

void cmdSize(int argc, char** argv) {
    if (argc >= 2) {
        if (!strcmp(argv[1], "small") || !strcmp(argv[1], "0"))
            g_blockSize = BSIZE_SMALL;
        else if (!strcmp(argv[1], "medium") || !strcmp(argv[1], "1"))
            g_blockSize = BSIZE_MEDIUM;
        else if (!strcmp(argv[1], "large") || !strcmp(argv[1], "2"))
            g_blockSize = BSIZE_LARGE;
        else { consoleLog("usage: size [small|medium|large]", 1); return; }
    }
    consoleLogf(3, "placement size %s", blockSizeName(g_blockSize));
}

void cmdRadius(int argc, char** argv) {
    if (argc >= 2) {
        float r = (float)atof(argv[1]);
        if (r < 0.125f || r > 2.0f) {
            consoleLog("radius is 0.125..2.0 (what Shift+wheel sets)", 1);
            return;
        }
        g_sphereRadius = r;
    }
    consoleLogf(3, "sphere radius %.3f", g_sphereRadius);
}

// ---- world editing ----------------------------------------------------------
// parse a material token (name, or "empty"/"air" to clear); false when unknown
bool parseMaterial(const char* tok, uint8_t& out) {
    if (!strcmp(tok, "empty") || !strcmp(tok, "air")) { out = MAT_EMPTY; return true; }
    out = matIdByName(tok);
    return out != 0;
}

bool cmdMatArg(int argc, char** argv, int idx, uint8_t& out, const char* cmd) {
    if (argc <= idx || !parseMaterial(argv[idx], out)) {
        consoleLogf(1, "%s: expected a material name (Tab completes)", cmd);
        return false;
    }
    return true;
}

void cmdSet(int argc, char** argv) {
    if (argc != 5) {
        consoleLog("usage: set <x> <y> <z> <material>   (absolute block coords)", 1);
        return;
    }
    int64_t cbx, cby, cbz, x, y, z;
    double fx, fy, fz;
    gameAbsBlock(cbx, cby, cbz);
    if (!consoleParseCoord(argv[1], cbx, x, fx) ||
        !consoleParseCoord(argv[2], cby, y, fy) ||
        !consoleParseCoord(argv[3], cbz, z, fz)) {
        consoleLog("set: bad coordinate", 1);
        return;
    }
    uint8_t mat;
    if (!cmdMatArg(argc, argv, 4, mat, "set")) return;
    if (y < GEN_MIN_Y || y >= GEN_MAX_Y) {
        consoleLogf(1, "set: y %lld is outside the generated range [%d, %d]",
                    (long long)y, GEN_MIN_Y, GEN_MAX_Y);
        return;
    }
    if (!g_world.setLargeAbs(x, y, z, mat)) {
        consoleLog("set: the cell holds sub-voxels; clear them first or use setsmall", 1);
        return;
    }
    save_journal_large(x, y, z, mat);
    worldEdited();
    consoleLogf(3, "set %lld %lld %lld -> %s", (long long)x, (long long)y,
                (long long)z, mat == MAT_EMPTY ? "EMPTY" : matDefName(mat));
}

void cmdSetSmall(int argc, char** argv) {
    if (argc != 5) {
        consoleLog("usage: setsmall <sx> <sy> <sz> <material>   (absolute SMALL coords, 8 per block)", 1);
        return;
    }
    int64_t cbx, cby, cbz, x, y, z;
    double fx, fy, fz;
    gameAbsBlock(cbx, cby, cbz);
    if (!consoleParseCoord(argv[1], cbx * SUB_SCALE, x, fx) ||
        !consoleParseCoord(argv[2], cby * SUB_SCALE, y, fy) ||
        !consoleParseCoord(argv[3], cbz * SUB_SCALE, z, fz)) {
        consoleLog("setsmall: bad coordinate", 1);
        return;
    }
    uint8_t mat;
    if (!cmdMatArg(argc, argv, 4, mat, "setsmall")) return;
    if (y < GEN_MIN_Y * SUB_SCALE || y >= GEN_MAX_Y * SUB_SCALE) {
        consoleLog("setsmall: y is outside the generated range", 1);
        return;
    }
    if (!g_world.setSmallAbs(x, y, z, mat)) {
        consoleLog("setsmall: refused (the target cell is subdivided)", 1);
        return;
    }
    save_journal_small(x, y, z, mat);
    worldEdited();
    consoleLogf(3, "setsmall %lld %lld %lld -> %s", (long long)x, (long long)y,
                (long long)z, mat == MAT_EMPTY ? "EMPTY" : matDefName(mat));
}

void cmdFill(int argc, char** argv) {
    if (argc != 8) {
        consoleLog("usage: fill <x1 y1 z1> <x2 y2 z2> <material>", 1);
        return;
    }
    int64_t cbx, cby, cbz;
    gameAbsBlock(cbx, cby, cbz);
    int64_t c[3][2];
    double f;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 2; ++j)
            if (!consoleParseCoord(argv[1 + i * 2 + j],
                                   i == 0 ? cbx : i == 1 ? cby : cbz,
                                   c[i][j], f)) {
                consoleLog("fill: bad coordinate", 1);
                return;
            }
    uint8_t mat;
    if (!cmdMatArg(argc, argv, 7, mat, "fill")) return;
    int64_t x0 = std::min(c[0][0], c[0][1]), x1 = std::max(c[0][0], c[0][1]);
    int64_t y0 = std::min(c[1][0], c[1][1]), y1 = std::max(c[1][0], c[1][1]);
    int64_t z0 = std::min(c[2][0], c[2][1]), z1 = std::max(c[2][0], c[2][1]);
    y0 = std::max(y0, (int64_t)GEN_MIN_Y);
    y1 = std::min(y1, (int64_t)GEN_MAX_Y - 1);
    int64_t dx = x1 - x0 + 1, dy = y1 - y0 + 1, dz = z1 - z0 + 1;
    if (dx * dy * dz > 32768) {
        consoleLogf(1, "fill: %lld blocks is over the 32768 cap (32^3)",
                    (long long)(dx * dy * dz));
        return;
    }
    int64_t written = 0;
    for (int64_t z = z0; z <= z1; ++z)
        for (int64_t y = y0; y <= y1; ++y)
            for (int64_t x = x0; x <= x1; ++x)
                if (g_world.setLargeAbs(x, y, z, mat)) {
                    save_journal_large(x, y, z, mat);
                    ++written;
                }
    worldEdited();
    consoleLogf(3, "filled %lld blocks (%lld %lld %lld)..(%lld %lld %lld) -> %s",
                (long long)written, (long long)x0, (long long)y0, (long long)z0,
                (long long)x1, (long long)y1, (long long)z1,
                mat == MAT_EMPTY ? "EMPTY" : matDefName(mat));
}

void cmdSpherePlace(int argc, char** argv) {
    if (argc < 5 || argc > 6) {
        consoleLog("usage: sphere <x> <y> <z> <radius> [material]", 1);
        return;
    }
    int64_t cbx, cby, cbz, x, y, z;
    double fx, fy, fz;
    gameAbsBlock(cbx, cby, cbz);
    if (!consoleParseCoord(argv[1], cbx, x, fx) ||
        !consoleParseCoord(argv[2], cby, y, fy) ||
        !consoleParseCoord(argv[3], cbz, z, fz)) {
        consoleLog("sphere: bad coordinate", 1);
        return;
    }
    float r = (float)atof(argv[4]);
    if (r < 0.05f || r > 16.f) { consoleLog("sphere: radius is 0.05..16", 1); return; }
    uint8_t mat = MAT_QUARTZ;
    if (argc == 6 && !cmdMatArg(argc, argv, 5, mat, "sphere")) return;
    SphereD s{ (double)x + fx, (double)y + fy, (double)z + fz, r, mat };
    if (!g_world.addSphereAbs(s.x, s.y, s.z, s.r, s.mat)) {
        consoleLog("sphere: rejected by the world", 1);
        return;
    }
    save_journal_sphere_add(s);
    worldEdited();
    consoleLogf(3, "sphere at %.2f %.2f %.2f  r %.3f  %s",
                s.x, s.y, s.z, s.r, matDefName((uint8_t)s.mat));
}

void cmdSpheres(int argc, char** argv) {
    int limit = argc >= 2 ? atoi(argv[1]) : 16;
    if (limit <= 0 || limit > 64) limit = 16;
    consoleLogf(0, "%d spheres (nearest first, use `delsphere <i>` to remove)",
                (int)g_world.spheres.size());
    // nearest to the player first: sort indices by distance
    int64_t pbx, pby, pbz;
    gameAbsBlock(pbx, pby, pbz);
    std::vector<int> order(g_world.spheres.size());
    for (int i = 0; i < (int)order.size(); ++i) order[(size_t)i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const SphereD& sa = g_world.spheres[(size_t)a];
        const SphereD& sb = g_world.spheres[(size_t)b];
        double da = (sa.x - (double)pbx) * (sa.x - (double)pbx) +
                    (sa.y - (double)pby) * (sa.y - (double)pby) +
                    (sa.z - (double)pbz) * (sa.z - (double)pbz);
        double db = (sb.x - (double)pbx) * (sb.x - (double)pbx) +
                    (sb.y - (double)pby) * (sb.y - (double)pby) +
                    (sb.z - (double)pbz) * (sb.z - (double)pbz);
        return da < db;
    });
    for (int k = 0; k < (int)order.size() && k < limit; ++k) {
        const SphereD& s = g_world.spheres[(size_t)order[(size_t)k]];
        consoleLogf(0, "  [%d] %.1f %.1f %.1f  r %.2f  %s", order[(size_t)k],
                    s.x, s.y, s.z, s.r, matDefName((uint8_t)s.mat));
    }
}

void cmdDelSphere(int argc, char** argv) {
    if (argc != 2) { consoleLog("usage: delsphere <index (see spheres)>", 1); return; }
    int i = atoi(argv[1]);
    if (i < 0 || i >= (int)g_world.spheres.size()) {
        consoleLogf(1, "delsphere: no sphere %d (0..%d)", i,
                    (int)g_world.spheres.size() - 1);
        return;
    }
    SphereD s = g_world.spheres[(size_t)i];
    g_world.removeSphere(i);
    save_journal_sphere_remove(s);
    worldEdited();
    consoleLogf(3, "removed sphere %d (%.1f %.1f %.1f r %.2f)", i, s.x, s.y, s.z, s.r);
}

void cmdWater(int argc, char** argv) {
    if (argc != 4) { consoleLog("usage: water <x> <y> <z>   (adds a fluid source)", 1); return; }
    int64_t cbx, cby, cbz, x, y, z;
    double fx, fy, fz;
    gameAbsBlock(cbx, cby, cbz);
    if (!consoleParseCoord(argv[1], cbx, x, fx) ||
        !consoleParseCoord(argv[2], cby, y, fy) ||
        !consoleParseCoord(argv[3], cbz, z, fz)) {
        consoleLog("water: bad coordinate", 1);
        return;
    }
    if (!g_world.setLargeAbs(x, y, z, MAT_WATER)) {
        consoleLog("water: refused (cell not free?)", 1);
        return;
    }
    save_journal_large(x, y, z, MAT_WATER);
    g_world.addWaterSourceAbs(x, y, z);
    save_journal_water_source(x, y, z, true);
    g_fluid.invalidateSources();
    worldEdited();
    consoleLogf(3, "water block + source at %lld %lld %lld", (long long)x,
                (long long)y, (long long)z);
}

void cmdSand(int argc, char** argv) {
    if (argc != 4) { consoleLog("usage: sand <x> <y> <z>   (adds a sand source)", 1); return; }
    int64_t cbx, cby, cbz, x, y, z;
    double fx, fy, fz;
    gameAbsBlock(cbx, cby, cbz);
    if (!consoleParseCoord(argv[1], cbx, x, fx) ||
        !consoleParseCoord(argv[2], cby, y, fy) ||
        !consoleParseCoord(argv[3], cbz, z, fz)) {
        consoleLog("sand: bad coordinate", 1);
        return;
    }
    if (!g_world.setLargeAbs(x, y, z, MAT_SAND)) {
        consoleLog("sand: refused (cell not free?)", 1);
        return;
    }
    save_journal_large(x, y, z, MAT_SAND);
    g_world.addWaterSourceAbs(x, y, z);
    save_journal_water_source(x, y, z, true);
    g_fluid.invalidateSources();
    worldEdited();
    consoleLogf(3, "sand block + source at %lld %lld %lld", (long long)x,
                (long long)y, (long long)z);
}

void cmdDewater(int argc, char** argv) {
    if (argc != 4) { consoleLog("usage: dewater <x> <y> <z>", 1); return; }
    int64_t cbx, cby, cbz, x, y, z;
    double fx, fy, fz;
    gameAbsBlock(cbx, cby, cbz);
    if (!consoleParseCoord(argv[1], cbx, x, fx) ||
        !consoleParseCoord(argv[2], cby, y, fy) ||
        !consoleParseCoord(argv[3], cbz, z, fz)) {
        consoleLog("dewater: bad coordinate", 1);
        return;
    }
    g_world.removeWaterSourceAbs(x, y, z);
    save_journal_water_source(x, y, z, false);
    worldEdited();
    consoleLogf(3, "water source removed at %lld %lld %lld", (long long)x,
                (long long)y, (long long)z);
}

// ---- selection (the define tool's box) --------------------------------------
void cmdSel(int argc, char** argv) {
    if (argc < 2 || !strcmp(argv[1], "info")) {
        if (!g_sel.active) { consoleLog("no selection (drag one with the define-cursor tool)", 0); return; }
        int64_t ox = g_world.originBlockX(), oy = g_world.originBlockY(),
                oz = g_world.originBlockZ();
        consoleLogf(0, "selection %d..%d %d..%d %d..%d  (window-local; %dx%dx%d blocks)",
                    g_sel.x0, g_sel.x1, g_sel.y0, g_sel.y1, g_sel.z0, g_sel.z1,
                    g_sel.sx(), g_sel.sy(), g_sel.sz());
        consoleLogf(0, "absolute %lld..%lld %lld..%lld %lld..%lld",
                    (long long)(ox + g_sel.x0), (long long)(ox + g_sel.x1),
                    (long long)(oy + g_sel.y0), (long long)(oy + g_sel.y1),
                    (long long)(oz + g_sel.z0), (long long)(oz + g_sel.z1));
        return;
    }
    const char* sub = argv[1];
    if (!strcmp(sub, "clear")) {
        g_sel.active = false;
        consoleLog("selection cleared", 3);
        return;
    }
    if (!g_sel.active) { consoleLog("sel: no active selection", 1); return; }
    if (!strcmp(sub, "translate") || !strcmp(sub, "stamp")) {
        if (argc != 5) {
            consoleLogf(1, "usage: sel %s <dx> <dy> <dz>   (window-local blocks)", sub);
            return;
        }
        int dx = atoi(argv[2]), dy = atoi(argv[3]), dz = atoi(argv[4]);
        bool ok = selectionTransform(g_world,
                                     !strcmp(sub, "translate") ? SEL_TRANSLATE : SEL_STAMP,
                                     dx, dy, dz);
        consoleLogf(ok ? 3 : 1, "%s %s by %d %d %d", sub, ok ? "done" : "FAILED",
                    dx, dy, dz);
        if (ok) worldEdited();
        return;
    }
    if (!strcmp(sub, "rotate")) {
        int axis = argc >= 3 ? (argv[2][0] == 'x' ? 0 : argv[2][0] == 'y' ? 1 : 2) : 1;
        int turns = argc >= 4 ? atoi(argv[3]) : 1;
        bool ok = selectionTransform(g_world, SEL_ROTATE, axis, turns);
        consoleLogf(ok ? 3 : 1, "rotate %s around %c by %d quarter-turn(s)",
                    ok ? "done" : "FAILED", "xyz"[axis], turns);
        if (ok) worldEdited();
        return;
    }
    if (!strcmp(sub, "mirror")) {
        if (argc != 3) { consoleLog("usage: sel mirror <x|y|z>", 1); return; }
        int axis = argv[2][0] == 'x' ? 0 : argv[2][0] == 'y' ? 1 : 2;
        bool ok = selectionTransform(g_world, SEL_MIRROR, axis);
        consoleLogf(ok ? 3 : 1, "mirror %s across %c", ok ? "done" : "FAILED",
                    "xyz"[axis]);
        if (ok) worldEdited();
        return;
    }
    if (!strcmp(sub, "scale")) {
        bool ok = selectionTransform(g_world, SEL_SCALE, 0, 0, 0, 2);
        consoleLogf(ok ? 3 : 1, "scale %s (x2)", ok ? "done" : "FAILED");
        if (ok) worldEdited();
        return;
    }
    if (!strcmp(sub, "fill")) {
        uint8_t mat;
        if (!cmdMatArg(argc, argv, 2, mat, "sel fill")) return;
        bool ok = selectionTransform(g_world, SEL_FILL, 0, 0, 0, mat);
        consoleLogf(ok ? 3 : 1, "fill %s -> %s", ok ? "done" : "FAILED",
                    mat == MAT_EMPTY ? "EMPTY" : matDefName(mat));
        if (ok) worldEdited();
        return;
    }
    consoleLog("usage: sel [info|translate|rotate|mirror|scale|stamp|fill|clear]", 1);
}

// ---- time & weather ---------------------------------------------------------
double dayClockMinutes(double t) { return t / 600.0 * 24.0 * 60.0; }

void cmdTime(int argc, char** argv) {
    if (argc == 1) {
        int mins = (int)dayClockMinutes(g_dayTime) % (24 * 60);
        consoleLogf(0, "day %02d:%02d   clock %.1f/600 s   speed %.2fx",
                    mins / 60, mins % 60, g_dayTime, g_cfg.timeSpeed);
        return;
    }
    if (!strcmp(argv[1], "speed")) {
        if (argc != 3) { consoleLog("usage: time speed <0..64>   (0 freezes the sun)", 1); return; }
        float sp = (float)atof(argv[2]);
        if (sp < 0.f || sp > 64.f) { consoleLog("time speed is 0..64", 1); return; }
        g_cfg.timeSpeed = sp;
        config_save();
        consoleLogf(3, "time speed %.2fx%s", sp, sp < 0.01f ? "  (time frozen)" : "");
        return;
    }
    if (!strcmp(argv[1], "set")) {
        if (argc != 3) { consoleLog("usage: time set <0..600 | hh:mm | day|noon|night>", 1); return; }
        double t = -1.0;
        if (!strcmp(argv[2], "dawn") || !strcmp(argv[2], "morning")) t = 30.0;
        else if (!strcmp(argv[2], "noon") || !strcmp(argv[2], "day")) t = 150.0;
        else if (!strcmp(argv[2], "dusk") || !strcmp(argv[2], "evening")) t = 290.0;
        else if (!strcmp(argv[2], "night")) t = 420.0;
        else if (!strcmp(argv[2], "midnight")) t = 450.0;
        int hh, mm;
        if (t < 0 && sscanf(argv[2], "%d:%d", &hh, &mm) == 2)
            t = (double)((hh * 60 + mm) % (24 * 60)) / 1440.0 * 600.0;
        if (t < 0) {
            char* end = nullptr;
            double v = strtod(argv[2], &end);
            if (end && !*end && v >= 0.f && v < 600.f) t = v;
        }
        if (t < 0) { consoleLog("time set: expected 0..600, hh:mm or day/noon/night", 1); return; }
        // Keep the absolute day count: the lunar cycle and star rotation are
        // functions of the continuous clock, only the time-of-day phase is
        // set. Resetting the clock to 0..600 made the moon jump every command.
        const double day = floor(g_dayTime / 600.0);
        g_dayTime = day * 600.0 + t;
        consoleLogf(3, "time set to %02d:%02d",
                    ((int)dayClockMinutes(g_dayTime) / 60) % 24,
                    (int)dayClockMinutes(g_dayTime) % 60);
        return;
    }
    consoleLog("usage: time [set <0..600|hh:mm|name>] [speed <x>]", 1);
}

void cmdWeather(int argc, char** argv) {
    if (argc == 1) {
        consoleLogf(0, "weather %s -> %s (%d%% blended)  clouds %.2fx towers %.2f  fog %.4f  overcast %.2f  wind %.2fx",
                    g_weather.name(), g_weather.name(g_weather.next),
                    (int)(g_weather.blend * 100.f), g_weather.cloudMul,
                    g_weather.cloudTowers, g_weather.fog, g_weather.overcast,
                    g_weather.windMul);
        return;
    }
    // Both `weather clear` and `weather set clear` are accepted; the latter
    // mirrors `time set` and is a common spelling.
    const char* arg = argv[1];
    if (platCaseInsensitiveEqual(arg, "set")) {
        if (argc != 3) {
            consoleLog("usage: weather [<name>|<id>|auto|list]   |   weather set <name|id>", 1);
            return;
        }
        arg = argv[2];
    } else if (argc != 2) {
        consoleLog("usage: weather [<name>|<id>|auto|list]   |   weather set <name|id>", 1);
        return;
    }
    if (platCaseInsensitiveEqual(arg, "list")) {
        for (int i = 0; i < W_COUNT; ++i)
            consoleLogf(0, "  %d %s%s", i, weatherName(i),
                        i == g_weather.cur ? "  (current)" : "");
        return;
    }
    if (platCaseInsensitiveEqual(arg, "auto")) {
        g_weather.hold = 0.5f;   // release the pin; the machine re-rolls soon
        consoleLog("weather released (the biome picks again)", 3);
        return;
    }
    // Resolve a weather by name (case-insensitive) or by the id printed by
    // `weather list`.  Accepting either keeps the listed ids meaningful.
    int picked = -1;
    char* end = nullptr;
    const long id = strtol(arg, &end, 10);
    if (end && end != arg && *end == '\0') {
        if (id >= 0 && id < W_COUNT) picked = (int)id;
    } else {
        for (int i = 0; i < W_COUNT; ++i)
            if (platCaseInsensitiveEqual(arg, weatherName(i))) {
                picked = i;
                break;
            }
    }
    if (picked >= 0) {
        g_weather.cur = picked;
        g_weather.next = picked;
        g_weather.blend = 1.f;
        g_weather.hold = 1e9f;    // pinned until `weather auto`
        consoleLogf(3, "weather pinned: %s", weatherName(picked));
        return;
    }
    consoleLogf(1, "weather: no such kind '%s' (try: weather list)", arg);
}

// ---- Revelation atmospheric / volumetric entities ---------------------------
void atmoEntityDefaults(VolEntityD& e, int kind) {
    e = VolEntityD{};
    e.kind = (uint8_t)kind;
    switch (kind) {
        case VOLK_CLOUD:
            e.radius = 40.f; e.height = 40.f; e.density = 1.f;
            e.coverage = 0.6f; e.intensity = 1.f;
            e.colorR = e.colorG = e.colorB = 1.f;
            e.dirX = 0.f; e.dirY = 1.f; e.dirZ = 0.f;
            e.noiseScale = 1.f; e.anisotropy = 0.65f;
            e.subtype = VC_CUMULUS;
            break;
        case VOLK_FOG:
            e.radius = 32.f; e.height = 24.f; e.density = 1.f;
            e.coverage = 0.5f; e.intensity = 1.f;
            e.colorR = 0.85f; e.colorG = 0.9f; e.colorB = 1.f;
            e.dirX = 0.f; e.dirY = 1.f; e.dirZ = 0.f;
            e.noiseScale = 1.f; e.anisotropy = 0.65f;
            break;
        case VOLK_LIGHT:
            e.radius = 8.f; e.height = 64.f; e.density = 1.f;
            e.coverage = 0.5f; e.intensity = 1.f;
            e.colorR = 1.f; e.colorG = 0.92f; e.colorB = 0.75f;
            e.dirX = 0.25f; e.dirY = 0.9f; e.dirZ = 0.2f;
            e.noiseScale = 1.f; e.anisotropy = 0.7f;
            break;
        default: // atmosphere
            e.radius = 48.f; e.height = 48.f; e.density = 1.f;
            e.coverage = 0.5f; e.intensity = 1.f;
            e.colorR = e.colorG = e.colorB = 1.f;
            e.dirX = 0.f; e.dirY = 1.f; e.dirZ = 0.f;
            e.noiseScale = 1.f; e.anisotropy = 0.65f;
            break;
    }
}

bool parseFloat3(const char* s, float& a, float& b, float& c) {
    return sscanf(s, "%f,%f,%f", &a, &b, &c) == 3;
}

void cmdAtmo(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && !strcmp(argv[1], "list"))) {
        consoleLogf(0, "atmo model %s   %d entities (max %d)",
                    atmoModelName(g_cfg.atmoModel),
                    (int)g_world.volEntities.size(), MAX_VOL_ENTITIES);
        size_t shown = 0;
        for (const VolEntityD& e : g_world.volEntities) {
            if (shown++ >= 24) { consoleLog("  ...", 0); break; }
            consoleLogf(0, "  [%u] %s%s at %.1f %.1f %.1f  r=%.1f h=%.1f d=%.2f cov=%.2f int=%.2f",
                        e.id, volEntityKindName(e.kind),
                        e.kind == VOLK_CLOUD ? volCloudTypeName(e.subtype) : "",
                        e.x, e.y, e.z, e.radius, e.height, e.density,
                        e.coverage, e.intensity);
        }
        return;
    }
    if (!strcmp(argv[1], "help")) {
        consoleLog("atmo list | model [classic|eclipse|revelation] | spawn <kind> <x> <y> <z> [key=value..] | remove <id> | clear", 0);
        consoleLog("kinds: cloud fog light atmosphere   keys: radius height density coverage intensity color=r,g,b dir=x,y,z noise anisotropy subtype=cumulus|cirrus|storm seed", 0);
        return;
    }
    if (!strcmp(argv[1], "model") || !strcmp(argv[1], "mode")) {
        if (argc >= 3) {
            const char* m = argv[2];
            int v = -1;
            if (!strcmp(m, "classic") || !strcmp(m, "0")) v = ATMO_CLASSIC;
            else if (!strcmp(m, "eclipse") || !strcmp(m, "1")) v = ATMO_ECLIPSE;
            else if (!strcmp(m, "revelation") || !strcmp(m, "rev") || !strcmp(m, "2")) v = ATMO_REVELATION;
            if (v < 0) {
                consoleLogf(1, "atmo model: expected classic|eclipse|revelation, got '%s'", m);
                return;
            }
            g_cfg.atmoModel = v;
            config_save();
            worldEdited(false);
        }
        consoleLogf(3, "atmo model %s", atmoModelName(g_cfg.atmoModel));
        return;
    }
    if (!strcmp(argv[1], "remove") || !strcmp(argv[1], "del") ||
        !strcmp(argv[1], "despawn")) {
        if (argc != 3) { consoleLog("usage: atmo remove <id>", 1); return; }
        uint32_t id = (uint32_t)strtoul(argv[2], nullptr, 0);
        if (!g_world.removeVolEntityId(id)) {
            consoleLogf(1, "atmo remove: no entity #%u", id);
            return;
        }
        save_journal_atmo_remove(id);
        worldEdited();
        consoleLogf(3, "removed atmo entity #%u", id);
        return;
    }
    if (!strcmp(argv[1], "clear")) {
        std::vector<VolEntityD> old = g_world.volEntities;
        for (const VolEntityD& e : old) save_journal_atmo_remove(e.id);
        g_world.clearVolEntities();
        worldEdited();
        consoleLogf(3, "cleared %d atmo entities", (int)old.size());
        return;
    }
    if (!strcmp(argv[1], "spawn") || !strcmp(argv[1], "add")) {
        if (argc < 6) {
            consoleLog("usage: atmo spawn <cloud|fog|light|atmosphere> <x> <y> <z> [radius=.. height=.. density=.. coverage=.. intensity=.. color=r,g,b dir=x,y,z noise=.. anisotropy=.. subtype=cumulus|cirrus|storm seed=..]", 1);
            return;
        }
        int kind = volEntityKindFromName(argv[2]);
        if (kind < 0) {
            consoleLogf(1, "atmo spawn: unknown kind '%s' (cloud|fog|light|atmosphere)", argv[2]);
            return;
        }
        int64_t cbx, cby, cbz;
        gameAbsBlock(cbx, cby, cbz);
        int64_t bx = 0, by = 0, bz = 0;
        double fx = 0, fy = 0, fz = 0;
        if (!consoleParseCoord(argv[3], cbx, bx, fx) ||
            !consoleParseCoord(argv[4], cby, by, fy) ||
            !consoleParseCoord(argv[5], cbz, bz, fz)) {
            consoleLog("atmo spawn: bad coordinates (absolute blocks, or ~ relative)", 1);
            return;
        }
        VolEntityD e;
        atmoEntityDefaults(e, kind);
        e.x = (double)bx + fx;
        e.y = (double)by + fy;
        e.z = (double)bz + fz;
        for (int i = 6; i < argc; ++i) {
            char tok[160];
            snprintf(tok, sizeof(tok), "%s", argv[i]);
            char* eq = strchr(tok, '=');
            if (!eq) {
                consoleLogf(1, "atmo spawn: expected key=value, got '%s'", argv[i]);
                return;
            }
            *eq = 0;
            const char* key = tok;
            const char* val = eq + 1;
            auto setf = [&](float& dst, float lo, float hi) {
                dst = clampf((float)atof(val), lo, hi);
            };
            if (!strcmp(key, "radius") || !strcmp(key, "r")) setf(e.radius, 0.5f, 512.f);
            else if (!strcmp(key, "height") || !strcmp(key, "h")) setf(e.height, 0.5f, 1024.f);
            else if (!strcmp(key, "density") || !strcmp(key, "d")) setf(e.density, 0.f, 20.f);
            else if (!strcmp(key, "coverage") || !strcmp(key, "cov")) setf(e.coverage, 0.f, 2.f);
            else if (!strcmp(key, "intensity") || !strcmp(key, "int")) setf(e.intensity, 0.f, 50.f);
            else if (!strcmp(key, "noise") || !strcmp(key, "noise_scale") || !strcmp(key, "noisescale"))
                setf(e.noiseScale, 0.02f, 20.f);
            else if (!strcmp(key, "anisotropy") || !strcmp(key, "phase"))
                setf(e.anisotropy, -1.f, 1.f);
            else if (!strcmp(key, "seed")) {
                long v = strtol(val, nullptr, 0);
                e.seed = (uint8_t)(v & 255);
            } else if (!strcmp(key, "color") || !strcmp(key, "colour") || !strcmp(key, "rgb")) {
                float r = e.colorR, g = e.colorG, b = e.colorB;
                if (!parseFloat3(val, r, g, b)) {
                    consoleLog("atmo spawn: color expects r,g,b", 1);
                    return;
                }
                e.colorR = clampf(r, 0.f, 10.f);
                e.colorG = clampf(g, 0.f, 10.f);
                e.colorB = clampf(b, 0.f, 10.f);
            } else if (!strcmp(key, "dir") || !strcmp(key, "direction")) {
                float dx = e.dirX, dy = e.dirY, dz = e.dirZ;
                if (!parseFloat3(val, dx, dy, dz)) {
                    consoleLog("atmo spawn: dir expects x,y,z", 1);
                    return;
                }
                e.dirX = dx; e.dirY = dy; e.dirZ = dz;
            } else if (!strcmp(key, "subtype") || !strcmp(key, "type")) {
                if (kind != VOLK_CLOUD) {
                    consoleLog("atmo spawn: subtype only applies to cloud", 1);
                    return;
                }
                int st = volCloudTypeFromName(val);
                if (st < 0) {
                    consoleLog("atmo spawn: subtype must be cumulus|cirrus|storm", 1);
                    return;
                }
                e.subtype = (uint8_t)st;
            } else {
                consoleLogf(1, "atmo spawn: unknown parameter '%s'", key);
                return;
            }
        }
        uint32_t id = g_world.addVolEntityAbs(e);
        if (id == 0) {
            consoleLog("atmo spawn: failed (limit reached or invalid entity)", 1);
            return;
        }
        for (const VolEntityD& got : g_world.volEntities)
            if (got.id == id) {
                save_journal_atmo_add(got);
                break;
            }
        worldEdited();
        consoleLogf(3, "spawned %s entity #%u at %.2f %.2f %.2f  r=%.1f h=%.1f d=%.2f cov=%.2f int=%.2f",
                    volEntityKindName(kind), id, e.x, e.y, e.z,
                    e.radius, e.height, e.density, e.coverage, e.intensity);
        return;
    }
    consoleLog("usage: atmo [list|model <name>|spawn <kind> <x> <y> <z> [key=value..]|remove <id>|clear]", 1);
}

// ---- table-driven config commands -------------------------------------------
// kind: 0 int, 1 float, 2 bool. Bare command prints the value; an argument
// sets it (clamped). The frame loop applies render options live and resets
// the accumulation on its own (it diffs the config every frame).
struct CfgNum {
    const char* name;
    const char* args;
    const char* help;
    int kind;
    void* ptr;
    float lo, hi;
};
const CfgNum CFGS[] = {
    { "samples", "<1..16>", "paths per pixel per frame", 0, &g_cfg.renderSamples, 1, 16 },
    { "bounces", "<1..16>", "max path bounce depth", 0, &g_cfg.renderBounces, 1, 16 },
    { "trace", "<blocks>", "GPU ray trace distance", 1, &g_cfg.traceDist, 16, 1024 },
    { "shadows", "[on|off]", "sun shadow rays", 2, &g_cfg.shadowsEnabled, 0, 1 },
    { "gi", "[on|off]", "indirect ambient light", 2, &g_cfg.giEnabled, 0, 1 },
    { "lowspec", "[on|off]", "low-spec route: no traced GI, hemisphere ambient + AO, bloom", 2, &g_cfg.lowSpec, 0, 1 },
    { "ao", "[on|off]", "contact occlusion sampling", 2, &g_cfg.aoEnabled, 0, 1 },
    { "denoise", "[on|off]", "ATrous edge-aware denoiser", 2, &g_cfg.renderDenoise, 0, 1 },
    { "denoisestrength", "<0.4..2>", "denoiser edge sigma scale", 1, &g_cfg.denoiseStrength, 0.4f, 2.f },
    { "denoiseradius", "<0..4>", "denoiser ATrous iterations", 0, &g_cfg.denoiseRadius, 0, 4 },
    { "clouddensity", "<0.2..1.6>", "cloud density multiplier", 1, &g_cfg.cloudDensity, 0.2f, 1.6f },
    { "wind", "<0..3>", "cloud wind speed multiplier", 1, &g_cfg.windSpeed, 0, 3 },
    { "brightness", "<0.1..4>", "tonemap exposure multiplier", 1, &g_cfg.brightness, 0.1f, 4.f },
    { "contrast", "<0.5..2>", "tonemap contrast (1 = neutral)", 1, &g_cfg.contrast, 0.5f, 2.f },
    { "fov", "<30..120>", "camera field of view (degrees)", 1, &g_cfg.fov, 30, 120 },
    { "accum", "<10..2000>", "max accumulated samples before the frame settles", 1, &g_cfg.maxAccumFrames, 10, 2000 },
    { "burst", "<0..4096>", "burst samples before the EMA (temporal FAST)", 0, &g_cfg.renderBurst, 0, 4096 },
    { "freeze", "[on|off]", "freeze the frame once converged", 2, &g_cfg.renderFreeze, 0, 1 },
    { "seed", "<n>", "RNG seed (0 = animated per frame)", 0, &g_cfg.rngSeed, 0, 4294967295.f },
    { "dist", "<8..128>", "render window radius, in chunks", 1, &g_cfg.renderDistChunks, 8, MAX_CHUNKS_XZ },
    { "lodstart", "<2..64>", "full-detail radius before the LOD steps", 1, &g_cfg.lodStartChunks, 2, 64 },
    { "lodfar", "<16..1024>", "outer coarse LOD radius", 1, &g_cfg.farDistChunks, 16, 1024 },
    { "pool", "<32768..524288>", "sub-grid pool slots", 1, &g_cfg.subdivPoolSlots, 32768, 524288 },
    { "adaptive", "[on|off]", "adaptive resolution controller", 2, &g_cfg.adaptiveRes, 0, 1 },
    { "lod", "[on|off]", "the whole far-LOD system", 2, &g_cfg.lodEnabled, 0, 1 },
    { "reprojection", "[on|off]", "temporal history reprojection", 2, &g_cfg.historyReprojection, 0, 1 },
    { "cloudcache", "[on|off]", "angular cloud cache", 2, &g_cfg.cloudCache, 0, 1 },
    { "vsync", "[on|off]", "wait for vblank on present", 2, &g_cfg.vsync, 0, 1 },
};
constexpr int CFG_COUNT = (int)(sizeof(CFGS) / sizeof(CFGS[0]));

void cfgNumCmd(int argc, char** argv) {
    const CfgNum* c = nullptr;
    for (int i = 0; i < CFG_COUNT; ++i)
        if (platCaseInsensitiveEqual(argv[0], CFGS[i].name)) { c = &CFGS[i]; break; }
    if (!c) return;
    auto fmt = [&](char* buf, size_t n) {
        if (c->kind == 2)
            snprintf(buf, n, "%s = %s", c->name, *(int*)c->ptr ? "ON" : "OFF");
        else if (c->kind == 0)
            snprintf(buf, n, "%s = %d", c->name, *(int*)c->ptr);
        else if (!strcmp(c->name, "pool"))
            snprintf(buf, n, "%s = %d", c->name, (int)*(float*)c->ptr);
        else
            snprintf(buf, n, "%s = %.3g", c->name, (double)*(float*)c->ptr);
    };
    if (argc == 1) {
        char buf[96];
        fmt(buf, sizeof(buf));
        consoleLog(buf, 0);
        return;
    }
    char buf[96];
    if (c->kind == 2) {
        int v;
        if (!parseOnOff(argv[1], *(int*)c->ptr, v)) {
            consoleLogf(1, "usage: %s [on|off|toggle]", c->name);
            return;
        }
        *(int*)c->ptr = v;
    } else if (c->kind == 0) {
        long v = atol(argv[1]);
        if (v < (long)c->lo) v = (long)c->lo;
        if (v > (long)c->hi) v = (long)c->hi;
        *(int*)c->ptr = (int)v;
    } else {
        float v = (float)atof(argv[1]);
        if (v < c->lo) v = c->lo;
        if (v > c->hi) v = c->hi;
        *(float*)c->ptr = v;
    }
    fmt(buf, sizeof(buf));
    consoleLog(buf, 3);
    config_save();
}

// ---- enum-valued commands ---------------------------------------------------
void cmdTonemap(int argc, char** argv) {
    bool set = false;
    if (argc >= 2) {
        int v = -1;
        for (int i = 0; i < TM_COUNT; ++i)
            if (!strcmp(argv[1], tonemapCurveName(i))) v = i;
        if (v < 0) { consoleLog("usage: tonemap [reinhard|aces|agx]", 1); return; }
        g_cfg.tonemapCurve = v;
        config_save();
        set = true;
    }
    consoleLogf(set ? 3 : 0, "tonemap %s", tonemapCurveName(g_cfg.tonemapCurve));
}

void cmdClouds(int argc, char** argv) {
    bool set = false;
    if (argc >= 2) {
        int v = -1;
        for (int i = 0; i < CQ_COUNT; ++i)
            if (!strcmp(argv[1], cloudQualityName(i))) v = i;
        if (v < 0) { consoleLog("usage: clouds [off|planar|volume]", 1); return; }
        g_cfg.cloudQuality = v;
        config_save();
        set = true;
    }
    consoleLogf(set ? 3 : 0, "clouds %s", cloudQualityName(g_cfg.cloudQuality));
}

void cmdTemporal(int argc, char** argv) {
    bool set = false;
    if (argc >= 2) {
        int v = -1;
        for (int i = 0; i < TEMP_COUNT; ++i)
            if (!strcmp(argv[1], renderTemporalName(i))) v = i;
        if (v < 0) { consoleLog("usage: temporal [classic|fast]", 1); return; }
        g_cfg.renderTemporal = v;
        config_save();
        set = true;
    }
    consoleLogf(set ? 3 : 0, "temporal %s", renderTemporalName(g_cfg.renderTemporal));
}

void cmdPreset(int argc, char** argv) {
    if (argc >= 2) {
        int v = -1;
        for (int i = 0; i < RP_CUSTOM; ++i)
            if (!strcmp(argv[1], renderPresetName(i))) v = i;
        if (v < 0) {
            consoleLog("usage: preset [low|medium|high|xhigh|max|ultra]", 1);
            return;
        }
        renderPresetApply(v);
        config_save();
    }
    consoleLogf(3, "preset %s  spp %d  denoise %s  temporal %s",
                renderPresetName(g_cfg.renderPreset), g_cfg.renderSamples,
                g_cfg.renderDenoise ? "on" : "off",
                renderTemporalName(g_cfg.renderTemporal));
}

void cmdBackend(int argc, char** argv) {
    if (argc >= 2) {
        int v = -1;
        if (!strcmp(argv[1], "dda")) v = RT_BACKEND_DDA;
        else if (!strcmp(argv[1], "optix")) v = RT_BACKEND_OPTIX;
        else if (!strcmp(argv[1], "rt3")) v = RT_BACKEND_RT3;
        if (v < 0) { consoleLog("usage: backend [dda|optix|rt3]", 1); return; }
        g_cfg.renderBackend = v;   // picked up on the next start (like the UI)
        config_save();
        consoleLogf(3, "backend %s - takes effect on restart", argv[1]);
        return;
    }
    consoleLogf(0, "backend %s",
                rt_backend_name(g_cfg.renderBackend));
}

void cmdGpu(int argc, char** argv) {
    if (argc >= 2) {
        if (!strcmp(argv[1], "0") || !strcmp(argv[1], "single"))
            g_cfg.gpuMode = 0;
        else if (!strcmp(argv[1], "1")) g_cfg.gpuMode = 1;
        else if (!strcmp(argv[1], "dual") || !strcmp(argv[1], "split"))
            g_cfg.gpuMode = 2;
        else { consoleLog("usage: gpu [0|1|dual]   gpusplit <0.05..0.95>", 1); return; }
        config_save();
    }
    consoleLogf(3, "gpu mode %s  split %.2f",
                g_cfg.gpuMode == 2 ? "DUAL" : (g_cfg.gpuMode == 1 ? "GPU1" : "GPU0"),
                g_cfg.gpuSplit);
}

void cmdGpuSplit(int argc, char** argv) {
    if (argc >= 2) {
        float v = (float)atof(argv[1]);
        if (v < 0.05f || v > 0.95f) { consoleLog("gpusplit is 0.05..0.95", 1); return; }
        g_cfg.gpuSplit = v;
        config_save();
    }
    consoleLogf(3, "gpu split %.2f", g_cfg.gpuSplit);
}

void cmdLightCache(int argc, char** argv) {
    if (argc >= 2) {
        int v;
        if (!parseOnOff(argv[1], g_cfg.lightCache, v)) {
            consoleLog("usage: lightcache [on|off]", 1);
            return;
        }
        g_cfg.lightCache = v;
        rt_enable_light_cache(v != 0);
        config_save();
    }
    consoleLogf(3, "light cache %s (%zu probes)",
                g_cfg.lightCache ? "ON" : "OFF", g_world.probeCacheSize());
}

void cmdMaxFps(int argc, char** argv) {
    if (argc >= 2) {
        if (!strcmp(argv[1], "off") || !strcmp(argv[1], "unlimited")) {
            g_cfg.maxFps = 0;
        } else {
            int v = atoi(argv[1]);
            if (v < 10 || v > 1000) { consoleLog("maxfps is 10..1000 or off", 1); return; }
            g_cfg.maxFps = v;
        }
        config_save();
    }
    if (g_cfg.maxFps > 0) consoleLogf(3, "max fps %d", g_cfg.maxFps);
    else consoleLog("max fps unlimited", 3);
}

void cmdScale(int argc, char** argv) {
    if (argc >= 2) {
        float v = (float)atof(argv[1]);
        if (v < 0.1f || v > 1.f) { consoleLog("scale is 0.1..1.0", 1); return; }
        // adaptive ON: RENDER SCALE is the controller's ceiling; OFF: the
        // manual multiplier is the whole scale
        if (g_cfg.adaptiveRes) g_cfg.renderScale = v;
        else                   g_cfg.resMultiplier = v;
        config_save();
    }
    consoleLogf(3, "scale %.2f (%s %.2f%s)", g_appliedScale,
                g_cfg.adaptiveRes ? "renderScale" : "resMultiplier",
                g_cfg.adaptiveRes ? g_cfg.renderScale : g_cfg.resMultiplier,
                g_cfg.adaptiveRes ? "  adaptive ON" : "");
}

// ---- system -----------------------------------------------------------------
void cmdSave(int, char**) {
    save_flush(g_world, collectState());
    config_save();
    consoleLog("world + config saved", 3);
}

void cmdScreenshot(int, char**) { takeScreenshot(); }

void cmdQuit(int, char**) {
    save_flush(g_world, collectState());
    config_save();
    g_running = false;
    consoleLog("quitting...", 0);
}

void cmdReset(int, char**) {
    g_needReset = true;
    g_frozen = false;
    g_accumSamples = 0;
    g_menuAccum = 1;
    consoleLog("accumulation reset", 3);
}

void cmdProbes(int argc, char** argv) {
    if (argc >= 2 && !strcmp(argv[1], "reset")) {
        g_world.resetProbes();
        consoleLog("light probes reset (they re-accumulate)", 3);
        return;
    }
    if (argc >= 2 && !strcmp(argv[1], "info")) {
        // one-shot readback of the LIVE device probe sums: total sample
        // weight (is the cache re-accumulating?), how many probes have
        // reached the trust threshold, and the mean cached radiance.
        const int chunkCount = g_world.probesEnabled()
            ? g_world.winChunksX * g_world.winChunksY * g_world.winChunksZ : 0;
        size_t bytes = (size_t)chunkCount * PROBES_PER_CHUNK * sizeof(float4);
        if (chunkCount <= 0 || bytes > ((size_t)1 << 29)) {
            consoleLogf(1, "probeinfo: mirror %d chunks (%.0f MB) - out of budget or disabled",
                        chunkCount, (double)bytes * 1e-6);
            return;
        }
        std::vector<float4> buf((size_t)chunkCount * PROBES_PER_CHUNK);
        rt_read_probes(buf.data(), chunkCount);
        double wsum = 0, rsum = 0, gsum = 0, bsum = 0;
        float wmax = 0;
        long informed = 0, lit = 0;
        for (const float4& p : buf) {
            wsum += p.w;
            if (p.w > wmax) wmax = p.w;
            if (p.w >= 12.f) ++informed;
            if (p.w > 0.f) {
                rsum += p.x; gsum += p.y; bsum += p.z;
                if (p.x + p.y + p.z > 0.01f) ++lit;
            }
        }
        consoleLogf(0, "probes: %d chunks, weight sum %.0f (max %.0f, mean %.3f)",
                    chunkCount, wsum, (double)wmax, wsum / fmax(1.0, (double)buf.size()));
        consoleLogf(0, "probes: %ld/%d trusted (w>=12), %ld carry light, mean rgb %.4f %.4f %.4f",
                    informed, (int)buf.size(), lit,
                    rsum / fmax(1.0, wsum), gsum / fmax(1.0, wsum),
                    bsum / fmax(1.0, wsum));
        // the same lines on stderr: the command is a diagnostic, and the
        // game's stderr log is where everything else reports too
        fprintf(stderr, "probes: %d chunks weight %.0f max %.0f trusted %ld/%d lit %ld mean rgb %.4f %.4f %.4f\n",
                chunkCount, wsum, (double)wmax, informed, (int)buf.size(), lit,
                rsum / fmax(1.0, wsum), gsum / fmax(1.0, wsum),
                bsum / fmax(1.0, wsum));
        return;
    }
    consoleLogf(0, "%zu cached light probes (usage: probes reset|info)",
                g_world.probeCacheSize());
}

void cmdBodies(int argc, char** argv) {
    if (argc >= 2 && !strcmp(argv[1], "clear")) {
        size_t n = entityCount();
        entitiesClearInWorld(g_world);
        g_grabBody = -1;
        worldEdited();
        consoleLogf(3, "cleared %d rigid bodies", (int)n);
        return;
    }
    if (argc >= 2 && !strcmp(argv[1], "spawn")) {
        float3 eye = g_player.pos + f3(0, Player::EYE, 0);
        float3 fwd = playerForward(g_player);
        Pick pk;
        int lx, ly, lz;
        if (worldRaycast(g_world, eye, fwd, PICK_DIST, pk)) {
            lx = pk.cx + (int)pk.nx;
            ly = pk.cy + (int)pk.ny + 1;
            lz = pk.cz + (int)pk.nz;
        } else {
            lx = (int)floorf(g_player.pos.x + fwd.x * 3.f);
            ly = (int)floorf(g_player.pos.y + 1.f);
            lz = (int)floorf(g_player.pos.z + fwd.z * 3.f);
        }
        BoxSel sel;
        sel.set(lx, ly, lz, lx + 1, ly + 1, lz + 1);
        for (int z = lz; z <= lz + 1; ++z)
            for (int x = lx; x <= lx + 1; ++x)
                for (int y = ly; y <= ly + 1; ++y)
                    g_world.setLargeLocal(x, y, z, MAT_GOLD);
        // keepPhysical: a spawned body stays physical, it is never baked
        // into static terrain when it settles
        int idx = entityPhysicalize(g_world, sel, true);
        if (idx < 0) { consoleLog("bodies spawn: could not physicalize", 1); return; }
        worldEdited();
        consoleLogf(3, "spawned 2x2x2 gold body #%d at %d %d %d", idx, lx, ly, lz);
        return;
    }
    consoleLogf(0, "%d rigid bodies", (int)entityCount());
    for (size_t i = 0; i < entityCount() && i < 16; ++i) {
        const VoxelBody* b = entityGet(i);
        consoleLogf(0, "  [%d] mass %.1f  at %.1f %.1f %.1f  v %.1f %.1f %.1f %s%s",
                    (int)i, b->mass, b->px, b->py, b->pz,
                    b->vel.x, b->vel.y, b->vel.z,
                    b->grabbed ? "GRABBED" : (b->asleep ? "asleep" : "awake"),
                    b->keepPhysical ? "  (physical: never baked)" : "");
    }
}

void cmdFluid(int argc, char** argv) {
    if (argc >= 2 && !strcmp(argv[1], "clear")) {
        g_fluid.clear(g_world);
        worldEdited();
        consoleLog("fluid: particles and written small cells cleared", 3);
        return;
    }
    consoleLogf(0, "fluid: %d small cells, %d particles, %d sources, %d ticks%s%s",
                (int)g_fluid.cellCount(), (int)g_fluid.particleCount(),
                (int)g_fluid.sourceCount(), (int)g_fluid.ticksDone(),
                g_fluid.active() ? "" : "  (idle)",
                g_fluid.settled() ? "  (settled: baked, wakes up when the "
                                   "world next to it changes)" : "");
}

void cmdStats(int, char**) {
    int64_t bx, by, bz;
    gameAbsBlock(bx, by, bz);
    consoleLogf(0, "scene '%s'  player %lld %lld %lld", save_current_scene(),
                (long long)bx, (long long)by, (long long)bz);
    consoleLogf(0, "world: %d chunks cached, %d sets touched, %d spheres, %d probes",
                (int)g_world.cache().size(), (int)g_world.touchedSets.size(),
                (int)g_world.spheres.size(), (int)g_world.probeCacheSize());
    consoleLogf(0, "window: origin %lld %lld %lld, %d^3 chunks, pool %d slots",
                (long long)g_world.winCX, (long long)g_world.winCY,
                (long long)g_world.winCZ, g_world.winChunksX,
                g_world.poolSlots());
    consoleLogf(0, "lod %s  far grid %d^3  bands %d  radius %lld  ready %s",
                g_world.lodEnabled() ? "on" : "off", g_world.farLOD().size,
                g_world.farLOD().bandCount, (long long)g_world.farLOD().radius,
                g_world.farLODReady() ? "yes" : "building");
    consoleLogf(0, "sim: %d bodies, %d fluid cells (%d sources), %d/%d particles",
                (int)entityCount(), (int)g_fluid.cellCount(),
                (int)g_fluid.sourceCount(), g_particles.activeCount(),
                ParticleSystem::MAX_PARTICLES);
    int mins = (int)dayClockMinutes(g_dayTime) % (24 * 60);
    int ph = (int)(g_playSeconds / 3600.0);
    int pm = ((int)(g_playSeconds / 60.0)) % 60;
    consoleLogf(0, "day %02d:%02d  play %dh%02dm  weather %s", mins / 60,
                mins % 60, ph, pm, g_weather.name());
}

void cmdClean(int argc, char** argv) {
    if (argc >= 2)
        g_cfg.cleanMode = !strcmp(argv[1], "on") || !strcmp(argv[1], "1");
    else
        g_cfg.cleanMode = !g_cfg.cleanMode;
    rt_set_trace_dist(g_cfg.cleanMode ? fminf(g_cfg.traceDist, 160.f)
                                      : g_cfg.traceDist);
    config_save();
    consoleLogf(0, "clean mode %s (deterministic 1-spp frames)",
                g_cfg.cleanMode ? "on" : "off");
}

void cmdPerf(int, char**) {
    consoleLogf(0, "frame %.1f ms (work %.1f)  res %dx%d  scale %.2f (adaptive %.2f%s)",
                g_frameMs, g_frameWorkMs, rt_width(), rt_height(),
                g_appliedScale, g_adaptiveScale,
                g_cfg.adaptiveRes ? "" : ", controller off");
    consoleLogf(0, "samples %u  accum cap %.0f  %s  budget %.1f ms",
                g_accumSamples, (double)g_cfg.maxAccumFrames,
                g_frozen ? "FROZEN" : "rendering", (double)adaptiveBudgetMs());
    if (g_costModel.a >= 0.f)
        consoleLogf(0, "cost model a %.1f + b %.1f*scale^2  host floor %.1f  -> %.1f ms at current scale",
                    (double)g_costModel.a, (double)g_costModel.b,
                    (double)g_costFloor, (double)g_costModel.at(g_appliedScale));
    else
        consoleLogf(0, "cost model: not learned yet (needs two settled sizes)");
    consoleLogf(0, "backend %s  gpu mode %d  vsync %d  cap %d",
                rt_backend_name(rt_backend()),
                rt_gpu_mode(), g_cfg.vsync, g_cfg.maxFps);
    if (rt_pass_timing_enabled()) {
        RtPassTimes t = rt_pass_times();
        if (t.frames > 0)
            consoleLogf(0, "gpu trace %.1f  history %.1f  denoise %.1f  present %.1f  cpu %.1f ms (n=%d)",
                        (double)t.trace, (double)t.history, (double)t.denoise,
                        (double)t.present, (double)t.cpu, t.frames);
        else
            consoleLogf(0, "gpu pass timing: no frames collected yet");
    } else {
        consoleLogf(0, "gpu pass timing off (run with VOXELRT_PASS_TIMING=1)");
    }
}

// ---- registration -----------------------------------------------------------
void reg(const char* name, const char* alias, const char* args,
         const char* help, ConsoleCmdFn run, ConsoleArgFn complete = nullptr) {
    consoleAddCommand(name, alias, args, help, run, complete);
}

void registerConsoleCommands() {
    // player
    reg("mv", "tp", "self <x> <y> <z>", "teleport (~ = relative)", cmdMv);
    reg("pos", "where", "", "print the exact absolute block position", cmdPos);
    reg("fly", nullptr, "[on|off|toggle]", "toggle flight", cmdFly, completeOnOff);
    reg("look", nullptr, "<yaw> <pitch>", "set the view angles (degrees, 0 = north)", cmdLook);
    reg("give", nullptr, "<material> [slot] [block|sphere]", "put a material in a hotbar slot", cmdGive, completeMat);
    reg("slot", nullptr, "<1..9>", "select a hotbar slot", cmdSlot);
    reg("clearslot", nullptr, "", "empty the selected slot", cmdClearSlotCmd);
    reg("tool", nullptr, "[single|brush|define|next]", "select the edit tool", cmdTool, completeTool);
    reg("brush", nullptr, "[free|shape]", "brush paint mode", cmdBrush, completeBrush);
    reg("brushsize", nullptr, "<1..8>", "brush size", cmdBrushSize);
    reg("define", nullptr, "[cursor|hand]", "define-tool mode", cmdDefine, completeDefine);
    reg("size", nullptr, "[small|medium|large]", "block placement size", cmdSize, completeSize);
    reg("radius", nullptr, "<0.125..2>", "sphere placement radius", cmdRadius);
    // world editing
    reg("set", nullptr, "<x> <y> <z> <material>", "set one absolute block", cmdSet, completeMat);
    reg("setsmall", nullptr, "<sx> <sy> <sz> <material>", "set one absolute small block (1/8)", cmdSetSmall, completeMat);
    reg("fill", nullptr, "<x1 y1 z1> <x2 y2 z2> <material>", "fill a box of blocks (cap 32^3)", cmdFill, completeMat);
    reg("sphere", nullptr, "<x> <y> <z> <r> [material]", "place a decorative sphere", cmdSpherePlace, completeMat);
    reg("spheres", nullptr, "[limit]", "list spheres, nearest first", cmdSpheres);
    reg("delsphere", nullptr, "<index>", "remove a sphere", cmdDelSphere);
    reg("water", nullptr, "<x> <y> <z>", "pour a water block (source)", cmdWater);
    reg("sand", nullptr, "<x> <y> <z>", "pour a sand block (source)", cmdSand);
    reg("dewater", nullptr, "<x> <y> <z>", "remove a fluid source", cmdDewater);
    // selection
    reg("sel", nullptr, "info|translate|rotate|mirror|scale|stamp|fill|clear", "selection transforms", cmdSel, completeSelSub);
    // time & weather
    reg("time", nullptr, "[set <v>] [speed <x>]", "query/set the world clock", cmdTime, completeTime);
    reg("weather", nullptr, "[<name>|<id>|auto|list|set <...>]", "pin or release the weather (names or 0..6)", cmdWeather, completeWeather);
    reg("atmo", "vent", "[list|model <name>|spawn <kind> <x> <y> <z> [k=v..]|remove <id>|clear]",
        "Revelation atmosphere/fog/light entities", cmdAtmo);
    // config (table-driven)
    for (int i = 0; i < CFG_COUNT; ++i)
        consoleAddCommand(CFGS[i].name, nullptr, CFGS[i].args, CFGS[i].help,
                          cfgNumCmd, CFGS[i].kind == 2 ? completeOnOff : nullptr);
    reg("tonemap", nullptr, "[reinhard|aces|agx]", "tonemap curve", cmdTonemap);
    reg("clouds", nullptr, "[off|planar|volume]", "cloud rendering quality", cmdClouds);
    reg("temporal", nullptr, "[classic|fast]", "temporal filtering strategy", cmdTemporal);
    reg("preset", nullptr, "[low|medium|high|xhigh|max|ultra]", "render quality preset", cmdPreset);
    reg("backend", nullptr, "[dda|optix|rt3]", "render backend (restarts)", cmdBackend, completeBackends);
    reg("gpu", nullptr, "[0|1|dual]", "GPU strategy", cmdGpu);
    reg("gpusplit", nullptr, "<0.05..0.95>", "dual-GPU frame split", cmdGpuSplit);
    reg("lightcache", nullptr, "[on|off]", "stable-light probe cache", cmdLightCache, completeOnOff);
    reg("maxfps", nullptr, "<10..1000|off>", "frame cap", cmdMaxFps);
    reg("scale", nullptr, "<0.1..1>", "internal render scale", cmdScale);
    // system
    reg("save", nullptr, "", "flush the world + config now", cmdSave);
    reg("screenshot", nullptr, "", "save the frame (like F2)", cmdScreenshot);
    reg("stats", nullptr, "", "world / window / sim summary", cmdStats);
    reg("perf", nullptr, "", "frame timing + cost model + adaptive state", cmdPerf);
    reg("clean", nullptr, "[on|off]", "deterministic 1-spp clean frames (Plan B)", cmdClean);
    reg("reset", nullptr, "", "restart the path-trace accumulation", cmdReset);
    reg("probes", nullptr, "[reset|info]", "irradiance probe cache (+ live readback)", cmdProbes);
    reg("bodies", nullptr, "[clear|spawn]", "rigid bodies (hand tool)", cmdBodies);
    reg("fluid", nullptr, "[clear]", "fluid status / clear particles", cmdFluid);
    reg("quit", "exit", "", "save and close the game", cmdQuit);
}

} // namespace

// ---------------------------------------------------------------- console
// The console hooks (console.h declares them at global scope). The exact
// absolute BLOCK position of the player's feet: window origin is int64-exact
// and the local float offset floors exactly for |pos| < 2^24.
void gameAbsBlock(int64_t& bx, int64_t& by, int64_t& bz) {
    bx = g_world.originBlockX() + (int64_t)floorf(g_player.pos.x);
    by = g_world.originBlockY() + (int64_t)floorf(g_player.pos.y);
    bz = g_world.originBlockZ() + (int64_t)floorf(g_player.pos.z);
}

// Teleport to the absolute position (bx+fx, by+fy, bz+fz). The window origin
// jumps by WHOLE CHUNKS to the chunk that holds the target, so the local
// float position of the player never grows: precision stays window-local at
// any distance (the same trick maybeRecenter uses, just in one step).
bool gameTeleportAbs(int64_t bx, int64_t by, int64_t bz,
                     double fx, double fy, double fz) {
    // keep the target inside the generated Y range with headroom to stand
    if (by < GEN_MIN_Y) { by = GEN_MIN_Y; fy = 0; }
    if (by > GEN_MAX_Y - 2) { by = GEN_MAX_Y - 2; fy = 0; }
    // Centre the window on the target chunk - what maybeRecenter would
    // settle at - instead of parking it at the player's own chunk: from the
    // window corner the next few frames would each slide 2 chunks and
    // stream the window in again.
    int64_t nbx = floorDivM(bx, CHUNK) - g_world.winChunksX / 2;
    int64_t nby = floorDivM(by, CHUNK) - g_world.winChunksY / 2;
    int64_t nbz = floorDivM(bz, CHUNK) - g_world.winChunksZ / 2;
    // window-local position of the target: block offset inside the window
    // (int64-exact) plus the sub-block fraction
    g_player.pos.x = (float)(bx - nbx * CHUNK) + (float)fx;
    g_player.pos.y = (float)(by - nby * CHUNK) + (float)fy;
    g_player.pos.z = (float)(bz - nbz * CHUNK) + (float)fz;
    g_player.vel = f3(0, 0, 0);
    g_prevEye = g_player.pos + f3(0, Player::EYE, 0); // no debris between
    g_lensPrevValid = false;
    g_particles.clear();
    g_world.winCX = nbx;
    g_world.winCY = nby;
    g_world.winCZ = nbz;
    g_world.windowDirty = true;
    g_world.syncGPU(true);              // rebuild + stream the new window
    // the view changed completely: restart the accumulation (the per-frame
    // eye/fwd diff would set this too, but the frozen state must clear NOW)
    g_needReset = true;
    g_frozen = false;
    g_accumSamples = 0;
    return true;
}

// ------------------------------------------------------------------ main
int main() {
    config_load();
    rt_set_pool_slots((int)g_cfg.subdivPoolSlots); // sub-grid pool capacity
    rt_enable_light_cache(g_cfg.lightCache != 0);  // stable-light cache toggle
    // per-pass GPU timings in the FRAME panel and `perf`; off unless asked
    if (getenv("VOXELRT_PASS_TIMING")) rt_set_pass_timing(true);
    // renderer backend: software DDA by default; VOXELRT_BACKEND=optix (or 1)
    // switches to the per-chunk hardware ray tracing path, VOXELRT_BACKEND=rt3
    // (or 2) to the VoxelRT3 cell/cluster topology
    {
        int backend = g_cfg.renderBackend; // 0 DDA, 1 OptiX, 2 RT3
        const char* be = getenv("VOXELRT_BACKEND");
        if (be && (strcmp(be, "optix") == 0 || strcmp(be, "1") == 0))
            backend = RT_BACKEND_OPTIX;
        else if (be && (strcmp(be, "rt3") == 0 || strcmp(be, "2") == 0))
            backend = RT_BACKEND_RT3;
        else if (be && (strcmp(be, "dda") == 0 || strcmp(be, "0") == 0))
            backend = RT_BACKEND_DDA;
        rt_set_backend(backend);
        g_appliedBackend = backend;
        g_cfg.renderBackend = backend;
    }
    // pick the GPU strategy before any device allocation
    rt_apply_gpu_config(g_cfg.gpuMode, g_cfg.gpuSplit);
    g_appliedGpuMode = g_cfg.gpuMode;
    g_appliedGpuSplit = g_cfg.gpuSplit;

    if (!windowCreate("V2RT", WIN_W, WIN_H)) return 1;
    g_winW = WIN_W; g_winH = WIN_H;
    const float startScale = g_cfg.adaptiveRes ? g_cfg.renderScale : g_cfg.resMultiplier;
    int rw = (int)(g_winW * startScale);
    int rh = (int)(g_winH * startScale);
    g_appliedScale = startScale;
    // ---- splash first, before any CUDA allocation
    // Everything below (device init, texture upload, the demo world) takes a
    // few seconds, and until now the window sat black for all of it. Draw
    // the studio card immediately so the very first frame the compositor
    // sees is the splash, not a blank window.
    splashInitGL();
    // Vsync ON while the card is on screen. The card fades in, so two
    // consecutive frames have different brightness; with vsync off a swap can
    // land mid-scanout and the screen tears along a horizontal line - the card
    // then shows as a bright upper half and a darker lower half, split exactly
    // through the logo. A splash is not worth a torn frame, and 60 Hz is all
    // it needs. The frame loop restores the configured interval afterwards.
    windowSetSwapInterval(1);
    // The card has to be UP before the device init. rt_init blocks this thread
    // for seconds and the window keeps whatever it last swapped, so a card
    // that is still black stays black for the whole wait - which is what the
    // splash was supposed to fix. Fade it in here, then let the loading work
    // run behind it.
    // the card's frame pacing is worth a line in the log: it is the only
    // thing on screen, so a slow splash reads as "the game is dropping
    // frames" even though the device is still initialising
    int    splashFrames = 0;
    double splashBusyMs = 0.0;      // time spent inside splashDraw
    auto splashClock = [&](float t, float close) {
        // only the draw is timed: the swap waits for vsync, and that wait
        // says nothing about how expensive the card is
        const auto t0 = std::chrono::steady_clock::now();
        splashDraw(t, close);
        splashBusyMs += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        windowPresent();
        ++splashFrames;
    };
    {
        const double fadeT0 = nowSeconds();
        g_splashActive = true;   // clicks/keys skip the card from here on
        for (;;) {
            const float t = (float)(nowSeconds() - fadeT0);
            splashClock(t, 0.f);
            processEvents();          // so a close click still works
            if (t >= 0.85f || g_splashSkip) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
        }
    }
    if (!g_running) return 1;
    const double splashT0 = nowSeconds();
    if (!rt_init(rw, rh)) { fprintf(stderr, "rt_init failed\n"); return 1; }
    fprintf(stderr,"renderer: backend %s, %d GPU(s)\n",
            rt_backend_name(rt_backend()),
            rt_gpu_mode()==2?2:1);
    initGL(rw, rh);
    slideshowInit(); // scan config/slideshow once; images decode lazily
    // keep the card on screen through the slow CPU work, with its sweep
    // running: a frozen splash reads as a hang
    auto splashPump = [&](float close) {
        splashClock((float)(nowSeconds() - splashT0), close);
        processEvents();          // so a close click still works while we load
    };
    splashPump(0.f);
    tex_load_all();               // textures -> materials for the catalog
    splashPump(0.f);
    uiInit(g_winW, g_winH);
    consoleInit();
    registerConsoleCommands();   // the game's command set (see above)
    mapInit(g_winW, g_winH);
    tex_upload_gpu();             // upload the texture table to every device
    splashPump(0.f);

    // start in the main menu over the demo background. The startup title
    // sequence plays once here: words -> V2RT -> menu title, and only then
    // do the buttons and the hints appear.
    ensureMenuWorld();
    uiEnterMenu();
    titleIntroStart();

    // ---- the card's contract: at least SPLASH_MIN seconds on screen and a
    // real dissolve out, however fast the device happened to start up. A
    // click (or any key) skips the remaining hold and fades at once.
    {
        constexpr double SPLASH_MIN = 4.0;      // minimum time on screen
        const bool skipped = g_splashSkip; // clicked earlier in the card's run
        double fadeOut = skipped ? 0.40 : 0.75;       // the dissolve itself
        g_splashSkip = false;
        const double t0 = nowSeconds();
        while (!skipped && nowSeconds() - splashT0 < SPLASH_MIN && !g_splashSkip) {
            splashPump(0.f);
            std::this_thread::sleep_for(std::chrono::milliseconds(9));
            processEvents();
        }
        const double fadeStart = nowSeconds();
        (void)t0;
        for (;;) {
            const double p = (nowSeconds() - fadeStart) / fadeOut;
            if (p >= 1.0) { splashPump(1.f); break; }
            splashPump((float)p);
            std::this_thread::sleep_for(std::chrono::milliseconds(9));
            processEvents();
        }
    }
    g_splashActive = false;
    if (splashFrames > 0) {
        const double avg = splashBusyMs / (double)splashFrames;
        fprintf(stderr, "splash: %d card frames, %.1f ms of draw each\n",
                splashFrames, avg);
        // 16.7 ms is one frame at 60 Hz: anything above it means the card
        // itself cannot keep up, whatever the device is doing
        if (avg > 16.7)
            fprintf(stderr, "splash: WARNING the card is over the 60 Hz "
                            "budget (%.1f ms/frame)\n", avg);
    }
    // hand the display back to the configured pacing
    g_appliedVsync = g_cfg.vsync;
    windowSetSwapInterval(g_cfg.vsync ? 1 : 0);
    // VOXELRT_SMOKE_UI=render|world|interface|hardware|controls|legal|... opens that screen right
    // after start, so smoke runs can capture the UI without input.
    if (const char* sui = std::getenv("VOXELRT_SMOKE_UI")) {
        if (!strcmp(sui, "options") || !strcmp(sui, "render") ||
            !strcmp(sui, "graphics") || !strcmp(sui, "renderer") ||
            !strcmp(sui, "world") || !strcmp(sui, "atmosphere") ||
            !strcmp(sui, "interface") ||
            !strcmp(sui, "overlay") || !strcmp(sui, "hardware") ||
            !strcmp(sui, "infra") || !strcmp(sui, "controls") ||
            !strcmp(sui, "keybind") || !strcmp(sui, "legal")) {
            uiShowOptions();
            // tab order: 0 Render, 1 World, 2 Interface, 3 Hardware, 4 Controls, 5 Legal
            if (!strcmp(sui, "world") || !strcmp(sui, "atmosphere")) uiOptionsTab(1);
            if (!strcmp(sui, "interface") || !strcmp(sui, "overlay")) uiOptionsTab(2);
            if (!strcmp(sui, "hardware") || !strcmp(sui, "infra"))    uiOptionsTab(3);
            if (!strcmp(sui, "controls") || !strcmp(sui, "keybind"))  uiOptionsTab(4);
            if (!strcmp(sui, "legal"))                                uiOptionsTab(5);
        }
        // scroll the options content by N wheel notches (for smoke checks)
        if (const char* sc = std::getenv("VOXELRT_SMOKE_SCROLL"))
            for (int i = 0; i < atoi(sc); ++i) uiOptionsScroll(-1);
    }
    if (const char* wpin = std::getenv("VOXELRT_WEATHER")) {
        int w = atoi(wpin);
        if (w >= 0 && w < W_COUNT) {
            g_weather.cur = w;
            g_weather.next = w;
            g_weather.blend = 1.f;
            g_weather.hold = 1e9f; // never re-roll
            fprintf(stderr, "weather: pinned %s\n", weatherName(w));
        }
    }
    if(std::getenv("VOXELRT_SMOKE_GAME")){
        // VOXELRT_SMOKE_SCENE=<name> loads that scene instead of the "_smoke"
        // scratch world (used to reproduce a player's own world headlessly)
        const char* sname=std::getenv("VOXELRT_SMOKE_SCENE");
        if(!sname||!*sname) sname="_smoke";
        if(!save_scene_exists(sname))save_scene_create(sname);
        startLoadingScene(sname);
    }

    auto tPrev = std::chrono::steady_clock::now();
    double fpsAccum = 0, saveAccum = 0;
    int fpsCount = 0;

    int smokeFrames=0;const char* smoke=std::getenv("VOXELRT_SMOKE_FRAMES");
    const int smokeLimit=smoke?std::max(1,atoi(smoke)):0;
    const char* gameSmoke=std::getenv("VOXELRT_SMOKE_GAME_FRAMES");
    const int gameFrameLimit=gameSmoke?std::max(1,atoi(gameSmoke)):0;
    int gameFrameCount=0;
    float smokeAvgMs = 0.f; float smokeMaxMs = 0.f; int smokeFramesDone = 0;
    int rt3StatTick = 0;
    auto prevFrameStart = std::chrono::steady_clock::now();
    while (g_running) {
        if(smokeLimit && ++smokeFrames>smokeLimit)break;
        if(gameFrameLimit && gameFrameCount>=gameFrameLimit)break;
        if(smokeLimit && std::getenv("VOXELRT_SMOKE_RECONFIGURE")) {
            if(smokeFrames==12){g_cfg.gpuMode=2;g_cfg.gpuSplit=.65f;}
            if(smokeFrames==24){g_cfg.renderScale=.5f;}
            if(smokeFrames==36){g_cfg.gpuSplit=.4f;}
            if(smokeFrames==48){g_cfg.gpuMode=1;g_cfg.renderScale=1.f;}
            if(smokeFrames==60){g_cfg.gpuMode=0;}
        }
        // VOXELRT_SMOKE_GAME_UI=catalog|inventory pins a game-screen UI
        // state for headless screenshots (Xvfb): the catalog with its
        // backpack grid, or the Alt column with the cursor two rows up
        static bool smokeGameUiDone = false;
        if (!smokeGameUiDone && g_app == APP_GAME) {
            smokeGameUiDone = true;
            const char* sui = std::getenv("VOXELRT_SMOKE_GAME_UI");
            if (sui && !strcmp(sui, "catalog")) {
                uiSetMenuOpen(true);
            } else if (sui && !strcmp(sui, "drag")) {
                // The item drag, end to end: a click on a catalog entry must
                // NOT fill a slot any more, and a drag from the entry onto a
                // hotbar slot must fill it.
                uiSetMenuOpen(true);
                Item slots[9];
                uiGetSlots(slots);
                const uint8_t before = slots[0].mat;
                int cx = 0, cy = 0, hx = 0, hy = 0;
                if (uiGameCatalogCellRect(0, cx, cy)) {
                    uiClick(cx, g_winH - cy);      // press the entry
                    uiMouseUp(cx, g_winH - cy);    // release on the same entry
                }
                uiGetSlots(slots);
                fprintf(stderr, "smoke: click on a catalog entry -> hotbar 1 %s\n",
                        slots[0].mat == before ? "unchanged (ok)"
                                               : "CHANGED (bug)");
                if (uiGameCatalogCellRect(0, cx, cy) &&
                    uiGameHotbarSlotRect(0, hx, hy)) {
                    uiClick(cx, g_winH - cy);      // press the entry
                    uiMouseUp(hx, g_winH - hy);    // release over the slot
                }
                uiGetSlots(slots);
                fprintf(stderr, "smoke: drag onto the hotbar -> hotbar 1 %s\n",
                        slots[0].mat == MAT_EMPTY ? "EMPTY (bug)"
                                                  : "filled (ok)");
                // the same drag into a backpack cell
                Item inv[36];
                uiGetInventory(inv);
                if (uiGameCatalogCellRect(1, cx, cy) &&
                    uiGameBackpackCellRect(4, hx, hy)) {
                    uiClick(cx, g_winH - cy);
                    uiMouseUp(hx, g_winH - hy);
                }
                uiGetInventory(inv);
                fprintf(stderr, "smoke: drag into the backpack -> cell 5 %s\n",
                        inv[4].mat == MAT_EMPTY ? "EMPTY (bug)" : "filled (ok)");
                // the catalog scrolls: the first entry leaves the view and
                // comes back when the list is scrolled back
                int sx = 0, sy = 0;
                const bool firstVisible = uiGameCatalogCellRect(0, sx, sy);
                uiCatalogScroll(1);
                const bool afterScroll = uiGameCatalogCellRect(0, sx, sy);
                uiCatalogScroll(-1);
                const bool backAgain = uiGameCatalogCellRect(0, sx, sy);
                fprintf(stderr, "smoke: catalog scroll -> first entry %s\n",
                        (firstVisible && !afterScroll && backAgain)
                            ? "scrolls (ok)" : "BROKEN (bug)");
                // the window's bands must not overlap
                fprintf(stderr, "smoke: item window layout -> %s\n",
                        uiGameLayoutOk() ? "no overlap (ok)"
                                         : "OVERLAP (bug)");
            } else if (sui && !strcmp(sui, "physicalize")) {
                // The DEFINE tool's HAND: physicalize a selection into a
                // rigid body and check that the body is a physical entity
                // (it is never baked into static terrain).
                g_tool = TOOL_DEFINE;
                g_defineKind = DEFINE_HAND;
                float3 eye = g_player.pos + f3(0, Player::EYE, 0);
                float3 fwd = playerForward(g_player);
                Pick pk;
                int lx = 0, ly = 0, lz = 0;
                if (worldRaycast(g_world, eye, fwd, PICK_DIST, pk)) {
                    lx = pk.cx + (int)pk.nx;
                    ly = pk.cy + (int)pk.ny + 1;
                    lz = pk.cz + (int)pk.nz;
                } else {
                    lx = (int)floorf(g_player.pos.x + fwd.x * 3.f);
                    ly = (int)floorf(g_player.pos.y + 1.f);
                    lz = (int)floorf(g_player.pos.z + fwd.z * 3.f);
                }
                for (int z = lz; z <= lz + 1; ++z)
                    for (int x = lx; x <= lx + 1; ++x)
                        for (int y = ly; y <= ly + 1; ++y)
                            g_world.setLargeLocal(x, y, z, MAT_GOLD);
                g_sel.set(lx, ly, lz, lx + 1, ly + 1, lz + 1);
                handPhysicalize();
                const VoxelBody* b = entityGet(0);
                fprintf(stderr, "smoke: define tool physicalize -> %d body(s)%s\n",
                        (int)entityCount(),
                        (b && b->keepPhysical) ? ", physical (never baked) (ok)"
                                               : " (BUG)");
            } else if (sui && !strcmp(sui, "menuworld")) {
                // The sandbox world behind the main menu is released as
                // soon as the scene is loaded: it must not compete with the
                // game world for memory.
                fprintf(stderr, "smoke: menu world after the scene load -> %s\n",
                        g_menuReady ? "still loaded (bug)"
                                    : "released (ok)");
            } else if (sui && !strcmp(sui, "menureturn")) {
                // Going back to the menu rebuilds the sandbox world: it is
                // the menu's backdrop again.
                backToMenu();
                fprintf(stderr, "smoke: back to the menu -> menu world %s\n",
                        g_menuReady ? "rebuilt (ok)" : "missing (bug)");
            } else if (sui && !strcmp(sui, "bodyspawn")) {
                // the console's `bodies spawn`: the body must be a physical
                // entity too (it is never baked into static terrain)
                char* argv[] = { (char*)"bodies", (char*)"spawn" };
                cmdBodies(2, argv);
                const VoxelBody* b = entityGet(0);
                fprintf(stderr, "smoke: bodies spawn -> %d body(s)%s\n",
                        (int)entityCount(),
                        (b && b->keepPhysical) ? ", physical (never baked) (ok)"
                                               : " (BUG)");
            } else if (sui && !strcmp(sui, "inventory")) {
                Item inv[36];
                for (int i = 0; i < 36; ++i)
                    inv[i] = Item{ MAT_EMPTY, SHAPE_BLOCK };
                inv[0]  = Item{ MAT_GOLD,  SHAPE_BLOCK };
                inv[2]  = Item{ MAT_GLASS, SHAPE_BLOCK };
                inv[11] = Item{ MAT_SNOW,  SHAPE_SPHERE };
                inv[20] = Item{ (uint8_t)(MAT_NAT_BASE + 8), SHAPE_BLOCK }; // ice
                uiSetInventory(inv);
                uiAltHold(true);
                uiInvNav(1);
                uiInvNav(1);
            }
        }
        // Pace from the previous frame's start: the loop has early exits
        // (loading, menu), and pacing at the top covers all of them.
        // The work time is measured BEFORE the pacing sleep, so a frame cap
        // does not make the adaptive resolution think the frame is slow.
        g_frameWorkMs = std::chrono::duration<float>(
            std::chrono::steady_clock::now() - prevFrameStart).count() * 1000.f;
        // A fullscreen overlay (pause / options) stops the renderer (see the
        // game frame), so the loop would spin as fast as it can and burn the
        // CPU on an empty frame. The UI is paced to 60 Hz instead: smooth
        // enough for a menu, and quiet on the machine.
        const bool uiBlocking = uiPauseOpen() || uiOptionsOpen();
        {
            int cap = uiBlocking ? 60 : g_cfg.maxFps;
            if (g_app == APP_MENU && g_cfg.menuMode == 1 && cap == 0) cap = 60;
            paceFrame(prevFrameStart, cap);
        }
        const auto frameStart = std::chrono::steady_clock::now();
        auto tNow = frameStart;
        float dt = std::chrono::duration<float>(tNow - tPrev).count();
        tPrev = tNow;
        // The simulation step is clamped so that a slow frame cannot make
        // the physics tunnel. The frame counter must NOT use the clamped
        // value: it used to, which pinned the reported rate at 30 fps no
        // matter how slow the frame really was.
        const float frameDt = dt;
        g_frameMs = frameDt * 1000.f;
        dt = (smokeLimit||gameFrameLimit)?1.f/60.f:fminf(dt,0.033f);
        fpsAccum += frameDt; fpsCount++;
        if (fpsAccum >= 0.5) { g_fpsShown = (int)(fpsCount / fpsAccum); fpsAccum = 0; fpsCount = 0; }
        // smoke runs report the real frame time so the measurements are not
        // distorted by the forced simulation step
        if (smokeLimit || gameFrameLimit) {
            smokeAvgMs += frameDt * 1000.f; ++smokeFramesDone;
            if (frameDt * 1000.f > smokeMaxMs) smokeMaxMs = frameDt * 1000.f;
            if (smokeFramesDone == 30 || smokeFramesDone == 60 || smokeFramesDone == 120) {
                char infoBuf[160] = "";
                fprintf(stderr, "smoke: %d frames, avg %.1f ms/frame (max %.1f) (%.1f fps)  "
                                "res %dx%d (scale %.2f, adaptive %.2f)%s\n",
                        smokeFramesDone, smokeAvgMs / smokeFramesDone, smokeMaxMs,
                        1000.f / (smokeAvgMs / smokeFramesDone),
                        rt_width(), rt_height(), g_appliedScale, g_adaptiveScale,
                        std::getenv("VOXELRT_SMOKE_INFO")
                            ? snprintf(infoBuf, sizeof(infoBuf),
                                       "  frozen %d  cost a %.1f b %.1f  est %.1f  budget %.1f",
                                       g_frozen ? 1 : 0,
                                       g_costModel.a, g_costModel.b,
                                       fmaxf(0.f, 0.f), adaptiveBudgetMs()), infoBuf : "");
                smokeAvgMs = 0.f; smokeFramesDone = 0; smokeMaxMs = 0.f;
            }
        }
        // the RT3 backend reports what its structures cost (and how much of
        // them was rebuilt), so a slow frame can be traced
        if (g_cfg.renderBackend == 2 && (++rt3StatTick % 120) == 0) {
            const Rt3Stats& st = rt3_stats();
            fprintf(stderr, "rt3: %d cells %d clusters %d tris | rebuild %d | "
                            "mesh %.1f ms gas %.1f ms ias %.1f ms tlas %.1f ms total %.1f ms\n",
                    st.cells, st.clusters, st.triangles, st.rebuiltCells,
                    st.meshMs, st.gasMs, st.iasMs, st.tlasMs, st.totalMs);
        }

        g_animTime += dt; // wind, waves and cloud animation keep moving when time is paused
        // The cloud drift is the INTEGRAL of the wind speed, never
        // animTime * speed. The weather blend and the WIND SPEED option change
        // the speed at run time while animTime is thousands of seconds old, so
        // animTime * speed jumped by (delta speed * animTime): the clouds
        // raced for the whole ~10 s blend and then looked normal again.
        g_windTime += (double)dt * currentWindSpeed();
        if (g_app == APP_GAME) {
            // advance the solar clock + total open time. Do not wrap at one
            // day: the lunar month and star rotation need the running count.
            g_dayTime += dt * g_cfg.timeSpeed;
            g_playSeconds += dt;
            probeDaylightTick(g_world, g_dayTime);   // stable-light invalidation

            // incremental autosave every 3 s
            saveAccum += dt;
            if (saveAccum >= 3.0) {
                saveAccum = 0;
                // State/journal are tiny; the touched-set snapshots are
                // committed a slice at a time once the player is settled.
                save_flush_state_only(g_world, collectState());
                g_autosaveSetFlushArmed = true;
            }
        } else {
            // menu background clock (always alive, at least 4X)
            g_menuDayTime += dt * (g_cfg.timeSpeed > 0.01f ? g_cfg.timeSpeed : 4.0f);
            probeDaylightTick(g_menuWorld, (float)g_menuDayTime);
        }

        processEvents();
        ensureGrabState();

        // one-shot UI events
        if (uiTakeQuitApp()) { config_save(); break; }
        {
            char sceneName[64];
            if (uiTakeOpenScene(sceneName, sizeof(sceneName)))
                startLoadingScene(sceneName);
        }
        if (uiTakeBackToMenu()) backToMenu();

        // Adaptive resolution (see stepAdaptiveResolution()): it runs AFTER
        // this frame is rendered, so every decision sees the cost of the
        // current view at the current size, and a frozen frame - which
        // renders nothing - can never move the scale.
        //
        // apply render-scale changes live (both modes)
        // With ADAPTIVE RES on, the controller scales RENDER SCALE (its
        // ceiling). Off, the internal resolution is exactly the manual
        // RESOLUTION MULT -- switching the mode back and forth restores the
        // hand-picked value instead of silently inheriting the last scale the
        // controller happened to choose.
        const float wantScale = g_cfg.adaptiveRes
                                    ? g_cfg.renderScale * g_adaptiveScale
                                    : g_cfg.resMultiplier;
        // A window resize (F11 fullscreen) retargets the tracer as well: the
        // internal resolution is always window * scale, so the camera aspect
        // stays exact and the HUD keeps its proportions.
        const bool resized = g_windowResized;
        g_windowResized = false;
        if (resized) {
            glViewport(0, 0, g_winW, g_winH);
            // keep the captured pointer on the new centre, otherwise the
            // first frame after going fullscreen sees a large phantom delta
            if (windowPointerGrabbed() && !std::getenv("VOXELRT_HIDDEN_WINDOW"))
                windowRecenterPointer();
        }
        if (resized || fabsf(wantScale - g_appliedScale) > 1e-4f) {
            g_appliedScale = wantScale;
            int nrw = (int)(g_winW * g_appliedScale);
            int nrh = (int)(g_winH * g_appliedScale);
            if (nrw > 64 && nrh > 64 && (nrw != rt_width() || nrh != rt_height())) {
                rt_resize(nrw, nrh);
                ensureTexture(nrw, nrh);
                // A frozen frame lives in the old buffers; the resize hands
                // out fresh (black) ones that nothing would fill, because a
                // frozen frame does not call rt_render(). Force one render so
                // the new resolution is actually drawn.
                g_frozen = false;
                g_forceRender = true;
            }
            // The temporal history is resampled by rt_resize(), so the
            // accumulated samples survive the change. Resetting the
            // accumulation here (g_needReset) used to restart the path
            // tracing from a single sample: while the adaptive resolution
            // walked the scale up and down after the view had settled, the
            // noise re-converged three or four times before the scale
            // stopped moving.
            g_menuAccum = 1;
        }

        // apply GPU trace distance live (both modes)
        if (g_cfg.traceDist != g_appliedTrace) {
            g_appliedTrace = g_cfg.traceDist;
            rt_set_trace_dist(g_appliedTrace);
            g_needReset = true;
            g_menuAccum = 1;
        }

        // VSYNC (Graphics tab): push the swap interval when it changes.
        if (g_cfg.vsync != g_appliedVsync) {
            g_appliedVsync = g_cfg.vsync;
            windowSetSwapInterval(g_cfg.vsync ? 1 : 0);
        }
        // Changing only the split keeps all world buffers resident.
        if(g_cfg.gpuMode!=g_appliedGpuMode || fabsf(g_cfg.gpuSplit-g_appliedGpuSplit)>1e-4f) {
            uint64_t oldEpoch=rt_world_epoch();
            g_appliedGpuMode=g_cfg.gpuMode;g_appliedGpuSplit=g_cfg.gpuSplit;
            rt_apply_gpu_config(g_cfg.gpuMode,g_cfg.gpuSplit);
            if(oldEpoch!=rt_world_epoch()) {
                tex_upload_gpu();
                if(g_menuReady)g_menuWorld.markGpuStale();
                if(g_worldReady && !g_loading)g_world.markGpuStale();
                if(g_app==APP_GAME && g_worldReady && !g_loading)g_world.syncGPU();
                else if(g_menuReady)g_menuWorld.syncGPU();
            }
            refreshInterop();g_needReset=true;g_menuAccum=1;
        }

        // ============================== scene loading (schematic UI)
        if (g_loading) {
            // Stages 0-3 render the menu world. From the far-LOD stage on the
            // GAME world renders behind the schematic (its mirror is already
            // uploaded) so the probes warm and the player enters on a
            // converged frame. Stage 4 holds the last menu frame: drawing
            // the menu again would evict the game mirror, causing another
            // full upload on the first gameplay frame.
            if (g_loadStage >= 5) {
                blitFrame(rt_gl_active()?nullptr:rt_pixels());
                stepLoading();
                drawLoadingScreen();
            } else if (g_loadStage == 4) {
                stepLoading();
                drawLoadingScreen();
            } else {
                if (g_cfg.menuMode == 1) {
                    slideshowDraw(g_winW, g_winH, dt);
                } else {
                    renderMenuFrame();
                    blitFrame(rt_gl_active()?nullptr:rt_pixels());
                }
                stepLoading();
                drawLoadingScreen();
            }
            if(smokeLimit&&smokeFrames==smokeLimit)captureSmokeFrame();
            windowPresent();
            prevFrameStart = frameStart;
            continue;
        }

        // ============================== main menu frame
        if (g_app == APP_MENU) {
            titleIntroUpdate(dt);
            if (g_cfg.menuMode == 1) {
                // slideshow background: the image is drawn instead of the
                // ray-traced demo world, the menu UI stays on top
                slideshowDraw(g_winW, g_winH, dt);
            } else {
                renderMenuFrame();
                blitFrame(rt_gl_active()?nullptr:rt_pixels());
            }
            uiDraw();
            if(smokeLimit&&smokeFrames==smokeLimit)captureSmokeFrame();
            windowPresent();
            prevFrameStart = frameStart;
            continue;
        }

        // ============================== game frame
        // pause / options / console / fullscreen map: the world stops, the
        // pointer is free and the last frame stays on screen (the UI runs
        // at the frame cap instead of behind a path trace)
        bool suspended = uiPauseOpen() || uiOptionsOpen() ||
                         consoleIsOpen() || mapFullscreenOpen();

        // headless smoke: VOXELRT_SMOKE_CONSOLE="<cmd>" types one console
        // command on the first game frame (mv self ... teleports) and logs
        // where the player ended up
        static bool smokeConsoleDone = false;
        if (!smokeConsoleDone && !g_loading) {
            smokeConsoleDone = true;
            if (std::getenv("VOXELRT_SMOKE_CONSOLE_OPEN")) {
                consoleSetOpen(true);   // stay open, for the frame capture
            } else if (const char* cmd = std::getenv("VOXELRT_SMOKE_CONSOLE")) {
                if (*cmd) {
                    consoleSetOpen(true);
                    for (const char* p = cmd; *p; ++p) {
                        char t[2] = {*p, 0};
                        consoleTextKey(0, t);
                    }
                    consoleTextKey(KEY_RETURN, nullptr);
                    consoleSetOpen(false);
                    consoleDumpLogStderr();  // headless runs read the feedback
                    int64_t abx, aby, abz;
                    gameAbsBlock(abx, aby, abz);
                    fprintf(stderr, "smoke: player now at %lld %lld %lld\n",
                            (long long)abx, (long long)aby, (long long)abz);
                }
            }
        }
        // headless smoke: VOXELRT_SMOKE_MAP=1 opens the fullscreen map on
        // the first game frame (same as pressing Enter)
        static bool smokeMapDone = false;
        if (!smokeMapDone && !g_loading) {
            smokeMapDone = true;
            if (std::getenv("VOXELRT_SMOKE_MAP")) mapSetFullscreen(true);
            // headless screenshots for the F1 / Shift+F3 overlay states
            if (std::getenv("VOXELRT_SMOKE_UI_HIDDEN")) {
                g_uiHidden = true;
                snprintf(g_uiToast, sizeof(g_uiToast),
                         "UI hidden  -  press F1 to show it again");
                g_uiToastT = 2.2f;
            }
            if (std::getenv("VOXELRT_SMOKE_DEBUG_ALL")) {
                g_showHud = g_dbgFrame = g_dbgWorld = g_dbgSim = true;
                if (!mapMinimapEnabled()) mapToggleMinimap();
            }
        }

        // A fullscreen overlay (pause / options) stops the world: the camera
        // cannot move and nothing can be edited, so the path tracer has no
        // new picture to deliver. The last frame stays on screen and the UI
        // runs at the frame cap instead of behind a path trace - dragging a
        // slider in the options stays smooth even at the heaviest preset.
        // The frame is replaced when the overlay closes, so the world that
        // moved on behind the menu is shown correctly.
        {
            static bool wasBlocked = false;
            if (wasBlocked && !suspended) g_needReset = true;
            wasBlocked = suspended;
        }

        // zoom (hold the bound key, V by default): smooth telescope effect;
        // wheel while zooming adjusts zoom depth
        bool zoomHeld = !suspended && !uiAnyOverlayOpen() &&
                        keyDown((KeyId)g_cfg.bind[ACT_ZOOM]);
        float zoomTarget = zoomHeld ? g_zoomLevel : 1.f;
        g_zoom += (zoomTarget - g_zoom) * fminf(dt * 12.f, 1.f);
        if (fabsf(g_zoom - zoomTarget) < 0.002f) g_zoom = zoomTarget;
        const float lensZoom = clampf(g_cfg.lensZoom, 0.25f, 16.f);
        float effFov = clampf(g_cfg.fov * g_zoom / lensZoom, 1.f, 170.f);
        if (fabsf(effFov - g_prevEffFov) > 1e-4f) {
            g_prevEffFov = effFov;
            g_needReset = true;
        }

        // mouse look (only when no overlay is open); sensitivity scales with
        // zoom. uiAnyOverlayOpen covers the game overlays the suspended flag
        // does not (the E catalog): pollMouse warps the pointer to the screen
        // centre every frame, so running it with the catalog open pinned the
        // freed cursor in place.
        float mdx = 0, mdy = 0;
        if (!suspended && !uiAnyOverlayOpen()) pollMouse(mdx, mdy);
        // the travel of the pointer, for the hand tool's tap test
        g_mouseTravel += fabsf(mdx) + fabsf(mdy);
        const float sens = 0.0023f * g_zoom / lensZoom;
        g_player.yaw   += mdx * sens;
        g_player.pitch -= mdy * sens;
        g_player.pitch = clampf(g_player.pitch, -1.55f, 1.55f);

        if (!suspended) {
            // movement input (keybind-driven)
            g_player.waterInput = 0.f;   // the swim intent is per frame
            float3 fwd   = playerForward(g_player);
            float3 right = playerRight(g_player);
            float speed  = keyDown((KeyId)g_cfg.bind[ACT_SPRINT]) ? 9.f : 5.f;
            float3 wish  = f3(0, 0, 0);
            if (g_player.fly) {
                if (keyDown((KeyId)g_cfg.bind[ACT_FORWARD])) wish += fwd;
                if (keyDown((KeyId)g_cfg.bind[ACT_BACK]))    wish -= fwd;
                if (keyDown((KeyId)g_cfg.bind[ACT_RIGHT]))   wish += right;
                if (keyDown((KeyId)g_cfg.bind[ACT_LEFT]))    wish -= right;
                if (keyDown((KeyId)g_cfg.bind[ACT_FLYUP]))   wish += f3(0, 1, 0);
                if (keyDown((KeyId)g_cfg.bind[ACT_FLYDOWN])) wish -= f3(0, 1, 0);
                g_player.vel = len3(wish) > 0.01f ? norm3(wish) * speed : f3(0, 0, 0);
            } else {
                float3 fxz = norm3(f3(fwd.x, 0, fwd.z));
                if (keyDown((KeyId)g_cfg.bind[ACT_FORWARD])) wish += fxz;
                if (keyDown((KeyId)g_cfg.bind[ACT_BACK]))    wish -= fxz;
                if (keyDown((KeyId)g_cfg.bind[ACT_RIGHT]))   wish += right;
                if (keyDown((KeyId)g_cfg.bind[ACT_LEFT]))    wish -= right;
                // The direction and the speed are handed to the physics,
                // which applies them: on dry land that is the instant
                // velocity the game has always used, in water it is the
                // acceleration of a swimmer.
                g_player.wishDir   = len3(wish) > 0.01f ? norm3(wish) : f3(0, 0, 0);
                g_player.wishSpeed = len3(wish) > 0.01f ? speed : 0.f;
                if (keyDown((KeyId)g_cfg.bind[ACT_JUMP])) {
                    // submerged: swim up; otherwise: jump
                    if (g_player.submerged > 0.25f) g_player.waterInput = 1.f;
                    else if (g_player.onGround) g_player.vel.y = 7.6f;
                }
                if (g_player.inWater &&
                    keyDown((KeyId)g_cfg.bind[ACT_FLYDOWN]))
                    g_player.waterInput = -1.f;
            }
            // the tool layer: continuous brush strokes, define-tool box
            // selection, and the rigid bodies. It runs before the fixed-step
            // physics so a grab/physicalize is seen by the same substep.
            toolTick(dt);
            if (g_tool == TOOL_DEFINE && g_defineKind == DEFINE_CURSOR &&
                g_selDragging) {
                int cx, cy, cz;
                // the box grows from the anchor the press set, so the start
                // point of the drag never wanders
                if (defineCell(cx, cy, cz)) g_sel.dragTo(cx, cy, cz);
            }
            // Clear weather drives evaporation; the fluid only ages water
            // particles while the sky is clear.
            g_fluid.setClearWeather(g_weather.cur == W_CLEAR);
            // One unified fixed-step world: player, debris, fluid and rigid
            // bodies share the clock and the impulse solver.
            if (g_physics.step(g_world, g_player, g_particles, g_fluid, dt,
                               g_player.pos + f3(0, Player::EYE, 0),
                               playerForward(g_player)))
                worldEdited(false);
            splashOnWaterCrossing(g_player);
            // ---- weather: re-sample the biome twice a second, tick the
            // state machine every frame, rain/snow through the particles
            double wnow = nowSeconds();
            if (wnow - g_weatherBiomeAt >= 0.5) {
                g_weatherBiomeAt = wnow;
                int64_t abx = g_world.originBlockX() +
                              (int64_t)floorf(g_player.pos.x);
                int64_t abz = g_world.originBlockZ() +
                              (int64_t)floorf(g_player.pos.z);
                g_weatherBiome = biomeAtColumn(abx, abz);
            }
            // a pinned weather (config: weather_lock) keeps the sky of a
            // scene stable: the biome machine would otherwise roll rain or
            // fog over a scene that was rendered under clear skies
            if (g_cfg.weatherLock >= 0.0f) {
                int locked = (int)g_cfg.weatherLock;
                if (locked < W_COUNT) {
                    g_weather.cur = locked;
                    g_weather.next = locked;
                    g_weather.blend = 1.f;
                    g_weather.hold = 1e9f;
                }
            }
            g_weather.update(g_weatherBiome, dt);
            weatherPrecip(dt);
            float curRain = (g_weather.precip == 1)
                ? clampf(g_weather.precipRate / 200.f, 0.f, 1.f) : 0.f;
            if (curRain > 0.1f) {
                g_prevRain = fmaxf(g_prevRain, curRain);
            } else if (g_prevRain > 0.1f) {
                g_rainbowAmount = fminf(1.f, g_rainbowAmount + dt * 0.6f);
                if (g_rainbowAmount >= 0.99f) g_prevRain = 0.f;
            } else if (g_rainbowAmount > 0.f) {
                g_rainbowAmount = fmaxf(0.f, g_rainbowAmount - dt / 45.f);
            }
        }

        // smoke runs can walk the player, to measure the moving-view cost
        static const bool smokeWalk = std::getenv("VOXELRT_SMOKE_MOVE") != nullptr;
        // VOXELRT_SMOKE_MOVE_SPEED (blocks/s) stresses window slides; the
        // default walk (5) rarely re-centers, flight speeds do constantly
        static const float smokeWalkSpeed = [] {
            const char* s = std::getenv("VOXELRT_SMOKE_MOVE_SPEED");
            return s ? fmaxf(1.f, atof(s)) : 5.f;
        }();
        if (smokeWalk) g_player.pos += playerForward(g_player) * (smokeWalkSpeed * dt);
        // Publish the camera/motion before the recenter: maybeRecenter()
        // calls syncGPU(true) itself, and the fast-movement chunk policy has
        // to see the current velocity and frustum on that first slide too.
        {
            float3 streamVel = g_player.vel;
            if (smokeWalk) streamVel = playerForward(g_player) * smokeWalkSpeed;
            g_world.setViewVelocity(streamVel);
            const float streamFov = g_prevEffFov > 1.f ? g_prevEffFov
                : clampf(g_cfg.fov / clampf(g_cfg.lensZoom, 0.25f, 16.f), 1.f, 170.f);
            g_world.setViewFrustum(playerForward(g_player),
                tanf(streamFov * 0.5f * 3.14159265f / 180.f),
                (float)rt_width() / (float)std::max(1, rt_height()));
        }
        // stream the render window along with the player (all three axes)
        // The apply block below calls syncGPU(true) once for this frame; do
        // not run a second full slide sync here.
        maybeRecenter(false);

        // the maps follow the player: exact absolute position (window origin
        // int64 + local float) for the markers and the resampling checks
        mapTick(g_world,
                (double)g_world.originBlockX() + (double)g_player.pos.x,
                (double)g_world.originBlockY() + (double)g_player.pos.y,
                (double)g_world.originBlockZ() + (double)g_player.pos.z,
                g_player.yaw, dt);

        // apply render-distance changes live
        {
            int rd = (int)g_cfg.renderDistChunks;
            int wx = (int)g_cfg.windowChunksX;
            int wy = (int)g_cfg.windowChunksY;
            int wz = (int)g_cfg.windowChunksZ;
            int cw = (wx > 0 && wy > 0 && wz > 0) ? wx : rd;
            int ch = (wx > 0 && wy > 0 && wz > 0) ? wy : rd;
            int cd = (wx > 0 && wy > 0 && wz > 0) ? wz : rd;
            if (cw != g_world.winChunksX || ch != g_world.winChunksY ||
                cd != g_world.winChunksZ) {
                applyRenderWindow(g_world);
                g_needReset = true;
            }
            if (g_world.poolSlots() != (int)g_cfg.subdivPoolSlots) {
                g_world.setPoolSlots((int)g_cfg.subdivPoolSlots);
                g_needReset = true;
            }
            static uint64_t version=0;
            g_world.setViewPosition(g_player.pos+f3(0,Player::EYE,0));
            // (velocity/frustum were published before maybeRecenter above;
            // setViewPosition only refreshes the exact eye position)
            g_world.setLOD(g_cfg.lodEnabled && g_cfg.farDistChunks>0,(int)g_cfg.lodStartChunks,(int)g_cfg.farDistChunks);
            g_world.syncGPU(true); // slides stream in, a frame slice at a time
            if(version!=g_world.renderVersion()){version=g_world.renderVersion();g_needReset=true;}
        }
        // Drain saved-set snapshots in small slices during idle frames, not
        // as one multi-megabyte synchronous write during fast movement.
        if(g_autosaveSetFlushArmed && !g_world.highSpeedStreaming() &&
           g_world.streamChunkLoads()==0 && g_world.deferredChunkLoads()==0) {
            flushWorldSetsBudgeted(g_world, 1.5);
            if(g_world.touchedSets.empty()) g_autosaveSetFlushArmed = false;
        }

        // temporal filtering (policy from the Renderer tab):
        //  TEMP_CLASSIC - the original scheme:
        //      camera/world change -> hard replace (blend = 1)
        //      static + time flowing -> EMA (blend = 0.12)
        //      static + time paused  -> true accumulation (blend = 1/N)
        //  TEMP_FAST - the new scheme:
        //      camera/world change   -> hard replace (blend = 1)
        //      static, burst phase   -> true accumulation (blend = spp/N)
        //        over the first `render_burst` samples, so the image
        //        converges in a few frames instead of hundreds
        //      static, time flowing  -> small EMA after the burst to keep
        //        tracking the sun (residual noise removed by the denoiser)
        //      static, time paused   -> keep accumulating and FREEZE the
        //        frame once converged (zero noise, zero GPU cost)
        float3 eye = g_player.pos + f3(0, Player::EYE, 0);
        float3 cfwd = playerForward(g_player);
        // A moving view hard-replaces the frame, so the accumulation is thrown
        // away and the extra samples of a high preset buy nothing. Trace one
        // path per pixel while moving (4x cheaper, the denoiser hides the
        // extra noise) and go back to the configured count as soon as the
        // view settles, which is when the samples actually converge.
        const int sppConfigured = g_cfg.renderSamples > 0 ? g_cfg.renderSamples : 1;
        const bool viewMoving = g_needReset ||
            len3(eye - g_prevEye) > 1e-5f || len3(cfwd - g_prevFwd) > 1e-5f;
        const int spp = (g_cfg.adaptiveRes && viewMoving) ? 1 : sppConfigured;
        // exposure / contrast / time-flow / renderer-option changes also
        // invalidate a frozen frame and reset the accumulation
        float exposure = 1.15f * g_cfg.brightness;
        bool timeFlowing = g_cfg.timeSpeed > 0.01f;
        static int previousCloudCache=g_cfg.cloudCache;
        if(previousCloudCache!=g_cfg.cloudCache){previousCloudCache=g_cfg.cloudCache;g_needReset=true;g_frozen=false;}
        static AtmoParams prevAtmoCfg = buildAtmoFromConfig(false);
        static bool prevAtmoInit = false;
        AtmoParams curAtmoCfg = buildAtmoFromConfig(false);
        if (prevAtmoInit && memcmp(&curAtmoCfg, &prevAtmoCfg, sizeof(AtmoParams)) != 0) {
            g_accumSamples = 0; g_frozen = false; g_needReset = true;
        }
        prevAtmoCfg = curAtmoCfg; prevAtmoInit = true;
        bool postChanged=g_prevExposure>=0 &&
            (fabsf(exposure-g_prevExposure)>1e-4f || fabsf(g_cfg.contrast-g_prevContrast)>1e-4f ||
             g_cfg.renderDenoise!=g_prevDenoise || g_cfg.tonemapCurve!=g_prevTonemap ||
             fabsf(g_cfg.denoiseStrength-g_prevDenoiseS)>1e-4f || g_cfg.denoiseRadius!=g_prevDenoiseR);
        if(g_prevExposure>=0 &&
            (timeFlowing!=g_prevTimeFlowing || spp!=g_prevSpp || g_cfg.renderTemporal!=g_prevTemporal ||
             g_cfg.renderBurst!=g_prevBurst || g_cfg.renderFreeze!=g_prevFreeze || g_cfg.renderBounces!=g_prevBounces ||
             g_cfg.shadowsEnabled!=g_prevShadows || g_cfg.giEnabled!=g_prevGi || g_cfg.aoEnabled!=g_prevAo ||
             g_cfg.cloudQuality!=g_prevCloudQ || fabsf(g_cfg.cloudDensity-g_prevCloudDensity)>1e-4f ||
             fabsf(g_cfg.maxAccumFrames-g_prevMaxAccum)>1e-4f)) {
            g_accumSamples=0;g_frozen=false;g_needReset=true;
        }
        g_prevExposure = exposure;
        g_prevContrast = g_cfg.contrast;
        g_prevTimeFlowing = timeFlowing;
        g_prevSpp = spp;
        g_prevDenoise = g_cfg.renderDenoise;
        g_prevTemporal = g_cfg.renderTemporal;
        g_prevBurst = g_cfg.renderBurst;
        g_prevFreeze = g_cfg.renderFreeze;
        g_prevBounces = g_cfg.renderBounces;
        g_prevShadows = g_cfg.shadowsEnabled;
        g_prevGi = g_cfg.giEnabled;
        g_prevAo = g_cfg.aoEnabled;
        g_prevCloudQ = g_cfg.cloudQuality;
        g_prevCloudDensity = g_cfg.cloudDensity;
        g_prevTonemap = g_cfg.tonemapCurve;
        g_prevDenoiseS = g_cfg.denoiseStrength;
        g_prevDenoiseR = g_cfg.denoiseRadius;
        g_prevMaxAccum = g_cfg.maxAccumFrames;
        {
            static int prevDof = -1, prevMotion = -1;
            static float prevAp = -1.f, prevFocus = -1.f, prevShutter = -1.f;
            if (prevDof >= 0 &&
                (prevDof != g_cfg.dofEnabled || prevMotion != g_cfg.motionBlurEnabled ||
                 fabsf(prevAp - g_cfg.dofAperture) > 1e-4f ||
                 fabsf(prevFocus - g_cfg.dofFocus) > 1e-4f ||
                 fabsf(prevShutter - g_cfg.motionBlurShutter) > 1e-4f)) {
                g_accumSamples = 0;
                g_frozen = false;
                g_needReset = true;
            }
            prevDof = g_cfg.dofEnabled;
            prevMotion = g_cfg.motionBlurEnabled;
            prevAp = g_cfg.dofAperture;
            prevFocus = g_cfg.dofFocus;
            prevShutter = g_cfg.motionBlurShutter;
        }
        const bool resetHistory=g_needReset;
        bool moved = g_needReset || len3(eye - g_prevEye) > 1e-5f ||
                     len3(cfwd - g_prevFwd) > 1e-5f;
        // the previous eye/fwd are needed again after the render (the adaptive
        // resolution asks whether THIS frame was a moving one)
        const float3 prevEyeBefore = g_prevEye, prevFwdBefore = g_prevFwd;
        g_prevEye = eye; g_prevFwd = cfwd;
        if (moved) { g_accumSamples = 0; g_frozen = false; }

        float blend;
        // max_accum_frames caps the effective SAMPLE count; once reached the
        // true accumulation stops so the image keeps the 230-frame look. The
        // RNG frame sequence grows independently (FRAME_CAP) so any continued
        // rendering (time flowing / freeze off) always samples NEW patterns
        // instead of re-blending the same one into noise.
        const unsigned maxAccum = (unsigned)g_cfg.maxAccumFrames > 0
                                      ? (unsigned)g_cfg.maxAccumFrames : 1u;
        // This frame's accumulation is capped: its picture is settled, either
        // frozen (time paused) or a small EMA around a converged image (time
        // flowing). The adaptive resolution decides only on such frames.

        if (moved) {
            g_accumFrame = 1;
            g_needReset = false;
            if (g_accumSamples < maxAccum) g_accumSamples += spp;
            blend = 1.f;
        } else if (g_cfg.renderTemporal == TEMP_CLASSIC) {
            // original behaviour: EMA while time flows, 1/N when paused
            if (g_accumFrame < FRAME_CAP) g_accumFrame++;
            if (g_accumSamples < maxAccum) g_accumSamples += spp;
            if (g_cfg.timeSpeed > 0.01f) blend = 0.12f;
            else blend = 1.f / (float)g_accumFrame;
        } else {
            if (g_accumFrame < FRAME_CAP) g_accumFrame++;
            if (g_accumSamples < maxAccum) g_accumSamples += spp;
            if (g_cfg.timeSpeed > 0.01f) {
                bool burst = g_cfg.renderBurst > 0 &&
                             g_accumSamples < (unsigned)g_cfg.renderBurst;
                blend = burst ? (float)spp / (float)g_accumSamples
                              : 0.05f; // EMA tracks the slowly moving sun
                // Time flows, but once the accumulation is capped the picture
                // is settled (a small EMA tracks the sun): that is the frame
                // whose cost describes the view, so report it as converged.
            } else {
                blend = (float)spp / (float)g_accumSamples;
                // The freeze is ONE-WAY per view: g_frozen is only cleared by a
                // new view or a scene edit (the moved branch and the
                // invalidations above), never by a slow frame - so the converged
                // image on screen is exactly the one that stays frozen.
                if (g_cfg.renderFreeze && g_accumSamples >= maxAccum)
                    g_frozen = true; // original: freeze on the settled frame
            }
        }

        // render
        CamParams cam{};
        cam.pos = eye;
        cam.fwd = cfwd;
        cam.right = playerRight(g_player);
        cam.up = norm3(cross3(cam.right, cfwd));
        cam.tanHalfFov = tanf(effFov * 0.5f * 3.14159265f / 180.f);
        cam.aspect = (float)rt_width() / (float)rt_height();
        cam.exposure = exposure;
        cam.contrast = g_cfg.contrast;
        cam.dayTime = (float)g_dayTime;
        cam.animTime = (float)g_animTime;
        cam.blend = blend;
        cam.originX = (float)g_world.originX();
        cam.originY = (float)g_world.originY();
        cam.originZ = (float)g_world.originZ();
        // the eye is below the surface: the path tracer then starts inside
        // the water body and the whole image is attenuated and tinted by it
        cam.underwater = g_player.headUnder ? 1 : 0;
        // Water is built from the DOUBLE window origin: the wave phase is
        // reduced host-side so it stays exact where the float origin would not
        // (see water.h).
        setWaterParams(cam, g_animTime, g_world.originX(), g_world.originZ());
        cam.width = rt_width(); cam.height = rt_height();
        cam.spp = spp;
        cam.denoise = g_cfg.renderDenoise;
        cam.bounces = g_cfg.renderBounces;
        cam.shadows = g_cfg.shadowsEnabled;
        cam.gi = g_cfg.giEnabled;
        cam.ao = g_cfg.aoEnabled;
        cam.cloudQuality = g_cfg.cloudQuality;
        cam.cloudDensity = g_cfg.cloudDensity * g_weather.cloudMul;
        cam.windTime = (float)g_windTime;
        cam.cloudTowers = g_weather.cloudTowers;
        cam.overcast = g_weather.overcast;
        cam.fogDensity = g_weather.fog;
        cam.atmo = buildAtmoFromConfig(true);
        cam.tonemapCurve = g_cfg.tonemapCurve;
        cam.denoiseStrength = g_cfg.denoiseStrength;
        cam.denoiseRadius = g_cfg.denoiseRadius;
        cam.denoiseFalloff = g_cfg.denoiseFalloff;
        cam.denoiseMinStrength = g_cfg.denoiseMinStrength;
        cam.denoiseVarianceGain = g_cfg.denoiseVarianceGain;
        cam.denoiseVarianceMax = g_cfg.denoiseVarianceMax;
        cam.rngSeed = g_cfg.rngSeed;
        cam.frame = g_accumFrame;
        cam.reproject=g_cfg.historyReprojection;cam.resetHistory=resetHistory;cam.cloudCache=g_cfg.cloudCache;
        // Lens effects: thin-lens DOF (manual or auto focus on the center
        // ray) and camera motion blur from the previous rendered pose.
        applyLensEffects(cam, g_world, eye, cfwd, cam.right, cam.up,
                         cam.tanHalfFov, !resetHistory, true);
        const bool lensEffects =
            (cam.aperture > 1e-5f && cam.focusDist > 1e-4f) || cam.shutter > 1e-5f;
        if (g_cfg.cleanMode) {
            // Plan B: one deterministic sample, no history. Probes are read
            // authoritatively (the loading screen warms them), refraction and
            // clouds are deterministic, so this frame is complete as drawn.
            cam.deterministic = 1;
            cam.spp = 1;
            cam.blend = 1.f;
            cam.reproject = 0;
            cam.resetHistory = 1;
            cam.frame = 1;
            cam.cloudCache = 1;
            if (cam.denoiseRadius > 2) cam.denoiseRadius = 2;
            if (lensEffects) {
                // Integrate the lens/shutter stochastically.
                cam.deterministic = 0;
                if (cam.spp < 4) cam.spp = 4;
                cam.denoise = 1;
                if (cam.denoiseRadius < 2) cam.denoiseRadius = 2;
            }
            // The far LOD covers beyond this, so the shorter fine budget does
            // not show as a cutoff; it keeps the frame inside 70 fps.
            rt_set_trace_dist(fminf(g_cfg.traceDist, 160.f));
        }
        if (g_cfg.lowSpec) {
            // The low-spec route wins over every other quality setting: it is
            // a whole pipeline, not one more knob. g_cfg keeps the user's
            // values, so switching it off restores the previous look.
            rt_apply_low_spec(cam);
            rt_set_trace_dist(fminf(g_cfg.traceDist, 160.f));
            { static int once=0; if(once++<2) fprintf(stderr,"GAMEDBG lowspec applied: gi=%d bounces=%d denoise=%d bloom=%f det=%d\n",(int)cam.gi,(int)cam.bounces,(int)cam.denoise,(double)cam.bloom,(int)cam.deterministic); }
        } else if (!g_cfg.cleanMode) {
            // neither mode shortens the budget: give the user's value back
            rt_set_trace_dist(g_cfg.traceDist);
        }
        // How many paths the accumulator effectively averages. The denoiser
        // scales its own strength with it, so the picture keeps getting
        // closer to the truth instead of stopping at the filter bias. The
        // clean-mode branch above may have replaced blend and spp, so this
        // is computed after it.
        cam.accumSamples = rt_effective_samples(cam.blend, (float)cam.spp,
                                                (float)g_accumSamples);
        // the overlay stops the renderer as well (see above)
        const bool rendering = (!g_frozen || g_forceRender) && !suspended;
        if(rendering && !mapFullscreenOpen()){rt_render(cam);g_forceRender=false;}
        else if(postChanged && !suspended)rt_postprocess(cam);

        // ============================== adaptive resolution
        // Runs after the frame: the work time just measured (g_frameWorkMs is
        // the work of THIS frame, sampled at the top of the loop) is the cost
        // of the current view at the current render size, and the freeze
        // state used here is the state of the frame that was just drawn.
        {
            const bool viewMovingNow = resetHistory ||
                len3(eye - prevEyeBefore) > 1e-5f ||
                len3(cfwd - prevFwdBefore) > 1e-5f;
            // clean frames are settled by construction: let the controller
            // measure every one of them, and don't treat camera motion as a
            // cheap sample (the cost does not depend on it any more)
            const float measuredWorkMs = rendering
                ? std::chrono::duration<float>(
                      std::chrono::steady_clock::now() - frameStart).count() * 1000.f
                : 0.f;
            stepAdaptiveResolution(rendering,
                                   g_cfg.cleanMode ? true : g_frozen,
                                   g_cfg.cleanMode ? false : viewMovingNow,
                                   measuredWorkMs, frameDt);
        }

        // display: frame + scene depth + break-debris + voxel outline +
        // placement preview + held-item info + HUD + UI overlay
        // The colour and scene depth of THIS frame. On the host-readback path
        // The serial of the frame on screen belongs to the frame this blit
        // shows. A frozen frame produced no new one, so it keeps the serial
        // of the shot still displayed and both blits can reuse it (the depth
        // skip is what keeps a frozen frame at ~0.05 ms instead of ~4 ms).
        const uint64_t displayedSerial = rt_frame_serial();
        const unsigned char* scenePixels = rt_gl_active()?nullptr:rt_pixels();
        // On the GL-interop path the depth lives in g_pixelBuffers[1] and
        // blitSceneDepth() rasterises it from that PBO. The host path can
        // reuse the last readback even on a frozen frame.
        const float* sceneDepth = rt_gl_active() ? nullptr : rt_depth();
        blitFrame(scenePixels);
        blitSceneDepth(sceneDepth, displayedSerial);
        drawParticles(cam);
        // F1 hides every gameplay overlay: crosshair, outlines, previews,
        // tool overlay, HUD, hotbar, minimap. Menus (pause / options /
        // catalog) and the console stay - they are surfaces the player
        // explicitly opened, and hiding them would strand the input.
        const bool hideUi = g_uiHidden && !uiAnyOverlayOpen() &&
                            !mapFullscreenOpen();
        g_gameUiHidden = hideUi;   // the hotbar/alt column (ui_game.cpp)
        if (!suspended) {
            Pick pk;
            if (!hideUi && worldRaycast(g_world, eye, cfwd, PICK_DIST, pk)) {
                drawVoxelOutline(cam, pk);
                drawPlacementPreview(cam, pk);
            }
            if (!hideUi) drawToolOverlay(cam);
            if (!hideUi) drawCrosshair();
        }
        if (!hideUi) drawToolHud();
        if (g_showHud) drawHud(g_fpsShown);
        if (g_dbgFrame || g_dbgWorld || g_dbgSim) drawDebugPanels();
        uiDraw();
        // the maps + the console draw over the game HUD (each sets up its
        // own ortho space and no-ops when closed); they must not smear over
        // the pause/options menus, which uiDraw just painted
        if (!uiPauseOpen() && !uiOptionsOpen()) {
            if (!hideUi) mapDrawMinimap();
            mapDrawFullscreen();
            consoleDraw();
            if (g_uiToastT > 0.f) drawUiToast();
        }
        g_uiToastT = fmaxf(0.f, g_uiToastT - frameDt);
        if(gameFrameLimit && ++gameFrameCount==gameFrameLimit)captureSmokeFrame();
        else if(smokeLimit&&smokeFrames==smokeLimit)captureSmokeFrame();
        windowPresent();
        prevFrameStart = frameStart;
    }

    if(g_loadWindowTask.valid())g_loadWindowTask.wait();
    mapShutdown();
    consoleShutdown();
    uiShutdown();
    rt_shutdown();
    windowDestroy();
    return 0;
}

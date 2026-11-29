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
//   E item catalog, X clear slot, F3 HUD, 1..9 / wheel select hotbar slot,
//   LMB break, RMB place, T or / command console (mv self X Y Z teleports),
//   Enter fullscreen map, M corner minimap
//
// Persistence:
//   config.cfg             - graphics options + keybinds (saved on change)
//   saves/<scene>/set_*    - per-set chunk snapshots (grow with exploration)
//   saves/<scene>/journal.bin - incremental edit journal
//   saves/<scene>/state.bin   - world/player state
//   saves/<scene>/meta.bin    - scene metadata (name, dates, play time)
//   saves/last.txt            - last opened scene (Continue button)

#include <X11/Xlib.h>
#include <X11/keysym.h>
#if defined(VOXELRT_HAVE_XRANDR)
#include <X11/extensions/Xrandr.h>   // display refresh: the UNLIMITED budget
#endif
#define GL_GLEXT_PROTOTYPES
#include <GL/gl.h>
#include <GL/glx.h>

#include <gmp.h>

#include <array>
#include <vector>
#include <algorithm>
#include <chrono>
#include <thread>
#include <future>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "renderer.h"
#include "materials.h"
#include "water.h"
#include "terrain.h"
#include "rt3/rt3_backend.h"
#include "world.h"
#include "physics.h"
#include "ui.h"
#include "tools.h"
#include "entities.h"
#include "weather.h"
#include "title_intro.h"   // startup title sequence clock
#include "splash.h"         // studio card while the device initialises
#include "config.h"
#include "savegame.h"
#include "particles.h"
#include "fluid.h"
#include "textures.h"
#include "console.h"        // in-game command console (T or /)
#include "mapui.h"          // minimap + fullscreen map (Enter)

namespace {

constexpr int WIN_W = 1280;
constexpr int WIN_H = 720;
constexpr float PICK_DIST = 7.f;

// ------------------------------------------------------------------ globals
Display*   g_dpy = nullptr;
Window     g_win = 0;
GLXContext g_ctx = nullptr;
Cursor     g_invisCursor = 0;
Atom       g_wmDelete;
bool       g_running = true;
bool       g_grabbed = true;
std::array<bool, 65536> g_keys{};

enum AppState { APP_MENU = 0, APP_GAME };
AppState g_app = APP_MENU;

World  g_world;
World  g_menuWorld;      // static demo background behind the main menu
bool   g_menuReady = false;
bool   g_worldReady = false;   // g_world.init() has run (safe to syncGPU)
int    g_appliedGpuMode = 0;
int    g_appliedBackend = 0;   // renderer backend actually in use
int    g_appliedVsync = -1;    // swap interval we last pushed to GLX
float  g_appliedGpuSplit = 0.5f;
double g_menuDayTime = 210.0;
unsigned g_menuAccum = 1;
Player g_player;
ParticleSystem g_particles;
// The water the player places flows: see fluid.h.
FluidSim g_fluid;

unsigned g_accumFrame = 1;
unsigned g_accumSamples = 0; // effective path samples since last camera reset
bool     g_frozen = false;   // converged + time paused: stop re-rendering
bool     g_forceRender = false; // the buffers were just re-allocated (a
                                // resolution change): render once even if
                                // the frame is frozen, otherwise the fresh
                                // (black) buffer would never be filled
bool     g_needReset  = true;
float    g_appliedScale = -1.f;
float    g_adaptiveScale = 1.f; // extra multiplier from adaptive resolution
// adaptive controller state (see stepAdaptiveResolution())
int   g_adaptiveParked = 1;     // idle: the target is re-measured when a new
                                // view starts converging, not every frame
int   g_adaptiveRendered = 1;   // render() was actually called last frame
                                // (a frozen frame must not budget anything)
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
double   g_dayTime = 210.0;   // world clock (s); 600 s per full day at 1X
double   g_playSeconds = 0.0; // total time this world has been open
float    g_sphereRadius = 0.5f; // sphere placement radius (Shift+wheel)
int      g_blockSize = BSIZE_LARGE; // block placement size (Shift+wheel)
float3   g_prevEye { 0, 0, 0 }, g_prevFwd { 0, 0, 0 };
float    g_prevExposure = -1.f; // frozen-frame invalidation
float    g_prevContrast = -1.f;
bool     g_prevTimeFlowing = true;
int      g_prevSpp = -1, g_prevDenoise = -1, g_prevTemporal = -1;
int      g_prevBurst = -1, g_prevFreeze = -1;
int      g_prevBounces = -1, g_prevShadows = -1, g_prevGi = -1, g_prevAo = -1;
int      g_prevCloudQ = -1, g_prevTonemap = -1, g_prevDenoiseR = -1;
float    g_prevCloudDensity = -1.f, g_prevWind = -1.f, g_prevDenoiseS = -1.f;
float    g_prevMaxAccum = -1.f;
bool     g_showHud = false;    // F3 toggles the info overlay
float    g_frameMs = 0.f;      // the real duration of the last frame
double   g_lastSpaceTap = -1.0; // double-tap jump -> toggle fly

// ---- tools (tools.h declares the state)
WeatherSystem g_weather;       // biome-driven weather state machine
int      g_weatherBiome = -1;  // biome id sampled every 0.5 s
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

void applyState(const WorldState& ws) {
    g_playSeconds = ws.playSeconds;
    g_dayTime = ws.dayTime;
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

// ------------------------------------------------------------------ loading
// Scene loading runs as a state machine inside the main loop so a progress
// bar can be shown while the journal replays and the window is uploaded:
//   0 init world + start journal   1 incremental journal replay
//   2 demo build (fresh) + GPU sync 3 hold bar (min display time) + finish
bool   g_loading = false;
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
    g_loadJournal = JournalReader{};
    g_loadPreparing=false;
}

// advance the loading state machine; returns true once the game is entered
bool stepLoading() {
    switch (g_loadStage) {
        case 0: { // init the world + decide demo vs journal replay
            save_set_scene(g_loadScene);
            save_set_last_scene(g_loadScene);
            g_world.init();
            g_particles.clear();
            g_worldReady = true;
            g_world.setWindowChunks((int)g_cfg.renderDistChunks);
            g_world.setViewPosition(g_player.pos+f3(0,Player::EYE,0));
            g_world.setLOD(g_cfg.lodEnabled && g_cfg.farDistChunks>0,(int)g_cfg.lodStartChunks,(int)g_cfg.farDistChunks);
            g_loadNeedDemo = !save_world_exists();
            if (g_loadNeedDemo || !save_journal_begin(g_loadJournal)) {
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
        case 2: { // demo build (fresh world)
            if (g_loadNeedDemo) {
                g_world.buildDemo();
                g_loadNeedDemo = false;
                g_loadProgress = 0.43f;
                return false;
            }
            g_loadProgress = 0.44f;
            g_loadStage = 3;
            g_loadStageStarted = std::chrono::steady_clock::now();
            return false;
        }
        case 3: { // prepare the restored window while the menu keeps rendering
            if(!g_loadPreparing) {
                g_player=Player{};
                g_player.pos=f3(64.f,1.f,90.f);
                g_player.yaw=0.f;g_player.pitch=-.05f;
                WorldState ws;
                if(save_state_load(ws))applyState(ws);
                // Center before preparing to avoid another large rebuild on
                // the first gameplay frame. Only CPU data is touched below.
                maybeRecenter(false);
                g_world.setViewPosition(g_player.pos+f3(0,Player::EYE,0));
                g_world.windowDirty=true;
                g_world.beginFarLOD(); // overlaps the expensive CPU terrain build
                g_loadWindowStarted=std::chrono::steady_clock::now();
                g_loadWindowTask=std::async(std::launch::async,[]{g_world.prepareWindow();});
                g_loadPreparing=true;
                return false;
            }
            if(g_loadWindowTask.wait_for(std::chrono::seconds(0))!=std::future_status::ready) {
                g_loadProgress=.44f+.26f*g_world.preparationProgress();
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
            g_prevExposure = -1.f; // force invalidation-state refresh
            g_lastSpaceTap = -1.0;
            g_prevEye = g_player.pos; g_prevFwd = playerForward(g_player);
            consoleSetOpen(false);   // the new scene starts with clean overlays
            mapSetFullscreen(false);
            mapReset();              // the sampled maps showed the old world
            uiResume();
            g_app = APP_GAME;
            g_loading = false;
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
    cam.windSpeed = g_cfg.windSpeed * g_weather.windMul;
    cam.cloudTowers = g_weather.cloudTowers;
    cam.overcast = g_weather.overcast;
    cam.fogDensity = g_weather.fog;
    cam.tonemapCurve = g_cfg.tonemapCurve;
    cam.denoiseStrength = g_cfg.denoiseStrength;
    cam.denoiseRadius = g_cfg.denoiseRadius;
    cam.rngSeed = g_cfg.rngSeed;
    cam.cloudCache = g_cfg.cloudCache;
    static int frame = 0;
    cam.frame = ++frame;
    setWaterParams(cam, (double)g_dayTime, g_world.originX(), g_world.originZ());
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
    glOrtho(0, WIN_W, 0, WIN_H, -1, 1);
    glMatrixMode(GL_MODELVIEW);  glLoadIdentity();
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    // the world being loaded renders behind (from the far-LOD stage on): a
    // lighter veil lets it show through
    uiHudRect(0.f, 0.f, (float)WIN_W, (float)WIN_H, 0.f, 0.f, 0.f,
              g_loadStage >= 5 ? 0.35f : 0.60f);
    char title[96];
    snprintf(title, sizeof(title), "Loading %s", g_loadScene);
    float tw = (float)uiHudTextW(title, 2.f);
    uiHudText((WIN_W - tw) * 0.5f, WIN_H - 96.f, 2.f, title);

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
    float sBase = fminf((float)WIN_H * 0.36f / ((float)N * 2.42f),
                        (float)WIN_W * 0.40f / ((float)N * 2.45f));
    float sWin = sBase * lerpf2(1.f, (float)N / (float)farSize, zoomT);
    float sFar = sBase * (float)N / (float)farSize; // constant footprint
    float ox = (float)WIN_W * 0.5f, oy = (float)WIN_H * 0.46f;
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
    uiHudText((WIN_W - pw) * 0.5f, bottom - 66.f, 2.f, pct);
    const char* phase =
        g_loadStage == 0 ? "opening scene" :
        g_loadStage == 1 ? "replaying edit journal" :
        g_loadStage == 2 ? "building demo world" :
        g_loadStage == 3 ? "generating window" :
        g_loadStage == 4 ? "uploading to GPU" :
        g_loadStage == 5 ? "building far LOD" :
        g_loadStage == 6 ? "computing lighting" : "ready";
    float lw = (float)uiHudTextW(phase, 1.f);
    glColor4f(0.65f, 0.70f, 0.78f, 1.f);
    uiHudText((WIN_W - lw) * 0.5f, bottom - 98.f, 1.f, phase);
}

void backToMenu() {
    if(g_loading)return; // the preparing world is owned by the load worker
    save_flush(g_world, collectState());
    config_save();
    consoleSetOpen(false);      // overlays never survive a scene switch
    mapSetFullscreen(false);
    mapReset();                 // the sampled maps show the old world
    g_app = APP_MENU;
    uiEnterMenu();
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
using SwapIntervalEXT_t = void (*)(Display*, GLXDrawable, int);
using SwapIntervalMESA_t = int (*)(unsigned int);
using SwapIntervalSGI_t = int (*)(int);

static int g_swapInterval = -1; // -1 = unknown / unsupported

void glxSwapInterval(int interval) {
    if (interval < 0) interval = 0;
    if (g_dpy) {
        if (auto fn = (SwapIntervalEXT_t)glXGetProcAddressARB(
                (const GLubyte*)"glXSwapIntervalEXT")) {
            fn(g_dpy, g_win, interval);
            g_swapInterval = interval;
            return;
        }
        if (auto fn = (SwapIntervalMESA_t)glXGetProcAddressARB(
                (const GLubyte*)"glXSwapIntervalMESA")) {
            fn((unsigned int)interval);
            g_swapInterval = interval;
            return;
        }
        if (auto fn = (SwapIntervalSGI_t)glXGetProcAddressARB(
                (const GLubyte*)"glXSwapIntervalSGI")) {
            fn(interval);
            g_swapInterval = interval;
            return;
        }
    }
    // No swap control available: fall back to the driver default (often
    // vblank synced) and let the frame pacer do its best.
    g_swapInterval = -1;
}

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

bool createWindowGL() {
    g_dpy = XOpenDisplay(nullptr);
    if (!g_dpy) { fprintf(stderr, "cannot open X display\n"); return false; }
    int screen = DefaultScreen(g_dpy);

    int attribs[] = { GLX_RGBA, GLX_DEPTH_SIZE, 24, GLX_DOUBLEBUFFER, None };
    XVisualInfo* vi = glXChooseVisual(g_dpy, screen, attribs);
    if (!vi) { fprintf(stderr, "glXChooseVisual failed\n"); return false; }

    Colormap cmap = XCreateColormap(g_dpy, RootWindow(g_dpy, vi->screen),
                                    vi->visual, AllocNone);
    XSetWindowAttributes swa{};
    swa.colormap = cmap;
    swa.event_mask = ExposureMask | KeyPressMask | KeyReleaseMask |
                     ButtonPressMask | ButtonReleaseMask | PointerMotionMask |
                     StructureNotifyMask;
    g_win = XCreateWindow(g_dpy, RootWindow(g_dpy, vi->screen), 100, 100,
                          WIN_W, WIN_H, 0, vi->depth, InputOutput, vi->visual,
                          CWColormap | CWEventMask, &swa);
    XStoreName(g_dpy, g_win, "V2RT"); // static title: info lives in the HUD

    XSizeHints hints{};
    hints.flags = PMinSize | PMaxSize;
    hints.min_width = hints.max_width = WIN_W;
    hints.min_height = hints.max_height = WIN_H;
    XSetWMNormalHints(g_dpy, g_win, &hints);

    g_wmDelete = XInternAtom(g_dpy, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(g_dpy, g_win, &g_wmDelete, 1);

    g_ctx = glXCreateContext(g_dpy, vi, nullptr, GL_TRUE);
    if (!g_ctx) { fprintf(stderr, "glXCreateContext failed\n"); return false; }
    glXMakeCurrent(g_dpy, g_win, g_ctx);
    glxSwapInterval(0); // start with vsync off: the frame loop owns pacing
    if(!std::getenv("VOXELRT_HIDDEN_WINDOW"))XMapWindow(g_dpy,g_win);

    Pixmap empty = XCreatePixmap(g_dpy, g_win, 1, 1, 1);
    XColor black{};
    g_invisCursor = XCreatePixmapCursor(g_dpy, empty, empty, &black, &black, 0, 0);
    XFreePixmap(g_dpy, empty);
    XFlush(g_dpy);
    return true;
}

void destroyWindowGL() {
    if (g_dpy) {
        XUngrabPointer(g_dpy, CurrentTime);
        if (g_ctx) { glXMakeCurrent(g_dpy, None, nullptr); glXDestroyContext(g_dpy, g_ctx); }
        if (g_win) XDestroyWindow(g_dpy, g_win);
        XCloseDisplay(g_dpy);
        g_dpy = nullptr; g_win = 0; g_ctx = nullptr;
    }
}

// keep the pointer grab in sync with UI overlay state (called every frame)
void ensureGrabState() {
    if(std::getenv("VOXELRT_HIDDEN_WINDOW")){g_grabbed=false;uiSetMouse(-1,-1);return;}
    bool wantFree = uiAnyOverlayOpen() || consoleIsOpen() || mapFullscreenOpen();
    if (wantFree == !g_grabbed) return; // already in the right state
    if (wantFree) {
        XUngrabPointer(g_dpy, CurrentTime);
        XUndefineCursor(g_dpy, g_win);
        g_grabbed = false;
        Window root, child; int rx, ry, wx, wy; unsigned mask;
        XQueryPointer(g_dpy, g_win, &root, &child, &rx, &ry, &wx, &wy, &mask);
        uiSetMouse(wx, wy);
    } else {
        XDefineCursor(g_dpy, g_win, g_invisCursor);
        XGrabPointer(g_dpy, g_win, True,
                     PointerMotionMask | ButtonPressMask | ButtonReleaseMask,
                     GrabModeAsync, GrabModeAsync, g_win, g_invisCursor, CurrentTime);
        XWarpPointer(g_dpy, None, g_win, 0, 0, 0, 0, WIN_W / 2, WIN_H / 2);
        g_grabbed = true;
    }
    XFlush(g_dpy);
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
static void probeDaylightTick(World& w, float dayTime) {
    float dl = daylightOf(dayTime);
    if (g_probeDaylight < 0.f) { g_probeDaylight = dl; return; }
    if (fabsf(dl - g_probeDaylight) > 0.02f) {
        g_probeDaylight = dl;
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
    g_particles.translate(-sx, -sy, -sz); // debris stays in world space
    g_world.winCX = ncx;
    g_world.winCY = ncy;
    g_world.winCZ = ncz;
    g_world.windowDirty = true;
    if(syncGPU)g_world.syncGPU(true); // a recenter slides: stream it in
}

// ------------------------------------------------------------------ HUD
const char* blockSizeName(int s) {
    switch (s) {
        case BSIZE_SMALL:  return "SMALL 0.125";
        case BSIZE_MEDIUM: return "MEDIUM 0.5";
        default:           return "LARGE 1.0";
    }
}

// Top-left overlay (F3): absolute coordinates (GMP infinite precision) plus
// all the info that used to be in the window title.
void drawHud(int fps) {
    // absolute position: window origin (int64, exact) + local offset (float,
    // exactly representable in mpf) -> the sum is exact at ANY distance
    static char l1[256], l2[192], l3[128], l4[128], l5[192];
    static int tick = 0;
    if ((tick++ & 7) == 0) { // refresh text ~8x/s, draw every frame
        // plain C API (no gmpxx): the only GMP dependency is libgmp itself,
        // which the build links dynamically (LGPL, see THIRD_PARTY_NOTICES.md)
        mpf_t ax, ay, az;
        mpf_init(ax); mpf_init(ay); mpf_init(az);
        mpf_set_si(ax, (long)g_world.originBlockX());
        mpf_set_si(ay, (long)g_world.originBlockY());
        mpf_set_si(az, (long)g_world.originBlockZ());
        mpf_t px, py, pz;
        mpf_init(px); mpf_init(py); mpf_init(pz);
        mpf_set_d(px, (double)g_player.pos.x);
        mpf_set_d(py, (double)g_player.pos.y);
        mpf_set_d(pz, (double)g_player.pos.z);
        mpf_add(ax, ax, px);
        mpf_add(ay, ay, py);
        mpf_add(az, az, pz);
        char sx[80], sy[80], sz[80];
        gmp_snprintf(sx, sizeof(sx), "%.2Ff", ax);
        gmp_snprintf(sy, sizeof(sy), "%.2Ff", ay);
        gmp_snprintf(sz, sizeof(sz), "%.2Ff", az);
        mpf_clear(ax); mpf_clear(ay); mpf_clear(az);
        mpf_clear(px); mpf_clear(py); mpf_clear(pz);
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
    uiHudRect(x0 - 6.f, WIN_H - topPad - boxH, (float)maxW + 16.f, boxH,
              0.f, 0.f, 0.f, 0.45f);
    float y = WIN_H - topPad - lineH;
    for (int i = 0; i < 5; ++i) {
        uiHudText(x0, y, scale, lines[i]);
        y -= (float)lineH;
    }
}

// bottom-right overlay: the held item plus the current placement size (blocks)
// or radius (spheres) — the size is what Shift+wheel adjusts
// ------------------------------------------------- adaptive resolution
// The frame budget of the adaptive resolution, in ms. There is one clock:
// the frame cap in force (MAX FPS), or - when it is UNLIMITED - the display
// refresh rate, falling back to 60 Hz. Keeping ~10% of headroom means a
// converged frame has to land strictly inside the budget.
float adaptiveBudgetMs() {
    float hz = 60.f;
    const int cap = g_cfg.maxFps;
    if (cap > 0) {
        if (cap <= 24) hz = 24.f;
        else if (cap <= 30) hz = 30.f;
        else if (cap <= 60) hz = 60.f;
        else if (cap <= 72) hz = 72.f;
        else if (cap <= 90) hz = 90.f;
        else if (cap <= 120) hz = 120.f;
        else               hz = 144.f;
#if defined(VOXELRT_HAVE_XRANDR)
    } else if (g_dpy) {
        // probed on its own connection and cached; the X server owns it
        static int    refresh = -1;
        static double probedAt = -1.0;
        if (refresh < 0 || nowSeconds() - probedAt > 5.0) {
            probedAt = nowSeconds();
            refresh = 0;
            if (Display* d = XOpenDisplay(nullptr)) {
                XRRScreenConfiguration* info = XRRGetScreenInfo(d, DefaultRootWindow(d));
                if (info) { refresh = XRRConfigCurrentRate(info); XRRFreeScreenConfigInfo(info); }
                XCloseDisplay(d);
            }
        }
        hz = (refresh > 20 && refresh <= 480) ? (float)refresh : 60.f;
    }
#endif
    return 1000.f / hz * 0.90f;
}

// ---------------------------------------------------------------------------
// Adaptive resolution controller.
//
// Two properties of this renderer drive the whole design, and ignoring both
// is what made the old controller end up freezing the WORST frame:
//
// 1. A frozen frame renders nothing. Judging "is the frame too slow?" from
//    the wall clock therefore reads an idle frame as free, so the scale was
//    walked back up to 100% right after a frame had frozen (a resize also
//    unfreezes for one frame, and the climb re-converged the image and froze
//    a worst-case frame again). Only a frame that really called the renderer
//    is a cost sample, and a frozen frame never triggers a rescale.
//
// 2. The cost of a RENDERING frame depends on how far the accumulation has
//    progressed: a burst at the configured spp is far more expensive than a
//    settled frame at the same size. The scale is therefore decided only
//    once the view has CONVERGED, never while it is still accumulating - the
//    settled cost is the cost the frozen frame is worth.
//
// The decision itself is in adaptiveStep() below: a converged measurement
// either fits the budget (hold), misses it (step down proportionally, but by
// at least one visible step) or is comfortably inside it (step up by one
// visible step and measure again). The hysteresis band between those two is
// what stops the up/down oscillation around the budget.
//
// The freeze cap: when the accumulation reaches max_accum_samples the frame
// is about to freeze and that picture is what the player keeps looking at.
// If the settled frame is still over budget the controller keeps walking the
// scale down until it fits, so the freeze happens at the best scale that
// actually holds the frame rate - not at the first one that converged.
//
// States:
//   RESUME   waiting for a static view
//   SETTLE   static but still accumulating (cheap early samples): no
//            decisions, keep the current scale
//   MEASURE  converged: compare the settled cost with the budget, decide
//   LOCKED   the settled cost fits: hold the scale (see the hysteresis band)
//   PARKED   nothing left to do until a new view converges
enum { ARS_RESUME = 0, ARS_SETTLE, ARS_MEASURE, ARS_LOCKED, ARS_PARKED };

// One resolution step, as a fraction of the current scale, quantized to the
// 5% grid the RENDER SCALE slider uses. A step below RES_STEP_MIN would be
// invisible on screen and would only add another resize (plus a re-converge)
// for nothing, so a proportional correction is raised to that minimum.
constexpr float RES_STEP_MIN = 0.075f;   // 7.5% of the current scale
constexpr float RES_STEP_MAX = 0.15f;    // 15%
static float adaptiveStepScale(float scale, float ratio) {
    float step = fabsf(ratio - 1.f);
    if (step < RES_STEP_MIN) step = RES_STEP_MIN;
    if (step > RES_STEP_MAX) step = RES_STEP_MAX;
    float next = ratio < 1.f ? scale * (1.f - step) : scale * (1.f + step);
    next = roundf(next * 20.f) / 20.f;
    return next;
}

// ---------------------------------------------------------------------------
// Frame cost model.
//
// The wall clock of a rendered frame is the GPU work PLUS the host side of
// the frame (UI, world streaming, the present/readback). Only the GPU part
// follows the render resolution, and on a fast GPU the host part can be the
// larger one - when it is, NO render scale can reach the budget and walking
// the resolution down only costs the player sharpness. The controller
// therefore estimates
//   cost(scale^2) = a + b * scale^2
// from two settled measurements at two different sizes (each recorded just
// before the corresponding scale change) and only keeps scaling while the
// scale-independent part a leaves the budget reachable. The two-sample fit is
// clamped (a >= 0, 0 <= b <= 1500 ms) so a noisy pair can never produce a
// fantasy model that disables the controller for good.
struct FrameCostModel {
    float a = -1.f;  // scale-independent part (ms); < 0 = not learned yet
    float b = -1.f;  // part proportional to the pixel count (ms)
    float at(float s) const { return a < 0.f ? -1.f : a + b * s * s; }
    // true when even the smallest supported scale cannot reach the budget,
    // i.e. the remaining excess is not something the resolution owns
    bool unreachable(float budget, float lo) const {
        return a >= 0.f && at(lo) > budget * 1.05f;
    }
};
static FrameCostModel g_costModel;
// The measurement window that belongs to one scale: the next settled cost is
// an average of the newest samples (this rejects the odd OS hiccup).
struct CostProbe {
    float scale = -1.f;      // effective scale the window belongs to
    float sum = 0.f;
    int   n = 0;
    float add(float ms) { sum += ms; ++n; return sum / (float)n; }
    void reset(float s) { scale = s; sum = 0.f; n = 0; }
};
static CostProbe g_costProbe;
static float g_costPrevScale = -1.f; // previous size's settled measurements
static float g_costPrevCost = -1.f;  // ... their mean (ms)
// Host-side floor of a settled frame: the smallest settled work time seen
// during this view. That much of the frame does not belong to the render
// resolution, so it has to be taken out before asking whether the resolution
// can still reach the budget.
static float g_costFloor = -1.f;

// mean of the settled samples collected at the current scale
static float windowed(CostProbe& p) { return p.n ? p.sum / (float)p.n : 0.f; }

// Fold one settled measurement into the model. The probe collects the
// measurements of ONE scale; when settled frames at another scale follow,
// the pair of means is the line through both points. Every frame without a
// resize repeats the same (identity) pair, so the model is re-derived from
// the newest data at every settled step instead of being frozen with the
// first noisy pair.
static void costModelSample(float scale, float ms, float budget) {
    if (ms <= 0.f) return;
    // The host floor: no render scale gets a settled frame below it. It is the
    // smallest settled work time this view has shown (with a little timer
    // slack); it does not change when the view only walks the resolution.
    const float floorSample = fmaxf(0.f, ms * 0.95f);
    if (g_costFloor < 0.f || floorSample < g_costFloor) g_costFloor = floorSample;

    if (g_costProbe.scale < 0.f || fabsf(scale - g_costProbe.scale) > 1e-4f) {
        // a new size: the mean of the previous size becomes the first point
        if (g_costProbe.n > 0) {
            g_costPrevScale = g_costProbe.scale;
            g_costPrevCost = windowed(g_costProbe);
        }
        g_costProbe.reset(scale);
    }
    g_costProbe.add(ms);
    if (g_costPrevScale < 0.f || g_costPrevCost <= 0.f) return;
    const float d = scale * scale - g_costPrevScale * g_costPrevScale;
    if (fabsf(d) < 0.02f) return; // the two sizes are too close for a slope
    // The GPU part is what the size changes: the pair's cost difference over
    // the pixel difference is the slope, and subtracting the floor leaves the
    // fixed overhead of the settled frame.
    float b = (windowed(g_costProbe) - g_costPrevCost) / d;
    if (b < 0.f) b = 0.f;        // lowering the resolution cannot cost more
    if (b > 1500.f) b = 1500.f;
    // cost(s) = overhead + b*s^2, with the host floor as the overhead estimate
    const float floorMs = fminf(g_costFloor, budget);
    float a = (g_costPrevCost - floorMs) - b * g_costPrevScale * g_costPrevScale;
    if (a < 0.f) a = 0.f;
    g_costModel.a = a + floorMs;
    g_costModel.b = b;
}

// Pure decision for one converged measurement.
//   est       settled frame cost (ms)
//   budget    frame budget (ms)
//   scale     current effective scale
//   lo, t     clamp range of the effective scale
// returns -1 = hold (inside the band, or nothing left to give), +1 = step up,
//          0 = step down
static int adaptiveStep(float est, float budget, float scale, float lo, float t,
                        float& next) {
    next = scale;
    if (est > budget * 1.05f && scale > lo + 1e-4f) {
        next = adaptiveStepScale(scale, budget / est);
        if (next < lo) next = lo;
        if (next >= scale - 1e-4f) next = scale * (1.f - RES_STEP_MIN);
        return 0;
    }
    if (est < budget * 0.75f && scale < t - 1e-4f) {
        next = adaptiveStepScale(scale, 2.f);
        if (next > t) next = t;
        return 1;
    }
    return -1;
}

// One controller step.
//   rendering   the frame really called the renderer (a frozen one did not)
//   converged   the view's accumulation is capped: this frame is settled
//   viewMoving  the camera / scene changed and this frame restarted things
//   frameMs     work time of THIS frame (0 when it was not rendered)
//
// A frozen frame never renders again, so a freeze that needs a different
// resolution has to happen BEFORE the freeze: the controller coalesces the
// frames of one kind (rendered or not), measures the settled cost right as
// the accumulation caps, decides there, and resizes before the next render.
void stepAdaptiveResolution(bool rendering, bool converged, bool viewMoving,
                            float frameMs) {
    static int   state = ARS_RESUME;
    static float fast = 0.f;        // fast estimate (drops quickly)
    static float ema = 0.f;         // slow estimate (rises slowly)
    static float belowBudget = 0.f; // seconds the locked scale stayed cheap

    g_adaptiveRendered = rendering ? 1 : 0;
    // disabled (or outside gameplay): the manual RESOLUTION MULT is the only
    // control of the internal resolution
    if (!g_cfg.adaptiveRes || g_app != APP_GAME || g_loading) {
        g_adaptiveScale = 1.f;
        g_adaptiveParked = 0;
        state = ARS_RESUME; fast = ema = 0.f; belowBudget = 0.f;
        g_costModel = FrameCostModel{};
        g_costProbe = CostProbe{};
        g_costPrevScale = g_costPrevCost = g_costFloor = -1.f;
        return;
    }

    const float t = fminf(fmaxf(g_cfg.renderScale, 0.35f), 1.5f); // ceiling
    const float lo = fmaxf(0.35f, t * 0.25f);                     // floor
    const float budget = adaptiveBudgetMs();

    if (rendering) {
        // A heavy view renders at several times the settled cost, so the cap
        // has to leave room for it: a hitch, a window slide or a scene edit
        // must not drag the estimate (and the resolution) down.
        const float s = fminf(frameMs, fmaxf(120.f, budget * 4.f));
        if (fast <= 0.f) fast = ema = s;
        fast += (s - fast) * (s > fast ? 0.30f : 0.06f); // drops fast, rises slowly
        ema  += (s - ema)  * (s > ema  ? 0.15f : 0.04f);
    }
    const float est = fmaxf(fast, ema);
    float scale = g_adaptiveScale * t; // effective scale, window-relative
    bool changed = false;

    switch (state) {
        case ARS_PARKED:
            // Only a new view (a scene edit included) brings the controller
            // back. The running clock must not wake it: a settled scene would
            // otherwise drift into a rescale loop while nothing moves.
            if (viewMoving) { state = ARS_RESUME; fast = ema = 0.f; }
            break;
        case ARS_RESUME:
            if (viewMoving) break;
            if (!rendering) break;
            state = converged ? ARS_MEASURE : ARS_SETTLE;
            break;
        case ARS_SETTLE:
            if (viewMoving) { state = ARS_RESUME; break; }
            if (!rendering) break;
            if (converged) state = ARS_MEASURE;
            break;
        case ARS_MEASURE: {
            // The settled cost of a scale is the only figure that may decide;
            // every step is followed by a re-measure at the new size. This
            // frame RENDERED and is settled, so the freeze that follows (if
            // any is armed) is still ahead of us: a scale change here is safe.
            if (viewMoving) { state = ARS_RESUME; break; }
            if (!rendering) break;
            if (!converged) break;
            costModelSample(scale, est, budget);
            // The scale-independent overhead alone exceeds the budget: no step
            // can reach it, so stop instead of paying for resizes (and a
            // re-converge) that cannot help.
            if (g_costModel.unreachable(budget, lo)) {
                belowBudget = 0.f;
                state = ARS_LOCKED;
                break;
            }
            float next = scale;
            const int dir = adaptiveStep(est, budget, scale, lo, t, next);
            if (dir != -1) {
                scale = next;
                changed = true;
                // after a step, wait for the settled frames at the new size
                state = ARS_MEASURE;
                break;
            }
            // fits (or nothing left to give): this is the freeze scale
            belowBudget = 0.f;
            state = ARS_LOCKED;
            break;
        }
        case ARS_LOCKED:
            if (viewMoving) { state = ARS_RESUME; break; }
            if (!converged) { state = ARS_RESUME; break; }
            if (!rendering) break;
            if (est > budget * 1.10f) {
                // Still over budget (the scene or the preset changed): correct
                // the scale, then settle on the new one.
                belowBudget = 0.f;
                float next = adaptiveStepScale(scale, budget / est);
                if (next < lo) next = lo;
                if (next < scale - 1e-4f) { scale = next; changed = true; state = ARS_MEASURE; }
                break;
            }
            if (est < budget * 0.75f && scale < t - 1e-4f &&
                !g_costModel.unreachable(budget, lo)) {
                // clear headroom: one step up after it has persisted a second
                belowBudget += 1.f / 60.f;
                if (belowBudget >= 1.f) {
                    belowBudget = 0.f;
                    float next = adaptiveStepScale(scale, 2.f);
                    if (next > t) next = t;
                    if (next > scale + 1e-4f) { scale = next; changed = true; state = ARS_MEASURE; }
                }
            } else {
                belowBudget = 0.f;
                // settled, inside the band and no step pending: park
                state = ARS_PARKED;
            }
            break;
    }

    if (changed) g_adaptiveScale = (scale >= t - 1e-4f) ? 1.f : scale / t;
    g_adaptiveParked = (state == ARS_PARKED) ? 1 : 0;

}

// Test hook: replay a scripted timeline through the controller state machine.
// Each entry is one frame: {rendered, converged, moving, frameMs}. Returns the
// adaptive scale after the last frame, or -1 when it ever went out of the
// clamp range (a walk outside [0.35, 1] is always a bug). Lives in the same
// translation unit because the controller's state is file-local.
float adaptiveSimulate(const int* rendered, const int* converged,
                       const int* moving, const float* frameMs, int frames) {
    const int savedDisabled = g_cfg.adaptiveRes;
    const int savedApp = g_app;
    // reset the file-local controller state through the public interface
    g_cfg.adaptiveRes = 0; g_app = APP_MENU; stepAdaptiveResolution(true, false, false, 0.f);
    g_cfg.adaptiveRes = 1; g_app = APP_GAME;
    float out = 1.f;
    for (int i = 0; i < frames; ++i) {
        stepAdaptiveResolution(rendered[i] != 0, converged[i] != 0, moving[i] != 0,
                               frameMs[i]);
        out = g_adaptiveScale;
        if (out < 0.3499f || out > 1.0001f) { out = -1.f; break; }
    }
    g_cfg.adaptiveRes = savedDisabled ? 1 : 0;
    g_app = (AppState)savedApp;
    return out;
}

// ------------------------------------------------------------------ editing
void worldEdited() {
    g_world.syncGPU();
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
            if (m == MAT_WATER && g_world.isWaterSource(ax, ay, az)) {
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
        PlaceTarget t;
        blockPlaceTarget(pk, g_blockSize, t);
        if (canPlaceBlock(t, g_blockSize)) {
            if (g_blockSize == BSIZE_LARGE) {
                changed = g_world.setLargeLocal(t.tx, t.ty, t.tz, item->mat);
                if (changed) {
                    const int64_t ax = g_world.originBlockX() + t.tx;
                    const int64_t ay = g_world.originBlockY() + t.ty;
                    const int64_t az = g_world.originBlockZ() + t.tz;
                    save_journal_large(ax, ay, az, item->mat);
                    // water the player places is a source for the fluid
                    // simulation: it flows and it never runs dry
                    if (item->mat == MAT_WATER) {
                        g_world.addWaterSourceAbs(ax, ay, az);
                        save_journal_water_source(ax, ay, az, true);
                        g_fluid.invalidateSources();
                    }
                }
            } else if (g_blockSize == BSIZE_MEDIUM) {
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
    uint8_t mat = g_paintHeld == 2 ? MAT_EMPTY
                : (item && item->shape != SHAPE_SPHERE ? item->mat : MAT_EMPTY);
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
    // the body under the crosshair: grab it
    int idx = entityAtCell(
        g_world.originBlockX() * SUB_SCALE + (int)(pk.px * SUB_SCALE),
        g_world.originBlockY() * SUB_SCALE + (int)(pk.py * SUB_SCALE),
        g_world.originBlockZ() * SUB_SCALE + (int)(pk.pz * SUB_SCALE));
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
    int idx = entityPhysicalize(g_world, g_sel);
    if (idx >= 0) {
        g_grabBody = -1;
        g_sel.active = false;
    }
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
        if (g_world.voxelAtSmall(sx, sy, sz) != MAT_EMPTY) continue; // indoors
        if (snow)
            g_particles.spawn(f3(x, y, z),
                              f3(windX * 0.4f + ((rand() & 7) - 3) * 0.12f,
                                 -1.6f, windZ * 0.4f + ((rand() & 7) - 3) * 0.12f),
                              f3(0.92f, 0.94f, 0.98f), 0.09f, 7.f, false);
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
bool keyDown(KeySym ks) { return ks < (KeySym)g_keys.size() && g_keys[ks]; }

double nowSeconds() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

void handleKey(KeySym ks, bool down) {
    if (ks < (KeySym)g_keys.size()) g_keys[ks] = down;

    // Alt (hold) lifts the inventory column above the selected hotbar slot;
    // the wheel walks the cursor and the release swaps (see ui_game.cpp).
    // The RELEASE has to be handled here, before the "key up is ignored"
    // shortcut below: otherwise the column stays open forever and, worse,
    // the open column keeps swallowing every mouse click in the game.
    if (ks == XK_Alt_L || ks == XK_Alt_R) { uiAltHold(down); return; }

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
    if (ks == XK_Escape) {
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

    if (ks == XK_F2) {
        std::vector<unsigned char> pixels((size_t)WIN_W * WIN_H * 3);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, WIN_W, WIN_H, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
        if (system("mkdir -p screenshots") != 0) {}
        time_t now = time(nullptr);
        struct tm tmNow{};
        localtime_r(&now, &tmNow);
        char path[128];
        snprintf(path, sizeof(path), "screenshots/screenshot_%04d%02d%02d_%02d%02d%02d.ppm",
                 tmNow.tm_year + 1900, tmNow.tm_mon + 1, tmNow.tm_mday,
                 tmNow.tm_hour, tmNow.tm_min, tmNow.tm_sec);
        if (FILE* f = fopen(path, "wb")) {
            fprintf(f, "P6\n%d %d\n255\n", WIN_W, WIN_H);
            for (int y = WIN_H - 1; y >= 0; --y)
                fwrite(pixels.data() + (size_t)y * WIN_W * 3, 1, WIN_W * 3, f);
            fclose(f);
            fprintf(stderr, "screenshot saved: %s\n", path);
        }
        return;
    }
    if (ks == XK_F3) { g_showHud = !g_showHud; return; }
    if (ks >= XK_1 && ks <= XK_9) { uiSelectSlot((int)(ks - XK_1)); return; }
    if (ks == (KeySym)g_cfg.bind[ACT_CATALOG])   { uiSetMenuOpen(!uiMenuOpen()); return; }
    if (ks == (KeySym)g_cfg.bind[ACT_CLEARSLOT]) { uiClearSlot(); return; }

    // ---- tools (game keys)
    if (ks == (KeySym)g_cfg.bind[ACT_TOOL]) {
        g_tool = (g_tool + 1) % TOOL_COUNT;
        return;
    }
    if (g_tool == TOOL_BRUSH && (ks == XK_b || ks == XK_B)) {
        g_brushKind = 1 - g_brushKind;
        return;
    }
    if (g_tool == TOOL_DEFINE && (ks == XK_b || ks == XK_B)) {
        g_defineKind = 1 - g_defineKind;
        return;
    }
    if (g_tool == TOOL_DEFINE && g_defineKind == DEFINE_CURSOR && g_sel.active) {
        // the transform chords, mirroring the Python SDK's ops. Single keys
        // act immediately; an axis key right after R/M applies to that axis.
        if (g_selChord == 'r' || g_selChord == 'm') {
            int axis = ks == XK_x ? 0 : ks == XK_y ? 1 : ks == XK_z ? 2 : -1;
            if (axis >= 0) {
                if (g_selChord == 'r') selectionTransform(g_world, SEL_ROTATE, axis, 1);
                else                   selectionTransform(g_world, SEL_MIRROR, axis);
                g_selChord = 0;
                return;
            }
            g_selChord = 0; // any other key cancels the chord
        }
        if (ks == XK_r || ks == XK_R) { g_selChord = 'r'; return; }
        if (ks == XK_m || ks == XK_M) { g_selChord = 'm'; return; }
        if (ks == XK_g || ks == XK_G) { // nudge one cell towards the crosshair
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
        if (ks == XK_s || ks == XK_S) { selectionTransform(g_world, SEL_SCALE, 0,0,0, 2); return; }
        if (ks == XK_p || ks == XK_P) { selectionTransform(g_world, SEL_STAMP); return; }
        if (ks == XK_Delete || ks == XK_BackSpace) {
            selectionTransform(g_world, SEL_FILL, 0,0,0, MAT_EMPTY);
            return;
        }
        if (ks == XK_Escape) { g_sel.active = false; return; }
    }

    // console + maps: T or / opens the console, Enter toggles the fullscreen
    // map, M toggles the corner minimap. After the define-tool chords so the
    // tool's M (mirror) keeps priority there, before the jump double-tap.
    if (!uiAnyOverlayOpen()) {
        if (ks == XK_t || ks == XK_T) { consoleSetOpen(true); return; }
        if (ks == XK_slash) {
            consoleSetOpen(true);
            consoleTextKey((int)XK_slash, "/");   // prefill the prompt
            return;
        }
        if (ks == XK_Return || ks == XK_KP_Enter) { mapSetFullscreen(true); return; }
        if ((ks == XK_m || ks == XK_M) && g_tool != TOOL_DEFINE) {
            mapToggleMinimap();
            return;
        }
    }

    // double-tap JUMP (Space by default) toggles fly mode
    if (ks == (KeySym)g_cfg.bind[ACT_JUMP]) {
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
    while (XPending(g_dpy)) {
        XEvent ev;
        XNextEvent(g_dpy, &ev);
        switch (ev.type) {
            case KeyPress: {
                KeySym ks = XLookupKeysym(&ev.xkey, 0);
                // text fields (scene names) get shift-aware ASCII
                char tbuf[32];
                KeySym ks2;
                int tlen = XLookupString(&ev.xkey, tbuf, (int)sizeof(tbuf) - 1,
                                         &ks2, nullptr);
                if (tlen <= 0) tbuf[0] = 0;
                else           tbuf[tlen] = 0;
                // the console owns the keyboard while it is open
                if (consoleIsOpen()) {
                    consoleTextKey((int)ks, tlen > 0 ? tbuf : nullptr);
                    break;
                }
                if (uiTextKey((int)ks, tlen > 0 ? tbuf : nullptr)) break;
                handleKey(ks, true);
                break;
            }
            case KeyRelease: {
                if (XPending(g_dpy)) {
                    XEvent next;
                    XPeekEvent(g_dpy, &next);
                    if (next.type == KeyPress &&
                        next.xkey.time == ev.xkey.time &&
                        next.xkey.keycode == ev.xkey.keycode) {
                        XNextEvent(g_dpy, &next); // discard auto-repeat pair
                        break;
                    }
                }
                KeySym ks = XLookupKeysym(&ev.xkey, 0);
                handleKey(ks, false);
                break;
            }
            case ButtonPress: {
                // the fullscreen map: LMB pans, the wheel zooms
                if (mapFullscreenOpen()) {
                    if (ev.xbutton.button == Button1)
                        mapClick(ev.xbutton.x, ev.xbutton.y);
                    else if (ev.xbutton.button == Button4) mapWheel(1);
                    else if (ev.xbutton.button == Button5) mapWheel(-1);
                    break;
                }
                if (consoleIsOpen()) break;  // clicks do nothing while typing
                if (ev.xbutton.button == Button1) uiClick(ev.xbutton.x, ev.xbutton.y);
                bool gameKeys = g_app == APP_GAME && !uiPauseOpen() &&
                                !uiOptionsOpen() && !uiMenuMode();
                bool zoomB = gameKeys && keyDown((KeySym)g_cfg.bind[ACT_ZOOM]);
                bool shiftB = keyDown(XK_Shift_L) || keyDown(XK_Shift_R);
                const Item* selItem = uiSelectedItem();
                bool sphereSel = selItem && selItem->shape == SHAPE_SPHERE;
                bool blockSel = selItem && selItem->shape != SHAPE_SPHERE;
                // wheel priority: Shift+wheel = sphere radius (when a sphere
                // item is selected) or block size (when a block item is
                // selected) > zoom-wheel > hotbar cycle
                if (ev.xbutton.button == Button4) {
                    // the Alt column owns the wheel while it is open
                    if (gameKeys && uiInvPeek()) { uiInvNav(1); break; }
                    if (gameKeys && shiftB && sphereSel)
                        g_sphereRadius = fminf(2.0f, g_sphereRadius * 1.1f);
                    else if (gameKeys && shiftB && blockSel)
                        g_blockSize = (g_blockSize + 1) % 3; // up = larger
                    else if (zoomB) g_zoomLevel = fmaxf(0.06f, g_zoomLevel / 1.2f);
                    else if (uiOptionsOpen()) uiOptionsScroll(1);
                    else if (uiMenuOpen()) uiCatalogScroll(-1);
                    else if (gameKeys) uiCycleSlot(-1);
                    break;
                }
                if (ev.xbutton.button == Button5) {
                    // the Alt column owns the wheel while it is open
                    if (gameKeys && uiInvPeek()) { uiInvNav(-1); break; }
                    if (gameKeys && shiftB && sphereSel)
                        g_sphereRadius = fmaxf(0.125f, g_sphereRadius / 1.1f);
                    else if (gameKeys && shiftB && blockSel)
                        g_blockSize = (g_blockSize + 2) % 3; // down = smaller
                    else if (zoomB) g_zoomLevel = fminf(0.8f, g_zoomLevel * 1.2f);
                    else if (uiOptionsOpen()) uiOptionsScroll(-1);
                    else if (uiMenuOpen()) uiCatalogScroll(1);
                    else if (gameKeys) uiCycleSlot(1);
                    break;
                }
                if (uiAnyOverlayOpen()) break; // overlays swallow game clicks
                if (gameKeys && uiInvPeek()) break; // the Alt column owns them
                if (ev.xbutton.button == Button1) {
                    if (gameKeys && g_app == APP_GAME) {
                        if (g_tool == TOOL_BRUSH)  { g_paintHeld = 1; brushTick(); }
                        else if (g_tool == TOOL_DEFINE && g_defineKind == DEFINE_CURSOR)
                            selDragPress();
                        else if (g_tool == TOOL_DEFINE && g_defineKind == DEFINE_HAND)
                            handGrabPress();
                        else doBreak();
                    } else doBreak();
                }
                else if (ev.xbutton.button == Button3) {
                    if (gameKeys && g_app == APP_GAME) {
                        if (g_tool == TOOL_BRUSH) { g_paintHeld = 2; brushTick(); }
                        else if (g_tool == TOOL_DEFINE && g_defineKind == DEFINE_HAND)
                            handPhysicalize();
                        else doPlace();
                    } else doPlace();
                }
                break;
            }
            case ButtonRelease:
                if (mapFullscreenOpen()) {
                    mapRelease(ev.xbutton.x, ev.xbutton.y);
                    break;
                }
                if (ev.xbutton.button == Button1) {
                    uiMouseUp(ev.xbutton.x, ev.xbutton.y);
                    g_selDragging = false;
                    if (g_paintHeld == 1) g_paintHeld = 0;
                    // the hand tool drops the body it holds (a press that
                    // did not move the mouse is a tap: it shoves instead)
                    if (g_tool == TOOL_DEFINE && g_defineKind == DEFINE_HAND)
                        handGrabRelease();
                }
                if (ev.xbutton.button == Button3 && g_paintHeld == 2) g_paintHeld = 0;
                break;
            case MotionNotify:
                uiSetMouse(ev.xmotion.x, ev.xmotion.y);
                if (mapFullscreenOpen()) mapMotion(ev.xmotion.x, ev.xmotion.y);
                break;
            case FocusOut: {
                // The window lost the focus: X sends no key release for the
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
            case ClientMessage:
                if ((Atom)ev.xclient.data.l[0] == g_wmDelete) {
                    if (g_app == APP_GAME) save_flush(g_world, collectState());
                    config_save();
                    g_running = false;
                }
                break;
            default: break;
        }
    }
}

void pollMouse(float& dxOut, float& dyOut) {
    if(std::getenv("VOXELRT_HIDDEN_WINDOW")){
        dxOut=dyOut=0.f;return; // no phantom pointer motion in GL smoke tests
    }
    Window root, child;
    int rx, ry, wx, wy;
    unsigned mask;
    XQueryPointer(g_dpy, g_win, &root, &child, &rx, &ry, &wx, &wy, &mask);
    dxOut = (float)(wx - WIN_W / 2);
    dyOut = (float)(wy - WIN_H / 2);
    if (wx != WIN_W / 2 || wy != WIN_H / 2)
        XWarpPointer(g_dpy, None, g_win, 0, 0, 0, 0, WIN_W / 2, WIN_H / 2);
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
    glViewport(0, 0, WIN_W, WIN_H);
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glGenTextures(1, &g_tex);
    glBindTexture(GL_TEXTURE_2D, g_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    ensureTexture(rw, rh);
}

void captureSmokeFrame() {
    const char* path=std::getenv("VOXELRT_SMOKE_OUTPUT");if(!path)return;
    std::vector<unsigned char> pixels((size_t)WIN_W*WIN_H*3);
    glPixelStorei(GL_PACK_ALIGNMENT,1);glReadPixels(0,0,WIN_W,WIN_H,GL_RGB,GL_UNSIGNED_BYTE,pixels.data());
    FILE* file=fopen(path,"wb");if(!file){perror(path);return;}
    fprintf(file,"P6\n%d %d\n255\n",WIN_W,WIN_H);
    for(int y=WIN_H-1;y>=0;--y)fwrite(pixels.data()+(size_t)y*WIN_W*3,1,WIN_W*3,file);
    fclose(file);fprintf(stderr,"smoke: GL capture %s\n",path);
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
    glClearDepth(1.0);
    glClear(GL_DEPTH_BUFFER_BIT);
    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    glOrtho(0, WIN_W, 0, WIN_H, -1, 1);
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPushAttrib(GL_ENABLE_BIT | GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);
    glDepthMask(GL_TRUE);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glPixelZoom((float)WIN_W / rt_width(), (float)WIN_H / rt_height());
    glRasterPos2i(0, 0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER,g_pixelBuffers[1]);
    // A frame that rendered nothing (a frozen one) leaves the scene depth
    // exactly as it was. Re-uploading and re-rasterising it costs ~2.5 ms of
    // every idle frame for a picture pixel-for-pixel identical to the one
    // already in the depth attachment, so it is skipped when nothing changed.
    if (depthSerial != g_depthBlitSerial) {
        if (depth && !rt_gl_active() && g_depthUploadSerial != depthSerial) {
            glBufferSubData(GL_PIXEL_UNPACK_BUFFER,0,(size_t)rt_width()*rt_height()*sizeof(float),depth);
            g_depthUploadSerial=depthSerial;
        }
        glDrawPixels(rt_width(),rt_height(),GL_DEPTH_COMPONENT,GL_FLOAT,nullptr);
        g_depthBlitSerial = depthSerial;
    }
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
        if (xp || ym) { glVertex3f(maxx,miny,maxz); glVertex3f(maxx,miny,maxz); }
        if (xp || yp) { glVertex3f(maxx,maxy,maxz); glVertex3f(maxx,maxy,maxz); }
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
        float shadow = 1.f;
        if (L.sunI > 0.02f) {
            Pick pk;
            float3 o = pt.pos + L.sunDir * 0.1f + f3(0, 0.05f, 0);
            if (worldRaycast(g_world, o, L.sunDir, 64.f, pk)) shadow = 0.f;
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
    glOrtho(0, WIN_W, 0, WIN_H, -1, 1);
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    glDisable(GL_TEXTURE_2D);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    float cx = WIN_W * 0.5f, cy = WIN_H * 0.5f;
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
    glOrtho(0, WIN_W, 0, WIN_H, -1, 1);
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
    float x0 = (float)WIN_W - boxW - 8.f, y0 = 8.f;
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
    cam.tanHalfFov = tanf(g_cfg.fov * 0.5f * 3.14159265f / 180.f);
    cam.aspect = (float)rt_width() / (float)rt_height();
    cam.exposure = 1.15f * g_cfg.brightness;
    cam.contrast = g_cfg.contrast;
    cam.dayTime = (float)g_menuDayTime;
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
    cam.windSpeed = g_cfg.windSpeed;
    cam.tonemapCurve = g_cfg.tonemapCurve;
    cam.denoiseStrength = g_cfg.denoiseStrength;
    cam.denoiseRadius = g_cfg.denoiseRadius;
    cam.rngSeed = g_cfg.rngSeed;
    cam.cloudCache=g_cfg.cloudCache;
    cam.frame = g_menuAccum;
    if (g_menuAccum < FRAME_CAP) g_menuAccum++; // keep RNG patterns fresh
    rt_render(cam);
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

// Test hook: replay a scripted timeline through the controller state machine.
// Each entry is one frame: {rendered, converged, moving, frameMs}. Returns the
// adaptive scale after the last frame, or -1 when it ever went out of the
// clamp range (a walk outside [0.35, 1] is always a bug). Lives in the same
// translation unit because the controller's state is file-local.
float adaptiveSimulate(const int* rendered, const int* converged,
                       const int* moving, const float* frameMs, int frames) {
    const int savedDisabled = g_cfg.adaptiveRes;
    const int savedApp = g_app;
    // reset the file-local controller state through the public interface
    g_cfg.adaptiveRes = 0; g_app = APP_MENU; stepAdaptiveResolution(true, false, false, 0.f);
    g_cfg.adaptiveRes = 1; g_app = APP_GAME;
    float out = 1.f;
    for (int i = 0; i < frames; ++i) {
        stepAdaptiveResolution(rendered[i] != 0, converged[i] != 0, moving[i] != 0,
                               frameMs[i]);
        out = g_adaptiveScale;
        if (out < 0.3499f || out > 1.0001f) { out = -1.f; break; }
    }
    g_cfg.adaptiveRes = savedDisabled ? 1 : 0;
    g_app = (AppState)savedApp;
    return out;
}


// ------------------------------------------------------------------ main
// VOXELRT_TEST_MAIN lets a unit test link this file for the adaptive
// controller and supply its own entry point (see src/test_adaptive.cpp).
#if defined(VOXELRT_TEST_MAIN)
#define VOXELRT_MAIN voxelrt_main_unused
#else
#define VOXELRT_MAIN main
#endif
int VOXELRT_MAIN() {
    mpf_set_default_prec(256); // GMP: 256-bit mantissa absolute coordinates
    config_load();
    rt_set_pool_slots((int)g_cfg.subdivPoolSlots); // sub-grid pool capacity
    rt_enable_light_cache(g_cfg.lightCache != 0);  // stable-light cache toggle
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

    if (!createWindowGL()) return 1;
    const float startScale = g_cfg.adaptiveRes ? g_cfg.renderScale : g_cfg.resMultiplier;
    int rw = (int)(WIN_W * startScale);
    int rh = (int)(WIN_H * startScale);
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
    glxSwapInterval(1);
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
        glXSwapBuffers(g_dpy, g_win);
        ++splashFrames;
    };
    {
        const double fadeT0 = nowSeconds();
        for (;;) {
            const float t = (float)(nowSeconds() - fadeT0);
            splashClock(t, 0.f);
            processEvents();          // so a close click still works
            if (t >= 0.85f) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
        }
    }
    if (!g_running) return 1;
    const double splashT0 = nowSeconds();
    if (!rt_init(rw, rh)) { fprintf(stderr, "rt_init failed\n"); return 1; }
    fprintf(stderr,"renderer: backend %s, %d GPU(s)\n",
            rt_backend()==RT_BACKEND_OPTIX?"OptiX":(rt_backend()==RT_BACKEND_RT3?"RT3":"CUDA DDA"),
            rt_gpu_mode()==2?2:1);
    initGL(rw, rh);
    // keep the card on screen through the slow CPU work, with its sweep
    // running: a frozen splash reads as a hang
    auto splashPump = [&](float close) {
        splashClock((float)(nowSeconds() - splashT0), close);
        processEvents();          // so a close click still works while we load
    };
    splashPump(0.f);
    tex_load_all();               // textures -> materials for the catalog
    splashPump(0.f);
    uiInit(WIN_W, WIN_H);
    consoleInit();
    mapInit(WIN_W, WIN_H);
    tex_upload_gpu();             // upload the texture table to every device
    splashPump(0.f);

    // start in the main menu over the demo background. The startup title
    // sequence plays once here: words -> V2RT -> menu title, and only then
    // do the buttons and the hints appear.
    ensureMenuWorld();
    uiEnterMenu();
    titleIntroStart();

    // ---- the card's contract: at least SPLASH_MIN seconds on screen and a
    // real dissolve out, however fast the device happened to start up
    {
        constexpr double SPLASH_MIN = 4.0;      // minimum time on screen
        constexpr double FADE_OUT   = 0.75;     // the dissolve itself
        const double t0 = nowSeconds();
        while (nowSeconds() - splashT0 < SPLASH_MIN) {
            splashPump(0.f);
            std::this_thread::sleep_for(std::chrono::milliseconds(9));
            processEvents();
        }
        const double fadeStart = nowSeconds();
        (void)t0;
        for (;;) {
            const double p = (nowSeconds() - fadeStart) / FADE_OUT;
            if (p >= 1.0) { splashPump(1.f); break; }
            splashPump((float)p);
            std::this_thread::sleep_for(std::chrono::milliseconds(9));
            processEvents();
        }
    }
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
    glxSwapInterval(g_cfg.vsync ? 1 : 0);
    // VOXELRT_SMOKE_UI=options|graphics|renderer|... opens that screen right
    // after start, so smoke runs can capture the UI without input.
    if (const char* sui = std::getenv("VOXELRT_SMOKE_UI")) {
        if (!strcmp(sui, "options") || !strcmp(sui, "graphics") ||
            !strcmp(sui, "renderer") || !strcmp(sui, "overlay") ||
            !strcmp(sui, "infra") || !strcmp(sui, "keybind") ||
            !strcmp(sui, "legal")) {
            uiShowOptions();
            // tab order: 0 Graphics, 1 Overlay, 2 Renderer, 3 Infra, 4 Keybind
            if (!strcmp(sui, "overlay"))  uiOptionsTab(1);
            if (!strcmp(sui, "renderer")) uiOptionsTab(2);
            if (!strcmp(sui, "infra"))    uiOptionsTab(3);
            if (!strcmp(sui, "keybind"))  uiOptionsTab(4);
            if (!strcmp(sui, "legal"))    uiOptionsTab(5);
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
    int fpsCount = 0, fpsShown = 0;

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
        paceFrame(prevFrameStart, uiBlocking ? 60 : g_cfg.maxFps);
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
        if (fpsAccum >= 0.5) { fpsShown = (int)(fpsCount / fpsAccum); fpsAccum = 0; fpsCount = 0; }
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

        if (g_app == APP_GAME) {
            // advance the day/night clock + total open time
            g_dayTime += dt * g_cfg.timeSpeed;
            if (g_dayTime >= 600.0) g_dayTime -= 600.0;
            g_playSeconds += dt;
            probeDaylightTick(g_world, g_dayTime);   // stable-light invalidation

            // incremental autosave every 3 s
            saveAccum += dt;
            if (saveAccum >= 3.0) { saveAccum = 0; save_flush(g_world, collectState()); }
        } else {
            // menu background clock (always alive, at least 4X)
            g_menuDayTime += dt * (g_cfg.timeSpeed > 0.01f ? g_cfg.timeSpeed : 4.0f);
            probeDaylightTick(g_menuWorld, (float)g_menuDayTime);
            if (g_menuDayTime >= 600.0) g_menuDayTime -= 600.0;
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
        if (fabsf(wantScale - g_appliedScale) > 1e-4f) {
            g_appliedScale = wantScale;
            int nrw = (int)(WIN_W * g_appliedScale);
            int nrh = (int)(WIN_H * g_appliedScale);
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
            glxSwapInterval(g_cfg.vsync ? 1 : 0);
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
                renderMenuFrame();
                blitFrame(rt_gl_active()?nullptr:rt_pixels());
                stepLoading();
                drawLoadingScreen();
            }
            if(smokeLimit&&smokeFrames==smokeLimit)captureSmokeFrame();
            glXSwapBuffers(g_dpy,g_win);
            prevFrameStart = frameStart;
            continue;
        }

        // ============================== main menu frame
        if (g_app == APP_MENU) {
            titleIntroUpdate(dt);
            renderMenuFrame();
            blitFrame(rt_gl_active()?nullptr:rt_pixels());
            uiDraw();
            if(smokeLimit&&smokeFrames==smokeLimit)captureSmokeFrame();
            glXSwapBuffers(g_dpy,g_win);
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
                    consoleTextKey(XK_Return, nullptr);
                    consoleSetOpen(false);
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
                        keyDown((KeySym)g_cfg.bind[ACT_ZOOM]);
        float zoomTarget = zoomHeld ? g_zoomLevel : 1.f;
        g_zoom += (zoomTarget - g_zoom) * fminf(dt * 12.f, 1.f);
        if (fabsf(g_zoom - zoomTarget) < 0.002f) g_zoom = zoomTarget;
        float effFov = g_cfg.fov * g_zoom;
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
        const float sens = 0.0023f * g_zoom;
        g_player.yaw   += mdx * sens;
        g_player.pitch -= mdy * sens;
        g_player.pitch = clampf(g_player.pitch, -1.55f, 1.55f);

        if (!suspended) {
            // movement input (keybind-driven)
            g_player.waterInput = 0.f;   // the swim intent is per frame
            float3 fwd   = playerForward(g_player);
            float3 right = playerRight(g_player);
            float speed  = keyDown((KeySym)g_cfg.bind[ACT_SPRINT]) ? 9.f : 5.f;
            float3 wish  = f3(0, 0, 0);
            if (g_player.fly) {
                if (keyDown((KeySym)g_cfg.bind[ACT_FORWARD])) wish += fwd;
                if (keyDown((KeySym)g_cfg.bind[ACT_BACK]))    wish -= fwd;
                if (keyDown((KeySym)g_cfg.bind[ACT_RIGHT]))   wish += right;
                if (keyDown((KeySym)g_cfg.bind[ACT_LEFT]))    wish -= right;
                if (keyDown((KeySym)g_cfg.bind[ACT_FLYUP]))   wish += f3(0, 1, 0);
                if (keyDown((KeySym)g_cfg.bind[ACT_FLYDOWN])) wish -= f3(0, 1, 0);
                g_player.vel = len3(wish) > 0.01f ? norm3(wish) * speed : f3(0, 0, 0);
            } else {
                float3 fxz = norm3(f3(fwd.x, 0, fwd.z));
                if (keyDown((KeySym)g_cfg.bind[ACT_FORWARD])) wish += fxz;
                if (keyDown((KeySym)g_cfg.bind[ACT_BACK]))    wish -= fxz;
                if (keyDown((KeySym)g_cfg.bind[ACT_RIGHT]))   wish += right;
                if (keyDown((KeySym)g_cfg.bind[ACT_LEFT]))    wish -= right;
                // The direction and the speed are handed to the physics,
                // which applies them: on dry land that is the instant
                // velocity the game has always used, in water it is the
                // acceleration of a swimmer.
                g_player.wishDir   = len3(wish) > 0.01f ? norm3(wish) : f3(0, 0, 0);
                g_player.wishSpeed = len3(wish) > 0.01f ? speed : 0.f;
                if (keyDown((KeySym)g_cfg.bind[ACT_JUMP])) {
                    // submerged: swim up; otherwise: jump
                    if (g_player.submerged > 0.25f) g_player.waterInput = 1.f;
                    else if (g_player.onGround) g_player.vel.y = 7.6f;
                }
                if (g_player.inWater &&
                    keyDown((KeySym)g_cfg.bind[ACT_FLYDOWN]))
                    g_player.waterInput = -1.f;
            }
            playerStep(g_player, g_world, dt);
            g_particles.update(g_world, dt);
            splashOnWaterCrossing(g_player);
            // the fluid simulation: a bounded tick, so a big spill cannot
            // stall the frame
            if (g_fluid.tick(g_world, dt, g_player.pos) > 0) worldEdited();
            // the tool layer: continuous brush strokes, define-tool box
            // selection, and the rigid bodies
            toolTick(dt);
            if (g_tool == TOOL_DEFINE && g_defineKind == DEFINE_CURSOR &&
                g_selDragging) {
                int cx, cy, cz;
                // the box grows from the anchor the press set, so the start
                // point of the drag never wanders
                if (defineCell(cx, cy, cz)) g_sel.dragTo(cx, cy, cz);
            }
            entitiesTick(g_world, g_player, dt,
                         g_player.pos + f3(0, Player::EYE, 0),
                         playerForward(g_player));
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
            g_weather.update(g_weatherBiome, dt);
            weatherPrecip(dt);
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
        // stream the render window along with the player (all three axes)
        maybeRecenter();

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
            if (rd != g_world.winChunksX) {
                g_world.setWindowChunks(rd);
                g_needReset = true;
            }
            if (g_world.poolSlots() != (int)g_cfg.subdivPoolSlots) {
                g_world.setPoolSlots((int)g_cfg.subdivPoolSlots);
                g_needReset = true;
            }
            static uint64_t version=0;
            g_world.setViewPosition(g_player.pos+f3(0,Player::EYE,0));
            g_world.setLOD(g_cfg.lodEnabled && g_cfg.farDistChunks>0,(int)g_cfg.lodStartChunks,(int)g_cfg.farDistChunks);
            g_world.syncGPU(true); // slides stream in, a frame slice at a time
            if(version!=g_world.renderVersion()){version=g_world.renderVersion();g_needReset=true;}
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
        bool postChanged=g_prevExposure>=0 &&
            (fabsf(exposure-g_prevExposure)>1e-4f || fabsf(g_cfg.contrast-g_prevContrast)>1e-4f ||
             g_cfg.renderDenoise!=g_prevDenoise || g_cfg.tonemapCurve!=g_prevTonemap ||
             fabsf(g_cfg.denoiseStrength-g_prevDenoiseS)>1e-4f || g_cfg.denoiseRadius!=g_prevDenoiseR);
        if(g_prevExposure>=0 &&
            (timeFlowing!=g_prevTimeFlowing || spp!=g_prevSpp || g_cfg.renderTemporal!=g_prevTemporal ||
             g_cfg.renderBurst!=g_prevBurst || g_cfg.renderFreeze!=g_prevFreeze || g_cfg.renderBounces!=g_prevBounces ||
             g_cfg.shadowsEnabled!=g_prevShadows || g_cfg.giEnabled!=g_prevGi || g_cfg.aoEnabled!=g_prevAo ||
             g_cfg.cloudQuality!=g_prevCloudQ || fabsf(g_cfg.cloudDensity-g_prevCloudDensity)>1e-4f ||
             fabsf(g_cfg.windSpeed-g_prevWind)>1e-4f || fabsf(g_cfg.maxAccumFrames-g_prevMaxAccum)>1e-4f)) {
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
        g_prevWind = g_cfg.windSpeed;
        g_prevTonemap = g_cfg.tonemapCurve;
        g_prevDenoiseS = g_cfg.denoiseStrength;
        g_prevDenoiseR = g_cfg.denoiseRadius;
        g_prevMaxAccum = g_cfg.maxAccumFrames;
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
        bool convergedNow = false;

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
                if (g_accumSamples >= maxAccum) convergedNow = true;
            } else {
                blend = (float)spp / (float)g_accumSamples;
                if (g_accumSamples >= maxAccum) convergedNow = true;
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
        setWaterParams(cam, (double)g_dayTime, g_world.originX(), g_world.originZ());
        cam.width = rt_width(); cam.height = rt_height();
        cam.spp = spp;
        cam.denoise = g_cfg.renderDenoise;
        cam.bounces = g_cfg.renderBounces;
        cam.shadows = g_cfg.shadowsEnabled;
        cam.gi = g_cfg.giEnabled;
        cam.ao = g_cfg.aoEnabled;
        cam.cloudQuality = g_cfg.cloudQuality;
        cam.cloudDensity = g_cfg.cloudDensity * g_weather.cloudMul;
        cam.windSpeed = g_cfg.windSpeed * g_weather.windMul;
        cam.cloudTowers = g_weather.cloudTowers;
        cam.overcast = g_weather.overcast;
        cam.fogDensity = g_weather.fog;
        cam.tonemapCurve = g_cfg.tonemapCurve;
        cam.denoiseStrength = g_cfg.denoiseStrength;
        cam.denoiseRadius = g_cfg.denoiseRadius;
        cam.rngSeed = g_cfg.rngSeed;
        cam.frame = g_accumFrame;
        cam.reproject=g_cfg.historyReprojection;cam.resetHistory=resetHistory;cam.cloudCache=g_cfg.cloudCache;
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
            stepAdaptiveResolution(rendering, g_frozen, viewMovingNow,
                                   rendering ? g_frameWorkMs : 0.f);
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
        const float* sceneDepth = (!rt_gl_active() && rendering) ? rt_depth() : nullptr;
        blitFrame(scenePixels);
        blitSceneDepth(sceneDepth, displayedSerial);
        drawParticles(cam);
        if (!suspended) {
            Pick pk;
            if (worldRaycast(g_world, eye, cfwd, PICK_DIST, pk)) {
                drawVoxelOutline(cam, pk);
                drawPlacementPreview(cam, pk);
            }
            drawToolOverlay(cam);
            drawCrosshair();
        }
        drawToolHud();
        if (g_showHud) drawHud(fpsShown);
        uiDraw();
        // the maps + the console draw over the game HUD (each sets up its
        // own ortho space and no-ops when closed); they must not smear over
        // the pause/options menus, which uiDraw just painted
        if (!uiPauseOpen() && !uiOptionsOpen()) {
            mapDrawMinimap();
            mapDrawFullscreen();
            consoleDraw();
        }
        if(gameFrameLimit && ++gameFrameCount==gameFrameLimit)captureSmokeFrame();
        else if(smokeLimit&&smokeFrames==smokeLimit)captureSmokeFrame();
        glXSwapBuffers(g_dpy,g_win);
        prevFrameStart = frameStart;
    }

    if(g_loadWindowTask.valid())g_loadWindowTask.wait();
    mapShutdown();
    consoleShutdown();
    uiShutdown();
    rt_shutdown();
    destroyWindowGL();
    return 0;
}

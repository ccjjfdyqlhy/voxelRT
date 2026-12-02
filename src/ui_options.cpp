#include "ui.h"
#include "ui_engine.h"
#include "config.h"
#include "rt_api.h"
#include "hwinfo.h"
#include "third_party_notices.h" // generated from THIRD_PARTY_NOTICES.md
#include <GL/gl.h>
#include <X11/Xlib.h>
#include <X11/keysym.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

// Tabs run display -> render core -> world content -> hardware -> system.
// The indexes are part of the VOXELRT_SMOKE_UI contract, so they are named.
enum OptTab { TAB_GRAPHICS = 0, TAB_OVERLAY, TAB_RENDERER, TAB_INFRA, TAB_KEYBIND, TAB_LEGAL, TAB_ATMOS };
constexpr int OPT_TAB_COUNT = 7;

// ------------------------------------------------------------ options state
int  g_optTab = TAB_GRAPHICS;
int  g_bindWait = -1;
int  g_dragSlider = -1;
int  g_ddOpen = -1;   // open renderer dropdown: 0 = preset, 1 = temporal,
                      // 2 = clouds, 3 = tonemap
float g_sideSelY = 0.f;
float g_tabAnim = 1.f;
float g_ddAnim = 0.f;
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
int   opViewTop() { return opY() + OP_H - 96; }              // clip: top edge
int   opViewBottom() { return opY() + 56; }                  // above the Back button
int   opViewH() { return opViewTop() - opViewBottom(); }
// A row is anchored at its baseline, but the ink (the 16 px font cell) and
// the control boxes reach UP to 32 px above that anchor. The viewport is
// clipped to [opViewBottom(), opViewTop()], so the content needs that much
// headroom - otherwise the scissor cuts the top row (and the first half row
// of the keybind list) in half.
constexpr int OP_HEAD = 34;      // headroom above the first row anchor
constexpr int OP_TAIL = 16;      // padding below the last row
// content rows are laid out from the top of the viewport and shifted up by
// the scroll amount
int   opRowY(int fromTop) { return opViewTop() - OP_HEAD - fromTop + opScroll(); }

// Graphics rows, in the order the tab shows them (display -> render view ->
// world view -> frame pacing):
//   0   RESOLUTION MULTIPLIER  manual slider, only when ADAPTIVE RES is off
//   1   ADAPTIVE RES           ON/OFF cycling row (always available)
//   2   RENDER SCALE           the ceiling of the adaptive resolution
//   3   FOV
//   4   BRIGHTNESS
//   5   CONTRAST
//   6   RENDER DISTANCE
//   7   LOD START
//   8   FAR LOD RADIUS
//   9   LOD                    (cycling ON/OFF; master switch for all LOD)
//   10  TIME SPEED
//   11  RENDER ENGINE          (restart)
//   12  ADAPTIVE RES
//   13  MAX FPS
//   14  VSYNC
//   15  SUBDIV POOL            (cycling; live sub-grid pool capacity)
// Every row shares one vertical pitch so the tab stays tidy, and the whole
// block scrolls inside the panel.
constexpr int SLIDERS = 12;      // slider rows (rows 1 / 9 / 11 hold switches)
constexpr int G_RES_MULT = 0;    // slider row: manual internal resolution
constexpr int G_ADAPTIVE = 13;   // cycling row: adaptive resolution on/off
constexpr int G_LOD = 9;         // cycling row: LOD on/off, under FAR LOD RADIUS
constexpr int G_CYCLES = 6;
constexpr int G_ROWS = SLIDERS + G_CYCLES;
constexpr int G_ROW_PITCH = 64;  // tall enough for a slider and for a cycle box
constexpr int SL_W = 360, SL_H = 12, SL_ROW = 54; // (SL_ROW kept for the renderer tab)
// The knob of a slider glides to the value instead of jumping to it: the
// value itself is applied at once (the row says so), only the drawn knob
// catches up.
float g_sliderAnim[SLIDERS] = {};
constexpr int CY_W = 360, CY_H = 26, CY_LBL_W = 150;

int  g_cycRect[G_CYCLES][4];   // recorded while drawing, used by clicks
void sliderLabelPos(int i, int& x, int& y) {
    x = opContentX();
    y = opRowY(12 + i * G_ROW_PITCH);
}
void sliderTrackRect(int i, int& x, int& y, int& w, int& h) {
    x = opContentX(); y = opRowY(12 + i * G_ROW_PITCH) - 28; w = SL_W; h = SL_H;
}
// The cycling rows sit below the sliders; the label is on the left, the value
// box on the right (drawing the box over the label hid it). The row order is
// the display order: ADAPTIVE RES first, then the engine, then the pacing.
int cycleRow(int i) {
    if (i == 0) return G_ADAPTIVE;        // adaptive resolution
    if (i == 1) return SLIDERS + 2;       // render engine
    if (i == 5) return G_LOD;             // LOD switch (after FAR LOD RADIUS)
    return SLIDERS + 3 + (i - 2);         // max fps, vsync, subdiv pool
}
void cycleRowRect(int i, int& x, int& y, int& w, int& h) {
    x = opContentX() + CY_LBL_W; y = opRowY(12 + cycleRow(i) * G_ROW_PITCH) - 12;
    w = CY_W; h = CY_H;
}

// Switch the options tab. The content fades in again and the scroll goes
// back to the top: every path that changes the tab goes through here.
void setOptTab(int tab) {
    if (tab < 0) tab = 0;
    if (tab > OPT_TAB_COUNT - 1) tab = OPT_TAB_COUNT - 1;
    if (tab != g_optTab) { g_optTab = tab; g_tabAnim = 0.f; }
    g_optScroll = g_optScrollTarget = 0.f;
    g_bindWait = -1;
    g_ddOpen = -1;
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

// ---------------------------------------------------------------- sliders
// The Graphics tab is ordered "what you see" first: the internal resolution
// (manual multiplier or ADAPTIVE RES), then the render view, then the world
// view, and finally the frame pacing and the engine that has to restart.
// Rows 0..SLIDERS-1 are sliders, then come the four cycling rows, in the same
// reading order.
struct SliderDef { const char* label; float lo, hi, step; const char* tip; };

const SliderDef SLIDER_DEFS[SLIDERS] = {
    { "RESOLUTION MULT",  0.5f, 1.0f, 0.05f, "Manual internal resolution multiplier (100% = native). Use the wheel or drag the bar. Only adjustable while ADAPTIVE RES is off" },
    { "ADAPTIVE RES",     0.f,  1.f,  1.f,   "Unused slot (the adaptive row is a switch, not a slider)" },
    { "RENDER SCALE",     0.35f, 1.5f, 0.05f, "Ceiling of the internal render resolution: the adaptive resolution never goes above it, and with ADAPTIVE RES off it is the fixed resolution" },
    { "FOV",              40.f, 110.f, 1.f,   "Camera field of view (degrees)" },
    { "BRIGHTNESS",       0.25f, 2.5f, 0.05f, "Tone mapper exposure multiplier" },
    { "CONTRAST",         0.5f,  2.f,  0.05f, "Shadow strength / contrast (1 = neutral)" },
    { "RENDER DISTANCE",  16.f, 128.f, 8.f,   "Render window around the player (chunks)" },
    { "LOD START",        2.f, 128.f, 2.f, "Full detail radius; beyond it chunks use 2 / 4 block LOD" },
    { "FAR LOD RADIUS",   0.f, 1024.f, 8.f, "Distant coarse chunk radius; the terrain gets coarser with the distance, caves and plants omitted. The LOD row below switches the whole system off" },
    { "LOD",              0.f,  1.f,  1.f,   "Unused slot (the LOD row is a switch, not a slider)" },
    { "TIME SPEED",       0.f,  64.f, 1.f,    "Day/night cycle speed (0 pauses time)" },
    { "RENDER ENGINE",    0.f,  2.f,  1.f,   "Unused slot (the engine row is a switch, not a slider)" },
};

// Manual internal resolution multiplier. It is a separate config value from
// RENDER SCALE so switching ADAPTIVE RES off restores exactly the resolution
// that was chosen by hand, and switching it on hands the control back to the
// adaptive controller (which treats RENDER SCALE as its ceiling).
float* sliderValuePtr(int i) {
    switch (i) {
        case 0:  return &g_cfg.resMultiplier;
        case 2:  return &g_cfg.renderScale;
        case 3:  return &g_cfg.fov;
        case 4:  return &g_cfg.brightness;
        case 5:  return &g_cfg.contrast;
        case 6:  return &g_cfg.renderDistChunks;
        case 7:  return &g_cfg.lodStartChunks;
        case 8:  return &g_cfg.farDistChunks;
        case 10: return &g_cfg.timeSpeed;
        default: return &g_cfg.renderScale;
    }
}

// Rows that are not sliders (their widgets are drawn by the cycle rows) and
// rows that are disabled while ADAPTIVE RES owns the resolution.
bool sliderIsCycleRow(int i) { return i == 1 || i == 9 || i == 11; }
bool sliderLocked(int i) {
    // with ADAPTIVE RES on the controller owns the resolution: neither manual
    // control applies, and the row says so instead of silently doing nothing
    return g_cfg.adaptiveRes && (i == G_RES_MULT || i == 2);
}

void sliderApplyMouse(int i, int mouseX) {
    if (sliderIsCycleRow(i) || sliderLocked(i)) return;
    int x, y, w, h;
    sliderTrackRect(i, x, y, w, h);
    const SliderDef& d = SLIDER_DEFS[i];
    float t = (float)(mouseX - x) / (float)w;
    t = t < 0.f ? 0.f : (t > 1.f ? 1.f : t);
    float v = d.lo + t * (d.hi - d.lo);
    v = roundf(v / d.step) * d.step;
    if (v < d.lo) v = d.lo;
    if (v > d.hi) v = d.hi;
    float* p = sliderValuePtr(i);
    if (*p != v) { *p = v; config_save(); }  // dynamic save on change
}

// ---- cycling option rows ------------------------------------------------
// Two-state (here: multi-state) options drawn as a bordered box with the
// value in the middle and arrows on both halves: clicking the left half
// steps back, the right half steps forward.
struct CycleDef { const char* label; const char* tip; };

const CycleDef CYCLE_DEFS[G_CYCLES] = {
    { "ADAPTIVE RES",  "Automatically scales the internal resolution to hold the frame rate on the frame cap (or the display refresh when MAX FPS is UNLIMITED). Turn it OFF to set RESOLUTION MULT by hand" },
    { "RENDER ENGINE", "Renderer backend: CUDA DDA (default) or OptiX (per-chunk hardware tracing). Takes effect on restart" },
    { "MAX FPS",       "Frame rate cap (UNLIMITED = uncapped; the game runs as fast as it can). ADAPTIVE RES holds the frame rate of this cap" },
    { "VSYNC",         "Vertical sync. Off (default) lets MAX FPS pace the frames; on locks to the display refresh" },
    { "SUBDIV POOL",   "Capacity of the fine sub-grid pool (one 512-byte grid per refined cell: half-block terrain detail, leaf fringes, plants). Raise it when dense foliage degrades to blocks at mid distance; applies immediately" },
    { "LOD",           "Level of detail: ON renders the distant world through coarse proxies (2/4/8-block cells and the far grid), OFF renders only the exact voxel window and leaves everything beyond it empty. Off is the cheapest and the most predictable; FAR LOD RADIUS is kept while it is off" },
};

// sub-grid pool ladder (slots; one slot = one 512-byte sub-grid, mirrored on
// the GPU and the host)
const float kPoolSlots[] = {32768.f, 65536.f, 131072.f, 262144.f, 524288.f};
const int   kPoolSlotsCount = 5;
int poolSlotsIndex(float v) {
    for (int i = 0; i < kPoolSlotsCount; ++i)
        if (kPoolSlots[i] == v) return i;
    return 3; // 262144, the default
}

[[maybe_unused]] int cycleCount(int i) { return i == 2 ? kMaxFpsCount : i == 4 ? kPoolSlotsCount : 2; }  // i == 5 (LOD) is ON/OFF

int cycleValue(int i) {
    if (i == 0) return g_cfg.adaptiveRes ? 1 : 0;
    if (i == 1) return g_cfg.renderBackend;
    if (i == 2) {
        // index of the current cap in the preset list (0 = unlimited)
        for (int k = 0; k < kMaxFpsCount; ++k)
            if (kMaxFpsOptions[k] == g_cfg.maxFps) return k;
        return 0;
    }
    if (i == 4) return poolSlotsIndex(g_cfg.subdivPoolSlots);
    if (i == 5) return g_cfg.lodEnabled ? 1 : 0;
    return g_cfg.vsync ? 1 : 0;
}

const char* cycleLabel(int i, int v) {
    static char buf[32];
    if (i == 0) return v ? "ON" : "OFF";
    if (i == 1) {
        // two engines only: RT3 is gone from the UI (it crashed for
        // players); it stays reachable through VOXELRT_BACKEND=rt3
        switch (v) {
            case 0:  return "CUDA DDA";
            default: return "OPTIX";
        }
    }
    if (i == 2)
        return v == 0 ? "UNLIMITED" : (snprintf(buf, sizeof(buf), "%d", kMaxFpsOptions[v]), buf);
    if (i == 5) return v ? "ON" : "OFF";
    if (i == 4) {
        int mb = (int)(kPoolSlots[v] * 512.f / (1024.f * 1024.f));
        snprintf(buf, sizeof(buf), "%dK · %d MB", (int)(kPoolSlots[v] / 1024.f), mb);
        return buf;
    }
    return v ? "ON" : "OFF";
}

void cycleApply(int i, int dir) {
    if (i == 0) {
        g_cfg.adaptiveRes = g_cfg.adaptiveRes ? 0 : 1;
    } else if (i == 1) {
        int v = g_cfg.renderBackend + (dir > 0 ? 1 : -1);
        if (v < 0) v = 1;
        if (v > 1) v = 0;
        g_cfg.renderBackend = v;
    } else if (i == 2) {
        g_cfg.maxFps = maxFpsNext(g_cfg.maxFps, dir);
    } else if (i == 4) {
        int v = poolSlotsIndex(g_cfg.subdivPoolSlots) + (dir > 0 ? 1 : -1);
        if (v < 0) v = 0;
        if (v >= kPoolSlotsCount) v = kPoolSlotsCount - 1;
        g_cfg.subdivPoolSlots = kPoolSlots[v]; // picked up by the frame loop
    } else if (i == 5) {
        g_cfg.lodEnabled = g_cfg.lodEnabled ? 0 : 1;
        // turning it back on with a zero radius would still show nothing:
        // restore the default far radius so the switch does what it says
        if (g_cfg.lodEnabled && g_cfg.farDistChunks < 16.f) g_cfg.farDistChunks = 96.f;
    } else {
        g_cfg.vsync = g_cfg.vsync ? 0 : 1;
    }
    config_save();
}

void cycleDraw(int i) {
    const CycleDef& d = CYCLE_DEFS[i];
    int x, y, w, h;
    cycleRowRect(i, x, y, w, h);
    g_cycRect[i][0] = x; g_cycRect[i][1] = y;
    g_cycRect[i][2] = w; g_cycRect[i][3] = h;
    const bool hover = inRect(g_mx, g_my, x, y, w, h);
    if (hover) setTip(d.tip);
    const float hv = hoverAnim(widgetKeyId(3000 + i, widgetX(x), widgetY(y)), hover);

    float lx = (float)opContentX();
    float ly = (float)(y + (h - LP_EM) / 2);
    setCol(0.95f, 0.95f, 0.95f, 1.f);
    drawText(lx, ly, 1.0f, d.label);

    // the value box
    rect((float)x, (float)y, (float)w, (float)h,
         0.08f + 0.04f * hv, 0.08f + 0.07f * hv, 0.10f + 0.10f * hv, 0.9f);
    borderRect((float)x, (float)y, (float)w, (float)h, 1.f,
               0.60f + 0.20f * hv, 0.60f + 0.25f * hv,
               0.60f + 0.30f * hv, 1.f);
    const int v = cycleValue(i);
    const char* txt = cycleLabel(i, v);
    const bool leftHover  = hover && (g_mx < x + w / 2);
    const bool rightHover = hover && (g_mx >= x + w / 2);
    setCol(1.f, 1.f, 1.f, leftHover ? 1.f : 0.55f);
    drawText((float)x + 10.f, ly, 1.0f, "<");
    setCol(1.f, 1.f, 1.f, rightHover ? 1.f : 0.55f);
    drawText((float)(x + w - 10 - textW(">", 1.0f)), ly, 1.0f, ">");
    setCol(0.85f, 0.85f, 0.60f, 1.f);
    const float tw = (float)textW(txt, 1.0f);
    drawText((float)x + (w - tw) * 0.5f, ly, 1.0f, txt);
    if (i == 1) { // the engine only changes on the next start
        setCol(0.70f, 0.70f, 0.75f, 1.f);
        drawText((float)(x + w - 84), ly, 1.0f, "(restart)");
    }
}

void sliderDraw(int i) {
    const SliderDef& d = SLIDER_DEFS[i];
    float v = *sliderValuePtr(i);
    int lx, ly, tx, ty, tw, th;
    sliderLabelPos(i, lx, ly);
    sliderTrackRect(i, tx, ty, tw, th);
    const bool locked = sliderLocked(i);
    if (inRect(g_mx, g_my, tx - 6, ty - 8, tw + 12, th + 16) ||
        inRect(g_mx, g_my, lx, ly - 4, tw, 22))
        setTip(d.tip);
    char val[40];
    if (i == G_RES_MULT) snprintf(val, sizeof(val), "%d%%", (int)(v * 100.f + 0.5f));
    else if (i == 2)     snprintf(val, sizeof(val), "%d%%", (int)(v * 100.f + 0.5f));
    else if (i == 3)     snprintf(val, sizeof(val), "%d", (int)v);
    else if (i == 4 || i == 5) snprintf(val, sizeof(val), "%.2fX", v);
    else if (i == 10)    snprintf(val, sizeof(val), "%dX", (int)v);
    else                 snprintf(val, sizeof(val), "%d CHK", (int)(v + 0.5f));
    // rows owned by a cycling switch: their own widget carries the value
    const bool cycleRow = sliderIsCycleRow(i);
    if (!cycleRow) {
        if (locked) {   // the adaptive resolution owns it: state it, do not lie
            setCol(0.55f, 0.55f, 0.60f, 1.f);
            drawText((float)lx, (float)ly, 1.0f, d.label);
            setCol(0.55f, 0.55f, 0.60f, 1.f);
            drawText((float)(lx + textW(d.label, 1.0f) + 14), (float)ly, 1.0f, "AUTO");
        } else {
            setCol(0.95f, 0.95f, 0.95f, 1.f);
            drawText((float)lx, (float)ly, 1.0f, d.label);
            setCol(0.85f, 0.85f, 0.60f, 1.f);
            drawText((float)(lx + textW(d.label, 1.0f) + 14), (float)ly, 1.0f, val);
        }
        rect((float)tx, (float)ty, (float)tw, (float)th,
             locked ? 0.06f : 0.08f, locked ? 0.06f : 0.08f,
             locked ? 0.07f : 0.10f, 0.9f);
        float t = (v - d.lo) / (d.hi - d.lo);
        // the knob glides to the value; the value itself is applied at once
        g_sliderAnim[i] = smoothTo(g_sliderAnim[i], t, 0.05f, g_dt);
        const float ta = g_sliderAnim[i];
        rect((float)tx, (float)ty, tw * ta, (float)th,
             locked ? 0.25f : 0.30f, locked ? 0.28f : 0.55f,
             locked ? 0.32f : 0.90f, 1.f);
        borderRect((float)tx, (float)ty, (float)tw, (float)th, 1.f,
                   locked ? 0.35f : 0.6f, locked ? 0.35f : 0.6f,
                   locked ? 0.38f : 0.65f, 1.f);
        float kx = tx + tw * ta;
        rect(kx - 4.f, ty - 4.f, 8.f, th + 8.f,
             locked ? 0.45f : 0.95f, locked ? 0.45f : 0.95f,
             locked ? 0.48f : 0.95f, 1.f);
        return;
    }
    // reserved slot for the cycling row that is drawn on top of it: nothing
    // to paint here, the switch row carries both label and value
}
// ---------------------------------------------------------------- renderer tab
// 20 rows (0..19); the panel is tall enough that the last row stays above
// the tooltip line at opY()+20.
constexpr int RN_ROW = 30;
constexpr int RN_ROWS = 20;
float g_rnAnim[RN_ROWS] = {};   // eased knob positions of the renderer tab
int rnRowY(int i) { return opRowY(6 + i * RN_ROW); }
constexpr int RN_LBL_W = 150;
constexpr int RN_CTRL_W = 320;
constexpr int RN_CTRL_H = 24;
int rnCtrlX() { return opContentX() + RN_LBL_W; }

// dropdown box rects: which 0 = preset (row 0), 1 = temporal (row 3),
//                     2 = clouds (row 11), 3 = tonemap (row 14)
void ddBoxRect(int which, int& x, int& y, int& w, int& h) {
    x = rnCtrlX();
    int row = (which == 0) ? 0 : (which == 1) ? 3 : (which == 2) ? 11 : 14;
    y = rnRowY(row) + 4;
    w = RN_CTRL_W; h = RN_CTRL_H;
}

// The open list unfolds out of its box: the rows slide into place one after
// the other (and fade in), so the list reads as one movement.
float ddItemAlpha(int opt) {
    return clamp01((g_ddAnim * 1.7f - opt * 0.08f) / 0.55f);
}

// open-list option rect (stacked downward from the box)
void ddOptionRect(int which, int opt, int& x, int& y, int& w, int& h) {
    int bx, by, bw, bh;
    ddBoxRect(which, bx, by, bw, bh);
    x = bx; w = bw; h = 22;
    y = by - opt * (h - 2);
    // while the list unfolds, a row slides down from the box into its slot
    const float a = ddItemAlpha(opt);
    y += (int)lroundf((1.f - a) * (float)(opt * (h - 2)));
}

// slider rows: 1 = SAMPLES, 2 = TRACE DIST, 5 = BURST, 7 = BOUNCES,
//              12 = CLOUD DENSITY, 13 = WIND SPEED, 15 = DENOISE STRENGTH,
//              16 = MAX ACCUM
void rnSliderRect(int i, int& x, int& y, int& w, int& h) {
    x = rnCtrlX(); y = rnRowY(i) + 2; w = RN_CTRL_W; h = 12;
}

// toggle rows: 4 = DENOISER, 6 = FREEZE, 8 = SHADOWS, 9 = GI, 10 = AO
void rnToggleRect(int i, int& x, int& y, int& w, int& h) {
    x = rnCtrlX(); y = rnRowY(i) + 4; w = 64; h = RN_CTRL_H;
}

void rnLabel(int i, const char* s) {
    setCol(0.95f, 0.95f, 0.95f, 1.f);
    drawText((float)opContentX(), (float)rnRowY(i) + 6.f, 1.0f, s);
}

void rnValueText(int i, const char* v) {
    setCol(0.85f, 0.85f, 0.60f, 1.f);
    drawText((float)(rnCtrlX() + RN_CTRL_W + 14), (float)rnRowY(i) + 6.f, 1.0f, v);
}

// manual option override -> preset becomes CUSTOM (caller then saves)
void markRenderCustom() {
    if (g_cfg.renderPreset != RP_CUSTOM) g_cfg.renderPreset = RP_CUSTOM;
}

void rnSliderApplyMouse(int i, int mouseX) {
    int x, y, w, h;
    rnSliderRect(i, x, y, w, h);
    float t = (float)(mouseX - x) / (float)w;
    t = t < 0.f ? 0.f : (t > 1.f ? 1.f : t);
    if (i == 1) { // samples per pixel 1..64
        int v = 1 + (int)(t * 63.f);
        if (v != g_cfg.renderSamples) {
            g_cfg.renderSamples = v;
            markRenderCustom();
            config_save();
        }
    } else if (i == 2) { // GPU ray trace distance 64..1024, step 64
        int v = (int)roundf((64.f + t * (1024.f - 64.f)) / 64.f) * 64;
        if (v < 64) v = 64;
        if (v > 1024) v = 1024;
        if ((int)g_cfg.traceDist != v) {
            g_cfg.traceDist = (float)v;
            markRenderCustom();
            config_save();
        }
    } else if (i == 7) { // max path bounce depth 1..16
        int v = 1 + (int)(t * 15.f);
        if (v != g_cfg.renderBounces) {
            g_cfg.renderBounces = v;
            markRenderCustom();
            config_save();
        }
    } else if (i == 12) { // cloud density 0.2..1.6
        float v = roundf((0.2f + t * 1.4f) / 0.05f) * 0.05f;
        if (v < 0.2f) v = 0.2f;
        if (v > 1.6f) v = 1.6f;
        if (fabsf(v - g_cfg.cloudDensity) > 1e-4f) {
            g_cfg.cloudDensity = v;
            markRenderCustom();
            config_save();
        }
    } else if (i == 13) { // cloud wind speed 0..3
        float v = roundf(t * 3.f / 0.1f) * 0.1f;
        if (v < 0.f) v = 0.f;
        if (v > 3.f) v = 3.f;
        if (fabsf(v - g_cfg.windSpeed) > 1e-4f) {
            g_cfg.windSpeed = v;
            markRenderCustom();
            config_save();
        }
    } else if (i == 15) { // denoise strength 0.4..2.0
        float v = roundf((0.4f + t * 1.6f) / 0.1f) * 0.1f;
        if (v < 0.4f) v = 0.4f;
        if (v > 2.0f) v = 2.0f;
        if (fabsf(v - g_cfg.denoiseStrength) > 1e-4f) {
            g_cfg.denoiseStrength = v;
            markRenderCustom();
            config_save();
        }
    } else if (i == 16) { // max accumulation frames 32..1024
        int v = 32 + (int)(t * (1024.f - 32.f));
        if (v < 32) v = 32;
        if (v > 1024) v = 1024;
        if ((int)g_cfg.maxAccumFrames != v) {
            g_cfg.maxAccumFrames = (float)v;
            markRenderCustom();
            config_save();
        }
    } else {      // burst samples 0..1024, step 32
        int v = ((int)(t * 1024.f) / 32) * 32;
        if (v != g_cfg.renderBurst) {
            g_cfg.renderBurst = v;
            markRenderCustom();
            config_save();
        }
    }
}

// dropdown BOX only; the open option list is drawn separately (ddDrawList)
// at the very end of the options screen so it paints on top of every row
void ddDrawBox(int which, const char* cur, const char* tip) {
    int x, y, w, h;
    ddBoxRect(which, x, y, w, h);
    bool open = g_ddOpen == which;
    bool hover = inRect(g_mx, g_my, x, y, w, h);
    if (hover) setTip(tip);
    const float hv = hoverAnim(widgetKeyId(1000 + which, widgetX(x), widgetY(y)), hover);
    if (open)      rect((float)x, (float)y, (float)w, (float)h,
                        0.30f, 0.55f, 0.90f, 0.9f);
    else           rect((float)x, (float)y, (float)w, (float)h,
                         0.10f + 0.25f * hv, 0.10f + 0.45f * hv,
                         0.14f + 0.71f * hv, 0.85f + 0.05f * hv);
    borderRect((float)x, (float)y, (float)w, (float)h, 1.f,
               0.6f + 0.4f * hv, 0.6f + 0.4f * hv, 0.65f + 0.35f * hv, 1.f);
    setCol(1.f, 1.f, 1.f, 1.f);
    drawText((float)(x + 8), y + (h - LP_EM) * 0.5f, 1.0f, cur);
    // down-arrow indicator
    int ty = y + h / 2;
    setCol(0.8f, 0.8f, 0.85f, 1.f);
    glBegin(GL_TRIANGLES);
    glVertex2f((float)(x + w - 16), (float)(ty + 3));
    glVertex2f((float)(x + w - 6),  (float)(ty + 3));
    glVertex2f((float)(x + w - 11), (float)(ty - 4));
    glEnd();
}

// the open option list (drawn last, above all other option rows)
void ddDrawList(int which) {
    int n = (which == 0) ? (int)RP_CUSTOM : (which == 1) ? (int)TEMP_COUNT
            : (which == 2) ? (int)CQ_COUNT : (int)TM_COUNT;
    for (int o = 0; o < n; ++o) {
        int ox, oy, ow, oh;
        ddOptionRect(which, o, ox, oy, ow, oh);
        const char* lbl = (which == 0) ? renderPresetName(o)
                        : (which == 1) ? renderTemporalName(o)
                        : (which == 2) ? cloudQualityName(o)
                        : tonemapCurveName(o);
        bool sel;
        if (which == 0)      sel = (o == g_cfg.renderPreset);
        else if (which == 1) sel = (o == g_cfg.renderTemporal);
        else if (which == 2) sel = (o == g_cfg.cloudQuality);
        else                 sel = (o == g_cfg.tonemapCurve);
        bool ohov = inRect(g_mx, g_my, ox, oy, ow, oh);
        const float a = ddItemAlpha(o);
        if (ohov)   rect((float)ox, (float)oy, (float)ow, (float)oh,
                         0.35f, 0.55f, 0.85f, 0.95f * a);
        else if (sel) rect((float)ox, (float)oy, (float)ow, (float)oh,
                           0.20f, 0.35f, 0.55f, 0.95f * a);
        else        rect((float)ox, (float)oy, (float)ow, (float)oh,
                         0.06f, 0.06f, 0.09f, 0.95f * a);
        borderRect((float)ox, (float)oy, (float)ow, (float)oh, 1.f,
                   0.4f, 0.4f, 0.45f, 0.8f * a);
        setCol(1.f, 1.f, 1.f, a);
        drawText((float)(ox + 8), oy + (oh - LP_EM) * 0.5f, 1.0f, lbl);
    }
}

// the eased state of every on/off switch (the row index)
float g_toggleAnim[RN_ROWS] = {};

void rnToggleDraw(int i, bool on, const char* tip) {
    int x, y, w, h;
    rnToggleRect(i, x, y, w, h);
    bool hover = inRect(g_mx, g_my, x, y, w, h);
    if (hover) setTip(tip);
    const float hv = hoverAnim(widgetKeyId(2000 + i, widgetX(x), widgetY(y)), hover);
    // the switch morphs between its two colours instead of jumping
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

// mark > 0 draws an "optimal" yellow tick on the track at that value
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

void rendererTabDraw() {
    // ---- sampling
    rnLabel(0, "PRESET");
    rnLabel(1, "SAMPLES");
    rnSliderDraw(1, (float)g_cfg.renderSamples, 1, 64, "%.0f",
                 "Paths per pixel per frame");
    rnLabel(2, "TRACE DIST");
    rnSliderDraw(2, g_cfg.traceDist, 64, 1024, "%.0f BLK",
                 "Near ray budget; far LOD extends it to the outer radius");
    rnLabel(7, "BOUNCES");
    rnSliderDraw(7, (float)g_cfg.renderBounces, 1, 16, "%.0f",
                 "Maximum path bounce depth (more = indirect detail)");
    // ---- lighting
    rnLabel(8, "SHADOWS");
    rnToggleDraw(8, g_cfg.shadowsEnabled != 0,
                 "Sun shadow rays (off = flat, unshadowed sun light)");
    rnLabel(9, "GI");
    rnToggleDraw(9, g_cfg.giEnabled != 0,
                 "Indirect global illumination (off = dimmer ambient; indirect bounces stay enabled)");
    rnLabel(10, "AO");
    rnToggleDraw(10, g_cfg.aoEnabled != 0,
                 "Contact occlusion sampling in corners and creases");
    // ---- temporal
    rnLabel(3, "TEMPORAL");
    rnLabel(4, "DENOISER");
    rnToggleDraw(4, g_cfg.renderDenoise != 0,
                 "Edge-aware A-Trous denoiser");
    rnLabel(5, "BURST SAMPLES");
    rnSliderDraw(5, (float)g_cfg.renderBurst, 0, 1024, "%.0f",
                 "True accumulation samples after a camera move (FAST mode)");
    rnLabel(6, "FREEZE");
    rnToggleDraw(6, g_cfg.renderFreeze != 0,
                 "Freeze the frame once converged (time paused)");
    // ---- atmosphere & output
    rnLabel(11, "CLOUDS");
    rnLabel(12, "CLOUD DENSITY");
    rnSliderDraw(12, g_cfg.cloudDensity, 0.2f, 1.6f, "%.2f",
                 "Cloud density multiplier (requires volumetric clouds)");
    rnLabel(13, "WIND SPEED");
    rnSliderDraw(13, g_cfg.windSpeed, 0.f, 3.f, "%.1fX",
                 "Cloud wind drift speed multiplier");
    rnLabel(14, "TONEMAP");
    rnLabel(15, "DENOISE STRENGTH");
    rnSliderDraw(15, g_cfg.denoiseStrength, 0.4f, 2.0f, "%.1fX",
                 "Denoiser edge sensitivity (higher = smoother)");
    rnLabel(16, "MAX ACCUM");
    rnSliderDraw(16, g_cfg.maxAccumFrames, 32.f, 1024.f, "%.0f S",
                 "Maximum accumulated samples; accumulation stops there "
                 "(230 = optimal; noise grows beyond it)", 230.f);

    rnLabel(17,"REPROJECT");
    rnToggleDraw(17,g_cfg.historyReprojection!=0,"Reuse motion history with depth/normal rejection and neighborhood clipping");
    rnLabel(18,"CLOUD CACHE");
    rnToggleDraw(18,g_cfg.cloudCache!=0,"Faster low-frequency volumetric clouds; slightly softer edges (optional)");
    rnLabel(19,"LIGHT CACHE");
    rnToggleDraw(19,g_cfg.lightCache!=0,"Cached indirect light (irradiance probes). Off = every bounce traced fresh");
    // dropdown boxes (the open list itself is drawn at the very end)
    ddDrawBox(0, renderPresetName(g_cfg.renderPreset),
              "Quality preset (manual changes switch to CUSTOM)");
    ddDrawBox(1, renderTemporalName(g_cfg.renderTemporal),
              "Temporal filtering strategy");
    ddDrawBox(2, cloudQualityName(g_cfg.cloudQuality),
              "Cloud rendering: off / planar cirrus / volumetric slab");
    ddDrawBox(3, tonemapCurveName(g_cfg.tonemapCurve),
              "Tonemapping operator (tone curve)");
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
constexpr int OV_SLIDERS[8] = { 1, 2, 3, 5, 6, 7, 10, 11 };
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
}


// ---------------------------------------------------------------- atmosphere tab
// Data-driven scrollable controls for every Eclipse atmosphere setting.
enum AtmoCtrlKind { AC_HDR = 0, AC_CYCLE, AC_TOGGLE, AC_SLIDER_F, AC_SLIDER_I, AC_RESET };

struct AtmoRowDef {
    AtmoCtrlKind kind;
    const char*  label;
    void*        ptr;
    float        lo, hi, step;
    const char*  fmt;
    int          cycleCount;
    const char* (*cycleName)(int);
    const char*  tip;
};

static const AtmoRowDef ATMO_ROWS[] = {
    { AC_RESET,    "RESET ECLIPSE DEFAULTS", nullptr, 0,0,0, nullptr, 0, nullptr, "Restore all atmosphere settings to Eclipse defaults" },
    { AC_HDR,      "SKY SCATTERING", nullptr, 0,0,0, nullptr, 0, nullptr, "" },
    { AC_CYCLE,    "ATMOS MODEL",    &g_cfg.atmoModel, 0,0,0, nullptr, ATMO_COUNT, atmoModelName, "Eclipse physical Rayleigh+Mie+Ozone atmosphere vs Classic sky" },
    { AC_SLIDER_F, "SKY BRIGHTNESS", &g_cfg.atmoSkyBrightness, 0.2f, 4.0f, 0.05f, "%.2fX", 0, nullptr, "Overall Eclipse sky luminance multiplier" },
    { AC_SLIDER_F, "RAYLEIGH R",     &g_cfg.atmoRayleighR, 0.f, 12.f, 0.1f, "%.2f", 0, nullptr, "Red Rayleigh scattering coefficient (x1e-6)" },
    { AC_SLIDER_F, "RAYLEIGH G",     &g_cfg.atmoRayleighG, 0.f, 12.f, 0.05f, "%.2f", 0, nullptr, "Green Rayleigh scattering coefficient (x1e-5)" },
    { AC_SLIDER_F, "RAYLEIGH B",     &g_cfg.atmoRayleighB, 0.f, 12.f, 0.05f, "%.2f", 0, nullptr, "Blue Rayleigh scattering coefficient (x1e-5)" },
    { AC_SLIDER_F, "MIE R",          &g_cfg.atmoMieR, 0.f, 12.f, 0.1f, "%.2f", 0, nullptr, "Red aerosol Mie scattering coefficient (x1e-6)" },
    { AC_SLIDER_F, "MIE G",          &g_cfg.atmoMieG, 0.f, 12.f, 0.1f, "%.2f", 0, nullptr, "Green aerosol Mie scattering coefficient (x1e-6)" },
    { AC_SLIDER_F, "MIE B",          &g_cfg.atmoMieB, 0.f, 12.f, 0.1f, "%.2f", 0, nullptr, "Blue aerosol Mie scattering coefficient (x1e-6)" },
    { AC_SLIDER_F, "MIE PHASE G",    &g_cfg.atmoMieGPhase, 0.f, 0.98f, 0.02f, "%.2f", 0, nullptr, "Forward scattering anisotropy around sun/moon" },
    { AC_TOGGLE,   "SKY GROUND",     &g_cfg.atmoSkyGround, 0,0,0, nullptr, 0, nullptr, "Darken lower hemisphere below horizon" },
    { AC_SLIDER_I, "SKY STEPS",      &g_cfg.atmoSkySteps, 4.f, 24.f, 1.f, "%.0f", 0, nullptr, "Ray-march steps through the planetary atmosphere" },

    { AC_HDR,      "SUN & MOON", nullptr, 0,0,0, nullptr, 0, nullptr, "" },
    { AC_SLIDER_F, "SUN TEMP",       &g_cfg.atmoSunTemp, 1500.f, 12000.f, 100.f, "%.0f K", 0, nullptr, "Solar blackbody color temperature (Kelvin)" },
    { AC_SLIDER_F, "SUN SIZE",       &g_cfg.atmoSunSize, 0.2f, 5.0f, 0.1f, "%.1fX", 0, nullptr, "Solar disk angular size multiplier" },
    { AC_SLIDER_F, "MOON TEMP",      &g_cfg.atmoMoonTemp, 2000.f, 15000.f, 100.f, "%.0f K", 0, nullptr, "Lunar blackbody color temperature (Kelvin)" },
    { AC_SLIDER_F, "MOON SIZE",      &g_cfg.atmoMoonSize, 0.2f, 5.0f, 0.1f, "%.1fX", 0, nullptr, "Lunar disk angular size multiplier" },
    { AC_TOGGLE,   "CUSTOM MOON",    &g_cfg.atmoCustomMoon, 0,0,0, nullptr, 0, nullptr, "Independent tilted moon orbit (phases & solar eclipses)" },
    { AC_SLIDER_F, "MOON TILT",      &g_cfg.atmoMoonTilt, -45.f, 45.f, 1.f, "%.0f DEG", 0, nullptr, "Moon orbital plane axial tilt" },
    { AC_SLIDER_F, "MOON LATITUDE",  &g_cfg.atmoMoonLat, -89.f, 89.f, 1.f, "%.0f DEG", 0, nullptr, "Moon orbital latitude inclination" },
    { AC_SLIDER_F, "MOON OFFSET",    &g_cfg.atmoMoonOffset, 0.f, 1.f, 0.01f, "%.2f", 0, nullptr, "Moon orbital phase offset (cycles)" },
    { AC_TOGGLE,   "REAL MOON",      &g_cfg.atmoRealMoon, 0,0,0, nullptr, 0, nullptr, "Procedural lunar craters, maria & sun-lit phases" },

    { AC_HDR,      "STARS & AURORA", nullptr, 0,0,0, nullptr, 0, nullptr, "" },
    { AC_CYCLE,    "STAR MODE",      &g_cfg.atmoStarMode, 0,0,0, nullptr, STAR_COUNT, starModeName, "Off / Classic grid / Blackbody Starbox" },
    { AC_SLIDER_F, "STARS AMOUNT",   &g_cfg.atmoStarsAmount, 0.2f, 3.0f, 0.05f, "%.2f", 0, nullptr, "Star field density" },
    { AC_SLIDER_F, "STARS BRIGHT",   &g_cfg.atmoStarsBrightness, 0.f, 5.0f, 0.1f, "%.1fX", 0, nullptr, "Star field brightness multiplier" },
    { AC_CYCLE,    "AURORA",         &g_cfg.atmoAuroraMode, 0,0,0, nullptr, AURORA_COUNT, auroraModeName, "Night aurora curtains: Off / Cold biomes / Always" },
    { AC_SLIDER_F, "AURORA BRIGHT",  &g_cfg.atmoAuroraBrightness, 0.f, 5.0f, 0.1f, "%.1fX", 0, nullptr, "Aurora intensity multiplier" },
    { AC_SLIDER_F, "AURORA R",       &g_cfg.atmoAuroraR, -3.f, 5.f, 0.05f, "%.2f", 0, nullptr, "Aurora color phase R" },
    { AC_SLIDER_F, "AURORA G",       &g_cfg.atmoAuroraG, -3.f, 5.f, 0.05f, "%.2f", 0, nullptr, "Aurora color phase G" },
    { AC_SLIDER_F, "AURORA B",       &g_cfg.atmoAuroraB, -3.f, 5.f, 0.05f, "%.2f", 0, nullptr, "Aurora color phase B" },
    { AC_TOGGLE,   "AURORA MOON FADE", &g_cfg.atmoAuroraMoonFade, 0,0,0, nullptr, 0, nullptr, "Dim aurora when the moon is high in the sky" },
    { AC_SLIDER_I, "AURORA SAMPLES", &g_cfg.atmoAuroraSamples, 6.f, 24.f, 1.f, "%.0f", 0, nullptr, "Ray-march steps for aurora curtains" },

    { AC_HDR,      "ECLIPSE CLOUDS", nullptr, 0,0,0, nullptr, 0, nullptr, "" },
    { AC_CYCLE,    "CLOUD PHASE",    &g_cfg.atmoCloudPhase, 0,0,0, nullptr, CP_COUNT, cloudPhaseName, "Cloud scattering phase function (HG / Cornette-Shanks / HG-Draine)" },
    { AC_SLIDER_F, "CLOUD SHADOWS",  &g_cfg.atmoCloudShadows, 0.f, 1.f, 0.05f, "%.2f", 0, nullptr, "Strength of cloud shadows cast onto terrain & fog" },
    { AC_TOGGLE,   "L0 SMALL CUMULUS", &g_cfg.atmoCloudL0, 0,0,0, nullptr, 0, nullptr, "Enable lower cumulus layer" },
    { AC_SLIDER_F, "L0 COVERAGE",    &g_cfg.atmoCloudL0Cov, 0.f, 2.f, 0.05f, "%.2f", 0, nullptr, "Small cumulus coverage" },
    { AC_SLIDER_F, "L0 HEIGHT",      &g_cfg.atmoCloudL0Height, 80.f, 500.f, 4.f, "%.0f", 0, nullptr, "Small cumulus base altitude" },
    { AC_SLIDER_F, "L0 TALLNESS",    &g_cfg.atmoCloudL0Tall, 10.f, 200.f, 2.f, "%.0f", 0, nullptr, "Small cumulus vertical thickness" },
    { AC_SLIDER_F, "L0 SCALE",       &g_cfg.atmoCloudL0Scale, 0.2f, 3.0f, 0.05f, "%.2f", 0, nullptr, "Cumulus horizontal noise scale" },
    { AC_TOGGLE,   "L1 LARGE CUMULUS", &g_cfg.atmoCloudL1, 0,0,0, nullptr, 0, nullptr, "Enable mid-altitude large cumulus layer" },
    { AC_SLIDER_F, "L1 COVERAGE",    &g_cfg.atmoCloudL1Cov, 0.f, 2.f, 0.05f, "%.2f", 0, nullptr, "Large cumulus coverage" },
    { AC_SLIDER_F, "L1 HEIGHT",      &g_cfg.atmoCloudL1Height, 120.f, 800.f, 10.f, "%.0f", 0, nullptr, "Large cumulus base altitude" },
    { AC_SLIDER_F, "L1 TALLNESS",    &g_cfg.atmoCloudL1Tall, 20.f, 300.f, 5.f, "%.0f", 0, nullptr, "Large cumulus vertical thickness" },
    { AC_TOGGLE,   "L2 ALTOSTRATUS", &g_cfg.atmoCloudL2, 0,0,0, nullptr, 0, nullptr, "Enable mid-high altostratus sheet" },
    { AC_SLIDER_F, "L2 COVERAGE",    &g_cfg.atmoCloudL2Cov, 0.f, 2.f, 0.05f, "%.2f", 0, nullptr, "Altostratus coverage" },
    { AC_SLIDER_F, "L2 HEIGHT",      &g_cfg.atmoCloudL2Height, 200.f, 1200.f, 10.f, "%.0f", 0, nullptr, "Altostratus altitude" },
    { AC_TOGGLE,   "L3 CIRRUS",      &g_cfg.atmoCloudL3, 0,0,0, nullptr, 0, nullptr, "Enable high-altitude curl-noise cirrus filaments" },
    { AC_SLIDER_F, "L3 COVERAGE",    &g_cfg.atmoCloudL3Cov, 0.f, 1.f, 0.02f, "%.2f", 0, nullptr, "Cirrus filament coverage" },
    { AC_SLIDER_F, "L3 HEIGHT",      &g_cfg.atmoCloudL3Height, 300.f, 2000.f, 20.f, "%.0f", 0, nullptr, "Cirrus altitude" },
    { AC_CYCLE,    "CUMULONIMBUS",   &g_cfg.atmoCumulonimbus, 0,0,0, nullptr, CB_COUNT, cumulonimbusModeName, "Giant storm anvil towers: Off / Weather / Always" },
    { AC_TOGGLE,   "CLOUD LIGHTNING",&g_cfg.atmoLightning, 0,0,0, nullptr, 0, nullptr, "Internal storm cloud lightning flashes" },
    { AC_SLIDER_F, "LIGHTNING BRIGHT",&g_cfg.atmoLightningBright, 0.f, 3.f, 0.1f, "%.1fX", 0, nullptr, "Cloud lightning flash intensity" },

    { AC_HDR,      "VOLUMETRIC FOG & HAZE", nullptr, 0,0,0, nullptr, 0, nullptr, "" },
    { AC_TOGGLE,   "VOLUMETRIC FOG", &g_cfg.atmoVlFog, 0,0,0, nullptr, 0, nullptr, "Enable volumetric light shafts & ground fog" },
    { AC_SLIDER_F, "ATMOS HAZE",     &g_cfg.atmoHaze, 0.f, 5.f, 0.05f, "%.2f", 0, nullptr, "Rayleigh+Mie aerial perspective haze on distant terrain" },
    { AC_TOGGLE,   "TIME-OF-DAY FOG",&g_cfg.atmoTodFog, 0,0,0, nullptr, 0, nullptr, "Modulate fog density across morning/noon/evening/night" },
    { AC_SLIDER_F, "TOD FOG MULT",   &g_cfg.atmoTodFogMult, 0.f, 5.f, 0.05f, "%.2fX", 0, nullptr, "Global multiplier for time-of-day fog" },
    { AC_SLIDER_F, "FOG HEIGHT",     &g_cfg.atmoFogHeight, -64.f, 200.f, 2.f, "%.0f", 0, nullptr, "Base altitude for ground fog falloff" },
    { AC_SLIDER_F, "MORNING FOG",    &g_cfg.atmoFogMorning, 0.f, 1.f, 0.01f, "%.2f", 0, nullptr, "Morning mist density" },
    { AC_SLIDER_F, "NOON FOG",       &g_cfg.atmoFogNoon, 0.f, 1.f, 0.01f, "%.2f", 0, nullptr, "Noon fog density" },
    { AC_SLIDER_F, "EVENING FOG",    &g_cfg.atmoFogEvening, 0.f, 1.f, 0.01f, "%.2f", 0, nullptr, "Evening fog density" },
    { AC_SLIDER_F, "NIGHT FOG",      &g_cfg.atmoFogNight, 0.f, 1.f, 0.01f, "%.2f", 0, nullptr, "Night fog density" },
    { AC_SLIDER_F, "RAIN FOG",       &g_cfg.atmoFogRain, 0.f, 1.f, 0.01f, "%.2f", 0, nullptr, "Extra fog density during rain" },
    { AC_SLIDER_F, "FOG MIE R",      &g_cfg.atmoFogMieR, 0.f, 12.f, 0.1f, "%.2f", 0, nullptr, "Aerial haze Mie red extinction" },
    { AC_SLIDER_F, "FOG MIE G",      &g_cfg.atmoFogMieG, 0.f, 12.f, 0.1f, "%.2f", 0, nullptr, "Aerial haze Mie green extinction" },
    { AC_SLIDER_F, "FOG MIE B",      &g_cfg.atmoFogMieB, 0.f, 12.f, 0.1f, "%.2f", 0, nullptr, "Aerial haze Mie blue extinction" },

    { AC_HDR,      "RAINBOW", nullptr, 0,0,0, nullptr, 0, nullptr, "" },
    { AC_CYCLE,    "RAINBOW",        &g_cfg.atmoRainbowMode, 0,0,0, nullptr, RB_COUNT, rainbowModeName, "Anti-solar rainbow: Off / After Rain / Always" },
    { AC_SLIDER_F, "RAINBOW BRIGHT", &g_cfg.atmoRainbowBright, 0.f, 3.f, 0.05f, "%.2fX", 0, nullptr, "Rainbow arc intensity" },
    { AC_SLIDER_F, "RAINBOW DIST",   &g_cfg.atmoRainbowDist, 50.f, 1000.f, 10.f, "%.0f", 0, nullptr, "Distance threshold for rainbow appearance" },
};
constexpr int ATMO_ROW_COUNT = (int)(sizeof(ATMO_ROWS) / sizeof(ATMO_ROWS[0]));
float g_atmoSliderAnim[ATMO_ROW_COUNT] = {};
float g_atmoToggleAnim[ATMO_ROW_COUNT] = {};

void atmoSliderApply(int i, int mouseX) {
    if (i < 0 || i >= ATMO_ROW_COUNT) return;
    const AtmoRowDef& d = ATMO_ROWS[i];
    if (d.kind != AC_SLIDER_F && d.kind != AC_SLIDER_I) return;
    int x, y, w, h;
    rnSliderRect(i, x, y, w, h);
    float t = (float)(mouseX - x) / (float)w;
    if (t < 0.f) t = 0.f; else if (t > 1.f) t = 1.f;
    float v = d.lo + t * (d.hi - d.lo);
    if (d.step > 0.f) v = roundf(v / d.step) * d.step;
    if (v < d.lo) v = d.lo; else if (v > d.hi) v = d.hi;
    if (d.kind == AC_SLIDER_F) {
        float* p = (float*)d.ptr;
        if (fabsf(*p - v) > 1e-5f) { *p = v; config_save(); }
    } else {
        int* p = (int*)d.ptr;
        int iv = (int)lroundf(v);
        if (*p != iv) { *p = iv; config_save(); }
    }
}

void atmosTabDraw() {
    for (int i = 0; i < ATMO_ROW_COUNT; ++i) {
        const AtmoRowDef& d = ATMO_ROWS[i];
        int y = rnRowY(i);
        if (y < opViewBottom() - 60 || y > opViewTop() + 60) continue;

        if (d.kind == AC_HDR) {
            setCol(0.55f, 0.85f, 1.f, 0.95f);
            drawText((float)opContentX(), (float)y + 5.f, 1.0f, d.label);
            rect((float)opContentX(), (float)y + 1.f, (float)opContentW(), 1.f,
                 0.45f, 0.70f, 0.90f, 0.35f);
            continue;
        }
        if (d.kind == AC_RESET) {
            int bx = opContentX(), by = y + 2, bw = 210, bh = RN_CTRL_H;
            bool hover = inRect(g_mx, g_my, bx, by, bw, bh);
            if (hover) setTip(d.tip);
            const float hv = hoverAnim(widgetKeyId(4900, widgetX(bx), widgetY(by)), hover);
            rect((float)bx, (float)by, (float)bw, (float)bh,
                 0.16f + 0.25f * hv, 0.12f + 0.20f * hv, 0.14f + 0.25f * hv, 0.9f);
            borderRect((float)bx, (float)by, (float)bw, (float)bh, 1.f,
                       0.6f + 0.4f * hv, 0.6f + 0.4f * hv, 0.65f + 0.35f * hv, 1.f);
            setCol(1.f, 1.f, 1.f, 1.f);
            drawTextCentered(bx + bw * 0.5f, by + bh * 0.5f, 1.0f, d.label);
            continue;
        }

        rnLabel(i, d.label);

        if (d.kind == AC_TOGGLE) {
            int* p = (int*)d.ptr;
            bool on = (*p != 0);
            int x, ty, w, h;
            rnToggleRect(i, x, ty, w, h);
            bool hover = inRect(g_mx, g_my, x, ty, w, h);
            if (hover) setTip(d.tip);
            const float hv = hoverAnim(widgetKeyId(4000 + i, widgetX(x), widgetY(ty)), hover);
            const float o = g_atmoToggleAnim[i] = smoothTo(g_atmoToggleAnim[i], on ? 1.f : 0.f, 0.07f, g_dt);
            if (o > 0.002f)
                rect((float)x, (float)ty, (float)w, (float)h,
                     0.10f + 0.20f * o, 0.10f + 0.45f * o, 0.14f + 0.76f * o, 0.85f + 0.05f * o);
            if (hv > 0.002f && o < 0.5f)
                rect((float)x, (float)ty, (float)w, (float)h,
                     0.35f, 0.55f, 0.85f, 0.9f * hv * (1.f - o * 2.f));
            borderRect((float)x, (float)ty, (float)w, (float)h, 1.f,
                       0.6f + 0.4f * hv, 0.6f + 0.4f * hv, 0.65f + 0.35f * hv, 1.f);
            setCol(1.f, 1.f, 1.f, 1.f);
            drawTextCentered(x + w * 0.5f, ty + h * 0.5f, 1.0f, on ? "ON" : "OFF");
        } else if (d.kind == AC_CYCLE) {
            int* p = (int*)d.ptr;
            int x = rnCtrlX(), ty = y + 4, w = RN_CTRL_W, h = RN_CTRL_H;
            bool hover = inRect(g_mx, g_my, x, ty, w, h);
            if (hover) setTip(d.tip);
            const float hv = hoverAnim(widgetKeyId(4500 + i, widgetX(x), widgetY(ty)), hover);
            rect((float)x, (float)ty, (float)w, (float)h,
                 0.10f + 0.25f * hv, 0.10f + 0.45f * hv,
                 0.14f + 0.71f * hv, 0.85f + 0.05f * hv);
            borderRect((float)x, (float)ty, (float)w, (float)h, 1.f,
                       0.6f + 0.4f * hv, 0.6f + 0.4f * hv, 0.65f + 0.35f * hv, 1.f);
            setCol(1.f, 1.f, 1.f, 1.f);
            drawTextCentered(x + w * 0.5f, ty + h * 0.5f, 1.0f, d.cycleName(*p));
        } else {
            float val = (d.kind == AC_SLIDER_F) ? *(float*)d.ptr : (float)(*(int*)d.ptr);
            int x, sy, w, h;
            rnSliderRect(i, x, sy, w, h);
            if (inRect(g_mx, g_my, x - 6, sy - 8, w + 12, h + 16)) setTip(d.tip);
            char vbuf[32];
            snprintf(vbuf, sizeof(vbuf), d.fmt, val);
            rnValueText(i, vbuf);
            rect((float)x, (float)sy, (float)w, (float)h, 0.08f, 0.08f, 0.10f, 0.9f);
            float t = (val - d.lo) / (d.hi - d.lo);
            if (t < 0.f) t = 0.f; else if (t > 1.f) t = 1.f;
            g_atmoSliderAnim[i] = smoothTo(g_atmoSliderAnim[i], t, 0.05f, g_dt);
            const float ta = g_atmoSliderAnim[i];
            rect((float)x, (float)sy, w * ta, (float)h, 0.30f, 0.55f, 0.90f, 1.f);
            borderRect((float)x, (float)sy, (float)w, (float)h, 1.f, 0.6f, 0.6f, 0.65f, 1.f);
            float kx = x + w * ta;
            rect(kx - 4.f, sy - 4.f, 8.f, h + 8.f, 0.95f, 0.95f, 0.95f, 1.f);
        }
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
        case TAB_GRAPHICS: last = 12 + (G_ROWS - 1) * G_ROW_PITCH; below = 12; break;
        case TAB_RENDERER: last = 6 + 19 * RN_ROW;           below = 4;  break;
        case TAB_OVERLAY:  last = 6 + 11 * RN_ROW;           below = 4;  break;
        case TAB_ATMOS:    last = 6 + (ATMO_ROW_COUNT - 1) * RN_ROW; below = 8; break;
        case TAB_INFRA:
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

void keyName(int ks, char* out, int outSize) {
    const char* s = XKeysymToString((KeySym)ks);
    if (!s) s = "?";
    int i = 0;
    for (; s[i] && i < outSize - 1; ++i) out[i] = s[i]; // keep case now
    out[i] = 0;
}

} // namespace

// ---- options screen
void uiOptionsDraw() {
    g_tooltip[0] = 0; // rebuilt from hover every frame
    optScrollStep();
    for (int i = 0; i < G_CYCLES; ++i)
        for (int k = 0; k < 4; ++k) g_cycRect[i][k] = -1;
    rect(0, 0, (float)g_winW, (float)g_winH, 0.f, 0.f, 0.f, 0.55f);
    rect((float)opX(), (float)opY(), OP_W, OP_H, 0.05f, 0.05f, 0.08f, 0.92f);
    borderRect((float)opX(), (float)opY(), OP_W, OP_H, 2.f,
               0.7f, 0.7f, 0.75f, 1.f);
    // sidebar
    rect((float)opX(), (float)opY(), OP_SIDE, OP_H, 0.03f, 0.03f, 0.05f, 0.5f);
    setCol(1.f, 1.f, 1.f, 1.f);
    drawText(opX() + 16.f, opY() + OP_H - 44.f, 1.5f, "Options");
    // same order as the enum: display, overlay, render core, hardware,
    // controls, legal
    const char* tabs[OPT_TAB_COUNT] = { "Graphics", "Overlay", "Renderer", "Infra", "Keybind", "Legal", "Atmosphere" };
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

    const char* defaultTip = "";
    // the content of a tab fades and slides in when the tab is switched
    const float saveFade = g_fade;
    g_fade = saveFade * g_tabAnim;
    optContentClipBegin();
    if (g_optTab == TAB_GRAPHICS) {
        for (int i = 0; i < SLIDERS; ++i) sliderDraw(i);
        for (int i = 0; i < G_CYCLES; ++i) cycleDraw(i);
        defaultTip = "Changes are saved instantly  -  wheel scrolls";
    } else if (g_optTab == TAB_RENDERER) {
        rendererTabDraw();
        defaultTip = "Preset switches to CUSTOM when you adjust options";
    } else if (g_optTab == TAB_OVERLAY) {
        overlayTabDraw();
        defaultTip = "Crosshair / voxel outline / placement preview - changes apply instantly";
    } else if (g_optTab == TAB_INFRA) {
        infraTabDraw();
        defaultTip = "GPU strategy applies instantly (the world re-uploads)";
    } else if (g_optTab == TAB_ATMOS) {
        atmosTabDraw();
        defaultTip = "Eclipse atmospheric scattering, clouds, fog, aurora & rainbow (wheel scrolls)";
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
            else keyName(g_cfg.bind[i], btnLabel, sizeof(btnLabel));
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
        setCol(0.85f, 0.85f, 0.60f, g_tipAlpha);
        drawText((float)opContentX(), opY() + 20.f, 1.0f, g_tipShown);
    }

    // open dropdown list last: it must paint over every other row
    if (g_optTab == TAB_RENDERER && g_ddOpen >= 0) ddDrawList(g_ddOpen);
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

    if (g_optTab == TAB_INFRA) {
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

    if (g_optTab == TAB_RENDERER) {
        // open dropdown option selection first
        if (g_ddOpen == 0) {
            for (int o = 0; o < RP_CUSTOM; ++o) {
                int ox, oy, ow, oh;
                ddOptionRect(0, o, ox, oy, ow, oh);
                if (inRect(x, y, ox, oy, ow, oh)) {
                    if (o != g_cfg.renderPreset) {
                        renderPresetApply(o);
                        config_save();
                    }
                    g_ddOpen = -1;
                    return;
                }
            }
            g_ddOpen = -1; // clicked outside the list
            return;
        }
        if (g_ddOpen == 1) {
            for (int o = 0; o < TEMP_COUNT; ++o) {
                int ox, oy, ow, oh;
                ddOptionRect(1, o, ox, oy, ow, oh);
                if (inRect(x, y, ox, oy, ow, oh)) {
                    if (o != g_cfg.renderTemporal) {
                        g_cfg.renderTemporal = o;
                        markRenderCustom();
                        config_save();
                    }
                    g_ddOpen = -1;
                    return;
                }
            }
            g_ddOpen = -1;
            return;
        }
        if (g_ddOpen == 2) { // cloud quality
            for (int o = 0; o < CQ_COUNT; ++o) {
                int ox, oy, ow, oh;
                ddOptionRect(2, o, ox, oy, ow, oh);
                if (inRect(x, y, ox, oy, ow, oh)) {
                    if (o != g_cfg.cloudQuality) {
                        g_cfg.cloudQuality = o;
                        markRenderCustom();
                        config_save();
                    }
                    g_ddOpen = -1;
                    return;
                }
            }
            g_ddOpen = -1;
            return;
        }
        if (g_ddOpen == 3) { // tonemap curve
            for (int o = 0; o < TM_COUNT; ++o) {
                int ox, oy, ow, oh;
                ddOptionRect(3, o, ox, oy, ow, oh);
                if (inRect(x, y, ox, oy, ow, oh)) {
                    if (o != g_cfg.tonemapCurve) {
                        g_cfg.tonemapCurve = o;
                        markRenderCustom();
                        config_save();
                    }
                    g_ddOpen = -1;
                    return;
                }
            }
            g_ddOpen = -1;
            return;
        }

        int bx, by, bw, bh;
        ddBoxRect(0, bx, by, bw, bh);
        if (inRect(x, y, bx, by, bw, bh)) { g_ddOpen = 0; return; }
        ddBoxRect(1, bx, by, bw, bh);
        if (inRect(x, y, bx, by, bw, bh)) { g_ddOpen = 1; return; }
        ddBoxRect(2, bx, by, bw, bh);
        if (inRect(x, y, bx, by, bw, bh)) { g_ddOpen = 2; return; }
        ddBoxRect(3, bx, by, bw, bh);
        if (inRect(x, y, bx, by, bw, bh)) { g_ddOpen = 3; return; }

        // sliders: 1 samples, 2 trace dist, 5 burst, 7 bounces,
        //          12 cloud density, 13 wind speed, 15 denoise strength,
        //          16 max accum frames
        const int sliders[8] = { 1, 2, 5, 7, 12, 13, 15, 16 };
        for (int k = 0; k < 8; ++k) {
            int i = sliders[k];
            rnSliderRect(i, bx, by, bw, bh);
            if (inRect(x, y, bx - 6, by - 8, bw + 12, bh + 16)) {
                g_dragSlider = i;
                rnSliderApplyMouse(i, x);
                return;
            }
        }

        // toggles: 4 denoiser, 6 freeze, 8 shadows, 9 gi, 10 ao
        const int toggles[8] = {4,6,8,9,10,17,18,19};
        for(int k=0;k<8;++k) {
            int i = toggles[k];
            rnToggleRect(i, bx, by, bw, bh);
            if (inRect(x, y, bx, by, bw, bh)) {
                if (i == 4)      g_cfg.renderDenoise = g_cfg.renderDenoise ? 0 : 1;
                else if (i == 6) g_cfg.renderFreeze = g_cfg.renderFreeze ? 0 : 1;
                else if (i == 8) g_cfg.shadowsEnabled = g_cfg.shadowsEnabled ? 0 : 1;
                else if (i == 9) g_cfg.giEnabled = g_cfg.giEnabled ? 0 : 1;
                else if(i==10)g_cfg.aoEnabled=!g_cfg.aoEnabled;
                else if(i==17)g_cfg.historyReprojection=!g_cfg.historyReprojection;
                else if(i==18)g_cfg.cloudCache=!g_cfg.cloudCache;
                else if(i==19){
                    g_cfg.lightCache=!g_cfg.lightCache;
                    rt_enable_light_cache(g_cfg.lightCache!=0);
                }
                markRenderCustom();
                config_save();
                return;
            }
        }
        return;
    }

    if (g_optTab == TAB_GRAPHICS) {
        for (int i = 0; i < SLIDERS; ++i) {
            // reserved rows are the cycling switches: they handle their
            // own clicks below; a locked row does nothing at all
            if (sliderIsCycleRow(i) || sliderLocked(i)) continue;
            int tx, ty, tw, th;
            sliderTrackRect(i, tx, ty, tw, th);
            if (inRect(x, y, tx - 6, ty - 8, tw + 12, th + 16)) {
                g_dragSlider = i;
                sliderApplyMouse(i, x);
                return;
            }
        }
        for (int i = 0; i < G_CYCLES; ++i) {
            const int* r = g_cycRect[i];
            if (inRect(x, y, r[0], r[1], r[2], r[3])) {
                cycleApply(i, (x < r[0] + r[2] / 2) ? -1 : 1);
                return;
            }
        }
    } else if (g_optTab == TAB_ATMOS) {
        for (int i = 0; i < ATMO_ROW_COUNT; ++i) {
            const AtmoRowDef& d = ATMO_ROWS[i];
            int ry = rnRowY(i);
            if (ry < opViewBottom() - 40 || ry > opViewTop() + 40) continue;
            if (d.kind == AC_RESET) {
                int bx = opContentX(), by = ry + 2, bw = 210, bh = RN_CTRL_H;
                if (inRect(x, y, bx, by, bw, bh)) {
                    atmoResetDefaults();
                    config_save();
                    return;
                }
            } else if (d.kind == AC_TOGGLE) {
                int bx, by, bw, bh;
                rnToggleRect(i, bx, by, bw, bh);
                if (inRect(x, y, bx, by, bw, bh)) {
                    int* p = (int*)d.ptr;
                    *p = *p ? 0 : 1;
                    config_save();
                    return;
                }
            } else if (d.kind == AC_CYCLE) {
                int bx = rnCtrlX(), by = ry + 4, bw = RN_CTRL_W, bh = RN_CTRL_H;
                if (inRect(x, y, bx, by, bw, bh)) {
                    int* p = (int*)d.ptr;
                    int dir = (x < bx + bw / 2) ? -1 : 1;
                    *p = (*p + dir + d.cycleCount) % d.cycleCount;
                    config_save();
                    return;
                }
            } else if (d.kind == AC_SLIDER_F || d.kind == AC_SLIDER_I) {
                int bx, by, bw, bh;
                rnSliderRect(i, bx, by, bw, bh);
                if (inRect(x, y, bx - 6, by - 8, bw + 12, bh + 16)) {
                    g_dragSlider = i;
                    atmoSliderApply(i, x);
                    return;
                }
            }
        }
    } else if (g_optTab == TAB_OVERLAY) {
        int bx, by, bw, bh;
        for (int k = 0; k < 8; ++k) {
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
    } else if (g_optTab == TAB_KEYBIND) {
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
// the renderer dropdown unfolds
g_ddAnim = smoothTo(g_ddAnim, g_ddOpen >= 0 ? 1.f : 0.f, 0.06f, g_dt);
}

// a slider drag follows the mouse (called from uiSetMouse while the
// button is held)
void uiOptionsMouseDrag() {
    if (g_dragSlider < 0) return;
    if (g_optTab == TAB_RENDERER) rnSliderApplyMouse(g_dragSlider, g_mx);
    else if (g_optTab == TAB_GRAPHICS) sliderApplyMouse(g_dragSlider, g_mx);
    else if (g_optTab == TAB_OVERLAY) overlaySliderApply(g_dragSlider, g_mx);
    else if (g_optTab == TAB_ATMOS) atmoSliderApply(g_dragSlider, g_mx);
    else if (g_optTab == TAB_INFRA && g_dragSlider == IF_DRAG_SPLIT)
        infraSplitApply(g_mx);
}
void uiOptionsMouseUp() { g_dragSlider = -1; }
void uiOptionsEndInteract() { g_bindWait = -1; g_dragSlider = -1; }
void uiOptionsCloseOverlay() { g_bindWait = -1; g_dragSlider = -1; g_ddOpen = -1; }
void uiOptionsSetTab(int tab) { setOptTab(tab); }
bool uiOptionsWaitingForKey() { return g_bindWait >= 0; }

void uiOptionsBindKeySym(int ks) {
if (g_bindWait < 0) return;
if (ks != XK_Escape) {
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

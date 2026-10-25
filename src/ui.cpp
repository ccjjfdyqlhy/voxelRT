#include "ui.h"
#include "config.h"
#include "savegame.h"
#include "hwinfo.h"
#include "textures.h"
#include "materials.h"
#include "lanapixel_font.h"   // baked LanaPixel bitmap atlas (tools/bake_font.py)
#include "third_party_notices.h" // generated from THIRD_PARTY_NOTICES.md (tools/gen_notices.py)
#include "title_intro.h"      // startup title sequence (timeline + layout)
#include <GL/gl.h>
#include <X11/Xlib.h>
#include <X11/keysym.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// ---------------------------------------------------------------- animation
// Every animated value is a plain float that is eased towards its target
// once per frame. The easing is frame-rate independent (exponential
// smoothing with a time constant), so the motion is identical at 30, 60 or
// 144 fps and a dropped frame does not change the shape of the curve.
//
// g_fade is the global alpha multiplier of the whole screen. The screen
// cross-fade draws the outgoing screen with 1-t and the incoming one with t,
// so every colour the screen sets is scaled by it (see setCol).

float g_fade = 1.f;      // global alpha multiplier (screen cross-fade)
float g_dt = 1.f / 60.f; // seconds since the previous frame
bool  g_lmbDown = false; // the left mouse button is held down

float clamp01(float v) { return v < 0.f ? 0.f : (v > 1.f ? 1.f : v); }

// ease `cur` towards `target` with the time constant `tau` (seconds).
// tau = 0.05 settles in about 150 ms; the smaller it is, the snappier.
float smoothTo(float cur, float target, float tau, float dt) {
    if (tau <= 0.f) return target;
    const float k = 1.f - expf(-dt / tau);
    return cur + (target - cur) * k;
}

// the entrance curve (t in 0..1): fast out, soft landing
float easeOutCubic(float t) {
    t = clamp01(t);
    const float u = 1.f - t;
    return 1.f - u * u * u;
}

// Every colour the UI sets goes through here, so the screen fade can scale
// the alpha of a whole screen at once.
void setCol(float r, float g, float b, float a) {
    glColor4f(r, g, b, a * g_fade);
}

// ---- widget state
// Hover and press feedback is eased instead of switched, so a button
// brightens and settles instead of snapping. The state is kept in a small
// ring of slots keyed by an id (the label's address is a stable key: the
// labels are string literals).
struct WidgetAnim {
    unsigned key = 0;
    float hover = 0.f;
    float press = 0.f;
};
constexpr int WIDGET_SLOTS = 64;
WidgetAnim g_widgets[WIDGET_SLOTS];
int g_widgetNext = 0;

WidgetAnim& widgetFor(unsigned key) {
    for (int i = 0; i < WIDGET_SLOTS; ++i)
        if (g_widgets[i].key == key) return g_widgets[i];
    WidgetAnim& w = g_widgets[g_widgetNext];
    g_widgetNext = (g_widgetNext + 1) % WIDGET_SLOTS;
    w.key = key; w.hover = 0.f; w.press = 0.f;
    return w;
}

// a stable id for a widget: the label's address plus its position, so two
// buttons with the same text (the OPEN button of every scene row) keep their
// own state.
unsigned widgetKey(const char* label, int x, int y) {
    unsigned h = (unsigned)(uintptr_t)label;
    h = (h >> 4) ^ (h * 2654435761u);
    h ^= (unsigned)x * 0x9E3779B1u;
    h ^= (unsigned)y * 0x85EBCA6Bu;
    return h | 1u;
}

// The widget id must not change while a screen slides in, so the transition
// shift is taken out of the position (defined with the screen state).
int widgetX(float x);
int widgetY(float y);

// the same for a widget that is identified by a number (the toggles, the
// cycle rows, the dropdowns)
unsigned widgetKeyId(int id, int x, int y) {
    unsigned h = (unsigned)id * 2654435761u;
    h ^= (unsigned)x * 0x9E3779B1u;
    h ^= (unsigned)y * 0x85EBCA6Bu;
    return h | 1u;
}

// eased hover amount (0..1) of a widget
float hoverAnim(unsigned key, bool hovered) {
    WidgetAnim& w = widgetFor(key);
    w.hover = smoothTo(w.hover, hovered ? 1.f : 0.f, 0.055f, g_dt);
    return w.hover;
}

// eased press amount (0..1) of a widget
float pressAnim(unsigned key, bool down) {
    WidgetAnim& w = widgetFor(key);
    w.press = smoothTo(w.press, down ? 1.f : 0.f, 0.045f, g_dt);
    return w.press;
}

// ---------------------------------------------------------------- font
// LanaPixel baked atlas: ASCII 32..126, 1bpp bit-packed, row 0 = top.
GLuint g_fontTex = 0;

int glyphFor(char c) {
    int i = (unsigned char)c - LP_FIRST;
    return (i >= 0 && i < LP_COUNT) ? i : 0; // unknown -> space
}

void buildFont() {
    std::vector<uint8_t> px(LP_ATLAS_W * LP_ATLAS_H * 4);
    for (int y = 0; y < LP_ATLAS_H; ++y)
        for (int x = 0; x < LP_ATLAS_W; ++x) {
            bool on = (LP_BITS[(y * LP_ATLAS_W + x) / 8] >> (7 - x % 8)) & 1;
            // flip rows: texture row 0 = bottom
            int idx = (((LP_ATLAS_H - 1 - y) * LP_ATLAS_W) + x) * 4;
            px[idx + 0] = 255; px[idx + 1] = 255; px[idx + 2] = 255;
            px[idx + 3] = on ? 255 : 0;
        }
    glGenTextures(1, &g_fontTex);
    glBindTexture(GL_TEXTURE_2D, g_fontTex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, LP_ATLAS_W, LP_ATLAS_H, 0, GL_RGBA,
                 GL_UNSIGNED_BYTE, px.data());
}

// draw text; (x, y) = left edge of the em box baseline row (em box bottom)
//
// The atlas is sampled with GL_NEAREST, so the glyph quads have to be texel
// exact: the fragment centres must land on the texel centres. A fractional
// origin (centred labels, half-pixel offsets) shifts the sampling by half a
// texel and silently drops the last column of every glyph - the letters come
// out with a missing left/right pixel column. Therefore the origin and the
// quad size are snapped to whole pixels here.
void drawText(float x, float y, float scale, const char* s) {
    x = floorf(x + 0.5f);
    y = floorf(y + 0.5f);
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, g_fontTex);
    glBegin(GL_QUADS);
    for (const char* p = s; *p; ++p) {
        int g = glyphFor(*p);
        int w = LP_W[g], h = LP_H[g];
        if (w > 0 && h > 0) {
            float qx = x + LP_XOFF[g] * scale;
            float qy = y + (LP_CELL_H - LP_YTOP[g] - h) * scale;
            // whole-pixel quads keep the texel grid aligned with the pixels
            float qw = roundf(w * scale); if (qw < 1.f) qw = 1.f;
            float qh = roundf(h * scale); if (qh < 1.f) qh = 1.f;
            float u0 = (float)(g * LP_CELL_W + LP_XOFF[g]) / LP_ATLAS_W;
            float u1 = u0 + (float)w / LP_ATLAS_W;
            float v0 = (float)(LP_CELL_H - LP_YTOP[g] - h) / LP_CELL_H;
            float v1 = (float)(LP_CELL_H - LP_YTOP[g]) / LP_CELL_H;
            glTexCoord2f(u0, v0); glVertex2f(qx, qy);
            glTexCoord2f(u1, v0); glVertex2f(qx + qw, qy);
            glTexCoord2f(u1, v1); glVertex2f(qx + qw, qy + qh);
            glTexCoord2f(u0, v1); glVertex2f(qx, qy + qh);
        }
        x += LP_ADV[g] * scale;
    }
    glEnd();
    glDisable(GL_TEXTURE_2D);
}

int textW(const char* s, float scale) {
    int w = 0;
    for (const char* p = s; *p; ++p) w += LP_ADV[glyphFor(*p)];
    return (int)(w * scale);
}

void drawTextCentered(float cx, float cy, float scale, const char* s) {
    drawText(cx - textW(s, scale) * 0.5f, cy - LP_EM * 0.5f * scale, scale, s);
}

// ---------------------------------------------------------------- primitives
void rect(float x, float y, float w, float h, float r, float g, float b, float a) {
    setCol(r, g, b, a);
    glBegin(GL_QUADS);
    glVertex2f(x, y);         glVertex2f(x + w, y);
    glVertex2f(x + w, y + h); glVertex2f(x, y + h);
    glEnd();
}

void borderRect(float x, float y, float w, float h, float t,
                float r, float g, float b, float a) {
    rect(x, y, w, t, r, g, b, a);
    rect(x, y + h - t, w, t, r, g, b, a);
    rect(x, y, t, h, r, g, b, a);
    rect(x + w - t, y, t, h, r, g, b, a);
}

void circle(float cx, float cy, float rad, float r, float g, float b, float a) {
    setCol(r, g, b, a);
    glBegin(GL_TRIANGLE_FAN);
    glVertex2f(cx, cy);
    for (int i = 0; i <= 24; ++i) {
        float ang = i / 24.0f * 6.2831853f;
        glVertex2f(cx + cosf(ang) * rad, cy + sinf(ang) * rad);
    }
    glEnd();
}

void matColor(uint8_t m, float& r, float& g, float& b) {
    if (tex_is_texture(m)) { tex_color(m, r, g, b); return; }
    matIconColor(m, r, g, b);   // flat colour from the material table
}

void drawIcon(uint8_t mat, int shape, float cx, float cy, float size) {
    float r, g, b;
    matColor(mat, r, g, b);
    if (shape == SHAPE_SPHERE)      circle(cx, cy, size * 0.5f, r, g, b, 1.f);
    else                            rect(cx - size * 0.5f, cy - size * 0.5f,
                                         size, size, r, g, b, 1.f);
}

bool button(float x, float y, float w, float h, const char* label,
            int mx, int my, float scale = 1.5f) {
    const bool hover = mx >= x && mx < x + w && my >= y && my < y + h;
    const unsigned key = widgetKey(label, widgetX(x), widgetY(y));
    // the hover colour and the press dim are eased, so the button warms up
    // and settles instead of snapping between two states
    const float hv = hoverAnim(key, hover);
    const float pr = pressAnim(key, hover && g_lmbDown);
    const float k = hv * (1.f - pr * 0.35f);
    rect(x, y, w, h,
         0.10f + (0.35f - 0.10f) * k, 0.10f + (0.55f - 0.10f) * k,
         0.14f + (0.85f - 0.14f) * k, 0.85f + 0.05f * k);
    borderRect(x, y, w, h, 1.5f, 0.7f + 0.3f * k, 0.7f + 0.3f * k,
               0.75f + 0.25f * k, 1.f);
    setCol(1.f, 1.f, 1.f, 0.85f + 0.15f * k);
    drawTextCentered(x + w * 0.5f, y + h * 0.5f, scale, label);
    return hover;
}

// dimmed (non-clickable) button look
void buttonDisabled(float x, float y, float w, float h, const char* label,
                    float scale = 1.5f) {
    rect(x, y, w, h, 0.08f, 0.08f, 0.10f, 0.7f);
    borderRect(x, y, w, h, 1.5f, 0.4f, 0.4f, 0.45f, 0.8f);
    setCol(0.45f, 0.45f, 0.50f, 1.f);
    drawTextCentered(x + w * 0.5f, y + h * 0.5f, scale, label);
}

// ---------------------------------------------------------------- glass
// Borderless translucent "glass" button for the left-docked menu / pause
// screens: colourless (or faintly tinted) glass that only picks up white
// while hovered. (r,g,b,a) is the base tint of the glass pane.
const float GLASS_CLEAR[4] = { 1.f, 1.f, 1.f, 0.06f };       // colourless
const float GLASS_TEAL[4]  = { 0.10f, 0.72f, 0.62f, 0.30f }; // "continue"

bool glassButton(float x, float y, float w, float h, const char* label,
                 int mx, int my, const float tint[4], float scale = 1.5f,
                 float alpha = 1.f) {
    const bool hover = mx >= x && mx < x + w && my >= y && my < y + h;
    const unsigned key = widgetKey(label, widgetX(x), widgetY(y));
    const float hv = hoverAnim(key, hover);
    const float pr = pressAnim(key, hover && g_lmbDown);
    // the white pickup eases in; the press pulls the tint back down
    const float k = hv * (1.f - pr * 0.4f);
    float r = tint[0], g = tint[1], b = tint[2], a = tint[3];
    r += (1.f - r) * 0.5f * k;
    g += (1.f - g) * 0.5f * k;
    b += (1.f - b) * 0.5f * k;
    a += 0.18f * k;
    rect(x, y, w, h, r, g, b, a * alpha);
    // glass sheen: a faint top highlight strip (NOT a border)
    rect(x, y + h - 2.f, w, 2.f, 1.f, 1.f, 1.f,
         (0.10f + 0.12f * k) * alpha);
    setCol(1.f, 1.f, 1.f, alpha);
    drawText(x + 18.f, y + (h - LP_EM * scale) * 0.5f, scale, label);
    return hover;
}

void glassButtonDisabled(float x, float y, float w, float h, const char* label,
                         float scale = 1.5f, float alpha = 1.f) {
    rect(x, y, w, h, 1.f, 1.f, 1.f, 0.03f * alpha);
    rect(x, y + h - 2.f, w, 2.f, 1.f, 1.f, 1.f, 0.05f * alpha);
    setCol(0.45f, 0.45f, 0.50f, alpha);
    drawText(x + 18.f, y + (h - LP_EM * scale) * 0.5f, scale, label);
}

// ---------------------------------------------------------------- catalog
struct CatEntry { uint8_t mat; int shape; std::string label; std::string name; };

std::vector<CatEntry> g_catEntries;   // built once in uiInit (builtins + textures)

// One block item per material (placement size is a mode: Shift+wheel), plus a
// sphere item for the decorative materials. Blocks of different sizes mix
// freely inside a large cell, each snapped to its own grid.
const CatEntry CATALOG_BUILTIN[] = {
    { MAT_QUARTZ,  SHAPE_BLOCK,  "Quartz",      "QUARTZ BLOCK" },
    { MAT_MIRROR,  SHAPE_BLOCK,  "Mirror",      "MIRROR BLOCK" },
    { MAT_GOLD,    SHAPE_BLOCK,  "Gold",        "GOLD BLOCK" },
    { MAT_GLASS,   SHAPE_BLOCK,  "Glass",       "GLASS BLOCK" },
    { MAT_ACRYLIC, SHAPE_BLOCK,  "Acrylic",     "ACRYLIC BLOCK" },
    { MAT_LIGHT,   SHAPE_BLOCK,  "Light",       "LIGHT BLOCK" },
    { MAT_STONE,   SHAPE_BLOCK,  "Stone",       "STONE BLOCK" },
    { MAT_DIRT,    SHAPE_BLOCK,  "Dirt",        "DIRT BLOCK" },
    { MAT_PLANT,   SHAPE_BLOCK,  "Plant",       "PLANT BLOCK" },
    { MAT_GRASS,   SHAPE_BLOCK,  "Grass",       "GRASS BLOCK" },
    { MAT_SAND,    SHAPE_BLOCK,  "Sand",        "SAND BLOCK" },
    { MAT_SNOW,    SHAPE_BLOCK,  "Snow",        "SNOW BLOCK" },
    { MAT_WATER,   SHAPE_BLOCK,  "Water",       "WATER BLOCK" },
    { MAT_QUARTZ,  SHAPE_SPHERE, "Quartz Ball", "QUARTZ SPHERE" },
    { MAT_MIRROR,  SHAPE_SPHERE, "Mirror Ball", "MIRROR SPHERE" },
    { MAT_GOLD,    SHAPE_SPHERE, "Gold Ball",   "GOLD SPHERE" },
    { MAT_GLASS,   SHAPE_SPHERE, "Glass Ball",  "GLASS SPHERE" },
    { MAT_ACRYLIC, SHAPE_SPHERE, "Acrylic Ball","ACRYLIC SPHERE" },
    { MAT_LIGHT,   SHAPE_SPHERE, "Light Ball",  "LIGHT SPHERE" },
};
const int CATALOG_BUILTIN_N = sizeof(CATALOG_BUILTIN) / sizeof(CATALOG_BUILTIN[0]);

void catRefilter(); // defined with the catalog layout below

// the natural series of the material table (materials.cfg) contributes one
// block item per material; built-in naturals are already listed above
void buildCatalog() {
    g_catEntries.clear();
    for (int i = 0; i < CATALOG_BUILTIN_N; ++i) g_catEntries.push_back(CATALOG_BUILTIN[i]);
    for (int i = 0; i < materialCount(); ++i) {
        const MaterialDef* d = materialAt(i);
        if (!d || !d->natural || d->id < MAT_TREE_BASE) continue;
        if (d->id < 246 && d->id >= MAT_TREE_BASE + 9) continue; // gaps in the series
        std::string n = d->name;
        g_catEntries.push_back({ d->id, SHAPE_BLOCK, n, n + " BLOCK" });
    }
    // each texture material contributes one block item and one sphere item
    for (int i = 0; i < tex_count(); ++i) {
        const VoxelTexture* t = tex_get(i);
        std::string n = t->name.empty() ? "Tex" : t->name;
        g_catEntries.push_back({ tex_mat(i), SHAPE_BLOCK,  n,           n + " TEXTURE" });
        g_catEntries.push_back({ tex_mat(i), SHAPE_SPHERE, n + " Ball", n + " TEXTURE SPHERE" });
    }
    catRefilter();
}

int catalogN() { return (int)g_catEntries.size(); }

// ---------------------------------------------------------------- screens
enum Screen { SCR_GAME = 0, SCR_PAUSE, SCR_OPTIONS, SCR_MAIN, SCR_SCENES };
// Tabs run display -> render core -> world content -> hardware -> system.
// The indexes are part of the VOXELRT_SMOKE_UI contract, so they are named.
enum OptTab { TAB_GRAPHICS = 0, TAB_OVERLAY, TAB_RENDERER, TAB_INFRA, TAB_KEYBIND, TAB_LEGAL };
constexpr int OPT_TAB_COUNT = 6;

int  g_winW = 0, g_winH = 0;
Item g_slots[9] = {};
int  g_sel = 0;
bool g_catalog = false;
int  g_screen = SCR_MAIN;
int  g_optionsFrom = SCR_MAIN; // where options was opened from (pause or main)
int  g_optTab = TAB_GRAPHICS;
int  g_bindWait = -1;
int  g_dragSlider = -1;
int  g_ddOpen = -1;   // open renderer dropdown: 0 = preset, 1 = temporal,
                      // 2 = clouds, 3 = tonemap
bool g_quitApp = false;
bool g_backToMenu = false;
bool g_openPending = false;
char g_openScene[64] = "";
char g_lastScene[64] = "";  // cached CONTINUE target
int  g_mx = 0, g_my = 0;
unsigned g_uiTick = 0;      // frame counter (text caret blink)

// ---------------------------------------------------------------- transition
// The screens do not swap: the outgoing one fades out while the incoming one
// fades in and slides into place. g_trans runs from 0 (old screen) to 1 (new
// screen); the screen fade multiplies every colour the screen draws.
int   g_screenPrev = SCR_MAIN;
float g_trans = 1.f;
bool  g_transOn = false;

// The offset the incoming screen slides by. The layout helpers add it, so the
// drawn position and the hit test always agree. It is rounded to whole
// pixels: the bitmap font is sampled with GL_NEAREST and a fractional origin
// would drop a pixel column off every glyph.
float g_uiShiftX = 0.f, g_uiShiftY = 0.f;

// ---- animated state
// The item catalog eases open and closed (g_catAnim); the panel slides with
// it (g_catShiftY, whole pixels).
float g_catAnim = 0.f;
int   g_catShiftY = 0;
// The hotbar: the selection frame glides to the selected slot and the item
// pops when the selection or the content of a slot changes.
float   g_hotSelX = 0.f, g_hotSelY = 0.f;
float   g_hotPop = 0.f;
int     g_hotPrevSel = -1;
uint32_t g_hotSig = 0;
// The options screen: the sidebar bar slides between the tabs, the content
// of a tab fades in again after a switch, the dropdown unfolds and the hint
// line fades when its text changes.
float g_sideSelY = 0.f;
float g_tabAnim = 1.f;
float g_ddAnim = 0.f;
float g_contentShiftX = 0.f;
char  g_tipShown[160] = "";
float g_tipAlpha = 0.f;

// the widget position without the transition shift: a widget that slides
// keeps its identity (and with it its hover state)
int widgetX(float x) { return (int)x - (int)g_uiShiftX; }
int widgetY(float y) { return (int)y - (int)g_uiShiftY; }

// switch the screen and start the cross-fade
void setScreen(int s) {
    if (s == g_screen) return;
    g_screenPrev = g_screen;
    g_screen = s;
    g_trans = 0.f;
    g_transOn = true;
}

// tooltip line (options footer): set by hovered controls while drawing
char g_tooltip[160];

void setTip(const char* s) {
    snprintf(g_tooltip, sizeof(g_tooltip), "%s", s);
}

// scenes screen state
std::vector<SceneMeta> g_sceneList;
char g_newName[64]  = "";
int  g_editField    = 0;   // 0 = none, 1 = new-name, 2 = rename
int  g_renameIdx    = -1;
char g_renameBuf[64] = "";
int  g_delConfirm   = -1;

void refreshScenes() { save_scene_list(g_sceneList); }

// ---------------------------------------------------------------- layout
constexpr int SLOT = 52, SGAP = 6;
int hotbarW() { return 9 * (SLOT + SGAP) - SGAP; }
int hotbarX() { return (g_winW - hotbarW()) / 2; }
int hotbarY() { return 24; }
void slotRect(int i, int& x, int& y) { x = hotbarX() + i * (SLOT + SGAP); y = hotbarY(); }

// The catalog is a compact, scrollable grid with category tabs. Entries are
// filtered by tab; the grid indexes the FILTERED list.
constexpr int CELL_W = 72, CELL_H = 58, COLS = 9, PAD = 14, HEADER = 36, FOOTER = 26;
constexpr int TAB_H = 24;
enum CatTab { CT_ALL = 0, CT_BLOCKS, CT_NATURAL, CT_TREES, CT_TEXTURES, CT_SPHERES, CT_COUNT };
const char* catTabName(int t) {
    switch (t) {
        case CT_ALL:      return "ALL";
        case CT_BLOCKS:   return "BLOCKS";
        case CT_NATURAL:  return "NATURAL";
        case CT_TREES:    return "TREES";
        case CT_TEXTURES: return "TEXTURES";
        case CT_SPHERES:  return "SPHERES";
    }
    return "?";
}
int g_catTab = CT_ALL;
std::vector<int> g_catFiltered;   // indexes into g_catEntries, built by catRefilter
int g_catScroll = 0;              // scroll offset (in rows, of the filtered grid)

int catTabOf(const CatEntry& e) {
    if (e.shape == SHAPE_SPHERE) return CT_SPHERES;
    if (e.mat >= MAT_TEX_BASE && e.mat <= MAT_TEX_MAX) return CT_TEXTURES;
    if (e.mat >= MAT_TREE_BASE && e.mat < MAT_NAT_BASE) return CT_TREES;
    if (e.mat >= MAT_NAT_BASE) return CT_NATURAL;
    return CT_BLOCKS;
}
void catRefilter() {
    g_catFiltered.clear();
    for (int i = 0; i < (int)g_catEntries.size(); ++i)
        if (g_catTab == CT_ALL || catTabOf(g_catEntries[i]) == g_catTab)
            g_catFiltered.push_back(i);
    g_catScroll = 0;
}
int catN() { return (int)g_catFiltered.size(); }
int catRows() { return (catN() + COLS - 1) / COLS; }
int catVisibleRows() {
    int total = catRows();
    int maxVisible = (g_winH - PAD * 2 - HEADER - FOOTER - TAB_H) / CELL_H;
    if (maxVisible < 1) maxVisible = 1;
    return total < maxVisible ? total : maxVisible;
}
int catMaxScroll() { int m = catRows() - catVisibleRows(); return m < 0 ? 0 : m; }
int panelW()  { return PAD * 2 + COLS * CELL_W; }
int panelH()  { return PAD + HEADER + catVisibleRows() * CELL_H + FOOTER + TAB_H + PAD; }
int panelX()  { return (g_winW - panelW()) / 2 + (int)g_uiShiftX; }
int panelY()  { return (g_winH - panelH()) / 2 + (int)g_uiShiftY + g_catShiftY; }
int catTabRect(int t, int& x, int& y, int& w) {
    w = (panelW() - PAD * 2 - (CT_COUNT - 1) * 6) / CT_COUNT;
    x = panelX() + PAD + t * (w + 6);
    y = panelY() + PAD + FOOTER;
    return w;
}
// returns false when the cell is scrolled out of view (i indexes the
// FILTERED list)
bool cellRect(int i, int& x, int& y) {
    int col = i % COLS, row = i / COLS;
    int vrow = row - g_catScroll;
    if (vrow < 0 || vrow >= catVisibleRows()) return false;
    x = panelX() + PAD + col * CELL_W;
    y = panelY() + PAD + FOOTER + TAB_H + (catVisibleRows() - 1 - vrow) * CELL_H;
    return true;
}
bool inRect(int px, int py, int x, int y, int w, int h) {
    return px >= x && px < x + w && py >= y && py < y + h;
}

// pause / main menu buttons: the whole column is docked against the left
// screen edge (title, buttons and hints all share the same margin)
constexpr int PBTN_W = 320, PBTN_H = 46, PBTN_GAP = 60;
constexpr int MENU_LEFT = 72; // left margin of the docked menu column
int pauseBtnX() { return MENU_LEFT + (int)g_uiShiftX; }
int pauseBtnY(int i) { return g_winH / 2 + 40 - i * PBTN_GAP + (int)g_uiShiftY; }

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
int   g_optScrollDrag = -1;    // dragging the scrollbar: 0 none, 1 active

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

// scenes panel
constexpr int SC_W = 780, SC_H = 560, SC_ROW_H = 38, SC_MAX_ROWS = 9;
int scX() { return (g_winW - SC_W) / 2 + (int)g_uiShiftX; }
int scY() { return (g_winH - SC_H) / 2 + (int)g_uiShiftY; }
int scNewY()  { return scY() + SC_H - 108; }              // new-scene row
int scRowY(int i) { return scY() + SC_H - 168 - i * SC_ROW_H; }
void scFieldRect(int& x, int& y, int& w, int& h) {
    x = scX() + 90; y = scNewY(); w = 360; h = 32;
}
void scCreateRect(int& x, int& y, int& w, int& h) {
    x = scX() + 470; y = scNewY(); w = 140; h = 32;
}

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
//   9   TIME SPEED
//   10  RENDER ENGINE          (restart)
//   11  MAX FPS
//   12  VSYNC
//   13  SUBDIV POOL            (cycling; live sub-grid pool capacity)
// Every row shares one vertical pitch so the tab stays tidy, and the whole
// block scrolls inside the panel.
constexpr int SLIDERS = 11;      // slider rows (row 3 is the disabled one)
constexpr int G_RES_MULT = 0;    // slider row: manual internal resolution
constexpr int G_ADAPTIVE = 12;   // cycling row: adaptive resolution on/off
constexpr int G_CYCLES = 5;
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
    return SLIDERS + 3 + (i - 2);         // max fps, vsync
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
    { "FAR LOD RADIUS",   0.f, 128.f, 8.f, "Distant coarse chunk radius (0 disables LOD); caves and plants omitted" },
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
        case 9:  return &g_cfg.timeSpeed;
        default: return &g_cfg.renderScale;
    }
}

// Rows that are not sliders (their widgets are drawn by the cycle rows) and
// rows that are disabled while ADAPTIVE RES owns the resolution.
bool sliderIsCycleRow(int i) { return i == 1 || i == 10; }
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

int cycleCount(int i) { return i == 2 ? kMaxFpsCount : i == 4 ? kPoolSlotsCount : 2; }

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
    else if (i == 9)     snprintf(val, sizeof(val), "%dX", (int)v);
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
// 19 rows (0..18); the panel is tall enough that the last row stays above
// the tooltip line at opY()+20.
constexpr int RN_ROW = 30;
constexpr int RN_ROWS = 19;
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

// ---------------------------------------------------------------- key names
void keyName(int ks, char* out, int outSize) {
    const char* s = XKeysymToString((KeySym)ks);
    if (!s) s = "?";
    int i = 0;
    for (; s[i] && i < outSize - 1; ++i) out[i] = s[i]; // keep case now
    out[i] = 0;
}

// ---------------------------------------------------------------- text field
void textFieldDraw(float x, float y, float w, float h, const char* buf,
                   bool focused) {
    rect(x, y, w, h, 0.06f, 0.06f, 0.09f, 0.95f);
    if (focused) borderRect(x, y, w, h, 1.5f, 0.85f, 0.60f, 0.20f, 1.f);
    else         borderRect(x, y, w, h, 1.5f, 0.5f, 0.5f, 0.55f, 0.9f);
    char shown[80];
    bool caret = focused && ((g_uiTick / 30) % 2 == 0);
    snprintf(shown, sizeof(shown), "%s%s", buf, caret ? "_" : "");
    setCol(1.f, 1.f, 1.f, 1.f);
    drawText(x + 8.f, y + (h - LP_EM) * 0.5f, 1.0f, shown);
}

void confirmTextField() {
    if (g_editField == 1) {
        if (save_scene_name_valid(g_newName) && !save_scene_exists(g_newName) &&
            save_scene_create(g_newName)) {
            // create & play
            snprintf(g_openScene, sizeof(g_openScene), "%s", g_newName);
            g_openPending = true;
            g_newName[0] = 0;
        }
    } else if (g_editField == 2 && g_renameIdx >= 0 &&
               g_renameIdx < (int)g_sceneList.size()) {
        const char* oldName = g_sceneList[g_renameIdx].name;
        if (save_scene_name_valid(g_renameBuf) &&
            strcmp(g_renameBuf, oldName) != 0 &&
            !save_scene_exists(g_renameBuf))
            save_scene_rename(oldName, g_renameBuf);
        refreshScenes();
    }
    g_editField = 0;
    g_renameIdx = -1;
}

// ---------------------------------------------------------------- scenes clicks
void scenesClick(int x, int y) {
    int prevConfirm = g_delConfirm; // any click other than the same DEL resets
    g_delConfirm = -1;
    // back button
    if (inRect(x, y, scX() + 12, scY() + 12, 120, 34)) {
        uiEnterMenu();
        return;
    }
    // new-scene field + create button
    int fx, fy, fw, fh;
    scFieldRect(fx, fy, fw, fh);
    if (inRect(x, y, fx, fy, fw, fh)) {
        g_editField = 1; g_renameIdx = -1;
        return;
    }
    int cx, cy, cw, ch;
    scCreateRect(cx, cy, cw, ch);
    if (inRect(x, y, cx, cy, cw, ch)) {
        g_editField = 1;
        confirmTextField();
        return;
    }
    // scene rows
    int n = (int)g_sceneList.size();
    if (n > SC_MAX_ROWS) n = SC_MAX_ROWS;
    for (int i = 0; i < n; ++i) {
        int ry = scRowY(i);
        if (!inRect(x, y, scX() + 12, ry, SC_W - 24, SC_ROW_H - 4)) continue;
        // buttons: OPEN / REN / DEL (right-aligned)
        int bx = scX() + SC_W - 12 - 70; // OPEN
        if (inRect(x, y, bx, ry + 4, 70, 26)) {
            snprintf(g_openScene, sizeof(g_openScene), "%s",
                     g_sceneList[i].name);
            g_openPending = true;
            return;
        }
        bx -= 66; // REN
        if (inRect(x, y, bx, ry + 4, 60, 26)) {
            g_editField = 2;
            g_renameIdx = i;
            snprintf(g_renameBuf, sizeof(g_renameBuf), "%s",
                     g_sceneList[i].name);
            return;
        }
        bx -= 66; // DEL
        if (inRect(x, y, bx, ry + 4, 60, 26)) {
            if (prevConfirm == i) {
                save_scene_delete(g_sceneList[i].name);
                refreshScenes();
            } else {
                g_delConfirm = i; // second click confirms
            }
            return;
        }
        // row body click: cancel any rename edit
        g_editField = 0; g_renameIdx = -1;
        return;
    }
    // clicked empty space: unfocus
    g_editField = 0; g_renameIdx = -1;
}

} // namespace

// defined with the drawing code (outside the anonymous namespace)
int optContentHeight();

// ---------------------------------------------------------------- public API
void uiInit(int winW, int winH) {
    g_winW = winW; g_winH = winH;
    buildFont();
    buildCatalog();
}

void uiShutdown() {
    if (g_fontTex) { glDeleteTextures(1, &g_fontTex); g_fontTex = 0; }
}

int uiSlotCount() { return 9; }
int uiSelectedSlot() { return g_sel; }
void uiSelectSlot(int i) { if (i >= 0 && i < 9) g_sel = i; }
void uiCycleSlot(int dir) { g_sel = (g_sel + dir + 9) % 9; }
void uiClearSlot() { g_slots[g_sel] = Item{ MAT_EMPTY, SHAPE_BLOCK }; }
void uiGetSlots(Item* out) { for (int i = 0; i < 9; ++i) out[i] = g_slots[i]; }
void uiSetSlots(const Item* in) { for (int i = 0; i < 9; ++i) g_slots[i] = in[i]; }

const Item* uiSelectedItem() {
    return g_slots[g_sel].mat == MAT_EMPTY ? nullptr : &g_slots[g_sel];
}

const char* uiSelectedLabel() {
    if (g_slots[g_sel].mat == MAT_EMPTY) return "EMPTY";
    for (int i = 0; i < catalogN(); ++i)
        if (g_catEntries[i].mat == g_slots[g_sel].mat &&
            g_catEntries[i].shape == g_slots[g_sel].shape)
            return g_catEntries[i].name.c_str();
    return "?";
}

bool uiMenuOpen() { return g_catalog; }
void uiOptionsScroll(int dir) {
    const float step = 64.f; // one wheel notch
    // measure the content here as well: the first wheel event can arrive
    // before uiDraw has computed the limits
    const float maxScroll = (float)(optContentHeight() - opViewH());
    g_optScrollMax = maxScroll > 0.f ? maxScroll : 0.f;
    g_optScrollTarget += (dir > 0 ? -step : step);
    if (g_optScrollTarget < 0.f) g_optScrollTarget = 0.f;
    if (g_optScrollTarget > g_optScrollMax) g_optScrollTarget = g_optScrollMax;
}

void uiSetMenuOpen(bool open) { g_catalog = open; g_catScroll = 0; }

void uiCatalogScroll(int dir) {
    g_catScroll += dir;
    int m = catMaxScroll();
    if (g_catScroll < 0) g_catScroll = 0;
    if (g_catScroll > m) g_catScroll = m;
}

bool uiPauseOpen()   { return g_screen == SCR_PAUSE; }
bool uiOptionsOpen() { return g_screen == SCR_OPTIONS; }
void uiOpenPause()   { setScreen(SCR_PAUSE); }
void uiResume()      { setScreen(SCR_GAME); g_bindWait = -1; g_dragSlider = -1; }
void uiOptionsTab(int tab) { setOptTab(tab); }

void uiShowOptions() { setScreen(SCR_OPTIONS); }
void uiBackToPause() { setScreen(g_optionsFrom); g_bindWait = -1;
                       g_dragSlider = -1; g_ddOpen = -1; }

bool uiAnyOverlayOpen() { return g_catalog || g_screen != SCR_GAME; }

bool uiMenuMode() {
    return g_screen == SCR_MAIN || g_screen == SCR_SCENES ||
           (g_screen == SCR_OPTIONS && g_optionsFrom == SCR_MAIN);
}
bool uiMainOpen()   { return g_screen == SCR_MAIN; }
bool uiScenesOpen() { return g_screen == SCR_SCENES; }

void uiEnterMenu() {
    setScreen(SCR_MAIN);
    g_bindWait = -1; g_dragSlider = -1; g_ddOpen = -1;
    g_editField = 0; g_renameIdx = -1; g_delConfirm = -1;
    g_catalog = false;
    if (!save_last_scene(g_lastScene, sizeof(g_lastScene))) g_lastScene[0] = 0;
}

bool uiTakeOpenScene(char* out, size_t n) {
    if (!g_openPending) return false;
    g_openPending = false;
    snprintf(out, n, "%s", g_openScene);
    return true;
}

bool uiTakeQuitApp()    { bool q = g_quitApp;    g_quitApp = false;    return q; }
bool uiTakeBackToMenu() { bool q = g_backToMenu; g_backToMenu = false; return q; }

bool uiWaitingForKey() { return g_bindWait >= 0; }

void uiBindKeySym(int ks) {
    if (g_bindWait < 0) return;
    if (ks != XK_Escape) {
        g_cfg.bind[g_bindWait] = ks;
        config_save();               // dynamic save on change
    }
    g_bindWait = -1;
}

bool uiTextKey(int keysym, const char* text) {
    if (g_screen != SCR_SCENES || g_editField == 0) return false;
    if (keysym == XK_Escape) { g_editField = 0; g_renameIdx = -1; return true; }
    if (keysym == XK_Return || keysym == XK_KP_Enter) {
        confirmTextField();
        return true;
    }
    char* buf = (g_editField == 1) ? g_newName : g_renameBuf;
    size_t cap = 40;
    size_t len = strlen(buf);
    if (keysym == XK_BackSpace) {
        if (len > 0) buf[len - 1] = 0;
        return true;
    }
    if (text) {
        for (const char* p = text; *p; ++p) {
            unsigned char c = (unsigned char)*p;
            if (c < 32 || c > 126) continue;
            if (len >= cap) break;
            // keep only scene-name characters
            if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') || c == ' ' || c == '_' || c == '-'))
                continue;
            buf[len++] = (char)c;
        }
        buf[len] = 0;
    }
    return true; // while editing, swallow all keys
}

void uiSetMouse(int x, int yTop) {
    g_mx = x; g_my = g_winH - yTop;
    if (g_dragSlider >= 0 && g_lmbDown) {
        if (g_optTab == TAB_RENDERER) rnSliderApplyMouse(g_dragSlider, g_mx);
        else if (g_optTab == TAB_GRAPHICS) sliderApplyMouse(g_dragSlider, g_mx);
        else if (g_optTab == TAB_OVERLAY) overlaySliderApply(g_dragSlider, g_mx);
        else if (g_optTab == TAB_INFRA && g_dragSlider == IF_DRAG_SPLIT)
            infraSplitApply(g_mx);
    }
}

void uiMouseUp() { g_lmbDown = false; g_dragSlider = -1; }

void uiClick(int x, int yTop) {
    int y = g_winH - yTop;
    g_mx = x; g_my = y;
    g_lmbDown = true;

    if (g_screen == SCR_MAIN) {
        for (int i = 0; i < 4; ++i) {
            if (!inRect(x, y, pauseBtnX(), pauseBtnY(i), PBTN_W, PBTN_H)) continue;
            if (i == 0) { // CONTINUE
                if (g_lastScene[0]) {
                    snprintf(g_openScene, sizeof(g_openScene), "%s", g_lastScene);
                    g_openPending = true;
                }
            } else if (i == 1) { // SCENES
                setScreen(SCR_SCENES);
                g_editField = 0; g_renameIdx = -1; g_delConfirm = -1;
                refreshScenes();
            } else if (i == 2) { // OPTIONS
                g_optionsFrom = SCR_MAIN;
                setScreen(SCR_OPTIONS);
            } else {             // QUIT
                g_quitApp = true;
            }
            return;
        }
        return;
    }

    if (g_screen == SCR_SCENES) { scenesClick(x, y); return; }

    if (g_screen == SCR_PAUSE) {
        for (int i = 0; i < 3; ++i) {
            if (!inRect(x, y, pauseBtnX(), pauseBtnY(i), PBTN_W, PBTN_H)) continue;
            if (i == 0)      uiResume();
            else if (i == 1) { g_optionsFrom = SCR_PAUSE; uiShowOptions(); }
            else             g_backToMenu = true; // SAVE & MENU
            return;
        }
        return;
    }

    if (g_screen == SCR_OPTIONS) {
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
            const int toggles[7] = {4,6,8,9,10,17,18};
            for(int k=0;k<7;++k) {
                int i = toggles[k];
                rnToggleRect(i, bx, by, bw, bh);
                if (inRect(x, y, bx, by, bw, bh)) {
                    if (i == 4)      g_cfg.renderDenoise = g_cfg.renderDenoise ? 0 : 1;
                    else if (i == 6) g_cfg.renderFreeze = g_cfg.renderFreeze ? 0 : 1;
                    else if (i == 8) g_cfg.shadowsEnabled = g_cfg.shadowsEnabled ? 0 : 1;
                    else if (i == 9) g_cfg.giEnabled = g_cfg.giEnabled ? 0 : 1;
                    else if(i==10)g_cfg.aoEnabled=!g_cfg.aoEnabled;
                    else if(i==17)g_cfg.historyReprojection=!g_cfg.historyReprojection;
                    else g_cfg.cloudCache=!g_cfg.cloudCache;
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

    // game screen: hotbar + catalog
    for (int i = 0; i < 9; ++i) {
        int sx, sy; slotRect(i, sx, sy);
        if (inRect(x, y, sx, sy, SLOT, SLOT)) { g_sel = i; return; }
    }
    if (!g_catalog) return;
    // category tabs
    for (int t = 0; t < CT_COUNT; ++t) {
        int tx, ty, tw;
        catTabRect(t, tx, ty, tw);
        if (inRect(x, y, tx, ty, tw, TAB_H)) {
            if (g_catTab != t) { g_catTab = t; catRefilter(); }
            return;
        }
    }
    for (int i = 0; i < catN(); ++i) {
        int cx, cy;
        if (!cellRect(i, cx, cy)) continue;
        if (inRect(x, y, cx, cy, CELL_W, CELL_H)) {
            const CatEntry& e = g_catEntries[g_catFiltered[i]];
            g_slots[g_sel] = Item{ e.mat, e.shape };
            return;
        }
    }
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
        case TAB_RENDERER: last = 6 + 18 * RN_ROW;           below = 4;  break;
        case TAB_OVERLAY:  last = 6 + 11 * RN_ROW;           below = 4;  break;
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

// ---------------------------------------------------------------- title
// The startup title sequence lives in title_intro.cpp (timeline, layout,
// easing); this file draws it with the baked font. The sequence plays once:
// the full name appears one word per line, its four first letters pop and
// gather into "V2RT", the mark re-centres and glides into the menu column,
// and only then the buttons and the hint line join it.

// the resting title geometry of the left-docked menu column
static float menuTitleY() {
    return (float)pauseBtnY(0) + PBTN_GAP + 60.f - LP_EM * 2.f;
}
static float menuTitleScale() { return 4.f; }
static const char* MENU_TITLE = TITLE_INTRO_MARK;

// font metrics the title composition needs (kept in sync with ui.cpp's font)
static void titleFeedMetrics() {
    TitleIntroMetrics m{};
    m.em = (float)LP_EM;
    for (int i = 0; i < 4; ++i) {
        m.adv[i] = LP_ADV[glyphFor(TITLE_INTRO_MARK[i])];
        m.wordAdv[i] = textW(titleIntroWord(i), 1.f);
    }
    titleIntroSetMetrics(m);
    TitleIntroAnchor a{};
    a.winW = (float)g_winW;
    a.winH = (float)g_winH;
    a.markLeft = (float)pauseBtnX();
    a.markY = menuTitleY();
    a.markScale = menuTitleScale();
    titleIntroSetAnchor(a);
}

// linear blend helper for the title's colour transitions
static float mixf(float a, float b, float p) { return a + (b - a) * p; }

// draw one string centred on (cx, cy) - the centre of its em box
static void drawTextCenteredF(float cx, float cy, float scale, const char* s,
                              float r, float g, float b, float a) {
    setCol(r, g, b, a);
    drawText(cx - (float)textW(s, scale) * 0.5f, cy - LP_EM * scale * 0.5f, scale, s);
}

// The title scene arrives from an opaque deep grey; while the name is on
// screen it is fully covered, then it clears and returns as a light veil
// behind the resting menu.
static void titleSceneVeil(float dim) {
    if (dim <= 0.002f) return;
    rect(0.f, 0.f, (float)g_winW, (float)g_winH, 0.055f, 0.060f, 0.075f, dim);
}

static void drawTitleSequence() {
    const TitleIntroLayout L = titleIntroLayout();

    // ---- the four words, one per line, with their first letters highlighted
    for (int i = 0; i < titleIntroWordCount(); ++i) {
        const char* word = titleIntroWord(i);
        const int   g0   = glyphFor(word[0]);
        const float wa   = L.wordAlpha[i];
        if (wa <= 0.002f) continue;
        const float s = L.bigScale;

        // the tail of the word (everything after the first letter)
        if (word[1]) {
            setCol(0.58f, 0.61f, 0.68f, wa);
            drawText(L.wordX[i] + (float)LP_ADV[g0] * s, L.wordY[i], s, word + 1);
        }
    }

    // ---- the first letters: emphasis (halo + tint), then the gather
    for (int i = 0; i < titleIntroWordCount(); ++i) {
        const float a = L.letterAlpha[i];
        if (a <= 0.002f) continue;
        const float s = L.bigScale * L.letterScale[i];
        char buf[2] = { titleIntroWord(i)[0], 0 };
        const float glow = L.letterGlow[i];

        // halo: a few soft copies around the glyph while it is emphasised
        if (glow > 0.004f) {
            for (int k = 0; k < 8; ++k) {
                const float ang = (float)k * 6.2831853f / 8.f;
                for (int r = 1; r <= 2; ++r) {
                    const float d = (float)r * 2.f * s;
                    drawTextCenteredF(L.letterCx[i] + cosf(ang) * d,
                                      L.letterCy[i] + sinf(ang) * d, s, buf,
                                      0.30f, 0.86f, 0.72f, 0.09f * glow * a);
                }
            }
        }

        // the glyph itself lerps from the body colour to a bright teal-white
        const float mix = glow;
        drawTextCenteredF(L.letterCx[i], L.letterCy[i], s, buf,
                          mixf(0.74f, 0.62f, mixf(0.80f, 0.98f, mix)),
                          mixf(0.76f, 0.95f, mixf(0.86f, 1.00f, mix)),
                          mixf(0.82f, 0.88f, mixf(0.90f, 0.92f, mix)),
                          a);
    }

    // ---- the merged mark
    if (L.markAlpha > 0.002f) {
        const float s = L.markScale;
        drawTextCenteredF(L.markCx, L.markCy, s, MENU_TITLE,
                          0.96f, 0.97f, 0.99f, L.markAlpha);
        // a fading halo while it is still gathering, so the landing reads
        if (L.markPop > 0.004f) {
            for (int k = 0; k < 8; ++k) {
                const float ang = (float)k * 6.2831853f / 8.f;
                drawTextCenteredF(L.markCx + cosf(ang) * 3.f * L.markPop,
                                  L.markCy + sinf(ang) * 3.f * L.markPop,
                                  s, MENU_TITLE, 0.72f, 0.95f, 0.92f,
                                  0.10f * L.markPop * L.markAlpha);
            }
        }
    }
}

// the resting main menu's veil over the title scene: a flat darkening plus
// the left-docked column scrim, so the buttons stay readable
static void menuScrimLight() {
    rect(0, 0, (float)g_winW, (float)g_winH, 0.f, 0.f, 0.f, 0.30f);
}

// The darkening scrim behind the left-docked menu column, so the buttons and
// the hint line stay readable over the title scene. It only covers the
// column's side of the screen and fades out towards the middle. The strips
// overlap by a pixel so no seams show between them, and they are drawn back
// to front so the pooled alpha builds the gradient smoothly.
static void menuScrim(float alpha) {
    if (alpha <= 0.002f) return;
    const float w = (float)g_winW * 0.62f;   // fades out before the middle
    const int strips = 64;
    for (int i = 0; i < strips; ++i) {
        // t = 0 at the left edge (darkest), 1 at the fade-out end
        const float t0 = (float)i / (float)strips;
        const float t1 = (float)(i + 1) / (float)strips;
        const float a = 0.46f * (1.f - (t0 + t1) * 0.5f) * (1.f - (t0 + t1) * 0.5f);
        if (a < 0.003f) continue;
        const float x0 = w * t0;
        const float x1 = w * t1;
        rect(x0, 0.f, x1 - x0 + 1.5f, (float)g_winH, 0.f, 0.f, 0.f, a * alpha);
    }
}


// ---------------------------------------------------------------- screens
// Every screen draws itself into the current GL state. The transition in
// uiDraw() cross-fades between them: the outgoing screen fades out while the
// incoming one fades in and slides into place.

// The entrance stagger of the screen being drawn: the outgoing screen keeps
// its items whole (1), the incoming one lets them join one after the other
// as it fades in.
float g_staggerT = 1.f;

float staggerAlpha(int i) {
    return clamp01((g_staggerT - i * 0.055f) * 2.4f);
}

// ---- main menu (left-docked column, glass buttons)
static void drawMainScreen() {
    // The startup title sequence owns the opening frames: it draws the name
    // (words -> mark -> menu title) over the title scene and only releases
    // the buttons and the hint line once the mark has landed.
    titleFeedMetrics();
    if (titleIntroRunning()) {
        const TitleIntroLayout L = titleIntroLayout();
        titleSceneVeil(L.dim);
        drawTitleSequence();
        const float chrome = L.chrome;
        if (chrome <= 0.002f) return; // not yet: no menu chrome at all

        menuScrim(chrome);
        setCol(1.f, 1.f, 1.f, chrome);
        drawText((float)pauseBtnX(),
                 pauseBtnY(0) + PBTN_GAP + 60.f - LP_EM * 2.f,
                 menuTitleScale(), MENU_TITLE);
        setCol(0.75f, 0.75f, 0.80f, chrome);
        drawText((float)pauseBtnX(),
                 pauseBtnY(0) + PBTN_GAP + 24.f - LP_EM * 0.5f, 1.0f,
                 "infinite voxel path tracing");
        const char* labels[4] = { "Continue", "Scenes", "Options", "Quit" };
        for (int i = 0; i < 4; ++i) {
            const float* tint = (i == 0) ? GLASS_TEAL : GLASS_CLEAR;
            const float a = chrome * staggerAlpha(i);
            if (i == 0 && !g_lastScene[0])
                glassButtonDisabled((float)pauseBtnX(), (float)pauseBtnY(i),
                                    PBTN_W, PBTN_H, labels[i], 1.5f, a);
            else
                glassButton((float)pauseBtnX(), (float)pauseBtnY(i),
                            PBTN_W, PBTN_H, labels[i], g_mx, g_my, tint,
                            1.5f, a);
        }
        setCol(0.55f, 0.55f, 0.60f, chrome * staggerAlpha(3));
        drawText((float)pauseBtnX(), 40.f, 1.0f,
                 "WASD move   double-tap Space fly   E items   F3 HUD");
        return;
    }

    // ---- resting main menu (after the intro, or after coming back)
    // the resting menu keeps the scene a little dimmed behind the column
    menuScrimLight();
    setCol(1.f, 1.f, 1.f, 1.f);
    drawText((float)pauseBtnX(),
             pauseBtnY(0) + PBTN_GAP + 60.f - LP_EM * 2.f,
             menuTitleScale(), MENU_TITLE);
    setCol(0.75f, 0.75f, 0.80f, 1.f);
    drawText((float)pauseBtnX(),
             pauseBtnY(0) + PBTN_GAP + 24.f - LP_EM * 0.5f, 1.0f,
             "infinite voxel path tracing");
    const char* labels[4] = { "Continue", "Scenes", "Options", "Quit" };
    for (int i = 0; i < 4; ++i) {
        const float* tint = (i == 0) ? GLASS_TEAL : GLASS_CLEAR;
        const float a = staggerAlpha(i);
        if (i == 0 && !g_lastScene[0])
            glassButtonDisabled((float)pauseBtnX(), (float)pauseBtnY(i),
                                PBTN_W, PBTN_H, labels[i], 1.5f, a);
        else
            glassButton((float)pauseBtnX(), (float)pauseBtnY(i), PBTN_W,
                        PBTN_H, labels[i], g_mx, g_my, tint, 1.5f, a);
    }
    setCol(0.55f, 0.55f, 0.60f, 1.f);
    drawText((float)pauseBtnX(), 40.f, 1.0f,
             "WASD move   double-tap Space fly   E items   F3 HUD");
}

// ---- scenes screen
static void drawScenesScreen() {
    rect(0, 0, (float)g_winW, (float)g_winH, 0.f, 0.f, 0.f, 0.45f);
    rect((float)scX(), (float)scY(), SC_W, SC_H, 0.05f, 0.05f, 0.08f, 0.94f);
    borderRect((float)scX(), (float)scY(), SC_W, SC_H, 2.f,
               0.7f, 0.7f, 0.75f, 1.f);
    setCol(1.f, 1.f, 1.f, 1.f);
    drawText(scX() + 16.f, scY() + SC_H - 48.f, 1.5f, "Scenes");

    // new-scene row
    setCol(0.9f, 0.9f, 0.92f, 1.f);
    drawText(scX() + 16.f, scNewY() + 11.f, 1.0f, "NEW:");
    int fx, fy, fw, fh;
    scFieldRect(fx, fy, fw, fh);
    textFieldDraw((float)fx, (float)fy, (float)fw, (float)fh, g_newName,
                  g_editField == 1);
    bool nameOk = save_scene_name_valid(g_newName) &&
                  !save_scene_exists(g_newName);
    int cx, cy, cw, ch;
    scCreateRect(cx, cy, cw, ch);
    if (nameOk) button((float)cx, (float)cy, (float)cw, (float)ch,
                       "CREATE & PLAY", g_mx, g_my, 1.0f);
    else        buttonDisabled((float)cx, (float)cy, (float)cw, (float)ch,
                               "CREATE & PLAY", 1.0f);
    setCol(0.55f, 0.55f, 0.60f, 1.f);
    drawText(scX() + 16.f, scNewY() - 18.f, 1.0f,
             "letters, digits, space, _ -    (max 40)");

    // scene rows
    int n = (int)g_sceneList.size();
    if (n > SC_MAX_ROWS) n = SC_MAX_ROWS;
    for (int i = 0; i < n; ++i) {
        const SceneMeta& m = g_sceneList[i];
        int ry = scRowY(i);
        const unsigned key = widgetKeyId(4000 + i, widgetX(scX() + 12), widgetY(ry));
        const float hv = hoverAnim(key, inRect(g_mx, g_my, scX() + 12, ry,
                                               SC_W - 24, SC_ROW_H - 4));
        rect((float)(scX() + 12), (float)ry, (float)(SC_W - 24),
             (float)(SC_ROW_H - 4),
             0.08f, 0.08f, 0.11f, 0.75f + 0.20f * hv);
        borderRect((float)(scX() + 12), (float)ry, (float)(SC_W - 24),
                   (float)(SC_ROW_H - 4), 1.f,
                   0.4f + 0.25f * hv, 0.4f + 0.25f * hv,
                   0.45f + 0.25f * hv, 0.8f);
        if (g_editField == 2 && g_renameIdx == i) {
            textFieldDraw((float)(scX() + 20), (float)(ry + 2), 300.f, 30.f,
                          g_renameBuf, true);
        } else {
            setCol(1.f, 1.f, 1.f, 1.f);
            drawText(scX() + 24.f, ry + 12.f, 1.2f, m.name);
        }
        char info[96];
        int pm = (int)(m.playSeconds / 60.0);
        snprintf(info, sizeof(info), "played %dh%02dm", pm / 60, pm % 60);
        setCol(0.70f, 0.70f, 0.75f, 1.f);
        drawText(scX() + 340.f, ry + 13.f, 1.0f, info);
        int bx = scX() + SC_W - 12 - 70;
        button((float)bx, (float)(ry + 4), 70, 26, "OPEN", g_mx, g_my, 1.0f);
        bx -= 66;
        button((float)bx, (float)(ry + 4), 60, 26, "REN", g_mx, g_my, 1.0f);
        bx -= 66;
        button((float)bx, (float)(ry + 4), 60, 26,
               g_delConfirm == i ? "SURE?" : "DEL", g_mx, g_my, 1.0f);
    }
    if (g_sceneList.empty()) {
        setCol(0.65f, 0.65f, 0.70f, 1.f);
        drawText(scX() + 24.f, (float)scRowY(0) + 12.f, 1.0f,
                 "no scenes yet - create one above");
    }
    button(scX() + 12.f, scY() + 12.f, 120, 34, "Back", g_mx, g_my, 1.0f);
}

// ---- pause screen (left-docked column, glass buttons)
static void drawPauseScreen() {
    rect(0, 0, (float)g_winW, (float)g_winH, 0.f, 0.f, 0.f, 0.55f);
    setCol(1.f, 1.f, 1.f, 1.f);
    drawText((float)pauseBtnX(),
             pauseBtnY(0) + PBTN_GAP + 24.f - LP_EM * 1.5f, 3.f, "PAUSED");
    const char* labels[3] = { "Resume", "Options", "Save & Menu" };
    for (int i = 0; i < 3; ++i)
        glassButton((float)pauseBtnX(), (float)pauseBtnY(i), PBTN_W, PBTN_H,
                    labels[i], g_mx, g_my,
                    (i == 0) ? GLASS_TEAL : GLASS_CLEAR, 1.5f, staggerAlpha(i));
}

// ---- options screen
static void drawOptionsScreen() {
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
    const char* tabs[OPT_TAB_COUNT] = { "Graphics", "Overlay", "Renderer", "Infra", "Keybind", "Legal" };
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

// ---- the game screen: the hotbar and the item catalog
static void drawGameScreen() {
    // The hotbar. The selection frame slides from slot to slot instead of
    // jumping, and the item of the selected slot pops when the selection
    // changes.
    for (int i = 0; i < 9; ++i) {
        int x, y; slotRect(i, x, y);
        rect((float)x, (float)y, SLOT, SLOT, 0.02f, 0.02f, 0.03f, 0.55f);
        borderRect((float)x, (float)y, SLOT, SLOT, 1.5f,
                   0.55f, 0.55f, 0.60f, 0.8f);
        char num[2] = { (char)('1' + i), 0 };
        setCol(0.80f, 0.80f, 0.85f, 0.9f);
        drawText(x + 3.f, y + SLOT - LP_EM - 3.f, 1.0f, num);
        if (g_slots[i].mat != MAT_EMPTY) {
            const float pop = (i == g_sel) ? (1.f + 0.18f * g_hotPop) : 1.f;
            drawIcon(g_slots[i].mat, g_slots[i].shape,
                     x + SLOT * 0.5f, y + SLOT * 0.5f - 2.f, 30.f * pop);
        }
    }
    // the sliding selection frame
    {
        const float fx = (float)lroundf(g_hotSelX);
        const float fy = (float)lroundf(g_hotSelY);
        borderRect(fx, fy, SLOT, SLOT, 3.f, 1.f, 1.f, 1.f, 0.95f);
        // a soft glow under the frame
        rect(fx + 3.f, fy + 3.f, SLOT - 6.f, SLOT - 6.f,
             1.f, 1.f, 1.f, 0.05f);
    }

    // ---- catalog overlay
    if (g_catAnim <= 0.002f) return;
    const float ca = easeOutCubic(g_catAnim);
    // the whole panel (background, icons and labels) fades as one
    const float saveFade = g_fade;
    g_fade = saveFade * ca;
    rect((float)panelX(), (float)panelY(), (float)panelW(), (float)panelH(),
         0.05f, 0.05f, 0.08f, 0.88f);
    borderRect((float)panelX(), (float)panelY(), (float)panelW(), (float)panelH(),
               2.f, 0.7f, 0.7f, 0.75f, 1.f);
    char hdr[64];
    snprintf(hdr, sizeof(hdr), "Items - click to add to slot %d", g_sel + 1);
    setCol(1.f, 1.f, 1.f, 1.f);
    drawText(panelX() + PAD + 0.f, panelY() + panelH() - PAD - LP_EM, 1.0f, hdr);

    // category tabs
    for (int t = 0; t < CT_COUNT; ++t) {
        int tx, ty, tw;
        catTabRect(t, tx, ty, tw);
        bool active = g_catTab == t;
        bool hover = inRect(g_mx, g_my, tx, ty, tw, TAB_H);
        const float hv = hoverAnim(widgetKey(catTabName(t), widgetX(tx), widgetY(ty)), hover);
        float a = active ? 0.30f : (0.06f + 0.08f * hv);
        rect((float)tx, (float)ty, (float)tw, (float)TAB_H, 1.f, 1.f, 1.f, a);
        int lw = textW(catTabName(t), 0.8f);
        setCol(active ? 1.f : 0.72f, active ? 1.f : 0.72f,
               active ? 1.f : 0.78f, 1.f);
        drawText((float)tx + ((float)tw - lw) * 0.5f, (float)ty + (TAB_H - LP_EM * 0.8f) * 0.5f,
                 0.8f, catTabName(t));
    }

    // the grid: the hovered entry is picked up here, so the footer below
    // does not have to walk the list a second time
    const char* hoverName = nullptr;
    for (int i = 0; i < catN(); ++i) {
        int x, y;
        if (!cellRect(i, x, y)) continue;
        const CatEntry& e = g_catEntries[g_catFiltered[i]];
        if (inRect(g_mx, g_my, x, y, CELL_W, CELL_H)) {
            rect((float)x, (float)y, CELL_W, CELL_H, 1.f, 1.f, 1.f, 0.12f);
            hoverName = e.name.c_str();
        }
        drawIcon(e.mat, e.shape, x + CELL_W * 0.5f, y + CELL_H - 22.f, 24.f);
        int tw = textW(e.label.c_str(), 0.7f);
        setCol(0.90f, 0.90f, 0.92f, 1.f);
        drawText(x + ((float)CELL_W - tw) * 0.5f, y + 4.f, 0.7f, e.label.c_str());
    }

    // scrollbar (right edge of the grid area)
    if (catMaxScroll() > 0) {
        float gx = (float)(panelX() + panelW() - PAD + 4);
        float gy0 = (float)(panelY() + PAD + FOOTER + TAB_H);
        float gh = (float)(catVisibleRows() * CELL_H);
        rect(gx, gy0, 4.f, gh, 1.f, 1.f, 1.f, 0.08f);
        float frac = (float)catVisibleRows() / (float)catRows();
        float h = gh * frac;
        float maxScroll = (float)catMaxScroll();
        float ty = (maxScroll > 0.f)
                     ? (gh - h) * ((float)g_catScroll / maxScroll) : 0.f;
        rect(gx, gy0 + ty, 4.f, h, 0.62f, 0.68f, 0.78f, 0.95f);
    }

    const char* foot = "E/Esc close   X clear slot   wheel select slot   Shift+wheel block size";
    if (catMaxScroll() > 0)
        foot = "wheel scroll   E/Esc close   X clear slot   Shift+wheel block size";
    if (hoverName) foot = hoverName;
    setCol(0.85f, 0.85f, 0.60f, 1.f);
    drawText(panelX() + PAD + 0.f, panelY() + PAD + 4.f, 1.0f, foot);
    g_fade = saveFade;
}

// draw one screen
static void drawScreen(int scr) {
    switch (scr) {
        case SCR_MAIN:    drawMainScreen(); break;
        case SCR_SCENES:  drawScenesScreen(); break;
        case SCR_PAUSE:   drawPauseScreen(); break;
        case SCR_OPTIONS: drawOptionsScreen(); break;
        default:          drawGameScreen(); break;
    }
}

// ---------------------------------------------------------------- frame step
// Advance every animated value by one frame. The frame time is measured
// here, so all the easing is frame-rate independent.
static void uiAnimStep() {
    static auto last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    float dt = (float)std::chrono::duration<double>(now - last).count();
    last = now;
    if (dt <= 0.f || dt > 0.25f) dt = 1.f / 60.f;
    g_dt = dt;

    // the screen cross-fade
    if (g_transOn) {
        g_trans = smoothTo(g_trans, 1.f, 0.055f, g_dt);
        if (g_trans > 0.995f) { g_trans = 1.f; g_transOn = false; }
    }
    // the item catalog eases open and closed
    {
        const float want = g_catalog ? 1.f : 0.f;
        g_catAnim = smoothTo(g_catAnim, want, 0.075f, g_dt);
        if (g_catAnim < 0.002f) g_catAnim = 0.f;
        if (g_catAnim > 0.998f) g_catAnim = 1.f;
        g_catShiftY = -(int)lroundf((1.f - easeOutCubic(g_catAnim)) * 18.f);
    }
    // the hotbar: the selection frame glides to the selected slot and the
    // item pops when the selection or the content changes
    {
        int x, y;
        slotRect(g_sel, x, y);
        const float tx = (float)x, ty = (float)y;
        if (g_hotPrevSel < 0) {      // the first frame: no slide, just there
            g_hotSelX = tx; g_hotSelY = ty;
        } else {
            g_hotSelX = smoothTo(g_hotSelX, tx, 0.055f, g_dt);
            g_hotSelY = smoothTo(g_hotSelY, ty, 0.055f, g_dt);
        }
        if (g_hotPrevSel != g_sel) { g_hotPrevSel = g_sel; g_hotPop = 1.f; }
        // the content of the slots: a new item pops as well
        uint32_t sig = 0;
        for (int i = 0; i < 9; ++i)
            sig = sig * 131u + (uint32_t)g_slots[i].mat * 4u +
                  (uint32_t)g_slots[i].shape;
        if (sig != g_hotSig) { g_hotSig = sig; g_hotPop = 1.f; }
        g_hotPop = smoothTo(g_hotPop, 0.f, 0.085f, g_dt);
        if (g_hotPop < 0.002f) g_hotPop = 0.f;
    }
    // the options tab content fades in again after a tab switch
    g_tabAnim = smoothTo(g_tabAnim, 1.f, 0.065f, g_dt);
    // and slides in from the right while it fades
    g_contentShiftX = (g_screen == SCR_OPTIONS) ? (1.f - g_tabAnim) * 8.f : 0.f;
    // the renderer dropdown unfolds
    g_ddAnim = smoothTo(g_ddAnim, g_ddOpen >= 0 ? 1.f : 0.f, 0.06f, g_dt);
}

void uiDraw() {
    ++g_uiTick;
    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    glOrtho(0, g_winW, 0, g_winH, -1, 1);
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    glDisable(GL_TEXTURE_2D);

    uiAnimStep();

    if (g_transOn && g_screenPrev != g_screen) {
        // the outgoing screen fades out where it stands
        g_staggerT = 1.f;
        g_fade = 1.f - g_trans;
        g_uiShiftX = g_uiShiftY = 0.f;
        drawScreen(g_screenPrev);
        // the incoming screen slides into place
        const float k = 1.f - g_trans;
        switch (g_screen) {
            case SCR_MAIN: case SCR_PAUSE:
                g_uiShiftX = -(float)lroundf(24.f * k); break;
            case SCR_OPTIONS: case SCR_SCENES:
                g_uiShiftY = -(float)lroundf(16.f * k); break;
            default: break;
        }
        g_staggerT = g_trans;
        g_fade = g_trans;
        drawScreen(g_screen);
        g_uiShiftX = g_uiShiftY = 0.f;
        g_fade = 1.f;
        return;
    }
    g_staggerT = 1.f;
    g_fade = 1.f;
    drawScreen(g_screen);
    g_fade = 1.f;
}

// ---------------------------------------------------------------- HUD API
void uiHudText(float x, float y, float scale, const char* s) {
    setCol(1.f, 1.f, 1.f, 1.f);
    drawText(x, y, scale, s);
}

int uiHudTextW(const char* s, float scale) { return textW(s, scale); }

void uiHudRect(float x, float y, float w, float h,
               float r, float g, float b, float a) {
    rect(x, y, w, h, r, g, b, a);
}

int uiHudLineH() { return LP_EM + 3; }

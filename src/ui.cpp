#include "ui.h"
#include "config.h"
#include "lanapixel_font.h"   // baked LanaPixel bitmap atlas (tools/bake_font.py)
#include <GL/gl.h>
#include <X11/Xlib.h>
#include <X11/keysym.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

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
void drawText(float x, float y, float scale, const char* s) {
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, g_fontTex);
    glBegin(GL_QUADS);
    for (const char* p = s; *p; ++p) {
        int g = glyphFor(*p);
        int w = LP_W[g], h = LP_H[g];
        if (w > 0 && h > 0) {
            float qx = x + LP_XOFF[g] * scale;
            float qy = y + (LP_CELL_H - LP_YTOP[g] - h) * scale;
            float qw = w * scale, qh = h * scale;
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
    glColor4f(r, g, b, a);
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
    glColor4f(r, g, b, a);
    glBegin(GL_TRIANGLE_FAN);
    glVertex2f(cx, cy);
    for (int i = 0; i <= 24; ++i) {
        float ang = i / 24.0f * 6.2831853f;
        glVertex2f(cx + cosf(ang) * rad, cy + sinf(ang) * rad);
    }
    glEnd();
}

void matColor(uint8_t m, float& r, float& g, float& b) {
    switch (m) {
        case MAT_QUARTZ:  r = 0.92f; g = 0.91f; b = 0.88f; break;
        case MAT_MIRROR:  r = 0.78f; g = 0.82f; b = 0.88f; break;
        case MAT_GOLD:    r = 0.95f; g = 0.72f; b = 0.25f; break;
        case MAT_GLASS:   r = 0.70f; g = 0.85f; b = 0.92f; break;
        case MAT_ACRYLIC: r = 0.95f; g = 0.55f; b = 0.20f; break;
        case MAT_LIGHT:   r = 1.00f; g = 0.90f; b = 0.55f; break;
        case MAT_STONE:   r = 0.50f; g = 0.50f; b = 0.52f; break;
        case MAT_DIRT:    r = 0.52f; g = 0.35f; b = 0.20f; break;
        case MAT_PLANT:   r = 0.20f; g = 0.58f; b = 0.16f; break;
        default:          r = g = b = 0.5f; break;
    }
}

void drawIcon(uint8_t mat, int shape, float cx, float cy, float size) {
    float r, g, b;
    matColor(mat, r, g, b);
    if (shape == SHAPE_SPHERE)      circle(cx, cy, size * 0.5f, r, g, b, 1.f);
    else if (shape == SHAPE_SMALL)  rect(cx - size * 0.25f, cy - size * 0.25f,
                                         size * 0.5f, size * 0.5f, r, g, b, 1.f);
    else                            rect(cx - size * 0.5f, cy - size * 0.5f,
                                         size, size, r, g, b, 1.f);
}

bool button(float x, float y, float w, float h, const char* label,
            int mx, int my, float scale = 1.5f) {
    bool hover = mx >= x && mx < x + w && my >= y && my < y + h;
    if (hover) rect(x, y, w, h, 0.35f, 0.55f, 0.85f, 0.9f);
    else       rect(x, y, w, h, 0.10f, 0.10f, 0.14f, 0.85f);
    borderRect(x, y, w, h, 1.5f, 0.7f, 0.7f, 0.75f, 1.f);
    glColor4f(1.f, 1.f, 1.f, 1.f);
    drawTextCentered(x + w * 0.5f, y + h * 0.5f, scale, label);
    return hover;
}

// ---------------------------------------------------------------- catalog
struct CatEntry { uint8_t mat; int shape; const char* label; const char* name; };

const CatEntry CATALOG[] = {
    { MAT_QUARTZ,  SHAPE_LARGE,  "Quartz",      "QUARTZ BLOCK" },
    { MAT_QUARTZ,  SHAPE_SMALL,  "Quartz S",    "QUARTZ SMALL BLOCK" },
    { MAT_QUARTZ,  SHAPE_SPHERE, "Quartz Ball", "QUARTZ SPHERE" },
    { MAT_MIRROR,  SHAPE_LARGE,  "Mirror",      "MIRROR BLOCK" },
    { MAT_MIRROR,  SHAPE_SMALL,  "Mirror S",    "MIRROR SMALL BLOCK" },
    { MAT_MIRROR,  SHAPE_SPHERE, "Mirror Ball", "MIRROR SPHERE" },
    { MAT_GOLD,    SHAPE_LARGE,  "Gold",        "GOLD BLOCK" },
    { MAT_GOLD,    SHAPE_SMALL,  "Gold S",      "GOLD SMALL BLOCK" },
    { MAT_GOLD,    SHAPE_SPHERE, "Gold Ball",   "GOLD SPHERE" },
    { MAT_GLASS,   SHAPE_LARGE,  "Glass",       "GLASS BLOCK" },
    { MAT_GLASS,   SHAPE_SMALL,  "Glass S",     "GLASS SMALL BLOCK" },
    { MAT_GLASS,   SHAPE_SPHERE, "Glass Ball",  "GLASS SPHERE" },
    { MAT_ACRYLIC, SHAPE_LARGE,  "Acrylic",     "ACRYLIC BLOCK" },
    { MAT_ACRYLIC, SHAPE_SMALL,  "Acrylic S",   "ACRYLIC SMALL BLOCK" },
    { MAT_ACRYLIC, SHAPE_SPHERE, "Acrylic Ball","ACRYLIC SPHERE" },
    { MAT_LIGHT,   SHAPE_LARGE,  "Light",       "LIGHT BLOCK" },
    { MAT_LIGHT,   SHAPE_SMALL,  "Light S",     "LIGHT SMALL BLOCK" },
    { MAT_LIGHT,   SHAPE_SPHERE, "Light Ball",  "LIGHT SPHERE" },
    { MAT_STONE,   SHAPE_LARGE,  "Stone",       "STONE BLOCK" },
    { MAT_STONE,   SHAPE_SMALL,  "Stone S",     "STONE SMALL BLOCK" },
    { MAT_DIRT,    SHAPE_LARGE,  "Dirt",        "DIRT BLOCK" },
    { MAT_DIRT,    SHAPE_SMALL,  "Dirt S",      "DIRT SMALL BLOCK" },
    { MAT_PLANT,   SHAPE_SMALL,  "Plant",       "PLANT" },
};
const int CATALOG_N = sizeof(CATALOG) / sizeof(CATALOG[0]);

// ---------------------------------------------------------------- screens
enum Screen { SCR_GAME = 0, SCR_PAUSE, SCR_OPTIONS };
enum OptTab { TAB_GRAPHICS = 0, TAB_KEYBIND };

int  g_winW = 0, g_winH = 0;
Item g_slots[9] = {};
int  g_sel = 0;
bool g_catalog = false;
int  g_screen = SCR_GAME;
int  g_optTab = TAB_GRAPHICS;
int  g_bindWait = -1;
int  g_dragSlider = -1;
bool g_quitReq = false;
int  g_mx = 0, g_my = 0;
bool g_lmbDown = false;

// ---------------------------------------------------------------- layout
constexpr int SLOT = 52, SGAP = 6;
int hotbarW() { return 9 * (SLOT + SGAP) - SGAP; }
int hotbarX() { return (g_winW - hotbarW()) / 2; }
int hotbarY() { return 24; }
void slotRect(int i, int& x, int& y) { x = hotbarX() + i * (SLOT + SGAP); y = hotbarY(); }

constexpr int CELL_W = 104, CELL_H = 76, COLS = 6, PAD = 16, HEADER = 40, FOOTER = 30;
int catRows() { return (CATALOG_N + COLS - 1) / COLS; }
int panelW()  { return PAD * 2 + COLS * CELL_W; }
int panelH()  { return PAD + HEADER + catRows() * CELL_H + FOOTER + PAD; }
int panelX()  { return (g_winW - panelW()) / 2; }
int panelY()  { return (g_winH - panelH()) / 2; }
void cellRect(int i, int& x, int& y) {
    int col = i % COLS, row = i / COLS;
    x = panelX() + PAD + col * CELL_W;
    y = panelY() + PAD + FOOTER + (catRows() - 1 - row) * CELL_H;
}
bool inRect(int px, int py, int x, int y, int w, int h) {
    return px >= x && px < x + w && py >= y && py < y + h;
}

// pause menu
constexpr int PBTN_W = 320, PBTN_H = 46, PBTN_GAP = 60;
int pauseBtnX() { return (g_winW - PBTN_W) / 2; }
int pauseBtnY(int i) { return g_winH / 2 + 40 - i * PBTN_GAP; }

// options
constexpr int OP_W = 780, OP_H = 470, OP_SIDE = 180;
int opX() { return (g_winW - OP_W) / 2; }
int opY() { return (g_winH - OP_H) / 2; }
int opContentX() { return opX() + OP_SIDE + 24; }
int opContentW() { return OP_W - OP_SIDE - 48; }

// graphics sliders
constexpr int SLIDERS = 5;
constexpr int SL_W = 360, SL_H = 12, SL_ROW = 72;
void sliderLabelPos(int i, int& x, int& y) {
    x = opContentX();
    y = opY() + OP_H - 64 - i * SL_ROW;
}
void sliderTrackRect(int i, int& x, int& y, int& w, int& h) {
    x = opContentX(); y = opY() + OP_H - 92 - i * SL_ROW; w = SL_W; h = SL_H;
}

// keybind rows
constexpr int KB_ROW = 32, KB_BTN_W = 170, KB_BTN_H = 24;
void keybindRowRect(int i, int& x, int& y, int& w, int& h) {
    x = opContentX(); y = opY() + OP_H - 70 - i * KB_ROW; w = opContentW(); h = KB_ROW;
}

// ---------------------------------------------------------------- sliders
struct SliderDef { const char* label; float lo, hi, step; };

const SliderDef SLIDER_DEFS[SLIDERS] = {
    { "FOV",              40.f, 110.f, 1.f   },
    { "BRIGHTNESS",       0.25f, 2.5f, 0.05f },
    { "RENDER SCALE",     0.35f, 1.5f, 0.05f },
    { "CURSOR THICKNESS", 0.5f,  6.f,  0.5f  },
    { "TIME SPEED",       0.f,  64.f, 1.f    },
};

float* sliderValuePtr(int i) {
    switch (i) {
        case 0: return &g_cfg.fov;
        case 1: return &g_cfg.brightness;
        case 2: return &g_cfg.renderScale;
        case 3: return &g_cfg.cursorThickness;
        default: return &g_cfg.timeSpeed;
    }
}

void sliderApplyMouse(int i, int mouseX) {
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

void sliderDraw(int i) {
    const SliderDef& d = SLIDER_DEFS[i];
    float v = *sliderValuePtr(i);
    int lx, ly, tx, ty, tw, th;
    sliderLabelPos(i, lx, ly);
    sliderTrackRect(i, tx, ty, tw, th);
    char val[32];
    if (i == 0)      snprintf(val, sizeof(val), "%d", (int)v);
    else if (i == 1) snprintf(val, sizeof(val), "%.2fX", v);
    else if (i == 2) snprintf(val, sizeof(val), "%d%%", (int)(v * 100.f + 0.5f));
    else if (i == 3) snprintf(val, sizeof(val), "%.1fPX", v);
    else             snprintf(val, sizeof(val), "%dX", (int)v);
    glColor4f(0.95f, 0.95f, 0.95f, 1.f);
    drawText((float)lx, (float)ly, 1.0f, d.label);
    glColor4f(0.85f, 0.85f, 0.60f, 1.f);
    drawText((float)(lx + textW(d.label, 1.0f) + 14), (float)ly, 1.0f, val);
    rect((float)tx, (float)ty, (float)tw, (float)th, 0.08f, 0.08f, 0.10f, 0.9f);
    float t = (v - d.lo) / (d.hi - d.lo);
    rect((float)tx, (float)ty, tw * t, (float)th, 0.30f, 0.55f, 0.90f, 1.f);
    borderRect((float)tx, (float)ty, (float)tw, (float)th, 1.f,
               0.6f, 0.6f, 0.65f, 1.f);
    float kx = tx + tw * t;
    rect(kx - 4.f, ty - 4.f, 8.f, th + 8.f, 0.95f, 0.95f, 0.95f, 1.f);
}

// ---------------------------------------------------------------- key names
void keyName(int ks, char* out, int outSize) {
    const char* s = XKeysymToString((KeySym)ks);
    if (!s) s = "?";
    int i = 0;
    for (; s[i] && i < outSize - 1; ++i) out[i] = s[i]; // keep case now
    out[i] = 0;
}

} // namespace

// ---------------------------------------------------------------- public API
void uiInit(int winW, int winH) {
    g_winW = winW; g_winH = winH;
    buildFont();
}

void uiShutdown() {
    if (g_fontTex) { glDeleteTextures(1, &g_fontTex); g_fontTex = 0; }
}

int uiSlotCount() { return 9; }
int uiSelectedSlot() { return g_sel; }
void uiSelectSlot(int i) { if (i >= 0 && i < 9) g_sel = i; }
void uiCycleSlot(int dir) { g_sel = (g_sel + dir + 9) % 9; }
void uiClearSlot() { g_slots[g_sel] = Item{ MAT_EMPTY, SHAPE_LARGE }; }
void uiGetSlots(Item* out) { for (int i = 0; i < 9; ++i) out[i] = g_slots[i]; }
void uiSetSlots(const Item* in) { for (int i = 0; i < 9; ++i) g_slots[i] = in[i]; }

const Item* uiSelectedItem() {
    return g_slots[g_sel].mat == MAT_EMPTY ? nullptr : &g_slots[g_sel];
}

const char* uiSelectedLabel() {
    if (g_slots[g_sel].mat == MAT_EMPTY) return "EMPTY";
    for (int i = 0; i < CATALOG_N; ++i)
        if (CATALOG[i].mat == g_slots[g_sel].mat &&
            CATALOG[i].shape == g_slots[g_sel].shape)
            return CATALOG[i].name;
    return "?";
}

bool uiMenuOpen() { return g_catalog; }
void uiSetMenuOpen(bool open) { g_catalog = open; }

bool uiPauseOpen()   { return g_screen == SCR_PAUSE; }
bool uiOptionsOpen() { return g_screen == SCR_OPTIONS; }
void uiOpenPause()   { g_screen = SCR_PAUSE; }
void uiResume()      { g_screen = SCR_GAME; g_bindWait = -1; g_dragSlider = -1; }
void uiShowOptions() { g_screen = SCR_OPTIONS; }
void uiBackToPause() { g_screen = SCR_PAUSE; g_bindWait = -1; g_dragSlider = -1; }

bool uiAnyOverlayOpen() { return g_catalog || g_screen != SCR_GAME; }

bool uiTakeQuitRequest() {
    bool q = g_quitReq; g_quitReq = false; return q;
}

bool uiWaitingForKey() { return g_bindWait >= 0; }

void uiBindKeySym(int ks) {
    if (g_bindWait < 0) return;
    if (ks != XK_Escape) {
        g_cfg.bind[g_bindWait] = ks;
        config_save();               // dynamic save on change
    }
    g_bindWait = -1;
}

void uiSetMouse(int x, int yTop) {
    g_mx = x; g_my = g_winH - yTop;
    if (g_dragSlider >= 0 && g_lmbDown) sliderApplyMouse(g_dragSlider, g_mx);
}

void uiMouseUp() { g_lmbDown = false; g_dragSlider = -1; }

void uiClick(int x, int yTop) {
    int y = g_winH - yTop;
    g_mx = x; g_my = y;
    g_lmbDown = true;

    if (g_screen == SCR_PAUSE) {
        for (int i = 0; i < 3; ++i) {
            if (!inRect(x, y, pauseBtnX(), pauseBtnY(i), PBTN_W, PBTN_H)) continue;
            if (i == 0)      uiResume();
            else if (i == 1) uiShowOptions();
            else             g_quitReq = true; // SAVE & QUIT
            return;
        }
        return;
    }

    if (g_screen == SCR_OPTIONS) {
        for (int i = 0; i < 2; ++i) {
            int ry = opY() + OP_H - 90 - i * 46;
            if (inRect(x, y, opX() + 12, ry, OP_SIDE - 24, 38)) {
                g_optTab = i; g_bindWait = -1;
                return;
            }
        }
        if (inRect(x, y, opX() + 12, opY() + 12, 120, 34)) { uiBackToPause(); return; }

        if (g_optTab == TAB_GRAPHICS) {
            for (int i = 0; i < SLIDERS; ++i) {
                int tx, ty, tw, th;
                sliderTrackRect(i, tx, ty, tw, th);
                if (inRect(x, y, tx - 6, ty - 8, tw + 12, th + 16)) {
                    g_dragSlider = i;
                    sliderApplyMouse(i, x);
                    return;
                }
            }
        } else {
            for (int i = 0; i < ACT_COUNT; ++i) {
                int rx, ry, rw, rh;
                keybindRowRect(i, rx, ry, rw, rh);
                if (inRect(x, y, rx + rw - KB_BTN_W, ry + (rh - KB_BTN_H) / 2,
                           KB_BTN_W, KB_BTN_H)) {
                    g_bindWait = i;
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
    for (int i = 0; i < CATALOG_N; ++i) {
        int cx, cy; cellRect(i, cx, cy);
        if (inRect(x, y, cx, cy, CELL_W, CELL_H)) {
            g_slots[g_sel] = Item{ CATALOG[i].mat, CATALOG[i].shape };
            return;
        }
    }
}

// ---------------------------------------------------------------- draw
void uiDraw() {
    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    glOrtho(0, g_winW, 0, g_winH, -1, 1);
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    glDisable(GL_TEXTURE_2D);

    // ================= pause screen
    if (g_screen == SCR_PAUSE) {
        rect(0, 0, (float)g_winW, (float)g_winH, 0.f, 0.f, 0.f, 0.55f);
        glColor4f(1.f, 1.f, 1.f, 1.f);
        drawTextCentered(g_winW * 0.5f, pauseBtnY(0) + PBTN_GAP + 24.f, 3.f, "PAUSED");
        const char* labels[3] = { "Resume", "Options", "Save & Quit" };
        for (int i = 0; i < 3; ++i)
            button((float)pauseBtnX(), (float)pauseBtnY(i), PBTN_W, PBTN_H,
                   labels[i], g_mx, g_my);
        return;
    }

    // ================= options screen
    if (g_screen == SCR_OPTIONS) {
        rect(0, 0, (float)g_winW, (float)g_winH, 0.f, 0.f, 0.f, 0.55f);
        rect((float)opX(), (float)opY(), OP_W, OP_H, 0.05f, 0.05f, 0.08f, 0.92f);
        borderRect((float)opX(), (float)opY(), OP_W, OP_H, 2.f,
                   0.7f, 0.7f, 0.75f, 1.f);
        // sidebar
        rect((float)opX(), (float)opY(), OP_SIDE, OP_H, 0.03f, 0.03f, 0.05f, 0.5f);
        glColor4f(1.f, 1.f, 1.f, 1.f);
        drawText(opX() + 16.f, opY() + OP_H - 44.f, 1.5f, "Options");
        const char* tabs[2] = { "Graphics", "Keybind" };
        for (int i = 0; i < 2; ++i) {
            int ry = opY() + OP_H - 90 - i * 46;
            bool selTab = (i == g_optTab);
            bool hover = inRect(g_mx, g_my, opX() + 12, ry, OP_SIDE - 24, 38);
            if (selTab)      rect(opX() + 12.f, (float)ry, OP_SIDE - 24.f, 38.f,
                                  0.30f, 0.55f, 0.90f, 0.9f);
            else if (hover)  rect(opX() + 12.f, (float)ry, OP_SIDE - 24.f, 38.f,
                                  1.f, 1.f, 1.f, 0.10f);
            borderRect(opX() + 12.f, (float)ry, OP_SIDE - 24.f, 38.f, 1.f,
                       0.5f, 0.5f, 0.55f, 0.8f);
            glColor4f(1.f, 1.f, 1.f, 1.f);
            drawText(opX() + 24.f, ry + 13.f, 1.0f, tabs[i]);
        }
        button(opX() + 12.f, opY() + 12.f, 120, 34, "Back", g_mx, g_my, 1.0f);

        if (g_optTab == TAB_GRAPHICS) {
            for (int i = 0; i < SLIDERS; ++i) sliderDraw(i);
            glColor4f(0.6f, 0.6f, 0.65f, 1.f);
            drawText((float)opContentX(), opY() + 20.f, 1.0f,
                     "Changes are saved instantly");
        } else {
            char btnLabel[32];
            for (int i = 0; i < ACT_COUNT; ++i) {
                int rx, ry, rw, rh;
                keybindRowRect(i, rx, ry, rw, rh);
                glColor4f(0.9f, 0.9f, 0.92f, 1.f);
                drawText((float)rx, ry + (rh - LP_EM) * 0.5f, 1.0f, actionName(i));
                if (g_bindWait == i) snprintf(btnLabel, sizeof(btnLabel), "...");
                else keyName(g_cfg.bind[i], btnLabel, sizeof(btnLabel));
                float bx = rx + rw - KB_BTN_W;
                float by = ry + (rh - KB_BTN_H) * 0.5f;
                bool hover = inRect(g_mx, g_my, (int)bx, (int)by, KB_BTN_W, KB_BTN_H);
                if (g_bindWait == i) rect(bx, by, KB_BTN_W, KB_BTN_H,
                                          0.85f, 0.60f, 0.20f, 0.95f);
                else if (hover)      rect(bx, by, KB_BTN_W, KB_BTN_H,
                                          0.35f, 0.55f, 0.85f, 0.9f);
                else                 rect(bx, by, KB_BTN_W, KB_BTN_H,
                                          0.10f, 0.10f, 0.14f, 0.85f);
                borderRect(bx, by, KB_BTN_W, KB_BTN_H, 1.f, 0.6f, 0.6f, 0.65f, 1.f);
                glColor4f(1.f, 1.f, 1.f, 1.f);
                drawTextCentered(bx + KB_BTN_W * 0.5f, by + KB_BTN_H * 0.5f,
                                 1.0f, btnLabel);
            }
            if (g_bindWait >= 0) {
                glColor4f(0.85f, 0.85f, 0.60f, 1.f);
                drawText((float)opContentX(), opY() + 20.f, 1.0f,
                         "Press a key  (Esc cancel)");
            }
        }
        return;
    }

    // ================= game screen: hotbar
    for (int i = 0; i < 9; ++i) {
        int x, y; slotRect(i, x, y);
        rect((float)x, (float)y, SLOT, SLOT, 0.02f, 0.02f, 0.03f, 0.55f);
        if (i == g_sel) borderRect((float)x, (float)y, SLOT, SLOT, 3.f,
                                   1.f, 1.f, 1.f, 0.95f);
        else            borderRect((float)x, (float)y, SLOT, SLOT, 1.5f,
                                   0.55f, 0.55f, 0.60f, 0.8f);
        char num[2] = { (char)('1' + i), 0 };
        glColor4f(0.80f, 0.80f, 0.85f, 0.9f);
        drawText(x + 3.f, y + SLOT - LP_EM - 3.f, 1.0f, num);
        if (g_slots[i].mat != MAT_EMPTY)
            drawIcon(g_slots[i].mat, g_slots[i].shape,
                     x + SLOT * 0.5f, y + SLOT * 0.5f - 2.f, 30.f);
    }

    // ================= catalog overlay
    if (!g_catalog) return;
    rect((float)panelX(), (float)panelY(), (float)panelW(), (float)panelH(),
         0.05f, 0.05f, 0.08f, 0.88f);
    borderRect((float)panelX(), (float)panelY(), (float)panelW(), (float)panelH(),
               2.f, 0.7f, 0.7f, 0.75f, 1.f);
    char hdr[64];
    snprintf(hdr, sizeof(hdr), "Items - click to add to slot %d", g_sel + 1);
    glColor4f(1.f, 1.f, 1.f, 1.f);
    drawText(panelX() + PAD + 0.f, panelY() + panelH() - PAD - LP_EM, 1.0f, hdr);

    for (int i = 0; i < CATALOG_N; ++i) {
        int x, y; cellRect(i, x, y);
        if (inRect(g_mx, g_my, x, y, CELL_W, CELL_H))
            rect((float)x, (float)y, CELL_W, CELL_H, 1.f, 1.f, 1.f, 0.12f);
        drawIcon(CATALOG[i].mat, CATALOG[i].shape,
                 x + CELL_W * 0.5f, y + CELL_H - 30.f, 34.f);
        int tw = textW(CATALOG[i].label, 1.0f);
        glColor4f(0.90f, 0.90f, 0.92f, 1.f);
        drawText(x + (CELL_W - tw) * 0.5f, y + 6.f, 1.0f, CATALOG[i].label);
    }

    const char* foot = "E/Esc close   X clear slot   wheel select slot";
    for (int i = 0; i < CATALOG_N; ++i) {
        int x, y; cellRect(i, x, y);
        if (inRect(g_mx, g_my, x, y, CELL_W, CELL_H)) { foot = CATALOG[i].name; break; }
    }
    glColor4f(0.85f, 0.85f, 0.60f, 1.f);
    drawText(panelX() + PAD + 0.f, panelY() + PAD + 4.f, 1.0f, foot);
}

// ---------------------------------------------------------------- HUD API
void uiHudText(float x, float y, float scale, const char* s) {
    glColor4f(1.f, 1.f, 1.f, 1.f);
    drawText(x, y, scale, s);
}

int uiHudTextW(const char* s, float scale) { return textW(s, scale); }

void uiHudRect(float x, float y, float w, float h,
               float r, float g, float b, float a) {
    rect(x, y, w, h, r, g, b, a);
}

int uiHudLineH() { return LP_EM + 3; }

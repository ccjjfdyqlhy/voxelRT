#include "ui.h"
#include "ui_engine.h"
#include "savegame.h"
#include "materials.h"   // matIconColor (drawIcon)
#include "textures.h"    // texture materials (drawIcon)
#include "platform/gl.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

// ------------------------------------------------------------ shared state
// The engine owns the window / mouse state, the screen manager and the
// one-shot intents; every screen reads them through ui_engine.h.
int  g_winW = 0, g_winH = 0;
int  g_screen = SCR_MAIN;
int  g_optionsFrom = SCR_MAIN; // where options was opened from (pause or main)
bool g_quitApp = false;
bool g_backToMenu = false;
bool g_openPending = false;
char g_openScene[64] = "";
char g_lastScene[64] = "";  // cached CONTINUE target
int  g_mx = 0, g_my = 0;
unsigned g_uiTick = 0;      // frame counter (text caret blink)
bool g_gameUiHidden = false; // F1: the game screen skips its hotbar/Alt column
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
float g_fade = 1.f;
float g_dt = 1.f / 60.f;
bool  g_lmbDown = false;


// ---------------------------------------------------------------- animation
// Every animated value is a plain float that is eased towards its target
// once per frame. The easing is frame-rate independent (exponential
// smoothing with a time constant), so the motion is identical at 30, 60 or
// 144 fps and a dropped frame does not change the shape of the curve.
//
// g_fade is the global alpha multiplier of the whole screen. The screen
// cross-fade draws the outgoing screen with 1-t and the incoming one with t,
// so every colour the screen sets is scaled by it (see setCol).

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

// The ramp behind the scrim: black with a quadratic falloff, 64 steps wide.
// It is built once and reused for every frame.
static GLuint g_scrimTex = 0;
static void ensureScrimTex() {
    if (g_scrimTex) return;
    glGenTextures(1, &g_scrimTex);
    glBindTexture(GL_TEXTURE_2D, g_scrimTex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    const int N = 64;
    unsigned char ramp[N * 4];
    for (int i = 0; i < N; ++i) {
        const float t = ((float)i + 0.5f) / (float)N;
        const float a = 0.46f * (1.f - t) * (1.f - t);
        ramp[i * 4 + 0] = 0;
        ramp[i * 4 + 1] = 0;
        ramp[i * 4 + 2] = 0;
        ramp[i * 4 + 3] = (unsigned char)(a * 255.f + 0.5f);
    }
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, N, 1, 0, GL_RGBA,
                 GL_UNSIGNED_BYTE, ramp);
    glDisable(GL_TEXTURE_2D);
}

void scrimGradient(float x, float y, float w, float h, float alpha) {
    if (alpha <= 0.002f) return;
    ensureScrimTex();
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, g_scrimTex);
    setCol(1.f, 1.f, 1.f, alpha);
    glBegin(GL_QUADS);
    glTexCoord2f(0.f, 0.f); glVertex2f(x, y);
    glTexCoord2f(1.f, 0.f); glVertex2f(x + w, y);
    glTexCoord2f(1.f, 1.f); glVertex2f(x + w, y + h);
    glTexCoord2f(0.f, 1.f); glVertex2f(x, y + h);
    glEnd();
    glDisable(GL_TEXTURE_2D);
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
            int mx, int my, float scale) {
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
                    float scale) {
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

bool inRect(int px, int py, int x, int y, int w, int h) {
    return px >= x && px < x + w && py >= y && py < y + h;
}

// pause / main menu buttons: the whole column is docked against the left
int pauseBtnX() { return MENU_LEFT + (int)g_uiShiftX; }
int pauseBtnY(int i) { return g_winH / 2 + 40 - i * PBTN_GAP + (int)g_uiShiftY; }

// The entrance stagger of the screen being drawn: the outgoing screen keeps
// its items whole (1), the incoming one lets them join one after the other
// as it fades in.
float g_staggerT = 1.f;

float staggerAlpha(int i) {
    return clamp01((g_staggerT - i * 0.055f) * 2.4f);
}

// draw one screen (the screens live in their own translation units)
static void drawScreen(int scr) {
    switch (scr) {
        case SCR_MAIN:    uiMainDraw(); break;
        case SCR_SCENES:  uiScenesDraw(); break;
        case SCR_PAUSE:   uiPauseDraw(); break;
        case SCR_OPTIONS: uiOptionsDraw(); break;
        default:          uiGameDraw(); break;
    }
}

// ------------------------------------------------------------ frame step
// Advance every animated value by one frame. The frame time is measured
// here so all the easing is frame-rate independent; each screen steps
// its own animated values through its anim hook.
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
    uiGameAnimStep();
    uiOptionsAnimStep();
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

// ------------------------------------------------------------ public API
void uiInit(int winW, int winH) {
    g_winW = winW; g_winH = winH;
    buildFont();
    uiGameInit();     // the item catalog
    uiOptionsInit();  // the legal notices
}

void uiShutdown() {
    if (g_fontTex) { glDeleteTextures(1, &g_fontTex); g_fontTex = 0; }
}

void uiSetMouse(int x, int yTop) {
    g_mx = x; g_my = g_winH - yTop;
    if (g_lmbDown) uiOptionsMouseDrag();  // slider drags follow the mouse
}

void uiMouseUp(int x, int yTop) {
    g_lmbDown = false;
    uiOptionsMouseUp();
    // The screens work in bottom-origin coordinates (the mouse y is flipped
    // once, in uiSetMouse and in uiClick). The release arrives in top-origin,
    // so it has to be flipped here as well: an unflipped y made every item
    // drop land on an empty spot and the target slot stayed empty.
    uiGameMouseUp(x, yTop >= 0 ? g_winH - yTop : yTop);
}

void uiClick(int x, int yTop) {
    int y = g_winH - yTop;
    g_mx = x; g_my = y;
    g_lmbDown = true;
    switch (g_screen) {
        case SCR_MAIN:    uiMainClick(x, y); break;
        case SCR_SCENES:  uiScenesClick(x, y); break;
        case SCR_PAUSE:   uiPauseClick(x, y); break;
        case SCR_OPTIONS: uiOptionsClick(x, y); break;
        default:          uiGameClick(x, y); break;
    }
}

bool uiTextKey(int keysym, const char* text) {
    return uiScenesTextKey(keysym, text);  // the only text fields
}

bool uiPauseOpen()   { return g_screen == SCR_PAUSE; }
bool uiOptionsOpen() { return g_screen == SCR_OPTIONS; }
void uiOpenPause()   { setScreen(SCR_PAUSE); }
void uiResume()      { setScreen(SCR_GAME); uiOptionsEndInteract(); }
void uiOptionsTab(int tab) { uiOptionsSetTab(tab); }

void uiShowOptions() { setScreen(SCR_OPTIONS); }
void uiBackToPause() { setScreen(g_optionsFrom); uiOptionsCloseOverlay(); }

bool uiAnyOverlayOpen() { return uiGameCatalogOpen() || g_screen != SCR_GAME; }

bool uiMenuMode() {
    return g_screen == SCR_MAIN || g_screen == SCR_SCENES ||
           (g_screen == SCR_OPTIONS && g_optionsFrom == SCR_MAIN);
}
bool uiMainOpen()   { return g_screen == SCR_MAIN; }
bool uiScenesOpen() { return g_screen == SCR_SCENES; }

void uiEnterMenu() {
    setScreen(SCR_MAIN);
    uiOptionsCloseOverlay();
    uiScenesReset();
    uiGameReset();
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

bool uiWaitingForKey()   { return uiOptionsWaitingForKey(); }
void uiBindKeySym(int ks) { uiOptionsBindKeySym(ks); }
void uiOptionsScroll(int dir) { uiOptionsScrollBy(dir); }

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

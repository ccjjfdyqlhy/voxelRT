// Startup splash: a deep-grey card with the studio logo, shown while the
// device initialises (the window used to be black for those seconds).
//
// Deliberately standalone: it draws with plain GL and its own tiny font-free
// layout, because it runs BEFORE the UI engine, the textures and the ray
// tracer exist. The logo is baked into the binary - see studio_logo.h.
#include "splash.h"
#include "studio_logo.h"
#include "platform/gl.h"
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

int g_w = 0, g_h = 0;

// The logo is decoded ONCE into a list of quads in logo-pixel space.
//
// The old code re-decoded the run-length stream on every frame and issued
// one glBegin/glEnd per run: about 2000 draw calls for the card alone, plus
// 64 more for the background. That is what made the card stutter while it
// was on screen. Now the decode happens once and the whole mark is drawn in
// a single batch.
struct LogoQuad {
    float x, y, w;              // in logo pixels
    unsigned char r, g, b, a;   // the pixel's own colour and opacity
};
std::vector<LogoQuad> g_logoQuads;
bool g_logoReady = false;

void buildLogoQuads() {
    if (g_logoReady) return;
    g_logoReady = true;
    int idx = 0;
    int remaining = STUDIO_LOGO_W * STUDIO_LOGO_H;
    int row = 0;
    int cx = 0;
    // the stream is a row-major run-length encoding of (count, r, g, b, a);
    // a run may cross a row boundary, so every run is split at the row end
    for (int i = 0; i + 4 < STUDIO_LOGO_RLE_LEN && remaining > 0; i += 5) {
        int count = STUDIO_LOGO_RLE[idx++];
        const unsigned char r = (unsigned char)STUDIO_LOGO_RLE[idx++];
        const unsigned char g = (unsigned char)STUDIO_LOGO_RLE[idx++];
        const unsigned char b = (unsigned char)STUDIO_LOGO_RLE[idx++];
        const unsigned char a = (unsigned char)STUDIO_LOGO_RLE[idx++];
        if (count > remaining) count = remaining;
        remaining -= count;
        int k = 0;
        while (k < count) {
            const int rowLeft = STUDIO_LOGO_W - cx;
            const int n = (count - k) < rowLeft ? (count - k) : rowLeft;
            if (a > 0) {                       // fully transparent: skip
                LogoQuad q;
                q.x = (float)cx;
                q.y = (float)row;
                q.w = (float)n;
                q.r = r; q.g = g; q.b = b; q.a = a;
                g_logoQuads.push_back(q);
            }
            k += n;
            cx += n;
            if (cx >= STUDIO_LOGO_W) { cx -= STUDIO_LOGO_W; ++row; }
        }
    }
}

void begin2D(int w, int h) {
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, w, h, 0, -1, 1);   // y down, like the logo's row order
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_TEXTURE_2D);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
}

} // namespace

void splashInitGL() {
    // the GL context is current by now; nothing else is needed here - the
    // viewport is queried on every draw
    glClearColor(0.086f, 0.090f, 0.102f, 1.f);     // deep grey, not black
}

void splashDraw(float t, float close) {
    GLint vp[4];
    glGetIntegerv(GL_VIEWPORT, vp);
    g_w = vp[2]; g_h = vp[3];
    if (g_w <= 0) { g_w = 1280; g_h = 720; }

    // ---- the card's own envelope: it rises out of black, holds, and
    //      dissolves again. 'close' is driven by the caller (0 = still
    //      showing, 1 = fully gone), so the fade out happens when loading is
    //      actually finished and not on a fixed clock.
    constexpr float FADE_IN = 0.70f;
    float fi = t / FADE_IN;
    if (fi > 1.f) fi = 1.f;
    if (fi < 0.f) fi = 0.f;
    fi = fi * fi * (3.f - 2.f * fi);            // smoothstep
    float cl = close < 0.f ? 0.f : (close > 1.f ? 1.f : close);
    const float master = fi * (1.f - cl * cl * (3.f - 2.f * cl));

    // ---- background: deep grey with a very soft vertical gradient, so the
    //      card reads as a designed title rather than a dead window
    glClearColor(0.f, 0.f, 0.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    if (master <= 0.002f) return;               // fully gone: leave it black
    begin2D(g_w, g_h);
    {
        const int bands = 64;
        glBegin(GL_QUADS);
        for (int i = 0; i < bands; ++i) {
            const float p = (float)i / (float)(bands - 1);
            const float r = 0.098f - 0.016f * p;
            const float g = 0.103f - 0.017f * p;
            const float b = 0.116f - 0.018f * p;
            glColor4f(r, g, b, master);
            const float y0 = (float)g_h * (float)i / (float)bands;
            const float y1 = (float)g_h * (float)(i + 1) / (float)bands;
            glVertex2f(0.f, y0); glVertex2f((float)g_w, y0);
            glVertex2f((float)g_w, y1); glVertex2f(0.f, y1);
        }
        glEnd();
    }

    // every element rides the card's own envelope
    const float ease = master;

    // ---- the logo, scaled to ~52% of the width, centred a little high
    // the card spans well under half the screen width: it is a title mark,
    // not a banner
    const float aspect = (float)STUDIO_LOGO_W / (float)STUDIO_LOGO_H;
    float dw = (float)g_w * 0.36f;
    float dh = dw / aspect;
    const float maxH = (float)g_h * 0.30f;
    if (dh > maxH) { dh = maxH; dw = dh * aspect; }
    const float x0 = (float)g_w * 0.5f - dw * 0.5f;
    // centred, then nudged down a touch so the mark sits just below the
    // optical centre instead of dead on it
    const float y0 = (float)g_h * 0.50f - dh * 0.5f + 10.f;
    const float px = dw / (float)STUDIO_LOGO_W;
    const float py = dh / (float)STUDIO_LOGO_H;

    // The mark is drawn in ONE batch. Every quad carries the pixel's own
    // colour and its own opacity, so a logo that is not flat white (a grey
    // lower half, say) keeps its tone instead of turning into a hole in the
    // card. The rows overlap by a fraction of a pixel so no hairline shows
    // between them when the mark is scaled down.
    buildLogoQuads();
    glBegin(GL_QUADS);
    for (const LogoQuad& q : g_logoQuads) {
        glColor4f((float)q.r / 255.f, (float)q.g / 255.f, (float)q.b / 255.f,
                  ((float)q.a / 255.f) * ease);
        const float x = x0 + q.x * px;
        const float y = y0 + q.y * py;
        const float w = q.w * px;
        const float h = py + 0.6f;
        glVertex2f(x, y); glVertex2f(x + w, y);
        glVertex2f(x + w, y + h); glVertex2f(x, y + h);
    }
    glEnd();
}

#include "ui.h"
#include "ui_engine.h"
#include "title_intro.h"   // startup title sequence (timeline + layout)
#include <cmath>
#include <cstdio>

namespace {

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

static void drawTitleSequence(float mul) {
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
            setCol(0.58f, 0.61f, 0.68f, wa * mul);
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
                                      0.30f, 0.86f, 0.72f, 0.09f * glow * a * mul);
                }
            }
        }

        // the glyph itself lerps from the body colour to a bright teal-white
        const float mix = glow;
        drawTextCenteredF(L.letterCx[i], L.letterCy[i], s, buf,
                          mixf(0.74f, 0.62f, mixf(0.80f, 0.98f, mix)),
                          mixf(0.76f, 0.95f, mixf(0.86f, 1.00f, mix)),
                          mixf(0.82f, 0.88f, mixf(0.90f, 0.92f, mix)),
                          a * mul);
    }

    // ---- the merged mark
    if (L.markAlpha > 0.002f) {
        const float s = L.markScale;
        drawTextCenteredF(L.markCx, L.markCy, s, MENU_TITLE,
                          0.96f, 0.97f, 0.99f, L.markAlpha * mul);
        // a fading halo while it is still gathering, so the landing reads
        if (L.markPop > 0.004f) {
            for (int k = 0; k < 8; ++k) {
                const float ang = (float)k * 6.2831853f / 8.f;
                drawTextCenteredF(L.markCx + cosf(ang) * 3.f * L.markPop,
                                  L.markCy + sinf(ang) * 3.f * L.markPop,
                                  s, MENU_TITLE, 0.72f, 0.95f, 0.92f,
                                  0.10f * L.markPop * L.markAlpha * mul);
            }
        }
    }
}

// The louver wipe that hands the title over to the menu: vertical slats of
// black sweeping from the left edge to the right, each one clearing as the
// front passes it. The slat alphas ride a sin() envelope, so the wipe fades
// in and out instead of popping at either end.
//
// The slats share their edges exactly. They used to be one pixel wider than
// their slot, so every neighbour overlapped by a pixel and the overlap was
// blended twice - a dark seam ran down every slat boundary and the moving
// shadow behind the title was cut into strips.
static void drawBlinds(float progress, float mul) {
    if (progress <= 0.001f || progress >= 0.999f) return;
    const int N = 14;                                 // slats across
    const float w = (float)g_winW / (float)N;
    const float env = sinf(progress * 3.14159265f);    // 0 at both ends
    for (int i = 0; i < N; ++i) {
        const float front = (float)i / (float)N * 0.55f;  // stagger
        const float p = clamp01((progress - front) / 0.45f);
        const float a = (1.f - p) * env * 0.96f * mul;
        if (a <= 0.003f) continue;
        // exact edges: the slat ends where the next one starts
        rect((float)i * w, 0.f, w, (float)g_winH, 0.f, 0.f, 0.f, a);
    }
}

// The darkening scrim behind the left-docked menu column, so the buttons and
// the hint line stay readable over the title scene. It only covers the
// column's side of the screen and fades out towards the middle.
//
// It is ONE quad with a ramp texture (scrimGradient in the engine). The old
// version drew 64 translucent strips that overlapped by 1.5 pixels to hide
// the seams - but an overlap is blended twice, so every strip boundary
// turned into a dark vertical line, and those lines cut the moving cloud
// shadow behind the title into stripes.
static void menuScrim(float alpha) {
    if (alpha <= 0.002f) return;
    const float w = (float)g_winW * 0.62f;   // fades out before the middle
    scrimGradient(0.f, 0.f, w, (float)g_winH, alpha);
}

// The resting main menu (after the intro, or under a skip cross-fade).
// This has to be the intro's final frame exactly: the same veil and the same
// scrim. The old code swapped to a flat menuScrimLight() here, which made the
// hand-over pop.
static void drawRestingMenu(float alpha) {
    if (alpha <= 0.002f) return;
    titleSceneVeil(0.13f * alpha);
    menuScrim(alpha);
    setCol(1.f, 1.f, 1.f, alpha);
    drawText((float)pauseBtnX(),
             pauseBtnY(0) + PBTN_GAP + 60.f - LP_EM * 2.f,
             menuTitleScale(), MENU_TITLE);
    setCol(0.75f, 0.75f, 0.80f, alpha);
    drawText((float)pauseBtnX(),
             pauseBtnY(0) + PBTN_GAP + 24.f - LP_EM * 0.5f, 1.0f,
             "infinite voxel path tracing");
    const char* labels[4] = { "Continue", "Scenes", "Options", "Quit" };
    for (int i = 0; i < 4; ++i) {
        const float* tint = (i == 0) ? GLASS_TEAL : GLASS_CLEAR;
        const float a = alpha * staggerAlpha(i);
        if (i == 0 && !g_lastScene[0])
            glassButtonDisabled((float)pauseBtnX(), (float)pauseBtnY(i),
                                PBTN_W, PBTN_H, labels[i], 1.5f, a);
        else
            glassButton((float)pauseBtnX(), (float)pauseBtnY(i), PBTN_W,
                        PBTN_H, labels[i], g_mx, g_my, tint, 1.5f, a);
    }
    setCol(0.55f, 0.55f, 0.60f, alpha);
    drawText((float)pauseBtnX(), 40.f, 1.0f,
             "WASD move   double-tap Space fly   E items   F3 HUD");
}

} // namespace

// ---- main menu (left-docked column, glass buttons)
void uiMainDraw() {
    // The startup title sequence owns the opening frames: it draws the name
    // (words -> mark -> menu title) over the title scene and only releases
    // the buttons and the hint line once the mark has landed.
    titleFeedMetrics();
    if (titleIntroRunning()) {
        const TitleIntroLayout L = titleIntroLayout();
        // Click-to-skip dissolves the frozen intro frame into the resting
        // menu instead of cutting to it: the menu is drawn first (under the
        // veil) and every title element is faded by `keep`.
        const float skip = titleIntroSkipFade();
        const float keep = 1.f - skip;
        if (skip > 0.f) drawRestingMenu(skip);
        titleSceneVeil(L.dim * keep);
        drawTitleSequence(keep);
        if (skip > 0.f) {           // the menu underneath already has chrome
            drawBlinds(L.blinds, keep);
            return;
        }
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
        // the louver wipe runs last, on top of the settled menu, so the hand
        // -over is a wipe and not a cut
        drawBlinds(L.blinds, 1.f);
        return;
    }

    // ---- resting main menu (after the intro, or after coming back)
    drawRestingMenu(1.f);
}

void uiMainClick(int x, int y) {
    for (int i = 0; i < 4; ++i) {
        if (!inRect(x, y, pauseBtnX(), pauseBtnY(i), PBTN_W, PBTN_H)) continue;
        if (i == 0) { // CONTINUE
            if (g_lastScene[0]) {
                snprintf(g_openScene, sizeof(g_openScene), "%s", g_lastScene);
                g_openPending = true;
            }
        } else if (i == 1) { // SCENES
            setScreen(SCR_SCENES);
            uiScenesReset();
            uiScenesRefresh();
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

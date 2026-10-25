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

} // namespace

// ---- main menu (left-docked column, glass buttons)
void uiMainDraw() {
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

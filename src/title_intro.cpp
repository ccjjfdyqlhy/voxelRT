#include "title_intro.h"

#include <cmath>

namespace {

// ---------------------------------------------------------------- timeline
// Phase boundaries in seconds (see title_intro.h for the overview).
constexpr float T_WORD0    = 0.12f;  // the first word starts to fade in
constexpr float T_WORD_STEP= 0.22f;  // stagger between the words
constexpr float T_WORD_FADE= 0.80f;  // one word's fade-in (with a slide-up)
constexpr float T_POP0     = 1.05f;  // the first letter is emphasised
constexpr float T_POP_STEP = 0.21f;  // ... and then the next one
constexpr float T_POP      = 0.85f;  // duration of one emphasis
constexpr float T_MERGE0   = 2.40f;  // the letters gather into the mark
constexpr float T_MERGE    = 1.00f;
constexpr float T_HOLD     = 0.45f;  // the mark rests, centred
constexpr float T_GLIDE0   = T_MERGE0 + T_MERGE + T_HOLD; // 3.85: to the menu
constexpr float T_GLIDE    = 1.15f;
constexpr float T_CHROME0  = T_GLIDE0 + T_GLIDE - 0.15f;  // buttons follow
constexpr float T_CHROME   = 0.75f;
// The louver wipe that hands the title over to the menu: vertical black
// slats sweep left to right and clear the menu in behind them. It begins as
// the chrome settles and runs past it - the sequence used to stop at
// T_CHROME0+T_CHROME, which cut the wipe off the instant it started.
constexpr float T_BLINDS0  = T_CHROME0 + 0.12f;
constexpr float T_BLINDS   = 0.95f;
constexpr float T_END      = T_BLINDS0 + T_BLINDS;        // 6.42: settled
// Click-to-skip: instead of jumping to the end, the sequence freezes where
// it is and cross-fades into the resting menu over this long.
constexpr float SKIP_FADE  = 0.40f;

// ------------------------------------------------------------------ easing
float clamp01(float v) { return v < 0.f ? 0.f : (v > 1.f ? 1.f : v); }
float lerp(float a, float b, float p) { return a + (b - a) * p; }

// Smooth start AND end: the "hold still at both ends" of a damped spring.
float smootherstep(float p) {
    p = clamp01(p);
    return p * p * p * (p * (p * 6.f - 15.f) + 10.f);
}

// Critically damped spring, evaluated in closed form from elapsed time.
// Unlike a per-frame integrator it gives the same curve at any frame rate
// (and after a dropped frame), and it approaches 1 without overshooting.
// p = seconds since the move started.
float springStep(float p) {
    if (p <= 0.f) return 0.f;
    const float w = 7.2f;   // stiffness: visibly settled after ~0.55 s
    return 1.f - (1.f + w * p) * expf(-w * p);
}

// ------------------------------------------------------------ composition
// Distances are in ems of the big scale so the picture scales with the
// window, then converted with the font metrics the drawing code reports.
constexpr float WORD_GAP     = 1.55f;  // line spacing, in big-scale ems
constexpr float BIG_MIN      = 3.5f;   // big scale clamp
constexpr float BIG_MAX      = 14.0f;
constexpr float BIG_FILL     = 0.62f;  // four lines fill this much of the height
constexpr float WORD_RISE    = 30.f;   // pixels a word rises while fading in
constexpr float GATHER_ARC   = 0.16f;  // arc of the gathering letters, in ems
constexpr float GLIDE_SAG    = 0.07f;  // dip of the glide path, in ems
constexpr float MARK_POP     = 0.10f;  // the mark's inflate when it forms
constexpr float GLOW_TRAIL   = 0.06f;  // glow that lingers after each pop
constexpr float VEIL_MENU    = 0.13f;  // veil behind the resting menu

TitleIntroAnchor  g_anchor{};
TitleIntroMetrics g_metrics{12.f, {6, 4, 6, 6}, {30, 36, 20, 36}};
bool  g_running = false;
float g_t = 0.f;
bool  g_skipping = false;   // the cross-fade is running
float g_skipT = 0.f;        // seconds into the cross-fade

} // namespace

const char* const TITLE_INTRO_MARK = "V2RT";

namespace {
const char* const kWords[4] = { "Vivid", "Voxels", "Ray", "Traced" };
} // namespace

void titleIntroStart() {
    g_t = 0.f;
    g_running = true;
    g_skipping = false;
    g_skipT = 0.f;
}
void titleIntroUpdate(float dt) {
    if (!g_running) return;
    if (g_skipping) {
        // Freeze the timeline and dissolve the current frame: jumping the
        // clock to T_END made the whole sequence vanish in one frame.
        g_skipT += dt;
        if (g_skipT >= SKIP_FADE) {
            g_skipT = SKIP_FADE;
            g_running = false;   // the fade is done: the menu owns the screen
        }
        return;
    }
    g_t += dt;
    if (g_t >= T_END) g_running = false;
}
float titleIntroTime()    { return g_t; }
bool  titleIntroRunning() { return g_running; }
void  titleIntroSkip() {
    if (!g_running || g_skipping) return;
    g_skipping = true;
    g_skipT = 0.f;
}
float titleIntroSkipFade() {
    if (!g_skipping) return 0.f;
    return smootherstep(g_skipT / SKIP_FADE);
}

const char* titleIntroWord(int i) {
    return (i >= 0 && i < 4) ? kWords[i] : "";
}
int titleIntroWordCount() { return 4; }

void titleIntroSetAnchor(const TitleIntroAnchor& a)  { g_anchor = a; }
void titleIntroSetMetrics(const TitleIntroMetrics& m) { g_metrics = m; }

TitleIntroLayout titleIntroLayout() {
    TitleIntroLayout L{};

    const float winW  = g_anchor.winW;
    const float winH  = g_anchor.winH;
    const float em    = g_metrics.em;
    const float cx    = winW * 0.5f;
    const float cy    = winH * 0.5f;

    // Big scale: the four lines together fill BIG_FILL of the window height,
    // clamped so the composition still fits on very small windows.
    float big = winH * BIG_FILL / (4.f * WORD_GAP * em);
    // width limit: the widest word is the binding constraint (it is "Traced"
    // for the built-in name, but any composition is clamped by its widest one)
    int widestAdv = 1;
    for (int i = 0; i < 4; ++i)
        if (g_metrics.wordAdv[i] > widestAdv) widestAdv = g_metrics.wordAdv[i];
    float bigFitW = winW * 0.82f / (float)widestAdv;
    if (big > bigFitW) big = bigFitW;
    if (big < BIG_MIN) big = BIG_MIN;
    if (big > BIG_MAX) big = BIG_MAX;
    L.bigScale = big;

    const float t = g_t;
    const float lineH = em * big * WORD_GAP;
    // first word's baseline: the four em boxes are stacked, centred on cy
    const float firstY = cy + 1.5f * lineH - em * big * 0.5f;

    // ---- per-word / per-letter levels
    float wordA[4], wordRise[4], glow[4];
    for (int i = 0; i < 4; ++i) {
        wordA[i] = smootherstep((t - (T_WORD0 + (float)i * T_WORD_STEP)) / T_WORD_FADE);
        wordRise[i] = WORD_RISE * (1.f - wordA[i]);

        // emphasis: the letter pops, then holds a little brighter and settles
        const float ps = T_POP0 + (float)i * T_POP_STEP;
        const float p  = clamp01((t - ps) / T_POP);
        glow[i] = wordA[i] * sinf(p * 3.14159265f * 0.5f); // rise, never fall
        if (t > ps + T_POP)
            glow[i] = wordA[i] * (1.f - (1.f - GLOW_TRAIL) *
                                  smootherstep((t - ps - T_POP) / 0.45f));
    }

    // ---- where every letter flies to inside the merged mark
    const float markFullW = (float)(g_metrics.adv[0] + g_metrics.adv[1] +
                                    g_metrics.adv[2] + g_metrics.adv[3]) * big;
    float letterCx[4];
    {
        float x = cx - markFullW * 0.5f;
        for (int i = 0; i < 4; ++i) {
            const float adv = (float)g_metrics.adv[i] * big;
            // glyph ink is centred in its advance box; place its centre
            letterCx[i] = x + adv * 0.5f;
            x += adv;
        }
    }

    const float gather = smootherstep((t - T_MERGE0) / T_MERGE);
    const float glide  = springStep(t - T_GLIDE0);
    const float hold   = smootherstep((t - (T_GLIDE0 - 0.15f)) / 0.55f);

    // ---- the words (tail fades as the letters gather)
    for (int i = 0; i < 4; ++i) {
        const float wordW = (float)g_metrics.wordAdv[i] * big;
        L.wordX[i] = cx - wordW * 0.5f;
        L.wordY[i] = firstY - (float)i * lineH - wordRise[i];
        L.wordAlpha[i] = wordA[i] * (1.f - gather);
        L.wordRise[i] = wordRise[i];
    }

    // ---- the letters: from their word's first slot into the mark
    for (int i = 0; i < 4; ++i) {
        const float wx = L.wordX[i] + (float)g_metrics.adv[i] * big * 0.5f;
        const float wy = L.wordY[i] + em * big * 0.5f;
        float lx = lerp(wx, letterCx[i], gather);
        float ly = lerp(wy, cy, gather);
        // arc: drift upwards as they converge, so they swing in
        ly += GATHER_ARC * em * big * sinf(gather * 3.14159265f);

        // the emphasis pop rides on top of the gather shrink
        float scaleMul = 1.f + 0.22f * sinf(clamp01((t - (T_POP0 + (float)i * T_POP_STEP)) / T_POP) *
                                            3.14159265f);
        L.letterCx[i] = lx;
        L.letterCy[i] = ly;
        L.letterScale[i] = scaleMul * (1.f - 0.15f * gather);
        L.letterAlpha[i] = wordA[i] * (1.f - smootherstep((gather - 0.72f) / 0.28f));
        L.letterGlow[i] = glow[i] * (1.f - gather);
    }

    // ---- the merged mark: appears as the letters arrive, glides to the menu
    const float markScale0 = big * (1.f - 0.15f * hold);
    const float menuS = g_anchor.markScale;
    L.markScale = lerp(markScale0, menuS, glide);
    const float markCx0 = cx;
    const float markCy0 = cy;
    // the resting spot in the menu column (em-box centre)
    const float restCx = g_anchor.markLeft +
                         (float)g_metrics.adv[0] * menuS * 0.5f; // "V" centre
    const float restCy = g_anchor.markY + em * menuS * 0.5f;
    L.markCx = lerp(markCx0, restCx, glide);
    L.markCy = lerp(markCy0, restCy, glide) -
               GLIDE_SAG * em * L.markScale * sinf(glide * 3.14159265f);
    L.markAlpha = smootherstep((t - (T_MERGE0 + T_MERGE * 0.55f)) / (T_MERGE * 0.6f));
    // ... and rests fully once it has landed
    L.markPop = hold * (1.f - smootherstep((t - T_GLIDE0) / (T_GLIDE * 0.6f)));
    L.markScale *= 1.f + MARK_POP * L.markPop;
    L.glide = glide;

    // ---- background veil: the title scene waits behind opaque deep grey
    //      while the name is read, then dissolves in as the letters gather
    //      (so the merge and the reveal land together), and settles as a
    //      light veil behind the resting menu.
    const float reveal = smootherstep((t - (T_MERGE0 - 0.35f)) / (T_MERGE + 1.35f));
    L.dim = (1.f - reveal) * 0.98f + VEIL_MENU * smootherstep((t - T_GLIDE0) / T_GLIDE);

    // ---- menu buttons and hints join after the mark has landed
    L.chrome = smootherstep((t - T_CHROME0) / T_CHROME);

    // ---- the louver wipe into the menu. Progress runs 0 -> 1 over the
    //      whole phase, so it always reaches the end before the sequence
    //      hands over; nothing is cut off mid-stroke any more.
    L.blinds = clamp01((t - T_BLINDS0) / T_BLINDS);
    return L;
}

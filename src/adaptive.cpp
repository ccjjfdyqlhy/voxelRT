// Adaptive internal resolution. Extracted from main.cpp so the state machine
// builds and tests without the window, the GL context or the world.
#include "adaptive.h"
#include "app_state.h"
#include "config.h"

#include <chrono>
#include <cmath>
#include <cstdio>

#if defined(VOXELRT_HAVE_XRANDR)
#include <X11/Xlib.h>
#include <X11/extensions/Xrandr.h>
#elif defined(VOXELRT_PLATFORM_WINDOWS)
#include "platform.h"   // pulls in <windows.h> (NOMINMAX etc.)
#endif

float g_adaptiveScale = 1.f;
int   g_adaptiveParked = 1;
int   g_adaptiveRendered = 1; // the renderer actually ran last frame

[[maybe_unused]] static double nowSeconds() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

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
    }
#if defined(VOXELRT_HAVE_XRANDR)
    else {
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
#elif defined(VOXELRT_PLATFORM_WINDOWS)
    else {
        // the display mode of the primary monitor, cached for a few seconds
        static int    refresh = -1;
        static double probedAt = -1.0;
        if (refresh < 0 || nowSeconds() - probedAt > 5.0) {
            probedAt = nowSeconds();
            refresh = 0;
            DEVMODE dm;
            ZeroMemory(&dm, sizeof(dm));
            dm.dmSize = sizeof(dm);
            if (EnumDisplaySettings(nullptr, ENUM_CURRENT_SETTINGS, &dm) &&
                dm.dmDisplayFrequency > 1)
                refresh = (int)dm.dmDisplayFrequency;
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
FrameCostModel g_costModel;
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
float g_costFloor = -1.f;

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
                            float frameMs, float frameDt) {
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
                belowBudget += fmaxf(1e-4f, frameDt);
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

    if (changed) {
        g_adaptiveScale = (scale >= t - 1e-4f) ? 1.f : scale / t;
        // The next measurement belongs to the new pixel count. Keeping the
        // old scale's fast/EMA estimates made clean mode chain several
        // downward steps before the first new-size sample arrived.
        fast = ema = 0.f;
        belowBudget = 0.f;
    }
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



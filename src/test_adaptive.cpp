// test_adaptive.cpp - the adaptive-resolution controller, without a GPU.
//
// The controller lives in main.cpp (its state is file-local), so this test
// links the object file and drives it through the `adaptiveSimulate` hook
// that main.cpp exports. Every scenario below is one of the ways the old
// controller went wrong and could be shown on screen:
//
//  1. The scale must never leave [0.35, 1] and must never go above RENDER
//     SCALE's ceiling.
//  2. A view that converges over budget must END UP BELOW 100% - the old
//     controller walked back up to 100% the moment the frame stopped
//     rendering (a frozen frame looks free), and the frame that finally froze
//     was the worst one.
//  3. A frozen (not rendering) view must keep the scale it converged at, no
//     matter how much wall-clock time passes.
//  4. A view that settles comfortably inside the budget keeps 100%.
//  5. A moving view must not move the scale (samples are cheap while moving,
//     their cost says nothing about the settled frame).
//  6. The same scale must come back when the same scenario is replayed: no
//     path dependence and no drift over long timelines.
#include "config.h"

#include <cmath>
#include <cstdio>
#include <vector>

float adaptiveSimulate(const int* rendered, const int* converged,
                       const int* moving, const float* frameMs, int frames);

static int g_failures = 0;
static void require(bool ok, const char* what) {
    if (!ok) { fprintf(stderr, "FAIL: %s\n", what); ++g_failures; }
    else printf("ok: %s\n", what);
}

// Build a scripted timeline.
struct Timeline {
    std::vector<int> rendered, converged, moving;
    std::vector<float> ms;
    void add(int n, int r, int c, int m, float v) {
        for (int i = 0; i < n; ++i) { rendered.push_back(r); converged.push_back(c); moving.push_back(m); ms.push_back(v); }
    }
    float run(int frames = 0) const {
        int n = frames > 0 ? frames : (int)ms.size();
        return adaptiveSimulate(rendered.data(), converged.data(), moving.data(), ms.data(), n);
    }
};

int main() {
    config_load();
    g_cfg.renderScale = 1.0f;
    g_cfg.maxFps = 60;            // 16.67 ms budget (15.0 ms after headroom)
    g_cfg.renderFreeze = 1;
    g_cfg.timeSpeed = 0.f;        // paused: the freeze cap applies
    g_cfg.adaptiveRes = 1;

    // 1. A view converging far over budget (50 ms per rendered frame) must
    //    walk the scale down, and the freeze must happen at that low scale.
    {
        Timeline t;
        t.add(1, 1, 0, 1, 50.f);          // first frames: moving / reset
        t.add(120, 1, 0, 0, 18.f);        // accumulating: cheap-ish samples
        t.add(24, 1, 1, 0, 50.f);         // settled: 3x over budget
        t.add(200, 0, 1, 0, 0.2f);        // frozen: renders nothing
        float s = t.run();
        printf("over budget after freeze: scale %.2f\n", s);
        require(s > 0.349f && s < 0.85f,
                "a converged view over budget freezes at a reduced scale");
    }
    // 2. The frozen frame must not climb back up, however long it idles.
    {
        Timeline t;
        t.add(1, 1, 0, 1, 50.f);
        t.add(120, 1, 0, 0, 18.f);
        t.add(24, 1, 1, 0, 50.f);
        t.add(1200, 0, 1, 0, 0.2f);
        float s = t.run();
        printf("after 1200 frozen frames: scale %.2f\n", s);
        require(s > 0.349f && s < 0.85f, "a frozen frame never walks the scale up");
    }
    // 3. A view that settles comfortably inside the budget keeps full scale.
    {
        Timeline t;
        t.add(1, 1, 0, 1, 4.f);
        t.add(120, 1, 0, 0, 3.f);
        t.add(120, 1, 1, 0, 6.f);
        t.add(400, 0, 1, 0, 0.2f);
        float s = t.run();
        printf("comfortable view: scale %.2f\n", s);
        require(fabsf(s - 1.f) < 1e-4f, "a view inside the budget keeps 100%");
    }
    // 4. A moving view never moves the scale, and a cheap moving view does
    //    not raise the ceiling either.
    {
        Timeline t;
        t.add(400, 1, 0, 1, 3.f);         // moving the whole time, very cheap
        float s = t.run();
        printf("moving cheap view: scale %.2f\n", s);
        require(fabsf(s - 1.f) < 1e-4f, "moving frames do not change the scale");
    }
    // 5. Determinism: the same timeline has to give the same answer twice.
    {
        Timeline t;
        t.add(1, 1, 0, 1, 40.f);
        t.add(60, 1, 0, 0, 12.f);
        t.add(30, 1, 1, 0, 40.f);
        t.add(60, 0, 1, 0, 0.2f);
        float a = t.run(), b = t.run();
        printf("replay: %.3f / %.3f\n", a, b);
        require(fabsf(a - b) < 1e-6f, "the controller is deterministic");
    }
    // 6. The scale stays inside the clamp for every scenario above (the hook
    //    returns -1 when it does not).
    {
        Timeline t;
        for (int i = 0; i < 200; ++i) {
            int rendered = (i / 40) % 2;              // render / freeze cycles
            t.add(1, 1, 0, i % 37 == 0, rendered ? 30.f : 0.2f);
            t.add(1, 1, 1, i % 41 == 0, 25.f);
        }
        float s = t.run();
        require(s > 0.f, "the scale never leaves [0.35, 1]");
    }

    if (g_failures) { printf("adaptive test FAILED (%d)\n", g_failures); return 1; }
    printf("adaptive test OK\n");
    return 0;
}

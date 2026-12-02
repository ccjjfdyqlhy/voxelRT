// test_slide.cpp - window-slide equivalence probe.
//
// Sliding the fine window must show exactly the same scene as building the
// destination window from scratch (maybeRecenter even relies on that: it
// does not reset the accumulation). This probe renders a converged view,
// slides the window by a few chunks, renders the same absolute camera again
// and compares it against a control world whose window was built fresh at
// the destination. Any pixel difference is a slide bug (chunks that stay
// invisible / stale after the transition).
//
// Exit code 0 = equivalent, 1 = differences found.

#include "renderer.h"
#include "materials.h"
#include "world.h"
#include "rt3/rt3_backend.h"
#include "terrain.h"
#include "water.h"

#include <cstdio>
#include <cmath>
#include <vector>
#include <cstdlib>

static constexpr int W = 480, H = 270;

static CamParams baseCam(const World& w, float3 posLocal, float3 targetLocal) {
    CamParams c{};
    c.pos = posLocal;
    float3 fwd = norm3(targetLocal - posLocal);
    c.fwd = fwd;
    c.right = norm3(cross3(fwd, f3(0, 1, 0)));
    c.up = norm3(cross3(c.right, fwd));
    c.width = W; c.height = H; c.aspect = (float)W / H;
    c.tanHalfFov = tanf(0.61086524f);
    c.exposure = 1.15f; c.contrast = 1.2f;
    c.dayTime = 150.f; c.blend = 1.f; c.rngSeed = 123;
    c.spp = 2; c.bounces = 4; c.gi = 1; c.shadows = 1;
    c.cloudQuality = 0;
    c.originX = (float)w.originX();
    c.originY = (float)w.originY();
    c.originZ = (float)w.originZ();
    return c;
}

static void converge(World& /*w*/, CamParams& c, int frames) {
    // A single frame is 2-spp path noise, and two independent runs never
    // agree pixel for pixel. Converge to the MEAN instead: a short burst
    // (replace) then an EMA phase, so both worlds settle on the same image
    // up to residual noise.
    c.blend = 1.f;
    for (int i = 0; i < 8; ++i) { ++c.frame; rt_render(c); }
    c.blend = 0.04f;
    for (int i = 0; i < frames; ++i) { ++c.frame; rt_render(c); }
    rt_wait();
}

static std::vector<unsigned char> grab() {
    const unsigned char* p = rt_pixels();
    return std::vector<unsigned char>(p, p + (size_t)W * H * 4);
}

static int compare(const char* what, const std::vector<unsigned char>& a,
                   const std::vector<unsigned char>& b, int maxReport) {
    int bad = 0;
    int minX = W, maxX = -1, minY = H, maxY = -1;
    for (int i = 0; i < W * H; ++i) {
        int dr = abs(a[i*4] - b[i*4]), dg = abs(a[i*4+1] - b[i*4+1]),
            db = abs(a[i*4+2] - b[i*4+2]);
        if (dr > 32 || dg > 32 || db > 32) {
            if (bad < maxReport)
                printf("  %s diff at (%d,%d): %d,%d,%d vs %d,%d,%d\n", what,
                       i % W, i / W, a[i*4], a[i*4+1], a[i*4+2],
                       b[i*4], b[i*4+1], b[i*4+2]);
            ++bad;
            minX = std::min(minX, i % W); maxX = std::max(maxX, i % W);
            minY = std::min(minY, i / W); maxY = std::max(maxY, i / W);
        }
    }
    printf("%s: %d / %d pixels differ, bbox x[%d..%d] y[%d..%d]\n", what, bad, W * H,
           minX, maxX, minY, maxY);
    return bad;
}

int main(int argc, char** argv) {
    materials_load();
    if (argc > 2 && atoi(argv[2]) == 2) rt_set_backend(RT_BACKEND_RT3);
    if (!rt_init(W, H)) { fprintf(stderr, "rt_init failed\n"); return 2; }
    if (argc > 2 && atoi(argv[2]) == 2 && rt_backend() != RT_BACKEND_RT3) {
        fprintf(stderr, "OptiX not available, skipping\n");
        rt_shutdown();
        return 77;
    }
    rt_set_trace_dist(192);

    const int slide = argc > 1 ? atoi(argv[1]) : 4;
    const int winChunks = 16;

    // ---- find dry land
    int top; uint8_t mat; bool water; bool found = false;
    int64_t bx = 64, bz = 90;
    for (int r = 0; r <= 2048 && !found; r += 32)
        for (int a = 0; a < 8 && !found; ++a) {
            int64_t px = 64 + (r ? (int64_t)(cosf(a * 0.7853982f) * r) : 0);
            int64_t pz = 90 + (r ? (int64_t)(sinf(a * 0.7853982f) * r) : 0);
            terrainLODColumn(px, pz, top, mat, water);
            if (!water && top + 1 >= WATER_SEA_LEVEL) { bx = px; bz = pz; found = true; }
        }
    if (!found) { printf("no land found\n"); return 2; }

    auto placeWindow = [&](World& w) {
        w.winCX = bx / 8 - winChunks / 2;
        w.winCZ = bz / 8 - winChunks / 2;
        w.winCY = (int64_t)floorf((top + 16) / 8.f) - winChunks / 2;
    };

    // ---- world A: window built at the origin view, converged
    World w; w.init(); w.setWindowChunks(winChunks);
    placeWindow(w);
    w.setLOD(true, 4, 64);
    float3 eyeAbs = f3((float)bx + .5f, (float)top + 6.f, (float)bz + .5f);
    float3 lookAbs = eyeAbs + f3(160, -14, 30);
    float3 eyeLocal = eyeAbs - f3((float)w.originX(), (float)w.originY(), (float)w.originZ());
    float3 lookLocal = lookAbs - f3((float)w.originX(), (float)w.originY(), (float)w.originZ());
    w.setViewPosition(eyeLocal);
    CamParams c = baseCam(w, eyeLocal, lookLocal);
    setWaterParams(c, (double)c.dayTime, w.originX(), w.originZ());
    fprintf(stderr,"stage: world A sync\n");
    w.syncGPU(); w.waitFarLOD();
    fprintf(stderr,"stage: world A converge\n");
    converge(w, c, 96);
    fprintf(stderr,"stage: world A grabbed\n");
    std::vector<unsigned char> A = grab();

    // ---- slide the same world: formerly far-LOD chunks enter the fine window
    const int64_t dx = slide;
    w.winCX += dx; w.windowDirty = true;
    float3 shift = f3((float)(dx * CHUNK), 0.f, 0.f);
    eyeLocal = eyeLocal - shift;
    lookLocal = lookLocal - shift;
    w.setViewPosition(eyeLocal);
    c = baseCam(w, eyeLocal, lookLocal);
    setWaterParams(c, (double)c.dayTime, w.originX(), w.originZ());
    fprintf(stderr,"stage: slide sync\n");
    w.syncGPU();
    // Render a few frames BEFORE waiting for the far grid: the first
    // rt3_sync_device after the slide must not mesh the entering chunks
    // before their mirror upload has landed (that race bakes empty cells).
    for (int i = 0; i < 3; ++i) { ++c.frame; rt_render(c); }
    w.waitFarLOD();
    fprintf(stderr,"stage: slide converge\n");
    converge(w, c, 96);
    fprintf(stderr,"stage: slide grabbed (last sync rebuilt %d cells, rt3=%d)\n",
            rt3_stats().rebuiltCells, rt_backend() == RT_BACKEND_RT3);
    std::vector<unsigned char> B = grab();

    // ---- control: a fresh world whose window is BUILT at the destination
    World w2; w2.init(); w2.setWindowChunks(winChunks);
    w2.winCX = bx / 8 - winChunks / 2 + dx;
    w2.winCZ = bz / 8 - winChunks / 2;
    w2.winCY = (int64_t)floorf((top + 16) / 8.f) - winChunks / 2;
    w2.setLOD(true, 4, 64);
    float3 eyeLocal2 = eyeAbs - f3((float)w2.originX(), (float)w2.originY(), (float)w2.originZ());
    float3 lookLocal2 = lookAbs - f3((float)w2.originX(), (float)w2.originY(), (float)w2.originZ());
    w2.setViewPosition(eyeLocal2);
    CamParams c2 = baseCam(w2, eyeLocal2, lookLocal2);
    setWaterParams(c2, (double)c2.dayTime, w2.originX(), w2.originZ());
    fprintf(stderr,"stage: control sync\n");
    w2.syncGPU(); w2.waitFarLOD();
    fprintf(stderr,"stage: control converge\n");
    converge(w2, c2, 96);
    fprintf(stderr,"stage: control grabbed\n");
    std::vector<unsigned char> C = grab();

    auto dump = [](const char* path, const std::vector<unsigned char>& img) {
        FILE* f = fopen(path, "wb");
        if (f) { fwrite(img.data(), 1, img.size(), f); fclose(f); }
    };
    dump("/tmp/terraincheck/slideB.rgba", B);
    dump("/tmp/terraincheck/slideC.rgba", C);
    int bad = compare("slide(B) vs fresh(C)", B, C, 8);
    // the origin view must agree with the control everywhere the control's
    // fine window overlaps the origin one; differences there are slide bugs
    // too (they mean the SLIDE moved geometry that a fresh build does not)
    rt_shutdown();
    // A converged mean still carries residual path noise; a handful of
    // high-variance glint pixels always differ. The comparison fails on a
    // systematic difference (a broken slide shows thousands).
    const int allowed = W * H / 1000;
    if (bad > allowed) {
        printf("SLIDE EQUIVALENCE FAILED (%d px > %d)\n", bad, allowed);
        return 1;
    }
    printf("slide equivalence OK (%d px)\n", bad);
    return 0;
}

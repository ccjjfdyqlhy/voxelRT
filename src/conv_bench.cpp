// The convergence harness.
//
// voxelbench measures a single frame at a fixed sample count; it always runs
// with blend = 1, so it never exercises the temporal accumulation the game
// uses in RANDOM mode. This tool reproduces that accumulation exactly and
// dumps the frame at chosen checkpoints, so the convergence curve can be
// measured instead of guessed.
//
// The accumulation semantics are the ones from main.cpp (the paused branch of
// TEMP_FAST): the frame index N is the accumulated sample count and the
// blend weight is spp / N. Because the sample stream is keyed by
// (rngSeed, pixel, frame), a longer run is a strict EXTENSION of a shorter
// one: the last checkpoint of a run is a valid reference for every earlier
// checkpoint of the SAME run.
//
// Usage:
//   conv_bench --scene demo --spp 1 --frames 512 --dump-list 1,2,4,8,...
//              --out DIR [--denoise 0|1] [--gpu 0|1] [--backend dda|optix]

#include "bench_scene.h"
#include "renderer.h"
#include "rt_api.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

static void ppm(const char* path, const unsigned char* p, int w, int h) {
    FILE* f = fopen(path, "wb");
    if (!f) { perror(path); return; }
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (int i = 0; i < w * h; ++i) fwrite(p + i * 4, 1, 3, f);
    fclose(f);
}

// "1,2,4,8" -> {1,2,4,8}; an empty list means "every frame".
static std::vector<int> parseList(const char* s) {
    std::vector<int> v;
    if (!s || !*s) return v;
    const char* p = s;
    while (*p) {
        char* end = nullptr;
        long n = strtol(p, &end, 10);
        if (end == p) break;
        v.push_back((int)n);
        p = end;
        if (*p == ',') ++p;
    }
    return v;
}

int main(int argc, char** argv) {
    BenchSceneOpts o;
    o.workload = "demo";
    o.width = 320;
    o.height = 180;
    o.spp = 1;
    int frames = 512;
    int gpu = 1;
    int optix = 0;
    int denoise = 1;
    float denoiseStrength = -1.f;
    int denoiseRadius = -1;
    const char* outDir = nullptr;
    float denoiseFalloff = -1.f;
    float denoiseVarianceGain = -1.f;
    const char* dumpList = nullptr;
    unsigned seed = 123;

    for (int i = 1; i < argc; ++i) {
        const char* key = argv[i];
        if (!strcmp(key, "--help")) {
            puts("conv_bench --scene demo|sky|ocean|terrain|far|islands --width N --height N "
                 "--spp N --frames N --dump-list LIST --out DIR --seed N --gpu 0|1 "
                 "--backend dda|optix --denoise 0|1 --denoise-strength S --denoise-radius R "
                 "--bounces N --gi 0|1 --shadows 0|1 --ao 0|1 --time T --lod 0|1 "
                 "--far-radius N --cloud-cache 0|1 --reproject 0|1 --window N");
            return 0;
        }
        if (i + 1 == argc) { fprintf(stderr, "missing value for %s\n", key); return 2; }
        const char* v = argv[++i];
        if (!strcmp(key, "--scene")) o.workload = v;
        else if (!strcmp(key, "--width")) o.width = atoi(v);
        else if (!strcmp(key, "--height")) o.height = atoi(v);
        else if (!strcmp(key, "--spp")) o.spp = atoi(v);
        else if (!strcmp(key, "--frames")) frames = atoi(v);
        else if (!strcmp(key, "--dump-list")) dumpList = v;
        else if (!strcmp(key, "--out")) outDir = v;
        else if (!strcmp(key, "--seed")) seed = (unsigned)atoi(v);
        else if (!strcmp(key, "--gpu")) gpu = atoi(v);
        else if (!strcmp(key, "--backend")) optix = !strcmp(v, "optix");
        else if (!strcmp(key, "--denoise")) denoise = atoi(v);
        else if (!strcmp(key, "--denoise-strength")) denoiseStrength = (float)atof(v);
        else if (!strcmp(key, "--denoise-radius")) denoiseRadius = atoi(v);
        else if (!strcmp(key, "--denoise-falloff")) denoiseFalloff = (float)atof(v);
        else if (!strcmp(key, "--denoise-variance-gain")) denoiseVarianceGain = (float)atof(v);
        else if (!strcmp(key, "--bounces")) o.bounces = atoi(v);
        else if (!strcmp(key, "--gi")) o.gi = atoi(v);
        else if (!strcmp(key, "--shadows")) o.shadows = atoi(v);
        else if (!strcmp(key, "--ao")) o.ao = atoi(v);
        else if (!strcmp(key, "--time")) o.dayTime = (float)atof(v);
        else if (!strcmp(key, "--lod")) o.lod = atoi(v);
        else if (!strcmp(key, "--far-radius")) o.farRadius = atoi(v);
        else if (!strcmp(key, "--cloud-cache")) o.cache = atoi(v);
        else if (!strcmp(key, "--reproject")) o.history = atoi(v);
        else if (!strcmp(key, "--window")) o.window = atoi(v);
        else { fprintf(stderr, "unknown option %s\n", key); return 2; }
    }
    if (o.width < 16 || o.height < 16 || o.width > 4096 || o.height > 2160) return 2;
    if (frames < 1 || frames > 20000 || o.spp < 1 || o.spp > 64) return 2;

    o.rngSeed = seed;
    materials_load();
    rt_set_backend(optix ? RT_BACKEND_OPTIX : RT_BACKEND_DDA);
    rt_apply_gpu_config(gpu, .7f);
    if (!rt_init(o.width, o.height)) return 1;
    rt_set_trace_dist(192);

    World w;
    CamParams c;
    if (!setupBenchScene(o, w, c)) {
        fprintf(stderr, "scene '%s' not available\n", o.workload);
        return 1;
    }
    if (denoiseStrength >= 0.f) c.denoiseStrength = denoiseStrength;
    if (denoiseRadius >= 0) c.denoiseRadius = denoiseRadius;
    if (denoiseFalloff >= 0.f) c.denoiseFalloff = denoiseFalloff;
    if (denoiseVarianceGain >= 0.f) c.denoiseVarianceGain = denoiseVarianceGain;
    c.denoise = denoise;
    // The harness measures the paused state: the camera never moves and the
    // clock is frozen, so the game would use the true-accumulation branch.
    c.rngSeed = seed;

    auto t = Clock::now();
    w.syncGPU();
    rt_wait();
    printf("initial_sync_ms=%.3f chunks=%zu scene=%s %dx%d spp=%d denoise=%d strength=%.3f radius=%d seed=%u\n",
           elapsed(t), w.cache().size(), o.workload, o.width, o.height, o.spp, denoise,
           c.denoiseStrength, c.denoiseRadius, seed);

    std::vector<int> dumps = parseList(dumpList);
    std::vector<double> times;
    unsigned accumSamples = 0;
    double totalMs = 0;
    int dumped = 0;
    for (int frame = 1; frame <= frames; ++frame) {
        accumSamples += (unsigned)o.spp;
        c.blend = (float)o.spp / (float)accumSamples;  // the paused branch of TEMP_FAST
        c.accumSamples = rt_effective_samples(c.blend, (float)o.spp, (float)accumSamples);
        c.frame = (unsigned)frame;
        t = Clock::now();
        rt_render(c);
        double ms = elapsed(t);
        times.push_back(ms);
        totalMs += ms;
        bool want = dumps.empty() ? true
                                  : std::find(dumps.begin(), dumps.end(), frame) != dumps.end();
        if (want && outDir) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/f%04d.ppm", outDir, frame);
            ppm(path, rt_pixels(), o.width, o.height);
            ++dumped;
        }
    }
    std::sort(times.begin(), times.end());
    printf("frames=%d dumped=%d mean_ms=%.4f median_ms=%.4f p95_ms=%.4f total_s=%.2f\n",
           frames, dumped, totalMs / frames, times[times.size() / 2],
           times[(times.size() - 1) * 95 / 100], totalMs / 1000.0);
    rt_shutdown();
    return 0;
}

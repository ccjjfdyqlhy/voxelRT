#pragma once
// The benchmark scene setup, shared by voxelbench (the timing harness) and
// conv_bench (the convergence harness).
//
// Both tools must look at EXACTLY the same world, or their numbers cannot be
// compared: a scene change would move the pixels and every RMSE number would
// be meaningless. The setup therefore lives here once.
//
// The scene list is unchanged from the original bench_render.cpp:
//   demo    - the built-in demo structures around the spawn point
//   sky     - the same, looking up at the sky layer
//   ocean   - a water pool with a sandy floor (waves, refraction, absorption)
//   terrain - the procedural terrain, camera placed on dry land
//   far     - the terrain with the far LOD enabled and a light wall
//   islands - the sky layer: floating islands and mountain ranges

#include "materials.h"
#include "terrain.h"
#include "water.h"
#include "world.h"

#include <cstring>

struct BenchSceneOpts {
    const char* workload = "demo";
    int width = 640;
    int height = 360;
    int window = 48;
    int farRadius = 96;
    int lod = 0;
    int clouds = 2;
    int cloudq = -1;   // -1 = leave the cloud quality alone
    int lowspec = 0;
    int clean = 0;
    int skysteps = 6;
    float bloom = -1.f; // < 0 = leave it alone
    float dayTime = 210.f;
    float fog = 0.f;
    int spp = 2;
    int bounces = 6;
    int gi = 1;
    int shadows = 1;
    int ao = 0;
    int cache = 0;
    int history = 0;
    int reference = 0;
    unsigned rngSeed = 123;
    float exposure = 1.15f;
    float contrast = 1.2f;
};

// Builds the scene and fills the camera. Returns false when the workload
// cannot be realised (no dry land, no island).
inline bool setupBenchScene(const BenchSceneOpts& o, World& w, CamParams& c) {
    const char* workload = o.workload;
    w.init();
    w.setWindowChunks(!strcmp(workload, "far") ? 16 : o.window);
    c = CamParams{};
    c.pos = f3(64, 9, 88);
    float3 target = f3(52, 1, 40);
    c.width = o.width;
    c.height = o.height;
    c.aspect = float(o.width) / o.height;
    c.tanHalfFov = tanf(.61086524f);
    c.exposure = o.exposure;
    c.contrast = o.contrast;
    c.dayTime = o.dayTime;
    c.blend = 1;
    c.frame = 1;
    c.rngSeed = o.rngSeed;
    c.fogDensity = o.fog;
    c.spp = o.spp;
    c.bounces = o.bounces;
    c.gi = o.gi;
    c.shadows = o.shadows;
    c.ao = o.ao;
    c.cloudQuality = 2;
    c.cloudCache = o.cache;
    c.reproject = o.history;
    c.reference = o.reference;
    // The tools that do not accumulate keep the filter at its full strength.
    c.accumSamples = 1.f;

    if (o.lowspec) {
        rt_apply_low_spec(c);
        rt_set_trace_dist(160);
        if (o.bloom >= 0.f) c.bloom = o.bloom;
        if (o.cloudq >= 0) c.cloudQuality = o.cloudq;
    }
    if (o.clean) {
        c.deterministic = 1;
        c.spp = 1;
        c.blend = 1;
        c.reproject = 0;
        c.cloudCache = 1;
        c.frame = 1;
        if (c.denoiseRadius > 1) c.denoiseRadius = 1;
        c.atmo.skySteps = o.skysteps;
        c.cloudQuality = o.cloudq >= 0 ? o.cloudq : 2;
        rt_set_trace_dist(160);
    }

    if (!strcmp(workload, "demo") || !strcmp(workload, "sky")) {
        w.buildDemo();
        if (!strcmp(workload, "sky")) target = f3(64, 70, 87);
    } else if (!strcmp(workload, "ocean")) {
        // A pool of water with a sandy floor, seen from just above the
        // surface: the scene exercises the wave normals, the refraction and
        // the depth-dependent absorption.
        w.winCX = 0; w.winCZ = 0; w.winCY = 0;
        for (int x = -60; x < 60; ++x)
            for (int z = -60; z < 60; ++z) {
                w.setLargeAbs(x, 0, z, MAT_SAND);
                for (int y = 1; y <= 5; ++y) w.setLargeAbs(x, y, z, MAT_WATER);
                for (int y = 6; y <= 14; ++y) w.setLargeAbs(x, y, z, MAT_EMPTY);
            }
        // a few rocks breaking the surface
        for (int i = 0; i < 6; ++i) {
            int rx = -40 + i * 17, rz = -30 + i * 11;
            w.setLargeAbs(rx, 1, rz, MAT_STONE);
            w.setLargeAbs(rx, 2, rz, MAT_STONE);
        }
        w.windowDirty = true;
        c.pos = f3(6.f, 6.6f, 44.f);
        target = f3(-2.f, 2.6f, -40.f);
        if (o.clouds >= 0) c.cloudQuality = o.clouds;
        c.dayTime = 250;
    } else {
        w.winCX = 48; w.winCZ = 48;
        int top; uint8_t material; bool water;
        int center = w.winChunksX * CHUNK / 2;
        // The coastline of the procedural terrain can sit anywhere around the
        // origin, and the camera must not start at the bottom of the ocean.
        // Search absolute columns for dry land, then move the window there.
        int64_t bx = 64, bz = 90;
        bool found = false;
        // pass 0 prefers a summit (the heaviest, most scenic terrain),
        // pass 1 temperate grassland, pass 2 any dry land
        for (int pass = 0; pass < 3 && !found; ++pass) {
            for (int r = 0; r <= 2048 && !found; r += 32) {
                for (int a = 0; a < 8 && !found; ++a) {
                    int64_t px = 64 + (r == 0 ? 0 : (int64_t)(cosf(a * 0.7853982f) * r));
                    int64_t pz = 90 + (r == 0 ? 0 : (int64_t)(sinf(a * 0.7853982f) * r));
                    terrainLODColumn(px, pz, top, material, water);
                    bool dry = !water && top + 1 >= WATER_SEA_LEVEL;
                    bool want = pass == 0 ? dry && top >= 55
                                         : pass == 1 ? dry && material == MAT_GRASS
                                                     : dry;
                    if (want) { bx = px; bz = pz; found = true; }
                }
            }
        }
        if (!found) return false;
        w.winCX = bx / 8 - w.winChunksX / 2;
        w.winCZ = bz / 8 - w.winChunksZ / 2;
        terrainLODColumn(bx, bz, top, material, water);
        w.winCY = (int64_t)floorf((top + 12) / 8.f) - w.winChunksY / 2;
        c.pos = f3((float)center,
                   (float)(top + (!strcmp(workload, "far") ? 35 : 12) - w.originBlockY()),
                   (float)center);
        target = c.pos + f3(160, !strcmp(workload, "far") ? -12 : -20, 30);
        if (o.clouds >= 0) c.cloudQuality = o.clouds;
        if (!strcmp(workload, "far")) {
            int64_t tx = w.originBlockX() + center + 400, tz = w.originBlockZ() + center + 40;
            for (int z = 0; z < 16; ++z)
                for (int y = 0; y < 32; ++y)
                    for (int x = 0; x < 16; ++x) w.setLargeAbs(tx + x, top + y, tz + z, MAT_LIGHT);
        }
    }
    if (!strcmp(workload, "islands")) {
        // the sky layer: stand on a floating island and look across the band
        // field (low islands, then the floating mountain ranges)
        auto peakTop = [](int64_t px, int64_t pz) {
            int64_t sp[6];
            int n = skyLODSpans(px, pz, sp);
            int64_t best = 0;
            for (int i = 0; i < n; ++i)
                if (sp[i * 2 + 1] >= 1280 && sp[i * 2 + 1] <= 1568) best = sp[i * 2 + 1];
            return best;
        };
        auto isIslandCol = [](int64_t px, int64_t pz) {
            int64_t sp[6];
            int n = skyLODSpans(px, pz, sp);
            for (int i = 0; i < n; ++i)
                if (sp[i * 2 + 1] <= 1152 && sp[i * 2 + 1] - sp[i * 2] > 10) return sp[i * 2 + 1];
            return (int64_t)0;
        };
        int64_t bx = 0, bz = 0, top = 0;
        bool found = false;
        for (int pass = 0; pass < 3 && !found; ++pass)
            for (int64_t r = 0; r <= 2048 && !found; r += 16)
                for (int a = 0; a < 8 && !found; ++a) {
                    int64_t px = 64 + (r ? (int64_t)(cosf(a * 0.7853982f) * r) : 0);
                    int64_t pz = 90 + (r ? (int64_t)(sinf(a * 0.7853982f) * r) : 0);
                    int t = pass == 2 ? peakTop(px, pz) : isIslandCol(px, pz);
                    if (!t) continue;
                    if (pass == 0) {  // a floating range rising anywhere to the east
                        bool seen = false;
                        for (int64_t dx = 96; dx <= 384 && !seen; dx += 96)
                            if (peakTop(px + dx, pz) || peakTop(px + dx, pz + 48)) seen = true;
                        if (!seen) continue;
                    }
                    bx = px; bz = pz; top = t; found = true;
                }
        if (!found) return false;
        w.winCX = bx / 8 - w.winChunksX / 2;
        w.winCZ = bz / 8 - w.winChunksZ / 2;
        w.winCY = (int64_t)floorf((float)(top + 20) / 8.f) - w.winChunksY / 2;
        c.pos = f3((float)((bx / 8) * 8 + 4 - w.originBlockX()),
                   (float)(top + 5 - w.originBlockY()),
                   (float)((bz / 8) * 8 + 4 - w.originBlockZ()));
        target = c.pos + f3(190, -8, 50);
        c.cloudQuality = 2;
        w.setViewPosition(c.pos);
        w.setLOD(o.lod != 0, 12, o.farRadius);
    }

    c.fwd = norm3(target - c.pos);
    c.right = norm3(cross3(c.fwd, f3(0, 1, 0)));
    c.up = norm3(cross3(c.right, c.fwd));
    c.originX = (float)w.originX();
    c.originY = (float)w.originY();
    c.originZ = (float)w.originZ();
    setWaterParams(c, (double)c.dayTime, w.originX(), w.originZ());
    w.setViewPosition(c.pos);
    w.setLOD(o.lod != 0, 12, o.farRadius);
    return true;
}

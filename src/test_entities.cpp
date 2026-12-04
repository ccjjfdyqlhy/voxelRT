// test_entities.cpp - rigid-body physics probe (CPU + software raytracer).
// 1. physicalize -> the voxels leave the mirror, the body holds their mass
// 2. gravity -> the body falls, its COM position follows v*dt
// 3. impulse -> dv = J/m exactly (momentum conservation), off-centre hits
//    add spin
// 4. rest -> the body settles and bakes: the voxels are journalled back

#include "renderer.h"
#include "materials.h"
#include "world.h"
#include "terrain.h"
#include "savegame.h"
#include "physics.h"
#include "tools.h"
#include "entities.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cstdint>

static int g_failed = 0;
static void require(bool ok, const char* what) {
    printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failed;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("stage: materials\n");
    materials_load();
    printf("stage: scene\n");
    // never touch the player's scenes: a scratch scene for the journal
    save_set_scene("_enttest");
    save_scene_create("_enttest");
    printf("stage: rt_init\n");
    if (!rt_init(160, 90)) { printf("no GPU, skipping\n"); return 77; }
    printf("stage: world\n");

    World w;
    w.init();
    w.setWindowChunks(32);
    // Find a column of guaranteed air: the terrain generator fills the
    // window, so a fixed altitude is NOT air - scan the column and place the
    // platform well above whatever the terrain reaches.
    int surface = 0;
    for (int z = 54; z < 90; ++z)
        for (int x = 54; x < 90; ++x)
            for (int y = 0; y < 120; ++y)
                if (w.largeAtLocal(x, y, z) != MAT_EMPTY && y > surface)
                    surface = y;
    const int top = surface + 6;   // clear of the highest column nearby
    // clear the air the body falls through: trees and plants live above the
    // terrain surface, and a stray leaf would catch the body on frame one
    for (int z = 50; z < 94; ++z)
        for (int x = 50; x < 94; ++x)
            for (int y = top + 1; y < top + 40; ++y)
                w.setLargeLocal(x, y, z, MAT_EMPTY);
    for (int z = 56; z < 88; ++z)
        for (int x = 56; x < 88; ++x)
            w.setLargeLocal(x, top, z, MAT_STONE);
    printf("  terrain surface at y=%d, platform at y=%d\n", surface, top);

    // ---- 1. physicalize a 4x2x4 gold block region hovering above the slab
    BoxSel sel;
    sel.set(56, top + 12, 56, 59, top + 13, 59); // 4x2x4 large cells
    for (int z = 56; z < 60; ++z)
        for (int x = 56; x < 60; ++x)
            for (int y = top + 12; y < top + 14; ++y)
                w.setLargeLocal(x, y, z, MAT_GOLD);
    int idx = entityPhysicalize(w, sel);
    require(idx >= 0, "physicalize spawns a body");
    if (idx < 0) {
        printf("physicalize failed - diagnostics:\n");
        printf("  slab readback (56,21,56): %d (stone=%d)\n",
               w.voxelAtSmall(56 * 8, 21 * 8, 56 * 8), MAT_STONE);
        int n = 0;
        for (int z = sel.z0 * SUB_SCALE; z < (sel.z1 + 1) * SUB_SCALE; ++z)
            for (int y = sel.y0 * SUB_SCALE; y < (sel.y1 + 1) * SUB_SCALE; ++y)
                for (int x = sel.x0 * SUB_SCALE; x < (sel.x1 + 1) * SUB_SCALE; ++x)
                    if (w.voxelAtSmall(x, y, z)) ++n;
        printf("  occupied cells in selection: %d\n", n);
        return 1;
    }
    VoxelBody* b = entityGet((size_t)idx);
    require(b != nullptr, "body exists");
    if (!b) { printf("no body - aborting\n"); return 1; }
    require(w.voxelAtSmall(56 * 8, 27 * 8, 56 * 8) == MAT_EMPTY,
            "the region left the mirror");
    require(fabsf(b->mass - 32.f) < 1e-3f, "mass = voxel count / 512");
    // COM of a uniform box = its centre, in SMALL-cell units (the body grid)
    float3 comExpect = f3(2.f * SUB_SCALE, 1.f * SUB_SCALE, 2.f * SUB_SCALE);
    printf("  COM: %.3f %.3f %.3f (expect %.1f %.1f %.1f)\n",
           b->comLocal.x, b->comLocal.y, b->comLocal.z,
           comExpect.x, comExpect.y, comExpect.z);
    require(fabsf(b->comLocal.x - comExpect.x) < 1e-3f &&
            fabsf(b->comLocal.y - comExpect.y) < 1e-3f &&
            fabsf(b->comLocal.z - comExpect.z) < 1e-3f,
            "COM at the box centre");

    // ---- 1b. the stamped body must keep its real size. comLocal and the
    // cell indices are SMALL cells while b.p* is in BLOCKS; a missing
    // small->block conversion used to stamp the body eight times too large,
    // which is what made a physicalized build look enlarged and broken into
    // separate, spaced-out blocks.
    {
        Player probe{};
        probe.pos = f3(-50.f, 1.f, -50.f);
        entitiesTick(w, probe, 1.f / 60.f, f3(0, -100.f, 0), f3(0, 1, 0));
        int64_t mn[3] = { INT64_MAX, INT64_MAX, INT64_MAX };
        int64_t mx[3] = { INT64_MIN, INT64_MIN, INT64_MIN };
        for (int64_t key : b->stamped) {
            int64_t c[3] = { (key >> 42) & 0x1FFFFF, (key >> 21) & 0x1FFFFF,
                             key & 0x1FFFFF };
            for (int a = 0; a < 3; ++a) {
                if (c[a] & 0x100000) c[a] |= ~0x1FFFFFLL;
                mn[a] = std::min(mn[a], c[a]);
                mx[a] = std::max(mx[a], c[a]);
            }
        }
        const double ex = (double)(mx[0] - mn[0]) / SUB_SCALE;
        const double ey = (double)(mx[1] - mn[1]) / SUB_SCALE;
        const double ez = (double)(mx[2] - mn[2]) / SUB_SCALE;
        printf("  stamped extent: %.1f x %.1f x %.1f large blocks\n", ex, ey, ez);
        require(ex > 3.5 && ex < 5.0 && ey > 1.5 && ey < 3.0 &&
                ez > 3.5 && ez < 5.0,
                "the stamped body keeps its real size (no 8x blow-up)");
    }

    // ---- 2. gravity moves the body down with v = g*t
    double y0 = b->py;
    Player p{}; // dummy player far away
    p.pos = f3(-50.f, 1.f, -50.f);
    const float dt = 1.f / 60.f;
    for (int i = 0; i < 30; ++i) {
        entitiesTick(w, p, dt, f3(0, -100.f, 0), f3(0, 1, 0));
        if (i % 5 == 0)
            printf("    t=%d y=%.4f vy=%.3f\n", i, b->py, b->vel.y);
    }
    double dy = y0 - b->py; // falling = COM y decreases
    printf("  fall: y0=%.3f y1=%.3f drop=%.3f\n", y0, b->py, dy);
    // v after 30 ticks = g*t*30, displacement = g*(t*30)^2/2 (mean speed)
    double expect = 0.5 * 22.0 * (30 * dt) * (30 * dt);
    require(dy > expect * 0.6 && dy < expect * 1.25,
            "free fall matches g*t^2/2 (impacts aside)");

    // ---- 3. impulse: dv = J/m; off-centre adds angular momentum
    float3 v0 = b->vel;
    entityImpulse(idx, b->px, b->py, b->pz + 2.0, f3(4.f, 0.f, 0.f));
    float dvx = b->vel.x - v0.x;
    require(fabsf(dvx - 4.f / b->mass) < 1e-3f, "central impulse: dv = J/m");
    float spin0 = len3(b->angvel);
    require(spin0 > 1e-4f, "offset impulse produces spin");

    // ---- 4. rest + bake (the settled pose is journalled, body retires)
    printf("  falling: y0=%.3f\n", b->py);
    // The platform is ONE layer of large blocks (y = top .. top + 1) and the
    // body is two blocks tall, so resting on it puts the COM at top + 2.
    // Track the lowest COM on the way down: a body that sank into - or
    // through - the platform is the tunnelling bug this test used to miss
    // (it only checked that the body eventually baked).
    double lowestY = b->py;
    auto tA = std::chrono::steady_clock::now();
    for (int i = 0; i < 60 * 60 && entityGet((size_t)idx); ++i) {
        entitiesTick(w, p, dt, f3(0, -100.f, 0), f3(0, 1, 0));
        if (VoxelBody* cur = entityGet((size_t)idx)) lowestY = std::min(lowestY, cur->py);
        if (i == 600) {
            double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tA).count() / 600.0;
            printf("  tick cost: %.2f ms/frame\n", ms);
        }
        if (i % 300 == 0) {
            VoxelBody* cur = entityGet((size_t)idx);
            if (cur)
                printf("  t=%5.1fs y=%8.3f v=(%.3f %.3f %.3f) w=%.3f asleep=%d\n",
                       i * dt, cur->py, cur->vel.x, cur->vel.y, cur->vel.z,
                       len3(cur->angvel), (int)cur->asleep);
        }
    }
    require(entityGet((size_t)idx) == nullptr,
            "the body settles, bakes and retires");
    printf("  lowest COM y=%.3f (platform top %d, resting %d)\n", lowestY,
           top + 1, top + 2);
    require(lowestY > top + 1.5,
            "the body rests on the one-block platform, not inside it");
    // the bake wrote the settled pose into the journal buffer: flush it to
    // disk (with an empty state) and confirm the file holds the records
    {
        save_flush(w, WorldState{});
        JournalReader r{};
        bool have = save_journal_begin(r);
        require(have, "the bake flush produced a journal file");
    }
    // ---- 5. the player must be able to push a body by walking into it
    {
        printf("  player push:\n");
        // a fresh 2x2x2 body on the platform, clear of the first test
        BoxSel sel2;
        sel2.set(68, top + 1, 56, 69, top + 2, 57);
        for (int z = 56; z <= 57; ++z)
            for (int x = 68; x <= 69; ++x)
                for (int y = top + 1; y <= top + 2; ++y)
                    w.setLargeLocal(x, y, z, MAT_GOLD);
        int idx2 = entityPhysicalize(w, sel2);
        require(idx2 >= 0, "push test body spawns");
        if (idx2 < 0) { printf("no push body - aborting\n"); return 1; }
        VoxelBody* pb = entityGet((size_t)idx2);
        Player pp{};
        pp.pos = f3(66.0f, (float)(top + 1), 56.5f);
        pp.vel = f3(0, 0, 0);
        pp.wishDir = f3(1, 0, 0);
        pp.wishSpeed = 5.f;
        const double x0 = pb->px;
        for (int i = 0; i < 90; ++i) {
            playerStep(pp, w, dt);
            entitiesTick(w, pp, dt, f3(0, -100.f, 0), f3(0, 1, 0));
            if (!entityGet((size_t)idx2)) break;
        }
        VoxelBody* pb2 = entityGet((size_t)idx2);
        double moved = pb2 ? pb2->px - x0 : 0.0;
        printf("    body moved %.3f blocks, player x=%.3f\n", moved, pp.pos.x);
        require(moved > 0.05, "walking into a body pushes it");
    }

    entitiesClear();
    printf(g_failed ? "ENTITIES TEST FAILED (%d)\n" : "ENTITIES TEST PASSED\n",
           g_failed);
    return g_failed ? 1 : 0;
}

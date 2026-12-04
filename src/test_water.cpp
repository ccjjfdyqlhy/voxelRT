// test_water.cpp - headless test of the water model and the swimming physics.
//
// Three things are checked:
//
//   1. the shared wave field: the GPU path (window-local coordinates plus a
//      phase reduced on the host) must agree with the CPU path (absolute
//      double coordinates), otherwise the player would float on a surface that
//      is not the one the renderer draws,
//   2. the buoyancy: a player dropped into a pool must settle at the surface
//      with the head out of the water, and must not sink or shoot away,
//   3. the swim controls: the player has to be able to go up and to go down.
//
// The test uses synthetic worlds, never the player's saves.

#include <cstdio>
#include <cmath>
#include <vector>

#include "renderer.h"
#include "world.h"
#include "physics.h"
#include "water.h"
#include "fluid.h"

namespace {

bool g_fail = false;

void check(bool cond, const char* what) {
    if (cond) { printf("  ok: %s\n", what); }
    else { g_fail = true; printf("  FAIL: %s\n", what); }
}

// A pool with a solid floor: water from y=1 up to waterTop. The window
// origin is at chunk (0,0,0), so the window-local coordinates ARE the
// absolute ones and the test can reason about them directly.
void makePool(World& w, int waterTop) {
    w.init();
    w.setWindowChunks(8);
    w.winCX = 0; w.winCY = 0; w.winCZ = 0;
    for (int x = -8; x < 8; ++x)
        for (int z = -8; z < 8; ++z) {
            w.setLargeAbs(x, 0, z, MAT_STONE);       // the floor
            for (int y = 1; y <= waterTop; ++y)
                w.setLargeAbs(x, y, z, MAT_WATER);    // the water body
            for (int y = waterTop + 1; y <= 24; ++y)
                w.setLargeAbs(x, y, z, MAT_EMPTY);    // clear the sky above
        }
    w.windowDirty = true;
}

// Run the physics for a fixed number of steps.
void step(Player& p, World& w, int steps, float dt) {
    for (int i = 0; i < steps; ++i) playerStep(p, w, dt);
}

// ---------------------------------------------------------------- 1. waves
void testWaveField() {
    printf("wave field\n");
    // The GPU evaluates the field at window-local coordinates with the origin
    // phase pre-reduced on the host; the CPU evaluates it in absolute double
    // coordinates. Both must produce the same height.
    const double originX = 123456.5, originZ = -98765.25;
    const double t = 137.0;
    WaterParams wp = makeWaterParams(t, originX, originZ);
    double worstH = 0.0, worstN = 0.0;
    for (int i = 0; i < 64; ++i) {
        const double lx = (double)((i * 13) % 900) - 450.0;   // window-local
        const double lz = (double)((i * 29) % 700) - 350.0;
        float h1, d1x, d1z;
        waterSampleLocal(wp, (float)lx, (float)lz, h1, d1x, d1z);
        float h2, d2x, d2z;
        waterSampleAbs(originX + lx, originZ + lz, t, h2, d2x, d2z);
        worstH = fmax(worstH, (double)fabsf(h1 - h2));
        worstN = fmax(worstN, (double)fabsf(d1x - d2x));
        worstN = fmax(worstN, (double)fabsf(d1z - d2z));
    }
    printf("    max height difference %.3e, max gradient difference %.3e\n",
           worstH, worstN);
    check(worstH < 2e-3f, "the CPU and the GPU wave fields agree");
    check(worstN < 2e-3f, "the CPU and the GPU wave gradients agree");

    // the amplitude must stay inside the top water block, or the surface
    // would leave the voxel it belongs to
    float lo = 1e9f, hi = -1e9f;
    for (int i = 0; i < 512; ++i) {
        float h, dx, dz;
        waterSampleLocal(wp, (float)(i * 7 % 1024), (float)(i * 11 % 1024),
                         h, dx, dz);
        lo = fminf(lo, h); hi = fmaxf(hi, h);
    }
    printf("    wave height range [%.3f, %.3f]\n", lo, hi);
    check(lo >= -WATER_MAX_AMPLITUDE - 1e-4f &&
          hi <=  WATER_MAX_AMPLITUDE + 1e-4f,
          "the wave height stays inside the top water block");
}

// ------------------------------------------------------------- 2. buoyancy
void testBuoyancy() {
    printf("buoyancy\n");
    World w;
    makePool(w, 6);              // water from y=1 to y=6, surface at y=7
    Player p;
    p.pos = f3(0.5f, 12.0f, 0.5f);   // dropped from above the pool
    p.vel = f3(0, 0, 0);

    // A body at neutral buoyancy only accelerates slowly, so the player
    // needs a few seconds to work its way back up to the surface.
    step(p, w, 1500, 1.f / 120.f);   // 12.5 seconds
    printf("    resting at y=%.3f, submerged %.3f, head under %d\n",
           p.pos.y, p.submerged, (int)p.headUnder);
    check(p.inWater, "the player is in the water");
    check(!p.headUnder, "the head is out of the water while floating");
    check(p.submerged > 0.65f && p.submerged < 0.95f,
          "the player floats with most of the body submerged");
    // the surface of the pool is at y=7, so a floating player sits just below
    // it with the head above
    check(p.pos.y > 4.8f && p.pos.y < 5.8f, "the player floats on the surface");

    // it must settle: no drift, no bouncing
    const float y0 = p.pos.y;
    step(p, w, 240, 1.f / 120.f);
    printf("    after 2 more seconds y=%.3f (was %.3f)\n", p.pos.y, y0);
    check(fabsf(p.pos.y - y0) < 0.2f, "the floating player is at rest");
    check(fabsf(p.vel.y) < 0.6f, "the floating player has no vertical drift");
}

// ------------------------------------------------------------ 3. swimming
void testSwimming() {
    printf("swimming\n");
    World w;
    makePool(w, 6);
    Player p;
    p.pos = f3(0.5f, 4.0f, 0.5f);    // deep in the pool
    p.vel = f3(0, 0, 0);
    step(p, w, 60, 1.f / 120.f);

    // swim up
    p.waterInput = 1.f;
    const float before = p.pos.y;
    step(p, w, 120, 1.f / 120.f);
    printf("    swam up from y=%.3f to y=%.3f\n", before, p.pos.y);
    check(p.pos.y > before + 0.5f, "swimming up raises the player");

    // swim down
    p.waterInput = -1.f;
    const float after = p.pos.y;
    step(p, w, 120, 1.f / 120.f);
    printf("    swam down from y=%.3f to y=%.3f\n", after, p.pos.y);
    check(p.pos.y < after - 0.5f, "swimming down lowers the player");

    // swimming is slower than walking
    p.waterInput = 0.f;
    p.wishDir = f3(1, 0, 0);
    p.wishSpeed = 5.f;
    step(p, w, 240, 1.f / 120.f);
    printf("    horizontal speed in water: %.2f\n", p.vel.x);
    check(p.vel.x > 0.5f && p.vel.x < 4.6f, "swimming is slower than walking");
}

// ------------------------------------------------------------ 4. the fluid
// A large placed water block is converted into small particles; the water
// has to fall, spread into a layer and stop. Natural terrain water must NOT
// move.
void testFluid() {
    printf("fluid simulation\n");
    World w;
    w.init();
    w.setWindowChunks(8);
    w.winCX = 0; w.winCY = 0; w.winCZ = 0;
    for (int x = -6; x < 6; ++x)
        for (int z = -6; z < 6; ++z) {
            w.setLargeAbs(x, 0, z, MAT_STONE);   // the floor
            for (int y = 1; y <= 12; ++y) w.setLargeAbs(x, y, z, MAT_EMPTY);
        }
    w.windowDirty = true;

    FluidSim sim;
    w.setLargeAbs(0, 6, 0, MAT_WATER);
    w.addWaterSourceAbs(0, 6, 0);
    sim.invalidateSources();
    const float3 view = f3(0.f, 6.f, 0.f);
    for (int i = 0; i < 400; ++i) sim.tick(w, 1.f / 60.f, view);

    auto blockHasWater = [&](int bx, int by, int bz) {
        for (int sy = 0; sy < SUB_SCALE; ++sy)
            for (int sz = 0; sz < SUB_SCALE; ++sz)
                for (int sx = 0; sx < SUB_SCALE; ++sx)
                    if (w.voxelAtSmall(bx * SUB_SCALE + sx,
                                       by * SUB_SCALE + sy,
                                       bz * SUB_SCALE + sz) == MAT_WATER)
                        return true;
        return false;
    };
    int spread = 0;
    for (int x = -4; x <= 4; ++x)
        for (int z = -4; z <= 4; ++z)
            if (blockHasWater(x, 1, z)) ++spread;
    printf("    %zu small particles, %d floor blocks hold water\n",
           sim.particleCount(), spread);
    check(sim.particleCount() == FluidSim::PARTICLES_PER_BLOCK,
          "the large source became 512 small particles");
    check(w.largeAtLocal(0, 6, 0) == MAT_EMPTY,
          "the large source block was replaced by particles");
    check(spread > 0, "the water falls to the floor");
    check(spread >= 4, "the water spreads over the floor");
    check(spread < 80, "the water does not spread forever");

    // natural terrain water must not move: a full block of water with no
    // source next to it must stay exactly where it is
    World w2;
    w2.init();
    w2.setWindowChunks(8);
    w2.winCX = 0; w2.winCY = 0; w2.winCZ = 0;
    for (int x = -4; x < 4; ++x)
        for (int z = -4; z < 4; ++z) {
            w2.setLargeAbs(x, 0, z, MAT_STONE);
            w2.setLargeAbs(x, 1, z, MAT_WATER);   // a pool, no sources
            for (int y = 2; y <= 6; ++y) w2.setLargeAbs(x, y, z, MAT_EMPTY);
        }
    w2.windowDirty = true;
    FluidSim sim2;
    for (int i = 0; i < 300; ++i) sim2.tick(w2, 1.f / 60.f, f3(0.f, 3.f, 0.f));
    bool stillThere = true;
    for (int x = -4; x < 4; ++x)
        for (int z = -4; z < 4; ++z)
            if (w2.largeAtLocal(x, 1, z) != MAT_WATER) stillThere = false;
    check(stillThere, "natural water is scenery and never drains");
}

}  // namespace

int main() {
    printf("water test: wave field, buoyancy, swimming, fluid\n");
    testWaveField();
    testBuoyancy();
    testSwimming();
    testFluid();
    if (g_fail) { printf("water test FAILED\n"); return 1; }
    printf("water test OK\n");
    return 0;
}

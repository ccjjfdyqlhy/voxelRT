// test_particle_physics.cpp - headless tests for the unified particle solver.
//
// 1. equal and opposite impulses (linear + angular) and the world ledger
// 2. debris: a point particle settles on the voxel floor, no tunnelling
// 3. the fixed-step world: one frame at 1/60 runs exactly two 1/120 steps
// 4. fluid particles: a body in water receives buoyancy/drag through the
//    same impulse API

#include "world.h"
#include "physics.h"
#include "physics/solver.h"
#include "physics/physics_world.h"
#include "particles.h"
#include "fluid.h"
#include "materials.h"
#include "entities.h"
#include "tools.h"

#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

static int g_fail = 0;
static void check(bool ok, const char* what) {
    printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_fail;
}

static void testContactMomentum() {
    printf("contact momentum\n");
    phys::BodyState a, b;
    a.px = 0; a.py = 0; a.pz = 0;
    a.vel = f3(1, 0, 0);
    a.invMass = 1.f;
    a.invInertia = f3(0, 0, 0); // point masses: no spin, clean check
    a.active = true;
    b = a;
    b.px = 1.0;
    b.vel = f3(-1, 0, 0);
    phys::Contact c;
    c.a = &a; c.b = &b;
    c.px = 0.5; c.py = 0; c.pz = 0;
    c.n = f3(1, 0, 0);
    c.restitution = 0.f;
    c.friction = 0.f;
    phys::MomentumLedger ledger;
    float jn = phys::solveContact(c, &ledger);
    printf("  jn=%.3f va=%.3f vb=%.3f\n", jn, a.vel.x, b.vel.x);
    check(jn > 0.f, "a closing contact produces a positive impulse");
    check(fabsf(a.vel.x + b.vel.x) < 1e-4f,
          "the two bodies keep the total momentum (1 + -1 = 0)");
    check(fabsf(a.vel.x - b.vel.x) < 1e-4f,
          "an inelastic equal-mass hit leaves a common velocity");

    // static world: A gets the full impulse, the ledger gets the opposite
    phys::BodyState s;
    s.px = 0; s.py = 2; s.pz = 0;
    s.vel = f3(0, -3, 0);
    s.invMass = 1.f;
    s.invInertia = f3(0, 0, 0);
    s.active = true;
    phys::MomentumLedger wl;
    phys::Contact floor;
    floor.a = &s;
    floor.px = 0; floor.py = 0.5; floor.pz = 0;
    floor.n = f3(0, -1, 0); // body -> world (down)
    floor.restitution = 0.f;
    floor.friction = 0.f;
    float jn2 = phys::solveContact(floor, &wl);
    printf("  static: jn=%.3f body vy=%.3f world.y=%.3f\n", jn2, s.vel.y,
           wl.world[1]);
    check(jn2 > 0.f && s.vel.y >= -1e-4f, "the floor stops the falling body");
    check(fabs(s.vel.y + wl.world[1] - (-3.0)) < 1e-4,
          "the momentum handed to the static world is recorded");
}

static void initFloorWorld(World& w) {
    w.init();
    w.setWindowChunks(8);
    w.winCX = 0; w.winCY = 0; w.winCZ = 0;
    for (int x = -6; x <= 6; ++x)
        for (int z = -6; z <= 6; ++z) {
            w.setLargeAbs(x, 0, z, MAT_STONE);
            for (int y = 1; y <= 10; ++y) w.setLargeAbs(x, y, z, MAT_EMPTY);
        }
    w.windowDirty = true;
}

static void testDebrisFloor() {
    printf("debris particle\n");
    World w;
    initFloorWorld(w);
    ParticleSystem ps;
    ps.spawn(f3(0.5f, 5.0f, 0.5f), f3(0, 0, 0), f3(1, 1, 1),
             0.25f, 10.f, false);
    const float dt = 1.f / 120.f;
    for (int i = 0; i < 600; ++i) ps.update(w, dt);
    const Particle* p = ps.data();
    printf("  particle y=%.3f rest=%.2f active=%d\n", p[0].pos.y, p[0].rest,
           (int)p[0].active);
    check(p[0].pos.y > 0.95f && p[0].pos.y < 1.30f,
          "the debris particle rests on the floor (no tunnelling)");
    check(fabsf(p[0].vel.y) < 0.5f, "the debris particle has settled");

    // a horizontal particle must hit a wall, not pass through it
    for (int x = -6; x <= 6; ++x)
        for (int y = 1; y <= 4; ++y)
            w.setLargeAbs(3, y, x, MAT_STONE);
    ParticleSystem wall;
    wall.spawn(f3(0.5f, 2.5f, 0.5f), f3(6.f, 0.f, 0.f), f3(1, 1, 1),
               0.25f, 10.f, false);
    for (int i = 0; i < 240; ++i) wall.update(w, dt);
    const Particle* wp = wall.data();
    printf("  wall particle x=%.3f\n", wp[0].pos.x);
    check(wp[0].pos.x < 2.9f, "the debris particle does not pass through a wall");
}

static void testFixedStep() {
    printf("fixed step\n");
    World w;
    initFloorWorld(w);
    Player p;
    p.pos = f3(0.5f, 6.f, 0.5f);
    ParticleSystem ps;
    FluidSim fluid;
    phys::PhysicsWorld world;
    world.setFixedStep(120.f);
    p.vel = f3(0, 0, 0);
    const float y0 = p.pos.y;
    world.step(w, p, ps, fluid, 1.f / 60.f, f3(0, -100.f, 0), f3(0, 1, 0));
    printf("  steps=%llu accum=%.5f y=%.3f\n",
           (unsigned long long)world.steps(), world.accumulator(), p.pos.y);
    check(world.steps() == 2, "one 60 Hz frame runs two 120 Hz substeps");
    check(world.accumulator() < 1e-5f, "the accumulator is left empty");
    check(p.pos.y < y0, "the player falls inside the fixed-step world");
}

static void testWorldLedger() {
    printf("runtime ledger\n");
    World w;
    initFloorWorld(w);
    BoxSel sel;
    sel.set(1, 2, 1, 2, 3, 2);
    for (int z = 1; z <= 2; ++z)
        for (int x = 1; x <= 2; ++x)
            for (int y = 2; y <= 3; ++y) w.setLargeAbs(x, y, z, MAT_GOLD);
    int idx = entityPhysicalize(w, sel);
    check(idx >= 0, "a body physicalizes into the unified world");
    Player p;
    p.pos = f3(-50.f, 1.f, -50.f);
    ParticleSystem ps;
    FluidSim fluid;
    phys::PhysicsWorld world;
    world.setFixedStep(120.f);
    for (int i = 0; i < 60; ++i)
        world.step(w, p, ps, fluid, 1.f / 60.f, f3(0, -100.f, 0),
                   f3(0, 1, 0));
    printf("  ledger world=(%.3f %.3f %.3f) steps=%llu\n",
           world.ledger().world[0], world.ledger().world[1],
           world.ledger().world[2], (unsigned long long)world.steps());
    check(fabs(world.ledger().world[1]) > 1e-6,
          "the runtime ledger records static-world momentum");
    entitiesClear();
}


// A body dropped on a floor that is ONE layer of large blocks must rest on
// it. The collision box is the AABB of the rotated voxel grid, so it dips
// into the floor as the body turns; while those pre-existing overlaps were
// filtered out of the sweeps the floor was invisible to a resting body and
// it sank straight through anything one block thick.
static void testBodySingleLayerFloor() {
    printf("rigid body on a single-layer floor\n");
    World w;
    initFloorWorld(w);            // exactly one layer of large stone at y=0
    BoxSel sel;
    sel.set(1, 3, 1, 2, 4, 2);    // 2x2x2 gold, two blocks above the floor
    for (int z = 1; z <= 2; ++z)
        for (int x = 1; x <= 2; ++x)
            for (int y = 3; y <= 4; ++y) w.setLargeAbs(x, y, z, MAT_GOLD);
    int idx = entityPhysicalize(w, sel);
    check(idx >= 0, "the body spawns");
    Player p; p.pos = f3(-50.f, 1.f, -50.f);
    ParticleSystem ps; FluidSim fluid; phys::PhysicsWorld world;
    world.setFixedStep(120.f);
    double minY = 1e30;
    for (int i = 0; i < 600 && entityGet(idx); ++i) {
        world.step(w, p, ps, fluid, 1.f / 60.f, f3(0, -100.f, 0), f3(0, 1, 0));
        if (VoxelBody* b = entityGet(idx)) minY = fmin(minY, b->py);
    }
    printf("  lowest COM y=%.3f (floor top 1.0, resting 2.0)\n", minY);
    check(minY > 1.9, "the body rests on the single-layer floor (no tunnelling)");
    check(entityGet(idx) == nullptr, "the resting body settles and bakes");
    entitiesClear();
}

// A body dropped onto another one's claimed (stamped) cells must land on
// them, and the stack must settle: those stamps are transient geometry owned
// by the body-vs-body pair pass, not static world to be pushed out of.
static void testBodyOnClaimedBlock() {
    printf("body on another body's claimed block\n");
    World w;
    initFloorWorld(w);
    BoxSel s1; s1.set(1, 1, 1, 2, 2, 2);          // resting on the floor
    for (int z = 1; z <= 2; ++z)
        for (int x = 1; x <= 2; ++x)
            for (int y = 1; y <= 2; ++y) w.setLargeAbs(x, y, z, MAT_GOLD);
    int a = entityPhysicalize(w, s1);
    BoxSel s2; s2.set(1, 6, 1, 2, 7, 2);          // dropped from above
    for (int z = 1; z <= 2; ++z)
        for (int x = 1; x <= 2; ++x)
            for (int y = 6; y <= 7; ++y) w.setLargeAbs(x, y, z, MAT_STONE);
    int up = entityPhysicalize(w, s2);
    Player p; p.pos = f3(-50.f, 1.f, -50.f);
    ParticleSystem ps; FluidSim fluid; phys::PhysicsWorld world;
    world.setFixedStep(120.f);
    double minUp = 1e30;
    for (int i = 0; i < 600 && entityGet(up); ++i) {
        world.step(w, p, ps, fluid, 1.f / 60.f, f3(0, -100.f, 0), f3(0, 1, 0));
        if (VoxelBody* b = entityGet(up)) minUp = fmin(minUp, b->py);
    }
    printf("  upper body lowest COM y=%.3f (lower body top 3.0)\n", minUp);
    check(minUp > 3.9, "the upper body lands on the claimed block");
    check(entityGet(a) == nullptr && entityGet(up) == nullptr,
          "the stack settles and bakes");
    entitiesClear();
}

static void testPlayerStaticContact() {
    printf("player static contact\n");
    World w;
    initFloorWorld(w);
    Player p;
    p.pos = f3(0.5f, 1.0f, 0.5f);   // feet on the floor top
    p.vel = f3(0.f, -5.f, 0.f);
    p.fly = false;
    phys::MomentumLedger ledger;
    phys::setActiveLedger(&ledger);
    playerStep(p, w, 1.f / 120.f);
    phys::setActiveLedger(nullptr);
    printf("  y=%.3f vy=%.3f onGround=%d ledger.y=%.3f\n", p.pos.y, p.vel.y,
           (int)p.onGround, ledger.world[1]);
    check(p.onGround, "the player lands on the static floor");
    check(p.vel.y >= -1e-4f, "the floor removes the falling velocity");
    check(ledger.world[1] < -1e-4,
          "the player/static contact is recorded in the momentum ledger");
}

static void testFluidBudget() {
    printf("fluid budget\n");
    World w;
    initFloorWorld(w);
    int sources = 0;
    for (int x = -4; x <= 4; ++x)
        for (int z = -4; z <= 4; ++z) {
            w.setLargeAbs(x, 2, z, MAT_WATER);
            w.addWaterSourceAbs(x, 2, z);
            ++sources;
        }
    FluidSim fluid;
    fluid.invalidateSources();
    for (int i = 0; i < 30; ++i)
        fluid.tick(w, 1.f / 60.f, f3(0.5f, 2.5f, 0.5f));
    printf("  %d sources, particles=%zu (budget %d), cells=%zu\n", sources,
           fluid.particleCount(), FluidSim::TICK_BUDGET, fluid.cellCount());
    check(fluid.particleCount() > 0, "many sources produce particles");
    check((int)fluid.particleCount() <= FluidSim::TICK_BUDGET,
          "the particle budget is enforced");
    check(fabs(fluid.mass() - (double)fluid.particleCount() /
                               (double)FluidSim::PARTICLES_PER_BLOCK) < 1e-9,
          "mass equals the particle count in block units");
}

static void testWaterVsSand() {
    printf("water vs sand\n");
    World wWater, wSand;
    initFloorWorld(wWater);
    initFloorWorld(wSand);
    wWater.setLargeAbs(0, 1, 0, MAT_WATER);
    wWater.addWaterSourceAbs(0, 1, 0);
    wSand.setLargeAbs(0, 1, 0, MAT_SAND);
    wSand.addWaterSourceAbs(0, 1, 0);
    FluidSim water, sand;
    water.invalidateSources();
    sand.invalidateSources();
    for (int i = 0; i < 400; ++i) {
        water.tick(wWater, 1.f / 60.f, f3(0.5f, 1.5f, 0.5f));
        sand.tick(wSand, 1.f / 60.f, f3(0.5f, 1.5f, 0.5f));
    }
    auto spread = [](const std::vector<FluidParticle>& ps) {
        float r = 0.f, y = 0.f;
        for (const FluidParticle& p : ps) {
            const float dx = (float)p.px - 0.5f, dz = (float)p.pz - 0.5f;
            r = fmaxf(r, sqrtf(dx * dx + dz * dz));
            y = fmaxf(y, (float)p.py);
        }
        return std::pair<float, float>(r, y);
    };
    auto wr = spread(water.particles());
    auto sr = spread(sand.particles());
    printf("  water radius=%.2f top=%.2f | sand radius=%.2f top=%.2f\n",
           wr.first, wr.second, sr.first, sr.second);
    check(water.particleCount() == FluidSim::PARTICLES_PER_BLOCK,
          "a large water block becomes 512 small particles");
    check(sand.particleCount() == FluidSim::PARTICLES_PER_BLOCK,
          "a large sand block becomes 512 small particles");
    check(wr.first > sr.first, "water spreads wider than sand");
    check(wr.second < sr.second, "sand keeps a higher pile than water");
}

static void testEvaporation() {
    printf("evaporation\n");
    World wWater, wSand;
    initFloorWorld(wWater);
    initFloorWorld(wSand);
    wWater.setLargeAbs(0, 3, 0, MAT_WATER);
    wWater.addWaterSourceAbs(0, 3, 0);
    wSand.setLargeAbs(0, 3, 0, MAT_SAND);
    wSand.addWaterSourceAbs(0, 3, 0);
    FluidSim water, sand;
    water.setWaterLifetime(2.f);
    water.setClearWeather(true);
    sand.setClearWeather(true);
    water.invalidateSources();
    sand.invalidateSources();
    for (int i = 0; i < 360; ++i) { // 3 s at 120 Hz
        water.tick(wWater, 1.f / 120.f, f3(0.5f, 3.5f, 0.5f));
        sand.tick(wSand, 1.f / 120.f, f3(0.5f, 3.5f, 0.5f));
    }
    printf("  water particles=%zu mass=%.2f cells=%zu | sand particles=%zu\n",
           water.particleCount(), water.mass(), water.cellCount(),
           sand.particleCount());
    check(water.particleCount() == 0, "clear weather evaporates water in time");
    check(water.cellCount() == 0, "evaporated water clears its small cells");
    check(sand.particleCount() > 0, "sand does not evaporate");
}

static void testFluidParticles() {
    printf("fluid particles\n");
    // A large water block turns into 512 small particles; the player/body
    // reads the voxelized small cells.
    World w;
    initFloorWorld(w);
    FluidSim fluid;
    w.setLargeAbs(0, 1, 0, MAT_WATER);
    w.addWaterSourceAbs(0, 1, 0);
    fluid.invalidateSources();
    for (int i = 0; i < 400; ++i)
        fluid.tick(w, 1.f / 60.f, f3(0.5f, 1.5f, 0.5f));
    printf("  cells=%zu particles=%zu sources=%zu\n", fluid.cellCount(),
           fluid.particleCount(), fluid.sourceCount());
    check(fluid.cellCount() > 0, "the fluid has simulated small cells");
    check(fluid.particleCount() == FluidSim::PARTICLES_PER_BLOCK,
          "one large block became 512 small particles");

    // the converted block is conserved across ticks
    const double mass0 = fluid.mass();
    printf("  mass=%.2f (one block)\n", mass0);
    check(fabs(mass0 - 1.0) < 1e-9, "one large block of water has mass 1");
    for (int i = 0; i < 20; ++i)
        fluid.tick(w, 1.f / 60.f, f3(0.5f, 1.5f, 0.5f));
    check(fluid.mass() == mass0, "the particle fluid conserves mass");
    {
        float maxSpeed = 0.f;
        int asleep = 0, total = 0;
        for (const FluidParticle& p : fluid.particles())
            if (p.mat == MAT_WATER) {
                maxSpeed = fmaxf(maxSpeed, len3(p.vel));
                ++total;
                if (p.asleep) ++asleep;
            }
        printf("  max water speed after settling: %.3f (%d/%d asleep)\n",
               maxSpeed, asleep, total);
        check(maxSpeed < 0.3f,
              "water stops after losing its momentum (no endless sliding)");
        check(asleep > 0,
              "the water layer settles into the sleeping state");
    }
    check(FluidSim::TICK_RATE == 120.f,
          "the fluid particle system runs at 120 Hz");
    {
        const uint64_t t0 = fluid.ticksDone();
        fluid.tick(w, 1.f / 120.f, f3(0.5f, 1.5f, 0.5f));
        check(fluid.ticksDone() == t0 + 1, "one 120 Hz tick advances once");
        fluid.tick(w, 1.f / 60.f, f3(0.5f, 1.5f, 0.5f));
        check(fluid.ticksDone() == t0 + 3, "a 60 Hz frame advances two ticks");
    }

    // ---- momentum: between two ticks the only changes are gravity and the
    // static-world impulse (pair contacts are equal/opposite).
    const float3 p0 = fluid.totalMomentum();
    const float dtTick = 1.f / FluidSim::TICK_RATE;
    double awakeMass = 0.0;
    for (const FluidParticle& p : fluid.particles())
        if (p.mat == MAT_WATER && !p.asleep)
            awakeMass += 1.0 / (double)SUB_CELLS;
    fluid.tick(w, dtTick, f3(0.5f, 1.5f, 0.5f));
    const float3 p1 = fluid.totalMomentum();
    const float3 gravity = f3(0.f, -22.f * (float)awakeMass * dtTick, 0.f);
    const float3 err = p1 - p0 - gravity + fluid.worldImpulse();
    printf("  momentum: dp=(%.3f %.3f %.3f) gravity.y=%.3f world.y=%.3f "
           "err=%.5f mass=%.2f\n", p1.x - p0.x, p1.y - p0.y, p1.z - p0.z,
           gravity.y, fluid.worldImpulse().y, len3(err), fluid.mass());
    check(fluid.mass() == mass0, "no particle is created or lost in the tick");
    check(len3(err) < 1e-2f,
          "fluid momentum is conserved (gravity + static world only)");

    // a light body fully inside the water gets an upward impulse, and the
    // fluid ledger receives the equal/opposite one
    phys::FluidForce ff = phys::fluidForceOnAABB(
        fluid, -2.0, 1.0, -2.0, 8.0, 2.0, 8.0, f3(0, 0, 0), 0.10f,
        1.f / 120.f);
    printf("  fluid force: sub=%.2f up=%.3f reaction.y=%.3f ledger.y=%.3f\n",
           ff.submerged, ff.impulse.y, ff.reaction.y, fluid.momentum().y);
    check(ff.submerged > 0.f, "the body is submerged in the water particles");
    check(ff.impulse.y > 0.f, "a light body receives upward buoyancy");
    check(fabsf(ff.impulse.y + ff.reaction.y) < 1e-6f,
          "the fluid reaction is equal and opposite");
    check(fluid.momentum().y < 0.f, "the fluid momentum ledger records it");
}


// A settled pool is baked: the simulation stops and the fluid waits for the
// world around it to change. A block broken under it wakes it up again: the
// water falls into the hole, and once it comes to rest it bakes once more.
static void testFluidWakesOnWorldChange() {
    printf("fluid wakes up on a world change\n");
    World w;
    w.init();
    w.setWindowChunks(8);
    w.winCX = 0; w.winCY = 0; w.winCZ = 0;
    for (int x = -6; x <= 6; ++x)
        for (int z = -6; z <= 6; ++z) {
            w.setLargeAbs(x, 0, z, MAT_STONE);          // the floor
            for (int y = 1; y <= 10; ++y) w.setLargeAbs(x, y, z, MAT_EMPTY);
        }
    // a pocket walled in on four sides
    for (int x = -3; x <= 3; ++x)
        for (int z = -3; z <= 3; ++z) {
            if (x > -2 && x < 2 && z > -2 && z < 2) continue;
            w.setLargeAbs(x, 1, z, MAT_STONE);
        }
    w.windowDirty = true;
    // the water in the pocket
    w.setLargeAbs(0, 1, 0, MAT_WATER);
    w.addWaterSourceAbs(0, 1, 0);
    FluidSim fluid;
    fluid.invalidateSources();
    for (int i = 0; i < 600; ++i)   // 10 s: the pool comes to rest
        fluid.tick(w, 1.f / 60.f, f3(0.5f, 1.5f, 0.5f));
    printf("  state after settling: %d  particles=%zu\n",
           (int)fluid.state(), fluid.particleCount());
    check(fluid.settled(), "the pool settles and is baked (it stops simulating)");
    float lowest = 1e30f;
    for (const FluidParticle& p : fluid.particles())
        lowest = fminf(lowest, (float)p.py);
    printf("  lowest particle y=%.3f (the floor's top is 1.0)\n", lowest);
    check(lowest > 0.8f, "the water rests on the floor");

    // break the floor under the pool: the water must fall into the hole
    w.setLargeAbs(0, 0, 0, MAT_EMPTY);
    fluid.tick(w, 1.f / 60.f, f3(0.5f, 1.5f, 0.5f));
    printf("  state after the change: %d\n", (int)fluid.state());
    check(!fluid.settled(),
          "the baked pool wakes up when the world below it changes");
    for (int i = 0; i < 300; ++i)
        fluid.tick(w, 1.f / 60.f, f3(0.5f, 1.5f, 0.5f));
    lowest = 1e30f;
    for (const FluidParticle& p : fluid.particles())
        lowest = fminf(lowest, (float)p.py);
    printf("  lowest particle y=%.3f after the collapse\n", lowest);
    check(lowest < 0.5f, "the water falls into the hole");
    for (int i = 0; i < 600; ++i)
        fluid.tick(w, 1.f / 60.f, f3(0.5f, 1.5f, 0.5f));
    printf("  state after settling again: %d\n", (int)fluid.state());
    check(fluid.settled(), "the pool bakes again once it is at rest");
}


// The sand is a cellular automaton: a settled pile is baked as well, and it
// falls again when the block under it is broken.
static void testSandWakesOnWorldChange() {
    printf("sand wakes up on a world change\n");
    World w;
    initFloorWorld(w);              // the floor is one layer at y=0
    w.setLargeAbs(0, 1, 0, MAT_SAND);
    w.addWaterSourceAbs(0, 1, 0);
    FluidSim fluid;
    fluid.invalidateSources();
    for (int i = 0; i < 600; ++i)   // 10 s: the pile comes to rest
        fluid.tick(w, 1.f / 60.f, f3(0.5f, 1.5f, 0.5f));
    printf("  state after settling: %d  particles=%zu\n",
           (int)fluid.state(), fluid.particleCount());
    check(fluid.settled(), "the sand pile settles and is baked");
    float lowest = 1e30f;
    for (const FluidParticle& p : fluid.particles())
        lowest = fminf(lowest, (float)p.py);
    printf("  lowest grain y=%.3f (the floor's top is 1.0)\n", lowest);
    check(lowest > 0.8f, "the sand rests on the floor");
    // break the floor under the pile: the sand has to fall into the hole
    w.setLargeAbs(0, 0, 0, MAT_EMPTY);
    fluid.tick(w, 1.f / 60.f, f3(0.5f, 1.5f, 0.5f));
    printf("  state after the change: %d\n", (int)fluid.state());
    check(!fluid.settled(),
          "the baked sand wakes up when the world below it changes");
    for (int i = 0; i < 300; ++i)
        fluid.tick(w, 1.f / 60.f, f3(0.5f, 1.5f, 0.5f));
    lowest = 1e30f;
    for (const FluidParticle& p : fluid.particles())
        lowest = fminf(lowest, (float)p.py);
    printf("  lowest grain y=%.3f after the collapse\n", lowest);
    check(lowest < 0.5f, "the sand falls into the hole");
}

// A body the player created (the DEFINE tool's HAND, `bodies spawn`) stays
// a physical entity: it is never baked into static terrain, it keeps its
// cells in the mirror and it can be shoved again.
static void testKeepPhysicalBodyIsNotBaked() {
    printf("a player body is never baked\n");
    World w;
    initFloorWorld(w);
    BoxSel sel;
    sel.set(1, 2, 1, 2, 3, 2);
    for (int z = 1; z <= 2; ++z)
        for (int x = 1; x <= 2; ++x)
            for (int y = 2; y <= 3; ++y) w.setLargeAbs(x, y, z, MAT_GOLD);
    int idx = entityPhysicalize(w, sel, true);
    check(idx >= 0, "the body spawns");
    Player p; p.pos = f3(-50.f, 1.f, -50.f);
    ParticleSystem ps; FluidSim fluid; phys::PhysicsWorld world;
    world.setFixedStep(120.f);
    for (int i = 0; i < 600; ++i)   // 10 s: it falls, lands and rests
        world.step(w, p, ps, fluid, 1.f / 60.f, f3(0, -100.f, 0), f3(0, 1, 0));
    VoxelBody* b = entityGet((size_t)idx);
    printf("  body alive=%d asleep=%d keepPhysical=%d\n", b ? 1 : 0,
           b ? (int)b->asleep : -1, b ? (int)b->keepPhysical : -1);
    check(b != nullptr, "the resting body is not baked into the terrain");
    if (!b) { entitiesClear(); return; }
    check(b->keepPhysical, "the body is marked as a permanent physical body");
    check(b->asleep, "the body rests (it is asleep, not dead)");
    // it still occupies its cells in the world mirror
    int stamped = 0;
    for (int64_t key : b->stamped) { (void)key; ++stamped; }
    printf("  stamped cells=%d\n", stamped);
    check(stamped > 0, "the body keeps its cells in the mirror");
    // and it can be shoved again
    entityImpulse(idx, b->px, b->py, b->pz, f3(4.f, 0.f, 0.f));
    check(!entityGet((size_t)idx)->asleep, "the body wakes up when it is shoved");
    entitiesClear();
}

int main() {
    materials_load();
    testContactMomentum();
    testDebrisFloor();
    testFixedStep();
    testWorldLedger();
    testBodySingleLayerFloor();
    testBodyOnClaimedBlock();
    testPlayerStaticContact();
    testFluidParticles();
    testWaterVsSand();
    testEvaporation();
    testFluidBudget();
    testFluidWakesOnWorldChange();
    testSandWakesOnWorldChange();
    testKeepPhysicalBodyIsNotBaked();
    putchar('\n');
    printf(g_fail ? "PARTICLE TEST FAILED (%d)\n" : "PARTICLE TEST PASSED\n",
           g_fail);
    return g_fail ? 1 : 0;
}

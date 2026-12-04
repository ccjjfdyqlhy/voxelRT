#include "physics_world.h"

#include "world.h"
#include "physics.h"
#include "entities.h"
#include "particles.h"
#include "fluid.h"
#include "materials.h"

#include <algorithm>
#include <cmath>

namespace phys {

namespace {

// The fluid holds one particle per 1x1x1 water cell. Its mass unit matches
// the rigid bodies (one large block of average density = 1); water is lighter
// than stone, so a stone body sinks and a light body floats.
// One large block of fluid has mass 1 (the same unit the fluid mass() and
// rigid-body masses use). The old value 0.5 made every solid sink even when
// its own density was in the same range.
constexpr float WATER_DENSITY = 1.0f;
constexpr float WATER_DRAG = 2.4f;

FluidSim* g_activeFluid = nullptr;

} // namespace

void setActiveFluid(FluidSim* fluid) { g_activeFluid = fluid; }
FluidSim* activeFluid() { return g_activeFluid; }

FluidForce fluidForceOnAABB(FluidSim& fluid,
                            double minx, double miny, double minz,
                            double maxx, double maxy, double maxz,
                            float3 vel, float mass, float dt,
                            World* world) {
    FluidForce out;
    if (dt <= 0.f || mass <= 0.f) return out;
    const double vol = (maxx - minx) * (maxy - miny) * (maxz - minz);
    if (vol <= 1e-6) return out;

    // The particle view catches placed water before it has been voxelized or
    // while it is still moving. Natural oceans and lakes exist only as voxel
    // cells, so sample the world as well when the caller has it. Without
    // this a body dropped into the sea found zero particles and fell through
    // the water like a rock in air.
    int count = 0;
    for (const FluidParticle& p : fluid.particles()) {
        if (p.mat != MAT_WATER) continue;
        if (p.px < minx || p.px >= maxx || p.py < miny || p.py >= maxy ||
            p.pz < minz || p.pz >= maxz)
            continue;
        ++count;
    }
    const double totalCells = vol * (double)SUB_CELLS;
    float sub = fminf(1.f, (float)((double)count / totalCells));
    if (world) {
        const int N = 4;
        int wet = 0, total = 0;
        const int64_t obx = world->originBlockX() * (int64_t)SUB_SCALE;
        const int64_t oby = world->originBlockY() * (int64_t)SUB_SCALE;
        const int64_t obz = world->originBlockZ() * (int64_t)SUB_SCALE;
        for (int iz = 0; iz < N; ++iz)
            for (int iy = 0; iy < N; ++iy)
                for (int ix = 0; ix < N; ++ix) {
                    const double x = minx + (ix + .5) * (maxx - minx) / N;
                    const double y = miny + (iy + .5) * (maxy - miny) / N;
                    const double z = minz + (iz + .5) * (maxz - minz) / N;
                    const int64_t sx = (int64_t)floor(x * SUB_SCALE) - obx;
                    const int64_t sy = (int64_t)floor(y * SUB_SCALE) - oby;
                    const int64_t sz = (int64_t)floor(z * SUB_SCALE) - obz;
                    if (world->voxelAtSmall((int)sx, (int)sy, (int)sz) == MAT_WATER)
                        ++wet;
                    ++total;
                }
        if (total > 0)
            sub = fmaxf(sub, (float)wet / (float)total);
    }
    if (sub <= 0.f) return out;

    // Particles and voxel cells are two views of the same water. Use the
    // largest estimate rather than adding them, which would double-count a
    // voxelized puddle.
    const float displaced = (float)vol * sub * WATER_DENSITY;
    // Gravity is applied by the caller; this is only the upward Archimedes
    // part plus water drag. The equal/opposite impulse goes to the fluid
    // ledger, so the interaction conserves momentum.
    out.impulse = f3(0.f, displaced * 22.f * dt, 0.f) -
                  vel * (mass * WATER_DRAG * sub * dt);
    out.reaction = -out.impulse;
    out.submerged = sub;
    fluid.addMomentum(out.reaction);
    return out;
}

namespace {

constexpr float GRAVITY = 55.f;      // debris falls faster than the player
constexpr float TERMINAL = 60.f;
constexpr float RESTITUTION = 0.30f;
constexpr float H_FRICTION = 0.80f;
constexpr float STOP_EPS = 3.0f;
constexpr float REST_TIME = 0.20f;
constexpr float AIR_DRAG = 0.5f;
constexpr float SUB_STEP = 0.06f;

inline bool solidAt(World& w, int sx, int sy, int sz) {
    uint8_t m = w.voxelAtSmall(sx, sy, sz);
    return m != MAT_EMPTY && !matIsLiquid(m);
}

// Push one sphere out of the solid voxels it overlaps. Returns the strongest
// upward contact normal, so the caller can put the particle to rest on a
// floor (or let it keep sliding down a wall).
bool collideSphereWorld(World& w, float3& pos, float3& vel, float radius,
                        float mass, float dt, bool& grounded,
                        MomentumLedger* ledger) {
    const float S = SMALL_SIZE;
    const int x0 = (int)floorf((pos.x - radius) / S) - 1;
    const int x1 = (int)floorf((pos.x + radius) / S) + 1;
    const int y0 = (int)floorf((pos.y - radius) / S) - 1;
    const int y1 = (int)floorf((pos.y + radius) / S) + 1;
    const int z0 = (int)floorf((pos.z - radius) / S) - 1;
    const int z1 = (int)floorf((pos.z + radius) / S) + 1;
    bool hit = false;
    for (int sy = y0; sy <= y1; ++sy)
        for (int sz = z0; sz <= z1; ++sz)
            for (int sx = x0; sx <= x1; ++sx) {
                if (!solidAt(w, sx, sy, sz)) continue;
                const float cx0 = sx * S, cx1 = cx0 + S;
                const float cy0 = sy * S, cy1 = cy0 + S;
                const float cz0 = sz * S, cz1 = cz0 + S;
                const float qx = clampf(pos.x, cx0, cx1);
                const float qy = clampf(pos.y, cy0, cy1);
                const float qz = clampf(pos.z, cz0, cz1);
                float3 d = f3(pos.x - qx, pos.y - qy, pos.z - qz);
                float dist = len3(d);
                if (dist >= radius) continue;
                float3 n;
                float push;
                if (dist > 1e-6f) {
                    n = d / dist;
                    push = radius - dist;
                } else {
                    // centre inside the cell: leave through the nearest face
                    const float px = fminf(pos.x - cx0, cx1 - pos.x);
                    const float py = fminf(pos.y - cy0, cy1 - pos.y);
                    const float pz = fminf(pos.z - cz0, cz1 - pos.z);
                    if (px <= py && px <= pz) {
                        n = f3(pos.x < (cx0 + cx1) * 0.5f ? -1.f : 1.f, 0, 0);
                        push = px + radius;
                    } else if (py <= pz) {
                        n = f3(0, pos.y < (cy0 + cy1) * 0.5f ? -1.f : 1.f, 0);
                        push = py + radius;
                    } else {
                        n = f3(0, 0, pos.z < (cz0 + cz1) * 0.5f ? -1.f : 1.f);
                        push = pz + radius;
                    }
                }
                pos += n * push;
                // The contact goes through the shared impulse solver: the
                // particle gets an impulse, the static world gets the
                // equal/opposite one in the ledger.
                const float vn = dot3(vel, n); // into the surface?
                if (vn < 0.f) {
                    BodyState A;
                    A.px = pos.x; A.py = pos.y; A.pz = pos.z;
                    A.vel = vel;
                    A.invMass = 1.f / fmaxf(mass, 1e-6f);
                    A.invInertia = f3(0, 0, 0);
                    A.active = true;
                    Contact c;
                    c.a = &A;
                    c.b = nullptr;             // static voxel world
                    c.px = qx; c.py = qy; c.pz = qz;
                    c.n = -n;                  // particle -> world
                    c.restitution = (-vn > STOP_EPS) ? RESTITUTION : 0.f;
                    c.friction = 1.f - H_FRICTION;
                    MomentumLedger* led = activeLedger();
                    if (!led) led = ledger;
                    solveContact(c, led);
                    vel = A.vel;
                }
                if (n.y > 0.5f) {
                    grounded = true;
                    if (fabsf(vel.y) < STOP_EPS) vel.y = 0.f;
                }
                hit = true;
            }
    (void)dt;
    return hit;
}

} // namespace

void stepDebris(World& w, Particle* particles, int count, float dt) {
    if (!particles || count <= 0 || dt <= 0.f) return;
    MomentumLedger ledger;

    // ---- integrate + collide against the voxel world
    for (int i = 0; i < count; ++i) {
        Particle& p = particles[i];
        if (!p.active) continue;
        if (p.rest > 0.f) {
            p.rest -= dt;
            if (p.rest <= 0.f) p.active = false;
            continue;
        }
        p.life -= dt;
        if (p.life <= 0.f) { p.active = false; continue; }

        // rain streaks are a screen-facing overlay, not physical debris
        if (p.rainStreak) {
            p.vel.y -= GRAVITY * 0.25f * dt;
            p.pos += p.vel * dt;
            continue;
        }

        const float radius = fmaxf(0.02f, p.size * 0.5f);
        const float mass = fmaxf(1e-4f, p.size * p.size * p.size);
        const float dist = len3(p.vel) * dt;
        int steps = 1 + (int)(dist / fmaxf(SUB_STEP, radius * 0.5f));
        if (steps > 48) steps = 48;
        const float h = dt / steps;
        bool grounded = false;
        for (int s = 0; s < steps; ++s) {
            // Snow is not a broken block: a gentle gravity and a low
            // terminal speed keep flakes drifting. The old common 55 m/s^2
            // accelerated them past the rain streaks.
            const float gravity = p.snow ? 2.4f : GRAVITY;
            const float terminal = p.snow ? 2.5f : TERMINAL;
            p.vel.y -= gravity * h;
            if (p.vel.y < -terminal) p.vel.y = -terminal;
            p.pos += p.vel * h;
            const float airDrag = p.snow ? 2.8f : AIR_DRAG;
            p.vel.x *= 1.f - airDrag * h;
            p.vel.z *= 1.f - airDrag * h;
            collideSphereWorld(w, p.pos, p.vel, radius, mass, h, grounded,
                               &ledger);
        }
        if (grounded && len3(p.vel) < STOP_EPS) {
            p.rest = REST_TIME;
            p.vel = f3(0, 0, 0);
        }

        // ---- water: buoyancy + drag through the fluid particle view
        if (FluidSim* fl = activeFluid()) {
            const double ox = w.originX(), oy = w.originY(), oz = w.originZ();
            FluidForce ff = fluidForceOnAABB(
                *fl, ox + p.pos.x - radius, oy + p.pos.y - radius,
                oz + p.pos.z - radius, ox + p.pos.x + radius,
                oy + p.pos.y + radius, oz + p.pos.z + radius,
                p.vel, mass, dt, &w);
            if (ff.submerged > 0.f) {
                p.vel += ff.impulse * (1.f / mass);
                if (dot3(p.vel, p.vel) > TERMINAL * TERMINAL)
                    p.vel = norm3(p.vel) * TERMINAL;
            }
        }
    }

    // ---- particle <-> particle: equal and opposite impulses. The pool is
    // small (512) so the direct pair loop is cheaper than a grid.
    for (int i = 0; i < count; ++i) {
        Particle& a = particles[i];
        if (!a.active || a.rainStreak) continue;
        const float ra = fmaxf(0.02f, a.size * 0.5f);
        const float ma = fmaxf(1e-4f, a.size * a.size * a.size);
        for (int j = i + 1; j < count; ++j) {
            Particle& b = particles[j];
            if (!b.active || b.rainStreak) continue;
            const float rb = fmaxf(0.02f, b.size * 0.5f);
            float3 d = b.pos - a.pos;
            float dist = len3(d);
            const float rsum = ra + rb;
            if (dist >= rsum || dist < 1e-9f) continue;
            float3 n = d / dist;
            const float mb = fmaxf(1e-4f, b.size * b.size * b.size);
            const float invA = 1.f / ma, invB = 1.f / mb;
            // split the penetration by inverse mass
            const float pen = rsum - dist;
            const float shareA = pen * invA / (invA + invB);
            const float shareB = pen * invB / (invA + invB);
            a.pos -= n * shareA;
            b.pos += n * shareB;
            // impulse: A receives -n, B receives +n
            const float vn = dot3(b.vel - a.vel, n);
            if (vn < 0.f) {
                const float e = 0.2f;
                const float jn = -(1.f + e) * vn / (invA + invB);
                a.vel -= n * (jn * invA);
                b.vel += n * (jn * invB);
                // an impact wakes a settled particle again
                a.rest = 0.f;
                b.rest = 0.f;
            }
        }
    }
}

void PhysicsWorld::clear() {
    m_accum = 0.f;
    m_steps = 0;
    m_ledger.clear();
}

void PhysicsWorld::setFixedStep(float hz) {
    if (hz < 1.f) hz = 1.f;
    m_step = 1.f / hz;
}

bool PhysicsWorld::stepOnce(World& w, Player& p, ParticleSystem& debris,
                            FluidSim& fluid, float dt, float3 eye, float3 fwd) {
    if (dt <= 0.f) return false;

    // One order for all systems. No system gets an independent clock: the
    // fixed-step accumulator below is the only source of dt.
    setActiveFluid(&fluid);
    playerStep(p, w, dt);
    debris.update(w, dt);
    const bool fluidChanged = fluid.tick(w, dt, p.pos) > 0;
    entitiesTick(w, p, dt, eye, fwd);
    setActiveFluid(nullptr);
    ++m_steps;
    return fluidChanged;
}

bool PhysicsWorld::step(World& w, Player& p, ParticleSystem& debris,
                        FluidSim& fluid, float frameDt, float3 eye, float3 fwd) {
    if (frameDt <= 0.f) return false;
    // Never spiral: the game already clamps frameDt, this is the last guard.
    if (frameDt > 0.25f) frameDt = 0.25f;
    m_ledger.clear();
    setActiveLedger(&m_ledger);
    m_accum += frameDt;
    bool changed = false;
    int n = 0;
    while (m_accum >= m_step && n < MAX_SUBSTEPS) {
        changed |= stepOnce(w, p, debris, fluid, m_step, eye, fwd);
        m_accum -= m_step;
        ++n;
    }
    setActiveLedger(nullptr);
    if (n == MAX_SUBSTEPS) m_accum = fminf(m_accum, m_step); // drop the debt
    return changed;
}

} // namespace phys

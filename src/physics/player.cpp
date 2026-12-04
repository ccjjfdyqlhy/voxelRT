#include "physics.h"
#include "solver.h"
#include "materials.h"
#include "entities.h"
#include <cmath>
#include <cstdlib>

namespace {

constexpr float GRAVITY = 22.0f;

// max auto step-up height. 0.375 walks small-block stairs (0.125 rises) and
// gentle 0.25 ledges, but NOT half-block (0.5) steps: the surface-refined
// terrain quantizes every slope into 0.5 risers, and a step-up that could
// clear those turned each vertical wall of refined blocks into a staircase
// the player climbed at walking speed (the "runs into a building, ends up on
// its roof" bug). Half-block steps and steeper need a jump.
constexpr float STEP_H = 0.375f;

// perpendicular scan inset: ignores floating-point sliver overlaps so a
// wall the player is merely pressed against is never treated as a floor
// (this was the "run forward -> teleported on top of buildings" bug)
constexpr float INSET = 1e-3f;

// ------------------------------------------------------------------ water
// How much of the body is under water when the player floats at rest. A
// human floats with the head and the shoulders out, so 0.86 leaves the top
// of the head and a bit of the chest in the air.
constexpr float FLOAT_FRACTION = 0.86f;

// Swimming is slower than walking and takes a moment to spin up.
constexpr float SWIM_SPEED   = 3.4f;   // top swimming speed (walking is 5)
constexpr float SWIM_ACCEL   = 5.0f;   // how fast the velocity reaches it
constexpr float SWIM_RISE    = 16.f;   // upward acceleration while swimming

// Drag in water (per second). Applied to the submerged fraction, so a
// barely-wet player barely feels it.
constexpr float WATER_DRAG_Y  = 3.2f;
constexpr float WATER_DRAG_XZ = 2.4f;

// A body counts as wet above this fraction; below it the player is just
// standing in a puddle.
constexpr float WET_EPS = 0.02f;

inline bool solidAt(World& w, int sx, int sy, int sz) {
    uint8_t m = w.voxelAtSmall(sx, sy, sz);
    return m != MAT_EMPTY && !matIsLiquid(m); // liquids are passable
}

// Is this window-local point inside water? Water is a voxel material, so the
// query is exact and the surface is exactly where the water blocks end.
//
// The physics deliberately does NOT use the wave field here. The renderer
// keeps the water surface on the voxel face (it only tilts the normal, see
// water.h), so a physics surface that followed the swell would bob the
// player up and down against a flat water line. Reading the voxels keeps the
// two in step; the surface only starts to undulate for real when the fluid
// simulation moves the water blocks themselves.
bool pointInWater(World& w, float x, float y, float z) {
    int sx = (int)floorf(x * (float)SUB_SCALE);
    int sy = (int)floorf(y * (float)SUB_SCALE);
    int sz = (int)floorf(z * (float)SUB_SCALE);
    return w.voxelAtSmall(sx, sy, sz) == MAT_WATER;
}

// How much of the player is under water, and is the eye below the surface.
// Sampled on a small grid over the body box.
float submergedFraction(World& w, const Player& p, bool& headUnder) {
    const int NX = 2, NY = 8, NZ = 2;
    int wet = 0, total = 0;
    for (int i = 0; i < NX; ++i) {
        float fx = (NX > 1) ? (float)i / (float)(NX - 1) : 0.5f;
        float x = p.pos.x + (fx - 0.5f) * (2.f * Player::HALF_W);
        for (int k = 0; k < NZ; ++k) {
            float fz = (NZ > 1) ? (float)k / (float)(NZ - 1) : 0.5f;
            float z = p.pos.z + (fz - 0.5f) * (2.f * Player::HALF_W);
            for (int j = 0; j < NY; ++j) {
                float y = p.pos.y + ((float)j + 0.5f) / (float)NY * Player::HEIGHT;
                if (pointInWater(w, x, y, z)) ++wet;
                ++total;
            }
        }
    }
    headUnder = pointInWater(w, p.pos.x, p.pos.y + Player::EYE, p.pos.z);
    return total ? (float)wet / (float)total : 0.f;
}

// ---- momentum exchange with rigid bodies ----------------------------------
// moveAxis records the solid cells that belong to a body (approach speed
// and contact point); playerStep resolves them into impulses afterwards.
struct BodyContact {
    VoxelBody* body;
    int axis;
    float approach;  // player speed along the push direction at impact
    float3 point;    // window-local contact point (block coords)
};
constexpr int MAX_PCONTACTS = 8;
static BodyContact g_pcontacts[MAX_PCONTACTS];
static int g_npcontacts = 0;

static void recordBodyContact(VoxelBody* b, int axis, float approach,
                              float3 point) {
    if (!b || g_npcontacts >= MAX_PCONTACTS) return;
    for (int i = 0; i < g_npcontacts; ++i)
        if (g_pcontacts[i].body == b && g_pcontacts[i].axis == axis) {
            // keep the strongest approach for this body/axis
            if (fabsf(approach) > fabsf(g_pcontacts[i].approach))
                g_pcontacts[i].approach = approach;
            return;
        }
    g_pcontacts[g_npcontacts++] = { b, axis, approach, point };
}

// Move the player along one axis and resolve collisions at small-block
// resolution. Scan ranges perpendicular to the motion are inset by INSET.
void moveAxis(Player& p, World& w, int axis, float d, bool recordContacts = true) {
    if (axis == 0) p.pos.x += d;
    if (axis == 1) p.pos.y += d;
    if (axis == 2) p.pos.z += d;

    const float S = SMALL_SIZE;
    float minx = p.pos.x - Player::HALF_W, maxx = p.pos.x + Player::HALF_W;
    float miny = p.pos.y,                  maxy = p.pos.y + Player::HEIGHT;
    float minz = p.pos.z - Player::HALF_W, maxz = p.pos.z + Player::HALF_W;

    int x0, x1, y0, y1, z0, z1;
    if (axis == 0) {
        x0 = (int)floorf(minx / S);        x1 = (int)floorf((maxx - 1e-6f) / S);
        y0 = (int)floorf((miny + INSET) / S); y1 = (int)floorf((maxy - INSET) / S);
        z0 = (int)floorf((minz + INSET) / S); z1 = (int)floorf((maxz - INSET) / S);
    } else if (axis == 1) {
        x0 = (int)floorf((minx + INSET) / S); x1 = (int)floorf((maxx - INSET) / S);
        y0 = (int)floorf(miny / S);        y1 = (int)floorf((maxy - 1e-6f) / S);
        z0 = (int)floorf((minz + INSET) / S); z1 = (int)floorf((maxz - INSET) / S);
    } else {
        x0 = (int)floorf((minx + INSET) / S); x1 = (int)floorf((maxx - INSET) / S);
        y0 = (int)floorf((miny + INSET) / S); y1 = (int)floorf((maxy - INSET) / S);
        z0 = (int)floorf(minz / S);        z1 = (int)floorf((maxz - 1e-6f) / S);
    }

    const float vApp = axis == 0 ? p.vel.x : axis == 1 ? p.vel.y : p.vel.z;
    for (int sy = y0; sy <= y1; ++sy)
        for (int sz = z0; sz <= z1; ++sz)
            for (int sx = x0; sx <= x1; ++sx) {
                if (!solidAt(w, sx, sy, sz)) continue;
                // does this solid cell belong to a live rigid body? Then the
                // player and the body exchange momentum (see playerStep).
                VoxelBody* body = nullptr;
                if (entityCount() > 0) {
                    int64_t ax = w.originBlockX() * SUB_SCALE + sx;
                    int64_t ay = w.originBlockY() * SUB_SCALE + sy;
                    int64_t az = w.originBlockZ() * SUB_SCALE + sz;
                    body = entityAtCellBody(ax, ay, az);
                    if (body && recordContacts)
                        recordBodyContact(body, axis, vApp,
                                          f3((sx + 0.5f) * S, (sy + 0.5f) * S,
                                             (sz + 0.5f) * S));
                }
                float cminx = sx * S, cmaxx = cminx + S;
                float cminy = sy * S, cmaxy = cminy + S;
                float cminz = sz * S, cmaxz = cminz + S;
                if (!body) {
                    // Static world contact through the shared impulse solver.
                    // The player is kinematic, so the solver's job here is to
                    // remove the closing velocity and hand the equal/opposite
                    // momentum to the static-world ledger.
                    phys::BodyState P;
                    double ox = w.originX(), oy = w.originY(), oz = w.originZ();
                    P.px = ox + p.pos.x; P.py = oy + p.pos.y; P.pz = oz + p.pos.z;
                    P.vel = p.vel; P.q = float4{0, 0, 0, 1};
                    P.invMass = 1.f / Player::MASS; P.invInertia = f3(0, 0, 0);
                    P.active = true;
                    phys::Contact c;
                    c.a = &P; c.b = nullptr;
                    c.n = axis == 0 ? f3(d > 0 ? 1.f : -1.f, 0, 0)
                        : axis == 1 ? f3(0, d > 0 ? 1.f : -1.f, 0)
                                    : f3(0, 0, d > 0 ? 1.f : -1.f);
                    if (axis == 0) {
                        c.px = ox + (d > 0 ? cminx : cmaxx);
                        c.py = oy + p.pos.y + Player::HEIGHT * 0.5f;
                        c.pz = oz + p.pos.z;
                    } else if (axis == 1) {
                        c.px = ox + p.pos.x;
                        c.py = oy + (d > 0 ? cminy : cmaxy);
                        c.pz = oz + p.pos.z;
                    } else {
                        c.px = ox + p.pos.x;
                        c.py = oy + p.pos.y + Player::HEIGHT * 0.5f;
                        c.pz = oz + (d > 0 ? cminz : cmaxz);
                    }
                    c.restitution = 0.f;
                    c.friction = 0.f;
                    phys::solveContact(c, recordContacts ? phys::activeLedger()
                                                        : nullptr);
                    p.vel = P.vel;
                }
                if (axis == 0) {
                    if (d > 0) p.pos.x -= (maxx - cminx);
                    else       p.pos.x += (cmaxx - minx);
                    p.vel.x = 0.f;
                    minx = p.pos.x - Player::HALF_W; maxx = p.pos.x + Player::HALF_W;
                } else if (axis == 1) {
                    if (d > 0) { p.pos.y -= (maxy - cminy); }
                    else       { p.pos.y += (cmaxy - miny); p.onGround = true; }
                    p.vel.y = 0.f;
                    miny = p.pos.y; maxy = p.pos.y + Player::HEIGHT;
                } else {
                    if (d > 0) p.pos.z -= (maxz - cminz);
                    else       p.pos.z += (cmaxz - minz);
                    p.vel.z = 0.f;
                    minz = p.pos.z - Player::HALF_W; maxz = p.pos.z + Player::HALF_W;
                }
            }
}

void spherePushout(Player& p, World& w) {
    float minx = p.pos.x - Player::HALF_W, maxx = p.pos.x + Player::HALF_W;
    float miny = p.pos.y,                  maxy = p.pos.y + Player::HEIGHT;
    float minz = p.pos.z - Player::HALF_W, maxz = p.pos.z + Player::HALF_W;
    double ox = w.originX(), oy = w.originY(), oz = w.originZ();
    for (const SphereD& s : w.spheres) {
        float3 c = f3((float)(s.x - ox), (float)(s.y - oy), (float)(s.z - oz));
        if (c.x < minx - s.r - 1 || c.x > maxx + s.r + 1 ||
            c.y < miny - s.r - 1 || c.y > maxy + s.r + 1 ||
            c.z < minz - s.r - 1 || c.z > maxz + s.r + 1) continue;
        float3 q = f3(clampf(c.x, minx, maxx), clampf(c.y, miny, maxy),
                      clampf(c.z, minz, maxz));
        float3 dv = q - c;
        float  dist = len3(dv);
        if (dist >= s.r || dist < 1e-6f) continue;
        float3 n = dv / dist;
        float  push = s.r - dist;
        p.pos.x += n.x * push;
        p.pos.y += n.y * push;
        p.pos.z += n.z * push;
        minx += n.x * push; maxx += n.x * push;
        miny += n.y * push; maxy += n.y * push;
        minz += n.z * push; maxz += n.z * push;
        if (n.y > 0.5f) p.onGround = true;
    }
}

// friction of the material right under the feet (full control in the air)
float groundFriction(World& w, const Player& p) {
    int sx = (int)floorf(p.pos.x * (float)SUB_SCALE);
    int sz = (int)floorf(p.pos.z * (float)SUB_SCALE);
    int sy = (int)floorf((p.pos.y - 0.06f) * (float)SUB_SCALE);
    uint8_t m = w.voxelAtSmall(sx, sy, sz);
    if (m == MAT_EMPTY || matIsLiquid(m)) return 1.f;
    return matFriction(m);
}

} // namespace

void playerStep(Player& p, World& w, float dt) {
    g_npcontacts = 0;
    // ---- how wet is the player?
    // Sampled from the voxel field, so this is the same water the renderer
    // draws. It drives the buoyancy, the drag and the camera's underwater
    // filter.
    bool headUnder = false;
    float sub = submergedFraction(w, p, headUnder);
    p.submerged = sub;
    p.headUnder = headUnder;
    p.inWater = sub > WET_EPS;

    if (!p.fly) {
        // ---- vertical: gravity, buoyancy and water drag
        if (p.inWater) {
            // Archimedes: the displaced volume pushes up in proportion to the
            // submerged fraction. At FLOAT_FRACTION the buoyancy cancels
            // gravity, so the player floats at the surface; deeper than that
            // and the net force is upward, shallower and it sinks.
            float buoy = GRAVITY * (sub / FLOAT_FRACTION);
            p.vel.y += (buoy - GRAVITY) * dt;
            p.vel.y -= p.vel.y * WATER_DRAG_Y * sub * dt;
            p.vel.y += p.waterInput * SWIM_RISE * sub * dt;
        } else {
            p.vel.y -= GRAVITY * dt;
        }
        if (p.vel.y < -50.f) p.vel.y = -50.f;
    }
    bool wasGrounded = p.onGround;
    p.onGround = false;

    // ---- horizontal control
    // On dry land the movement snaps straight to the wish velocity, which is
    // what the game has always done. In water the velocity is built up
    // instead and bled off by the drag, so swimming has weight.
    if (!p.fly) {
        // swimming caps the speed: the game hands over the walking speed and
        // the physics decides what the water allows
        float sp = p.inWater ? fminf(p.wishSpeed, SWIM_SPEED) : p.wishSpeed;
        float3 want = sp > 0.f ? norm3(p.wishDir) * sp : f3(0,0,0);
        if (p.inWater) {
            float k = 1.f - expf(-SWIM_ACCEL * dt);
            p.vel.x += (want.x - p.vel.x) * k;
            p.vel.z += (want.z - p.vel.z) * k;
            p.vel.x -= p.vel.x * WATER_DRAG_XZ * sub * dt;
            p.vel.z -= p.vel.z * WATER_DRAG_XZ * sub * dt;
        } else if (wasGrounded) {
            // the ground material sets the grip: on ice (or anything with
            // friction < 0.5) the wish velocity blends in over time and the
            // player keeps sliding after letting go; normal ground snaps
            float gf = groundFriction(w, p);
            if (gf < 0.5f) {
                float k = 1.f - expf(-(1.5f + 9.f * gf) * dt);
                p.vel.x += (want.x - p.vel.x) * k;
                p.vel.z += (want.z - p.vel.z) * k;
            } else {
                // Blend instead of hard-overwriting. A body impulse can
                // arrive between two physics ticks; the old assignment erased
                // that recoil 8 ms later. A high ground-control rate still
                // feels instant on normal terrain.
                const float k = 1.f - expf(-24.f * dt);
                p.vel.x += (want.x - p.vel.x) * k;
                p.vel.z += (want.z - p.vel.z) * k;
            }
        } else {
            // Air control preserves an incoming collision response too.
            const float k = 1.f - expf(-10.f * dt);
            p.vel.x += (want.x - p.vel.x) * k;
            p.vel.z += (want.z - p.vel.z) * k;
        }
    }

    const float3 start = p.pos;
    const float preVelX = p.vel.x, preVelZ = p.vel.z;
    const float dx = p.vel.x * dt, dz = p.vel.z * dt, dy = p.vel.y * dt;
    const float halfCell = SMALL_SIZE * 0.5f;

    // ---------------- horizontal movement (substepped)
    int stepsH = (int)fmaxf(1.f, ceilf(fmaxf(fabsf(dx), fabsf(dz)) / halfCell));
    for (int i = 0; i < stepsH; ++i) {
        moveAxis(p, w, 0, dx / stepsH);
        moveAxis(p, w, 2, dz / stepsH);
    }

    // ---------------- auto step-up (grounded only)
    // If the horizontal move was blocked, retry from a lifted position and
    // settle back down. Only accepted when it gains real ground AND lands on
    // something - so full-height walls still block, stairs don't.
    float gained  = hypotf(p.pos.x - start.x, p.pos.z - start.z);
    float intent  = hypotf(dx, dz);
    if (wasGrounded && intent > 1e-5f && gained < intent * 0.9f) {
        Player q = p;
        q.pos = start;
        q.onGround = false;
        q.vel.x = preVelX; q.vel.z = preVelZ;
        // This is a speculative probe: it must not stamp body contacts into
        // the real global queue or charge the momentum ledger for a move
        // that is about to be rejected.
        moveAxis(q, w, 1, STEP_H, false);          // lift (capped by ceilings)
        float lifted = q.pos.y - start.y;
        for (int i = 0; i < stepsH; ++i) {
            moveAxis(q, w, 0, dx / stepsH, false);
            moveAxis(q, w, 2, dz / stepsH, false);
        }
        float gained2 = hypotf(q.pos.x - start.x, q.pos.z - start.z);
        moveAxis(q, w, 1, -(lifted + 0.0625f), false); // settle onto the step
        if (gained2 > gained + 1e-4f && q.onGround) {
            p.pos = q.pos;
            // Keep the horizontal momentum that brought the player to the
            // step. q had its velocity zeroed by the rejected collision
            // sweep, which made every 0.125 stair stop an ice slide dead.
            p.vel.x = preVelX;
            p.vel.z = preVelZ;
            p.onGround = true;
        }
    }

    // ---------------- vertical movement (substepped)
    int stepsV = (int)fmaxf(1.f, ceilf(fabsf(dy) / halfCell));
    for (int i = 0; i < stepsV; ++i)
        moveAxis(p, w, 1, dy / stepsV);

    // ---------------- momentum exchange with rigid bodies
    // The player is a particle body of mass Player::MASS. The contact is
    // resolved by the same impulse solver as body/body and debris contacts:
    // the impulse given to the body is taken from the player, and the
    // contact point (not the COM) carries the torque.
    for (int i = 0; i < g_npcontacts; ++i) {
        BodyContact& bc = g_pcontacts[i];
        float3 n = bc.axis == 0 ? f3(bc.approach > 0 ? 1.f : -1.f, 0, 0)
                  : bc.axis == 1 ? f3(0, bc.approach > 0 ? 1.f : -1.f, 0)
                                 : f3(0, 0, bc.approach > 0 ? 1.f : -1.f);
        double ox = w.originX(), oy = w.originY(), oz = w.originZ();
        phys::BodyState P;
        // P (the player) and B (the body) must share the absolute frame: the
        // solver computes rA/rB as contact - centre. An absolute contact
        // with a window-local player centre gave a torque arm of thousands
        // of blocks and the impulse vanished.
        P.px = ox + p.pos.x;
        P.py = oy + p.pos.y + Player::HEIGHT * 0.5;
        P.pz = oz + p.pos.z;
        P.vel = p.vel;
        // moveAxis already stopped the player on the collision axis; the
        // contact solver must see the approach velocity, or there is nothing
        // to exchange and the body never moves.
        if (bc.axis == 0) P.vel.x = bc.approach;
        else if (bc.axis == 1) P.vel.y = bc.approach;
        else P.vel.z = bc.approach;
        P.q = float4{0, 0, 0, 1};
        P.invMass = 1.f / Player::MASS; P.invInertia = f3(0, 0, 0);
        P.active = true;
        phys::BodyState B;
        B.px = bc.body->px; B.py = bc.body->py; B.pz = bc.body->pz;
        B.vel = bc.body->vel; B.angvel = bc.body->angvel; B.q = bc.body->q;
        B.invMass = bc.body->invMass; B.invInertia = bc.body->invInertia;
        B.mat = bc.body->surfaceMat; B.active = !bc.body->dead;
        phys::Contact c;
        c.a = &P; c.b = &B;
        c.px = ox + bc.point.x; c.py = oy + bc.point.y; c.pz = oz + bc.point.z;
        c.n = n; c.restitution = 0.f;
        c.friction = 0.5f * (0.5f + matFriction(bc.body->surfaceMat));
        const float jn = phys::solveContact(c, phys::activeLedger());
        if (jn > 0.f) {
            p.vel = P.vel;
            bc.body->vel = B.vel;
            bc.body->angvel = B.angvel;
            if (bc.body->asleep) {
                bc.body->asleep = false;
                bc.body->sleepTimer = 0.f;
                bc.body->warmup = fmaxf(bc.body->warmup, 0.15f);
            }
        }
    }
    g_npcontacts = 0;

    spherePushout(p, w);

    // safety: fell into the void below the generated world -> respawn on top
    // of the terrain in the current column (scan down from above the clouds)
    double absY = w.originY() + (double)p.pos.y;
    if (absY < (double)GEN_MIN_Y - 16.0) {
        int64_t asx = w.originBlockX() * SUB_SCALE + (int64_t)floorf(p.pos.x * SUB_SCALE);
        int64_t asz = w.originBlockZ() * SUB_SCALE + (int64_t)floorf(p.pos.z * SUB_SCALE);
        double oy = w.originY();
        bool placed = false;
        for (int64_t ay = 72LL * SUB_SCALE; ay >= (int64_t)GEN_MIN_Y * SUB_SCALE; --ay) {
            int lsy = (int)(ay - w.originBlockY() * SUB_SCALE);
            if (w.voxelAtSmall((int)(asx - w.originBlockX() * SUB_SCALE), lsy,
                               (int)(asz - w.originBlockZ() * SUB_SCALE)) != MAT_EMPTY) {
                p.pos.y = (float)((double)(ay + 1) * (double)SMALL_SIZE - oy);
                placed = true;
                break;
            }
        }
        if (!placed) p.pos.y = (float)(2.0 - oy); // empty column: at the horizon
        p.vel = f3(0, 0, 0);
    }
}

bool blockOverlapsPlayer(const Player& p, float minx, float miny, float minz,
                         float maxx, float maxy, float maxz) {
    float pminx = p.pos.x - Player::HALF_W, pmaxx = p.pos.x + Player::HALF_W;
    float pminy = p.pos.y,                  pmaxy = p.pos.y + Player::HEIGHT;
    float pminz = p.pos.z - Player::HALF_W, pmaxz = p.pos.z + Player::HALF_W;
    return minx < pmaxx && maxx > pminx && miny < pmaxy && maxy > pminy &&
           minz < pmaxz && maxz > pminz;
}

#include "physics.h"
#include <cmath>

namespace {

constexpr float GRAVITY = 22.0f;

// max auto step-up height: 0.5625 climbs small-block stairs (0.125 rises)
// and half-block steps, but NOT full 1.0 large blocks (those need jumping)
constexpr float STEP_H = 0.5625f;

// perpendicular scan inset: ignores floating-point sliver overlaps so a
// wall the player is merely pressed against is never treated as a floor
// (this was the "run forward -> teleported on top of buildings" bug)
constexpr float INSET = 1e-3f;

inline bool solidAt(World& w, int sx, int sy, int sz) {
    uint8_t m = w.voxelAtSmall(sx, sy, sz);
    return m != MAT_EMPTY && m != MAT_WATER; // water is passable (no swim yet)
}

// Move the player along one axis and resolve collisions at small-block
// resolution. Scan ranges perpendicular to the motion are inset by INSET.
void moveAxis(Player& p, World& w, int axis, float d) {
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

    for (int sy = y0; sy <= y1; ++sy)
        for (int sz = z0; sz <= z1; ++sz)
            for (int sx = x0; sx <= x1; ++sx) {
                if (!solidAt(w, sx, sy, sz)) continue;
                float cminx = sx * S, cmaxx = cminx + S;
                float cminy = sy * S, cmaxy = cminy + S;
                float cminz = sz * S, cmaxz = cminz + S;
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
    double ox = w.originX(), oz = w.originZ();
    for (const SphereD& s : w.spheres) {
        float3 c = f3((float)(s.x - ox), (float)s.y, (float)(s.z - oz));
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

} // namespace

void playerStep(Player& p, World& w, float dt) {
    if (!p.fly) {
        p.vel.y -= GRAVITY * dt;
        if (p.vel.y < -50.f) p.vel.y = -50.f;
    }
    bool wasGrounded = p.onGround;
    p.onGround = false;

    const float3 start = p.pos;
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
        moveAxis(q, w, 1, STEP_H);                 // lift (capped by ceilings)
        float lifted = q.pos.y - start.y;
        for (int i = 0; i < stepsH; ++i) {
            moveAxis(q, w, 0, dx / stepsH);
            moveAxis(q, w, 2, dz / stepsH);
        }
        float gained2 = hypotf(q.pos.x - start.x, q.pos.z - start.z);
        moveAxis(q, w, 1, -(lifted + 0.0625f));    // settle onto the step
        if (gained2 > gained + 1e-4f && q.onGround) {
            p.pos = q.pos;
            p.vel.x = q.vel.x;
            p.vel.z = q.vel.z;
            p.onGround = true;
        }
    }

    // ---------------- vertical movement (substepped)
    int stepsV = (int)fmaxf(1.f, ceilf(fabsf(dy) / halfCell));
    for (int i = 0; i < stepsV; ++i)
        moveAxis(p, w, 1, dy / stepsV);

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

#include "entities.h"
#include "solver.h"
#include "physics/physics_world.h"
#include "savegame.h"
#include "materials.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

constexpr float GRAVITY = 22.0f;     // matches the player's gravity
constexpr float RESTITUTION = 0.12f; // voxel bodies barely bounce
constexpr float FRICTION = 0.55f;
constexpr float ANG_DAMP = 0.9f;     // per-second angular drag
constexpr float SLEEP_VEL = 0.09f;
constexpr float SLEEP_ANG = 0.14f;
constexpr float SLEEP_TIME = 1.4f;
constexpr float GRAB_K = 16.f;       // grab spring
constexpr float GRAB_C = 7.f;        // grab damping
constexpr float SHOVE_J = 9.f;       // click impulse as a velocity change

// ---- tiny quaternion / 3x3 helpers ----------------------------------------
struct M3 { float m[3][3]; };
inline M3 quatMat(float4 q) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    return { { { 1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y) },
               { 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x) },
               { 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y) } } };
}
inline float3 mul(const M3& m, float3 v) {
    return f3(m.m[0][0] * v.x + m.m[0][1] * v.y + m.m[0][2] * v.z,
              m.m[1][0] * v.x + m.m[1][1] * v.y + m.m[1][2] * v.z,
              m.m[2][0] * v.x + m.m[2][1] * v.y + m.m[2][2] * v.z);
}
inline float3 mulT(const M3& m, float3 v) { // transpose multiply
    return f3(m.m[0][0] * v.x + m.m[1][0] * v.y + m.m[2][0] * v.z,
              m.m[0][1] * v.x + m.m[1][1] * v.y + m.m[2][1] * v.z,
              m.m[0][2] * v.x + m.m[1][2] * v.y + m.m[2][2] * v.z);
}
inline float4 quatMul(float4 a, float4 b) {
    return f4q(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
              a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
              a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
              a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}
inline float4 quatNormalize(float4 q) {
    float l = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    return l > 1e-9f ? f4q(q.x / l, q.y / l, q.z / l, q.w / l) : f4q(0, 0, 0, 1);
}
inline int64_t cellKey(int64_t x, int64_t y, int64_t z) {
    // hash three absolute small coords into one key (cells stay within
    // +/- 2^20 of the window, so packing 21 bits per axis is lossless here)
    return ((x & 0x1FFFFF) << 42) | ((y & 0x1FFFFF) << 21) | (z & 0x1FFFFF);
}

// True when the small cell is a solid the body has to collide with. The
// body's own stamps must never count: they are still in the mirror from the
// previous frame, and a body that collided with itself would be frozen in
// place. ob* is the window origin in small cells (hoisted out of the sweep
// loops - this runs for every candidate cell of every substep).
inline bool solidForBody(World& w, VoxelBody& self, int lx, int ly, int lz,
                         int64_t obx, int64_t oby, int64_t obz) {
    uint8_t m = w.voxelAtSmall(lx, ly, lz);
    if (m == MAT_EMPTY || matIsLiquid(m)) return false;
    if (self.stampedSet.empty()) return true;
    return self.stampedSet.find(cellKey(obx + lx, oby + ly, obz + lz)) ==
           self.stampedSet.end();
}

// A body that has not moved for a while keeps its cells in the mirror so the
// mesh and the renderer stay live, but a sleeping body must not be a solid
// wall for the ones that fall onto it (they only find the static world).
// While it sleeps, its stamps are retired from the mirror and re-stamped the
// moment it wakes, which keeps the static ground underneath it honest.

std::vector<VoxelBody> g_bodies;

// Is this absolute small cell stamped by a live body other than `self`?
// Those cells are transient geometry: the pair pass at the end of the tick
// owns body-vs-body, so neither the sweeps nor depenetrate() may treat them
// like static world (a body resting on another one would be ejected through
// it, or wedged between its stamps).
inline bool claimedByOtherBody(int64_t ax, int64_t ay, int64_t az,
                               const VoxelBody* self) {
    if (g_bodies.size() < 2) return false;
    const int64_t key = cellKey(ax, ay, az);
    for (const VoxelBody& b : g_bodies) {
        if (&b == self || b.dead) continue;
        if (b.stampedSet.count(key)) return true;
    }
    return false;
}

// world AABB (absolute blocks) of the rotated body
void bodyAABB(const VoxelBody& b, double& mnx, double& mny, double& mnz,
              double& mxx, double& mxy, double& mxz) {
    M3 R = quatMat(b.q);
    // ox*/comLocal are SMALL cells, b.p* is in BLOCKS: convert the local
    // extent to blocks before rotating it out, or the AABB comes out eight
    // times too large (a 2-block-tall body claimed 16 blocks and collided
    // with terrain a dozen blocks away).
    const float S = SMALL_SIZE;
    float3 lo = f3(((float)b.ox0 - b.comLocal.x) * S,
                   ((float)b.oy0 - b.comLocal.y) * S,
                   ((float)b.oz0 - b.comLocal.z) * S);
    float3 hi = f3(((float)b.ox1 - b.comLocal.x) * S,
                   ((float)b.oy1 - b.comLocal.y) * S,
                   ((float)b.oz1 - b.comLocal.z) * S);
    mnx = mny = mnz = 1e30; mxx = mxy = mxz = -1e30;
    for (int i = 0; i < 8; ++i) {
        float3 c = f3(i & 1 ? hi.x : lo.x, i & 2 ? hi.y : lo.y, i & 4 ? hi.z : lo.z);
        float3 r = mul(R, c);
        double x = b.px + r.x, y = b.py + r.y, z = b.pz + r.z;
        mnx = fmin(mnx, x); mny = fmin(mny, y); mnz = fmin(mnz, z);
        mxx = fmax(mxx, x); mxy = fmax(mxy, y); mxz = fmax(mxz, z);
    }
}

// ---- adapter between the voxel body and the shared impulse solver ---------
phys::BodyState makeBodyState(VoxelBody& b) {
    phys::BodyState s;
    s.px = b.px; s.py = b.py; s.pz = b.pz;
    s.vel = b.vel; s.angvel = b.angvel; s.q = b.q;
    s.invMass = b.invMass; s.invInertia = b.invInertia;
    s.mat = b.surfaceMat; s.active = !b.dead; s.asleep = b.asleep;
    return s;
}
void storeBodyState(VoxelBody& b, const phys::BodyState& s) {
    b.vel = s.vel;
    b.angvel = s.angvel;
}
void wakeBody(VoxelBody& b) {
    if (b.asleep) {
        b.asleep = false;
        b.sleepTimer = 0.f;
        b.warmup = fmaxf(b.warmup, 0.15f);
    }
}

// Push the body out of the cells its bounding box already overlaps.
//
// The sweeps treat EVERY solid cell inside the moved box as a contact - that
// is what stops a body from sinking through a one-block floor - but they can
// only do that if the box starts out clear, and a rotated voxel grid's box
// never does: a body that lands on a corner dips its box into the floor, and
// one that leans against a wall grows its box into it. Those pre-existing
// overlaps used to be filtered out of the sweeps, which made the floor
// invisible to a resting body - it sank row by row and walked straight
// through anything one block thick (and the filter also blocked the push the
// horizontal sweeps were meant to allow).
//
// Resolve them here instead: per overlapped cell take the cheapest way out
// (the smallest of the six exit distances), apply the deepest of those per
// direction, and repeat a few rounds. The cap keeps a body that is properly
// embedded from being teleported out in a single frame.
void depenetrate(World& w, VoxelBody& b, float maxPush) {
    const double wox = w.originX(), woy = w.originY(), woz = w.originZ();
    const int64_t obx = w.originBlockX() * SUB_SCALE,
                  oby = w.originBlockY() * SUB_SCALE,
                  obz = w.originBlockZ() * SUB_SCALE;
    const float S = SMALL_SIZE;
    float budget = maxPush;
    for (int round = 0; round < 4 && budget > 1e-4f; ++round) {
        double mnx, mny, mnz, mxx, mxy, mxz;
        bodyAABB(b, mnx, mny, mnz, mxx, mxy, mxz);
        mnx -= wox; mny -= woy; mnz -= woz;
        mxx -= wox; mxy -= woy; mxz -= woz;
        const int x0 = (int)floorf((float)mnx / S),
                  x1 = (int)floorf((float)(mxx - 1e-6) / S);
        const int y0 = (int)floorf((float)mny / S),
                  y1 = (int)floorf((float)(mxy - 1e-6) / S);
        const int z0 = (int)floorf((float)mnz / S),
                  z1 = (int)floorf((float)(mxz - 1e-6) / S);
        // deepest "cheapest way out" per direction: +x -x +y -y +z -z
        float deepest[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        bool any = false;
        for (int sz = z0; sz <= z1; ++sz)
            for (int sy = y0; sy <= y1; ++sy)
                for (int sx = x0; sx <= x1; ++sx) {
                    if (!solidForBody(w, b, sx, sy, sz, obx, oby, obz)) continue;
                    if (claimedByOtherBody(obx + sx, oby + sy, obz + sz, &b)) continue;
                    const double c0x = (double)sx * S, c0y = (double)sy * S,
                                 c0z = (double)sz * S;
                    const float e[6] = {
                        (float)(c0x + S - mnx), (float)(mxx - c0x),
                        (float)(c0y + S - mny), (float)(mxy - c0y),
                        (float)(c0z + S - mnz), (float)(mxz - c0z)};
                    int k = 0;
                    for (int i = 1; i < 6; ++i) if (e[i] < e[k]) k = i;
                    if (e[k] <= 0.f) continue;
                    any = true;
                    if (e[k] > deepest[k]) deepest[k] = e[k];
                }
        if (!any) return;
        int k = 0;
        for (int i = 1; i < 6; ++i) if (deepest[i] > deepest[k]) k = i;
        const float push = fminf(deepest[k] + 1e-5f, budget);
        switch (k) {
            case 0: b.px += push; break;
            case 1: b.px -= push; break;
            case 2: b.py += push; break;
            case 3: b.py -= push; break;
            case 4: b.pz += push; break;
            default: b.pz -= push; break;
        }
        budget -= push;
    }
}

// Sweep one axis of a body's AABB through the voxel grid (the same scheme
// as the player's moveAxis, at small resolution). The body is moved by d,
// then pushed back out of whatever it ended up inside of. It only reports
// the contact - velocities are the caller's business, so a contact no
// longer silently deletes the body's motion.
//
// The contact point is the centroid of the patch of cells the body's face
// actually meets, not the centre of one cell: an off-centre contact has to
// produce the right torque (a corner or edge hit still tips the body), while
// a body lying flat on a whole row of cells gets its contact under the centre
// of mass instead of under whichever corner the scan happened to reach first -
// that spurious torque stood every resting body up on its bounding-box corner
// and kept it there.
bool sweepAxis(World& w, VoxelBody& b, int axis, float d,
               float3& n, double& cx, double& cy, double& cz,
               uint8_t& worldMat) {
    if (d == 0.f) return false;
    double pmnx, pmny, pmnz, pmxx, pmxy, pmxz;
    bodyAABB(b, pmnx, pmny, pmnz, pmxx, pmxy, pmxz);
    if (axis == 0) b.px += d;
    if (axis == 1) b.py += d;
    if (axis == 2) b.pz += d;
    double mnx, mny, mnz, mxx, mxy, mxz;
    bodyAABB(b, mnx, mny, mnz, mxx, mxy, mxz);
    const double wox0 = w.originX(), woy0 = w.originY(), woz0 = w.originZ();
    pmnx -= wox0; pmny -= woy0; pmnz -= woz0;
    pmxx -= wox0; pmxy -= woy0; pmxz -= woz0;
    // bodyAABB is in ABSOLUTE blocks (b.px lives in the world frame), but
    // every voxel query below is window-LOCAL small cells. Convert once,
    // here - mixing the two frames only worked while the window happened to
    // sit at the world origin.
    const double wox = w.originX(), woy = w.originY(), woz = w.originZ();
    mnx -= wox; mny -= woy; mnz -= woz;
    mxx -= wox; mxy -= woy; mxz -= woz;
    const float S = SMALL_SIZE, INSET = 1e-2f;
    int x0, x1, y0, y1, z0, z1;
    if (axis == 0) {
        x0 = (int)floorf((float)mnx / S);      x1 = (int)floorf((float)(mxx - 1e-6) / S);
        y0 = (int)floorf((float)(mny + INSET) / S); y1 = (int)floorf((float)(mxy - INSET) / S);
        z0 = (int)floorf((float)(mnz + INSET) / S); z1 = (int)floorf((float)(mxz - INSET) / S);
    } else if (axis == 1) {
        x0 = (int)floorf((float)(mnx + INSET) / S); x1 = (int)floorf((float)(mxx - INSET) / S);
        y0 = (int)floorf((float)mny / S);      y1 = (int)floorf((float)(mxy - 1e-6) / S);
        z0 = (int)floorf((float)(mnz + INSET) / S); z1 = (int)floorf((float)(mxz - INSET) / S);
    } else {
        x0 = (int)floorf((float)(mnx + INSET) / S); x1 = (int)floorf((float)(mxx - INSET) / S);
        y0 = (int)floorf((float)(mny + INSET) / S); y1 = (int)floorf((float)(mxy - INSET) / S);
        z0 = (int)floorf((float)mnz / S);      z1 = (int)floorf((float)(mxz - 1e-6) / S);
    }
    bool haveContact = false;
    float pushback = 0.f;
    uint8_t hmat = MAT_STONE;
    double hcx = 0, hcy = 0, hcz = 0;
    double patchW = 0, patchX = 0, patchY = 0, patchZ = 0; // contact patch
    const int64_t obx = w.originBlockX() * SUB_SCALE,
                  oby = w.originBlockY() * SUB_SCALE,
                  obz = w.originBlockZ() * SUB_SCALE;
    for (int sz2 = z0; sz2 <= z1; ++sz2)
        for (int sy2 = y0; sy2 <= y1; ++sy2)
            for (int sx2 = x0; sx2 <= x1; ++sx2) {
                if (!solidForBody(w, b, sx2, sy2, sz2, obx, oby, obz)) continue;
                // Ignore a cell the body already overlapped before this axis
                // move IF another body stamped it: two rotated boxes always
                // interpenetrate a little, and a body that found the stamps
                // under it on every sweep could never be pushed off them.
                // The static world gets no such excuse - depenetrate() clears
                // the box before the sweeps, and anything left over stops the
                // body instead of letting it sink through a one-block floor.
                if (claimedByOtherBody(obx + sx2, oby + sy2, obz + sz2, &b)) {
                    const double c0x = (double)sx2 * S, c0y = (double)sy2 * S,
                                 c0z = (double)sz2 * S;
                    if (c0x + S > pmnx && c0x < pmxx && c0y + S > pmny &&
                        c0y < pmxy && c0z + S > pmnz && c0z < pmxz)
                        continue;
                }
                uint8_t cm = w.voxelAtSmall(sx2, sy2, sz2);
                // this cell's contribution to the contact patch: its face on
                // the swept axis, its centre on the other two. The deepest
                // cell still decides how far the body is pushed back.
                const double ccx = (sx2 + .5) * S, ccy = (sy2 + .5) * S,
                             ccz = (sz2 + .5) * S;
                float o;
                double px = ccx, py = ccy, pz = ccz;
                if (axis == 0) {
                    const float cmin = sx2 * S, cmax = cmin + S;
                    o = d > 0 ? (float)mxx - cmin : cmax - (float)mnx;
                    px = d > 0 ? cmin : cmax;
                } else if (axis == 1) {
                    const float cmin = sy2 * S, cmax = cmin + S;
                    o = d > 0 ? (float)mxy - cmin : cmax - (float)mny;
                    py = d > 0 ? cmin : cmax;
                } else {
                    const float cmin = sz2 * S, cmax = cmin + S;
                    o = d > 0 ? (float)mxz - cmin : cmax - (float)mnz;
                    pz = d > 0 ? cmin : cmax;
                }
                if (!haveContact || o > pushback) {
                    haveContact = true;
                    pushback = o; hmat = cm;
                }
                const double wgt = 1.0 + (double)o;
                patchW += wgt;
                patchX += wgt * px; patchY += wgt * py; patchZ += wgt * pz;
            }
    if (!haveContact) return false;
    // contact point = centroid of the patch, clamped onto the body's face on
    // the two axes it did not sweep
    hcx = patchX / patchW; hcy = patchY / patchW; hcz = patchZ / patchW;
    if (axis == 0) {
        hcy = fmax(mny, fmin(hcy, mxy));
        hcz = fmax(mnz, fmin(hcz, mxz));
    } else if (axis == 1) {
        hcx = fmax(mnx, fmin(hcx, mxx));
        hcz = fmax(mnz, fmin(hcz, mxz));
    } else {
        hcx = fmax(mnx, fmin(hcx, mxx));
        hcy = fmax(mny, fmin(hcy, mxy));
    }
    // The overlap must never exceed the distance actually travelled. 'o'
    // measures from the body's far face to the cell's near face, which for
    // a body already overlapping - or for a cell found far away in the
    // loop - is far larger than the move and would teleport the body.
    const float travel = fabsf(d) + 1e-4f;
    if (pushback > travel) pushback = travel;
    // push back out of the cell (with a hair of slack, so the next sweep
    // does not start already touching it); the velocity is the caller's
    const double eps = 1e-6;
    if (axis == 0) b.px += d > 0 ? -(double)pushback - eps : (double)pushback + eps;
    if (axis == 1) b.py += d > 0 ? -(double)pushback - eps : (double)pushback + eps;
    if (axis == 2) b.pz += d > 0 ? -(double)pushback - eps : (double)pushback + eps;
    // Normal and contact point in the caller's frame. The caller adds the
    // window origin when it builds the absolute solver contact; doing it here
    // already added it a second time and threw the torque arm off by the
    // whole window origin.
    n = axis == 0 ? f3(d > 0 ? -1.f : 1.f, 0, 0)
        : axis == 1 ? f3(0, d > 0 ? -1.f : 1.f, 0)
                    : f3(0, 0, d > 0 ? -1.f : 1.f);
    cx = hcx; cy = hcy; cz = hcz;
    worldMat = hmat;
    return true;
}

// journal the body's current voxels as static world, and journal-clear the
// region it was physicalized from (the save then reflects the final pose).
// Positions are recomputed from the body (its stamps are already cleared).
void bakeBody(World& w, VoxelBody& b) {
    // clear the ORIGINAL region (large-cell records clear sub-grids too).
    // The journal only records the edit - the world mirror has to be
    // written as well, or the settled block is saved but never rendered.
    // The source region may have been re-edited while the body was in
    // flight. Only clear the cells that are still empty (the body's own
    // stamps were cleared); a block the player placed there stays.
    for (int64_t z = b.srcZ0; z <= b.srcZ1; ++z)
        for (int64_t y = b.srcY0; y <= b.srcY1; ++y)
            for (int64_t x = b.srcX0; x <= b.srcX1; ++x) {
                const int lx=(int)(x-w.originBlockX()), ly=(int)(y-w.originBlockY()),
                          lz=(int)(z-w.originBlockZ());
                if (w.largeAtLocal(lx,ly,lz) != MAT_EMPTY) continue;
                save_journal_large(x, y, z, MAT_EMPTY);
                w.setLargeAbs(x, y, z, MAT_EMPTY);
            }
    // write the resting voxels: trace in the window frame, then to absolute
    // small coords (bake runs while the window still matches the body)
    M3 R = quatMat(b.q);
    double ox = w.originX(), oy = w.originY(), oz = w.originZ();
    // comLocal and the cell indices are SMALL cells; b.p* is in BLOCKS.
    // Convert the offset to blocks before rotating it out, or the baked
    // body is stamped eight times its real size (the "physicalized body is
    // enlarged and breaks into separate blocks" bug).
    const float S = SMALL_SIZE;
    for (int z = b.oz0; z < b.oz1; ++z)
        for (int y = b.oy0; y < b.oy1; ++y)
            for (int x = b.ox0; x < b.ox1; ++x) {
                uint8_t m = b.cells[((size_t)z * b.ey + y) * b.ex + x];
                if (m == MAT_EMPTY) continue;
                float3 lc = f3((x + 0.5f - b.comLocal.x) * S,
                               (y + 0.5f - b.comLocal.y) * S,
                               (z + 0.5f - b.comLocal.z) * S);
                float3 r = mul(R, lc);
                double lx = (b.px - ox) + r.x, ly = (b.py - oy) + r.y,
                       lz = (b.pz - oz) + r.z;
                int64_t ax = w.originBlockX() * SUB_SCALE + (int64_t)floor(lx * SUB_SCALE);
                int64_t ay = w.originBlockY() * SUB_SCALE + (int64_t)floor(ly * SUB_SCALE);
                int64_t az = w.originBlockZ() * SUB_SCALE + (int64_t)floor(lz * SUB_SCALE);
                save_journal_small(ax, ay, az, m);
                // the settled voxel has to land in the mirror as well, or
                // the baked block only shows up after a save/load
                w.setSmallAbs(ax, ay, az, m);
            }
    b.dead = true;
}

void clearStamps(World& w, VoxelBody& b) {
    const bool oldTransient = w.transientWrites();
    w.setTransientWrites(true);
    const int64_t obx = w.originBlockX() * (int64_t)SUB_SCALE,
                  oby = w.originBlockY() * (int64_t)SUB_SCALE,
                  obz = w.originBlockZ() * (int64_t)SUB_SCALE;
    int limx = w.winChunksX * CHUNK * SUB_SCALE, limy = w.winChunksY * CHUNK * SUB_SCALE,
        limz = w.winChunksZ * CHUNK * SUB_SCALE;
    for (int64_t key : b.stamped) {
        int64_t x = (key >> 42) & 0x1FFFFF, y = (key >> 21) & 0x1FFFFF,
                z = key & 0x1FFFFF;
        if (x & 0x100000) x |= ~0x1FFFFFLL;
        if (y & 0x100000) y |= ~0x1FFFFFLL;
        if (z & 0x100000) z |= ~0x1FFFFFLL;
        int lx = (int)(x - obx), ly = (int)(y - oby), lz = (int)(z - obz);
        if (lx < 0 || ly < 0 || lz < 0 || lx >= limx || ly >= limy || lz >= limz)
            continue;
        // already empty: skip the write (an unconditional setSmall(EMPTY)
        // runs the 512-cell auto-cleanup scan of the chunk every time)
        if (w.voxelAtSmall(lx, ly, lz) != MAT_EMPTY)
            w.setSmallLocal(lx, ly, lz, MAT_EMPTY);
    }
    b.stamped.clear();
    b.stampedSet.clear();
    w.setTransientWrites(oldTransient);
}

} // namespace

void entitiesClear() { g_bodies.clear(); }
void entitiesClearInWorld(World& w) {
    for (auto& b : g_bodies) if (!b.dead) clearStamps(w, b);
    g_bodies.clear();
}
size_t entityCount() {
    size_t n = 0;
    for (auto& b : g_bodies) n += b.dead ? 0 : 1;
    return n;
}
VoxelBody* entityGet(size_t i) {
    // Body handles are stable vector indices: entityPhysicalize() returns the
    // index, entityAtCell()/entityAtPoint() return it, and main stores it in
    // g_grabBody. Baked bodies stay in place as dead tombstones so those
    // handles never start pointing at a different body.
    if (i >= g_bodies.size() || g_bodies[i].dead) return nullptr;
    return &g_bodies[i];
}

int entityAtCell(int64_t x, int64_t y, int64_t z) {
    int64_t key = cellKey(x, y, z);
    for (size_t i = 0; i < g_bodies.size(); ++i)
        if (!g_bodies[i].dead && g_bodies[i].stampedSet.count(key)) return (int)i;
    return -1;
}

VoxelBody* entityAtCellBody(int64_t x, int64_t y, int64_t z) {
    int64_t key = cellKey(x, y, z);
    for (auto& b : g_bodies)
        if (!b.dead && b.stampedSet.count(key)) return &b;
    return nullptr;
}

int entityAtPoint(double x, double y, double z) {
    for (int i = (int)g_bodies.size() - 1; i >= 0; --i) {
        VoxelBody& b = g_bodies[i];
        if (b.dead) continue;
        double mnx, mny, mnz, mxx, mxy, mxz;
        bodyAABB(b, mnx, mny, mnz, mxx, mxy, mxz);
        if (x >= mnx && x <= mxx && y >= mny && y <= mxy && z >= mnz && z <= mxz)
            return i;
    }
    return -1;
}

int entityPhysicalize(World& w, const BoxSel& sel, bool keepPhysical) {
    if (!sel.active) return -1;
    constexpr int maxLarge = 12;
    if (sel.sx() > maxLarge || sel.sy() > maxLarge || sel.sz() > maxLarge) return -1;
    const int ex = sel.sx() * SUB_SCALE, ey = sel.sy() * SUB_SCALE,
              ez = sel.sz() * SUB_SCALE;
    VoxelBody b;
    b.ex = ex; b.ey = ey; b.ez = ez;
    b.cells.assign((size_t)ex * ey * ez, MAT_EMPTY);
    int count = 0;
    double comx = 0, comy = 0, comz = 0;
    b.ox0 = ex; b.oy0 = ey; b.oz0 = ez; b.ox1 = -1; b.oy1 = -1; b.oz1 = -1;
    const int limx = w.winChunksX * CHUNK * SUB_SCALE,
              limy = w.winChunksY * CHUNK * SUB_SCALE,
              limz = w.winChunksZ * CHUNK * SUB_SCALE;
    for (int z = 0; z < ez; ++z)
        for (int y = 0; y < ey; ++y)
            for (int x = 0; x < ex; ++x) {
                int lx = sel.x0 * SUB_SCALE + x, ly = sel.y0 * SUB_SCALE + y,
                    lz = sel.z0 * SUB_SCALE + z;
                uint8_t m = w.voxelAtSmall(lx, ly, lz);
                if (m == MAT_EMPTY || matIsLiquid(m)) continue;
                b.cells[((size_t)z * ey + y) * ex + x] = m;
                ++count;
                comx += x + 0.5; comy += y + 0.5; comz += z + 0.5;
                b.ox0 = std::min(b.ox0, x); b.oy0 = std::min(b.oy0, y);
                b.oz0 = std::min(b.oz0, z);
                b.ox1 = std::max(b.ox1, x + 1); b.oy1 = std::max(b.oy1, y + 1);
                b.oz1 = std::max(b.oz1, z + 1);
            }
    if (count == 0) return -1;
    {   // dominant material by cell count (friction/drag source)
        int hist[256] = {};
        for (uint8_t m : b.cells) if (m) ++hist[m];
        int best = 0;
        for (int m = 1; m < 256; ++m) if (hist[m] > hist[best]) best = m;
        b.surfaceMat = (uint8_t)(best ? best : MAT_STONE);
    }
    b.comLocal = f3((float)(comx / count), (float)(comy / count),
                    (float)(comz / count));
    // Density is a material property now. The built-in solids default to
    // 2.0 and the old mass unit was one large block; dividing by
    // SUB_CELLS * 2 keeps the historical stone mass exactly while letting
    // materials.cfg make a block heavier/lighter.
    float massSum = 0.f;
    for (uint8_t m : b.cells) if (m) massSum += matDensity(m);
    b.mass = fmaxf(1e-4f, massSum / ((float)SUB_CELLS * 2.f));
    b.invMass = 1.f / b.mass;
    // ox0..ox1 and friends are small cells, while mass and b.p* use large
    // blocks. Convert the extents before using them in the inertia tensor;
    // otherwise every body is 8x too large per axis and 64x too hard to
    // rotate.
    const float sx = (float)(b.ox1 - b.ox0) * SMALL_SIZE,
                sy = (float)(b.oy1 - b.oy0) * SMALL_SIZE,
                sz2 = (float)(b.oz1 - b.oz0) * SMALL_SIZE;
    b.inertia = f3(b.mass / 12.f * (sy * sy + sz2 * sz2),
                   b.mass / 12.f * (sx * sx + sz2 * sz2),
                   b.mass / 12.f * (sx * sx + sy * sy));
    b.inertia = f3(fmaxf(b.inertia.x, 0.02f), fmaxf(b.inertia.y, 0.02f),
                   fmaxf(b.inertia.z, 0.02f));
    b.invInertia = f3(1.f / b.inertia.x, 1.f / b.inertia.y, 1.f / b.inertia.z);
    // the COM sits at the world position of the selection's centre
    double gx = w.originX() + (sel.x0 * SUB_SCALE + b.comLocal.x) * SMALL_SIZE;
    double gy = w.originY() + (sel.y0 * SUB_SCALE + b.comLocal.y) * SMALL_SIZE;
    double gz = w.originZ() + (sel.z0 * SUB_SCALE + b.comLocal.z) * SMALL_SIZE;
    b.px = gx; b.py = gy; b.pz = gz;
    b.warmup = 0.9f; // seconds until the resting short-circuit may fire
    b.srcX0 = w.originBlockX() + sel.x0; b.srcY0 = w.originBlockY() + sel.y0;
    b.srcZ0 = w.originBlockZ() + sel.z0;
    b.srcX1 = w.originBlockX() + sel.x1; b.srcY1 = w.originBlockY() + sel.y1;
    b.srcZ1 = w.originBlockZ() + sel.z1;
    // Clear only the cells the body actually captured. The old blanket
    // wipe also deleted water in the selection and any mixed-size voxels
    // that were not captured, so a physicalize silently destroyed scenery.
    for (int z = b.oz0; z < b.oz1; ++z)
        for (int y = b.oy0; y < b.oy1; ++y)
            for (int x = b.ox0; x < b.ox1; ++x) {
                if (!b.cells[((size_t)z * b.ey + y) * b.ex + x]) continue;
                int lx = sel.x0 * SUB_SCALE + x, ly = sel.y0 * SUB_SCALE + y,
                    lz = sel.z0 * SUB_SCALE + z;
                // A captured small cell can live inside a full large block
                // (one cell of a 4x2x4 body's 8x8x8 grid per large block).
                // setSmall() refuses to edit such a cell, so clear the large
                // block it belongs to instead.
                const int lbx = lx >> 3, lby = ly >> 3, lbz = lz >> 3;
                const uint8_t lm = w.largeAtLocal(lbx, lby, lbz);
                if (lm != MAT_EMPTY && lm != MAT_SUBDIV)
                    w.setLargeLocal(lbx, lby, lbz, MAT_EMPTY);
                else
                    w.setSmallLocal(lx, ly, lz, MAT_EMPTY);
            }
    (void)limx; (void)limy; (void)limz;
    b.keepPhysical = keepPhysical;
    g_bodies.push_back(std::move(b));
    return (int)g_bodies.size() - 1;
}

static void impulseAt(VoxelBody& b, double wx, double wy, double wz, float3 J) {
    b.asleep = false; b.sleepTimer = 0.f;
    b.vel = b.vel + J * b.invMass;
    // torque from the offset between the hit point and the centre of mass
    float3 r = f3((float)(wx - b.px), (float)(wy - b.py), (float)(wz - b.pz));
    M3 R = quatMat(b.q);
    float3 rJ = f3(r.y * J.z - r.z * J.y, r.z * J.x - r.x * J.z,
                   r.x * J.y - r.y * J.x);
    float3 rl = mulT(R, rJ);
    b.angvel = b.angvel + mul(R, f3(rl.x * b.invInertia.x, rl.y * b.invInertia.y,
                                    rl.z * b.invInertia.z));
}
void entityImpulse(int idx, double wx, double wy, double wz, float3 J) {
    if (idx < 0 || idx >= (int)g_bodies.size()) return;
    VoxelBody& b = g_bodies[idx];
    if (b.dead) return;
    impulseAt(b, wx, wy, wz, J);
}
void entityImpulse(VoxelBody* bp, double wx, double wy, double wz, float3 J) {
    if (!bp || bp->dead) return;
    impulseAt(*bp, wx, wy, wz, J);
}

void entitySetGrab(int idx, bool grab) {
    if (idx < 0 || idx >= (int)g_bodies.size()) return;
    VoxelBody& b = g_bodies[idx];
    if (b.dead) return;
    if (grab) { b.asleep = false; b.sleepTimer = 0.f; }
    b.grabbed = grab;
}
bool entityIsGrabbed(int idx) {
    return idx >= 0 && idx < (int)g_bodies.size() && g_bodies[idx].grabbed;
}

// Write the body's cells into the world mirror (no journaling). The body is
// transient visual geometry: it is stamped every frame and retired again
// when it moves, so the save never freezes it into the terrain.
void stampBody(World& w, VoxelBody& b) {
    const bool oldTransient = w.transientWrites();
    w.setTransientWrites(true);
    const double ox = w.originX(), oy = w.originY(), oz = w.originZ();
    M3 R = quatMat(b.q);
    const float S = SMALL_SIZE;
    const int64_t obx = w.originBlockX() * (int64_t)SUB_SCALE,
                  oby = w.originBlockY() * (int64_t)SUB_SCALE,
                  obz = w.originBlockZ() * (int64_t)SUB_SCALE;
    int limx = w.winChunksX * CHUNK * SUB_SCALE, limy = w.winChunksY * CHUNK * SUB_SCALE,
        limz = w.winChunksZ * CHUNK * SUB_SCALE;
    for (int z = b.oz0; z < b.oz1; ++z)
        for (int y = b.oy0; y < b.oy1; ++y)
            for (int x = b.ox0; x < b.ox1; ++x) {
                uint8_t m = b.cells[((size_t)z * b.ey + y) * b.ex + x];
                if (m == MAT_EMPTY) continue;
                // interior voxels (all 6 neighbours solid) never touch
                // the world or the player: skip the transform + stamp
                if (x > b.ox0 && x < b.ox1 - 1 && y > b.oy0 &&
                    y < b.oy1 - 1 && z > b.oz0 && z < b.oz1 - 1 &&
                    b.cells[((size_t)z * b.ey + y) * b.ex + x - 1] &&
                    b.cells[((size_t)z * b.ey + y) * b.ex + x + 1] &&
                    b.cells[((size_t)(z - 1) * b.ey + y) * b.ex + x] &&
                    b.cells[((size_t)(z + 1) * b.ey + y) * b.ex + x] &&
                    b.cells[((size_t)z * b.ey + y - 1) * b.ex + x] &&
                    b.cells[((size_t)z * b.ey + y + 1) * b.ex + x])
                    continue;
                float3 lc = f3((x + 0.5f - b.comLocal.x) * S,
                               (y + 0.5f - b.comLocal.y) * S,
                               (z + 0.5f - b.comLocal.z) * S);
                float3 r = mul(R, lc);
                double wx2 = (b.px - ox) + r.x, wy2 = (b.py - oy) + r.y,
                       wz2 = (b.pz - oz) + r.z;
                int lx = (int)floorf((float)wx2 * SUB_SCALE);
                int ly = (int)floorf((float)wy2 * SUB_SCALE);
                int lz = (int)floorf((float)wz2 * SUB_SCALE);
                if (lx < 0 || ly < 0 || lz < 0 || lx >= limx || ly >= limy ||
                    lz >= limz)
                    continue;
                // The body is transient visual geometry. Never overwrite
                // an existing terrain / building sub-cell; its old
                // clearStamps() then punched a hole in the world.
                if (w.voxelAtSmall(lx, ly, lz) != MAT_EMPTY) continue;
                if (!w.setSmallLocal(lx, ly, lz, m)) continue;
                int64_t ax2 = obx + lx, ay2 = oby + ly, az2 = obz + lz;
                b.stamped.push_back(cellKey(ax2, ay2, az2));
            }
    b.stampedSet.insert(b.stamped.begin(), b.stamped.end());
    b.stampOX = w.originBlockX();
    b.stampOY = w.originBlockY();
    b.stampOZ = w.originBlockZ();
    w.setTransientWrites(oldTransient);
}

void entitiesTick(World& w, const Player& /*p*/, float dt, float3 eye, float3 fwd) {
    static const bool prof = std::getenv("VOXELRT_ENT_PROF") != nullptr;
    auto profT0 = std::chrono::steady_clock::now();
    const double ox = w.originX(), oy = w.originY(), oz = w.originZ();
    for (size_t bi = 0; bi < g_bodies.size(); ++bi) {
        VoxelBody& b = g_bodies[bi];
        if (b.dead) continue;
        if (b.asleep && !b.grabbed) {
            // A body that must stay physical keeps its cells in the mirror:
            // it is still a solid block the player can stand on and shove.
            // It does not move, so its stamps stay valid - unless the
            // window slid and the mirror was rebuilt without them.
            if (b.keepPhysical) {
                if (b.stampOX != w.originBlockX() ||
                    b.stampOY != w.originBlockY() ||
                    b.stampOZ != w.originBlockZ()) {
                    clearStamps(w, b);
                    stampBody(w, b);
                }
            } else {
                clearStamps(w, b);       // a sleeping body is no solid wall
            }
            continue;                    // still until touched again
        }
        clearStamps(w, b);

        // ---- forces
        // air drag: linear, scaled by the surface material (foliage floats
        // down, stone drops); angular drag rides along
        float adrag = matDrag(b.surfaceMat);
        if (!b.grabbed) b.vel.y -= GRAVITY * dt;
        b.vel = b.vel - b.vel * (fminf(1.f, adrag * dt));
        if (b.grabbed) {
            // grab: spring towards a point in front of the eye, slightly
            // below it so big bodies hug the ground instead of the face
            float3 target = eye + fwd * 3.2f + f3(0, -0.6f, 0);
            float3 to = f3(target.x - (float)(b.px - ox),
                           target.y - (float)(b.py - oy),
                           target.z - (float)(b.pz - oz));
            b.vel = b.vel + (to * GRAB_K - b.vel * GRAB_C) * dt;
        }
        b.angvel = b.angvel - b.angvel *
                   (fminf(1.f, ANG_DAMP * (1.f + adrag * 2.f) * dt));
        if (len3(b.angvel) < 0.02f) b.angvel = f3(0, 0, 0);
        // ---- water: buoyancy and drag from the fluid particle view
        if (FluidSim* fl = phys::activeFluid()) {
            double mnx, mny, mnz, mxx, mxy, mxz;
            bodyAABB(b, mnx, mny, mnz, mxx, mxy, mxz);
            phys::FluidForce ff = phys::fluidForceOnAABB(
                *fl, mnx, mny, mnz, mxx, mxy, mxz, b.vel, b.mass, dt, &w);
            if (ff.submerged > 0.f)
                b.vel = b.vel + ff.impulse * b.invMass;
        }
        // runaway guard: any impulse feedback that survives the contact
        // solve gets clipped here instead of a 500-substep next frame
        const float MAX_V = 40.f, MAX_W = 12.f;
        float vl = len3(b.vel);
        if (vl > MAX_V) b.vel = b.vel * (MAX_V / vl);
        float wl2 = len3(b.angvel);
        if (wl2 > MAX_W) b.angvel = b.angvel * (MAX_W / wl2);

        // ---- integrate position + orientation
        float dx = b.vel.x * dt, dy = b.vel.y * dt, dz = b.vel.z * dt;
        // resting short-circuit: a body that did not move for two frames
        // while its velocity was clamped away skips the sweep entirely
        b.warmup = fmaxf(0.f, b.warmup - dt);
        // Only a body that is genuinely parked - no motion for a while, no
        // speed left, and no gravity to spend - may skip the sweep. The old
        // test fired on the very first frame (restX was just written and a
        // fresh body is still slow), which froze every body in mid-air.
        const bool parked = b.warmup <= 0.f &&
            fabs(b.px - b.restX) + fabs(b.py - b.restY) + fabs(b.pz - b.restZ)
                < 1e-5 && len3(b.vel) < SLEEP_VEL &&
            len3(b.angvel) < SLEEP_ANG && !b.grabbed;
        if (parked) {
            b.vel = f3(0, 0, 0);
            b.angvel = f3(0, 0, 0);
        } else {
        // The box must start the frame clear of the world: a rotated body
        // dips it into the floor it rests on and grows it into the walls it
        // leans against, and the sweeps below treat every solid cell in the
        // moved box as a contact.
        depenetrate(w, b, 1.0f);
        double prePx = b.px, prePy = b.py, prePz = b.pz;
        float3 n; double cx = 0, cy = 0, cz = 0; uint8_t wmat = MAT_STONE;
        bool groundContact = false;
        // Substep long moves so nothing tunnels through thin walls. A voxel
        // is SMALL_SIZE across, so a move must never cross more than a
        // FRACTION of one per substep; clamping the count to 16 let a fast
        // body jump straight through the floor in a single step.
        const float maxStep = SMALL_SIZE * 0.45f;
        int steps = (int)ceilf(fmaxf(fabsf(dx),
                 fmaxf(fabsf(dy), fabsf(dz))) / maxStep);
        if (steps < 1) steps = 1;
        if (steps > 96) steps = 96; // MAX_V * dt never needs more
        for (int s = 0; s < steps; ++s) {
            // Vertical first, then horizontal. A rotated body's AABB can dip
            // a few millimetres into the floor; resolving that first lifts it
            // clear before the horizontal sweeps run. The horizontal-first
            // order kept rediscovering the pre-existing floor overlap and a
            // resting body could not be pushed at all.
            //
            // Each hit is solved through the shared impulse solver as it is
            // found, instead of keeping only the last axis' contact. A body
            // walking into a wall while standing on the floor now gets both.
            auto resolveHit = [&](bool didHit) {
                if (!didHit) return;
                float3 r = f3((float)(cx - b.px), (float)(cy - b.py),
                              (float)(cz - b.pz));
                float3 wv = cross3(b.angvel, r);
                const float vnWorld = dot3(b.vel + wv, n); // into the world?
                if (vnWorld < 0.f) {
                    phys::BodyState A = makeBodyState(b);
                    phys::Contact c;
                    c.a = &A;
                    c.b = nullptr;             // static voxel world
                    // sweepAxis returns the contact in window-local blocks,
                    // while BodyState.p* is absolute. The solver's rA would
                    // otherwise be the whole window origin off.
                    c.px = ox + cx; c.py = oy + cy; c.pz = oz + cz;
                    // n points from the world into the body; the solver wants
                    // the normal from A toward B (body -> world).
                    c.n = -n;
                    c.restitution = (-vnWorld > 1.2f)
                                      ? matRestitution(wmat) : 0.f;
                    c.friction = 0.5f * (matFriction(b.surfaceMat) +
                                         matFriction(wmat));
                    const float jn = phys::solveContact(c, phys::activeLedger());
                    if (jn > 0.f) {
                        storeBodyState(b, A);
                        wakeBody(b);
                    }
                }
                if (n.y > 0.5f) {
                    groundContact = true;
                    // A single-point impulse leaves the COM falling while
                    // the contact point is stopped and the body spins around
                    // it, so it would hover on the floor forever. Ground
                    // contact also removes the remaining downward COM speed
                    // and damps the spin that keeps feeding it.
                    if (b.vel.y < 0.f) b.vel.y = 0.f;
                    b.angvel.x *= 0.85f;
                    b.angvel.z *= 0.85f;
                }
            };
            // Vertical first: it lifts a resting body out of the floor
            // before the horizontal sweeps. With the horizontal axes first,
            // a rotated AABB that dipped a few millimetres into the ground
            // found that cell on every sweep and could never be pushed.
            const bool hy = sweepAxis(w, b, 1, dy / steps, n, cx, cy, cz, wmat);
            resolveHit(hy);
            const bool hx = sweepAxis(w, b, 0, dx / steps, n, cx, cy, cz, wmat);
            resolveHit(hx);
            const bool hz = sweepAxis(w, b, 2, dz / steps, n, cx, cy, cz, wmat);
            resolveHit(hz);
            if (hx || hz || hy) {
                // One pass per substep: the body has been pushed out of every
                // cell it hit, so another sweep only adds a contradictory
                // impulse.
                break;
            }
        }
        // A body resting on the ground: the contact removed the closing
        // speed, so only the gravity of this frame is left. Hold it there -
        // a body must neither sink nor creep down a slope on its own.
        if (groundContact && b.vel.y < 0.f && b.vel.y > -1.0f) b.vel.y = 0.f;
        // Ground friction on the tangential motion. The contact impulse
        // above only stops the slip at the ONE contact point it resolved;
        // a body straddling several cells keeps a little momentum that a
        // single point cannot absorb. Bleeding it here at a rate set by the
        // two surface materials is what lets a thrown block come to rest
        // (ice keeps it sliding, stone stops it quickly).
        if (groundContact) {
            const float fric = 0.5f * (matFriction(b.surfaceMat) + matFriction(wmat));
            const float k = fminf(1.f, fric * 9.f * dt);
            b.vel.x -= b.vel.x * k;
            b.vel.z -= b.vel.z * k;
            b.angvel = b.angvel - b.angvel * (k * 0.6f);
        }
        // Stuck detector: a body that moved nowhere while carrying real
        // speed is jammed in a corner. Kill only the velocity that the world
        // demonstrably absorbed - never the whole vector, or a body pressed
        // into a wall stops mid-air instead of sliding down it.
        if (fabs(b.px - prePx) + fabs(b.py - prePy) + fabs(b.pz - prePz) < 1e-6f) {
            b.vel = b.vel * 0.5f;
            b.angvel = b.angvel * 0.5f;
            // A body that is merely resting also "moved nowhere": the sweep
            // pushed it straight back out of the floor it landed on, and the
            // contact already took the closing speed. Clearing the sleep
            // timer there kept every resting body awake forever - it never
            // baked back into the save. Only a body that still carries speed
            // is the jammed one this detector is for.
            if (len3(b.vel) > SLEEP_VEL || len3(b.angvel) > SLEEP_ANG) {
                b.asleep = false; b.sleepTimer = 0.f;
            }
        }
        // spin: quaternion integration from the world angular velocity
        float wl = len3(b.angvel);
        if (wl > 1e-5f) {
            float ang = wl * dt * 0.5f;
            float3 ax = b.angvel / wl;
            float4 dq = f4q(ax.x * sinf(ang), ax.y * sinf(ang), ax.z * sinf(ang),
                           cosf(ang));
            b.q = quatNormalize(quatMul(dq, b.q));
        }
        } // resting short-circuit

        b.restX = b.px; b.restY = b.py; b.restZ = b.pz;
        // ---- sleep + bake
        if (!b.grabbed && len3(b.vel) < SLEEP_VEL && len3(b.angvel) < SLEEP_ANG) {
            b.sleepTimer += dt;
            if (b.sleepTimer >= SLEEP_TIME) {
                b.asleep = true;
                b.vel = f3(0, 0, 0);
                b.angvel = f3(0, 0, 0);
                // A body the player created (the DEFINE tool's HAND, the
                // console's `bodies spawn`) stays a physical entity: it is
                // never baked into static terrain. It keeps its cells in the
                // mirror and can be grabbed and shoved again at any time.
                if (b.keepPhysical) {
                    stampBody(w, b);      // it stays visible and solid
                    continue;
                }
                bakeBody(w, b);           // journal the settled pose, then die
                continue;
            }
        } else b.sleepTimer = 0.f;

        // ---- stamp this frame's cells into the mirror (no journaling)
        stampBody(w, b);
    }
    // ---- body <-> body: AABB overlap impulse exchange. Two rotating voxel
    // grids do not get a contact manifold here; the bounding boxes carry the
    // exchange instead, which conserves momentum exactly and reads right
    // for shoving crates around.
    for (size_t i = 0; i < g_bodies.size(); ++i) {
        VoxelBody& A = g_bodies[i];
        if (A.dead) continue;
        double ax0, ay0, az0, ax1, ay1, az1;
        bodyAABB(A, ax0, ay0, az0, ax1, ay1, az1);
        for (size_t j = i + 1; j < g_bodies.size(); ++j) {
            VoxelBody& B = g_bodies[j];
            if (B.dead) continue;
            double bx0, by0, bz0, bx1, by1, bz1;
            bodyAABB(B, bx0, by0, bz0, bx1, by1, bz1);
            double ox0 = fmax(ax0, bx0), oy0 = fmax(ay0, by0), oz0 = fmax(az0, bz0);
            double ox1 = fmin(ax1, bx1), oy1 = fmin(ay1, by1), oz1 = fmin(az1, bz1);
            // Touching boxes are not colliding: the sweeps leave a hair of
            // slack and float noise in the rotated AABB makes two stacked
            // bodies overlap by ~1e-7. Treating that as a contact reset both
            // sleep timers every few frames, so a stack never settled and
            // never baked back into the save.
            const double kTouch = 1e-5;
            if (ox1 - ox0 <= kTouch || oy1 - oy0 <= kTouch || oz1 - oz0 <= kTouch)
                continue;
            // smallest push-out axis; normal points from A into B
            double dxs[3] = {ox1 - ox0, oy1 - oy0, oz1 - oz0};
            int axis = 0;
            for (int k = 1; k < 3; ++k) if (dxs[k] < dxs[axis]) axis = k;
            static const float3 AX[3] = { f3(1,0,0), f3(0,1,0), f3(0,0,1) };
            float3 n = AX[axis];
            double ac = axis == 0 ? (ax0 + ax1) * .5 : axis == 1 ? (ay0 + ay1) * .5
                                                                 : (az0 + az1) * .5;
            double bc = axis == 0 ? (bx0 + bx1) * .5 : axis == 1 ? (by0 + by1) * .5
                                                                 : (bz0 + bz1) * .5;
            if (ac > bc) n = -n;
            // n points from A to B, so B is approaching A when vrel . n < 0.
            // Use the contact-point velocities: two spinning bodies can be
            // closing at the contact even when their centres are not.
            const double cxx = (ox0 + ox1) * .5, cyy = (oy0 + oy1) * .5,
                         czz = (oz0 + oz1) * .5;
            const float3 rA = f3((float)(cxx - A.px), (float)(cyy - A.py),
                                 (float)(czz - A.pz));
            const float3 rB = f3((float)(cxx - B.px), (float)(cyy - B.py),
                                 (float)(czz - B.pz));
            const float3 vrel =
                (B.vel + cross3(B.angvel, rB)) -
                (A.vel + cross3(A.angvel, rA));
            float vn = dot3(vrel, n);
            if (vn < 0.f) { // approaching: exchange through the shared solver
                phys::BodyState SA = makeBodyState(A);
                phys::BodyState SB = makeBodyState(B);
                phys::Contact c;
                c.a = &SA; c.b = &SB;
                c.px = cxx; c.py = cyy; c.pz = czz;
                c.n = n;                 // from A toward B
                c.restitution = 0.5f * (matRestitution(A.surfaceMat) +
                                        matRestitution(B.surfaceMat));
                c.friction = 0.5f * (matFriction(A.surfaceMat) +
                                     matFriction(B.surfaceMat));
                const float jn = phys::solveContact(c, nullptr);
                if (jn > 0.f) {
                    storeBodyState(A, SA);
                    storeBodyState(B, SB);
                    wakeBody(A);
                    wakeBody(B);
                }
            }
            // position split by inverse mass (always: overlapping AABBs must
            // separate even when the pair was already separating)
            {
                double push = dxs[axis] + 1e-4;
                double shareA = push * (A.invMass / (A.invMass + B.invMass));
                double shareB = push * (B.invMass / (A.invMass + B.invMass));
                if (axis == 0) { A.px -= n.x * shareA; B.px += n.x * shareB; }
                if (axis == 1) { A.py -= n.y * shareA; B.py += n.y * shareB; }
                if (axis == 2) { A.pz -= n.z * shareA; B.pz += n.z * shareB; }
                A.asleep = B.asleep = false;
                A.sleepTimer = B.sleepTimer = 0.f;
            }
        }
    }
    // Keep baked bodies as dead tombstones. Erasing from the middle shifted
    // every later slot, while main.cpp and the grab state still held raw
    // indices; a body that settled could make the held one point at a
    // different body. entityGet()/entityCount() already skip dead entries.
    for (auto& b : g_bodies) if (b.dead) b.stamped.clear();
    if (prof && !g_bodies.empty() && !g_bodies[0].dead)
        fprintf(stderr, "entprof: tick %.2f ms\n",
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - profT0).count());
}

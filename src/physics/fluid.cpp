#include "fluid.h"
#include "materials.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <unordered_map>
#include <vector>

namespace {

// Minimum particle = one small block. A large block therefore becomes
// SUB_CELLS (512) particles on conversion.
constexpr float PARTICLE_RADIUS = SMALL_SIZE * 0.5f; // 0.0625
constexpr float REST_SPACING    = SMALL_SIZE; // one particle fills one small cell
constexpr float HASH_CELL       = 0.20f;
constexpr float GRAVITY         = 22.0f;
constexpr float MAX_SPEED       = 20.0f;
constexpr int   SUBSTEPS        = 1;     // the world already runs at 120 Hz

constexpr float WATER_FRICTION  = 0.35f; // spreads into a layer
constexpr float SAND_FRICTION   = 0.90f; // angle of repose
constexpr float SAND_COHESION   = 40.0f;
constexpr float SLEEP_EPS       = 0.40f;
// How long a grain of sand has to stand still before it falls asleep. The
// pile is baked then, and the fluid wakes up when the world next to it
// changes.
constexpr float SAND_STILL      = 0.25f;

inline bool solidMat(uint8_t m) { return m != MAT_EMPTY && !matIsLiquid(m); }

// Sphere-vs-small-voxel push-out for one fluid particle. The fluid's own
// voxelized cells are skipped, otherwise a sand particle would collide with
// the cell it is about to occupy.
void collideWorld(World& w, FluidParticle& p,
                  const std::unordered_set<I64Key, I64Hash>& owned,
                  float3& worldImpulse) {
    const double ox = w.originX(), oy = w.originY(), oz = w.originZ();
    const int64_t obx = w.originBlockX() * SUB_SCALE,
                  oby = w.originBlockY() * SUB_SCALE,
                  obz = w.originBlockZ() * SUB_SCALE;
    const float S = SMALL_SIZE;
    float x = (float)(p.px - ox), y = (float)(p.py - oy), z = (float)(p.pz - oz);
    const float r = p.radius;
    const int x0 = (int)floorf((x - r) / S) - 1;
    const int x1 = (int)floorf((x + r) / S) + 1;
    const int y0 = (int)floorf((y - r) / S) - 1;
    const int y1 = (int)floorf((y + r) / S) + 1;
    const int z0 = (int)floorf((z - r) / S) - 1;
    const int z1 = (int)floorf((z + r) / S) + 1;
    auto solidLocal = [&](int lx, int ly, int lz) {
        const uint8_t m = w.voxelAtSmall(lx, ly, lz);
        const bool own = owned.count(I64Key{obx + lx, oby + ly, obz + lz});
        // the fluid's own water cells are passable; its own sand cells are
        // solid for water (granular material)
        if (own && m == MAT_WATER) return false;
        // natural water is a support surface for water particles: otherwise
        // a placed source falls straight through the sea and stays awake
        // forever, which made every ocean world cost ~17 ms per fluid tick.
        if (p.mat == MAT_WATER && m == MAT_WATER) return true;
        return solidMat(m);
    };
    bool grounded = false;
    for (int sy = y0; sy <= y1; ++sy)
        for (int sz = z0; sz <= z1; ++sz)
            for (int sx = x0; sx <= x1; ++sx) {
                if (!solidLocal(sx, sy, sz)) continue;
                const float cx0 = sx * S, cx1 = cx0 + S;
                const float cy0 = sy * S, cy1 = cy0 + S;
                const float cz0 = sz * S, cz1 = cz0 + S;
                const float qx = clampf(x, cx0, cx1);
                const float qy = clampf(y, cy0, cy1);
                const float qz = clampf(z, cz0, cz1);
                float3 d = f3(x - qx, y - qy, z - qz);
                const float dist = len3(d);
                if (dist >= r) continue;
                float3 n;
                float push;
                if (dist > 1e-6f) {
                    n = d / dist;
                    push = r - dist;
                } else {
                    // Centre inside a solid cell. Walk along each axis to the
                    // nearest air cell and leave through that face. The
                    // nearest single-cell face is wrong for a one-block-thick
                    // floor: the cell above is also solid, and pushing into it
                    // is how a fast particle ended up trapped under the floor.
                    float best = 1e30f;
                    float3 bn = f3(0.f, 1.f, 0.f);
                    const int LIMIT = 96; // 12 blocks
                    auto consider = [&](int axis, int dir) {
                        int lx = sx, ly = sy, lz = sz;
                        int steps = 0;
                        while (steps < LIMIT) {
                            int nx2 = lx + (axis == 0 ? dir : 0);
                            int ny2 = ly + (axis == 1 ? dir : 0);
                            int nz2 = lz + (axis == 2 ? dir : 0);
                            if (!solidLocal(nx2, ny2, nz2)) {
                                const float face =
                                    (axis == 0 ? (float)(dir > 0 ? nx2 : lx)
                                     : axis == 1 ? (float)(dir > 0 ? ny2 : ly)
                                                 : (float)(dir > 0 ? nz2 : lz)) * S;
                                const float pos = axis == 0 ? x
                                                 : axis == 1 ? y : z;
                                const float d = (dir > 0 ? face - pos
                                                         : pos - face) + r;
                                if (d < best) {
                                    best = d;
                                    bn = axis == 0 ? f3((float)dir, 0, 0)
                                       : axis == 1 ? f3(0, (float)dir, 0)
                                                   : f3(0, 0, (float)dir);
                                }
                                return;
                            }
                            lx = nx2; ly = ny2; lz = nz2;
                            ++steps;
                        }
                    };
                    consider(0, 1); consider(0, -1);
                    consider(1, 1); consider(1, -1);
                    consider(2, 1); consider(2, -1);
                    if (best < 1e29f) {
                        n = bn;
                        push = best;
                    } else {
                        const float px = fminf(x - cx0, cx1 - x);
                        const float py = fminf(y - cy0, cy1 - y);
                        const float pz = fminf(z - cz0, cz1 - z);
                        if (px <= py && px <= pz) {
                            n = f3(x < (cx0 + cx1) * 0.5f ? -1.f : 1.f, 0, 0);
                            push = px + r;
                        } else if (py <= pz) {
                            n = f3(0, y < (cy0 + cy1) * 0.5f ? -1.f : 1.f, 0);
                            push = py + r;
                        } else {
                            n = f3(0, 0, z < (cz0 + cz1) * 0.5f ? -1.f : 1.f);
                            push = pz + r;
                        }
                    }
                }
                x += n.x * push; y += n.y * push; z += n.z * push;
                const float vn = dot3(p.vel, n);
                if (vn < 0.f) {
                    const float3 before = p.vel;
                    p.vel -= n * vn; // inelastic
                    float3 vt = p.vel - n * dot3(p.vel, n);
                    const float fric =
                        p.mat == MAT_SAND ? SAND_FRICTION : WATER_FRICTION;
                    if (p.mat == MAT_SAND && len3(vt) < 0.35f)
                        p.vel -= vt; // static friction: sand sticks
                    else
                        p.vel -= vt * fric;
                    worldImpulse -= (p.vel - before);
                }
                if (n.y > 0.5f) {
                    grounded = true;
                    if (fabsf(p.vel.y) < 1.0f) {
                        worldImpulse += f3(0.f, p.vel.y, 0.f);
                        p.vel.y = 0.f;
                    }
                }
            }
    if (grounded && len3(p.vel) < SLEEP_EPS) {
        // a particle that has lost its momentum on every face stops here
        // instead of jittering forever
        worldImpulse += p.vel;
        p.vel = f3(0.f, 0.f, 0.f);
    }
    p.px = ox + x; p.py = oy + y; p.pz = oz + z;
}

inline I64Key hashCell(double x, double y, double z) {
    return I64Key{(int64_t)floor(x / HASH_CELL),
                  (int64_t)floor(y / HASH_CELL),
                  (int64_t)floor(z / HASH_CELL)};
}

} // namespace

uint8_t FluidSim::worldMat(World& w, int64_t x, int64_t y, int64_t z) const {
    const int lx = (int)(x - w.originBlockX());
    const int ly = (int)(y - w.originBlockY());
    const int lz = (int)(z - w.originBlockZ());
    return w.largeAtLocal(lx, ly, lz);
}

uint8_t FluidSim::smallMat(World& w, int64_t sx, int64_t sy, int64_t sz) const {
    const int lx = (int)(sx - w.originBlockX() * SUB_SCALE);
    const int ly = (int)(sy - w.originBlockY() * SUB_SCALE);
    const int lz = (int)(sz - w.originBlockZ() * SUB_SCALE);
    return w.voxelAtSmall(lx, ly, lz);
}

float3 FluidSim::totalMomentum() const {
    float3 p = f3(0.f, 0.f, 0.f);
    for (const FluidParticle& q : m_particles)
        p += q.vel * (1.f / fmaxf(q.invMass, 1e-6f));
    return p * (1.f / (float)SUB_CELLS);
}

void FluidSim::refreshSources(World& w) {
    bool same = m_sources.size() == w.waterSources.size();
    if (same) {
        for (const I64Key& k : w.waterSources)
            if (std::find(m_sources.begin(), m_sources.end(), k) ==
                m_sources.end()) { same = false; break; }
    }
    if (!same) {
        m_sources.clear();
        m_sources.reserve(w.waterSources.size());
        for (const I64Key& k : w.waterSources) m_sources.push_back(k);
        for (auto it = m_converted.begin(); it != m_converted.end(); ) {
            if (std::find(m_sources.begin(), m_sources.end(), *it) ==
                m_sources.end())
                it = m_converted.erase(it);
            else
                ++it;
        }
    }
}

void FluidSim::convertSources(World& w, float3 viewPos) {
    const double vx = w.originX() + (double)viewPos.x;
    const double vy = w.originY() + (double)viewPos.y;
    const double vz = w.originZ() + (double)viewPos.z;
    for (const I64Key& k : m_sources) {
        if (m_converted.count(k)) continue;
        const double dx = (double)k.x - vx, dy = (double)k.y - vy,
                     dz = (double)k.z - vz;
        if (std::fabs(dx) > ACTIVE_RADIUS || std::fabs(dz) > ACTIVE_RADIUS ||
            std::fabs(dy) > ACTIVE_RADIUS * 2)
            continue;
        const uint8_t m = worldMat(w, k.x, k.y, k.z);
        if (m == MAT_EMPTY) { m_converted.insert(k); continue; }
        if (m != MAT_WATER && m != MAT_SAND) continue;
        if ((int)m_particles.size() + PARTICLES_PER_BLOCK > TICK_BUDGET)
            continue; // wait until the budget has room
        // The large block is replaced by its small particles.
        w.setLargeAbs(k.x, k.y, k.z, MAT_EMPTY);
        for (int i = 0; i < PARTICLES_PER_BLOCK; ++i) {
            const int sx = i & 7, sy = (i >> 3) & 7, sz = (i >> 6) & 7;
            FluidParticle p;
            p.px = (double)k.x + (sx + 0.5) / (double)SUB_SCALE;
            p.py = (double)k.y + (sy + 0.5) / (double)SUB_SCALE;
            p.pz = (double)k.z + (sz + 0.5) / (double)SUB_SCALE;
            p.radius = PARTICLE_RADIUS;
            p.mat = m;
            p.life = (m == MAT_WATER) ? m_waterLifetime : 0.f;
            const float rx = (float)(sx + 0.5) / SUB_SCALE - 0.5f;
            const float rz = (float)(sz + 0.5) / SUB_SCALE - 0.5f;
            if (m == MAT_WATER)
                p.vel = f3(rx * 2.00f, -0.15f, rz * 2.00f);
            else
                p.vel = f3(rx * 0.03f, -0.05f, rz * 0.03f);
            m_particles.push_back(p);
        }
        m_converted.insert(k);
    }
}

void FluidSim::stepParticles(World& w, float dt, float3 /*viewPos*/) {
    if (m_particles.empty()) return;
    const float h = dt / (float)SUBSTEPS;
    for (int s = 0; s < SUBSTEPS; ++s) {
        for (FluidParticle& p : m_particles) {
            if (p.mat == MAT_SAND) continue; // sand is a lattice granular CA
            if (p.asleep) continue;
            p.age += h;
            p.vel.y -= GRAVITY * h;
            p.px += (double)p.vel.x * h;
            p.py += (double)p.vel.y * h;
            p.pz += (double)p.vel.z * h;
            collideWorld(w, p, m_owned, m_worldImpulse);
            const float sp = len3(p.vel);
            if (sp > MAX_SPEED) {
                float3 clamped = p.vel * (MAX_SPEED / sp);
                m_worldImpulse -= (clamped - p.vel);
                p.vel = clamped;
            }
            // Water viscosity against the ground: a puddle that has lost its
            // driving momentum settles instead of sloshing forever. Fast
            // flow is untouched, so the spread is not slowed.
            if (p.mat == MAT_WATER && len3(p.vel) < 0.6f) {
                const float3 before = p.vel;
                p.vel = p.vel * 0.98f;
                m_worldImpulse -= (p.vel - before);
            }
            // A particle that has lost its momentum stops instead of
            // jittering forever. Sand settles faster than water because its
            // pile is meant to hold a shape.
            const float sleepSpeed = p.mat == MAT_WATER ? 0.10f : 0.08f;
            if (len3(p.vel) < sleepSpeed) {
                p.still += h;
                if (p.still > (p.mat == MAT_SAND ? 0.25f : 1.0f)) {
                    p.asleep = true;
                    m_worldImpulse += p.vel;
                    p.vel = f3(0.f, 0.f, 0.f);
                }
            } else {
                p.still = 0.f;
            }
            // A poured block has had time to spread. Force the residual
            // jitter to rest so a big ocean world does not spend every tick
            // coupling thousands of barely-moving particles forever.
            if (p.age > 2.0f) {
                p.asleep = true;
                m_worldImpulse += p.vel;
                p.vel = f3(0.f, 0.f, 0.f);
            }
        }

        // spatial hash for the pressure pass
        std::unordered_map<I64Key, std::vector<int>, I64Hash> grid;
        grid.reserve(m_particles.size() * 2);
        for (int i = 0; i < (int)m_particles.size(); ++i) {
            const FluidParticle& p = m_particles[i];
            if (p.asleep || p.mat == MAT_SAND) continue;
            grid[hashCell(p.px, p.py, p.pz)].push_back(i);
        }

        for (int i = 0; i < (int)m_particles.size(); ++i) {
            FluidParticle& a = m_particles[i];
            if (a.asleep || a.mat == MAT_SAND) continue;
            I64Key c = hashCell(a.px, a.py, a.pz);
            for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dz = -1; dz <= 1; ++dz) {
                        auto it = grid.find(I64Key{c.x + dx, c.y + dy,
                                                   c.z + dz});
                        if (it == grid.end()) continue;
                        for (int j : it->second) {
                            if (j <= i) continue;
                            FluidParticle& b = m_particles[j];
                            if (a.mat == MAT_SAND || b.mat == MAT_SAND)
                                continue;
                            if (a.asleep && b.asleep) continue;
                            float3 d = f3((float)(b.px - a.px),
                                          (float)(b.py - a.py),
                                          (float)(b.pz - a.pz));
                            float dist = len3(d);
                            const bool sandPair = a.mat == MAT_SAND &&
                                                  b.mat == MAT_SAND;
                            // sand interacts over a wider support radius:
                            // that is what lets a pile hold a slope instead
                            // of behaving like a liquid.
                            const float range = sandPair ? 0.20f
                                                         : REST_SPACING;
                            if (dist >= range) continue;
                            if (a.asleep || b.asleep) {
                                const float relSp = len3(b.vel - a.vel);
                                if (relSp < 0.05f) continue;
                                a.asleep = b.asleep = false;
                                a.still = b.still = 0.f;
                                // a woken particle gets a new settle timer:
                                // otherwise its old age would put it back to
                                // sleep on the very next tick and the
                                // disturbance would never spread
                                a.age = b.age = 0.f;
                            }
                            float3 n = dist > 1e-5f ? d / dist
                                                    : f3(1.f, 0.f, 0.f);
                            if (dist < REST_SPACING) {
                                const float pen = REST_SPACING - dist;
                                // Granular shear strength: sand resists
                                // lateral pressure much more than water, so a
                                // pile keeps a slope instead of levelling.
                                const float cx = sandPair ? 0.0f : 0.5f;
                                const float cy = sandPair ? 0.50f : 0.5f;
                                const float cz = sandPair ? 0.0f : 0.5f;
                                a.px -= (double)n.x * pen * cx;
                                a.py -= (double)n.y * pen * cy;
                                a.pz -= (double)n.z * pen * cz;
                                b.px += (double)n.x * pen * cx;
                                b.py += (double)n.y * pen * cy;
                                b.pz += (double)n.z * pen * cz;
                                const float vn = dot3(b.vel - a.vel, n);
                                if (vn < 0.f) {
                                    const float j = -vn * 0.5f;
                                    a.vel -= n * j;
                                    b.vel += n * j;
                                }
                            }
                            // tangential friction, equal/opposite. Sand has
                            // much higher friction, so it holds a slope.
                            if (dist < REST_SPACING || sandPair) {
                                float3 rel = b.vel - a.vel;
                                float3 vt = rel - n * dot3(rel, n);
                                if (sandPair) {
                                    a.vel += vt * 0.5f;
                                    b.vel -= vt * 0.5f;
                                } else {
                                    const float k = 0.15f;
                                    a.vel += vt * k;
                                    b.vel -= vt * k;
                                }
                            }
                            // sand cohesion: a dry granular pile holds
                            // together at the angle of repose instead of
                            // levelling out like water
                            if (sandPair && dist > REST_SPACING) {
                                const float pull =
                                    SAND_COHESION * (dist - REST_SPACING) * h;
                                a.vel += n * pull;
                                b.vel -= n * pull;
                            }
                        }
                    }
        }
    }
}

bool FluidSim::stepSand(World& w) {
    // Classic small-cell falling sand: a cell falls straight down, or slides
    // one cell diagonally when the cell below is blocked. That produces a
    // stable angle of repose instead of the liquid-like levelling of the
    // water particles.
    std::unordered_set<I64Key, I64Hash> occ;
    std::vector<int> idx;
    for (int i = 0; i < (int)m_particles.size(); ++i) {
        const FluidParticle& p = m_particles[i];
        if (p.mat != MAT_SAND) continue;
        occ.insert(I64Key{(int64_t)floor(p.px * (double)SUB_SCALE),
                          (int64_t)floor(p.py * (double)SUB_SCALE),
                          (int64_t)floor(p.pz * (double)SUB_SCALE)});
        idx.push_back(i);
    }
    bool moved = false;
    std::sort(idx.begin(), idx.end(), [&](int ia, int ib) {
        return m_particles[ia].py < m_particles[ib].py; // bottom first
    });
    auto emptyCell = [&](const I64Key& k) {
        if (occ.count(k)) return false;
        const uint8_t m = smallMat(w, k.x, k.y, k.z);
        if (m == MAT_EMPTY) return true;
        // Sand displaces water and may reuse cells written by the previous
        // tick's voxelization. Without this it treated its own last-frame
        // sand as bedrock and stalled in mid-air, and a poured pile floated
        // on the water surface instead of sinking.
        if (m == MAT_WATER) return true;
        if (m_owned.count(k) && (m == MAT_SAND || m == MAT_WATER)) return true;
        return false;
    };
    const float h = 1.f / TICK_RATE;
    for (int i : idx) {
        FluidParticle& p = m_particles[i];
        const I64Key c{(int64_t)floor(p.px * (double)SUB_SCALE),
                       (int64_t)floor(p.py * (double)SUB_SCALE),
                       (int64_t)floor(p.pz * (double)SUB_SCALE)};
        I64Key target = I64Key{c.x, c.y - 1, c.z};
        if (!emptyCell(target)) {
            const int dir = ((int)(((c.x + c.z + (int64_t)m_ticks) & 1) * 2 - 1));
            I64Key d1{c.x + dir, c.y - 1, c.z};
            I64Key d2{c.x - dir, c.y - 1, c.z};
            if (emptyCell(d1)) target = d1;
            else if (emptyCell(d2)) target = d2;
            else {
                // The grain is at rest. After a moment it falls asleep, and
                // a pile of sleeping grains is baked: the fluid stops
                // simulating until the world next to it changes.
                p.still += h;
                if (p.still > SAND_STILL && !p.asleep) {
                    p.asleep = true;
                    p.vel = f3(0.f, 0.f, 0.f);
                }
                continue;
            }
        }
        occ.erase(c);
        occ.insert(target);
        p.px = (double)target.x / (double)SUB_SCALE + 0.5 / (double)SUB_SCALE;
        p.py = (double)target.y / (double)SUB_SCALE + 0.5 / (double)SUB_SCALE;
        p.pz = (double)target.z / (double)SUB_SCALE + 0.5 / (double)SUB_SCALE;
        p.still = 0.f;
        p.asleep = false;      // it moved: it is physical again
        moved = true;
    }
    return moved;
}

int FluidSim::evaporate(float dt) {
    if (!m_clear) return 0;
    const size_t before = m_particles.size();
    for (FluidParticle& p : m_particles)
        if (p.mat == MAT_WATER) p.life -= dt;
    m_particles.erase(std::remove_if(m_particles.begin(), m_particles.end(),
        [](const FluidParticle& p) {
            return p.mat == MAT_WATER && p.life <= 0.f;
        }), m_particles.end());
    return (int)(before - m_particles.size());
}

int FluidSim::voxelize(World& w) {
    const bool oldTransient = w.transientWrites();
    w.setTransientWrites(true);
    std::unordered_map<I64Key, uint8_t, I64Hash> next;
    next.reserve(m_particles.size());
    for (const FluidParticle& p : m_particles) {
        const int64_t sx = (int64_t)floor(p.px * (double)SUB_SCALE);
        const int64_t sy = (int64_t)floor(p.py * (double)SUB_SCALE);
        const int64_t sz = (int64_t)floor(p.pz * (double)SUB_SCALE);
        const I64Key k{sx, sy, sz};
        if (!m_owned.count(k)) {
            const uint8_t cur = smallMat(w, sx, sy, sz);
            if (cur != MAT_EMPTY) continue; // natural block or solid
        }
        next[k] = p.mat;
    }

    int changed = 0;
    for (const auto& kv : next) {
        const I64Key& k = kv.first;
        const uint8_t cur = smallMat(w, k.x, k.y, k.z);
        const bool own = m_owned.count(k) != 0;
        if (cur != MAT_EMPTY && cur != kv.second &&
            !(own && (cur == MAT_WATER || cur == MAT_SAND)))
            continue;
        if (cur == kv.second) continue;
        if (w.setSmallAbs(k.x, k.y, k.z, kv.second)) ++changed;
    }
    for (auto it = m_owned.begin(); it != m_owned.end(); ) {
        if (next.count(*it)) { ++it; continue; }
        const uint8_t cur = smallMat(w, it->x, it->y, it->z);
        if (cur == MAT_WATER || cur == MAT_SAND)
            if (w.setSmallAbs(it->x, it->y, it->z, MAT_EMPTY)) ++changed;
        it = m_owned.erase(it);
    }
    m_owned.clear();
    for (const auto& kv : next) m_owned.insert(kv.first);
    updateBounds();
    w.setTransientWrites(oldTransient);
    return changed;
}

void FluidSim::clear(World& w) {
    for (const I64Key& k : m_owned) {
        const uint8_t cur = smallMat(w, k.x, k.y, k.z);
        if (cur == MAT_WATER || cur == MAT_SAND)
            w.setSmallAbs(k.x, k.y, k.z, MAT_EMPTY);
    }
    m_owned.clear();
    updateBounds();
    m_particles.clear();
    m_converted.clear();
    m_state = FluidState::Idle;
    m_momentum = f3(0.f, 0.f, 0.f);
    m_worldImpulse = f3(0.f, 0.f, 0.f);
    m_accum = 0.f;
}

// The bounding box of the cells the fluid owns (absolute small cells). It is
// the cheap filter for "does this edit touch the fluid at all".
void FluidSim::updateBounds() {
    m_boxX0 = m_boxY0 = m_boxZ0 = 0;
    m_boxX1 = m_boxY1 = m_boxZ1 = -1;
    bool first = true;
    for (const I64Key& k : m_owned) {
        if (first) {
            m_boxX0 = m_boxX1 = k.x; m_boxY0 = m_boxY1 = k.y;
            m_boxZ0 = m_boxZ1 = k.z;
            first = false;
            continue;
        }
        m_boxX0 = std::min(m_boxX0, k.x); m_boxX1 = std::max(m_boxX1, k.x);
        m_boxY0 = std::min(m_boxY0, k.y); m_boxY1 = std::max(m_boxY1, k.y);
        m_boxZ0 = std::min(m_boxZ0, k.z); m_boxZ1 = std::max(m_boxZ1, k.z);
    }
}

// Does the edit touch the fluid? The bounding box, grown by one cell, is
// the cheap test; wakeNear() then picks the exact particles.
bool FluidSim::editTouchesFluid(const WorldEdit& e) const {
    if (m_boxX1 < m_boxX0) return false;
    const int64_t x0 = e.x - 1, x1 = e.x + e.span;
    const int64_t y0 = e.y - 1, y1 = e.y + e.span;
    const int64_t z0 = e.z - 1, z1 = e.z + e.span;
    return !(x1 < m_boxX0 || x0 > m_boxX1 ||
             y1 < m_boxY0 || y0 > m_boxY1 ||
             z1 < m_boxZ0 || z0 > m_boxZ1);
}

// Wake the particles next to the edit: the fluid becomes physical again.
// The age is reset as well - it is the settle timer, and a woken particle
// must get a new lease on it or the next tick would put it back to sleep.
bool FluidSim::wakeNear(const WorldEdit& e) {
    const int64_t x0 = e.x - 1, x1 = e.x + e.span;
    const int64_t y0 = e.y - 1, y1 = e.y + e.span;
    const int64_t z0 = e.z - 1, z1 = e.z + e.span;
    bool woke = false;
    for (FluidParticle& p : m_particles) {
        if (!p.asleep) continue;
        const int64_t sx = (int64_t)floor(p.px * (double)SUB_SCALE);
        const int64_t sy = (int64_t)floor(p.py * (double)SUB_SCALE);
        const int64_t sz = (int64_t)floor(p.pz * (double)SUB_SCALE);
        if (sx < x0 || sx > x1 || sy < y0 || sy > y1 || sz < z0 || sz > z1)
            continue;
        p.asleep = false;
        p.still = 0.f;
        p.age = 0.f;
        woke = true;
    }
    return woke;
}

// The world's edit log is drained here: a block broken or placed next to a
// settled (baked) fluid starts it flowing again.
bool FluidSim::wakeFromEdits(World& w) {
    const std::deque<WorldEdit>& edits = w.recentEdits();
    if (edits.empty()) return false;
    bool woke = false;
    for (const WorldEdit& e : edits) {
        if (!editTouchesFluid(e)) continue;
        if (wakeNear(e)) woke = true;
    }
    w.clearRecentEdits();
    return woke;
}

int FluidSim::tick(World& w, float dt, float3 viewPos) {
    if (dt <= 0.f) return 0;
    if (std::getenv("VOXELRT_NO_FLUID")) return 0;
    static const bool prof = std::getenv("VOXELRT_FLUID_PROF") != nullptr;
    auto profT0 = std::chrono::steady_clock::now();
    refreshSources(w);

    // A change in the world next to the fluid wakes it up: a settled pool
    // starts flowing again when the wall next to it is broken, and it
    // settles (bakes) once more when it comes to rest.
    if (wakeFromEdits(w)) m_state = FluidState::Flowing;

    if (m_sources.empty() && m_particles.empty()) {
        int changed = 0;
        for (const I64Key& k : m_owned) {
            const uint8_t cur = smallMat(w, k.x, k.y, k.z);
            if (cur == MAT_WATER || cur == MAT_SAND)
                if (w.setSmallAbs(k.x, k.y, k.z, MAT_EMPTY)) ++changed;
        }
        m_owned.clear();
        updateBounds();
        m_state = FluidState::Idle;
        return changed;
    }

    m_accum += dt * TICK_RATE;
    if (m_accum < 1.f) return 0;
    int steps = (int)m_accum;
    m_accum -= (float)steps;
    if (steps > 4) steps = 4; // never catch up forever

    const size_t beforeConvert = m_particles.size();
    convertSources(w, viewPos);
    bool needVoxel = m_particles.size() != beforeConvert;
    if (needVoxel) m_state = FluidState::Flowing;   // a new source starts it
    m_worldImpulse = f3(0.f, 0.f, 0.f);
    for (int i = 0; i < steps; ++i) {
        int awakeCount = 0;
        for (const FluidParticle& p : m_particles)
            if (!p.asleep) ++awakeCount;
        // a handful of residual jitterers must not keep the whole 8192
        // particle pool (and its voxelization) alive forever
        if (awakeCount > 0 && awakeCount <= 8 &&
            m_ticks > (uint64_t)(TICK_RATE * 3)) {
            for (FluidParticle& p : m_particles) {
                if (!p.asleep) {
                    p.asleep = true;
                    m_worldImpulse += p.vel;
                    p.vel = f3(0.f, 0.f, 0.f);
                }
            }
            awakeCount = 0;
            needVoxel = true;
        }
        const bool anyAwake = awakeCount > 0;
        if (anyAwake) stepParticles(w, 1.f / TICK_RATE, viewPos);
        // The sand is a cellular automaton: it only runs while the fluid is
        // physical. A settled pile is baked and waits for the world to
        // change next to it.
        const bool sandMoved =
            (m_state != FluidState::Settled) ? stepSand(w) : false;
        const int removed = evaporate(1.f / TICK_RATE);
        needVoxel = needVoxel || anyAwake || sandMoved || removed > 0;
        // The state: the fluid is physical while something moves. Water that
        // evaporated leaves a hole, so the sand above it has to fall again.
        // Once everything rests the fluid bakes (settles) and waits for the
        // world around it to change.
        m_state = (anyAwake || sandMoved || removed > 0) ? FluidState::Flowing
                                                        : FluidState::Settled;
        ++m_ticks;
    }
    if (!needVoxel) return 0;
    const int changed = voxelize(w);
    if (prof) {
        int awake = 0;
        for (const FluidParticle& p : m_particles) if (!p.asleep) ++awake;
        fprintf(stderr, "fluidprof: %.2f ms particles=%zu awake=%d cells=%zu\n",
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - profT0).count(),
                m_particles.size(), awake, m_owned.size());
    }
    return changed;
}

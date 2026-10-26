#include "particles.h"
#include "world.h"

namespace {

// Fast, heavy debris: gravity ~2.5x the old value, terminal speed clamped so
// the integration substeps stay bounded.
constexpr float GRAVITY     = 55.f;  // world units / s^2
constexpr float TERMINAL    = 60.f;  // max downward speed
constexpr float RESTITUTION = 0.30f; // vertical speed kept per bounce
constexpr float STOP_EPS    = 3.0f;  // below this a landing settles (large
                                     // enough to beat gravity's per-frame gain
                                     // so settling always wins at any dt)
constexpr float H_FRICTION  = 0.80f; // horizontal speed kept on a bounce
constexpr float REST_TIME   = 0.20f; // settle time before fade-out
constexpr float AIR_DRAG    = 0.5f;  // per-second horizontal air drag
constexpr float SUB_STEP    = 0.06f; // max displacement per integration substep

} // namespace

// highest solid surface below (x,z): a downward raycast against the voxel
// world (large blocks, small blocks and spheres). Returns the top of the
// surface the particle should rest on, or a huge negative value when the
// particle is above open void (it then keeps falling until its life ends).
static float floorBelow(World& w, const float3& p) {
    Pick pk;
    if (!worldRaycast(w, p, f3(0.f, -1.f, 0.f), 512.f, pk)) return -1e30f;
    return pk.py;
}

void ParticleSystem::spawn(float3 pos, float3 vel, float3 color, float size,
                           float life, bool emissive, bool rainStreak) {
    int slot = -1;
    for (int i = 0; i < MAX_PARTICLES; ++i) {
        if (!m_p[i].active) { slot = i; break; }
    }
    if (slot < 0) return; // pool saturated: drop the particle
    m_p[slot] = Particle{ pos, vel, color, size, life, 0.f, emissive, rainStreak, true };
    if (slot >= m_used) m_used = slot + 1;
}

void ParticleSystem::update(World& w, float dt) {
    if (dt <= 0.f) return;
    for (int i = 0; i < m_used; ++i) {
        Particle& p = m_p[i];
        if (!p.active) continue;

        if (p.rest > 0.f) { // lying still on the ground: fade out
            p.rest -= dt;
            if (p.rest <= 0.f) p.active = false;
            continue;
        }

        p.life -= dt;
        if (p.life <= 0.f) { p.active = false; continue; }

        // floor under the particle's CURRENT position (re-queried every frame
        // so a fragment rolling off a ledge keeps falling into the hole below)
        // Precipitation is visual-only and falls in open space; avoiding a
        // full downward world raycast for every raindrop is both correct and
        // substantially cheaper. Spawn logic already suppresses indoor rain.
        float floorY = p.rainStreak ? -1e30f : floorBelow(w, p.pos);

        // substepped integration: fast debris must not tunnel through thin
        // blocks between one frame and the next
        float dist = len3(p.vel) * dt;
        int steps = 1 + (int)(dist / SUB_STEP);
        if (steps > 48) steps = 48;
        for (int s = 0; s < steps; ++s) {
            float h = dt / steps;
            p.vel.y -= GRAVITY * h;
            if (p.vel.y < -TERMINAL) p.vel.y = -TERMINAL;
            p.pos += p.vel * h;
            // horizontal air drag keeps the cloud compact
            p.vel.x *= 1.f - AIR_DRAG * h;
            p.vel.z *= 1.f - AIR_DRAG * h;

            if (p.pos.y <= floorY) {
                p.pos.y = floorY;
                if (p.vel.y < 0.f) {
                    if (-p.vel.y < STOP_EPS) {
                        p.vel = f3(0, 0, 0);   // bounced out of energy: settle
                        p.rest = REST_TIME;
                        break;
                    } else {
                        p.vel.y = -p.vel.y * RESTITUTION;
                        p.vel.x *= H_FRICTION;
                        p.vel.z *= H_FRICTION;
                    }
                }
            }
        }
    }
}

void ParticleSystem::translate(float dx, float dy, float dz) {
    for (int i = 0; i < m_used; ++i) {
        if (!m_p[i].active) continue;
        m_p[i].pos.x += dx;
        m_p[i].pos.y += dy;
        m_p[i].pos.z += dz;
    }
}

void ParticleSystem::clear() {
    for (int i = 0; i < m_used; ++i) m_p[i].active = false;
    m_used = 0;
}

int ParticleSystem::activeCount() const {
    int n = 0;
    for (int i = 0; i < m_used; ++i)
        if (m_p[i].active) ++n;
    return n;
}

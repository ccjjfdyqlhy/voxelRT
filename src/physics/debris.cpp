#include "particles.h"
#include "physics_world.h"

// The particle pool is just storage now. The collision/integration lives in
// the unified physics world (src/physics/physics_world.cpp), where debris,
// fluid particles and the player/body contacts share one impulse solver.
// The old downward-raycast "floor only" update lived here; it could not hit
// walls or other particles and is gone.

void ParticleSystem::spawn(float3 pos, float3 vel, float3 color, float size,
                           float life, bool emissive, bool rainStreak,
                           bool snow) {
    int slot = -1;
    for (int i = 0; i < MAX_PARTICLES; ++i) {
        if (!m_p[i].active) { slot = i; break; }
    }
    if (slot < 0) return; // pool saturated: drop the particle
    m_p[slot] = Particle{ pos, vel, color, size, life, 0.f, emissive,
                          rainStreak, snow, true };
    if (slot >= m_used) m_used = slot + 1;
}

void ParticleSystem::update(World& w, float dt) {
    phys::stepDebris(w, m_p, m_used, dt);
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

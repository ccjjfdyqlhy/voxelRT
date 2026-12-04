#pragma once
// Break-particle system for destroyed voxels / spheres.
//
// Particles get real voxel physics: gravity accelerates them down and every
// frame they collide with the actual solid surface BELOW their position (a
// downward raycast against the world), so they fall into holes, roll off
// ledges and settle on whatever block is actually underneath. The bounce
// count is emergent, not hardcoded: every landing multiplies the vertical
// velocity by a restitution factor; once the remaining kinetic energy drops
// below a threshold the particle settles briefly and fades out. Emissive
// voxels (MAT_LIGHT) spawn glowing particles; specular raytracing materials
// (mirror / gold / glass / acrylic) spawn plain tinted particles WITHOUT
// their optical properties.

#include "core_types.h"
#include <cstdint>

struct World; // voxel collision queries (defined in world.h)

struct Particle {
    float3 pos, vel;
    float3 color;
    float  size;    // cube edge length (world units)
    float  life;    // remaining lifetime (s)
    float  rest;    // resting timer before fade-out
    bool   emissive;
    bool   rainStreak; // translucent screen-facing overlay, not cube debris
    bool   snow = false; // slow, high-drag precipitation, not break debris
    bool   active;
};

class ParticleSystem {
public:
    static constexpr int MAX_PARTICLES = 512;

    // add a particle; silently dropped when the pool is saturated
    void spawn(float3 pos, float3 vel, float3 color, float size,
               float life, bool emissive, bool rainStreak = false,
               bool snow = false);
    // integrate physics against the voxel world (dynamic floor collision)
    void update(World& w, float dt);
    // shift everything by a window origin move (whole-chunk recenter)
    void translate(float dx, float dy, float dz);
    void clear();
    int  activeCount() const;
    const Particle* data() const { return m_p; }
    int  capacity() const { return MAX_PARTICLES; }

private:
    Particle m_p[MAX_PARTICLES];
    int      m_used = 0; // high-water mark for iteration
};

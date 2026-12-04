#pragma once
// The unified physics world.
//
// All four game systems (player, rigid voxel bodies, break debris and the
// fluid) are particle entities. They do not get their own time base any more:
// this class owns one fixed-step accumulator and one momentum ledger, and
// drives the systems in one order every substep.
//
//   fixed step  (default 120 Hz)
//     playerStep      capsule particle body: gravity, ground, water, pushes
//     stepDebris      point particles: voxel collision + particle contacts
//     fluid tick      cellular fluid exposed as volume particles
//     entitiesTick    rigid voxel particle bodies: contacts, sleep, bake
//
// The shared impulse maths lives in solver.h; every contact (player/body,
// body/body, particle/world, particle/particle) is resolved there, so an
// impulse given to one entity is taken from another and the static world's
// share is recorded instead of vanishing.
//
// Persistence stays voxel-based: rigid bodies bake back into the journal,
// fluid is voxelized by its own simulation, debris is transient. That keeps
// the save format and the Python tools unchanged.

#include "core_types.h"
#include "solver.h"

struct World;
struct Player;
struct Particle;
class ParticleSystem;
class FluidSim;

namespace phys {

// Point particles are the atomic dynamic entities: break debris, splash
// droplets, and the volume particles the fluid exposes. The game's existing
// ParticleSystem owns the storage; this module supplies the collision and
// integration.

// Integrate the game's debris pool against the voxel world and against each
// other. This replaces the old "downward raycast only" hack: a particle now
// collides with walls, floors, corners and other particles through the same
// impulse solver.
void stepDebris(World& w, Particle* particles, int count, float dt);

// The fluid is simulated by its cellular automaton, but it exposes one
// particle per water cell. These helpers let a rigid body or debris sample
// that particle view for buoyancy and drag, and return the equal/opposite
// momentum that the fluid receives. The active fluid pointer is set by
// PhysicsWorld::stepOnce so the existing entity/debris steppers can query it
// without changing their public signatures.
void setActiveFluid(FluidSim* fluid);
FluidSim* activeFluid();

struct FluidForce {
    float3 impulse{};    // impulse on the solid body
    float3 reaction{};   // equal and opposite impulse on the fluid
    float  submerged = 0.f; // 0..1 fraction of the AABB in water
};
FluidForce fluidForceOnAABB(FluidSim& fluid,
                            double minx, double miny, double minz,
                            double maxx, double maxy, double maxz,
                            float3 vel, float mass, float dt,
                            World* world = nullptr);

// The fixed-step world. It does not own the game systems; it calls their
// steppers so the runtime order and time base are defined in exactly one
// place.
class PhysicsWorld {
public:
    static constexpr float DEFAULT_STEP = 1.f / 120.f;
    static constexpr int   MAX_SUBSTEPS = 8;

    void clear();
    void setFixedStep(float hz);

    // Advance all physics by frameDt. Returns true when the fluid changed a
    // voxel (the caller then marks the world edited). eye/fwd drive the HAND
    // grab spring.
    bool step(World& w, Player& p, ParticleSystem& debris, FluidSim& fluid,
              float frameDt, float3 eye, float3 fwd);

    // Step exactly once (tests and the fixed-step loop). Returns fluid change.
    bool stepOnce(World& w, Player& p, ParticleSystem& debris, FluidSim& fluid,
                  float dt, float3 eye, float3 fwd);

    float fixedStep() const { return m_step; }
    float accumulator() const { return m_accum; }
    uint64_t steps() const { return m_steps; }
    const MomentumLedger& ledger() const { return m_ledger; }
    MomentumLedger& ledger() { return m_ledger; }

private:
    float m_step = DEFAULT_STEP;
    float m_accum = 0.f;
    uint64_t m_steps = 0;
    MomentumLedger m_ledger;
};

} // namespace phys

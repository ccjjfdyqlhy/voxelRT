#pragma once
// Fluid / granular simulation for the water and sand the player places.
//
// The simulation is a particle system whose minimum particle is one small
// block (1/8 of a large block). A placed large water or sand block is
// converted into PARTICLES_PER_BLOCK small particles on the first tick, so
// it immediately breaks up instead of moving around as one big block.
//
//   * water particles have low friction and spread into a thin layer;
//   * sand particles have high friction and form a pile with an angle of
//     repose instead of levelling out;
//   * both are voxelized back into MAT_WATER / MAT_SAND small cells, so the
//     renderer, picking and the voxel save keep working unchanged;
//   * water particles evaporate after WATER_LIFETIME seconds of clear
//     weather (sand does not);
//   * a source is a placed fluid block, persisted through the existing
//     World::waterSources journal record. It is converted once and then the
//     particles are the authority; the block itself is removed from the
//     world mirror. Natural terrain water/sand is not a source and is never
//     touched.

#include "world.h"
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct FluidParticle {
    double px = 0, py = 0, pz = 0; // absolute block coordinates
    float3 vel{};
    float invMass = 1.f;
    float radius = SMALL_SIZE * 0.5f;
    uint8_t mat = MAT_WATER;       // MAT_WATER or MAT_SAND
    float life = 0.f;              // clear-weather seconds left; 0 = forever
    float still = 0.f;             // seconds below the sleep threshold
    float age = 0.f;               // seconds since it was created
    bool asleep = false;
};

// The state of the fluid.
//
//   Flowing  the fluid is physical: its particles move, the sand falls and
//            the water spreads.
//   Settled  the fluid has come to rest. It is baked: the simulation stops
//            and the fluid waits for the world around it to change. A block
//            broken or placed next to it wakes it up again - it flows until
//            it reaches a new steady state and then bakes once more.
enum class FluidState { Idle, Flowing, Settled };

class FluidSim {
public:
    // Maximum number of small particles. The tick rate is fixed, so a big
    // spill simply takes longer to settle instead of stalling the frame.
    static constexpr int TICK_BUDGET = 8192;
    static constexpr float TICK_RATE  = 120.f;  // ticks per second

    // Cells further away from the viewer than this are left alone.
    static constexpr int ACTIVE_RADIUS = 40;   // blocks

    // One large block -> 8^3 small particles.
    static constexpr int PARTICLES_PER_BLOCK = SUB_CELLS; // 512

    // Clear-weather lifetime of a water particle. Sand has no lifetime.
    static constexpr float WATER_LIFETIME = 120.f;

    // Advance the simulation. Returns the number of voxels changed.
    int tick(World& w, float dt, float3 viewPos);

    void setClearWeather(bool clear) { m_clear = clear; }
    // test/tuning hook: production lifetime is WATER_LIFETIME
    void setWaterLifetime(float seconds) { m_waterLifetime = seconds; }
    // remove the particles and the small cells they wrote; sources stay
    void clear(World& w);
    // Small cells the simulation currently owns (absolute coords). A save
    // temporarily clears these so the set snapshot never freezes a moving
    // water surface.
    const std::unordered_set<I64Key, I64Hash>& ownedCells() const {
        return m_owned;
    }

    bool     active() const {
        return !m_particles.empty() || !m_sources.empty() || !m_owned.empty();
    }
    // the fluid's state (see FluidState)
    FluidState state() const { return m_state; }
    bool settled() const { return m_state == FluidState::Settled; }
    size_t   cellCount() const { return m_owned.size(); }
    size_t   particleCount() const { return m_particles.size(); }
    size_t   sourceCount() const { return m_sources.size(); }
    uint64_t ticksDone() const { return m_ticks; }
    const std::vector<FluidParticle>& particles() const { return m_particles; }

    // Mass in large-block units (512 small particles = 1).
    double mass() const {
        return (double)m_particles.size() / (double)PARTICLES_PER_BLOCK;
    }
    float3 totalMomentum() const;
    // Both are in large-block mass units (512 small particles = 1).
    float3 worldImpulse() const {
        return m_worldImpulse * (1.f / (float)SUB_CELLS);
    }

    void addMomentum(float3 J) { m_momentum = m_momentum + J; }
    float3 momentum() const { return m_momentum; }

    // The sources the simulation knows about are the ones in the world; this
    // cache only avoids re-reading them every tick.
    void invalidateSources() { m_sources.clear(); }

private:
    uint8_t worldMat(World& w, int64_t x, int64_t y, int64_t z) const;
    uint8_t smallMat(World& w, int64_t sx, int64_t sy, int64_t sz) const;

    // ---- the wake-up: the world changed next to the fluid
    // The world's edit log is drained every tick; an edit that touches the
    // fluid wakes the particles next to it, and the fluid becomes physical
    // again until it settles.
    bool wakeFromEdits(World& w);
    bool editTouchesFluid(const WorldEdit& e) const;
    bool wakeNear(const WorldEdit& e);
    // the bounding box of the cells the fluid owns (absolute small cells)
    void updateBounds();

    void refreshSources(World& w);
    void convertSources(World& w, float3 viewPos);
    void stepParticles(World& w, float dt, float3 viewPos);
    bool stepSand(World& w);
    int  evaporate(float dt);
    int  voxelize(World& w);

    std::unordered_set<I64Key, I64Hash>       m_owned;    // small cells we wrote
    std::vector<I64Key>                      m_sources;  // large source blocks
    std::unordered_set<I64Key, I64Hash>      m_converted;// sources already broken up
    std::vector<FluidParticle>               m_particles; // authoritative
    float3 m_momentum{};                                  // body interaction ledger
    float3 m_worldImpulse{};                              // static contacts (last tick)
    float   m_accum = 0.f;
    uint64_t m_ticks = 0;
    bool    m_clear = false;
    float   m_waterLifetime = WATER_LIFETIME;
    FluidState m_state = FluidState::Idle;
    int64_t m_boxX0 = 0, m_boxY0 = 0, m_boxZ0 = 0;
    int64_t m_boxX1 = -1, m_boxY1 = -1, m_boxZ1 = -1;
};

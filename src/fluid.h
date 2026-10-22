#pragma once
// Fluid simulation for the water the player places.
//
// The model is a cellular automaton over the voxel grid, in the spirit of the
// classic block-sandbox water:
//
//   * a SOURCE is a water block the player placed. It never runs dry. The
//     sources live in World::waterSources and are persisted in the save
//     journal, so a reload brings the flow back.
//
//   * the water that flows OUT of a source is DERIVED: every tick it is
//     recomputed from the sources. It is written into the world (so it is
//     rendered, collided with and saved with the chunk snapshot) but it is
//     not journalled, which keeps the save small.
//
//   * natural terrain water -- the sea and the lakes the terrain generator
//     produces -- is NOT a source. It is scenery and never drains. Without
//     that rule the simulation would empty every ocean on the map.
//
// The levels follow the classic scheme: 0 is a source, 1..6 is spreading
// water that gets thinner the further it travels from the source, and 7 is
// falling water that only ever falls. Because a cell only ever hands its
// water to a neighbour that is thinner than itself, the levels are monotone
// and the simulation converges instead of sloshing back and forth.

#include "world.h"
#include <unordered_map>
#include <unordered_set>
#include <vector>

class FluidSim {
public:
    // Maximum number of cells the simulation may touch in one tick. The tick
    // rate is fixed, so a big spill simply takes longer to settle instead of
    // stalling the frame.
    static constexpr int TICK_BUDGET = 3000;
    static constexpr float TICK_RATE  = 12.f;   // ticks per second

    // Cells further away from the viewer than this are left alone: the
    // simulation follows the player, not the whole world.
    static constexpr int ACTIVE_RADIUS = 40;   // blocks

    // Advance the simulation. Returns the number of voxels changed.
    int tick(World& w, float dt, float3 viewPos);

    bool     active() const { return !m_levels.empty() || !m_pending.empty(); }
    size_t   cellCount() const { return m_levels.size(); }
    size_t   sourceCount() const { return m_sources.size(); }
    uint64_t ticksDone() const { return m_ticks; }

    // The sources the simulation knows about are the ones in the world; this
    // cache only avoids re-reading them every tick.
    void invalidateSources() { m_sources.clear(); }

private:
    struct Cell {
        int64_t x, y, z;
        uint8_t level;      // 1..7; the sources live in the world
    };

    // level of the simulated water at an absolute cell (0 = none)
    uint8_t levelAt(int64_t x, int64_t y, int64_t z) const;
    void    setLevel(int64_t x, int64_t y, int64_t z, uint8_t level);

    // the world voxel at an absolute cell, or MAT_EMPTY when it is outside
    uint8_t worldMat(World& w, int64_t x, int64_t y, int64_t z) const;
    bool    canFill(World& w, int64_t x, int64_t y, int64_t z) const;

    std::unordered_map<I64Key, uint8_t, I64Hash> m_levels;   // simulated water
    std::unordered_set<I64Key, I64Hash>          m_owned;    // voxels we wrote
    std::vector<Cell>                           m_pending;  // cells to process
    std::vector<I64Key>                         m_sources;  // cached source keys
    float   m_accum = 0.f;
    uint64_t m_ticks = 0;
    int     m_cursor = 0;    // round-robin over the pending list
};

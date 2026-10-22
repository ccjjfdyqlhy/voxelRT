#include "fluid.h"
#include "renderer.h"
#include <algorithm>
#include <cmath>

namespace {

// Water level: 0 is a source, 1..6 is spreading water, 7 is falling water.
constexpr uint8_t LV_SOURCE = 0;
constexpr uint8_t LV_FALL   = 7;

// The four horizontal neighbours, in a fixed order.
constexpr int NB[4][3] = { {1,0,0}, {-1,0,0}, {0,0,1}, {0,0,-1} };

}  // namespace

uint8_t FluidSim::levelAt(int64_t x, int64_t y, int64_t z) const {
    auto it = m_levels.find(I64Key{x, y, z});
    return it == m_levels.end() ? 0 : it->second;
}

void FluidSim::setLevel(int64_t x, int64_t y, int64_t z, uint8_t level) {
    if (level == 0) m_levels.erase(I64Key{x, y, z});
    else            m_levels[I64Key{x, y, z}] = level;
}

uint8_t FluidSim::worldMat(World& w, int64_t x, int64_t y, int64_t z) const {
    const int lx = (int)(x - w.originBlockX());
    const int ly = (int)(y - w.originBlockY());
    const int lz = (int)(z - w.originBlockZ());
    return w.largeAtLocal(lx, ly, lz);
}

bool FluidSim::canFill(World& w, int64_t x, int64_t y, int64_t z) const {
    // Only air accepts water. Natural terrain water counts as occupied: the
    // simulation must not drain the sea, and it must not stack on top of it.
    return worldMat(w, x, y, z) == MAT_EMPTY;
}

int FluidSim::tick(World& w, float dt, float3 viewPos) {
    if (dt <= 0.f) return 0;

    // ---- collect the sources that are near the viewer
    const double vx = w.originX() + (double)viewPos.x;
    const double vy = w.originY() + (double)viewPos.y;
    const double vz = w.originZ() + (double)viewPos.z;
    if (m_sources.size() != w.waterSources.size()) {
        m_sources.clear();
        m_sources.reserve(w.waterSources.size());
        for (const I64Key& k : w.waterSources) m_sources.push_back(k);
    }

    // ---- build the list of cells to process: the sources plus everything
    // the simulation is currently tracking
    m_pending.clear();
    for (const I64Key& k : m_sources) {
        const double dx = (double)k.x - vx, dy = (double)k.y - vy,
                     dz = (double)k.z - vz;
        if (std::fabs(dx) > ACTIVE_RADIUS || std::fabs(dz) > ACTIVE_RADIUS ||
            std::fabs(dy) > ACTIVE_RADIUS * 2) continue;
        m_pending.push_back(Cell{k.x, k.y, k.z, LV_SOURCE});
    }
    for (const auto& kv : m_levels) {
        const double dx = (double)kv.first.x - vx, dy = (double)kv.first.y - vy,
                     dz = (double)kv.first.z - vz;
        if (std::fabs(dx) > ACTIVE_RADIUS || std::fabs(dz) > ACTIVE_RADIUS ||
            std::fabs(dy) > ACTIVE_RADIUS * 2) continue;
        m_pending.push_back(Cell{kv.first.x, kv.first.y, kv.first.z, kv.second});
    }
    if (m_pending.empty()) return 0;

    // Bottom first: the water that is already at the bottom of a column
    // settles before the water above it falls onto it, so a column collapses
    // in a single tick instead of one block per tick.
    std::sort(m_pending.begin(), m_pending.end(),
              [](const Cell& a, const Cell& b) {
                  if (a.y != b.y) return a.y < b.y;
                  if (a.z != b.z) return a.z < b.z;
                  return a.x < b.x;
              });

    // ---- the tick timer
    m_accum += dt * TICK_RATE;
    if (m_accum < 1.f) return 0;
    m_accum -= 1.f;
    if (m_accum > 3.f) m_accum = 3.f;      // never try to catch up forever
    ++m_ticks;

    // ---- the simulation itself
    int budget = TICK_BUDGET;
    for (const Cell& c : m_pending) {
        if (budget-- <= 0) break;
        const int64_t bx = c.x, by = c.y - 1, bz = c.z;   // the cell below
        const uint8_t belowLevel = levelAt(bx, by, bz);
        const bool  belowFree   = (belowLevel == 0) && canFill(w, bx, by, bz);

        if (c.level == LV_SOURCE) {
            // A source never runs dry: it pushes water down, and when it is
            // blocked it spreads sideways over the ground.
            if (belowFree) {
                setLevel(bx, by, bz, 1);
            } else {
                for (const auto& n : NB) {
                    const int64_t nx = c.x + n[0], nz = c.z + n[2];
                    if (levelAt(nx, c.y, nz) != 0) continue;
                    if (!canFill(w, nx, c.y, nz)) continue;
                    // sideways water needs something to stand on
                    if (!canFill(w, nx, c.y - 1, nz)) continue;
                    setLevel(nx, c.y, nz, 1);
                }
            }
            continue;
        }

        if (c.level == LV_FALL) {
            // falling water only falls
            if (belowFree) setLevel(bx, by, bz, LV_FALL);
            else          setLevel(c.x, c.y, c.z, LV_FALL);  // it pools
            continue;
        }

        // normal spreading water
        if (belowFree) {
            // it falls, and gets thinner on the way down
            setLevel(bx, by, bz, (uint8_t)(c.level + 1));
            setLevel(c.x, c.y, c.z, 0);
            continue;
        }
        // it is supported: try to spread sideways into something thinner
        bool moved = false;
        for (const auto& n : NB) {
            const int64_t nx = c.x + n[0], nz = c.z + n[2];
            const uint8_t nl = levelAt(nx, c.y, nz);
            if (nl != 0) {
                if (nl <= c.level + 1) continue;   // not thinner: leave it
            } else {
                if (!canFill(w, nx, c.y, nz)) continue;
                if (!canFill(w, nx, c.y - 1, nz)) continue;  // needs support
            }
            setLevel(nx, c.y, nz, (uint8_t)(c.level + 1));
            setLevel(c.x, c.y, c.z, 0);
            moved = true;
            break;
        }
        (void)moved;
    }

    // ---- write the result into the world
    int changed = 0;
    for (const auto& kv : m_levels) {
        const I64Key& k = kv.first;
        const uint8_t m = worldMat(w, k.x, k.y, k.z);
        if (m != MAT_WATER) {
            if (!canFill(w, k.x, k.y, k.z)) continue;  // something is in the way
            if (w.setLargeAbs(k.x, k.y, k.z, MAT_WATER)) ++changed;
            m_owned.insert(k);
        }
    }
    // cells that ran dry
    for (auto it = m_owned.begin(); it != m_owned.end(); ) {
        const I64Key& k = *it;
        if (m_levels.find(k) != m_levels.end()) { ++it; continue; }
        if (worldMat(w, k.x, k.y, k.z) == MAT_WATER)
            if (w.setLargeAbs(k.x, k.y, k.z, MAT_EMPTY)) ++changed;
        it = m_owned.erase(it);
    }
    return changed;
}

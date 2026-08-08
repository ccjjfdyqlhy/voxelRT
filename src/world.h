#pragma once
// Infinite chunked world (CPU side).
//
// The world extends infinitely along all three axes (int64 block
// coordinates). Terrain is generated procedurally and deterministically
// per chunk for Y in [GEN_MIN_Y, GEN_MAX_Y] (horizon at Y = 1); chunks the
// player edits are marked dirty. Everything is stored sparsely in a chunk
// cache keyed by int64 chunk coordinates, so memory and save size grow
// linearly with exploration.
//
// The GPU only sees a sliding window of winChunksX x winChunksY x winChunksZ
// chunks around the player (window origin = int64 chunk coords
// winCX/winCY/winCZ). All gameplay code (physics, picking, rendering)
// works in window-local float coordinates, so floating point precision
// never degrades no matter how far from the origin the player travels.
// The absolute position is recovered exactly as origin (int64, exact) +
// local (float), and is displayed/saved with GMP arbitrary-precision
// arithmetic (see main.cpp).
//
// Chunks are cubic: CHUNK x CHUNK x CHUNK large blocks (height == width).

#include "renderer.h"
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct Pick {
    bool  hit = false;
    bool  isSmall = false;   // hit a small block inside a subdivided cell
    int   sphereIdx = -1;    // hit a sphere (>= 0)
    // window-LOCAL large cell coords (may fall slightly outside the window
    // when picking near its edge; convert with World::originBlockX() etc.)
    int   cx = 0, cy = 0, cz = 0;
    int   sx = 0, sy = 0, sz = 0;          // sub cell coords (0..7) if isSmall
    float nx = 0, ny = 0, nz = 0;          // face normal
    float t = 0;
    float px = 0, py = 0, pz = 0;          // hit position (window-local)
};

// sphere with absolute, double-precision coordinates (persisted per set)
struct SphereD {
    double x, y, z;
    float  r;
    int    mat;
};

// ------------------------------------------------------------------ chunk
// One cubic chunk: CHUNK^3 large cells, each optionally subdivided into an
// 8x8x8 small-block grid. Sub-grids live in a chunk-local pool so a chunk
// serializes self-containedly into a set file.
struct Chunk {
    uint8_t              cells[CHUNK_CELLS];   // material or MAT_SUBDIV
    int32_t              subdiv[CHUNK_CELLS];  // chunk-local sub slot or -1
    std::vector<uint8_t> sub;                  // N * SUB_CELLS bytes
    std::vector<int32_t> subFree;
    bool                 dirty = false;        // edited by the player

    Chunk();
    int     allocSlot();
    void    freeSlot(int s);
    uint8_t smallAt(int slx, int sly, int slz) const; // chunk-local small (0..63)
    bool    setSmall(int slx, int sly, int slz, uint8_t m);
    bool    setLargeCell(int lx, int ly, int lz, uint8_t m);
};

// ------------------------------------------------------------------ keys
struct I64Key {
    int64_t x, y, z;
    bool operator==(const I64Key& o) const {
        return x == o.x && y == o.y && z == o.z;
    }
};
struct I64Hash {
    size_t operator()(const I64Key& k) const {
        uint64_t h = (uint64_t)k.x * 0x9E3779B97F4A7C15ULL;
        h ^= (uint64_t)k.y * 0xC2B2AE3D27D4EB4FULL + 0x165667B19E3779F9ULL + (h << 6) + (h >> 2);
        h ^= (uint64_t)k.z * 0x27D4EB2F165667C5ULL + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h *= 0xBF58476D1CE4E5B9ULL;
        return (size_t)(h ^ (h >> 32));
    }
};

// ------------------------------------------------------------------ world
class World {
public:
    // window state (origin in absolute chunk coordinates)
    int64_t winCX = 0, winCY = 0, winCZ = 0;
    // render distance (chunks); the window is a cube: the distance applies
    // to all three axes, Y included
    int     winChunksX = 32, winChunksY = 32, winChunksZ = 32;
    // GPU mirrors, sized for the current window (grow with render distance)
    std::vector<uint8_t> winLarge;    // winChunksX*winChunksY*winChunksZ*512
    std::vector<int32_t> winSubdiv;   // same cell count
    std::vector<uint8_t> winPool;     // MAX_SUBDIV * SUB_CELLS
    std::vector<int32_t> winPoolFree;
    int                  winPoolNum = 0;
    std::vector<SphereObj> winSpheres; // window-local coords
    bool                 windowDirty = true; // needs full rebuild + upload

    std::vector<SphereD> spheres;          // absolute coords

    void init();

    // render distance: set the cubic window size in chunks (clamped to
    // [8, MAX_CHUNKS_XZ]); triggers a full window rebuild + upload
    void setWindowChunks(int c);

    // ---- coordinate helpers
    double  originX() const { return (double)winCX * 8.0; } // abs block of local 0
    double  originY() const { return (double)winCY * 8.0; }
    double  originZ() const { return (double)winCZ * 8.0; }
    int64_t originBlockX() const { return winCX * 8; }
    int64_t originBlockY() const { return winCY * 8; }
    int64_t originBlockZ() const { return winCZ * 8; }

    // ---- local-space voxel access (window-local block coords; x/z may be
    // any int, chunks are generated on demand)
    uint8_t largeAtLocal(int x, int y, int z);
    uint8_t voxelAtSmall(int sx, int sy, int sz);   // local small coords
    // pointer to the 512-byte small grid of a subdivided local cell (or null)
    const uint8_t* subGridAtLocal(int x, int y, int z);
    // a large cell can host a new large block: plain empty, or a subdivided
    // cell whose 512 small slots are all empty (mixed-size placement)
    bool    largeCellEmpty(int x, int y, int z);
    // all span^3 small slots starting at (sx,sy,sz) are empty (span 1 or 4)
    bool    smallRegionEmpty(int sx, int sy, int sz, int span);
    bool    setLargeLocal(int x, int y, int z, uint8_t m);
    bool    setSmallLocal(int sx, int sy, int sz, uint8_t m);

    // ---- absolute edits (journal replay, demo construction)
    bool setLargeAbs(int64_t x, int64_t y, int64_t z, uint8_t m);
    bool setSmallAbs(int64_t sx, int64_t sy, int64_t sz, uint8_t m);

    // ---- spheres (absolute coordinates)
    bool addSphereAbs(double x, double y, double z, float r, int mat);
    bool removeSphere(int idx);
    bool removeSphereNear(const SphereD& s);   // nearest match (journal replay)

    // ---- streaming / GPU sync
    void syncGPU();   // rebuilds/uploads the window when dirty, else uploads
                      // only the chunks/pool slots touched since last call
    void buildDemo(); // demo structures around the spawn point (abs edits)

    // ---- cache access (used by the save system)
    Chunk*       findChunk(int64_t cx, int64_t cy, int64_t cz);
    Chunk*       ensureChunk(int64_t cx, int64_t cy, int64_t cz); // load/gen
    void         insertChunk(int64_t cx, int64_t cy, int64_t cz,
                             std::unique_ptr<Chunk> ch); // no overwrite
    const std::unordered_map<I64Key, std::unique_ptr<Chunk>, I64Hash>&
    cache() const { return m_cache; }

    // sets containing visited/edited chunks -> (re)written on next flush,
    // which makes the save grow linearly with exploration
    std::unordered_set<I64Key, I64Hash> touchedSets;

private:
    std::unordered_map<I64Key, std::unique_ptr<Chunk>, I64Hash> m_cache;
    std::unordered_set<I64Key, I64Hash> m_loadedSets; // set files read already
    std::vector<int> m_pendingChunks; // window chunk indices to upload
    std::vector<int> m_pendingSlots;  // pool slots to upload
    bool             m_spheresDirty = true;

    // one-entry read cache: physics queries cluster in a few chunks
    const Chunk* m_lastChunk = nullptr;
    int64_t      m_lastCX = 0, m_lastCY = 0, m_lastCZ = 0;

    int  winPoolAlloc();
    void rebuildWindow();
    void rebuildWindowChunk(int wci); // re-pack one window chunk from cache
    void rebuildWindowSpheres();
};

// CPU DDA raycast for picking, in window-local coordinates. X/Z are
// unbounded (chunks generate on demand); maxDist in world units.
bool worldRaycast(World& w, float3 o, float3 d, float maxDist, Pick& out);

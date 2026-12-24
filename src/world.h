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

#include "core_types.h"
#include "vol_entities.h"
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <future>
#include <atomic>
#include <climits>
#include <string>
#include <array>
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
    bool                 snapshot = false; // read from a saved set
    bool                 dirty = false;        // edited by the player

    Chunk();
    int     allocSlot();
    void    freeSlot(int s);
    bool    isEmpty() const; // no material at all (cheap preload/render guard)
    uint8_t smallAt(int slx, int sly, int slz) const; // chunk-local small (0..63)
    bool    setSmall(int slx, int sly, int slz, uint8_t m);
    bool    setLargeCell(int lx, int ly, int lz, uint8_t m);
    bool    setSubdivCell(int lx, int ly, int lz, const uint8_t* sub);
};

// ------------------------------------------------------------------ keys
struct I64Key {
    int64_t x, y, z;
    bool operator==(const I64Key& o) const {
        return x == o.x && y == o.y && z == o.z;
    }
};
// One permanent edit of the world: the player broke or placed something.
// The coordinates are absolute SMALL cells; a large block edit covers the
// SUB_SCALE cells that start at (x, y, z).
struct WorldEdit {
    int64_t x = 0, y = 0, z = 0;
    int     span = 1;   // 1 = one small cell, SUB_SCALE = a whole block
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
// One LOD band of the far terrain. The X and Z axes cover the whole square
// of the band; the Y axis is a SLAB: only the rows that carry something are
// stored. The empty air above the terrain must not be paid for - that is
// what makes a 1024 chunk radius fit into a sane amount of memory.
struct FarBand {
    std::vector<uint8_t> cells;   // size*size*rows: z-major, then the row
    int  size = 0;                // cells per axis (X and Z)
    int  rows = 0;                // the Y rows kept
    int  row0 = 0;                // the first kept row (band-local)
    int  cellBlocks = 8;          // the cell edge in blocks
    int  minY = 0, maxY = -1;     // the occupied rows (band-local, inclusive)
    int64_t ox = 0, oy = 0, oz = 0;  // the band's origin, in chunks
    bool cube = false;            // the band keeps every row (no slab)
    // the cell that holds the chunk (cx,cy,cz), in band coordinates
    bool cellOf(int64_t cx, int64_t cy, int64_t cz,
                int& x, int& row, int& z) const {
        int64_t cc = cellBlocks / CHUNK;         // chunks per cell
        if (cc < 1) cc = 1;
        int64_t dx = cx - ox, dy = cy - oy, dz = cz - oz;
        if (dx < 0 || dz < 0 || dy < 0) return false;
        x = (int)(dx / cc); row = (int)(dy / cc); z = (int)(dz / cc);
        // the row is not range-checked: the caller grows the slab for it
        // (an edit can sit above the terrain)
        return x < size && z < size;
    }
    void set(int x, int row, int z, uint8_t m) {
        if (row < row0 || row >= row0 + rows) return;
        if (x < 0 || z < 0 || x >= size || z >= size) return;
        // the layout is z-major, then the row, then x: a z slice is
        // rows*size bytes
        cells[((size_t)z * rows + (size_t)(row - row0)) * size + x] = m;
    }
    // make room for a row above the slab (an edit above the terrain); the
    // rows below stay where they are
    bool growTo(int row) {
        if (row < row0) return false;
        if (row < row0 + rows) return true;
        const int newRows = row - row0 + 1;
        std::vector<uint8_t> nc((size_t)size * size * newRows, MAT_EMPTY);
        for (int z = 0; z < size; ++z)
            memcpy(&nc[(size_t)z * newRows * size], &cells[(size_t)z * rows * size],
                   (size_t)rows * size);
        cells.swap(nc);
        rows = newRows;
        return true;
    }
};
// The far terrain: concentric square bands of cells around the view, from
// the finest (half-chunk cells) to the coarsest. A finer band sits inside
// a coarser one and wins the hit, so the terrain gets coarser with the
// distance - and a radius of 1024 chunks stays affordable.
struct FarLODData {
    FarBand bands[3];
    int bandCount = 0;
    int64_t radius = 0;             // the far radius, in chunks
    int64_t cx = 0, cy = 0, cz = 0; // the centre of the bands, in chunks
    int size = 0;                   // the LOD extent across, in chunks
    // the band that carries one cell per chunk: the saved proxies and the
    // live edits are written into it (nullptr when there is none)
    FarBand* chunkBand() {
        for (int i = 0; i < bandCount; ++i)
            if (bands[i].cellBlocks == CHUNK) return &bands[i];
        return nullptr;
    }
};
class World {
public:
    // window state (origin in absolute chunk coordinates)
    int64_t winCX = 0, winCY = 0, winCZ = 0;
    // render distance (chunks); the window is a cube: the distance applies
    // to all three axes, Y included
    int     winChunksX = 32, winChunksY = 32, winChunksZ = 32;
    // GPU mirrors, sized for the current window (grow with render distance)
    int ringX = 0, ringY = 0, ringZ = 0;
    std::vector<ChunkMeta> winMeta;
    std::vector<uint8_t> winLarge;    // winChunksX*winChunksY*winChunksZ*512
    std::vector<int32_t> winSubdiv;   // same cell count
    std::vector<uint8_t> winPool;     // poolSlots * SUB_CELLS
    std::vector<uint8_t> winSubMask;  // poolSlots * 1 byte: medium-group
                                      // occupancy per slot (bit (mz*2+my)*2+mx)
    std::vector<int32_t> winPoolFree;
    int                  winPoolNum = 0;
    std::vector<SphereObj> winSpheres; // window-local coords
    bool                 windowDirty = true; // needs full rebuild + upload

    std::vector<SphereD> spheres;          // absolute coords

    // Revelation atmospheric/volumetric entities (absolute coords, journalled
    // via REC_ATMO_ADD/DEL and snapshotted in atmo.bin).
    std::vector<VolEntityD> volEntities;
    uint32_t nextVolEntityId = 1;
    bool m_volDirty = true;
    uint32_t addVolEntityAbs(const VolEntityD& e);    // assigns id when 0
    bool removeVolEntityId(uint32_t id);
    bool replaceVolEntity(const VolEntityD& e);       // by id
    void clearVolEntities();
    const VolEntityD* findVolEntity(uint32_t id) const;

    void init();

    // Release the world's memory: the chunk cache, the window mirrors, the
    // probe cache and the far-LOD data. The world stays usable - init()
    // brings it back - but it holds nothing while it is not needed. The
    // menu's sandbox world uses this: it is only a backdrop and it must not
    // compete with the game world for memory.
    void unload();

    // render distance: set the cubic window size in chunks (clamped to
    // [8, MAX_CHUNKS_XZ]); triggers a full window rebuild + upload
    void setWindowChunks(int c);
    // rectangular render window (chunks per axis); used by voxelshot for
    // large scenes that do not fit in a cubic window
    void setWindowChunks3(int cx, int cy, int cz);

    // ---- sub-grid pool capacity (subdiv_pool_slots, live)
    int  poolSlots() const { return m_poolSlots; }
    // resizes the host mirror and forces a full window rebuild; the device
    // buffers are reallocated inside (rt_set_pool_slots)
    void setPoolSlots(int slots);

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
    bool setSubdivAbs(int64_t x, int64_t y, int64_t z, const uint8_t* sub);
    // While set, edits reach the window/GPU mirror but are NOT added to
    // touchedSets. Dynamic stamps (rigid bodies, fluid voxels) use this so a
    // periodic save cannot freeze transient geometry into the set snapshot.
    void setTransientWrites(bool on) { m_transientWrites = on; }
    bool transientWrites() const { return m_transientWrites; }

    // ---- the recent edits
    // Every permanent edit is logged here. The fluid simulation watches the
    // log: a change next to a settled pool starts it flowing again (see
    // physics/fluid.h). The transient writes - the fluid's own cells and a
    // rigid body's stamps - are derived state and are NOT logged: they
    // would wake the fluid all the time.
    const std::deque<WorldEdit>& recentEdits() const { return m_edits; }
    void clearRecentEdits() { m_edits.clear(); }

    // ---- water sources for the fluid simulation
    // The water the player places is a source: it feeds the simulation
    // forever. Natural terrain water (the sea, the lakes) is NOT a source --
    // it is scenery and never drains.
    std::unordered_set<I64Key, I64Hash> waterSources;
    bool addWaterSourceAbs(int64_t x, int64_t y, int64_t z);
    void removeWaterSourceAbs(int64_t x, int64_t y, int64_t z);
    bool isWaterSource(int64_t x, int64_t y, int64_t z) const {
        return waterSources.count(I64Key{x, y, z}) != 0;
    }

    // ---- spheres (absolute coordinates)
    bool addSphereAbs(double x, double y, double z, float r, int mat);
    bool removeSphere(int idx);
    bool removeSphereNear(const SphereD& s);   // nearest match (journal replay)

    // ---- irradiance probe cache (the stable-light cache)
    // One probe per large block (an 8x8x8 grid per window chunk) holds the
    // cached indirect light. The cache is keyed by ABSOLUTE chunk
    // coordinates and survives window slides: a chunk that re-enters the
    // window loads its converged probes instead of re-accumulating. Edited
    // chunks and significant daylight changes invalidate the probes (see
    // resetProbes).
    void resetProbes();  // zero every probe (daylight changed / scene reset)
    // false when the window is too big for the host probe mirror (the
    // stable-light cache runs fully fresh then; see PROBE_MIRROR_BUDGET)
    bool probesEnabled() const { return m_probesEnabled; }
    // Ownership of the cached light: a probe's stored radiance includes
    // emissive spill gathered by the paths that fed it, so adding, breaking
    // or relighting an emissive block must invalidate every probe in its
    // influence radius - not just the probes of the edited chunk, which is
    // all markDirty covers. Zeroed probes re-accumulate at the full fresh
    // rate, so the field rebuilds immediately after the change.
    void invalidateLightProbes(int64_t ax, int64_t ay, int64_t az);
    size_t probeCacheSize() const { return probeCache.size(); }

    // ---- streaming / GPU sync
    void markGpuStale() { m_fullUpload=true; } // mirror was reallocated; CPU cache remains valid
    // rebuilds/uploads the window when dirty, else uploads pending edits.
    // stream=true keeps a slide's entering-chunk rebuild budgeted (~one
    // frame slice; the far-LOD proxies cover the gap through cellReady).
    // The default drains the stream queue fully, so tests and offline
    // renderers always see a complete window.
    void syncGPU(bool stream = false);
                      // only the chunks/pool slots touched since last call
    void buildDemo(); // demo structures around the spawn point (abs edits)
    // Void scenes disable procedural terrain generation: unseen chunks stay
    // empty instead of being generated, and the far-LOD terrain bands stay
    // off.  The flag is per World so the menu backdrop can stay populated
    // while a void game world is active.
    void setTerrainEnabled(bool on);
    bool terrainEnabled() const { return m_terrainEnabled; }

    // ---- OptiX backend support (rt_optix.cpp)
    // Rebuild the CPU-side window mirrors (large cells + subgrid pool + the
    // window-local sphere list); the hardware-RT backend re-meshes from them.
    void prepareWindow(); // CPU-only: safe for an inactive/loading World on a worker
    float preparationProgress() const {
        int n=winChunksX*winChunksY*winChunksZ;
        return n?float(m_preparedChunks.load(std::memory_order_relaxed))/n:0.f;
    }
    int windowChunkIndex(int wx, int wy, int wz) const;
    void windowChunkCoords(int slot, int& wx, int& wy, int& wz) const;
    int windowCellIndex(int x, int y, int z) const;
    const std::vector<int>& pendingMeshChunks() const { return m_pendingMesh; }
    // Slots whose mesh inputs changed independently of their voxel upload state
    // (e.g. a neighboring chunk face or a pool/LOD transition).
    const std::vector<int>& forcedMeshChunks() const { return m_forcedMesh; }
    // one band rebuild, queued for the background builder
    struct FarJob {
        int index = 0;                 // which band
        int64_t cx = 0, cy = 0, cz = 0; // the band's centre, in chunks
        int half = 0;                  // the band's half width, in chunks
        int cellBlocks = 8;
        bool sky = false, cube = false;
    };
    void setLOD(bool enabled, int startChunks, int farRadiusChunks);
    int chunkLODLevel(int slot) const;
    void setViewPosition(float3 position);
    // ---- fast-movement load policy
    // The streaming scheduler normally rebuilds entering chunks in
    // nearest-first order. While the view moves faster than the
    // high-speed threshold it only rebuilds chunks inside the camera
    // frustum and defers the rest; once the speed drops, the deferred
    // chunks are released and streamed in aggressively. These calls
    // are optional: without a frustum/velocity the old behaviour
    // (load everything) is kept.
    void setViewFrustum(float3 forward, float tanHalfFovY, float aspect);
    void setViewVelocity(float3 velocity);
    bool highSpeedStreaming() const { return m_highSpeed; }
    size_t deferredChunkLoads() const; // live parked slots
    size_t streamChunkLoads() const { return m_streamQueue.size(); }
    bool windowSlotLoaded(int slot) const {
        return slot >= 0 && slot < (int)m_slotNeedsLoad.size() &&
               !m_slotNeedsLoad[slot];
    }
    bool setLoaded(int64_t sx, int64_t sy, int64_t sz) const {
        return m_loadedSets.count(I64Key{sx, sy, sz}) != 0;
    }
    void markSetLoaded(int64_t sx, int64_t sy, int64_t sz) {
        m_loadedSets.insert(I64Key{sx, sy, sz});
    }
    bool lodEnabled() const { return m_lodEnabled; }
    bool viewChanged() const { return m_viewChanged; }
    void beginFarLOD(); // CPU-only prefetch; safe during background window preparation
    void waitFarLOD();
    // Prefetch the chunks just OUTSIDE the render window.
    //
    // The far-LOD grid covers the region beyond the render distance with
    // coarse proxies, but the real chunks are still built when the window
    // slides over them: the player walks into a proxy wall that turns into
    // terrain chunk by chunk. The loading screen runs this in the
    // background right after the window has been packed, so the terrain
    // next to the render distance is already there when the player walks
    // out of it.
    //
    // The prefetched chunks are a CACHE warm-up, not a part of the player's
    // world: they are not marked as explored, so the save does not grow
    // with the prefetch radius.
    void prefetchBeyondWindow(int radiusChunks, double budgetMs);
    float prefetchProgress() const {
        int total=m_prefetchTotal.load(std::memory_order_relaxed);
        if(total<=0)return 0.f;
        int done=m_prefetchDone.load(std::memory_order_relaxed);
        return done>=total?1.f:(float)done/(float)total;
    }
    float farBuildProgress() const; // 0..1 while the async far grid builds
    // coarse band only: the loading screen's blue LOD cube lights its cells
    // by coarse columns, so its sweep reads this, not the combined progress
    float farCoarseProgress() const;
    void tickFarLOD();              // non-blocking pump (loading screen)
    const FarLODData& farLOD() const { return m_far; }
    // the far grid is built, applied to the GPU and no rebuild is in flight.
    // The loading screen waits on THIS, not on a renderVersion delta: the
    // async build can land inside an earlier syncGPU() call, before any
    // baseline the loader could have captured.
    bool farLODReady() const {
        if (m_farFuture.valid()) return false;      // still building
        if (!m_lodEnabled) return true;             // nothing to wait for
        if (!m_terrainEnabled) return true;         // void scene: no far grid
        return m_far.size > 0 && !m_farDirty;
    }
    uint64_t renderVersion() const { return m_renderVersion; }
    size_t lastUploadedChunks() const { return m_lastUploadedChunks; }
    void refreshWindowSpheres() { rebuildWindowSpheres(); }
    const std::vector<int>& pendingChunks() const { return m_pendingChunks; }
    bool spheresDirty() const { return m_spheresDirty; }
    void clearPending() {
        m_pendingChunks.clear();
        m_pendingSlots.clear();
        m_pendingMesh.clear();
        m_forcedMesh.clear();
        m_spheresDirty = false;
    }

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
    std::vector<int> m_dirtyChunks;
    std::vector<int> m_pendingMesh;
    std::vector<int> m_forcedMesh;
    int      m_poolSlots = 0;         // host mirror size (slots)
    // per window slot: 1 = the fine sub-grids live in the pool (LOD0 ring),
    // 0 = the chunk renders from its meta proxies only
    std::vector<uint8_t> m_slotPool;
    std::vector<uint8_t> m_slotHasSub; // slot's winSubdiv may hold pool slots
    bool slotWantsPool(int slot) const;
    void refreshLODPools();          // promote/demote after a view chunk move
    void freeSlotPool(int slot);
    // ---- streaming window fill: entering chunks of a slide are cleared and
    // rebuilt a slice at a time; traceFar renders the far-LOD proxies for
    // the not-yet-built part (the cellReady bitmap), so a slide never
    // stalls the frame on terrain generation
    std::vector<int> m_streamQueue;  // window slots waiting for a rebuild
    std::vector<int> m_deferredQueue; // slots skipped while moving fast
    std::vector<uint8_t> m_slotNeedsLoad; // per slot: mirror is empty
    std::vector<uint8_t> m_slotDeferred;  // per slot: queued in deferred
    bool m_cellReadyOn = false;      // this world uploaded a readiness mask
    bool m_cellReadyDirty = true;    // queue membership changed since last upload
    bool m_streamSorted = false;     // queue ordered near-the-view first
    // view/camera state used by the fast-movement load policy
    float3 m_viewEye{0,0,0};         // exact eye, window-local
    float3 m_viewForward{0,0,-1};
    float3 m_viewRight{1,0,0};
    float3 m_viewUp{0,1,0};
    float  m_viewTanHalfFovY = 0.7f;
    float  m_viewAspect = 16.f/9.f;
    bool   m_viewFrustumValid = false;
    float3 m_viewVelocity{0,0,0};
    bool   m_highSpeed = false;
    bool   m_catchUp = false;
    bool   m_deferredPromotePending = false; // view turned while fast
    void releaseDeferredLoads();
    void promoteVisibleDeferred();
    void compactDeferredQueue();
    bool slotVisible(int slot) const;
    bool slotShouldStrongLoad(int slot) const;
    void clearWindowSlot(int slot);  // empty mirror + freed pool + dark probes
    void streamWindow(float budgetMs, bool forceAll = false);// rebuild queued slots within a budget
    // (re)upload or clear the readiness mask; forceReplace on a world switch
    void updateCellReady(bool forceReplace = false);
    std::atomic<int> m_preparedChunks{0};
    std::atomic<int> m_prefetchTotal{0};
    std::atomic<int> m_prefetchDone{0};
    // The pool boundary (World::refreshLODPools) is a cube shell around the
    // view. The view position and the LOD settings of the last scan are
    // remembered, so a scan that cannot change anything is skipped and a
    // scan that can only change the shell only walks the shell.
    int64_t m_poolViewX=INT64_MIN,m_poolViewY=INT64_MIN,m_poolViewZ=INT64_MIN;
    int  m_poolLodStart=-1;
    bool m_poolLodEnabled=false;
    void updatePoolState(int slot);
    Chunk* prefetchChunk(int64_t cx,int64_t cy,int64_t cz);
    // true when the chunk is known to hold no material at all: cached
    // empty, empty saved snapshot, void world, or a guaranteed-empty
    // procedural band. Loads the owning set once so saved content is
    // never mistaken for procedural air.
    bool chunkIsKnownEmpty(int64_t cx,int64_t cy,int64_t cz);
    float3 m_pendingGpuShift{};
    bool m_packed = false;
    int64_t m_packedCX = 0, m_packedCY = 0, m_packedCZ = 0;
    bool m_fullUpload = true;
    std::string m_sceneDirectory;
public:
    const std::string& sceneDirectory() const { return m_sceneDirectory; }
private:
    float3 m_viewPosition{};
    bool m_viewChanged=false,m_viewSpecified=false;
    // the window origin at the time m_viewPosition was last set. A slide has
    // to re-frame a stored view into the new window only when its caller has
    // not already done so (setViewPosition called after the winCX change):
    // re-framing twice anchors the LOD ring a full slide away from the eye.
    int64_t m_viewWinCX=INT64_MIN,m_viewWinCY=INT64_MIN,m_viewWinCZ=INT64_MIN;
    bool m_lodEnabled = false;
    bool m_terrainEnabled = true;
    int m_lodStart = 12, m_farRadius = 96;
    bool m_farDirty = true;
    bool m_farRefreshOnSlide = false;
    FarLODData m_far;
    std::future<std::vector<std::pair<int,FarBand>>> m_farFuture;
    int64_t m_requestedCX = 0, m_requestedCY = 0, m_requestedCZ = 0;
    uint64_t m_renderVersion = 0;
    size_t m_lastUploadedChunks = 0;
    void markDirty(int wci);
    void buildMeta(int slot, const Chunk* c);
    void updateFarLOD(bool wait = false);
    void overlayFarEdits();
    std::vector<int> m_pendingChunks; // window chunk indices to upload
    std::vector<int> m_pendingSlots;  // pool slots to upload
    bool             m_spheresDirty = true;

    // ---- irradiance probes (stable light)
    std::vector<float4> winProbes;    // window mirror: winChunks^3 * PROBES_PER_CHUNK float4
    std::unordered_map<I64Key, std::array<float4, PROBES_PER_CHUNK>, I64Hash> probeCache;
    std::vector<int>  m_pendingProbeSlots;
    std::vector<int>  m_pendingProbeClear; // slots whose GPU probes must be zeroed
    std::vector<uint8_t> m_probeInvalid;   // host probe slot is stale (cleared/deferred)
    bool              m_probesUploaded = false;
    // the host probe mirror fits the budget (see PROBE_MIRROR_BUDGET in
    // world.cpp); oversized windows run the GI fully fresh instead
    bool              m_probesEnabled = true;
    bool              m_transientWrites = false;
    std::deque<WorldEdit> m_edits;   // the recent permanent edits
    void recordEdit(int64_t x, int64_t y, int64_t z, int span);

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

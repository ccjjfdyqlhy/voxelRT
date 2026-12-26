#include "world.h"
#include "savegame.h"
#include "terrain.h"
#include "terrain_pool.h"
#include "materials.h"        // matIsEmissive: cached-light ownership
#include "rt3/rt3_backend.h"
#include <cmath>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <chrono>
#include <thread>

// ------------------------------------------------------------------ helpers
namespace {

struct PrepareBreakdown {
    bool enabled = false;
    double ensureMs = 0.0, saveLoadMs = 0.0, generateMs = 0.0, buildMetaMs = 0.0;
    uint64_t cacheHits = 0, cacheMisses = 0, saveLoads = 0, generated = 0, metaBuilds = 0;
};
static PrepareBreakdown g_prepareBreakdown;

inline int64_t floorDiv(int64_t v, int64_t d) {
    return v >= 0 ? v / d : -(((-v) + d - 1) / d);
}
inline int64_t floorMod(int64_t v, int64_t d) {
    int64_t r = v % d;
    return r < 0 ? r + d : r;
}

} // namespace

Chunk::Chunk() {
    std::memset(cells, 0, sizeof(cells));
    for (int i = 0; i < CHUNK_CELLS; ++i) subdiv[i] = -1;
}

int Chunk::allocSlot() {
    int s;
    if (!subFree.empty()) {
        s = subFree.back();
        subFree.pop_back();
        std::memset(&sub[(size_t)s * SUB_CELLS], 0, SUB_CELLS);
    } else {
        s = (int)(sub.size() / SUB_CELLS);
        sub.resize(sub.size() + SUB_CELLS, 0);
    }
    return s;
}

void Chunk::freeSlot(int s) { subFree.push_back(s); }

bool Chunk::isEmpty() const {
    for (int i = 0; i < CHUNK_CELLS; ++i)
        if (cells[i] != MAT_EMPTY) return false;
    return true;
}

// High-speed streaming policy. Normal walking/flying keeps loading
// every chunk in the window; faster motion (free fall, fast flight)
// only uploads chunks the camera can actually see and parks the
// rest until the speed drops again.
constexpr float STREAM_HIGH_SPEED_ENTER = 16.f; // blocks/s
constexpr float STREAM_HIGH_SPEED_EXIT  = 10.f; // hysteresis
constexpr float STREAM_FAST_BUDGET_MS   = 1.5f;
constexpr float STREAM_CATCHUP_BUDGET_MS= 4.f;
constexpr float STREAM_NORMAL_BUDGET_MS = 5.f;

uint8_t Chunk::smallAt(int slx, int sly, int slz) const {
    int ci = ((slz >> 3) * CHUNK + (sly >> 3)) * CHUNK + (slx >> 3);
    uint8_t m = cells[ci];
    if (m != MAT_SUBDIV) return m;
    int slot = subdiv[ci];
    if (slot < 0) return MAT_EMPTY;
    return sub[(size_t)slot * SUB_CELLS +
               ((slz & 7) * SUB_SCALE + (sly & 7)) * SUB_SCALE + (slx & 7)];
}

bool Chunk::setSmall(int slx, int sly, int slz, uint8_t m) {
    int ci = ((slz >> 3) * CHUNK + (sly >> 3)) * CHUNK + (slx >> 3);
    if (cells[ci] != MAT_SUBDIV) {
        if (cells[ci] != MAT_EMPTY) return false; // solid large block
        if (m == MAT_EMPTY) return true;          // already empty, nothing to do
        int slot = allocSlot();
        cells[ci] = MAT_SUBDIV;
        subdiv[ci] = slot;
    }
    sub[(size_t)subdiv[ci] * SUB_CELLS +
        ((slz & 7) * SUB_SCALE + (sly & 7)) * SUB_SCALE + (slx & 7)] = m;
    // auto-cleanup: a fully emptied sub-grid reverts to a plain empty cell,
    // recycling the pool slot and allowing large-block placement here again
    if (m == MAT_EMPTY) {
        const uint8_t* g = &sub[(size_t)subdiv[ci] * SUB_CELLS];
        bool any = false;
        for (int i = 0; i < SUB_CELLS; ++i)
            if (g[i] != MAT_EMPTY) { any = true; break; }
        if (!any) {
            freeSlot(subdiv[ci]);
            subdiv[ci] = -1;
            cells[ci] = MAT_EMPTY;
        }
    }
    return true;
}

bool Chunk::setLargeCell(int lx, int ly, int lz, uint8_t m) {
    int ci = (lz * CHUNK + ly) * CHUNK + lx;
    if (cells[ci] == MAT_SUBDIV && subdiv[ci] >= 0) {
        freeSlot(subdiv[ci]);
        subdiv[ci] = -1;
    }
    cells[ci] = m;
    return true;
}

bool Chunk::setSubdivCell(int lx, int ly, int lz, const uint8_t* data) {
    int ci = (lz * CHUNK + ly) * CHUNK + lx;
    if (cells[ci] == MAT_SUBDIV && subdiv[ci] >= 0) {
        freeSlot(subdiv[ci]);
        subdiv[ci] = -1;
    }
    bool any = false;
    for (int i = 0; i < SUB_CELLS; ++i)
        if (data[i] != MAT_EMPTY) { any = true; break; }
    if (!any) {
        cells[ci] = MAT_EMPTY;
        return true;
    }
    int slot = allocSlot();
    cells[ci] = MAT_SUBDIV;
    subdiv[ci] = slot;
    std::memcpy(&sub[(size_t)slot * SUB_CELLS], data, SUB_CELLS);
    return true;
}

// ------------------------------------------------------------------ world
// Terrain generation now lives in terrain.cpp (realistic terrain system).

World::~World() {
    cancelPendingGeneration();
}

void World::cancelPendingGeneration() {
    for (auto& pg : m_pendingGen) {
        if (pg.job) pg.job->cancel.store(true, std::memory_order_relaxed);
    }
    m_pendingGen.clear();
    std::fill(m_slotGenPending.begin(), m_slotGenPending.end(), 0);
    ++m_genEpoch;
}

void World::cancelPendingForSlot(int slot) {
    if (slot < 0 || slot >= (int)m_slotGenPending.size() || !m_slotGenPending[slot])
        return;
    for (size_t i = 0; i < m_pendingGen.size();) {
        if (m_pendingGen[i].slot == slot) {
            if (m_pendingGen[i].job)
                m_pendingGen[i].job->cancel.store(true, std::memory_order_relaxed);
            m_pendingGen[i] = std::move(m_pendingGen.back());
            m_pendingGen.pop_back();
        } else {
            ++i;
        }
    }
    m_slotGenPending[slot] = 0;
}

void World::cacheGeneratedChunk(int64_t cx, int64_t cy, int64_t cz,
                                std::unique_ptr<Chunk>&& ch) {
    if (!ch || findChunk(cx, cy, cz)) return;
    ch->procedural = true;
    Chunk* p = ch.get();
    m_cache.emplace(I64Key{cx, cy, cz}, std::move(ch));
    if (!p->isEmpty()) {
        touchedSets.insert(I64Key{floorDiv(cx, SET_CHUNKS),
                                  floorDiv(cy, SET_CHUNKS),
                                  floorDiv(cz, SET_CHUNKS)});
    }
}

void World::init() {
    cancelPendingGeneration();
    if (m_farFuture.valid()) m_farFuture.wait();
    m_farFuture = {}; m_far = {}; m_farDirty = true; m_farRefreshOnSlide = false;
    m_sceneDirectory=save_scene_directory();m_viewPosition=f3(winChunksX*CHUNK*.5f,winChunksY*CHUNK*.5f,winChunksZ*CHUNK*.5f);m_viewChanged=false;m_viewSpecified=false;
    m_packed = false; m_fullUpload = true;
    m_preparedChunks.store(0,std::memory_order_relaxed);
    m_pendingGpuShift=f3(0,0,0);
    ringX = ringY = ringZ = 0;
    m_dirtyChunks.clear(); m_pendingMesh.clear(); m_forcedMesh.clear();
    // host GPU-mirror buffers are sized for the CURRENT window (they grow
    // with the render distance; the 128-chunk max is not pre-allocated)
    size_t cells = (size_t)winChunksX * winChunksY * winChunksZ * CHUNK_CELLS;
    winMeta.assign(cells / CHUNK_CELLS, ChunkMeta{});
    m_slotPool.assign(cells / CHUNK_CELLS, 1);
    m_slotHasSub.assign(cells / CHUNK_CELLS, 0);
    m_windowCloudChunks = 0;
    m_cloudMirrorDirty = true;
    m_slotNeedsLoad.assign(cells / CHUNK_CELLS, 0);
    m_slotDeferred.assign(cells / CHUNK_CELLS, 0);
    m_slotGenPending.assign(cells / CHUNK_CELLS, 0);
    m_probeInvalid.assign(cells / CHUNK_CELLS, 0);
    m_streamQueue.clear(); m_deferredQueue.clear();
    m_streamSorted=false; m_highSpeed=false; m_catchUp=false; m_cellReadyDirty=true;
    winLarge.assign(cells, MAT_EMPTY);
    winSubdiv.assign(cells, -1);
    // The probe mirror is one float4 per large block: bounded so an extreme
    // render distance cannot exhaust host memory. Over the budget the cache
    // is disabled wholesale (the GI then runs fully fresh, like the switch).
    {
        size_t chunkCount = cells / CHUNK_CELLS;
        // The mirror is one float4 per large block; the slide-persistence
        // cache adds up to PROBE_CACHE_MAX more chunks, each with per-node
        // heap overhead. Keep the mirror itself within 256 MB so the mirror
        // plus its cache stay well inside the old 512 MB envelope.
        constexpr size_t PROBE_MIRROR_BUDGET = (size_t)256 << 20; // 256 MB
        m_probesEnabled = chunkCount * PROBES_PER_CHUNK * sizeof(float4)
                          <= PROBE_MIRROR_BUDGET;
        if (m_probesEnabled)
            winProbes.assign(chunkCount * PROBES_PER_CHUNK,
                             float4{0.f, 0.f, 0.f, 0.f});
        else {
            winProbes.clear(); winProbes.shrink_to_fit();
            probeCache.clear();
            fprintf(stderr, "world: %lld-chunk window exceeds the probe-cache "
                            "budget; the stable-light cache is disabled\n",
                    (long long)chunkCount);
        }
    }
    // A new scene must not inherit the previous world's stable-light cache,
    // fluid sources, slide queue or pending probe writes.
    probeCache.clear();
    m_pendingProbeSlots.clear();
    m_pendingProbeClear.clear();
    m_streamQueue.clear();
    waterSources.clear();
    m_probesUploaded = false;
    m_poolSlots = rt_pool_slots();
    winPool.assign((size_t)m_poolSlots * SUB_CELLS, MAT_EMPTY);
    winSubMask.assign((size_t)m_poolSlots, 0);
    winPoolFree.clear();
    winPoolNum = 0;
    winSpheres.clear();
    volEntities.clear();
    nextVolEntityId = 1;
    m_volDirty = true;
    windowDirty = true;
    m_pendingChunks.clear();
    m_pendingSlots.clear();
    m_spheresDirty = true;
    m_volDirty = true;
    spheres.clear();
    m_cache.clear();
    m_loadedSets.clear();
    touchedSets.clear();
    m_lastChunk = nullptr;
    winCX = winCY = winCZ = 0;
    // the pool boundary is unknown again: the next scan walks the window
    m_poolViewX=m_poolViewY=m_poolViewZ=INT64_MIN;
    m_poolLodStart=-1;m_poolLodEnabled=false;
    m_prefetchTotal.store(0,std::memory_order_relaxed);
    m_prefetchDone.store(0,std::memory_order_relaxed);
    m_slotNeedsLoad.assign(winMeta.size(),0);
    m_slotDeferred.assign(winMeta.size(),0);
    m_slotGenPending.assign(winMeta.size(),0);
    m_deferredQueue.clear();
    m_highSpeed=false;m_visibleOnly=false;m_catchUp=false;m_viewFrustumValid=false;m_deferredPromotePending=false;
    m_cellReadyDirty=true;
    m_viewVelocity=f3(0,0,0);m_viewEye=m_viewPosition;
    m_viewForward=f3(0,0,-1);m_viewRight=f3(1,0,0);m_viewUp=f3(0,1,0);
    m_viewTanHalfFovY=0.7f;m_viewAspect=16.f/9.f;
}

// Release the world's memory. The chunk cache (with its sub-grids), the
// window mirrors, the probe cache and the far-LOD bands are the big ones:
// a menu backdrop that is not on screen must not hold a second copy of
// them next to the game world's.
void World::unload() {
    cancelPendingGeneration();
    if (m_farFuture.valid()) m_farFuture.wait();
    m_farFuture = {};
    m_far = FarLODData{};
    m_farDirty = true;
    m_farRefreshOnSlide = false;
    m_cache.clear();                  // the visited chunks and their sub-grids
    m_loadedSets.clear();
    touchedSets.clear();
    m_dirtyChunks.clear();
    m_pendingChunks.clear();
    m_pendingSlots.clear();
    m_pendingMesh.clear();
    m_forcedMesh.clear();
    m_streamQueue.clear();
    m_slotPool.clear(); m_slotPool.shrink_to_fit();
    m_slotHasSub.clear(); m_slotHasSub.shrink_to_fit();
    winMeta.clear(); winMeta.shrink_to_fit();
    winLarge.clear(); winLarge.shrink_to_fit();
    winSubdiv.clear(); winSubdiv.shrink_to_fit();
    winPool.clear(); winPool.shrink_to_fit();
    winSubMask.clear(); winSubMask.shrink_to_fit();
    winProbes.clear(); winProbes.shrink_to_fit();
    probeCache.clear();
    m_pendingProbeSlots.clear();
    m_pendingProbeClear.clear();
    winSpheres.clear();
    spheres.clear();
    volEntities.clear();
    nextVolEntityId = 1;
    m_volDirty = true;
    waterSources.clear();
    m_edits.clear();
    m_lastChunk = nullptr;
    m_cellReadyOn = false;
    m_cellReadyDirty = true;
    m_probesUploaded = false;
    windowDirty = true;
    m_fullUpload = true;
    m_poolViewX=m_poolViewY=m_poolViewZ=INT64_MIN;
    m_poolLodStart=-1;m_poolLodEnabled=false;
    m_prefetchTotal.store(0,std::memory_order_relaxed);
    m_prefetchDone.store(0,std::memory_order_relaxed);
    m_slotNeedsLoad.clear();m_slotDeferred.clear();m_slotGenPending.clear();m_probeInvalid.clear();m_deferredQueue.clear();
    m_windowCloudChunks = 0;
    m_cloudMirrorDirty = true;
    m_highSpeed=false;m_visibleOnly=false;m_catchUp=false;m_viewFrustumValid=false;
    m_viewVelocity=f3(0,0,0);m_viewForward=f3(0,0,-1);
    m_viewRight=f3(1,0,0);m_viewUp=f3(0,1,0);
}

static bool clampWindowDimsBudget(int& cx, int& cy, int& cz,
                                  int* oxOut = nullptr, int* oyOut = nullptr,
                                  int* ozOut = nullptr,
                                  uint64_t* productOut = nullptr) {
    const uint64_t product = (uint64_t)cx * (uint64_t)cy * (uint64_t)cz;
    if (product <= MAX_WINDOW_CHUNKS) return false;
    if (oxOut) *oxOut = cx;
    if (oyOut) *oyOut = cy;
    if (ozOut) *ozOut = cz;
    if (productOut) *productOut = product;
    // Scale all axes by the cube root of the budget, then trim the largest
    // axis until the rounded product fits. Keeping the aspect ratio lets a
    // wide scene window stay wide while bounding total memory.
    double scale = cbrt((double)MAX_WINDOW_CHUNKS / (double)product);
    cx = std::max(1, (int)floor((double)cx * scale));
    cy = std::max(1, (int)floor((double)cy * scale));
    cz = std::max(1, (int)floor((double)cz * scale));
    auto prod = [&]() -> uint64_t {
        return (uint64_t)cx * (uint64_t)cy * (uint64_t)cz;
    };
    while (prod() > MAX_WINDOW_CHUNKS) {
        if (cx >= cy && cx >= cz && cx > 1) --cx;
        else if (cy >= cx && cy >= cz && cy > 1) --cy;
        else if (cz > 1) --cz;
        else break;
    }
    return true;
}

void World::setWindowChunks(int c) {
    if (c < 8) c = 8;
    if (c > MAX_CHUNKS_XZ) c = MAX_CHUNKS_XZ;
    const int requested = c;
    while (c > 1 && (uint64_t)c * (uint64_t)c * (uint64_t)c > MAX_WINDOW_CHUNKS) --c;
    if (c < 8) c = 8;
    if (c == winChunksX && c == winChunksY && c == winChunksZ) return;
    if (requested != c)
        fprintf(stderr, "world: %d-chunk cubic window exceeds budget %llu chunks; clamped to %d\n",
                requested, (unsigned long long)MAX_WINDOW_CHUNKS, c);
    cancelPendingGeneration();
    if(!m_viewSpecified)m_viewPosition=f3(c*CHUNK*.5f,c*CHUNK*.5f,c*CHUNK*.5f);
    winChunksX = winChunksY = winChunksZ = c; // cubic: Y follows X/Z
    size_t cells = (size_t)c * c * c * CHUNK_CELLS;
    winMeta.assign(cells / CHUNK_CELLS, ChunkMeta{});
    m_slotPool.assign(cells / CHUNK_CELLS, 1);
    m_slotHasSub.assign(cells / CHUNK_CELLS, 0);
    m_windowCloudChunks = 0;
    m_cloudMirrorDirty = true;
    m_slotNeedsLoad.assign(cells / CHUNK_CELLS, 0);
    m_slotDeferred.assign(cells / CHUNK_CELLS, 0);
    m_slotGenPending.assign(cells / CHUNK_CELLS, 0);
    m_probeInvalid.assign(cells / CHUNK_CELLS, 0);
    m_streamQueue.clear(); m_deferredQueue.clear();
    m_streamSorted=false; m_highSpeed=false; m_catchUp=false; m_cellReadyDirty=true;
    winLarge.assign(cells, MAT_EMPTY);   // runtime-sized window buffers
    winSubdiv.assign(cells, -1);
    // The probe mirror is one float4 per large block: bounded so an extreme
    // render distance cannot exhaust host memory. Over the budget the cache
    // is disabled wholesale (the GI then runs fully fresh, like the switch).
    {
        size_t chunkCount = cells / CHUNK_CELLS;
        // The mirror is one float4 per large block; the slide-persistence
        // cache adds up to PROBE_CACHE_MAX more chunks, each with per-node
        // heap overhead. Keep the mirror itself within 256 MB so the mirror
        // plus its cache stay well inside the old 512 MB envelope.
        constexpr size_t PROBE_MIRROR_BUDGET = (size_t)256 << 20; // 256 MB
        m_probesEnabled = chunkCount * PROBES_PER_CHUNK * sizeof(float4)
                          <= PROBE_MIRROR_BUDGET;
        if (m_probesEnabled)
            winProbes.assign(chunkCount * PROBES_PER_CHUNK,
                             float4{0.f, 0.f, 0.f, 0.f});
        else {
            winProbes.clear(); winProbes.shrink_to_fit();
            probeCache.clear();
            fprintf(stderr, "world: %lld-chunk window exceeds the probe-cache "
                            "budget; the stable-light cache is disabled\n",
                    (long long)chunkCount);
        }
    }
    if (m_poolSlots != rt_pool_slots()) { // the pool setting changed meanwhile
        m_poolSlots = rt_pool_slots();
        winPool.assign((size_t)m_poolSlots * SUB_CELLS, MAT_EMPTY);
        winSubMask.assign((size_t)m_poolSlots, 0);
    }
    m_probesUploaded = false;
    windowDirty = true;
    m_packed = false; m_fullUpload = true;
    m_preparedChunks.store(0,std::memory_order_relaxed);
    m_pendingGpuShift=f3(0,0,0);
    ringX = ringY = ringZ = 0;
    m_dirtyChunks.clear(); m_pendingMesh.clear(); m_forcedMesh.clear();
}

void World::setWindowChunks3(int cx, int cy, int cz) {
    if (cx < 1) cx = 1;
    if (cy < 1) cy = 1;
    if (cz < 1) cz = 1;
    if (cx > MAX_CHUNKS_XZ) cx = MAX_CHUNKS_XZ;
    if (cy > MAX_CHUNKS_XZ) cy = MAX_CHUNKS_XZ;
    if (cz > MAX_CHUNKS_XZ) cz = MAX_CHUNKS_XZ;
    int ox = 0, oy = 0, oz = 0;
    uint64_t originalChunks = 0;
    const bool clamped = clampWindowDimsBudget(cx, cy, cz, &ox, &oy, &oz, &originalChunks);
    if (cx == winChunksX && cy == winChunksY && cz == winChunksZ) return;
    if (clamped)
        fprintf(stderr, "world: window %dx%dx%d (%llu chunks) exceeds budget %llu; "
                        "clamped to %dx%dx%d (%llu chunks)\n",
                ox, oy, oz, (unsigned long long)originalChunks,
                (unsigned long long)MAX_WINDOW_CHUNKS,
                cx, cy, cz,
                (unsigned long long)((uint64_t)cx * cy * cz));
    cancelPendingGeneration();
    if (!m_viewSpecified)
        m_viewPosition = f3(cx * CHUNK * .5f, cy * CHUNK * .5f, cz * CHUNK * .5f);
    winChunksX = cx; winChunksY = cy; winChunksZ = cz;
    size_t cells = (size_t)cx * cy * cz * CHUNK_CELLS;
    winMeta.assign(cells / CHUNK_CELLS, ChunkMeta{});
    m_slotPool.assign(cells / CHUNK_CELLS, 1);
    m_slotHasSub.assign(cells / CHUNK_CELLS, 0);
    m_windowCloudChunks = 0;
    m_cloudMirrorDirty = true;
    m_slotNeedsLoad.assign(cells / CHUNK_CELLS, 0);
    m_slotDeferred.assign(cells / CHUNK_CELLS, 0);
    m_slotGenPending.assign(cells / CHUNK_CELLS, 0);
    m_probeInvalid.assign(cells / CHUNK_CELLS, 0);
    m_streamQueue.clear(); m_deferredQueue.clear();
    m_streamSorted=false; m_highSpeed=false; m_catchUp=false; m_cellReadyDirty=true;
    winLarge.assign(cells, MAT_EMPTY);
    winSubdiv.assign(cells, -1);
    {
        size_t chunkCount = cells / CHUNK_CELLS;
        constexpr size_t PROBE_MIRROR_BUDGET = (size_t)256 << 20;
        m_probesEnabled = chunkCount * PROBES_PER_CHUNK * sizeof(float4)
                          <= PROBE_MIRROR_BUDGET;
        if (m_probesEnabled)
            winProbes.assign(chunkCount * PROBES_PER_CHUNK,
                             float4{0.f, 0.f, 0.f, 0.f});
        else {
            winProbes.clear(); winProbes.shrink_to_fit();
            probeCache.clear();
            fprintf(stderr, "world: %lld-chunk window exceeds the probe-cache "
                            "budget; the stable-light cache is disabled\n",
                    (long long)chunkCount);
        }
    }
    if (m_poolSlots != rt_pool_slots()) {
        m_poolSlots = rt_pool_slots();
        winPool.assign((size_t)m_poolSlots * SUB_CELLS, MAT_EMPTY);
        winSubMask.assign((size_t)m_poolSlots, 0);
    }
    m_probesUploaded = false;
    windowDirty = true;
    m_packed = false; m_fullUpload = true;
    m_preparedChunks.store(0, std::memory_order_relaxed);
    m_pendingGpuShift = f3(0, 0, 0);
    ringX = ringY = ringZ = 0;
    m_dirtyChunks.clear(); m_pendingMesh.clear(); m_forcedMesh.clear();
}

// Resize the host side of the sub-grid pool (the device side reallocates
// inside rt_set_pool_slots). Everything in flight is dropped: the caller
// follows with a full window rebuild through windowDirty.
void World::setPoolSlots(int slots) {
    if (slots < 1024) slots = 1024;
    if (slots > MAX_SUBDIV_CAP) slots = MAX_SUBDIV_CAP;
    rt_set_pool_slots(slots);
    if (m_poolSlots == rt_pool_slots()) return;
    m_poolSlots = rt_pool_slots();
    winPool.assign((size_t)m_poolSlots * SUB_CELLS, MAT_EMPTY);
    winSubMask.assign((size_t)m_poolSlots, 0);
    winPoolFree.clear();
    winPoolNum = 0;
    std::fill(winSubdiv.begin(), winSubdiv.end(), -1);
    m_slotHasSub.assign(m_slotHasSub.size(),0);
    windowDirty = true;
    m_fullUpload = true;
}

// ------------------------------------------------------------------ cache
Chunk* World::findChunk(int64_t cx, int64_t cy, int64_t cz) {
    auto it = m_cache.find(I64Key{cx, cy, cz});
    return it == m_cache.end() ? nullptr : it->second.get();
}

void World::insertChunk(int64_t cx, int64_t cy, int64_t cz,
                        std::unique_ptr<Chunk> ch) {
    m_cache.emplace(I64Key{cx, cy, cz}, std::move(ch)); // keeps existing entry
}

Chunk* World::ensureChunk(int64_t cx, int64_t cy, int64_t cz) {
    const auto begin = g_prepareBreakdown.enabled ? std::chrono::steady_clock::now()
                                                   : std::chrono::steady_clock::time_point{};
    if (Chunk* c = findChunk(cx, cy, cz)) {
        if (g_prepareBreakdown.enabled) {
            ++g_prepareBreakdown.cacheHits;
            g_prepareBreakdown.ensureMs += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        }
        return c;
    }
    if (g_prepareBreakdown.enabled) ++g_prepareBreakdown.cacheMisses;
    int64_t sx = floorDiv(cx, SET_CHUNKS), sy = floorDiv(cy, SET_CHUNKS),
            sz = floorDiv(cz, SET_CHUNKS);
    I64Key set{sx, sy, sz};
    if (!m_loadedSets.count(set)) {
        // first access to this set: pull its save file into the cache (if any)
        m_loadedSets.insert(set);
        const auto loadBegin = std::chrono::steady_clock::now();
        save_set_load_into(*this, sx, sy, sz);
        if (g_prepareBreakdown.enabled) {
            ++g_prepareBreakdown.saveLoads;
            g_prepareBreakdown.saveLoadMs += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-loadBegin).count();
        }
        if (Chunk* c = findChunk(cx, cy, cz)) {
            if (g_prepareBreakdown.enabled) g_prepareBreakdown.ensureMs += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
            return c;
        }
    }
    auto ch = std::make_unique<Chunk>();
    if (m_terrainEnabled) {
        ch->procedural = true;
        // Entirely empty vertical bands are free: do not spend a generator
        // call on them and do not mark them as explored (saving empty air
        // chunks is what inflated both loads and save files).
        if (!terrainChunkGuaranteedEmpty(cx, cy, cz)) {
            const auto genBegin = std::chrono::steady_clock::now();
            terrainGenerateChunk(cx, cy, cz, *ch);
            if (g_prepareBreakdown.enabled) {
                ++g_prepareBreakdown.generated;
                g_prepareBreakdown.generateMs += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-genBegin).count();
            }
        }
        // Only chunks that actually carry something need to be persisted.
        // A player edit sets touchedSets separately in set*Abs().
        if (!ch->isEmpty()) touchedSets.insert(set);
    }
    Chunk* p = ch.get();
    m_cache.emplace(I64Key{cx, cy, cz}, std::move(ch));
    if (g_prepareBreakdown.enabled) g_prepareBreakdown.ensureMs += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    return p;
}

void World::setTerrainEnabled(bool on) {
    if (m_terrainEnabled == on) return;
    m_terrainEnabled = on;
    m_farDirty = true;
    if (!on && m_far.size) {
        m_far = FarLODData{};
        rt_upload_far(nullptr, 0, 0.f);
    }
}

// ------------------------------------------------------------------ reads
// (Y is unbounded like X/Z: local coords are converted through the window
// origin and chunks generate on demand)
uint8_t World::largeAtLocal(int x, int y, int z) {
    int64_t ax = originBlockX() + x, ay = originBlockY() + y,
            az = originBlockZ() + z;
    int64_t cx = floorDiv(ax, CHUNK), cy = floorDiv(ay, CHUNK),
            cz = floorDiv(az, CHUNK);
    const Chunk* c = ensureChunk(cx, cy, cz);
    return c->cells[((int)floorMod(az, CHUNK) * CHUNK +
                     (int)floorMod(ay, CHUNK)) * CHUNK +
                    (int)floorMod(ax, CHUNK)];
}

const uint8_t* World::subGridAtLocal(int x, int y, int z) {
    int64_t ax = originBlockX() + x, ay = originBlockY() + y,
            az = originBlockZ() + z;
    int64_t cx = floorDiv(ax, CHUNK), cy = floorDiv(ay, CHUNK),
            cz = floorDiv(az, CHUNK);
    const Chunk* c = ensureChunk(cx, cy, cz);
    int ci = ((int)floorMod(az, CHUNK) * CHUNK + (int)floorMod(ay, CHUNK)) *
             CHUNK + (int)floorMod(ax, CHUNK);
    if (c->cells[ci] != MAT_SUBDIV || c->subdiv[ci] < 0) return nullptr;
    return &c->sub[(size_t)c->subdiv[ci] * SUB_CELLS];
}

bool World::largeCellEmpty(int x, int y, int z) {
    uint8_t m = largeAtLocal(x, y, z);
    if (m == MAT_EMPTY) return true;
    if (m != MAT_SUBDIV) return false;
    const uint8_t* sub = subGridAtLocal(x, y, z);
    if (!sub) return true;
    for (int i = 0; i < SUB_CELLS; ++i)
        if (sub[i] != MAT_EMPTY) return false;
    return true;
}

bool World::smallRegionEmpty(int sx, int sy, int sz, int span) {
    for (int z = 0; z < span; ++z)
        for (int y = 0; y < span; ++y)
            for (int x = 0; x < span; ++x)
                if (voxelAtSmall(sx + x, sy + y, sz + z) != MAT_EMPTY)
                    return false;
    return true;
}

uint8_t World::voxelAtSmall(int sx, int sy, int sz) {
    int64_t asx = originBlockX() * SUB_SCALE + sx;
    int64_t asy = originBlockY() * SUB_SCALE + sy;
    int64_t asz = originBlockZ() * SUB_SCALE + sz;
    int64_t cx = floorDiv(asx, CHUNK * SUB_SCALE);
    int64_t cy = floorDiv(asy, CHUNK * SUB_SCALE);
    int64_t cz = floorDiv(asz, CHUNK * SUB_SCALE);
    const Chunk* c;
    if (m_lastChunk && cx == m_lastCX && cy == m_lastCY && cz == m_lastCZ) {
        c = m_lastChunk;
    } else {
        c = ensureChunk(cx, cy, cz);
        m_lastChunk = c; m_lastCX = cx; m_lastCY = cy; m_lastCZ = cz;
    }
    return c->smallAt((int)floorMod(asx, CHUNK * SUB_SCALE),
                      (int)floorMod(asy, CHUNK * SUB_SCALE),
                      (int)floorMod(asz, CHUNK * SUB_SCALE));
}

// ------------------------------------------------------------------ edits
// The edit log is a bounded ring: the fluid simulation drains it every
// tick, so it only has to survive one frame of play.
void World::recordEdit(int64_t x, int64_t y, int64_t z, int span) {
    constexpr size_t MAX_EDITS = 4096;
    if (m_edits.size() >= MAX_EDITS) m_edits.pop_front();
    m_edits.push_back(WorldEdit{x, y, z, span});
}

bool World::setLargeAbs(int64_t x, int64_t y, int64_t z, uint8_t m) {
    int64_t cx = floorDiv(x, CHUNK), cy = floorDiv(y, CHUNK),
            cz = floorDiv(z, CHUNK);
    Chunk* c = ensureChunk(cx, cy, cz);
    int li = ((int)floorMod(z, CHUNK) * CHUNK + (int)floorMod(y, CHUNK)) * CHUNK
             + (int)floorMod(x, CHUNK);
    uint8_t old = c->cells[li];
    if (old == MAT_CLOUD || m == MAT_CLOUD) m_cloudMirrorDirty = true;
    c->setLargeCell((int)floorMod(x, CHUNK), (int)floorMod(y, CHUNK),
                    (int)floorMod(z, CHUNK), m);
    // a light appeared, vanished or changed: the probes whose paths fed on
    // it must re-accumulate (see invalidateLightProbes)
    if (m != old && (matIsEmissive(m) || matIsEmissive(old)))
        invalidateLightProbes(x, y, z);
    c->dirty = true;
    if (!m_transientWrites) {
        touchedSets.insert(I64Key{floorDiv(cx, SET_CHUNKS), floorDiv(cy, SET_CHUNKS),
                                  floorDiv(cz, SET_CHUNKS)});
        // the edit log: the fluid simulation watches it (a change next to a
        // settled pool starts it flowing again)
        recordEdit(x * SUB_SCALE, y * SUB_SCALE, z * SUB_SCALE, SUB_SCALE);
    }
    // refresh the GPU window if this chunk is currently visible
    int64_t wx = cx - winCX, wy = cy - winCY, wz = cz - winCZ;
    if (wx >= 0 && wx < winChunksX && wy >= 0 && wy < winChunksY &&
        wz >= 0 && wz < winChunksZ && !windowDirty)
        {markDirty(windowChunkIndex((int)wx, (int)wy, (int)wz));
         m_farRefreshOnSlide = true;}
    else m_farDirty = true; // a visible distant edit must update the proxy
    return true;
}

bool World::addWaterSourceAbs(int64_t x, int64_t y, int64_t z) {
    // The voxel itself is written by the caller (it goes through the journal
    // like any other edit); this only registers the source.
    waterSources.insert(I64Key{x, y, z});
    return true;
}

void World::removeWaterSourceAbs(int64_t x, int64_t y, int64_t z) {
    waterSources.erase(I64Key{x, y, z});
}

bool World::setSmallAbs(int64_t sx, int64_t sy, int64_t sz, uint8_t m) {
    int64_t cx = floorDiv(sx, CHUNK * SUB_SCALE);
    int64_t cy = floorDiv(sy, CHUNK * SUB_SCALE);
    int64_t cz = floorDiv(sz, CHUNK * SUB_SCALE);
    Chunk* c = ensureChunk(cx, cy, cz);
    // the previous small value, read in the chunk's own local coords so
    // far-away edits (journal replay) never truncate to window-local ints
    uint8_t old = c->smallAt((int)floorMod(sx, CHUNK * SUB_SCALE),
                             (int)floorMod(sy, CHUNK * SUB_SCALE),
                             (int)floorMod(sz, CHUNK * SUB_SCALE));
    bool ok = c->setSmall((int)floorMod(sx, CHUNK * SUB_SCALE),
                          (int)floorMod(sy, CHUNK * SUB_SCALE),
                          (int)floorMod(sz, CHUNK * SUB_SCALE), m);
    if (!ok) return false;
    if (m != old && (matIsEmissive(m) || matIsEmissive(old)))
        invalidateLightProbes(floorDiv(sx, SUB_SCALE), floorDiv(sy, SUB_SCALE),
                              floorDiv(sz, SUB_SCALE));
    c->dirty = true;
    if (!m_transientWrites) {
        touchedSets.insert(I64Key{floorDiv(cx, SET_CHUNKS), floorDiv(cy, SET_CHUNKS),
                                  floorDiv(cz, SET_CHUNKS)});
        recordEdit(sx, sy, sz, 1);
    }
    int64_t wx = cx - winCX, wy = cy - winCY, wz = cz - winCZ;
    if (wx >= 0 && wx < winChunksX && wy >= 0 && wy < winChunksY &&
        wz >= 0 && wz < winChunksZ && !windowDirty)
        {markDirty(windowChunkIndex((int)wx, (int)wy, (int)wz));
         m_farRefreshOnSlide = true;}
    else m_farDirty = true; // a visible distant edit must update the proxy
    return true;
}

bool World::setSubdivAbs(int64_t x, int64_t y, int64_t z, const uint8_t* sub) {
    int64_t cx = floorDiv(x, CHUNK), cy = floorDiv(y, CHUNK),
            cz = floorDiv(z, CHUNK);
    Chunk* c = ensureChunk(cx, cy, cz);
    c->setSubdivCell((int)floorMod(x, CHUNK), (int)floorMod(y, CHUNK),
                     (int)floorMod(z, CHUNK), sub);
    c->dirty = true;
    if (!m_transientWrites) {
        touchedSets.insert(I64Key{floorDiv(cx, SET_CHUNKS), floorDiv(cy, SET_CHUNKS),
                                  floorDiv(cz, SET_CHUNKS)});
        recordEdit(x * SUB_SCALE, y * SUB_SCALE, z * SUB_SCALE, SUB_SCALE);
    }
    int64_t wx = cx - winCX, wy = cy - winCY, wz = cz - winCZ;
    if (wx >= 0 && wx < winChunksX && wy >= 0 && wy < winChunksY &&
        wz >= 0 && wz < winChunksZ && !windowDirty)
        {markDirty(windowChunkIndex((int)wx, (int)wy, (int)wz));
         m_farRefreshOnSlide = true;}
    else m_farDirty = true;
    return true;
}

bool World::setLargeLocal(int x, int y, int z, uint8_t m) {
    return setLargeAbs(originBlockX() + x, originBlockY() + y,
                       originBlockZ() + z, m);
}

bool World::setSmallLocal(int sx, int sy, int sz, uint8_t m) {
    return setSmallAbs(originBlockX() * SUB_SCALE + sx,
                       originBlockY() * SUB_SCALE + sy,
                       originBlockZ() * SUB_SCALE + sz, m);
}

// ------------------------------------------------------------------ spheres
namespace {
inline I64Key sphereSet(double x, double y, double z) {
    return I64Key{floorDiv((int64_t)floor(x), SET_LARGE),
                  floorDiv((int64_t)floor(y), SET_LARGE),
                  floorDiv((int64_t)floor(z), SET_LARGE)};
}
}

bool World::addSphereAbs(double x, double y, double z, float r, int mat) {
    if ((int)spheres.size() >= MAX_SPHERES * 16) return false;
    // dedupe identical spheres (journal replay is idempotent this way)
    for (const SphereD& s : spheres) {
        double dx = s.x - x, dy = s.y - y, dz = s.z - z;
        if (dx * dx + dy * dy + dz * dz < 1e-12 && s.r == r && s.mat == mat)
            return false;
    }
    spheres.push_back(SphereD{x, y, z, r, mat});
    touchedSets.insert(sphereSet(x, y, z));
    m_spheresDirty = true;
    return true;
}

bool World::removeSphere(int idx) {
    if (idx < 0 || idx >= (int)spheres.size()) return false;
    touchedSets.insert(sphereSet(spheres[idx].x, spheres[idx].y, spheres[idx].z));
    spheres.erase(spheres.begin() + idx);
    m_spheresDirty = true;
    return true;
}

bool World::removeSphereNear(const SphereD& s) {
    int    best = -1;
    double bestD2 = 1e-6; // 1mm tolerance
    for (int i = 0; i < (int)spheres.size(); ++i) {
        if (spheres[i].mat != s.mat || spheres[i].r != s.r) continue;
        double dx = spheres[i].x - s.x, dy = spheres[i].y - s.y,
               dz = spheres[i].z - s.z;
        double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bestD2) { bestD2 = d2; best = i; }
    }
    if (best < 0) return false;
    touchedSets.insert(sphereSet(spheres[best].x, spheres[best].y, spheres[best].z));
    spheres.erase(spheres.begin() + best);
    m_spheresDirty = true;
    return true;
}

void World::clearVolEntities() {
    volEntities.clear();
    m_volDirty = true;
}

const VolEntityD* World::findVolEntity(uint32_t id) const {
    for (const VolEntityD& e : volEntities)
        if (e.id == id) return &e;
    return nullptr;
}

bool World::replaceVolEntity(const VolEntityD& e) {
    for (VolEntityD& cur : volEntities) {
        if (cur.id == e.id) {
            cur = e;
            if (e.id >= nextVolEntityId) nextVolEntityId = e.id + 1;
            m_volDirty = true;
            return true;
        }
    }
    return false;
}

uint32_t World::addVolEntityAbs(const VolEntityD& input) {
    VolEntityD e = input;
    if (e.id == 0) {
        if (nextVolEntityId == 0) nextVolEntityId = 1;
        e.id = nextVolEntityId++;
    }
    if (replaceVolEntity(e)) return e.id;
    if ((int)volEntities.size() >= MAX_VOL_ENTITIES) return 0;
    if (e.id >= nextVolEntityId) nextVolEntityId = e.id + 1;
    volEntities.push_back(e);
    m_volDirty = true;
    return e.id;
}

bool World::removeVolEntityId(uint32_t id) {
    for (size_t i = 0; i < volEntities.size(); ++i) {
        if (volEntities[i].id == id) {
            volEntities.erase(volEntities.begin() + (long)i);
            m_volDirty = true;
            return true;
        }
    }
    return false;
}

void World::rebuildWindowSpheres() {
    winSpheres.clear();
    double ox = originX(), oy = originY(), oz = originZ();
    float wx1 = (float)(winChunksX * CHUNK) + 32.f;
    float wz1 = (float)(winChunksZ * CHUNK) + 32.f;
    for (const SphereD& s : spheres) {
        float lx = (float)(s.x - ox), ly = (float)(s.y - oy),
              lz = (float)(s.z - oz);
        if (lx < -32.f || lx > wx1 || lz < -32.f || lz > wz1 ||
            ly < -32.f || ly > (float)(winChunksY * CHUNK) + 32.f)
            continue;
        if ((int)winSpheres.size() >= MAX_SPHERES) break;
        winSpheres.push_back(SphereObj{lx, ly, lz, s.r, s.mat});
    }
}

// ------------------------------------------------------------------ window
int World::winPoolAlloc() {
    if (!winPoolFree.empty()) {
        int s = winPoolFree.back();
        winPoolFree.pop_back();
        return s;
    }
    if (winPoolNum >= m_poolSlots) return -1;
    return winPoolNum++;
}

// copy one cache chunk into the window arrays, (re)assigning pool slots
int World::windowChunkIndex(int wx, int wy, int wz) const {
    wx = (wx + ringX) % winChunksX; wy = (wy + ringY) % winChunksY; wz = (wz + ringZ) % winChunksZ;
    return (wz * winChunksY + wy) * winChunksX + wx;
}
void World::windowChunkCoords(int slot, int& wx, int& wy, int& wz) const {
    wx = (slot % winChunksX - ringX + winChunksX) % winChunksX;
    wy = ((slot / winChunksX) % winChunksY - ringY + winChunksY) % winChunksY;
    wz = (slot / (winChunksX * winChunksY) - ringZ + winChunksZ) % winChunksZ;
}
int World::windowCellIndex(int x, int y, int z) const {
    return windowChunkIndex(x >> 3, y >> 3, z >> 3) * CHUNK_CELLS + ((z & 7) * CHUNK + (y & 7)) * CHUNK + (x & 7);
}
static void uniqueIndices(std::vector<int>& v) {
    std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end());
}
void World::markDirty(int slot) {
    m_dirtyChunks.push_back(slot);
    m_pendingMesh.push_back(slot);
    m_forcedMesh.push_back(slot);
    // the edit invalidates the chunk's cached stable light
    if ((size_t)(slot + 1) * PROBES_PER_CHUNK <= winProbes.size()) {
        float4* p = &winProbes[(size_t)slot * PROBES_PER_CHUNK];
        for (int i = 0; i < PROBES_PER_CHUNK; ++i) p[i] = float4{0.f, 0.f, 0.f, 0.f};
        if (slot >= 0 && slot < (int)m_probeInvalid.size()) m_probeInvalid[slot] = 0;
        int x, y, z; windowChunkCoords(slot, x, y, z);
        auto& c = probeCache[I64Key{winCX + x, winCY + y, winCZ + z}];
        for (int i = 0; i < PROBES_PER_CHUNK; ++i) c[i] = float4{0.f, 0.f, 0.f, 0.f};
        m_pendingProbeSlots.push_back(slot);
    }
    int x, y, z; windowChunkCoords(slot, x, y, z);
    const int dirs[6][3]={{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    for (auto& d:dirs) {
        int nx=x+d[0], ny=y+d[1], nz=z+d[2];
        if ((unsigned)nx<(unsigned)winChunksX && (unsigned)ny<(unsigned)winChunksY && (unsigned)nz<(unsigned)winChunksZ) {
            const int neighbor = windowChunkIndex(nx,ny,nz);
            m_pendingMesh.push_back(neighbor);
            m_forcedMesh.push_back(neighbor);
            // An edit on a chunk border changes the light that reaches the
            // neighbouring chunk. Its probes used to keep the stale value
            // forever once they hit kProbeMaxWeight.
            if ((size_t)(neighbor + 1) * PROBES_PER_CHUNK <= winProbes.size()) {
                float4* p = &winProbes[(size_t)neighbor * PROBES_PER_CHUNK];
                for (int i = 0; i < PROBES_PER_CHUNK; ++i)
                    p[i] = float4{0.f, 0.f, 0.f, 0.f};
                m_pendingProbeSlots.push_back(neighbor);
            }
        }
    }
}
// ---- cached-light ownership -------------------------------------------------
// A probe's stored radiance includes the emissive spill its feeding paths
// gathered, so the probes depending on a light live in a NEIGHBOURHOOD of
// it - not just in its own chunk, which is all markDirty covers. When a
// light appears, vanishes or changes, zero every probe within the influence
// radius (the window slots AND the slide-persistence cache, whose stale
// entries would re-seed the old glow when the chunk re-enters). Zeroed
// probes re-accumulate at the full fresh rate on the next frames, so the
// cached field follows the change instead of keeping it.
void World::invalidateLightProbes(int64_t ax, int64_t ay, int64_t az) {
    if (!rt_light_cache_enabled()) return;
    // Influence radius of one emissive block: its spill reaches every
    // surface in line of sight, but the per-probe contribution falls with
    // the emitter's solid angle - past this radius the stale residue is far
    // below the temporal accumulation's noise floor.
    constexpr int64_t R = 24;
    const int64_t cx0 = floorDiv(ax - R, CHUNK), cx1 = floorDiv(ax + R, CHUNK);
    const int64_t cy0 = floorDiv(ay - R, CHUNK), cy1 = floorDiv(ay + R, CHUNK);
    const int64_t cz0 = floorDiv(az - R, CHUNK), cz1 = floorDiv(az + R, CHUNK);
    for (int64_t cz = cz0; cz <= cz1; ++cz)
        for (int64_t cy = cy0; cy <= cy1; ++cy)
            for (int64_t cx = cx0; cx <= cx1; ++cx) {
                // the window slot, when the chunk is currently visible
                int64_t wx = cx - winCX, wy = cy - winCY, wz = cz - winCZ;
                if (wx >= 0 && wx < winChunksX && wy >= 0 && wy < winChunksY &&
                    wz >= 0 && wz < winChunksZ) {
                    int slot = windowChunkIndex((int)wx, (int)wy, (int)wz);
                    if ((size_t)(slot + 1) * PROBES_PER_CHUNK <= winProbes.size()) {
                        float4* p = &winProbes[(size_t)slot * PROBES_PER_CHUNK];
                        for (int i = 0; i < PROBES_PER_CHUNK; ++i)
                            p[i] = float4{0.f, 0.f, 0.f, 0.f};
                        m_pendingProbeSlots.push_back(slot);
                    }
                }
                // the slide-persistence entry
                auto it = probeCache.find(I64Key{cx, cy, cz});
                if (it != probeCache.end())
                    for (int i = 0; i < PROBES_PER_CHUNK; ++i)
                        it->second[i] = float4{0.f, 0.f, 0.f, 0.f};
            }
}
// Majority among occupied cells; small emissive/user details stay visible.
static uint8_t dominant(const uint8_t* data, int n) {
    // Sparse counting: a 256-entry seen mask replaces clearing the 1 KB
    // count table on every call (buildMeta calls this hundreds of times per
    // chunk). The result is identical: LIGHT wins, first material reaching a
    // new maximum wins ties.
    uint16_t counts[256];
    uint64_t seen[4] = {0, 0, 0, 0};
    int best = 0;
    uint16_t bestCount = 0;
    for (int i = 0; i < n; ++i) {
        const uint8_t m = data[i];
        if (!m || m == MAT_CLOUD) continue;
        if (m == MAT_LIGHT) return MAT_LIGHT;
        const uint64_t bit = 1ull << (m & 63);
        const int word = m >> 6;
        if (!(seen[word] & bit)) {
            seen[word] |= bit;
            counts[m] = 1;
        } else {
            ++counts[m];
        }
        if (counts[m] > bestCount) {
            bestCount = counts[m];
            best = m;
        }
    }
    return (uint8_t)best;
}
// A few generated 1/8-block plants should not become solid 2/4/8-block
// LOD proxies. Dense, deliberately constructed foliage is retained.
static uint8_t lodSubMaterial(const uint8_t* sub) {
    uint8_t mat=dominant(sub,SUB_CELLS);
    if(mat==MAT_PLANT){int covered=0;for(int i=0;i<SUB_CELLS;++i)covered+=sub[i]==MAT_PLANT;
        if(covered<SUB_CELLS/4)return MAT_EMPTY;}
    return mat;
}
// 8-bit occupancy of the eight aligned 4x4x4 medium groups of one sub-grid
// (bit (mz*2+my)*2+mx); the device sub-cell DDA skips empty groups
static uint8_t mediumMask(const uint8_t* sub) {
    uint8_t mask=0;
    for(int mz=0;mz<2;++mz)for(int my=0;my<2;++my)for(int mx=0;mx<2;++mx) {
        const uint8_t* g=sub+((size_t)(mz*4)*SUB_SCALE+(size_t)my*4)*SUB_SCALE+mx*4;
        for(int dz=0;dz<4;++dz)for(int dy=0;dy<4;++dy)for(int dx=0;dx<4;++dx)
            if(g[((size_t)dz*SUB_SCALE+dy)*SUB_SCALE+dx]) {
                mask|=uint8_t(1<<((mz*2+my)*2+mx)); dz=4;break;
            }
    }
    return mask;
}
// 'c' is the cache chunk behind this window slot: pool-less cells (LOD
// chunks, pool exhaustion) still need their proxy materials, read straight
// from the cache instead of the window mirror
void World::setWindowMeta(int slot, const ChunkMeta& meta) {
    if (slot < 0 || slot >= (int)winMeta.size()) return;
    const bool oldCloud = winMeta[slot].reserved[0] != 0;
    const bool newCloud = meta.reserved[0] != 0;
    if (oldCloud != newCloud) {
        m_windowCloudChunks += newCloud ? 1 : -1;
        m_cloudMirrorDirty = true;
    }
    winMeta[slot] = meta;
}

void World::buildMeta(int slot, const Chunk* c) {
    const auto metaBegin = g_prepareBreakdown.enabled ? std::chrono::steady_clock::now()
                                                       : std::chrono::steady_clock::time_point{};
    ChunkMeta meta{}; const auto* cells=&winLarge[(size_t)slot*CHUNK_CELLS];
    uint8_t materials[CHUNK_CELLS],occupied[CHUNK_CELLS];
    bool hasCloud=false;
    for(int i=0;i<CHUNK_CELLS;++i) {
        materials[i]=cells[i];occupied[i]=cells[i]!=MAT_EMPTY;
        if(cells[i]==MAT_CLOUD) {
            hasCloud=true;
            materials[i]=MAT_EMPTY; occupied[i]=false;
        }
        if(cells[i]==MAT_SUBDIV) {
            int pool=winSubdiv[(size_t)slot*CHUNK_CELLS+i];
            const uint8_t* sub=nullptr;
            if(pool>=0) sub=&winPool[(size_t)pool*SUB_CELLS];
            else if(c&&c->cells[i]==MAT_SUBDIV&&c->subdiv[i]>=0)
                sub=&c->sub[(size_t)c->subdiv[i]*SUB_CELLS];
            materials[i]=sub?lodSubMaterial(sub):(uint8_t)MAT_EMPTY;
            occupied[i]=sub&&dominant(sub,SUB_CELLS)!=MAT_EMPTY;
        }
        meta.nonempty |= occupied[i];
    }
    meta.reserved[0] = hasCloud ? 1 : 0;
    if(!meta.nonempty){
        setWindowMeta(slot, meta);
        if (g_prepareBreakdown.enabled) { ++g_prepareBreakdown.metaBuilds; g_prepareBreakdown.buildMetaMs += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-metaBegin).count(); }
        return;
    }
    meta.uniform=materials[0];
    for(int i=1;i<CHUNK_CELLS;++i) if(materials[i]!=meta.uniform) {meta.uniform=0;break;}
    meta.lod8=dominant(materials,CHUNK_CELLS); // the 8-unit LOD level
    for(int z=0;z<4;++z) for(int y=0;y<4;++y) for(int x=0;x<4;++x) {
        uint8_t samples[8]; int k=0;bool any=false;
        for(int dz=0;dz<2;++dz) for(int dy=0;dy<2;++dy) for(int dx=0;dx<2;++dx) {
            int j=(((z*2+dz)*8)+(y*2+dy))*8+x*2+dx;
            samples[k++]=materials[j];any|=occupied[j]!=0;
        }
        int i=(z*4+y)*4+x; meta.lod2[i]=dominant(samples,8);
        if(any) meta.occupied2|=uint64_t(1)<<i;
    }
    for(int z=0;z<2;++z) for(int y=0;y<2;++y) for(int x=0;x<2;++x) {
        uint8_t samples[64]; int k=0;
        for(int dz=0;dz<4;++dz) for(int dy=0;dy<4;++dy) for(int dx=0;dx<4;++dx)
            samples[k++]=materials[(((z*4+dz)*8)+(y*4+dy))*8+x*4+dx];
        meta.lod4[(z*2+y)*2+x]=dominant(samples,64);
    }
    // A 4x4x4 group is empty only when all eight 2x2x2 groups inside it are.
    for(int z=0;z<2;++z) for(int y=0;y<2;++y) for(int x=0;x<2;++x) {
        bool any=false;
        for(int dz=0;dz<2;++dz) for(int dy=0;dy<2;++dy) for(int dx=0;dx<2;++dx) {
            int i=(((z*2+dz)*4)+(y*2+dy))*4+x*2+dx;
            any|=(meta.occupied2&(uint64_t(1)<<i))!=0;
        }
        if(any) meta.occupied4|=uint8_t(1)<<((z*2+y)*2+x);
    }
    setWindowMeta(slot, meta);
    if (g_prepareBreakdown.enabled) { ++g_prepareBreakdown.metaBuilds; g_prepareBreakdown.buildMetaMs += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-metaBegin).count(); }
}
// fine sub-grids of this chunk live in the pool? Chunks the renderer draws
// from meta proxies only (beyond the LOD0 ring, widened by one chunk so no
// cell inside the ring can fall through to a pool-less fine hit) skip the
// pool entirely: the biggest single saving of the LOD system.
bool World::slotWantsPool(int slot) const {
    if(!m_lodEnabled)return true;
    int x,y,z;windowChunkCoords(slot,x,y,z);
    float dist=std::max({fabsf((x*CHUNK+4)-m_viewPosition.x),
                         fabsf((y*CHUNK+4)-m_viewPosition.y),
                         fabsf((z*CHUNK+4)-m_viewPosition.z)});
    return dist<=(float)m_lodStart*CHUNK+(float)CHUNK;
}
void World::freeSlotPool(int slot) {
    auto* dstSub=&winSubdiv[(size_t)slot*CHUNK_CELLS];
    if(slot<0||slot>=(int)m_slotHasSub.size()||m_slotHasSub[slot]) {
        for(int i=0;i<CHUNK_CELLS;++i) {
            if(dstSub[i]>=0){winSubMask[dstSub[i]]=0;winPoolFree.push_back(dstSub[i]);}
            dstSub[i]=-1;
        }
        if(slot>=0&&slot<(int)m_slotHasSub.size())m_slotHasSub[slot]=0;
    }
}
// Promote/demote window slots between "fine sub-grids in the pool" and
// "meta proxies only" after the view moved or the LOD settings changed.
// Runs on the main thread after the window has been (re)packed, so the ring
// layout always matches m_viewPosition. Deliberately does NOT rebuild the
// whole window: the CUDA mirror stays byte-identical outside the promoted /
// demoted slots, and the OptiX/RT3 backends (which never re-upload the
// device mirror) keep a consistent chunk layout.
void World::updatePoolState(int slot) {
    bool want=slotWantsPool(slot);
    if(want==(bool)m_slotPool[slot])return;
    m_slotPool[slot]=want?1:0;
    if(want) { // promote: queued like a slide -- the meta proxies the
               // chunk already renders with stay valid until then
        if(slot>=0&&slot<(int)m_slotNeedsLoad.size()){
            m_slotNeedsLoad[slot]=1;m_slotDeferred[slot]=0;
        }
        m_streamQueue.push_back(slot);m_streamSorted=false;
        m_cellReadyDirty=true;
    }
    else {
        freeSlotPool(slot);          // meta proxies stay valid (cache)
        if(slot>=0&&slot<(int)m_slotHasSub.size())m_slotHasSub[slot]=0;
    }
    // Upload the changed sub-division indices as well. Merely rebuilding
    // the mesh left d_winSubdiv pointing at a pool slot that has already
    // been recycled by another chunk.
    m_pendingChunks.push_back(slot);
    m_pendingMesh.push_back(slot);
    m_forcedMesh.push_back(slot);
}
void World::refreshLODPools() {
    if(!m_packed)return;
    // The pool boundary is a cube shell around the view: a slot inside it
    // always wants the fine sub-grids, a slot outside it never does. Only
    // the slots ON the shell can change state, so the scan walks that shell
    // instead of the whole window - and a view that did not move at all
    // cannot change anything, which skips the scan completely.
    //
    // The full window scan was O(N^3) with a modulo per slot, and it ran on
    // EVERY frame (the render distance allows 128-chunk windows: 2 million
    // slots). The shell is O(R^2) - a few thousand slots for any window.
    const int vx=(int)floorf(m_viewPosition.x/CHUNK);
    const int vy=(int)floorf(m_viewPosition.y/CHUNK);
    const int vz=(int)floorf(m_viewPosition.z/CHUNK);
    const bool first=(m_poolViewX==INT64_MIN);
    const bool moved=first||vx!=m_poolViewX||vy!=m_poolViewY||vz!=m_poolViewZ;
    const bool settings=first||m_lodStart!=m_poolLodStart||m_lodEnabled!=m_poolLodEnabled;
    if(!moved&&!settings)return;              // nothing can have changed
    // A view that jumped (a teleport, a load) or changed LOD settings moves
    // the whole boundary: then the window has to be walked completely.
    const int jump=first?2:std::max({std::abs(vx-(int)m_poolViewX),
                                      std::abs(vy-(int)m_poolViewY),
                                      std::abs(vz-(int)m_poolViewZ)});
    if(settings||jump>1) {
        for(int slot=0;slot<(int)winMeta.size();++slot) updatePoolState(slot);
    } else {
        // The pool boundary sits one chunk outside the LOD start (the fine
        // sub-grids are kept within lod_start*CHUNK+CHUNK blocks). A view
        // that moved by one chunk can only flip the slots on the three
        // layers around that boundary.
        const int R=m_lodStart+1;
        for(int d=std::max(0,R-1);d<=R+1;++d)
            for(int dz=-d;dz<=d;++dz)
                for(int dy=-d;dy<=d;++dy)
                    for(int dx=-d;dx<=d;++dx) {
                        if(std::max({std::abs(dx),std::abs(dy),std::abs(dz)})!=d)continue;
                        const int wx=vx+dx,wy=vy+dy,wz=vz+dz;
                        if((unsigned)wx>=(unsigned)winChunksX||
                           (unsigned)wy>=(unsigned)winChunksY||
                           (unsigned)wz>=(unsigned)winChunksZ)continue;
                        updatePoolState(windowChunkIndex(wx,wy,wz));
                    }
    }
    m_poolViewX=vx;m_poolViewY=vy;m_poolViewZ=vz;
    m_poolLodStart=m_lodStart;m_poolLodEnabled=m_lodEnabled;
}
bool World::chunkIsKnownEmpty(int64_t cx,int64_t cy,int64_t cz) {
    if(Chunk* c=findChunk(cx,cy,cz)) {
        if(!c->isEmpty()) return false;
        // A procedurally generated chunk that turned out completely empty
        // must not stay in the cache: wide windows can touch hundreds of
        // thousands of them. Saved empty snapshots (snapshot or dirty) are
        // real world state and stay cached.
        if(c->procedural && !c->dirty && !c->snapshot) {
            if(m_lastChunk==c) m_lastChunk=nullptr;
            m_cache.erase(I64Key{cx,cy,cz});
        }
        return true;
    }
    const int64_t sx=floorDiv(cx,SET_CHUNKS),sy=floorDiv(cy,SET_CHUNKS),
                  sz=floorDiv(cz,SET_CHUNKS);
    I64Key set{sx,sy,sz};
    if(!m_loadedSets.count(set)) {
        // consult the save once for this set: a saved chunk may exist in a
        // vertical band that the procedural generator would call empty
        m_loadedSets.insert(set);
        save_set_load_into(*this,sx,sy,sz);
        if(Chunk* c=findChunk(cx,cy,cz)) return c->isEmpty();
    }
    if(!m_terrainEnabled) return true;
    return terrainChunkGuaranteedEmpty(cx,cy,cz);
}
void World::rebuildWindowChunk(int slot) {
    int wx,wy,wz; windowChunkCoords(slot,wx,wy,wz);
    const int64_t acx=winCX+wx, acy=winCY+wy, acz=winCZ+wz;
    const bool wantPool=slotWantsPool(slot);
    auto* dstCells=&winLarge[(size_t)slot*CHUNK_CELLS];
    auto* dstSub=&winSubdiv[(size_t)slot*CHUNK_CELLS];
    for(int i=0;i<CHUNK_CELLS;++i) {
        if(dstSub[i]>=0){winSubMask[dstSub[i]]=0;winPoolFree.push_back(dstSub[i]);}
        dstSub[i]=-1;
    }
    auto finishEmpty=[&]() {
        // The ring slot was just cleared (slide) or starts zeroed (full
        // build), so an empty chunk needs no cache entry, generator call,
        // buildMeta or probe seeding: only the device clear is uploaded.
        std::fill(dstCells,dstCells+CHUNK_CELLS,MAT_EMPTY);
        m_slotPool[slot]=wantPool?1:0;
        setWindowMeta(slot, ChunkMeta{});
        if(m_probesEnabled&&m_probesUploaded)m_pendingProbeClear.push_back(slot);
        m_pendingChunks.push_back(slot);
        m_pendingMesh.push_back(slot);
        m_forcedMesh.push_back(slot);
        if(slot>=0&&slot<(int)m_slotNeedsLoad.size()){
            m_slotNeedsLoad[slot]=0;m_slotDeferred[slot]=0;
        }
        m_cellReadyDirty=true;
    };
    if(chunkIsKnownEmpty(acx,acy,acz)) { finishEmpty(); return; }
    Chunk* c=ensureChunk(acx,acy,acz);
    if(c->isEmpty()) { finishEmpty(); return; }
    std::memcpy(dstCells,c->cells,CHUNK_CELLS);
    for(int i=0;i<CHUNK_CELLS;++i) if(c->cells[i]==MAT_SUBDIV && c->subdiv[i]>=0) {
        if(!wantPool) continue; // proxy-only chunk: no fine data in the pool
        const uint8_t* src=&c->sub[(size_t)c->subdiv[i]*SUB_CELLS];
        int pool=winPoolAlloc();
        if(pool<0) { // pool exhausted: promote to a solid block of the
                     // dominant material instead of vanishing (no holes)
            dstCells[i]=(uint8_t)lodSubMaterial(src);
            continue;
        }
        std::memcpy(&winPool[(size_t)pool*SUB_CELLS],src,SUB_CELLS);
        winSubMask[pool]=mediumMask(src);
        dstSub[i]=pool; m_pendingSlots.push_back(pool);
        if(slot>=0&&slot<(int)m_slotHasSub.size())m_slotHasSub[slot]=1;
    }
    m_slotPool[slot]=wantPool?1:0;
    buildMeta(slot,c);
    m_pendingChunks.push_back(slot);
    // A chunk rebuilt after the first slide frame still has to reach the
    // mesh backends. The pending-mesh list is cleared at the end of every
    // sync, so relying on the entry queued by rebuildWindow() made every
    // chunk streamed in on frames 1..N stay an empty BLAS / stale RT3 cell.
    m_pendingMesh.push_back(slot);
    m_forcedMesh.push_back(slot);
    if(slot>=0&&slot<(int)m_slotNeedsLoad.size()){
        m_slotNeedsLoad[slot]=0;m_slotDeferred[slot]=0;
    }
    m_cellReadyDirty=true;
    // stable light: the entering chunk loads its cached probes (a chunk
    // that left the window keeps its converged light in probeCache). The
    // cache is bounded by memory now that a chunk owns PROBES_PER_CHUNK
    // 16-byte probes.
    // Keep the LRU-ish cache bounded without the old all-at-once clear.
    // A 32^3 window has 32768 chunks, so the suspiciously small 20000 cap
    // used to wipe the complete readback a few milliseconds after it was
    // gathered. Evict one entry at a time instead; chunks still in the
    // window are re-seeded by the next rebuild/readback.
    // 4096 chunks = 32 MB: enough for the leaving layer of a 64-chunk
    // window, bounded well below the old 250 MB worst case.
    constexpr size_t PROBE_CACHE_MAX = 4096;
    while (probeCache.size() > PROBE_CACHE_MAX) probeCache.erase(probeCache.begin());
    if (m_probesEnabled) {
        int px, py, pz; windowChunkCoords(slot, px, py, pz);
        float4* dst = &winProbes[(size_t)slot * PROBES_PER_CHUNK];
        auto it = probeCache.find(I64Key{winCX + px, winCY + py, winCZ + pz});
        if (it != probeCache.end())
            std::memcpy(dst, it->second.data(), PROBES_PER_CHUNK * sizeof(float4));
        else
            std::memset(dst, 0, PROBES_PER_CHUNK * sizeof(float4));
        m_pendingProbeSlots.push_back(slot);
        if(slot>=0&&slot<(int)m_probeInvalid.size())m_probeInvalid[slot]=0;
    }
}
void World::parallelEnsureWindowChunks() {
    const int totalChunks = winChunksX * winChunksY * winChunksZ;
    constexpr size_t kGenBatch = 2048;
    auto& pool = TerrainPool::instance();
    std::vector<std::shared_ptr<GenChunkJob>> batch;
    batch.reserve(kGenBatch);
    double generateMs = 0.0;
    size_t generated = 0;
    auto flushBatch = [&]() {
        if (batch.empty()) return;
        auto start = std::chrono::steady_clock::now();
        pool.submitBatch(batch);
        pool.waitJobs(batch);
        generateMs += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        generated += batch.size();
        for (auto& job : batch) {
            if (job->cancel.load(std::memory_order_relaxed)) continue;
            if (job->epoch != m_genEpoch) continue;
            cacheGeneratedChunk(job->cx, job->cy, job->cz, std::move(job->chunk));
        }
        batch.clear();
    };
    for (int i = 0; i < totalChunks; ++i) {
        int wx, wy, wz;
        windowChunkCoords(i, wx, wy, wz);
        const int64_t ax = winCX + wx, ay = winCY + wy, az = winCZ + wz;
        if (findChunk(ax, ay, az)) continue;
        if (chunkIsKnownEmpty(ax, ay, az)) continue;
        auto job = std::make_shared<GenChunkJob>();
        job->cx = ax; job->cy = ay; job->cz = az;
        job->slot = i; job->epoch = m_genEpoch;
        batch.push_back(std::move(job));
        if (batch.size() >= kGenBatch) flushBatch();
    }
    flushBatch();
    if (g_prepareBreakdown.enabled && generated > 0) {
        g_prepareBreakdown.generated += generated;
        g_prepareBreakdown.generateMs += generateMs;
    }
}

void World::rebuildWindow() {
    m_preparedChunks.store(0,std::memory_order_relaxed);
    const int64_t dx=winCX-m_packedCX,dy=winCY-m_packedCY,dz=winCZ-m_packedCZ;
    // Re-frame the stored view into the new window - unless the caller set
    // it after the winCX change (then it is already in the new frame and a
    // second shift would anchor the LOD ring a full slide away from the eye).
    if(m_packed && (m_viewWinCX!=winCX||m_viewWinCY!=winCY||m_viewWinCZ!=winCZ))
        m_viewPosition=m_viewPosition-f3((float)(dx*CHUNK),(float)(dy*CHUNK),(float)(dz*CHUNK));
    const bool slide=m_packed && (dx||dy||dz) && std::abs(dx)<winChunksX && std::abs(dy)<winChunksY && std::abs(dz)<winChunksZ;
    if(slide) {
        if(visibleStreamingActive()&&!m_deferredQueue.empty())compactDeferredQueue();
        if(m_farRefreshOnSlide)m_farDirty=true; // deferred near edits just left
        auto mod=[](int64_t v,int n){return (int)((v%n+n)%n);};
        ringX=mod(ringX+dx,winChunksX);ringY=mod(ringY+dy,winChunksY);ringZ=mod(ringZ+dz,winChunksZ);
        // stable light: pull the GPU-accumulated probe sums back (syncGPU
        // waited for the render before rebuilding), then write the leaving
        // chunks' probes into the persistence cache. During a fast slide
        // that full-window D2H is a huge stall; the chunks being left are
        // unlikely to be revisited soon, so drop the cache entries instead.
        const bool persistProbes=!visibleStreamingActive();
        if(persistProbes && m_probesUploaded && m_probesEnabled){
            rt_read_probes(winProbes.data(),(int)(winProbes.size()/PROBES_PER_CHUNK));
            m_probeInvalid.assign(m_probeInvalid.size(),0);
        }
        // Entering chunks are exactly the new-window slabs outside the old
        // window. Computing these relative bounds once removes the per-slot
        // mod/64-bit comparisons from the 32k-slot slide loop.
        const int W=winChunksX,H=winChunksY,D=winChunksZ;
        auto enterRange=[](int64_t d,int n,int& lo,int& hi){
            if(d>0){lo=n-(int)d;hi=n;}
            else if(d<0){lo=0;hi=(int)(-d);}
            else lo=hi=0;
        };
        int exLo,exHi,eyLo,eyHi,ezLo,ezHi;
        enterRange(dx,W,exLo,exHi);
        enterRange(dy,H,eyLo,eyHi);
        enterRange(dz,D,ezLo,ezHi);
        for(int z=0;z<D;++z) for(int y=0;y<H;++y) for(int x=0;x<W;++x) {
            int64_t ax=winCX+x,ay=winCY+y,az=winCZ+z;
            if(m_probesEnabled && persistProbes) {
                int slot=windowChunkIndex(x,y,z);
                const int64_t oldAX=m_packedCX+mod(x+dx,W);
                const int64_t oldAY=m_packedCY+mod(y+dy,H);
                const int64_t oldAZ=m_packedCZ+mod(z+dz,D);
                const bool leaving = oldAX<winCX || oldAX>=winCX+W ||
                                     oldAY<winCY || oldAY>=winCY+H ||
                                     oldAZ<winCZ || oldAZ>=winCZ+D;
                if (leaving) {
                    const I64Key oldKey{oldAX,oldAY,oldAZ};
                    std::array<float4,PROBES_PER_CHUNK>& c=probeCache[oldKey];
                    std::memcpy(c.data(),&winProbes[(size_t)slot*PROBES_PER_CHUNK],
                                PROBES_PER_CHUNK*sizeof(float4));
                }
            }
            const bool entering=(x>=exLo&&x<exHi)||(y>=eyLo&&y<eyHi)||(z>=ezLo&&z<ezHi);
            if(entering) {
                // entering chunk: clear the stale mirror NOW (the leaving
                // chunk's voxels must not render at the new position) and
                // queue it -- the stream fills it over the next frames while
                // traceFar renders the far-LOD proxies for the gap
                int slot=windowChunkIndex(x,y,z);
                clearWindowSlot(slot);
                m_pendingChunks.push_back(slot);
                m_pendingMesh.push_back(slot);
                // Empty chunks are already represented by the cleared slot:
                // do not cache them, mark them missing, or stream them.
                if(chunkIsKnownEmpty(ax,ay,az)){
                    if(slot>=0&&slot<(int)m_slotNeedsLoad.size()){
                        m_slotNeedsLoad[slot]=0;m_slotDeferred[slot]=0;
                    }
                } else if(visibleStreamingActive()&&m_viewFrustumValid&&!slotShouldStrongLoad(slot)) {
                    // Park non-visible chunks immediately instead of sorting
                    // a multi-thousand-slot queue every slide. They are
                    // released as soon as the camera slows down or turns.
                    if(slot>=0&&slot<(int)m_slotDeferred.size()){
                        m_slotNeedsLoad[slot]=1;m_slotDeferred[slot]=1;
                    }
                    m_deferredQueue.push_back(slot);
                } else {
                    m_streamQueue.push_back(slot);m_streamSorted=false;
                }
            } else if(x==0 || y==0 || z==0 || x==W-1 || y==H-1 || z==D-1)
                m_pendingMesh.push_back(windowChunkIndex(x,y,z));
            if((x&31)==31)m_preparedChunks.store((z*H+y)*W+x+1,std::memory_order_relaxed);
        }
    } else {
        cancelPendingGeneration();
        ringX=ringY=ringZ=0; winPoolNum=0;winPoolFree.clear();
        std::fill(winSubdiv.begin(),winSubdiv.end(),-1);
        m_slotHasSub.assign(m_slotHasSub.size(),0);
        m_dirtyChunks.clear();m_pendingChunks.clear();m_pendingSlots.clear();m_pendingMesh.clear();m_forcedMesh.clear();
        m_streamQueue.clear(); // a full rebuild fills everything synchronously
        m_deferredQueue.clear();
        m_slotNeedsLoad.assign(winMeta.size(),0);
        m_slotDeferred.assign(winMeta.size(),0);
        m_slotGenPending.assign(winMeta.size(),0);
        std::fill(winMeta.begin(), winMeta.end(), ChunkMeta{});
        m_windowCloudChunks = 0;
    m_cloudMirrorDirty = true;
        m_highSpeed=false;m_catchUp=false;m_cellReadyDirty=true;
        if(m_probesEnabled&&m_probesUploaded){
            // full reassignment: make the host mirror authoritative again
            // and let syncGPU upload it in one pass
            std::fill(winProbes.begin(),winProbes.end(),float4{0.f,0.f,0.f,0.f});
            m_probeInvalid.assign(m_probeInvalid.size(),0);
            m_pendingProbeSlots.clear();m_pendingProbeClear.clear();
            m_probesUploaded=false;
        }
        const int totalChunks=winChunksX*winChunksY*winChunksZ;
        const bool streamFull=(m_visibleOnly&&m_viewFrustumValid)||m_streamFullBuild;
        if(streamFull) {
            // Streaming full rebuild: clear the whole mirror at once, then
            // queue the chunks to be filled over the next frames. In the
            // embedding (visible-only) mode only the chunks the camera can
            // see are queued; for a game teleport / window-size change all
            // chunks are queued and the per-frame stream budget handles the
            // filtering and generation (so a huge window never freezes the
            // main thread in one synchronous rebuild).
            for(int i=0;i<totalChunks;++i) clearWindowSlot(i);
            if(m_visibleOnly&&m_viewFrustumValid) {
                for(int i=0;i<totalChunks;++i) {
                    int wx,wy,wz;windowChunkCoords(i,wx,wy,wz);
                    const int64_t ax=winCX+wx,ay=winCY+wy,az=winCZ+wz;
                    if(chunkIsKnownEmpty(ax,ay,az)) continue;
                    m_slotNeedsLoad[i]=1;
                    if(!slotShouldStrongLoad(i)) {
                        m_slotDeferred[i]=1;
                        m_deferredQueue.push_back(i);
                    } else {
                        m_streamQueue.push_back(i);
                    }
                    if((i&255)==255)m_preparedChunks.store(i+1,std::memory_order_relaxed);
                }
            } else {
                for(int i=0;i<totalChunks;++i) {
                    m_slotNeedsLoad[i]=1;
                    if(!slotShouldStrongLoad(i)) {
                        m_slotDeferred[i]=1;
                        m_deferredQueue.push_back(i);
                    } else {
                        m_streamQueue.push_back(i);
                    }
                    if((i&255)==255)m_preparedChunks.store(i+1,std::memory_order_relaxed);
                }
            }
            m_streamSorted=false;m_catchUp=true;
        } else {
            parallelEnsureWindowChunks();
            for(int i=0;i<totalChunks;++i) {
                rebuildWindowChunk(i);m_pendingMesh.push_back(i);
                if((i&255)==255)m_preparedChunks.store(i+1,std::memory_order_relaxed);
            }
        }
        m_fullUpload=true;
        if(m_farRefreshOnSlide)m_farDirty=true;
    }
    // Defer CUDA state changes to syncGPU on the main thread. The CPU mirror
    // can now be prepared while another World is displayed by the UI.
    m_pendingGpuShift=f3(slide?(float)(dx*CHUNK):0.f,
                         slide?(float)(dy*CHUNK):0.f,
                         slide?(float)(dz*CHUNK):0.f);
    m_packedCX=winCX;m_packedCY=winCY;m_packedCZ=winCZ;m_packed=true;
    rebuildWindowSpheres();m_spheresDirty=true;
    m_cloudMirrorDirty = true;
    windowDirty=false;
    m_streamFullBuild=false;
    m_preparedChunks.store(winChunksX*winChunksY*winChunksZ,std::memory_order_relaxed);
}
void World::prepareWindow() {
    if(windowDirty || !m_packed) rebuildWindow();
    uniqueIndices(m_dirtyChunks);uniqueIndices(m_pendingChunks);
    const auto packed=m_pendingChunks;
    for(int slot:m_dirtyChunks) {
        if(!std::binary_search(packed.begin(),packed.end(),slot)) rebuildWindowChunk(slot);
    }
    m_dirtyChunks.clear();uniqueIndices(m_pendingChunks);uniqueIndices(m_pendingSlots);uniqueIndices(m_pendingMesh);
}
// ---- streaming window fill (slides): the entering chunks rebuild a slice
// at a time while the far LOD covers the gap (see traceFar's cellReady path)
void World::clearWindowSlot(int slot) {
    cancelPendingForSlot(slot);
    if(slot>=0&&slot<(int)m_slotNeedsLoad.size()){
        m_slotNeedsLoad[slot]=1;m_slotDeferred[slot]=0;
    }
    m_cellReadyDirty=true;
    if(slot<0||slot>=(int)m_slotHasSub.size()||m_slotHasSub[slot]) {
        freeSlotPool(slot); // return sub-grid pool slots, reset the subdiv table
        if(slot>=0&&slot<(int)m_slotHasSub.size())m_slotHasSub[slot]=0;
    }
    // pre-mark the slot's pool intent so refreshLODPools does not re-queue
    // it before the stream rebuild (which recomputes the flag anyway)
    m_slotPool[slot]=slotWantsPool(slot)?1:0;
    auto* cells=&winLarge[(size_t)slot*CHUNK_CELLS];
    std::fill(cells,cells+CHUNK_CELLS,MAT_EMPTY);
    setWindowMeta(slot, ChunkMeta{});
    if (m_probesEnabled) {
        // During a fast slide the host copy is not read again until either
        // the chunk is rebuilt (which seeds it) or a world switch performs a
        // full upload; mark it invalid instead of paying a 16 MB memset for
        // every entering slab. The device probe is still zeroed in one
        // batched kernel at sync time.
        if(m_highSpeed && slot>=0&&slot<(int)m_probeInvalid.size()) {
            m_probeInvalid[slot]=1;
        } else {
            std::fill(winProbes.begin()+(size_t)slot*PROBES_PER_CHUNK,
                      winProbes.begin()+(size_t)(slot+1)*PROBES_PER_CHUNK,
                      float4{0.f,0.f,0.f,0.f});
            if(slot>=0&&slot<(int)m_probeInvalid.size())m_probeInvalid[slot]=0;
        }
        m_pendingProbeClear.push_back(slot);
    }
}
// ---- fast-movement streaming policy -------------------------------------
// The chunk AABB is tested against the camera frustum (conservatively: an
// AABB is visible when it is not entirely outside any frustum plane). This
// is the same idea as surface/face culling, lifted to whole chunks: when the
// view races through the world, chunks behind or beside the camera are
// parked instead of being generated and uploaded just to be invisible.
bool World::slotVisible(int slot) const {
    if(!m_viewFrustumValid)return true;
    int wx,wy,wz;windowChunkCoords(slot,wx,wy,wz);
    const float3 mn=f3((float)(wx*CHUNK),(float)(wy*CHUNK),(float)(wz*CHUNK));
    const float3 mx=mn+f3((float)CHUNK,(float)CHUNK,(float)CHUNK);
    const float3 c=(mn+mx)*0.5f;
    const float3 e=(mx-mn)*0.5f;
    const float3 d=c-m_viewEye;
    const float3 f=m_viewForward, r=m_viewRight, u=m_viewUp;
    const float x=dot3(d,r), y=dot3(d,u), z=dot3(d,f);
    const float ex=e.x*fabsf(r.x)+e.y*fabsf(r.y)+e.z*fabsf(r.z);
    const float ey=e.x*fabsf(u.x)+e.y*fabsf(u.y)+e.z*fabsf(u.z);
    const float ez=e.x*fabsf(f.x)+e.y*fabsf(f.y)+e.z*fabsf(f.z);
    // entirely behind the eye
    if(z+ez<=0.f)return false;
    // side/top/bottom planes: x <= tanX*z, -x <= tanX*z, ...
    const float tx=m_viewTanHalfFovY*m_viewAspect;
    const float ty=m_viewTanHalfFovY;
    if(x-tx*z-(ex+tx*ez)>0.f)return false;   // right
    if(-x-tx*z-(ex+tx*ez)>0.f)return false;  // left
    if(y-ty*z-(ey+ty*ez)>0.f)return false;   // top
    if(-y-ty*z-(ey+ty*ez)>0.f)return false;  // bottom
    return true;
}
bool World::slotShouldStrongLoad(int slot) const {
    if(!visibleStreamingActive()||!m_viewFrustumValid)return true;
    // Always keep the chunk under the eye: the collision queries and the
    // first visible voxels live there, and it is loaded exactly once.
    int wx,wy,wz;windowChunkCoords(slot,wx,wy,wz);
    const int ex=(int)floorf(m_viewEye.x/CHUNK);
    const int ey=(int)floorf(m_viewEye.y/CHUNK);
    const int ez=(int)floorf(m_viewEye.z/CHUNK);
    if(wx==ex&&wy==ey&&wz==ez)return true;
    return slotVisible(slot);
}
void World::compactDeferredQueue() {
    if(m_deferredQueue.size()<2)return;
    // Slots can be reused by ring rotation while an older deferred entry is
    // still queued. Sort+unique collapses those stale duplicates cheaply;
    // actual order does not matter because the stream re-sorts on release.
    std::sort(m_deferredQueue.begin(),m_deferredQueue.end());
    m_deferredQueue.erase(std::unique(m_deferredQueue.begin(),m_deferredQueue.end()),
                          m_deferredQueue.end());
    size_t w=0;
    for(int slot:m_deferredQueue) {
        if(slot<0||slot>=(int)m_slotDeferred.size())continue;
        if(!m_slotDeferred[slot]||!m_slotNeedsLoad[slot])continue;
        m_deferredQueue[w++]=slot;
    }
    m_deferredQueue.resize(w);
}
size_t World::deferredChunkLoads() const {
    size_t n=0;
    for(int slot:m_deferredQueue) {
        if(slot<0||slot>=(int)m_slotDeferred.size())continue;
        if(m_slotDeferred[slot]&&m_slotNeedsLoad[slot])++n;
    }
    return n;
}
void World::releaseDeferredLoads() {
    if(m_deferredQueue.empty())return;
    compactDeferredQueue();
    for(int slot:m_deferredQueue) {
        if(slot<0||slot>=(int)m_slotDeferred.size())continue;
        if(!m_slotDeferred[slot]||!m_slotNeedsLoad[slot])continue;
        m_slotDeferred[slot]=0;
        m_streamQueue.push_back(slot);
    }
    m_deferredQueue.clear();
    m_streamSorted=false;
    m_cellReadyDirty=true;
    if(!m_streamQueue.empty())m_catchUp=true;
}
void World::promoteVisibleDeferred() {
    if(m_deferredQueue.empty())return;
    if(!m_viewFrustumValid){compactDeferredQueue();return;}
    size_t w=0;bool any=false;
    for(int slot:m_deferredQueue) {
        if(slot<0||slot>=(int)m_slotDeferred.size())continue;
        if(!m_slotDeferred[slot]||!m_slotNeedsLoad[slot])continue;
        if(slotShouldStrongLoad(slot)) {
            m_slotDeferred[slot]=0;
            m_streamQueue.push_back(slot);
            any=true;
        } else {
            m_deferredQueue[w++]=slot;
        }
    }
    m_deferredQueue.resize(w);
    if(any){m_streamSorted=false;m_cellReadyDirty=true;}
}
void World::pollCompletedGeneration(double budgetMs,
                                    std::chrono::steady_clock::time_point t0,
                                    bool forceAll) {
    size_t i = 0;
    while (i < m_pendingGen.size()) {
        PendingChunkGen& pg = m_pendingGen[i];
        if (!pg.job->done.load(std::memory_order_acquire)) { ++i; continue; }
        PendingChunkGen cur = std::move(pg);
        m_pendingGen[i] = std::move(m_pendingGen.back());
        m_pendingGen.pop_back();
        const bool stale = cur.job->cancel.load(std::memory_order_relaxed) ||
                           cur.epoch != m_genEpoch;
        if (cur.slot >= 0 && cur.slot < (int)m_slotGenPending.size())
            m_slotGenPending[cur.slot] = 0;
        if (stale) continue;
        if (g_prepareBreakdown.enabled) ++g_prepareBreakdown.generated;
        if (cur.slot < 0 || cur.slot >= (int)m_slotNeedsLoad.size()) continue;
        int wx, wy, wz;
        windowChunkCoords(cur.slot, wx, wy, wz);
        if (winCX + wx != cur.job->cx || winCY + wy != cur.job->cy ||
            winCZ + wz != cur.job->cz)
            continue;
        std::unique_ptr<Chunk> out = std::move(cur.job->chunk);
        cacheGeneratedChunk(cur.job->cx, cur.job->cy, cur.job->cz, std::move(out));
        if (!m_slotNeedsLoad[cur.slot]) continue;
        rebuildWindowChunk(cur.slot);
        if (!forceAll && budgetMs < 1e8f &&
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count() >= budgetMs)
            break;
    }
}

void World::submitStreamGeneration(size_t maxInFlight, double budgetMs,
                                   std::chrono::steady_clock::time_point t0,
                                   bool forceAll,
                                   std::vector<std::shared_ptr<GenChunkJob>>* waitList) {
    while (!m_streamQueue.empty()) {
        if (maxInFlight && m_pendingGen.size() >= maxInFlight) break;
        int slot = m_streamQueue.back();
        m_streamQueue.pop_back();
        if (slot < 0 || slot >= (int)m_slotNeedsLoad.size()) continue;
        if (!m_slotNeedsLoad[slot] || m_slotDeferred[slot]) continue;
        if (!forceAll && visibleStreamingActive() && !slotShouldStrongLoad(slot)) {
            m_slotDeferred[slot] = 1;
            m_deferredQueue.push_back(slot);
            m_cellReadyDirty = true;
            continue;
        }
        if (slot < (int)m_slotGenPending.size() && m_slotGenPending[slot]) continue;
        int wx, wy, wz;
        windowChunkCoords(slot, wx, wy, wz);
        const int64_t ax = winCX + wx, ay = winCY + wy, az = winCZ + wz;
        if (chunkIsKnownEmpty(ax, ay, az) || findChunk(ax, ay, az)) {
            rebuildWindowChunk(slot);
        } else {
            auto job = std::make_shared<GenChunkJob>();
            job->cx = ax; job->cy = ay; job->cz = az;
            job->slot = slot; job->epoch = m_genEpoch;
            if (slot < (int)m_slotGenPending.size()) m_slotGenPending[slot] = 1;
            m_pendingGen.push_back(PendingChunkGen{job, slot, m_genEpoch});
            if (waitList) waitList->push_back(job);
            TerrainPool::instance().submit(std::move(job));
        }
        if (!forceAll && budgetMs < 1e8f &&
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count() >= budgetMs)
            break;
    }
}

void World::streamWindow(float budgetMs, bool forceAll) {
    // A non-streaming sync (tests, offline renderers, load screen upload)
    // always drains everything, regardless of the current velocity.
    if(!m_deferredQueue.empty()) {
        if(forceAll||!visibleStreamingActive()) releaseDeferredLoads();
        else if(m_deferredPromotePending) promoteVisibleDeferred();
    }
    m_deferredPromotePending=false;
    if(m_streamQueue.empty() && m_pendingGen.empty()) {
        if(m_deferredQueue.empty())m_catchUp=false;
        return;
    }
    if(!m_streamSorted) { // visible and near-the-view first: pop_back() takes it
        const float vx=m_viewPosition.x/CHUNK,vy=m_viewPosition.y/CHUNK,vz=m_viewPosition.z/CHUNK;
        std::sort(m_streamQueue.begin(),m_streamQueue.end(),[&](int a,int b){
            int ax,ay,az,bx,by,bz;windowChunkCoords(a,ax,ay,az);windowChunkCoords(b,bx,by,bz);
            float da=(ax+0.5f-vx)*(ax+0.5f-vx)+(ay+0.5f-vy)*(ay+0.5f-vy)+(az+0.5f-vz)*(az+0.5f-vz);
            float db=(bx+0.5f-vx)*(bx+0.5f-vx)+(by+0.5f-vy)*(by+0.5f-vy)+(bz+0.5f-vz)*(bz+0.5f-vz);
            // Make frustum-visible chunks sort as "closer" so pop_back()
            // picks them first: the loader is not purely proximity-driven
            // even at walking speed.
            if(!forceAll&&m_viewFrustumValid) {
                if(!slotVisible(a))da+=1e9f;
                if(!slotVisible(b))db+=1e9f;
            }
            return da>db; // descending: pop_back() takes the most urgent
        });
        m_streamSorted=true;
    }
    auto t0=std::chrono::steady_clock::now();
    if(forceAll) {
        constexpr size_t kForceBatch = 2048;
        for(;;) {
            submitStreamGeneration(kForceBatch, 1e9f, t0, true, nullptr);
            if(m_streamQueue.empty() && m_pendingGen.empty()) break;
            std::vector<std::shared_ptr<GenChunkJob>> pending;
            pending.reserve(m_pendingGen.size());
            for(const auto& pg:m_pendingGen) pending.push_back(pg.job);
            if(!pending.empty()) {
                auto tw=std::chrono::steady_clock::now();
                TerrainPool::instance().waitJobs(pending);
                if(g_prepareBreakdown.enabled)
                    g_prepareBreakdown.generateMs += std::chrono::duration<double,std::milli>(
                        std::chrono::steady_clock::now()-tw).count();
            }
            pollCompletedGeneration(1e9f, t0, true);
            if(m_streamQueue.empty() && m_pendingGen.empty()) break;
        }
        if(m_streamQueue.empty()&&m_deferredQueue.empty()&&m_pendingGen.empty())m_catchUp=false;
        return;
    }
    pollCompletedGeneration(budgetMs, t0, false);
    const size_t maxInFlight =
        (size_t)std::max(64, TerrainPool::instance().threadCount() * 32);
    submitStreamGeneration(maxInFlight, budgetMs, t0, false, nullptr);
    if(m_streamQueue.empty()&&m_pendingGen.empty()&&m_deferredQueue.empty())m_catchUp=false;
}
// The chunks just outside the render window, generated into the cache
// before the player needs them.
//
// The far-LOD grid covers the region beyond the render distance with coarse
// proxies, but the real chunks are still built when the window slides over
// them: the player walks into a proxy wall that turns into terrain chunk by
// chunk. The loading screen runs this in the background right after the
// window has been packed, so the terrain next to the render distance is
// already there when the player walks out of it.
//
// The prefetched chunks are a CACHE warm-up, not a part of the player's
// world: they are not marked as explored, so the save does not grow with
// the prefetch radius.
Chunk* World::prefetchChunk(int64_t cx,int64_t cy,int64_t cz) {
    if(Chunk* c=findChunk(cx,cy,cz))return c;
    int64_t sx=floorDiv(cx,SET_CHUNKS),sy=floorDiv(cy,SET_CHUNKS),
            sz=floorDiv(cz,SET_CHUNKS);
    I64Key set{sx,sy,sz};
    if(!m_loadedSets.count(set)) {
        // first access to this set: pull its save file into the cache (if any)
        m_loadedSets.insert(set);
        save_set_load_into(*this,sx,sy,sz);
        if(Chunk* c=findChunk(cx,cy,cz))return c;
    }
    // No saved chunk here. Known-empty vertical bands and generated
    // all-air chunks are skipped: prefetch is only a cache warm-up and
    // should not fill the cache/memory with chunks that draw nothing.
    if(!m_terrainEnabled || terrainChunkGuaranteedEmpty(cx,cy,cz)) return nullptr;
    auto ch=std::make_unique<Chunk>();
    terrainGenerateChunk(cx,cy,cz,*ch);
    if(ch->isEmpty()) return nullptr;
    Chunk* p=ch.get();
    m_cache.emplace(I64Key{cx,cy,cz},std::move(ch));
    return p;
}
void World::prefetchBeyondWindow(int radiusChunks, double budgetMs) {
    if(radiusChunks<=0)return;
    const int64_t lo[3]={winCX,winCY,winCZ};
    const int64_t hi[3]={winCX+winChunksX,winCY+winChunksY,winCZ+winChunksZ};
    // the Chebyshev distance of a chunk to the window (0 inside it)
    auto distanceToWindow=[&](int64_t x,int64_t y,int64_t z)->int64_t{
        const int64_t p[3]={x,y,z};
        int64_t d=0;
        for(int a=0;a<3;++a){
            const int64_t v=p[a]<lo[a]?lo[a]-p[a]:(p[a]>=hi[a]?p[a]-hi[a]+1:0);
            if(v>d)d=v;
        }
        return d;
    };
    // count the shell first: the loading screen shows the progress
    int64_t total=0;
    for(int d=1;d<=radiusChunks;++d)
        for(int64_t z=lo[2]-d;z<hi[2]+d;++z)
        for(int64_t y=lo[1]-d;y<hi[1]+d;++y)
        for(int64_t x=lo[0]-d;x<hi[0]+d;++x)
            if(distanceToWindow(x,y,z)==d)++total;
    m_prefetchTotal.store((int)total,std::memory_order_relaxed);
    m_prefetchDone.store(0,std::memory_order_relaxed);
    auto t0=std::chrono::steady_clock::now();
    for(int d=1;d<=radiusChunks;++d) {
        for(int64_t z=lo[2]-d;z<hi[2]+d;++z)
        for(int64_t y=lo[1]-d;y<hi[1]+d;++y)
        for(int64_t x=lo[0]-d;x<hi[0]+d;++x) {
            if(distanceToWindow(x,y,z)!=d)continue;
            if(!findChunk(x,y,z)) prefetchChunk(x,y,z);
            m_prefetchDone.fetch_add(1,std::memory_order_relaxed);
        }
        if(std::chrono::duration<double,std::milli>(
               std::chrono::steady_clock::now()-t0).count()>=budgetMs)break;
    }
}
// one bit per 8x8x8-chunk acceleration cell of the window; 1 = the fine
// geometry is built (traceFar skips the cell), 0 = render the far proxy.
// Matches traceFar's addressing: (windowChunk + originMod) / span.
void World::updateCellReady(bool forceReplace) {
    if(!forceReplace&&!m_cellReadyDirty)return;
    if(m_streamQueue.empty()&&m_deferredQueue.empty()&&m_pendingGen.empty()) {
        if(m_cellReadyOn||forceReplace){rt_set_cell_ready(nullptr,0,0,0,0,nullptr);m_cellReadyOn=false;}
        m_cellReadyDirty=false;
        return;
    }
    // Fine streaming readiness is per chunk. Reusing RT3's 8-chunk cell
    // span marked seven already-built neighbours as missing whenever one
    // chunk streamed in, so the coarse proxy showed through fine buildings.
    constexpr int span=1; // chunks per mask cell edge
    const int mod3[3]={(int)(((winCX%span)+span)%span),
                       (int)(((winCY%span)+span)%span),
                       (int)(((winCZ%span)+span)%span)};
    const int dim[3]={(mod3[0]+winChunksX+span-1)/span,
                      (mod3[1]+winChunksY+span-1)/span,
                      (mod3[2]+winChunksZ+span-1)/span};
    std::vector<uint64_t> mask(((size_t)dim[0]*dim[1]*dim[2]+63)/64,~0ull);
    auto markMissing=[&](int slot){
        if(slot<0||slot>=(int)m_slotNeedsLoad.size()||!m_slotNeedsLoad[slot])return;
        int x,y,z;windowChunkCoords(slot,x,y,z);
        size_t bit=(((size_t)((mod3[2]+z)/span)*dim[1]+
                     (size_t)((mod3[1]+y)/span))*dim[0]+
                    (size_t)((mod3[0]+x)/span));
        mask[bit>>6]&=~(1ull<<(bit&63));
    };
    for(int slot:m_streamQueue) markMissing(slot);
    for(const auto& pg:m_pendingGen) markMissing(pg.slot);
    for(int slot:m_deferredQueue) {
        if(slot>=0&&slot<(int)m_slotDeferred.size()&&m_slotDeferred[slot])
            markMissing(slot);
    }
    rt_set_cell_ready(mask.data(),dim[0],dim[1],dim[2],span,mod3);
    m_cellReadyOn=true;m_cellReadyDirty=false;
}
void World::setLOD(bool enabled,int start,int radius) {
    start=std::max(2,std::min(128,start));radius=std::max(16,std::min(1024,radius));
    if(enabled==m_lodEnabled && start==m_lodStart && radius==m_farRadius)return;
    bool levelChanged=enabled!=m_lodEnabled||start!=m_lodStart;
    if(levelChanged && m_packed)for(int i=0;i<(int)winMeta.size();++i)m_pendingMesh.push_back(i);
    m_lodEnabled=enabled;m_lodStart=start;m_farRadius=radius;m_farDirty=true;++m_renderVersion;
    if(!enabled) {m_far={};rt_upload_far(nullptr,0,0.f);}
    rt_set_window(winChunksX,winChunksY,winChunksZ,ringX,ringY,ringZ,enabled?(float)start*CHUNK:0.f);
}
void World::setViewPosition(float3 position) {
    m_viewSpecified=true;
    m_viewWinCX=winCX;m_viewWinCY=winCY;m_viewWinCZ=winCZ;
    m_viewEye=position; // exact eye for frustum culling (m_viewPosition is snapped)
    position=f3(floorf(position.x/CHUNK)*CHUNK+4,floorf(position.y/CHUNK)*CHUNK+4,floorf(position.z/CHUNK)*CHUNK+4);
    if(len3(position-m_viewPosition)>.01f){m_viewPosition=position;m_viewChanged=true;m_streamSorted=false;}
}
void World::setViewFrustum(float3 forward, float tanHalfFovY, float aspect) {
    if(len3(forward)>1e-6f) {
        const float3 nf=norm3(forward);
        if(len3(nf-m_viewForward)>1e-4f){
            m_viewForward=nf;
            float3 r=cross3(nf,f3(0,1,0));
            if(len3(r)<1e-5f)r=f3(1,0,0);else r=norm3(r);
            m_viewRight=r;
            m_viewUp=norm3(cross3(r,nf));
            m_streamSorted=false;
            m_deferredPromotePending=true;
        }
    }
    const float nfov=std::max(0.01f,std::min(4.f,tanHalfFovY));
    const float nasp=std::max(0.05f,std::min(16.f,aspect));
    if(m_viewFrustumValid && (fabsf(nfov-m_viewTanHalfFovY)>1e-4f ||
                              fabsf(nasp-m_viewAspect)>1e-4f)) {
        // A wider field of view can expose parked chunks even when the view
        // direction did not change.
        m_streamSorted=false;
        m_deferredPromotePending=true;
    }
    m_viewTanHalfFovY=nfov;
    m_viewAspect=nasp;
    m_viewFrustumValid=true;
}
void World::setViewVelocity(float3 velocity) {
    m_viewVelocity=velocity;
    const float speed=len3(velocity);
    if(!m_highSpeed) {
        if(speed>STREAM_HIGH_SPEED_ENTER){m_highSpeed=true;probeCache.clear();}
    } else if(speed<STREAM_HIGH_SPEED_EXIT) {
        m_highSpeed=false;
        // Under the visible-only policy the parked chunks stay parked until
        // the frustum turns towards them; releasing them here would load the
        // whole invisible window whenever the camera pauses.
        if(!m_visibleOnly) releaseDeferredLoads();
    }
}
void World::setVisibleOnlyLoading(bool on) {
    if(m_visibleOnly==on)return;
    m_visibleOnly=on;
    if(on) {
        // Turning the mode on while already inside a window: reclassify the
        // remaining stream queue on the next sync.
        m_streamSorted=false;
        m_deferredPromotePending=true;
    } else {
        releaseDeferredLoads();
    }
}
int World::chunkLODLevel(int slot) const {
    if(!m_lodEnabled)return 0;
    // The tier ladder is shared with the device DDA (render_device.cuh):
    // 0 = the fine cells, 1 = the 2-block proxy, 2 = the 4-block proxy.
    // The far tier used to hang off a window-size constant on the device
    // while the host only knew three levels, so the two backends disagreed
    // about the same chunk - and the middle tier was dead code in the
    // default setup.
    int x,y,z;windowChunkCoords(slot,x,y,z);
    float distance=std::max({fabsf((x*CHUNK+4)-m_viewPosition.x),fabsf((y*CHUNK+4)-m_viewPosition.y),fabsf((z*CHUNK+4)-m_viewPosition.z)});
    if(distance>m_lodStart*CHUNK*2)return 2;
    if(distance>m_lodStart*CHUNK)return 1;
    return 0;
}
// progress of the running far-grid build: the bands are built one after
// the other, each sweeping its columns z-major (the loading screen's LOD
// view sweeps with the same order)
static std::atomic<int> g_farColsDone{0};
static std::atomic<int> g_farColsTotal{0};

// The far terrain is drawn from concentric square bands of cells around the
// view: the finest band sits just outside the render window (half-chunk
// cells), the next one uses one cell per chunk, the outermost one half that
// again. A band that a finer band already covers completely is dropped, so
// the default radius keeps exactly the two bands the game has always had.
//
// The Y axis of a band is a slab: only the rows that carry something are
// stored. The empty air above the terrain must not be paid for - that is
// what keeps a 1024 chunk radius inside a sane amount of memory.
struct BandPlan { int cellBlocks; int half; bool sky; bool cube; };

// the bands of a far radius: the fine ring, the chunk band and the coarse
// shell. The chunk band always exists: it is the one that carries the saved
// proxies and the live edits, one cell per chunk. The coarse shell only
// appears when the radius reaches past the chunk band.
static int planBands(int radius,int winHalf,BandPlan plans[3]) {
    const int nearHalf =std::min(radius,std::max(64,winHalf+8));
    const int chunkHalf=std::min(radius,256);
    // The coarse shell halves its resolution as it grows: its cell count
    // stays at 512 per axis, so a 1024 chunk radius does not turn into a
    // million-cell walk (and the grid stays small enough to stay cached).
    int shellBlocks=16;
    while(2*radius*CHUNK/shellBlocks>512) shellBlocks*=2;
    const int shellAlign=std::max(1,shellBlocks/CHUNK);
    const int farHalf  =(radius/shellAlign)*shellAlign;
    int n=0;
    plans[n++]={4,nearHalf,true,true};
    plans[n++]={8,chunkHalf,false,false};
    if(farHalf>chunkHalf) plans[n++]={shellBlocks,farHalf,false,false};
    return n;
}

// the band row that holds the world block row y
static inline int bandRowOf(int64_t y,int64_t oby,int cellBlocks) {
    return (int)floorDiv(y-oby,cellBlocks);
}

// One band: the terrain column of every cell, then the slab that holds
// them. The columns are sampled first, so the slab can be cut down to the
// rows that really carry something.
static void buildBand(FarBand& b,bool sky) {
    const int cb=b.cellBlocks,size=b.size;
    const int64_t obx=b.ox*CHUNK,oby=b.oy*CHUNK,obz=b.oz*CHUNK;
    struct Col { int top; uint8_t surf; uint8_t water; };
    std::vector<Col> cols;
    int maxTop=INT_MIN,maxSea=INT_MIN;
    // a band that floats above the terrain carries only the sky islands
    const bool skipTerrain=b.oy>=16;
    if(!skipTerrain) {
        cols.resize((size_t)size*size);
        for(int z=0;z<size;++z) {
            for(int x=0;x<size;++x) {
                int top;uint8_t surface;bool water;
                terrainLODColumn(obx+(int64_t)x*cb+cb/2,obz+(int64_t)z*cb+cb/2,
                                 top,surface,water);
                cols[(size_t)z*size+x]=Col{top,surface,(uint8_t)(water?1:0)};
                if(top>maxTop)maxTop=top;
                if(water)maxSea=std::max(maxSea,bandRowOf(0,oby,cb));
            }
            g_farColsDone.fetch_add(size,std::memory_order_relaxed);
        }
    } else g_farColsDone.fetch_add(size*size,std::memory_order_relaxed);
    // the rows the band keeps: the world bottom up to the highest terrain
    int rowLo=0,rowHi=-1;
    if(!skipTerrain) {
        rowLo=std::max(0,bandRowOf(GEN_MIN_Y,oby,cb));
        const int rTop=std::min(size-1,bandRowOf(maxTop,oby,cb));
        const int rSea=(maxSea==INT_MIN)?-1:std::min(size-1,maxSea);
        rowHi=std::max(rTop,rSea);
        if(rowHi<rowLo){rowLo=0;rowHi=-1;}
    }
    b.minY=rowLo;b.maxY=rowHi;
    b.row0=b.cube?0:rowLo;
    b.rows=b.cube?size:std::max(0,rowHi-rowLo+1);
    b.cells.assign((size_t)size*size*b.rows,MAT_EMPTY);
    // the terrain columns: stone up to the surface, water up to the sea
    if(!skipTerrain) {
        for(int z=0;z<size;++z)
            for(int x=0;x<size;++x) {
                const Col& c=cols[(size_t)z*size+x];
                const int top=std::min(rowHi,bandRowOf(c.top,oby,cb));
                for(int r=rowLo;r<=top;++r)
                    b.set(x,r,z,r==top?c.surf:(uint8_t)MAT_STONE);
                if(c.water) {
                    const int sea=bandRowOf(0,oby,cb);
                    for(int r=top+1;r<=std::min(sea,rowHi);++r)
                        b.set(x,r,z,MAT_WATER);
                }
            }
    }
    // the floating islands: only the fine band carries them (a coarse band
    // would have to pay for the empty rows between them and the terrain)
    if(sky) {
        for(int z=0;z<size;++z)
            for(int x=0;x<size;++x) {
                int64_t spans[6];
                const int n=skyLODSpans(obx+(int64_t)x*cb+cb/2,
                                        obz+(int64_t)z*cb+cb/2,spans);
                for(int i=0;i<n;++i) {
                    const int64_t y0=spans[i*2],y1=spans[i*2+1]-1;
                    if(y1<oby||y0>=oby+(int64_t)size*cb)continue;  // outside
                    const int r0=std::max(0,bandRowOf(y0,oby,cb));
                    const int r1=std::min(size-1,bandRowOf(y1,oby,cb));
                    for(int r=r0;r<=r1;++r)
                        b.set(x,r,z,r==r1?MAT_GRASS:MAT_STONE);
                    if(r0<=r1){b.minY=std::min(b.minY,r0);b.maxY=std::max(b.maxY,r1);}
                }
            }
    }
}

// the build of one band: the whole grid is walked column by column
static FarBand runBandJob(const World::FarJob& j) {
    FarBand b;
    b.cellBlocks=j.cellBlocks;b.cube=j.cube;
    b.ox=j.cx-j.half;b.oy=j.cy-j.half;b.oz=j.cz-j.half;
    b.size=2*j.half*CHUNK/j.cellBlocks;
    buildBand(b,j.sky);
    return b;
}
void World::overlayFarEdits() {
    FarBand* b=m_far.chunkBand();
    if(!b)return;
    for(auto& entry:m_cache) {
        const auto& k=entry.first; const auto& c=*entry.second;
        if(!c.dirty&&!c.snapshot) continue;
        int x,row,z;
        if(!b->cellOf(k.x,k.y,k.z,x,row,z))continue;
        // the edit can sit above the terrain: the slab grows for it
        if(!b->growTo(row))continue;
        uint8_t mats[CHUNK_CELLS];
        for(int i=0;i<CHUNK_CELLS;++i) mats[i]=c.cells[i]==MAT_SUBDIV?(c.subdiv[i]>=0?lodSubMaterial(&c.sub[(size_t)c.subdiv[i]*SUB_CELLS]):0):c.cells[i];
        uint8_t proxy=dominant(mats,CHUNK_CELLS);
        b->set(x,row,z,proxy);
        if(proxy){b->minY=std::min(b->minY,row);b->maxY=std::max(b->maxY,row);}
    }
}
// The bands follow the view on their own cadence: the fine ring every few
// chunks (it sits right outside the render window), the coarse shell only
// every few hundred (its half width is that big, and rebuilding it costs
// a million terrain columns).
void World::beginFarLOD() {
    if(!m_lodEnabled || m_farFuture.valid() || !m_terrainEnabled)return;
    const int winHalf=std::max({winChunksX,winChunksY,winChunksZ})/2;
    BandPlan plans[3];
    const int n=planBands(m_farRadius,winHalf,plans);
    if(m_far.bandCount!=n){m_far=FarLODData{};m_far.bandCount=n;}
    std::vector<FarJob> jobs;
    for(int i=0;i<n;++i) {
        const int align=std::max(1,plans[i].cellBlocks/CHUNK);
        const int64_t cx=(winCX+(int64_t)floorf(m_viewPosition.x/CHUNK))/align*align;
        const int64_t cy=(winCY+(int64_t)floorf(m_viewPosition.y/CHUNK))/align*align;
        const int64_t cz=(winCZ+(int64_t)floorf(m_viewPosition.z/CHUNK))/align*align;
        const FarBand& b=m_far.bands[i];
        // the band is still good enough while the view stayed inside its
        // own slack (a quarter of its half width)
        const int64_t slack=std::max(4,plans[i].half/8);
        if(b.size>0 && b.cellBlocks==plans[i].cellBlocks &&
           std::abs(b.ox+plans[i].half-cx)<slack &&
           std::abs(b.oy+plans[i].half-cy)<slack &&
           std::abs(b.oz+plans[i].half-cz)<slack) continue;
        FarJob j;
        j.index=i;j.cx=cx;j.cy=cy;j.cz=cz;j.half=plans[i].half;
        j.cellBlocks=plans[i].cellBlocks;j.sky=plans[i].sky;j.cube=plans[i].cube;
        jobs.push_back(j);
    }
    if(jobs.empty())return;
    g_farColsDone.store(0,std::memory_order_relaxed);
    int total=0;
    for(const auto& j:jobs) {
        const int cells=2*j.half*CHUNK/j.cellBlocks;
        total+=cells*cells;
    }
    g_farColsTotal.store(total,std::memory_order_relaxed);
    m_farFuture=std::async(std::launch::async,[jobs,dir=m_sceneDirectory]() {
        std::vector<std::pair<int,FarBand>> out;
        out.reserve(jobs.size());
        for(const auto& j:jobs) {
            FarBand b=runBandJob(j);
            // the saved proxies overlay the chunk band
            if(b.cellBlocks==CHUNK)save_read_far_lod(b,dir);
            out.emplace_back(j.index,std::move(b));
        }
        return out;
    });
}
// upload the LOD bands (the origins are window-local blocks)
static void uploadFarGrid(const FarLODData& f,int64_t winCX,int64_t winCY,int64_t winCZ,
                          float distance) {
    FarBandUpload up[3];
    for(int i=0;i<3;++i) {
        const FarBand& b=f.bands[i];
        up[i].cells=b.cells.empty()?nullptr:b.cells.data();
        up[i].size=b.size;
        up[i].rows=b.rows;
        up[i].row0=b.row0;
        up[i].cellBlocks=b.cellBlocks;
        up[i].minY=b.minY;
        up[i].maxY=b.maxY;
        up[i].origin=f3((float)((b.ox-winCX)*CHUNK),(float)((b.oy-winCY)*CHUNK),
                        (float)((b.oz-winCZ)*CHUNK));
    }
    rt_upload_far(up,f.bandCount,distance);
}
void World::updateFarLOD(bool wait) {
    if(!m_lodEnabled)return;
    if(!m_terrainEnabled) {
        if(m_far.size) {
            m_far=FarLODData{};
            rt_upload_far(nullptr,0,0.f);
        }
        m_farDirty=false;
        m_farRefreshOnSlide=false;
        return;
    }
    if(m_farFuture.valid() &&
       (wait||m_farFuture.wait_for(std::chrono::seconds(0))==std::future_status::ready)) {
        auto ready=m_farFuture.get();
        for(auto& r:ready) if(r.first>=0&&r.first<3) m_far.bands[r.first]=std::move(r.second);
        m_far.size=m_farRadius*2;
        overlayFarEdits();
        uploadFarGrid(m_far,winCX,winCY,winCZ,(float)m_farRadius*CHUNK);
        m_farDirty=false;m_farRefreshOnSlide=false;++m_renderVersion;
    }
    if(!m_farFuture.valid()) {
        if(m_farDirty && m_far.size) {
            overlayFarEdits();
            uploadFarGrid(m_far,winCX,winCY,winCZ,(float)m_farRadius*CHUNK);
            m_farDirty=false;m_farRefreshOnSlide=false;++m_renderVersion;
        }
        beginFarLOD();
        if(wait&&m_farFuture.valid()){updateFarLOD(true);return;}
    }
    // the window slid: the bands move with it (the data stays put)
    for(int i=0;i<3;++i) {
        const FarBand& b=m_far.bands[i];
        if(!b.size)continue;
        rt_set_far_origin(i,f3((float)((b.ox-winCX)*CHUNK),(float)((b.oy-winCY)*CHUNK),
                              (float)((b.oz-winCZ)*CHUNK)));
    }
}
void World::waitFarLOD(){updateFarLOD(true);}
void World::tickFarLOD(){updateFarLOD(false);}
float World::farBuildProgress() const {
    int total=g_farColsTotal.load(std::memory_order_relaxed);
    if(total<=0)return 1.f;
    int done=g_farColsDone.load(std::memory_order_relaxed);
    return done>=total?1.f:(float)done/(float)total;
}
float World::farCoarseProgress() const { return farBuildProgress(); }

// The cached stable light is only valid for the daylight it accumulated
// under. A significant change (the sun rising, setting or passing a cloud
// bank of the day cycle) re-accumulates: every probe's weight is zeroed and
// the fresh 1/16 sampling rebuilds them within a few frames.
void World::resetProbes() {
    if (!rt_light_cache_enabled() || !m_probesEnabled) {
        m_probesUploaded = false;
        return;
    }
    // The window probe mirror is 256 MB at the default 32^3 render
    // distance. Zeroing it on the CPU and uploading it every time the
    // daylight changes was a ~90 ms synchronous stall during play. Zero the
    // device buffer with one async memset and mark the host copy invalid;
    // slots are re-seeded from a zero source (or a copied fresh probe) when
    // they are rebuilt, and a full upload on a world switch zeroes the
    // invalid host slots first.
    probeCache.clear();
    m_probeInvalid.assign(m_probeInvalid.size(),1);
    m_pendingProbeSlots.clear();
    m_pendingProbeClear.clear();
    if (m_probesUploaded) rt_reset_probes();
}
void World::syncGPU(bool stream) {
    const bool reportSyncStats = std::getenv("VOXELRT_WORLD_SYNC_STATS") != nullptr;
    auto syncClock = std::chrono::steady_clock::now();
    double prepareMs=0, lodMs=0, streamMs=0, backendMs=0;
    g_prepareBreakdown = PrepareBreakdown{};
    g_prepareBreakdown.enabled = reportSyncStats;
    auto markPhase = [](auto start) { return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(); };
    static World* active=nullptr;
    bool switched=active!=this;
    if(switched){m_fullUpload=true;m_spheresDirty=true;active=this;}
    if(windowDirty || !m_dirtyChunks.empty() || !m_pendingMesh.empty() ||
       !m_streamQueue.empty() || !m_pendingGen.empty() || m_spheresDirty || m_fullUpload || switched ||
       (m_viewChanged&&rt_backend()==RT_BACKEND_OPTIX))rt_wait();
    auto phaseStart=std::chrono::steady_clock::now();
    const bool streamFullRebuild = stream && windowDirty;
    if(streamFullRebuild) m_streamFullBuild = true;
    prepareWindow();
    m_streamFullBuild = false;
    if(reportSyncStats)prepareMs=markPhase(phaseStart);
    phaseStart=std::chrono::steady_clock::now();
    refreshLODPools(); // after the (re)pack: ring layout matches m_viewPosition
    if(reportSyncStats)lodMs=markPhase(phaseStart);
    // slides stream in: entering chunks rebuild a frame slice at a time in
    // the game (stream), or all at once for tests/offline renderers
    phaseStart=std::chrono::steady_clock::now();
    const float streamBudget=!stream?1e9f:
        ((m_highSpeed||m_visibleOnly)?STREAM_FAST_BUDGET_MS:
         (m_catchUp?STREAM_CATCHUP_BUDGET_MS:STREAM_NORMAL_BUDGET_MS));
    streamWindow(streamBudget,!stream);
    if(reportSyncStats)streamMs=markPhase(phaseStart);
    rt_set_cloud_active(m_windowCloudChunks > 0);
    if (m_cloudMirrorDirty) {
        if (m_windowCloudChunks > 0)
            rt_upload_cloud_cells(winLarge.data(), winChunksX, winChunksY, winChunksZ);
        else
            rt_upload_cloud_cells(nullptr, 0, 0, 0);
        m_cloudMirrorDirty = false;
    }
    rt_set_window(winChunksX,winChunksY,winChunksZ,ringX,ringY,ringZ,
                  m_lodEnabled?(float)m_lodStart*CHUNK:0.f,
                  m_pendingGpuShift.x,m_pendingGpuShift.y,m_pendingGpuShift.z);
    m_pendingGpuShift=f3(0,0,0);
    phaseStart=std::chrono::steady_clock::now();
    if(rt_backend()==RT_BACKEND_OPTIX) {
        // OptiX builds triangles from the host mirror, but the shader still
        // reads the chunk meta table (cloud chunk occupancy, LOD, far
        // fallback). Keep the device meta mirror in sync like the DDA path.
        if(m_fullUpload || switched) rt_upload_meta(winMeta.data(),(int)winMeta.size());
        else if(!m_pendingChunks.empty()) rt_upload_meta_slots(winMeta.data(),m_pendingChunks.data(),(int)m_pendingChunks.size());
        if(m_fullUpload){for(int i=0;i<(int)winMeta.size();++i){m_pendingMesh.push_back(i);m_forcedMesh.push_back(i);}uniqueIndices(m_pendingMesh);uniqueIndices(m_forcedMesh);}
        if(!rt_optix_sync(*this))return;
    } else {
        if(m_fullUpload) {
            rt_upload_world(winLarge.data(),winSubdiv.data(),winPool.data(),winSubMask.data(),winChunksX,winChunksY,winChunksZ,winPoolNum);
            rt_upload_meta(winMeta.data(),(int)winMeta.size());m_lastUploadedChunks=winMeta.size();
        } else {
            rt_upload_updates(m_pendingChunks.data(),(int)m_pendingChunks.size(),winLarge.data(),winSubdiv.data(),winMeta.data(),m_pendingSlots.data(),(int)m_pendingSlots.size(),winPool.data(),winSubMask.data());
            m_lastUploadedChunks=m_pendingChunks.size();
        }
    }
    if(rt_backend()==RT_BACKEND_RT3) {
        // the RT3 backend reads the voxel mirror on the device, so the plan
        // is made after the upload
        if(m_fullUpload){for(int i=0;i<(int)winMeta.size();++i){m_pendingMesh.push_back(i);m_forcedMesh.push_back(i);}uniqueIndices(m_pendingMesh);uniqueIndices(m_forcedMesh);}
        rt3_sync_world(*this);
    }
    if(reportSyncStats)backendMs=markPhase(phaseStart);
    if(m_spheresDirty||m_fullUpload) {
        rebuildWindowSpheres();rt_upload_spheres(winSpheres.data(),(int)winSpheres.size());
    }
    if(m_volDirty||m_fullUpload||switched) {
        rt_upload_vol_entities(volEntities.empty()?nullptr:volEntities.data(),
                               (int)volEntities.size(),
                               originX(),originY(),originZ());
        m_volDirty=false;
    }
    // stable light: the probe buffer is one device allocation shared by every
    // World -- after a switch the incoming world's lighting must be restored.
    // The cache can be switched off at runtime: no probe traffic then (the
    // device world nulls its probe pointer, so GI runs fully fresh).
    {
        int chunkCount=(int)(winProbes.size()/PROBES_PER_CHUNK);
        if(chunkCount>0 && rt_light_cache_enabled()) {
            if(!m_probesUploaded || switched) {
                // A world switch uploads the whole host probe mirror; make
                // sure slots skipped during fast slides are zero first.
                if(m_probesEnabled && (int)m_probeInvalid.size()>=chunkCount) {
                    for(int s=0;s<chunkCount;++s) if(m_probeInvalid[s]) {
                        std::memset(&winProbes[(size_t)s*PROBES_PER_CHUNK],0,
                                    PROBES_PER_CHUNK*sizeof(float4));
                        m_probeInvalid[s]=0;
                    }
                }
                rt_upload_probes(winProbes.data(),chunkCount);
                m_probesUploaded=true;
            } else {
                if(!m_pendingProbeClear.empty()) {
                    uniqueIndices(m_pendingProbeClear);
                    rt_clear_probes(m_pendingProbeClear.data(),
                                    (int)m_pendingProbeClear.size());
                }
                if(!m_pendingProbeSlots.empty()) {
                    uniqueIndices(m_pendingProbeSlots);
                    rt_upload_probes(winProbes.data(),chunkCount,
                                     m_pendingProbeSlots.data(),
                                     (int)m_pendingProbeSlots.size());
                }
            }
        } else if(rt_light_cache_enabled()) {
            // The host mirror is gone (budget): the device copy MUST go
            // with it. A stale device buffer would keep serving (and
            // re-accumulating!) cached light with no invalidation path at
            // all - the cache cannot be turned off by half. Cheap no-op
            // once the buffer is released.
            rt_upload_probes(nullptr,0);
            m_probesUploaded=false;
        }
        m_pendingProbeSlots.clear();
        m_pendingProbeClear.clear();
    }
    bool hadUpdates=m_fullUpload||!m_pendingChunks.empty()||m_spheresDirty;
    m_viewChanged=false;
    m_fullUpload=false;clearPending();
    if(hadUpdates)++m_renderVersion;
    // the readiness mask describes the uploaded mirror: refresh it after the
    // uploads, and on a world switch replace whatever the old world left
    updateCellReady(switched);
    if(switched) {
        // Each World owns a different far grid. Never render another scene's
        // proxies while this world's asynchronous terrain is still building.
        if(m_lodEnabled && m_far.size) {
            overlayFarEdits();
            uploadFarGrid(m_far,winCX,winCY,winCZ,(float)m_farRadius*CHUNK);
            m_farDirty=false;m_farRefreshOnSlide=false;
        } else rt_upload_far(nullptr,0,0.f);
    }
    updateFarLOD();
    if(reportSyncStats)fprintf(stderr,"world_sync_stats prepare_ms=%.3f ensure_ms=%.3f save_load_ms=%.3f generate_ms=%.3f build_meta_ms=%.3f cache_hit=%llu cache_miss=%llu save_loads=%llu generated=%llu meta_builds=%llu lod_ms=%.3f stream_ms=%.3f backend_ms=%.3f total_ms=%.3f cache_chunks=%zu\n",
        prepareMs,g_prepareBreakdown.ensureMs,g_prepareBreakdown.saveLoadMs,g_prepareBreakdown.generateMs,g_prepareBreakdown.buildMetaMs,
        (unsigned long long)g_prepareBreakdown.cacheHits,(unsigned long long)g_prepareBreakdown.cacheMisses,
        (unsigned long long)g_prepareBreakdown.saveLoads,(unsigned long long)g_prepareBreakdown.generated,
        (unsigned long long)g_prepareBreakdown.metaBuilds,lodMs,streamMs,backendMs,markPhase(syncClock),m_cache.size());
}

namespace {

inline float3 closestFaceCPU(float3 local, float size) {
    float dx = fminf(local.x, size - local.x);
    float dy = fminf(local.y, size - local.y);
    float dz = fminf(local.z, size - local.z);
    if (dx <= dy && dx <= dz) return f3(local.x < size * 0.5f ? -1.f : 1.f, 0, 0);
    if (dy <= dz)             return f3(0, local.y < size * 0.5f ? -1.f : 1.f, 0);
    return f3(0, 0, local.z < size * 0.5f ? -1.f : 1.f);
}

// sub-cell DDA within one large cell (CPU mirror of the device version)
bool traceSubCPU(const uint8_t* sub, float3 o, float3 d, int px, int py, int pz,
                 float tEnter, float tExit, Pick& out, bool ignoreWater) {
    const float S = SMALL_SIZE;
    float3 base = f3((float)px, (float)py, (float)pz);
    float3 p = o + d * (tEnter + 1e-4f);
    float3 local = (p - base) * (float)SUB_SCALE;
    int cx = (int)clampf(floorf(local.x), 0.f, 7.f);
    int cy = (int)clampf(floorf(local.y), 0.f, 7.f);
    int cz = (int)clampf(floorf(local.z), 0.f, 7.f);
    int stepx = d.x > 0 ? 1 : -1, stepy = d.y > 0 ? 1 : -1, stepz = d.z > 0 ? 1 : -1;
    float tdx = fabsf(S / d.x), tdy = fabsf(S / d.y), tdz = fabsf(S / d.z);
    float tmx = ((base.x + (float)(cx + (stepx > 0 ? 1 : 0)) * S) - o.x) / d.x;
    float tmy = ((base.y + (float)(cy + (stepy > 0 ? 1 : 0)) * S) - o.y) / d.y;
    float tmz = ((base.z + (float)(cz + (stepz > 0 ? 1 : 0)) * S) - o.z) / d.z;
    float t = tEnter;
    int lastAxis = -1;
    for (int i = 0; i < 26; ++i) {
        uint8_t m = sub[(cz * SUB_SCALE + cy) * SUB_SCALE + cx];
        if (m == MAT_WATER && ignoreWater) {
            // The eye is inside this water body; keep looking through it.
        } else if (m != MAT_EMPTY) {
            out.hit = true; out.isSmall = true;
            out.cx = px; out.cy = py; out.cz = pz;
            out.sx = cx; out.sy = cy; out.sz = cz;
            out.t = t;
            float3 hp = o + d * t;
            out.px = hp.x; out.py = hp.y; out.pz = hp.z;
            float3 n;
            if (lastAxis == 0)      n = f3(-(float)stepx, 0, 0);
            else if (lastAxis == 1) n = f3(0, -(float)stepy, 0);
            else if (lastAxis == 2) n = f3(0, 0, -(float)stepz);
            else n = closestFaceCPU(hp - (base + f3(cx * S, cy * S, cz * S)), S);
            out.nx = n.x; out.ny = n.y; out.nz = n.z;
            return true;
        }
        if (tmx < tmy && tmx < tmz)      { t = tmx; tmx += tdx; cx += stepx; lastAxis = 0; }
        else if (tmy < tmz)              { t = tmy; tmy += tdy; cy += stepy; lastAxis = 1; }
        else                             { t = tmz; tmz += tdz; cz += stepz; lastAxis = 2; }
        if (t > tExit) return false;
        if ((unsigned)cx > 7u || (unsigned)cy > 7u || (unsigned)cz > 7u) return false;
    }
    return false;
}

} // namespace

bool worldRaycast(World& w, float3 o, float3 d, float maxDist, Pick& out) {
    out = Pick{};
    // sanitize direction
    if (fabsf(d.x) < 1e-9f) d.x = d.x < 0 ? -1e-9f : 1e-9f;
    if (fabsf(d.y) < 1e-9f) d.y = d.y < 0 ? -1e-9f : 1e-9f;
    if (fabsf(d.z) < 1e-9f) d.z = d.z < 0 ? -1e-9f : 1e-9f;

    // all three axes are unbounded; the walk is limited by maxDist only
    float t0 = 0.f, t1 = maxDist;
    bool voxelHit = false;
    // When the eye is under water, the cell at the ray origin is MAT_WATER.
    // Picking it at t=0 made the crosshair unable to reach the seafloor. Keep
    // water pickable from the air, but ignore it along a submerged view.
    const int osx=(int)floorf(o.x*SUB_SCALE), osy=(int)floorf(o.y*SUB_SCALE),
              osz=(int)floorf(o.z*SUB_SCALE);
    const bool eyeInWater = w.voxelAtSmall(osx,osy,osz)==MAT_WATER;
    if (t0 < t1) {
        float3 p = o + d * (t0 + 1e-5f);
        int cx = (int)floorf(p.x);
        int cy = (int)floorf(p.y);
        int cz = (int)floorf(p.z);
        int stepx = d.x > 0 ? 1 : -1, stepy = d.y > 0 ? 1 : -1,
            stepz = d.z > 0 ? 1 : -1;
        float tdx = fabsf(1.f / d.x), tdy = fabsf(1.f / d.y),
              tdz = fabsf(1.f / d.z);
        float tmx = ((float)(cx + (stepx > 0 ? 1 : 0)) - o.x) / d.x;
        float tmy = ((float)(cy + (stepy > 0 ? 1 : 0)) - o.y) / d.y;
        float tmz = ((float)(cz + (stepz > 0 ? 1 : 0)) - o.z) / d.z;
        float t = t0;
        int lastAxis = -1;

        // nearest voxel hit (recorded, not returned immediately: a sphere in
        // front of a block must win the pick)
        for (int i = 0; i < 768; ++i) {
            if (t > t1) break;
            uint8_t m = w.largeAtLocal(cx, cy, cz);
            if (m == MAT_SUBDIV) {
                const uint8_t* sub = w.subGridAtLocal(cx, cy, cz);
                if (sub) {
                    float tExit = fminf(fminf(tmx, tmy), tmz);
                    if (traceSubCPU(sub, o, d, cx, cy, cz, t, tExit, out,
                                    eyeInWater)) {
                        voxelHit = true;
                        break;
                    }
                }
            } else if (m == MAT_WATER && eyeInWater) {
                // submerged eye: water is the medium, not a target
            } else if (m != MAT_EMPTY) {
                out.hit = true; out.isSmall = false;
                out.cx = cx; out.cy = cy; out.cz = cz;
                out.t = t;
                float3 hp = o + d * t;
                out.px = hp.x; out.py = hp.y; out.pz = hp.z;
                float3 n;
                if (lastAxis == 0)      n = f3(-(float)stepx, 0, 0);
                else if (lastAxis == 1) n = f3(0, -(float)stepy, 0);
                else if (lastAxis == 2) n = f3(0, 0, -(float)stepz);
                else n = closestFaceCPU(hp - f3((float)cx, (float)cy, (float)cz), 1.f);
                out.nx = n.x; out.ny = n.y; out.nz = n.z;
                voxelHit = true;
                break;
            }
            if (tmx < tmy && tmx < tmz)      { t = tmx; tmx += tdx; cx += stepx; lastAxis = 0; }
            else if (tmy < tmz)              { t = tmy; tmy += tdy; cy += stepy; lastAxis = 1; }
            else                             { t = tmz; tmz += tdz; cz += stepz; lastAxis = 2; }
        }
    }

    // spheres win whenever they are closer than the voxel hit
    double ox = w.originX(), oy = w.originY(), oz = w.originZ();
    float bestT = voxelHit ? out.t : maxDist;
    bool  found = voxelHit;
    for (int i = 0; i < (int)w.spheres.size(); ++i) {
        const SphereD& s = w.spheres[i];
        float3 c = f3((float)(s.x - ox), (float)(s.y - oy), (float)(s.z - oz));
        float3 oc = o - c;
        float b = dot3(oc, d);
        float cc = dot3(oc, oc) - s.r * s.r;
        float disc = b * b - cc;
        if (disc < 0.f) continue;
        float sd = sqrtf(disc);
        float t = -b - sd;
        if (t < 1e-4f) t = -b + sd;
        if (t < 1e-4f || t > bestT) continue;
        bestT = t;
        out.hit = true; out.isSmall = false; out.sphereIdx = i;
        out.t = t;
        float3 hp = o + d * t;
        out.px = hp.x; out.py = hp.y; out.pz = hp.z;
        float3 n = norm3(hp - c);
        out.nx = n.x; out.ny = n.y; out.nz = n.z;
        found = true;
    }
    return found;
}

// ------------------------------------------------------------------ demo
// Built once on a fresh save through absolute edits, so the structures are
// persisted like any player edit (terrain itself is procedural).
void World::buildDemo() {
    // quartz plateau under the demo structures (the flat-zone generator
    // already provides quartz ground all around the spawn area)
    for (int z = 20; z <= 108; ++z)
        for (int x = 20; x <= 108; ++x)
            setLargeAbs(x, 0, z, MAT_QUARTZ);

    // mirror wall
    for (int x = 30; x <= 45; ++x)
        for (int y = 1; y <= 6; ++y)
            setLargeAbs(x, y, 40, MAT_MIRROR);

    // light strip on top of the mirror wall
    for (int x = 32; x <= 43; ++x)
        setLargeAbs(x, 7, 40, MAT_LIGHT);

    // gold pillars + gold sphere between them
    for (int y = 1; y <= 5; ++y) { setLargeAbs(25, y, 30, MAT_GOLD); setLargeAbs(50, y, 30, MAT_GOLD); }
    addSphereAbs(37.5, 3.0, 34.0, 1.6f, MAT_GOLD);

    // glass wall + glass sphere
    for (int x = 55; x <= 70; ++x)
        for (int y = 1; y <= 5; ++y)
            setLargeAbs(x, y, 35, MAT_GLASS);
    addSphereAbs(62.0, 2.5, 45.0, 1.5f, MAT_GLASS);

    // acrylic pyramid
    for (int l = 0; l < 4; ++l)
        for (int x = 80 + l; x <= 88 - l; ++x)
            for (int z = 55 + l; z <= 63 - l; ++z)
                setLargeAbs(x, 1 + l, z, MAT_ACRYLIC);

    // mirror sphere + light sphere
    addSphereAbs(45.0, 2.2, 55.0, 1.4f, MAT_MIRROR);
    addSphereAbs(64.0, 6.0, 55.0, 1.0f, MAT_LIGHT);

    // quartz platform with small-block showcase (stairs + mini cubes)
    for (int x = 58; x <= 74; ++x)
        for (int z = 60; z <= 76; ++z)
            setLargeAbs(x, 1, z, MAT_QUARTZ);
    // small staircase rising from y=2 (platform top) eastward
    for (int step = 0; step < 16; ++step)
        for (int wz = 0; wz < 16; ++wz)
            for (int h = 0; h <= step; ++h)
                setSmallAbs(58 * 8 + step, 16 + h, 64 * 8 + wz, MAT_GOLD);
    // mini cubes of each material sitting on the platform
    const int mats[6] = { MAT_QUARTZ, MAT_MIRROR, MAT_GOLD, MAT_GLASS, MAT_ACRYLIC, MAT_LIGHT };
    for (int i = 0; i < 6; ++i) {
        int bx = (60 + i * 2) * 8, bz = 62 * 8, by = 16; // platform top in small coords
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b)
                for (int c = 0; c < 4; ++c)
                    setSmallAbs(bx + a, by + c, bz + b, (uint8_t)mats[i]);
    }
    // a small-block light strip
    for (int a = 0; a < 24; ++a)
        setSmallAbs(58 * 8 + a, 26, 74 * 8, MAT_LIGHT);
}

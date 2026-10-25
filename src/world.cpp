#include "world.h"
#include "savegame.h"
#include "terrain.h"
#include "rt3/rt3_backend.h"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <chrono>

// ------------------------------------------------------------------ helpers
namespace {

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

// ------------------------------------------------------------------ world
// Terrain generation now lives in terrain.cpp (realistic terrain system).

void World::init() {
    if (m_farFuture.valid()) m_farFuture.wait();
    m_farFuture = {}; m_far = {}; m_farDirty = true; m_farRefreshOnSlide = false;
    m_sceneDirectory=save_scene_directory();m_viewPosition=f3(winChunksX*CHUNK*.5f,winChunksY*CHUNK*.5f,winChunksZ*CHUNK*.5f);m_viewChanged=false;m_viewSpecified=false;
    m_packed = false; m_fullUpload = true;
    m_preparedChunks.store(0,std::memory_order_relaxed);
    m_pendingGpuShift=f3(0,0,0);
    ringX = ringY = ringZ = 0;
    m_dirtyChunks.clear(); m_pendingMesh.clear();
    // host GPU-mirror buffers are sized for the CURRENT window (they grow
    // with the render distance; the 128-chunk max is not pre-allocated)
    size_t cells = (size_t)winChunksX * winChunksY * winChunksZ * CHUNK_CELLS;
    winMeta.assign(cells / CHUNK_CELLS, ChunkMeta{});
    m_slotPool.assign(cells / CHUNK_CELLS, 1);
    winLarge.assign(cells, MAT_EMPTY);
    winSubdiv.assign(cells, -1);
    winProbes.assign(cells / CHUNK_CELLS * 8, float4{0.f, 0.f, 0.f, 0.f});
    m_probesUploaded = false;
    m_poolSlots = rt_pool_slots();
    winPool.assign((size_t)m_poolSlots * SUB_CELLS, MAT_EMPTY);
    winSubMask.assign((size_t)m_poolSlots, 0);
    winPoolFree.clear();
    winPoolNum = 0;
    winSpheres.clear();
    windowDirty = true;
    m_pendingChunks.clear();
    m_pendingSlots.clear();
    m_spheresDirty = true;
    spheres.clear();
    m_cache.clear();
    m_loadedSets.clear();
    touchedSets.clear();
    m_lastChunk = nullptr;
    winCX = winCY = winCZ = 0;
}

void World::setWindowChunks(int c) {
    if (c < 8) c = 8;
    if (c > MAX_CHUNKS_XZ) c = MAX_CHUNKS_XZ;
    if (c == winChunksX && c == winChunksY && c == winChunksZ) return;
    if(!m_viewSpecified)m_viewPosition=f3(c*CHUNK*.5f,c*CHUNK*.5f,c*CHUNK*.5f);
    winChunksX = winChunksY = winChunksZ = c; // cubic: Y follows X/Z
    size_t cells = (size_t)c * c * c * CHUNK_CELLS;
    winMeta.assign(cells / CHUNK_CELLS, ChunkMeta{});
    m_slotPool.assign(cells / CHUNK_CELLS, 1);
    winLarge.assign(cells, MAT_EMPTY);   // runtime-sized window buffers
    winSubdiv.assign(cells, -1);
    winProbes.assign(cells / CHUNK_CELLS * 8, float4{0.f, 0.f, 0.f, 0.f});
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
    m_dirtyChunks.clear(); m_pendingMesh.clear();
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
    if (Chunk* c = findChunk(cx, cy, cz)) return c;
    int64_t sx = floorDiv(cx, SET_CHUNKS), sy = floorDiv(cy, SET_CHUNKS),
            sz = floorDiv(cz, SET_CHUNKS);
    I64Key set{sx, sy, sz};
    if (!m_loadedSets.count(set)) {
        // first access to this set: pull its save file into the cache (if any)
        m_loadedSets.insert(set);
        save_set_load_into(*this, sx, sy, sz);
        if (Chunk* c = findChunk(cx, cy, cz)) return c;
    }
    auto ch = std::make_unique<Chunk>();
    terrainGenerateChunk(cx, cy, cz, *ch);
    Chunk* p = ch.get();
    m_cache.emplace(I64Key{cx, cy, cz}, std::move(ch));
    touchedSets.insert(set); // explored -> persist on flush (linear growth)
    return p;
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
bool World::setLargeAbs(int64_t x, int64_t y, int64_t z, uint8_t m) {
    int64_t cx = floorDiv(x, CHUNK), cy = floorDiv(y, CHUNK),
            cz = floorDiv(z, CHUNK);
    Chunk* c = ensureChunk(cx, cy, cz);
    c->setLargeCell((int)floorMod(x, CHUNK), (int)floorMod(y, CHUNK),
                    (int)floorMod(z, CHUNK), m);
    c->dirty = true;
    touchedSets.insert(I64Key{floorDiv(cx, SET_CHUNKS), floorDiv(cy, SET_CHUNKS),
                              floorDiv(cz, SET_CHUNKS)});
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
    bool ok = c->setSmall((int)floorMod(sx, CHUNK * SUB_SCALE),
                          (int)floorMod(sy, CHUNK * SUB_SCALE),
                          (int)floorMod(sz, CHUNK * SUB_SCALE), m);
    if (!ok) return false;
    c->dirty = true;
    touchedSets.insert(I64Key{floorDiv(cx, SET_CHUNKS), floorDiv(cy, SET_CHUNKS),
                              floorDiv(cz, SET_CHUNKS)});
    int64_t wx = cx - winCX, wy = cy - winCY, wz = cz - winCZ;
    if (wx >= 0 && wx < winChunksX && wy >= 0 && wy < winChunksY &&
        wz >= 0 && wz < winChunksZ && !windowDirty)
        {markDirty(windowChunkIndex((int)wx, (int)wy, (int)wz));
         m_farRefreshOnSlide = true;}
    else m_farDirty = true; // a visible distant edit must update the proxy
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
    // the edit invalidates the chunk's cached stable light
    if ((size_t)slot * 8 + 8 <= winProbes.size()) {
        float4* p = &winProbes[(size_t)slot * 8];
        for (int i = 0; i < 8; ++i) p[i] = float4{0.f, 0.f, 0.f, 0.f};
        int x, y, z; windowChunkCoords(slot, x, y, z);
        auto& c = probeCache[I64Key{winCX + x, winCY + y, winCZ + z}];
        for (int i = 0; i < 8; ++i) c[i] = float4{0.f, 0.f, 0.f, 0.f};
        m_pendingProbeSlots.push_back(slot);
    }
    int x, y, z; windowChunkCoords(slot, x, y, z);
    const int dirs[6][3]={{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    for (auto& d:dirs) {
        int nx=x+d[0], ny=y+d[1], nz=z+d[2];
        if ((unsigned)nx<(unsigned)winChunksX && (unsigned)ny<(unsigned)winChunksY && (unsigned)nz<(unsigned)winChunksZ)
            m_pendingMesh.push_back(windowChunkIndex(nx,ny,nz));
    }
}
// Majority among occupied cells; small emissive/user details stay visible.
static uint8_t dominant(const uint8_t* data, int n) {
    int counts[256]{}; int best=0;
    for(int i=0;i<n;++i) if(data[i]) {
        if(data[i]==MAT_LIGHT) return MAT_LIGHT;
        if(++counts[data[i]]>counts[best]) best=data[i];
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
void World::buildMeta(int slot, const Chunk* c) {
    ChunkMeta meta{}; const auto* cells=&winLarge[(size_t)slot*CHUNK_CELLS];
    uint8_t materials[CHUNK_CELLS],occupied[CHUNK_CELLS];
    for(int i=0;i<CHUNK_CELLS;++i) {
        materials[i]=cells[i];occupied[i]=cells[i]!=MAT_EMPTY;
        if(cells[i]==MAT_SUBDIV) {
            int pool=winSubdiv[(size_t)slot*CHUNK_CELLS+i];
            const uint8_t* sub=nullptr;
            if(pool>=0) sub=&winPool[(size_t)pool*SUB_CELLS];
            else if(c&&c->cells[i]==MAT_SUBDIV&&c->subdiv[i]>=0)
                sub=&c->sub[(size_t)c->subdiv[i]*SUB_CELLS];
            materials[i]=sub?lodSubMaterial(sub):MAT_EMPTY;
            occupied[i]=sub&&dominant(sub,SUB_CELLS)!=MAT_EMPTY;
        }
        meta.nonempty |= occupied[i];
    }
    if(!meta.nonempty){winMeta[slot]=meta;return;}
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
    winMeta[slot]=meta;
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
    for(int i=0;i<CHUNK_CELLS;++i) {
        if(dstSub[i]>=0){winSubMask[dstSub[i]]=0;winPoolFree.push_back(dstSub[i]);}
        dstSub[i]=-1;
    }
}
// Promote/demote window slots between "fine sub-grids in the pool" and
// "meta proxies only" after the view moved or the LOD settings changed.
// Runs on the main thread after the window has been (re)packed, so the ring
// layout always matches m_viewPosition. Deliberately does NOT rebuild the
// whole window: the CUDA mirror stays byte-identical outside the promoted /
// demoted slots, and the OptiX/RT3 backends (which never re-upload the
// device mirror) keep a consistent chunk layout.
void World::refreshLODPools() {
    if(!m_packed)return;
    for(int slot=0;slot<(int)winMeta.size();++slot) {
        bool want=slotWantsPool(slot);
        if(want==(bool)m_slotPool[slot])continue;
        m_slotPool[slot]=want?1:0;
        if(want) { // promote: queued like a slide -- the meta proxies the
                   // chunk already renders with stay valid until then
            m_streamQueue.push_back(slot);m_streamSorted=false;
        }
        else freeSlotPool(slot);          // meta proxies stay valid (cache)
        m_pendingMesh.push_back(slot);
    }
}
void World::rebuildWindowChunk(int slot) {
    int wx,wy,wz; windowChunkCoords(slot,wx,wy,wz);
    Chunk* c=ensureChunk(winCX+wx,winCY+wy,winCZ+wz);
    const bool wantPool=slotWantsPool(slot);
    auto* dstCells=&winLarge[(size_t)slot*CHUNK_CELLS];
    auto* dstSub=&winSubdiv[(size_t)slot*CHUNK_CELLS];
    for(int i=0;i<CHUNK_CELLS;++i) {
        if(dstSub[i]>=0){winSubMask[dstSub[i]]=0;winPoolFree.push_back(dstSub[i]);}
        dstSub[i]=-1;
    }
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
    }
    m_slotPool[slot]=wantPool?1:0;
    buildMeta(slot,c); m_pendingChunks.push_back(slot);
    // stable light: the entering chunk loads its cached probes (a chunk
    // that left the window keeps its converged light in probeCache)
    if (probeCache.size() > 400000) probeCache.clear();
    int px, py, pz; windowChunkCoords(slot, px, py, pz);
    float4* dst = &winProbes[(size_t)slot * 8];
    auto it = probeCache.find(I64Key{winCX + px, winCY + py, winCZ + pz});
    if (it != probeCache.end())
        std::memcpy(dst, it->second.data(), 8 * sizeof(float4));
    else
        std::memset(dst, 0, 8 * sizeof(float4));
    m_pendingProbeSlots.push_back(slot);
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
        if(m_farRefreshOnSlide)m_farDirty=true; // deferred near edits just left
        auto mod=[](int64_t v,int n){return (int)((v%n+n)%n);};
        ringX=mod(ringX+dx,winChunksX);ringY=mod(ringY+dy,winChunksY);ringZ=mod(ringZ+dz,winChunksZ);
        // stable light: pull the GPU-accumulated probe sums back (syncGPU
        // waited for the render before rebuilding), then every ring slot
        // writes its probes back to the cache under the chunk that LEAVES
        // it. Entering chunks re-seed from the cache in rebuildWindowChunk.
        if(m_probesUploaded)
            rt_read_probes(winProbes.data(),(int)(winProbes.size()/8));
        for(int z=0;z<winChunksZ;++z) for(int y=0;y<winChunksY;++y) for(int x=0;x<winChunksX;++x) {
            int64_t ax=winCX+x,ay=winCY+y,az=winCZ+z;
            {
                int slot=windowChunkIndex(x,y,z);
                I64Key oldKey{m_packedCX+mod(x+dx,winChunksX),
                              m_packedCY+mod(y+dy,winChunksY),
                              m_packedCZ+mod(z+dz,winChunksZ)};
                std::array<float4,8>& c=probeCache[oldKey];
                std::memcpy(c.data(),&winProbes[(size_t)slot*8],8*sizeof(float4));
            }
            if(ax<m_packedCX || ax>=m_packedCX+winChunksX || ay<m_packedCY || ay>=m_packedCY+winChunksY || az<m_packedCZ || az>=m_packedCZ+winChunksZ) {
                // entering chunk: clear the stale mirror NOW (the leaving
                // chunk's voxels must not render at the new position) and
                // queue it -- the stream fills it over the next frames while
                // traceFar renders the far-LOD proxies for the gap
                int slot=windowChunkIndex(x,y,z);
                clearWindowSlot(slot);
                m_pendingChunks.push_back(slot);
                m_pendingMesh.push_back(slot);
                m_streamQueue.push_back(slot);m_streamSorted=false;
            } else if(x==0 || y==0 || z==0 || x==winChunksX-1 || y==winChunksY-1 || z==winChunksZ-1)
                m_pendingMesh.push_back(windowChunkIndex(x,y,z));
            if((x&31)==31)m_preparedChunks.store((z*winChunksY+y)*winChunksX+x+1,std::memory_order_relaxed);
        }
    } else {
        ringX=ringY=ringZ=0; winPoolNum=0;winPoolFree.clear();
        std::fill(winSubdiv.begin(),winSubdiv.end(),-1);
        m_dirtyChunks.clear();m_pendingChunks.clear();m_pendingSlots.clear();m_pendingMesh.clear();
        m_streamQueue.clear(); // a full rebuild fills everything synchronously
        for(int i=0;i<winChunksX*winChunksY*winChunksZ;++i) {
            rebuildWindowChunk(i);m_pendingMesh.push_back(i);
            if((i&255)==255)m_preparedChunks.store(i+1,std::memory_order_relaxed);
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
    windowDirty=false;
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
    freeSlotPool(slot); // return sub-grid pool slots, reset the subdiv table
    // pre-mark the slot's pool intent so refreshLODPools does not re-queue
    // it before the stream rebuild (which recomputes the flag anyway)
    m_slotPool[slot]=slotWantsPool(slot)?1:0;
    auto* cells=&winLarge[(size_t)slot*CHUNK_CELLS];
    std::fill(cells,cells+CHUNK_CELLS,MAT_EMPTY);
    winMeta[slot]=ChunkMeta{};
    std::fill(winProbes.begin()+slot*8,winProbes.begin()+slot*8+8,float4{0.f,0.f,0.f,0.f});
    m_pendingProbeSlots.push_back(slot);
}
void World::streamWindow(float budgetMs) {
    if(m_streamQueue.empty())return;
    if(!m_streamSorted) { // near-the-view first: the player looks at closeby
        const float vx=m_viewPosition.x/CHUNK,vy=m_viewPosition.y/CHUNK,vz=m_viewPosition.z/CHUNK;
        std::sort(m_streamQueue.begin(),m_streamQueue.end(),[&](int a,int b){
            int ax,ay,az,bx,by,bz;windowChunkCoords(a,ax,ay,az);windowChunkCoords(b,bx,by,bz);
            float da=(ax+0.5f-vx)*(ax+0.5f-vx)+(ay+0.5f-vy)*(ay+0.5f-vy)+(az+0.5f-vz)*(az+0.5f-vz);
            float db=(bx+0.5f-vx)*(bx+0.5f-vx)+(by+0.5f-vy)*(by+0.5f-vy)+(bz+0.5f-vz)*(bz+0.5f-vz);
            return da>db; // descending: pop_back() takes the closest
        });
        m_streamSorted=true;
    }
    auto t0=std::chrono::steady_clock::now();
    while(!m_streamQueue.empty()) {
        int slot=m_streamQueue.back();m_streamQueue.pop_back();
        rebuildWindowChunk(slot);
        if(std::chrono::duration<double,std::milli>(
               std::chrono::steady_clock::now()-t0).count()>=budgetMs)break;
    }
}
// one bit per 8x8x8-chunk acceleration cell of the window; 1 = the fine
// geometry is built (traceFar skips the cell), 0 = render the far proxy.
// Matches traceFar's addressing: (windowChunk + originMod) / span.
void World::updateCellReady(bool forceReplace) {
    if(m_streamQueue.empty()) {
        if(m_cellReadyOn||forceReplace){rt_set_cell_ready(nullptr,0,0,0,0,nullptr);m_cellReadyOn=false;}
        return;
    }
    constexpr int span=8; // kCellChunks: chunks per mask cell edge
    const int mod3[3]={(int)(((winCX%span)+span)%span),
                       (int)(((winCY%span)+span)%span),
                       (int)(((winCZ%span)+span)%span)};
    const int dim[3]={(mod3[0]+winChunksX+span-1)/span,
                      (mod3[1]+winChunksY+span-1)/span,
                      (mod3[2]+winChunksZ+span-1)/span};
    std::vector<uint64_t> mask(((size_t)dim[0]*dim[1]*dim[2]+63)/64,~0ull);
    for(int slot:m_streamQueue) {
        int x,y,z;windowChunkCoords(slot,x,y,z);
        size_t bit=(((size_t)((mod3[2]+z)/span)*dim[1]+
                     (size_t)((mod3[1]+y)/span))*dim[0]+
                    (size_t)((mod3[0]+x)/span));
        mask[bit>>6]&=~(1ull<<(bit&63));
    }
    rt_set_cell_ready(mask.data(),dim[0],dim[1],dim[2],span,mod3);
    m_cellReadyOn=true;
}
void World::setLOD(bool enabled,int start,int radius) {
    start=std::max(2,std::min(128,start));radius=std::max(16,std::min(128,radius));
    if(enabled==m_lodEnabled && start==m_lodStart && radius==m_farRadius)return;
    bool levelChanged=enabled!=m_lodEnabled||start!=m_lodStart;
    if(levelChanged && m_packed)for(int i=0;i<(int)winMeta.size();++i)m_pendingMesh.push_back(i);
    m_lodEnabled=enabled;m_lodStart=start;m_farRadius=radius;m_farDirty=true;++m_renderVersion;
    if(!enabled) {m_far={};rt_upload_far(nullptr,0,f3(0,0,0),0);}
    rt_set_window(winChunksX,winChunksY,winChunksZ,ringX,ringY,ringZ,enabled?(float)start*CHUNK:0.f);
}
void World::setViewPosition(float3 position) {
    m_viewSpecified=true;
    m_viewWinCX=winCX;m_viewWinCY=winCY;m_viewWinCZ=winCZ;
    position=f3(floorf(position.x/CHUNK)*CHUNK+4,floorf(position.y/CHUNK)*CHUNK+4,floorf(position.z/CHUNK)*CHUNK+4);
    if(len3(position-m_viewPosition)>.01f){m_viewPosition=position;m_viewChanged=true;}
}
int World::chunkLODLevel(int slot) const {
    if(!m_lodEnabled)return 0;
    int x,y,z;windowChunkCoords(slot,x,y,z);
    float distance=std::max({fabsf((x*CHUNK+4)-m_viewPosition.x),fabsf((y*CHUNK+4)-m_viewPosition.y),fabsf((z*CHUNK+4)-m_viewPosition.z)});
    return distance>m_lodStart*CHUNK*2?2:distance>m_lodStart*CHUNK?1:0;
}
// progress of the running far-grid build, per band (each band sweeps its
// columns z-major; the loading screen's LOD view sweeps with the same order)
static std::atomic<int> g_farNearDone{0};
static std::atomic<int> g_farNearTotal{0};
static std::atomic<int> g_farCoarseDone{0};
static std::atomic<int> g_farCoarseTotal{0};

static FarLODData generateFar(int64_t cx,int64_t cy,int64_t cz,int size,int nearRadius,
                              std::string directory) {
    FarLODData f;f.cx=cx;f.cy=cy;f.cz=cz;f.size=size;
    f.cells.assign((size_t)size*size*size,0);
    g_farNearDone.store(0,std::memory_order_relaxed);
    g_farNearTotal.store(0,std::memory_order_relaxed);
    g_farCoarseDone.store(0,std::memory_order_relaxed);
    g_farCoarseTotal.store(size*size,std::memory_order_relaxed);
    if(cy>=16||cy+size<=GEN_MIN_Y/CHUNK){save_read_far_lod(f,directory);
        g_farCoarseDone.store(size*size,std::memory_order_relaxed);return f;}
    // the sky layer overlaps this grid? (band field of floating islands)
    const int64_t skyCell0 = std::max<int64_t>(0, (int64_t)(SKY_BASE_Y/CHUNK) - cy);
    const int64_t skyCell1 = std::min<int64_t>(size-1, (int64_t)(SKY_TOP_Y/CHUNK) - cy);
    const bool skyVisible = skyCell0 <= skyCell1;
    // ---- near band: half-chunk (4-block) cells over the inner ring. The
    // finer silhouette reads as terrain instead of chunk blocks right
    // outside the render window; the coarse band covers everything beyond.
    if(nearRadius>0) {
        const int ns=nearRadius*4;             // 4-block cells per axis
        f.nearSize=ns;
        f.nearCells.assign((size_t)ns*ns*ns,0);
        g_farNearTotal.store(ns*ns,std::memory_order_relaxed);
        const int64_t obx=cx*CHUNK,oby=cy*CHUNK,obz=cz*CHUNK;
        for(int nz=0;nz<ns;++nz) {
            for(int nx=0;nx<ns;++nx) {
                g_farNearDone.store(nz*ns+nx+1,std::memory_order_relaxed);
                int top;uint8_t surface;bool water;
                terrainLODColumn(obx+nx*4+2,obz+nz*4+2,top,surface,water);
                int topCell=floorDiv(top-oby,4);
                if(topCell>=ns)topCell=ns-1;
                if(topCell>=0) {
                    for(int c=0;c<=topCell;++c)
                        f.nearCells[((size_t)nz*ns+c)*ns+nx]=c==topCell?surface:MAT_STONE;
                    f.includeNearY(0);f.includeNearY(topCell);
                }
                if(water) {
                    int seaTop=floorDiv(-oby,4);   // cell containing sea level 0
                    if(seaTop>=ns)seaTop=ns-1;
                    for(int c=topCell+1;c<=seaTop;++c) {
                        if(c<0||c>=ns)continue;
                        f.nearCells[((size_t)nz*ns+c)*ns+nx]=MAT_WATER;
                        f.includeNearY(c);
                    }
                }
                if(skyVisible) {
                    int64_t spans[6];
                    int n=skyLODSpans(obx+nx*4+2,obz+nz*4+2,spans);
                    for(int i=0;i<n;++i) {
                        int64_t c0=std::max<int64_t>(0,floorDiv(spans[i*2]-oby,4));
                        int64_t c1=std::min<int64_t>(ns-1,floorDiv(spans[i*2+1]-1-oby,4));
                        for(int64_t c=c0;c<=c1;++c)
                            f.nearCells[((size_t)nz*ns+c)*ns+nx]= c==c1?MAT_GRASS:MAT_STONE;
                        if(c0<=c1){f.includeNearY((int)c0);f.includeNearY((int)c1);}
                    }
                }
            }
        }
    }
    // ---- coarse band: one cell per chunk, the coarsest LOD (one colour
    // block per chunk); saved proxies overlay it at the end
    for(int z=0;z<size;++z) for(int x=0;x<size;++x) {
        g_farCoarseDone.store(z*size+x+1,std::memory_order_relaxed);
        int top;uint8_t surface;bool water;
        terrainLODColumn((cx+x)*CHUNK+CHUNK/2,(cz+z)*CHUNK+CHUNK/2,top,surface,water);
        int minY=std::max<int64_t>(0,GEN_MIN_Y/CHUNK-cy),maxY=std::min<int64_t>(size-1,floorDiv(top,CHUNK)-cy);
        for(int y=minY;y<=maxY;++y) f.cells[((size_t)z*size+y)*size+x]=y==maxY?surface:MAT_STONE;
        if(minY<=maxY){f.includeY(minY);f.includeY(maxY);}
        if(water) for(int64_t ay=floorDiv(top,CHUNK)+1;ay<=0;++ay) {
            int64_t y=ay-cy;if(y>=0&&y<size){f.cells[((size_t)z*size+y)*size+x]=MAT_WATER;f.includeY((int)y);}
        }
        if(skyVisible) {
            int64_t spans[6];
            int n=skyLODSpans((cx+x)*CHUNK+CHUNK/2,(cz+z)*CHUNK+CHUNK/2,spans);
            for(int i=0;i<n;++i) {
                int64_t y0=std::max<int64_t>(skyCell0,floorDiv(spans[i*2],CHUNK)-cy);
                int64_t y1=std::min<int64_t>(skyCell1,floorDiv(spans[i*2+1]-1,CHUNK)-cy);
                for(int64_t y=y0;y<=y1;++y)
                    f.cells[((size_t)z*size+y)*size+x]= y==y1?MAT_GRASS:MAT_STONE;
                if(y0<=y1){f.includeY((int)y0);f.includeY((int)y1);}
            }
        }
    }
    save_read_far_lod(f,directory);
    return f;
}
void World::overlayFarEdits() {
    if(!m_far.size)return;
    for(auto& entry:m_cache) {
        const auto& k=entry.first; const auto& c=*entry.second;
        if(!c.dirty&&!c.snapshot) continue;
        int64_t x=k.x-m_far.cx,y=k.y-m_far.cy,z=k.z-m_far.cz;
        if(x<0||y<0||z<0||x>=m_far.size||y>=m_far.size||z>=m_far.size)continue;
        uint8_t mats[CHUNK_CELLS];
        for(int i=0;i<CHUNK_CELLS;++i) mats[i]=c.cells[i]==MAT_SUBDIV?(c.subdiv[i]>=0?lodSubMaterial(&c.sub[(size_t)c.subdiv[i]*SUB_CELLS]):0):c.cells[i];
        uint8_t proxy=dominant(mats,CHUNK_CELLS);
        m_far.cells[((size_t)z*m_far.size+y)*m_far.size+x]=proxy;
        if(proxy)m_far.includeY((int)y);
    }
}
void World::beginFarLOD() {
    if(!m_lodEnabled || m_farFuture.valid())return;
    const int radius=std::max(m_farRadius,std::max({winChunksX,winChunksY,winChunksZ})/2+8);
    const int size=radius*2;
    // the near band covers the ring just outside the window (at least the
    // window's own extent) but never exceeds ~64 chunks: its half-chunk
    // grid costs 8 bytes per covered chunk
    const int nearRadius=std::min(radius,
        std::max(64,std::max({winChunksX,winChunksY,winChunksZ})/2+8));
    int64_t cx=winCX+(int64_t)floorf(m_viewPosition.x/CHUNK)-radius;
    int64_t cy=winCY+(int64_t)floorf(m_viewPosition.y/CHUNK)-radius;
    int64_t cz=winCZ+(int64_t)floorf(m_viewPosition.z/CHUNK)-radius;
    m_farFuture=std::async(std::launch::async,generateFar,cx,cy,cz,size,nearRadius,m_sceneDirectory);
}
// upload both LOD bands of a far grid (origin in window-local blocks)
static void uploadFarGrid(const FarLODData& f,float3 origin,float distance) {
    const bool nearOn=f.nearSize>0&&!f.nearCells.empty()&&f.nearMaxY>=f.nearMinY;
    rt_upload_far(f.cells.data(),f.size,origin,distance,f.minY,f.maxY,
                  nearOn?f.nearCells.data():nullptr,f.nearSize,
                  nearOn?f.nearMinY:0,nearOn?f.nearMaxY:-1);
}
void World::updateFarLOD(bool wait) {
    if(!m_lodEnabled)return;
    const int radius=std::max(m_farRadius,std::max({winChunksX,winChunksY,winChunksZ})/2+8);
    const int size=radius*2;
    int64_t cx=winCX+(int64_t)floorf(m_viewPosition.x/CHUNK)-radius,cy=winCY+(int64_t)floorf(m_viewPosition.y/CHUNK)-radius,cz=winCZ+(int64_t)floorf(m_viewPosition.z/CHUNK)-radius;
    bool moved=!m_far.size||m_far.size!=size||std::abs(cx-m_far.cx)>=8||std::abs(cy-m_far.cy)>=8||std::abs(cz-m_far.cz)>=8;
    if(m_farFuture.valid() && (wait||m_farFuture.wait_for(std::chrono::seconds(0))==std::future_status::ready)) {
        FarLODData ready=m_farFuture.get();
        if(ready.size==size && std::abs(cx-ready.cx)<8 && std::abs(cy-ready.cy)<8 && std::abs(cz-ready.cz)<8) {
            m_far=std::move(ready);overlayFarEdits();
            uploadFarGrid(m_far,f3((float)((m_far.cx-winCX)*CHUNK),(float)((m_far.cy-winCY)*CHUNK),(float)((m_far.cz-winCZ)*CHUNK)),(float)radius*CHUNK);
            m_farDirty=false;m_farRefreshOnSlide=false;++m_renderVersion;
        }
        moved=!m_far.size||m_far.size!=size||std::abs(cx-m_far.cx)>=8||std::abs(cy-m_far.cy)>=8||std::abs(cz-m_far.cz)>=8;
    }
    if(moved && !m_farFuture.valid()) {
        beginFarLOD();
        if(wait){updateFarLOD(true);return;}
    } else if(m_farDirty && m_far.size && !m_farFuture.valid()) {
        overlayFarEdits();uploadFarGrid(m_far,f3((float)((m_far.cx-winCX)*CHUNK),(float)((m_far.cy-winCY)*CHUNK),(float)((m_far.cz-winCZ)*CHUNK)),(float)radius*CHUNK);
        m_farDirty=false;m_farRefreshOnSlide=false;++m_renderVersion;
    }
    if(m_far.size)rt_set_far_origin(f3((float)((m_far.cx-winCX)*CHUNK),(float)((m_far.cy-winCY)*CHUNK),(float)((m_far.cz-winCZ)*CHUNK)));
}
void World::waitFarLOD(){updateFarLOD(true);}
void World::tickFarLOD(){updateFarLOD(false);}
float World::farBuildProgress() const {
    int nt=g_farNearTotal.load(std::memory_order_relaxed);
    int nd=g_farNearDone.load(std::memory_order_relaxed);
    int ct=g_farCoarseTotal.load(std::memory_order_relaxed);
    int cd=g_farCoarseDone.load(std::memory_order_relaxed);
    int total=nt+ct;
    if(total<=0)return 1.f;
    int done=std::min(nd,nt)+std::min(cd,ct);
    return done>=total?1.f:(float)done/(float)total;
}
float World::farCoarseProgress() const {
    int total=g_farCoarseTotal.load(std::memory_order_relaxed);
    if(total<=0)return 1.f;
    int done=g_farCoarseDone.load(std::memory_order_relaxed);
    return done>=total?1.f:(float)done/(float)total;
}

// The cached stable light is only valid for the daylight it accumulated
// under. A significant change (the sun rising, setting or passing a cloud
// bank of the day cycle) re-accumulates: every probe's weight is zeroed and
// the fresh 1/16 sampling rebuilds them within a few frames.
void World::resetProbes() {
    for (auto& e : probeCache)
        for (int i = 0; i < 8; ++i) e.second[i] = float4{0.f, 0.f, 0.f, 0.f};
    for (auto& p : winProbes) p = float4{0.f, 0.f, 0.f, 0.f};
    if (m_probesUploaded) {
        rt_upload_probes(winProbes.data(), (int)(winProbes.size() / 8));
        // probeCache keep the zeroed entries so entering chunks stay empty
    }
}
void World::syncGPU(bool stream) {
    static World* active=nullptr;
    bool switched=active!=this;
    if(switched){m_fullUpload=true;active=this;}
    if(windowDirty || !m_dirtyChunks.empty() || !m_pendingMesh.empty() || m_spheresDirty || m_fullUpload || switched || (m_viewChanged&&rt_backend()==RT_BACKEND_OPTIX))rt_wait();
    prepareWindow();
    refreshLODPools(); // after the (re)pack: ring layout matches m_viewPosition
    // slides stream in: entering chunks rebuild a frame slice at a time in
    // the game (stream), or all at once for tests/offline renderers
    streamWindow(stream ? 10.f : 1e9f);
    rt_set_window(winChunksX,winChunksY,winChunksZ,ringX,ringY,ringZ,
                  m_lodEnabled?(float)m_lodStart*CHUNK:0.f,
                  m_pendingGpuShift.x,m_pendingGpuShift.y,m_pendingGpuShift.z);
    m_pendingGpuShift=f3(0,0,0);
    if(rt_backend()==RT_BACKEND_OPTIX) {
        if(m_fullUpload){for(int i=0;i<(int)winMeta.size();++i)m_pendingMesh.push_back(i);uniqueIndices(m_pendingMesh);}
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
        if(m_fullUpload){for(int i=0;i<(int)winMeta.size();++i)m_pendingMesh.push_back(i);uniqueIndices(m_pendingMesh);}
        rt3_sync_world(*this);
    }
    if(m_spheresDirty||m_fullUpload) {
        rebuildWindowSpheres();rt_upload_spheres(winSpheres.data(),(int)winSpheres.size());
    }
    // stable light: the probe buffer is one device allocation shared by every
    // World -- after a switch the incoming world's lighting must be restored
    {
        int chunkCount=(int)(winProbes.size()/8);
        if(chunkCount>0) {
            if(!m_probesUploaded || switched) {
                rt_upload_probes(winProbes.data(),chunkCount);
                m_probesUploaded=true;
            } else if(!m_pendingProbeSlots.empty()) {
                uniqueIndices(m_pendingProbeSlots);
                rt_upload_probes(winProbes.data(),chunkCount,
                                 m_pendingProbeSlots.data(),
                                 (int)m_pendingProbeSlots.size());
            }
        }
        m_pendingProbeSlots.clear();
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
            uploadFarGrid(m_far,
                f3((float)((m_far.cx-winCX)*CHUNK),(float)((m_far.cy-winCY)*CHUNK),(float)((m_far.cz-winCZ)*CHUNK)),
                (float)m_farRadius*CHUNK);
            m_farDirty=false;m_farRefreshOnSlide=false;
        } else rt_upload_far(nullptr,0,f3(0,0,0),0);
    }
    updateFarLOD();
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
                 float tEnter, float tExit, Pick& out) {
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
        if (m != MAT_EMPTY) {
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
                    if (traceSubCPU(sub, o, d, cx, cy, cz, t, tExit, out)) {
                        voxelHit = true;
                        break;
                    }
                }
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

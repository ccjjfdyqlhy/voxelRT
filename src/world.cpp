#include "world.h"
#include "savegame.h"
#include <cmath>
#include <cstring>

// ------------------------------------------------------------------ helpers
namespace {

inline int64_t floorDiv(int64_t v, int64_t d) {
    return v >= 0 ? v / d : -(((-v) + d - 1) / d);
}
inline int64_t floorMod(int64_t v, int64_t d) {
    int64_t r = v % d;
    return r < 0 ? r + d : r;
}

// deterministic 2D hash noise (int64 lattice) for terrain generation
inline uint64_t ihash2(int64_t x, int64_t z) {
    uint64_t h = (uint64_t)x * 0x9E3779B97F4A7C15ULL + 0xD1B54A32D192ED03ULL;
    h ^= (uint64_t)z * 0xC2B2AE3D27D4EB4FULL + 0x165667B19E3779F9ULL;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 29;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 32;
    return h;
}
inline float hashf2(int64_t x, int64_t z) {
    return (float)(ihash2(x, z) >> 40) * (1.0f / 16777216.0f); // 24 bits
}
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }

// double input: the lattice coordinate stays exact at any distance from the
// origin (no precision seams a million blocks out)
float vnoise2(double x, double z) {
    int64_t ix = (int64_t)floor(x), iz = (int64_t)floor(z);
    float fx = (float)(x - (double)ix), fz = (float)(z - (double)iz);
    float ux = fx * fx * (3.f - 2.f * fx), uz = fz * fz * (3.f - 2.f * fz);
    float h00 = hashf2(ix, iz),     h10 = hashf2(ix + 1, iz);
    float h01 = hashf2(ix, iz + 1), h11 = hashf2(ix + 1, iz + 1);
    return lerpf(lerpf(h00, h10, ux), lerpf(h01, h11, ux), uz);
}

// flat demo/spawn zone: Chebyshev radius (in blocks) around the spawn point
constexpr int FLAT_CX = 64, FLAT_CZ = 90, FLAT_R = 240;

inline bool flatZone(int64_t bx, int64_t bz) {
    int64_t dx = bx > FLAT_CX ? bx - FLAT_CX : FLAT_CX - bx;
    int64_t dz = bz > FLAT_CZ ? bz - FLAT_CZ : FLAT_CZ - bz;
    return dx < FLAT_R && dz < FLAT_R;
}

// ground top height in blocks: 1 in the flat zone, 1..4 rolling hills outside
int groundHeight(int64_t bx, int64_t bz) {
    if (flatZone(bx, bz)) return 1;
    float n = vnoise2((double)bx * 0.045, (double)bz * 0.045) * 0.7f +
              vnoise2((double)bx * 0.13 + 7.3, (double)bz * 0.13 + 2.9) * 0.3f;
    int h = 1 + (int)(n * 4.2f);
    return h > 4 ? 4 : h;
}

// ------------------------------------------------------------------ chunk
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
namespace {

// procedural chunk generation (deterministic in absolute chunk coords).
// Content only exists for Y in [GEN_MIN_Y, GEN_MAX_Y] with the horizon at
// Y = 1; everything outside that range generates as air/void.
void generateChunk(int64_t cx, int64_t cy, int64_t cz, Chunk& ch) {
    for (int lx = 0; lx < CHUNK; ++lx)
        for (int lz = 0; lz < CHUNK; ++lz) {
            int64_t ax = cx * CHUNK + lx, az = cz * CHUNK + lz;
            int  h    = groundHeight(ax, az);
            bool flat = flatZone(ax, az);
            for (int ly = 0; ly < CHUNK; ++ly) {
                int64_t ay = cy * CHUNK + ly;
                if (ay < GEN_MIN_Y || ay > GEN_MAX_Y) continue; // void / sky
                uint8_t m = MAT_EMPTY;
                if (ay < h - 1)          m = MAT_STONE;
                else if (ay == h - 1)    m = flat ? MAT_QUARTZ : MAT_DIRT;
                else if (ay == h && !flat &&
                         hashf2(ax * 5 + 11, az * 5 + 3) < 0.02f)
                    m = MAT_STONE; // scattered boulder
                if (m != MAT_EMPTY)
                    ch.cells[(lz * CHUNK + ly) * CHUNK + lx] = m;
            }
            // small plant blocks on the surface (outside the flat zone)
            int64_t topY = h; // first empty large-block layer
            if (!flat && topY >= cy * CHUNK && topY < cy * CHUNK + CHUNK &&
                topY <= GEN_MAX_Y &&
                hashf2(ax * 3 + 1, az * 3 + 7) < 0.10f) {
                int sly = (int)(topY - cy * CHUNK) * SUB_SCALE;
                int n = 1 + (int)(hashf2(ax + 99, az + 17) * 2.99f);
                for (int i = 0; i < n; ++i) {
                    int ox = 2 + (int)(hashf2(ax * 13 + i * 7, az * 11 + i * 5) * 4.99f);
                    int oz = 2 + (int)(hashf2(ax * 7 + i * 3, az * 17 + i * 13) * 4.99f);
                    ch.setSmall(lx * SUB_SCALE + ox, sly,
                                lz * SUB_SCALE + oz, MAT_PLANT);
                }
            }
        }
}

} // namespace

void World::init() {
    // host GPU-mirror buffers are sized for the CURRENT window (they grow
    // with the render distance; the 128-chunk max is not pre-allocated)
    size_t cells = (size_t)winChunksX * winChunksY * winChunksZ * CHUNK_CELLS;
    winLarge.assign(cells, MAT_EMPTY);
    winSubdiv.assign(cells, -1);
    winPool.assign((size_t)MAX_SUBDIV * SUB_CELLS, MAT_EMPTY);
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
    winChunksX = winChunksY = winChunksZ = c; // cubic: Y follows X/Z
    size_t cells = (size_t)c * c * c * CHUNK_CELLS;
    winLarge.assign(cells, MAT_EMPTY);   // runtime-sized window buffers
    winSubdiv.assign(cells, -1);
    windowDirty = true;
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
    generateChunk(cx, cy, cz, *ch);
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
        rebuildWindowChunk((int)(((wz * winChunksY) + wy) * winChunksX + wx));
    return true;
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
        rebuildWindowChunk((int)(((wz * winChunksY) + wy) * winChunksX + wx));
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
    if (winPoolNum >= MAX_SUBDIV) return -1;
    return winPoolNum++;
}

// copy one cache chunk into the window arrays, (re)assigning pool slots
void World::rebuildWindowChunk(int wci) {
    int wx = wci % winChunksX;
    int wy = (wci / winChunksX) % winChunksY;
    int wz = wci / (winChunksX * winChunksY);
    Chunk* c = ensureChunk(winCX + wx, winCY + wy, winCZ + wz);

    uint8_t* dstCells = &winLarge[(size_t)wci * CHUNK_CELLS];
    int32_t* dstSub   = &winSubdiv[(size_t)wci * CHUNK_CELLS];
    // release the pool slots this window chunk currently holds
    for (int i = 0; i < CHUNK_CELLS; ++i) {
        if (dstSub[i] >= 0) {
            winPoolFree.push_back(dstSub[i]);
            dstSub[i] = -1;
        }
    }
    std::memcpy(dstCells, c->cells, CHUNK_CELLS);
    for (int i = 0; i < CHUNK_CELLS; ++i) {
        if (c->cells[i] == MAT_SUBDIV && c->subdiv[i] >= 0) {
            int slot = winPoolAlloc();
            if (slot < 0) { // window pool exhausted: degrade to empty
                dstCells[i] = MAT_EMPTY;
                continue;
            }
            std::memcpy(&winPool[(size_t)slot * SUB_CELLS],
                        &c->sub[(size_t)c->subdiv[i] * SUB_CELLS], SUB_CELLS);
            dstSub[i] = slot;
            m_pendingSlots.push_back(slot);
        }
    }
    m_pendingChunks.push_back(wci);
}

void World::rebuildWindow() {
    winPoolNum = 0;
    winPoolFree.clear();
    m_pendingChunks.clear();
    m_pendingSlots.clear();
    for (int wz = 0; wz < winChunksZ; ++wz)
        for (int wy = 0; wy < winChunksY; ++wy)
            for (int wx = 0; wx < winChunksX; ++wx) {
                int wci = (wz * winChunksY + wy) * winChunksX + wx;
                Chunk* c = ensureChunk(winCX + wx, winCY + wy, winCZ + wz);
                uint8_t* dstCells = &winLarge[(size_t)wci * CHUNK_CELLS];
                int32_t* dstSub   = &winSubdiv[(size_t)wci * CHUNK_CELLS];
                std::memcpy(dstCells, c->cells, CHUNK_CELLS);
                for (int i = 0; i < CHUNK_CELLS; ++i) {
                    dstSub[i] = -1;
                    if (c->cells[i] == MAT_SUBDIV && c->subdiv[i] >= 0) {
                        int slot = winPoolAlloc();
                        if (slot < 0) { dstCells[i] = MAT_EMPTY; continue; }
                        std::memcpy(&winPool[(size_t)slot * SUB_CELLS],
                                    &c->sub[(size_t)c->subdiv[i] * SUB_CELLS],
                                    SUB_CELLS);
                        dstSub[i] = slot;
                    }
                }
            }
    rebuildWindowSpheres();
}

void World::syncGPU() {
    if (windowDirty) {
        rebuildWindow();
        rt_upload_world(winLarge.data(), winSubdiv.data(), winPool.data(),
                        winChunksX, winChunksY, winChunksZ, winPoolNum);
        rt_upload_spheres(winSpheres.data(), (int)winSpheres.size());
        windowDirty = false;
        m_pendingChunks.clear();
        m_pendingSlots.clear();
        m_spheresDirty = false;
        return;
    }
    for (int wci : m_pendingChunks)
        rt_upload_chunk(wci, &winLarge[(size_t)wci * CHUNK_CELLS],
                        &winSubdiv[(size_t)wci * CHUNK_CELLS]);
    m_pendingChunks.clear();
    for (int slot : m_pendingSlots)
        rt_upload_pool_slot(slot, &winPool[(size_t)slot * SUB_CELLS]);
    m_pendingSlots.clear();
    if (m_spheresDirty) {
        rebuildWindowSpheres();
        rt_upload_spheres(winSpheres.data(), (int)winSpheres.size());
        m_spheresDirty = false;
    }
}

// ------------------------------------------------------------------ picking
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

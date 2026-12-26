#include "terrain.h"
#include "renderer.h"
#include "materials.h"
#include "water.h"
#include "world.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

// ------------------------------------------------------------------ helpers
namespace {

// deterministic integer-lattice hashes (24-bit output in [0,1))
inline uint64_t ihash2(int64_t x, int64_t z) {
    uint64_t h = (uint64_t)x * 0x9E3779B97F4A7C15ULL + 0xD1B54A32D192ED03ULL;
    h ^= (uint64_t)z * 0xC2B2AE3D27D4EB4FULL + 0x165667B19E3779F9ULL;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 29;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 32;
    return h;
}
inline uint64_t ihash3(int64_t x, int64_t y, int64_t z) {
    uint64_t h = (uint64_t)x * 0x9E3779B97F4A7C15ULL + 0xD1B54A32D192ED03ULL;
    h ^= (uint64_t)y * 0xC2B2AE3D27D4EB4FULL + 0x165667B19E3779F9ULL;
    h ^= (uint64_t)z * 0x27D4EB2F165667C5ULL + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 29;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 32;
    return h;
}
inline float hashf2(int64_t x, int64_t z) {
    return (float)(ihash2(x, z) >> 40) * (1.0f / 16777216.0f);
}
inline float hashf3(int64_t x, int64_t y, int64_t z) {
    return (float)(ihash3(x, y, z) >> 40) * (1.0f / 16777216.0f);
}
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
inline float smoothstepf(float e0, float e1, float x) {
    float t = x < e0 ? 0.f : (x > e1 ? 1.f : (x - e0) / (e1 - e0));
    return t * t * (3.f - 2.f * t);
}
inline float clamp01f(float v) { return v < 0.f ? 0.f : (v > 1.f ? 1.f : v); }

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
float vnoise3(double x, double y, double z) {
    int64_t ix = (int64_t)floor(x), iy = (int64_t)floor(y),
            iz = (int64_t)floor(z);
    float fx = (float)(x - (double)ix), fy = (float)(y - (double)iy),
          fz = (float)(z - (double)iz);
    float ux = fx * fx * (3.f - 2.f * fx), uy = fy * fy * (3.f - 2.f * fy),
          uz = fz * fz * (3.f - 2.f * fz);
    float c000 = hashf3(ix,     iy,     iz);
    float c100 = hashf3(ix + 1, iy,     iz);
    float c010 = hashf3(ix,     iy + 1, iz);
    float c110 = hashf3(ix + 1, iy + 1, iz);
    float c001 = hashf3(ix,     iy,     iz + 1);
    float c101 = hashf3(ix + 1, iy,     iz + 1);
    float c011 = hashf3(ix,     iy + 1, iz + 1);
    float c111 = hashf3(ix + 1, iy + 1, iz + 1);
    float x00 = lerpf(c000, c100, ux), x10 = lerpf(c010, c110, ux);
    float x01 = lerpf(c001, c101, ux), x11 = lerpf(c011, c111, ux);
    float y0 = lerpf(x00, x10, uy),    y1 = lerpf(x01, x11, uy);
    return lerpf(y0, y1, uz);
}

float fbm2(double x, double z, int oct, float lac = 2.0f, float gain = 0.5f) {
    float amp = 1.f, freq = 1.f, sum = 0.f, norm = 0.f;
    for (int i = 0; i < oct; ++i) {
        sum += amp * vnoise2(x * freq, z * freq);
        norm += amp;
        amp *= gain;
        freq *= lac;
    }
    return norm > 0.f ? sum / norm : 0.f;
}

float fbm3(double x, double y, double z, int oct,
           float lac = 2.0f, float gain = 0.5f) {
    float amp = 1.f, freq = 1.f, sum = 0.f, norm = 0.f;
    for (int i = 0; i < oct; ++i) {
        sum += amp * vnoise3(x * freq, y * freq, z * freq);
        norm += amp;
        amp *= gain;
        freq *= lac;
    }
    return norm > 0.f ? sum / norm : 0.f;
}

// ridged multifractal: sharp crests from folded noise, the TerraForged
// "ridge" module that builds mountain chains instead of round bumps
float ridged2(double x, double z, int oct) {
    float amp = 1.f, freq = 1.f, sum = 0.f, norm = 0.f, weight = 1.f;
    for (int i = 0; i < oct; ++i) {
        float n = 1.f - fabsf(vnoise2(x * freq, z * freq) * 2.f - 1.f);
        n *= n;
        n *= weight;
        weight = clamp01f(n * 2.f);
        sum += amp * n;
        norm += amp;
        amp *= 0.5f;
        freq *= 2.1f;
    }
    return norm > 0.f ? sum / norm : 0.f;
}

// ------------------------------------------------------------------ shape
// Flat demo/spawn zone: Chebyshev radius around the spawn point, blended
// smoothly into the natural terrain so there is no visible wall.
constexpr int64_t FLAT_CX = 64, FLAT_CZ = 90, FLAT_R = 240;
constexpr float  FLAT_BLEND = 24.f;
constexpr int    SEA_LEVEL = WATER_SEA_LEVEL; // first empty Y above the water surface

inline float flatMask(int64_t bx, int64_t bz) {
    int64_t dx = bx > FLAT_CX ? bx - FLAT_CX : FLAT_CX - bx;
    int64_t dz = bz > FLAT_CZ ? bz - FLAT_CZ : FLAT_CZ - bz;
    float d = (float)(dx > dz ? dx : dz);
    if (d < FLAT_R) return 1.f;
    if (d < FLAT_R + FLAT_BLEND) return 1.f - (d - FLAT_R) / FLAT_BLEND;
    return 0.f;
}

// TerraForged-style shape: the input domain is warped by its own noise field
// (no more grid-aligned features), the height is the sum of three separated
// modules -- continentness (base), erosion (how much relief survives) and a
// ridged multifractal (mountain chains) -- and a river network carved along
// the zero line of an independent low-frequency field.
struct Shape {
    float h;        // first empty Y above the surface (like the old generator)
    float river;    // 1 inside a river channel, 0 outside
    float rugged;   // 1 = little erosion (rugged relief), 0 = eroded plains
};

Shape terrainShape(int64_t bx, int64_t bz) {
    double x = (double)bx, z = (double)bz;

    // domain warp: sample coordinates pushed sideways by two low-frequency
    // fields, so mountain ridges and coastlines never line up with the lattice
    double wx = x + ((double)fbm2(x * 0.0035 + 121.3, z * 0.0035 + 77.9, 3) - 0.5) * 96.0;
    double wz = z + ((double)fbm2(x * 0.0035 + 55.1,  z * 0.0035 + 203.7, 3) - 0.5) * 96.0;

    float cont  = fbm2(wx * 0.0007,        wz * 0.0007,        4);
    float ero   = fbm2(wx * 0.0017 + 311.7, wz * 0.0017 + 97.1, 3);
    float ridge = ridged2(wx * 0.0021 + 7.7, wz * 0.0021 + 2.9, 4);
    float hills  = fbm2(x * 0.006 + 17.3,   z * 0.006 + 9.1,   4);
    float detail = fbm2(x * 0.02 + 53.7,    z * 0.02 + 31.9,   3);
    float peak   = smoothstepf(0.72f, 0.92f,
                               fbm2(wx * 0.001 + 3.1, wz * 0.001 + 8.3, 4));

    float rugged   = 1.f - ero;                     // little erosion -> rugged
    float oceanMask = 1.f - smoothstepf(0.40f, 0.62f, cont);
    float landMask  = 1.f - oceanMask;
    float mountain  = smoothstepf(0.52f, 0.80f, cont);

    // eroded country is smooth and low; rugged country keeps its relief and
    // grows sharper, taller ridges
    float hillsTerm = (hills * 5.f + detail * 2.f) * (0.35f + 0.65f * ero);
    float mountTerm = mountain * (18.f + ridge * 55.f * (0.45f + 0.55f * rugged));

    float h = -14.f * oceanMask;
    h += landMask * (1.f + hillsTerm + detail * 1.5f * rugged);
    h += landMask * mountTerm;
    h += landMask * peak * peak * 45.f;
    if (h > 120.f) h = 120.f;

    // rivers: a narrow band around the 0.5 line of an independent field. The
    // channel cuts to just below the sea level and fades out in the high
    // mountains (there it reads as a gorge rather than a waterway).
    float rv = fabsf(fbm2(wx * 0.0009 + 207.3, wz * 0.0009 + 113.9, 3) - 0.5f);
    float valley = 1.f - smoothstepf(0.010f, 0.042f, rv);
    float river = valley * landMask * (1.f - smoothstepf(34.f, 70.f, h));
    h = h * (1.f - river) + (float)(SEA_LEVEL - 2) * river;

    Shape s;
    s.h = h;
    s.river = river;
    s.rugged = rugged;
    return s;
}

// Natural terrain height (first empty Y above the surface, like the old
// generator). Flat zone returns 1 (ground occupies Y=0). Blends the shape
// out around the flat spawn zone.
[[maybe_unused]] float terrainHeight(int64_t bx, int64_t bz) {
    float flat = flatMask(bx, bz);
    if (flat >= 1.f) return 1.f;
    return 1.f + (terrainShape(bx, bz).h - 1.f) * (1.f - flat);
}

// Shape blended by the flat-zone mask (the per-column unit used by the
// chunk generator: one shape evaluation per column, reused for the slope).
Shape blendedShape(int64_t bx, int64_t bz) {
    // A window contains many vertical chunks for each X/Z column. Their
    // heightfield shape is identical, but without memoization the costly
    // fractal-noise stack was recomputed for every Y chunk. Keep a small,
    // thread-local set-associative cache: bounded memory, no locking, and
    // exact-coordinate tags make hash collisions correctness-neutral.
    struct Entry { int64_t x=0, z=0; Shape shape{}; bool valid=false; };
    constexpr size_t kWays = 4, kBuckets = 1u << 16;
    // Keep the multi-megabyte memo table off the worker thread's static TLS
    // image: terrain generation runs inside std::async workers whose stack/TLS
    // mapping is bounded by the platform's default thread-stack allocation.
    thread_local std::unique_ptr<Entry[]> cache;
    if (!cache) cache = std::make_unique<Entry[]>(kWays * kBuckets);
    const uint64_t h = ihash2(bx, bz);
    Entry* bucket = &cache[(size_t)(h & (kBuckets - 1)) * kWays];
    for (size_t way=0; way<kWays; ++way) {
        Entry& e=bucket[way];
        if (e.valid && e.x==bx && e.z==bz) return e.shape;
    }
    float flat = flatMask(bx, bz);
    // Inside the fully flattened spawn area, terrainShape()'s noise stack
    // cannot affect height or river output. Preserve the same effective
    // Shape values while avoiding that expensive evaluation.
    Shape s;
    if (flat >= 1.f) s = Shape{1.f, 0.f, 0.f};
    else {
        s = terrainShape(bx, bz);
        s.h = 1.f + (s.h - 1.f) * (1.f - flat);
        s.river *= (1.f - flat);
    }
    // Deterministic replacement among the four ways; collisions only cost a
    // recomputation and cannot return another column's shape.
    Entry& victim=bucket[(h >> 32) & (kWays - 1)];
    victim.x=bx; victim.z=bz; victim.shape=s; victim.valid=true;
    return s;
}

// ------------------------------------------------------------------ biomes
// Earth-like classification (a Whittaker diagram): temperature against
// humidity picks the biome, altitude overrides. The same two fields also
// drive the surface materials and the tree species of each biome.

Climate climateAt(int64_t bx, int64_t bz, float h) {
    // Temperature and humidity depend only on the column; a window has many
    // vertical chunks over the same X/Z footprint and the biome/tree calls
    // ask for the same columns repeatedly. The temperature/humidity memo is
    // a small thread-local set-associative cache; exact-coordinate tags make
    // hash collisions correctness-neutral just like blendedShape().
    struct Entry { int64_t x = 0, z = 0; float temp = 0.f, hum = 0.f; bool valid = false; };
    constexpr size_t kWays = 4, kBuckets = 1u << 16;
    thread_local std::unique_ptr<Entry[]> cache;
    if (!cache) cache = std::make_unique<Entry[]>(kWays * kBuckets);
    const uint64_t ch = ihash2(bx, bz);
    Entry* bucket = &cache[(size_t)(ch & (kBuckets - 1)) * kWays];
    float temp = 0.f, hum = 0.f;
    bool hit = false;
    for (size_t way = 0; way < kWays; ++way) {
        const Entry& e = bucket[way];
        if (e.valid && e.x == bx && e.z == bz) {
            temp = e.temp; hum = e.hum; hit = true; break;
        }
    }
    if (!hit) {
        double x = (double)bx, z = (double)bz;
        temp = fbm2(x * 0.0012 + 91.7, z * 0.0012 + 44.3, 3);
        hum  = fbm2(x * 0.0015 + 17.1, z * 0.0015 + 88.2, 3);
        Entry& victim = bucket[(ch >> 32) & (kWays - 1)];
        victim.x = bx; victim.z = bz; victim.temp = temp; victim.hum = hum;
        victim.valid = true;
    }
    Climate c;
    c.temp = temp;
    c.hum = hum;

    if (h >= 80.f)      c.biome = BIOME_PEAK;
    else if (h >= 55.f) c.biome = BIOME_MOUNTAIN;
    else if (h <= 2.f)  c.biome = BIOME_BEACH;
    else if (c.temp < 0.20f)
        c.biome = c.hum > 0.50f ? BIOME_ICE_SHEET : BIOME_TUNDRA;
    else if (c.temp < 0.36f)
        c.biome = c.hum > 0.45f ? BIOME_TAIGA : BIOME_TUNDRA;
    else if (c.temp < 0.62f)
        c.biome = c.hum > 0.72f ? BIOME_TEMPERATE_RAINFOREST :
                  c.hum > 0.42f ? BIOME_TEMPERATE_FOREST :
                                  BIOME_TEMPERATE_GRASSLAND;
    else
        c.biome = c.hum < 0.20f ? BIOME_DESERT :
                  c.hum < 0.46f ? BIOME_SAVANNA :
                  c.hum < 0.70f ? BIOME_TROPICAL_SEASONAL_FOREST :
                                  BIOME_TROPICAL_RAINFOREST;
    return c;
}

// -------------------------------------------------- materials of the table
// The natural and tree series are referenced by NAME, so materials.cfg
// decides which voxel the terrain actually places (a removed material falls
// back to its built-in stand-in).
uint8_t matOr(const char* name, uint8_t fallback) {
    uint8_t id = matIdByName(name);
    return id ? id : fallback;
}

struct NatMats {
    uint8_t gravel, clay, mud, sandstone, limestone, granite, basalt, moss,
            ice, permafrost;
    uint8_t wood, leaves, spruceLeaves, birchWood, birchLeaves, jungleLeaves,
            acaciaLeaves, palmLeaves, cactus;
};

NatMats natMats() {
    static const NatMats m = {
        matOr("Gravel",    MAT_STONE),
        matOr("Clay",      MAT_DIRT),
        matOr("Mud",       MAT_DIRT),
        matOr("Sandstone", MAT_SAND),
        matOr("Limestone", MAT_STONE),
        matOr("Granite",   MAT_STONE),
        matOr("Basalt",    MAT_STONE),
        matOr("Moss",      MAT_GRASS),
        matOr("Ice",       MAT_SNOW),
        matOr("Permafrost", MAT_DIRT),
        matOr("Wood",         MAT_DIRT),
        matOr("Leaves",       MAT_PLANT),
        matOr("SpruceLeaves", MAT_PLANT),
        matOr("BirchWood",    MAT_WOOD),
        matOr("BirchLeaves",  MAT_LEAVES),
        matOr("JungleLeaves", MAT_LEAVES),
        matOr("AcaciaLeaves", MAT_LEAVES),
        matOr("PalmLeaves",   MAT_LEAVES),
        matOr("Cactus",       MAT_LEAVES),
    };
    return m;
}

// ------------------------------------------------------------------ column
// Material of one underground/surface cell. depth = topSolid - y (0 = top).
// slope = max height difference to the four neighbour columns (from the
// chunk's cached height ring), strat = 3D strata noise in [0,1].
uint8_t columnBlock(const Climate& c, float h, float river, int depth,
                    float slope, float strat, int64_t ax, int64_t /*ay*/,
                    int64_t az) {
    const NatMats M = natMats();

    // riverbeds: gravel, with sand banks where the channel is shallow
    if (river > 0.5f && depth <= 2)
        return hashf2(ax * 3 + 5, az * 3 + 9) < 0.5f ? M.gravel : (uint8_t)MAT_SAND;

    switch (c.biome) {
        case BIOME_DESERT:
            if (depth <= 3) return slope > 1.1f ? M.sandstone : (uint8_t)MAT_SAND;
            if (depth <= 8) return M.sandstone;
            break;
        case BIOME_BEACH:
            if (depth == 0) {
                // shore line: clay patches on the sea floor, mud where a wet
                // lowland meets the water, plain sand otherwise
                if (h < SEA_LEVEL - 4)
                    return strat > 0.62f ? M.clay :
                           (strat < 0.34f ? M.gravel : (uint8_t)MAT_SAND);
                if (h <= SEA_LEVEL && c.hum > 0.52f && strat > 0.55f)
                    return M.mud;
                return MAT_SAND;
            }
            if (depth <= 3) return MAT_SAND;
            break;
        case BIOME_ICE_SHEET:
            if (depth <= 1) return MAT_SNOW;
            if (depth <= 5) return strat > 0.70f ? M.ice : M.permafrost;
            break;
        case BIOME_TUNDRA:
            if (depth == 0) return c.temp < 0.28f ? (uint8_t)MAT_SNOW : M.permafrost;
            if (depth <= 4) return M.permafrost;
            break;
        case BIOME_TAIGA:
            if (depth == 0) return strat > 0.80f ? M.permafrost : (uint8_t)MAT_GRASS;
            if (depth <= 3) return MAT_DIRT;
            break;
        case BIOME_MOUNTAIN:
            if (depth == 0) {
                // scree: gravel on the steep faces, granite spines on top
                if (slope > 1.1f)
                    return strat > 0.55f ? M.gravel : (uint8_t)MAT_STONE;
                if (h > 68.f && strat > 0.45f) return M.granite;
                return MAT_STONE;
            }
            if (depth <= 3 && slope > 1.1f) return M.gravel;
            break;
        case BIOME_PEAK:
            if (depth == 0) {
                if (h >= 92.f || c.temp < 0.32f) return MAT_SNOW;
                if (slope > 1.1f) return M.gravel;
                if (h > 100.f) return M.basalt;
                return M.granite;
            }
            if (depth <= 5) return h > 100.f ? M.basalt : M.granite;
            break;
        case BIOME_TEMPERATE_RAINFOREST:
            if (depth == 0) return strat > 0.42f ? M.moss : (uint8_t)MAT_GRASS;
            if (depth <= 3) return MAT_DIRT;
            break;
        case BIOME_TROPICAL_RAINFOREST:
            if (depth == 0) {
                if (strat > 0.70f) return M.mud;
                return strat > 0.40f ? M.moss : (uint8_t)MAT_GRASS;
            }
            if (depth <= 3) return strat > 0.75f ? M.clay : (uint8_t)MAT_DIRT;
            break;
        default: // grassland / forest / savanna / tropical seasonal
            if (depth == 0) {
                // the temperate forest floor grows moss in the wettest parts
                if (c.biome == BIOME_TEMPERATE_FOREST && c.hum > 0.62f &&
                    strat > 0.58f)
                    return M.moss;
                return MAT_GRASS;
            }
            if (depth <= 3) return MAT_DIRT;
            break;
    }

    // ---- strata: horizontal bands of the rock column, tilted by the 3D
    // noise so cliffs and caves expose different stone side by side
    if (depth > 20) return strat > 0.60f ? M.basalt : M.granite;
    if (depth > 5) {
        if (strat > 0.64f) return M.granite;
        if (strat < 0.36f) return M.limestone;
        return MAT_STONE;
    }
    return MAT_STONE;
}

// ------------------------------------------------------- surface refinement
// Refine the crossing block of a column with 0.5 medium blocks (aligned
// 4x4x4 small-slot groups; the terrain never uses anything smaller). The
// four half-block columns inside the cell take their surface height from a
// bilinear interpolation of the four surrounding column heights plus a
// small per-column jitter: the 1.0 staircase of the heightfield becomes a
// 0.5 one that stays C0 across cell borders, because neighbouring cells
// interpolate the same shared column heights.
//
// h00..h11 are the heights of columns (ax,az) .. (ax+1,az+1); the cell
// (ay) currently holds the solid surface block 'mat'.
void refineSurfaceCell(Chunk& ch, int lx, int ly, int lz,
                       int64_t ax, int64_t ay, int64_t az, uint8_t mat,
                       float h00, float h10, float h01, float h11) {
    int layers[2][2];
    int total = 0, bx = 0, bz = 0;
    float bestH = -1e30f;
    for (int mz = 0; mz < 2; ++mz)
        for (int mx = 0; mx < 2; ++mx) {
            float u = 0.25f + 0.5f * (float)mx, v = 0.25f + 0.5f * (float)mz;
            float hMed = lerpf(lerpf(h00, h10, u), lerpf(h01, h11, u), v);
            hMed += (hashf2(ax * 2 + mx + 911, az * 2 + mz + 337) - 0.5f) * 0.3f;
            int L = (int)floorf((hMed - (float)ay) * 2.f);
            layers[mz][mx] = L < 0 ? 0 : (L > 2 ? 2 : L);
            total += layers[mz][mx];
            if (hMed > bestH) { bestH = hMed; bx = mx; bz = mz; }
        }
    if (total >= 8) return;             // the full block it already is
    if (total == 0) layers[bz][bx] = 1; // keep one medium: no surface dip

    int idx = (lz * CHUNK + ly) * CHUNK + lx;
    int slot = ch.allocSlot();          // zeroed
    ch.cells[idx] = MAT_SUBDIV;
    ch.subdiv[idx] = slot;
    uint8_t* g = &ch.sub[(size_t)slot * SUB_CELLS];
    for (int mz = 0; mz < 2; ++mz)
        for (int mx = 0; mx < 2; ++mx)
            for (int my = 0; my < layers[mz][mx]; ++my)
                for (int dz = 0; dz < 4; ++dz)
                    for (int dy = 0; dy < 4; ++dy)
                        for (int dx = 0; dx < 4; ++dx)
                            g[((size_t)(mz * 4 + dz) * SUB_SCALE +
                               (my * 4 + dy)) * SUB_SCALE + mx * 4 + dx] = mat;
}

// ------------------------------------------------------------ plant tufts
// A tuft of grass replaces the old 1-3 loose small blocks: 2-4 branching
// blades of 0.125 blocks grown by a hash-driven random walk inside the
// cell's sub-grid (which the old placement already allocated anyway, so the
// storage cost is unchanged).
void plantTuft(Chunk& ch, int slx, int sly, int slz, int64_t ax, int64_t az) {
    int idx = ((slz >> 3) * CHUNK + (sly >> 3)) * CHUNK + (slx >> 3);
    if (ch.cells[idx] != MAT_EMPTY) return;
    uint64_t s = ihash2(ax * 71 + 5, az * 97 + 3);
    int slot = ch.allocSlot();          // zeroed
    ch.cells[idx] = MAT_SUBDIV;
    ch.subdiv[idx] = slot;
    uint8_t* g = &ch.sub[(size_t)slot * SUB_CELLS];
    int blades = 2 + (int)(s % 3);
    for (int b = 0; b < blades; ++b) {
        uint64_t h = s >> (b * 11 + 5);
        int x = 2 + (int)(h & 3);
        int z = 2 + (int)((h >> 2) & 3);
        int len = 2 + (int)((h >> 4) & 1);
        for (int i = 0; i < len; ++i) {
            g[((size_t)z * SUB_SCALE + (sly & 7) + i) * SUB_SCALE + x] = MAT_PLANT;
            x += (int)((h >> (6 + i * 2)) & 3) - 1;
            z += (int)((h >> (8 + i * 2)) & 3) - 1;
            if (x < 1) x = 1;
            if (x > 6) x = 6;
            if (z < 1) z = 1;
            if (z > 6) z = 6;
        }
        // a wider tip so the blade ends read as a leaf and not a stick
        g[((size_t)z * SUB_SCALE + (sly & 7) + len) * SUB_SCALE + x] = MAT_PLANT;
        if (x > 0) g[((size_t)z * SUB_SCALE + (sly & 7) + len) * SUB_SCALE + x - 1] = MAT_PLANT;
    }
}

// ------------------------------------------------------------------ trees
// One species per biome family; the trunk and the foliage are separate
// materials of the tree series, so each biome's trees read distinctly.
enum TreeSpecies {
    TREE_OAK, TREE_BIRCH, TREE_SPRUCE, TREE_JUNGLE, TREE_ACACIA, TREE_PALM,
    TREE_CACTUS, TREE_NONE,
};

struct TreePlan {
    int   species;
    int   height;    // trunk blocks
    uint64_t seed;
};

// Does this column anchor a tree? `roll` (one hash in [0,1)) decides against
// the biome's density; the variant roll shapes height. Density is per
// column, so forests form from pure chance and never tile.
TreePlan treeForBiome(const Climate& c, float roll, float variant) {
    TreePlan t{TREE_NONE, 0, 0};
    float r = roll;
    auto pick = [&](float chance, int species, int hMin, int hVar) {
        if (r < chance) {
            t.species = species;
            t.height = hMin + (int)(variant * (float)(hVar + 1));
            if (t.height < hMin) t.height = hMin;
        }
        r -= chance; // the remaining roll feeds the next candidate
    };
    switch (c.biome) {
        case BIOME_TAIGA:
            pick(0.050f, TREE_SPRUCE, 6, 3);
            break;
        case BIOME_TEMPERATE_FOREST:
            pick(0.020f, TREE_BIRCH, 5, 2);
            pick(0.045f, TREE_OAK, 4, 2);
            break;
        case BIOME_TEMPERATE_RAINFOREST:
            pick(0.030f, TREE_BIRCH, 5, 2);
            pick(0.080f, TREE_OAK, 5, 3);
            break;
        case BIOME_TEMPERATE_GRASSLAND:
            pick(0.003f, TREE_OAK, 4, 2);
            break;
        case BIOME_SAVANNA:
            pick(0.014f, TREE_ACACIA, 4, 2);
            break;
        case BIOME_TROPICAL_SEASONAL_FOREST:
            pick(0.012f, TREE_ACACIA, 4, 2);
            pick(0.050f, TREE_OAK, 5, 3);
            break;
        case BIOME_TROPICAL_RAINFOREST:
            pick(0.020f, TREE_OAK, 5, 3);
            pick(0.090f, TREE_JUNGLE, 7, 4);
            break;
        case BIOME_BEACH:
            pick(0.006f, TREE_PALM, 5, 2);
            break;
        case BIOME_DESERT:
            pick(0.008f, TREE_CACTUS, 2, 1);
            break;
        case BIOME_MOUNTAIN:
            if (c.temp > 0.30f) pick(0.008f, TREE_SPRUCE, 5, 3);
            break;
        default:
            break; // tundra, ice, peak: too hostile for trees
    }
    return t;
}

// Write one tree block if it lands inside this chunk. Canopy cells only
// fill air; the trunk may claim the surface cell it roots in. Leaf positions
// are recorded in absolute coordinates BEFORE the chunk-bounds test, so the
// fractal fringe pass sees the whole canopy in every chunk that stamps it.
struct TreeStamp {
    Chunk* ch;
    int64_t c0x, c0y, c0z;
    int trunkWrites = 0;
    struct LeafPos { int64_t x, y, z; uint8_t mat; };
    std::vector<LeafPos> leaves;
    void leaf(int64_t wx, int64_t wy, int64_t wz, uint8_t m) {
        leaves.push_back({wx, wy, wz, m});
    }
    void put(int64_t wx, int64_t wy, int64_t wz, uint8_t m, bool trunk) {
        int64_t lx = wx - c0x, ly = wy - c0y, lz = wz - c0z;
        if (lx < 0 || ly < 0 || lz < 0 ||
            lx >= CHUNK || ly >= CHUNK || lz >= CHUNK)
            return;
        int idx = (int)((lz * CHUNK + ly) * CHUNK + lx);
        if (ch->cells[idx] == MAT_SUBDIV) {
            if (!trunk) return;               // canopy grows around sub-grids
            ch->freeSlot(ch->subdiv[idx]);    // the trunk claims the cell
            ch->subdiv[idx] = -1;
        } else if (ch->cells[idx] != MAT_EMPTY)
            return;                            // terrain wins, tree yields
        ch->cells[idx] = m;
        if (trunk) ++trunkWrites;
    }
};

// canopy radius helpers keep the species shapes readable
inline int oakRadius(int dy) { // dy relative to the tree top
    if (dy >= 1) return 1;
    if (dy == 0 || dy == -1) return 2;
    return 1; // dy == -2
}

// --------------------------------------------------- fractal leaf clumps
// One level of the leaf-clump octree: a hash decision per node, biased so
// the side of the canopy cell that faces the trunk fills denser than the
// outward side. Absolute small-slot coordinates feed the hash, so the
// pattern is identical no matter which chunk stamps the tree.
void clumpLevel(uint8_t* g, int64_t bx, int64_t by, int64_t bz,
                int ox, int oy, int oz, int size, int level, uint8_t mat,
                float pbase, float oxn, float ozn) {
    if (size == 1) {
        g[(size_t)oz * SUB_SCALE * SUB_SCALE + (size_t)oy * SUB_SCALE + ox] = mat;
        return;
    }
    int half = size / 2;
    for (int dz = 0; dz < 2; ++dz)
        for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx) {
                int nx = ox + dx * half, ny = oy + dy * half, nz = oz + dz * half;
                // outwardness: how far this node sits on the away-from-trunk
                // side of the cell (-0.7..0.7); inward nodes fill denser
                float nwx = ((float)nx + (float)size * 0.5f) / 8.f - 0.5f;
                float nwy = ((float)ny + (float)size * 0.5f) / 8.f - 0.5f;
                float nwz = ((float)nz + (float)size * 0.5f) / 8.f - 0.5f;
                float outward = nwx * oxn + nwy * -0.35f + nwz * ozn;
                float p = pbase - 0.18f * outward;
                if (p < 0.35f) p = 0.35f;
                if (p > 0.95f) p = 0.95f;
                int64_t sx = bx + nx, sy = by + ny, sz = bz + nz;
                float h = hashf3(sx * 3 + level * 7 + 1,
                                 sy * 5 + level * 11 + 2,
                                 sz * 7 + level * 13 + 3);
                if (h < p)
                    clumpLevel(g, bx, by, bz, nx, ny, nz, half, level + 1,
                               mat, pbase, oxn, ozn);
            }
}

// Replace one canopy leaf block with a fractal clump of 0.125 blocks
// (~35-50% of the 512 slots). The cell must be empty inside this chunk;
// cells outside it are skipped (the neighbouring chunk stamps its part).
void writeLeafClump(Chunk& ch, int64_t c0x, int64_t c0y, int64_t c0z,
                    int64_t wx, int64_t wy, int64_t wz, uint8_t mat,
                    int64_t anchorX, int64_t anchorZ) {
    int lx = (int)(wx - c0x), ly = (int)(wy - c0y), lz = (int)(wz - c0z);
    if (lx < 0 || ly < 0 || lz < 0 ||
        lx >= CHUNK || ly >= CHUNK || lz >= CHUNK)
        return;
    int idx = (lz * CHUNK + ly) * CHUNK + lx;
    if (ch.cells[idx] != MAT_EMPTY) return; // terrain or another clump wins
    int slot = ch.allocSlot();              // zeroed
    ch.cells[idx] = MAT_SUBDIV;
    ch.subdiv[idx] = slot;
    float dxn = (float)(wx - anchorX), dzn = (float)(wz - anchorZ);
    float len = sqrtf(dxn * dxn + dzn * dzn) + 1e-3f;
    // unit vector pointing outward from the trunk to this cell
    clumpLevel(&ch.sub[(size_t)slot * SUB_CELLS],
               wx * SUB_SCALE, wy * SUB_SCALE, wz * SUB_SCALE,
               0, 0, 0, 8, 0, mat, 0.78f, dxn / len, dzn / len);
}

void stampTree(Chunk& ch, int64_t c0x, int64_t c0y, int64_t c0z,
               int64_t ax, int64_t ay, int64_t az, const TreePlan& t) {
    const NatMats M = natMats();
    TreeStamp st{&ch, c0x, c0y, c0z, 0, {}};
    const uint64_t s = t.seed;

    switch (t.species) {
        case TREE_OAK: {
            for (int i = 1; i <= t.height; ++i)
                st.put(ax, ay + i, az, M.wood, true);
            int top = ay + t.height;
            for (int dy = -2; dy <= 1; ++dy) {
                int r = oakRadius(dy);
                for (int dx = -r; dx <= r; ++dx)
                    for (int dz = -r; dz <= r; ++dz) {
                        if (dx == 0 && dz == 0 && dy < 1) continue; // trunk
                        int d2 = dx * dx + dz * dz;
                        if (d2 > r * r + 1) continue;
                        // break the corners of the wide layers by hash
                        if (r == 2 && abs(dx) == 2 && abs(dz) == 2 &&
                            hashf3(ax + dx, top + dy, az + dz) < 0.5f)
                            continue;
                        st.leaf(ax + dx, top + dy, az + dz, M.leaves);
                    }
            }
            break;
        }
        case TREE_BIRCH: {
            for (int i = 1; i <= t.height; ++i)
                st.put(ax, ay + i, az, M.birchWood, true);
            int top = ay + t.height;
            for (int dy = -2; dy <= 1; ++dy) {
                int r = dy == 0 ? 2 : 1;
                for (int dx = -r; dx <= r; ++dx)
                    for (int dz = -r; dz <= r; ++dz) {
                        if (dx == 0 && dz == 0 && dy < 1) continue;
                        if (dx * dx + dz * dz > r * r + 1) continue;
                        st.leaf(ax + dx, top + dy, az + dz, M.birchLeaves);
                    }
            }
            break;
        }
        case TREE_SPRUCE: {
            for (int i = 1; i <= t.height; ++i)
                st.put(ax, ay + i, az, M.wood, true);
            int top = ay + t.height;
            st.leaf(ax, top + 1, az, M.spruceLeaves); // the tip
            for (int dy = 0; dy >= -t.height + 2; --dy) {
                int ring = t.height + dy;   // widen downwards
                int r = (ring % 2 == 0) ? 1 : 2;
                if (ring < 2) r = 1;
                for (int dx = -r; dx <= r; ++dx)
                    for (int dz = -r; dz <= r; ++dz) {
                        if (dx == 0 && dz == 0) continue;
                        if (abs(dx) == r && abs(dz) == r && r == 2) continue;
                        st.leaf(ax + dx, top + dy, az + dz, M.spruceLeaves);
                    }
            }
            break;
        }
        case TREE_JUNGLE: {
            for (int i = 1; i <= t.height; ++i)
                st.put(ax, ay + i, az, M.wood, true);
            int top = ay + t.height;
            for (int dy = -2; dy <= 0; ++dy) {
                int r = dy == 0 ? 3 : 2;
                for (int dx = -r; dx <= r; ++dx)
                    for (int dz = -r; dz <= r; ++dz) {
                        if (dx == 0 && dz == 0 && dy < 1) continue;
                        int d2 = dx * dx + dz * dz;
                        if (d2 > r * r + 2) continue;
                        if (r == 3 && abs(dx) == 3 && abs(dz) == 3) continue;
                        st.leaf(ax + dx, top + dy, az + dz, M.jungleLeaves);
                    }
            }
            st.leaf(ax, top + 1, az, M.jungleLeaves);
            break;
        }
        case TREE_ACACIA: {
            // a short trunk and a flat, wide crown
            for (int i = 1; i <= t.height; ++i)
                st.put(ax, ay + i, az, M.wood, true);
            int top = ay + t.height;
            for (int dx = -3; dx <= 3; ++dx)
                for (int dz = -3; dz <= 3; ++dz) {
                    int d2 = dx * dx + dz * dz;
                    if (d2 > 10) continue;
                    if (d2 > 5 && hashf3(ax + dx, top, az + dz) < 0.4f) continue;
                    st.leaf(ax + dx, top, az + dz, M.acaciaLeaves);
                }
            for (int dx = -1; dx <= 1; ++dx)
                for (int dz = -1; dz <= 1; ++dz)
                    if (dx * dx + dz * dz <= 2)
                        st.leaf(ax + dx, top + 1, az + dz, M.acaciaLeaves);
            break;
        }
        case TREE_PALM: {
            // a trunk that leans, and four drooping fronds
            int drift = (int)(s % 3) - 1;
            int driftZ = (int)((s >> 8) % 3) - 1;
            int px = ax, pz = az;
            for (int i = 1; i <= t.height; ++i) {
                if (i % 2 == 0) { px = ax + drift * (i / 2); pz = az + driftZ * (i / 2); }
                st.put(px, ay + i, pz, M.wood, true);
            }
            int topY = ay + t.height;
            st.leaf(px, topY + 1, pz, M.palmLeaves);
            const int dirs[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            for (auto& d : dirs)
                for (int k = 1; k <= 3; ++k)
                    st.leaf(px + d[0] * k, topY + (k == 3 ? 0 : 1), pz + d[1] * k,
                            M.palmLeaves);
            break;
        }
        case TREE_CACTUS: {
            for (int i = 1; i <= t.height; ++i)
                st.put(ax, ay + i, az, M.cactus, true);
            // an occasional arm
            if (s % 3 == 0 && t.height >= 2) {
                int armDir = (int)((s >> 4) % 2) ? 1 : -1;
                st.put(ax + armDir, ay + t.height - 1, az, M.cactus, true);
                st.put(ax + armDir, ay + t.height, az, M.cactus, true);
            }
            break;
        }
        default:
            break;
    }

    // ---- fractal leaf fringe. Canopy cells on the outline (a 6-neighbour
    // missing from the leaf list) are candidates; a hash over the absolute
    // cell coordinates picks ~35% of them (jungles stay sparser: their
    // canopies are dense enough already), so every chunk that re-derives
    // this tree agrees on which cells fluff out. Selected cells are replaced
    // by a noise-eaten small-block clump; the rest stay solid leaf blocks,
    // keeping the canopy's bulk and silhouette.
    if (!st.leaves.empty()) {
        const float fringeRate = t.species == TREE_JUNGLE ? 0.18f : 0.35f;
        std::sort(st.leaves.begin(), st.leaves.end(),
                  [](const TreeStamp::LeafPos& a, const TreeStamp::LeafPos& b) {
                      if (a.x != b.x) return a.x < b.x;
                      if (a.y != b.y) return a.y < b.y;
                      return a.z < b.z;
                  });
        auto has = [&](int64_t x, int64_t y, int64_t z) {
            size_t lo = 0, hi = st.leaves.size();
            while (lo < hi) {
                size_t mid = (lo + hi) / 2;
                const TreeStamp::LeafPos& l = st.leaves[mid];
                if (l.x != x)      l.x < x ? lo = mid + 1 : hi = mid;
                else if (l.y != y) l.y < y ? lo = mid + 1 : hi = mid;
                else if (l.z != z) l.z < z ? lo = mid + 1 : hi = mid;
                else return true;
            }
            return false;
        };
        static const int NB[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
        for (const TreeStamp::LeafPos& L : st.leaves) {
            bool outline = false;
            for (auto& d : NB)
                if (!has(L.x + d[0], L.y + d[1], L.z + d[2])) { outline = true; break; }
            if (!outline || hashf3(L.x * 3 + 11, L.y * 5 + 7, L.z * 7 + 3) >= fringeRate) {
                st.put(L.x, L.y, L.z, L.mat, false);
                continue;
            }
            writeLeafClump(ch, c0x, c0y, c0z, L.x, L.y, L.z, L.mat, ax, az);
        }
    }
}

// ------------------------------------------------------------- sky layer
// Above SKY_BASE_Y the overworld generator gives way to the SKY BIOME: a
// band field of floating islands and floating mountain ranges hanging in
// the void. Three bands (chunk-aligned so a chunk is either overworld or
// sky, never both):
//   low islands  [1024, 1152)  small classic floating islands
//   mountains    [1184, 1568)  a slab with ridged ranges rising ~300 blocks
//                              out of it -- the huge vertical span
//   high islands [1600, 1712)  sparse, small
// Every band is shaped by a 2D column profile (region mask, thickness,
// taper) plus 3D noise for the ragged top and the dripping underside.
constexpr int64_t SKY_CHUNK   = SKY_BASE_Y / CHUNK;          // 128

struct SkySpan { int64_t bot, top; };  // solid blocks in [bot, top)

struct SkyCol {
    SkySpan a, b, c;      // the three bands (top exclusive; bot >= top = empty)
    float slabTop;        // band B: the mountain base slab's surface
    bool tree;            // an oak anchors on this column (islands)
    bool treeB;           // a spruce anchors on this column (mountains)
    int treeH;
};

// 2D column profile of the sky layer (about one overworld column's cost).
// A window contains many vertical chunks over the same X/Z footprint; cache
// these deterministic profiles across those chunks rather than repeating
// the full warped multi-octave noise evaluation for every Y slice.
SkyCol skyProfile(int64_t bx, int64_t bz) {
    struct Entry { int64_t x=0, z=0; SkyCol profile{}; bool valid=false; };
    constexpr size_t kWays = 4, kBuckets = 1u << 16;
    // Keep the multi-megabyte cache off worker-thread TLS/stack storage.
    thread_local std::unique_ptr<Entry[]> cache;
    if (!cache) cache = std::make_unique<Entry[]>(kWays * kBuckets);
    const uint64_t h = ihash2(bx, bz);
    Entry* bucket = &cache[(size_t)(h & (kBuckets - 1)) * kWays];
    for (size_t way=0; way<kWays; ++way) {
        const Entry& e = bucket[way];
        if (e.valid && e.x == bx && e.z == bz) return e.profile;
    }

    SkyCol sc{};
    sc.a.top = sc.a.bot = sc.b.top = sc.b.bot = sc.c.top = sc.c.bot = 0;
    sc.slabTop = 0.f;

    double x = (double)bx, z = (double)bz;
    // the island field lives on its own warped domain: sky geography is
    // independent of the overworld below
    double wx = x + ((double)fbm2(x * 0.0028 + 511.3, z * 0.0028 + 97.9, 3) - 0.5) * 140.0;
    double wz = z + ((double)fbm2(x * 0.0028 + 213.1, z * 0.0028 + 403.7, 3) - 0.5) * 140.0;

    float isl   = fbm2(wx * 0.0021 + 31.7,  wz * 0.0021 + 87.1, 4);
    float isl2  = fbm2(wx * 0.006 + 141.9,  wz * 0.006 + 17.3, 3);
    float mount = ridged2(wx * 0.0033 + 77.7, wz * 0.0033 + 23.3, 4);
    float regionB = smoothstepf(0.62f, 0.80f,
                                fbm2(wx * 0.0016 + 611.1, wz * 0.0016 + 217.7, 4));

    // ---- band A: small islands. The region strength tapers the thickness,
    // so island edges thin out to points before breaking into rubble.
    float rA = smoothstepf(0.60f, 0.78f, isl);
    if (rA > 0.02f) {
        float hills = fbm2(wx * 0.012 + 71.3, wz * 0.012 + 313.9, 3);
        float thick = (5.f + isl2 * 16.f) * smoothstepf(0.02f, 0.45f, rA);
        float aTop = (float)SKY_BASE_Y + 44.f + hills * 10.f + isl * 24.f;
        float drop = thick * (1.1f + 1.4f * rA) + isl2 * 10.f;
        sc.a.top = aTop;
        sc.a.bot = aTop - thick - drop * rA;
    }

    // ---- band B: floating mountain ranges. A thick slab ripped out of the
    // world, with ridged ranges rising out of it; the underside tapers with
    // the region strength, so the range ends hang in the air.
    if (regionB > 0.02f) {
        float slabHills = fbm2(wx * 0.008 + 401.7, wz * 0.008 + 97.1, 3);
        sc.slabTop = (float)(SKY_BASE_Y + 176) + slabHills * 14.f;
        float slabThick = (20.f + 34.f * regionB) * smoothstepf(0.02f, 0.4f, regionB);
        float mH = mount * mount * 300.f * regionB;
        sc.b.top = sc.slabTop + mH;
        sc.b.bot = sc.slabTop - slabThick - mH * 0.25f * regionB;
    }

    // ---- band C: sparse high islands
    float rC = smoothstepf(0.66f, 0.84f, fbm2(wx * 0.0019 + 921.3, wz * 0.0019 + 517.9, 4));
    if (rC > 0.02f) {
        float hills = fbm2(wx * 0.011 + 271.9, wz * 0.011 + 711.3, 3);
        float thick = (4.f + isl2 * 10.f) * smoothstepf(0.02f, 0.45f, rC);
        float cTop = (float)(SKY_BASE_Y + 584) + hills * 8.f + rC * 18.f;
        sc.c.top = cTop;
        sc.c.bot = cTop - thick - thick * 1.3f * rC;
    }

    // trees: oaks on island tops, spruces on the mountain meadows
    float roll = hashf2(bx * 23 + 1, bz * 31 + 7);
    sc.tree = roll < 0.020f;
    sc.treeB = roll > 0.985f;
    sc.treeH = 4 + (int)(hashf2(bx * 5 + 3, bz * 9 + 1) * 2.99f);
    Entry& victim = bucket[(h >> 32) & (kWays - 1)];
    victim.x = bx; victim.z = bz; victim.profile = sc; victim.valid = true;
    return sc;
}

// material of one sky cell: depth counts from the band's top surface,
// under from its bottom; strat is the 3D strata noise
uint8_t skyBlock(const SkyCol& /*sc*/, int band, float slabTop, int depth,
                 int under, float slope, float strat) {
    const NatMats M = natMats();
    // the mountain slab reports depth from its own surface
    if (band == 1) {
        float alt = slabTop + depth; // height above the slab
        if (depth <= 0 && alt > 150.f) return MAT_SNOW;   // the snow caps
        if (depth == 0) return alt > 110.f ? MAT_STONE : MAT_GRASS;
        if (depth <= 2 && alt > 110.f) return slope > 1.2f ? M.gravel : (uint8_t)MAT_STONE;
        if (depth <= 3) return MAT_DIRT;
    } else {
        if (depth == 0) return strat > 0.78f ? M.moss : (uint8_t)MAT_GRASS;
        if (depth <= 3) return strat > 0.85f ? M.clay : (uint8_t)MAT_DIRT;
    }
    // the underside drips away: the first layers under the core are bare rock
    if (under < 3) return strat > 0.55f ? M.gravel : (uint8_t)MAT_STONE;
    if (depth > 16) return strat > 0.60f ? M.basalt : M.granite;
    if (depth > 5) {
        if (strat > 0.64f) return M.granite;
        if (strat < 0.36f) return M.limestone;
    }
    return MAT_STONE;
}

// Conservative vertical span of all sky material that can be written into
// the chunks of one XZ chunk column: includes the TREE_MARGIN anchor columns
// around the chunk and the tallest sky tree/plant reach above each band top.
// Used to skip whole empty sky chunks instead of generating them only to
// discover they are empty (critical for wide windows at high altitude).
static bool skyChunkColumnRange(int64_t cx, int64_t cz, int& minBot, int& maxTopExcl) {
    struct Entry { int64_t x = 0, z = 0; int minBot = 0, maxTop = 0; bool valid = false; };
    constexpr size_t kWays = 4, kBuckets = 1u << 14;
    thread_local std::unique_ptr<Entry[]> cache;
    if (!cache) cache = std::make_unique<Entry[]>(kWays * kBuckets);
    const uint64_t h = ihash2(cx, cz);
    Entry* bucket = &cache[(size_t)(h & (kBuckets - 1)) * kWays];
    for (size_t way = 0; way < kWays; ++way) {
        Entry& e = bucket[way];
        if (e.valid && e.x == cx && e.z == cz) {
            minBot = e.minBot; maxTopExcl = e.maxTop;
            return e.minBot <= e.maxTop;
        }
    }
    constexpr int TREE_MARGIN = 3;
    constexpr int TREE_TOP_PAD = 9; // tallest sky tree (6) + canopy/envelope
    const int64_t c0x = cx * CHUNK, c0z = cz * CHUNK;
    int mn = INT_MAX, mx = INT_MIN;
    for (int lx = -TREE_MARGIN; lx < CHUNK + TREE_MARGIN; ++lx)
        for (int lz = -TREE_MARGIN; lz < CHUNK + TREE_MARGIN; ++lz) {
            const SkyCol sc = skyProfile(c0x + lx, c0z + lz);
            const SkySpan spans[3] = { sc.a, sc.b, sc.c };
            for (int band = 0; band < 3; ++band) {
                const SkySpan& sp = spans[band];
                if (sp.top <= sp.bot + 1) continue; // empty band
                const int y0 = (int)ceilf(sp.bot);
                const int y1 = (int)ceilf(sp.top);
                if (y1 <= y0) continue;
                if (y0 < mn) mn = y0;
                if (y1 + TREE_TOP_PAD > mx) mx = y1 + TREE_TOP_PAD;
            }
        }
    Entry& victim = bucket[(h >> 32) & (kWays - 1)];
    victim.x = cx; victim.z = cz; victim.minBot = mn; victim.maxTop = mx; victim.valid = true;
    minBot = mn; maxTopExcl = mx;
    return mn <= mx;
}

void generateSkyChunk(int64_t cx, int64_t cy, int64_t cz, Chunk& ch) {
    const int64_t c0x = cx * CHUNK, c0y = cy * CHUNK, c0z = cz * CHUNK;
    if (c0y >= SKY_TOP_Y) return; // nothing above the highest sky band
    if (terrainChunkGuaranteedEmpty(cx, cy, cz)) return;
    for (int lx = 0; lx < CHUNK; ++lx)
        for (int lz = 0; lz < CHUNK; ++lz) {
            int64_t ax = c0x + lx, az = c0z + lz;
            SkyCol sc = skyProfile(ax, az);
            SkyCol sn = skyProfile(ax, az + 1);
            for (int band = 0; band < 3; ++band) {
                SkySpan sp = band == 0 ? sc.a : band == 1 ? sc.b : sc.c;
                SkySpan spn = band == 0 ? sn.a : band == 1 ? sn.b : sn.c;
                int64_t y0 = (int64_t)ceilf(sp.bot), y1 = (int64_t)ceilf(sp.top);
                if (y0 < c0y) y0 = c0y;
                if (y1 > c0y + CHUNK) y1 = c0y + CHUNK;
                for (int64_t ay = y0; ay < y1; ++ay) {
                    if (ay < GEN_MIN_Y || ay > GEN_MAX_Y) continue;
                    int depth = (int)(sp.top - 1.f - (float)ay);
                    int under = (int)((float)ay - sp.bot);
                    // ragged top and a dripping, tapering underside
                    float carveT = (vnoise3((double)ax * 0.07 + 3.1,
                                            (double)ay * 0.07 + 9.7,
                                            (double)az * 0.07 + 5.3) - 0.5f) * 2.5f;
                    float carveB = (vnoise3((double)ax * 0.05 + 17.9,
                                            (double)ay * 0.05 + 3.3,
                                            (double)az * 0.05 + 21.7) - 0.5f) * 4.5f;
                    if (depth < -(int)carveT || under < (int)carveB) continue;
                    float slope = fabsf(sp.top - spn.top);
                    float strat = fbm3((double)ax * 0.009 + 41.3,
                                       (double)ay * 0.009 + 17.9,
                                       (double)az * 0.009 + 71.7, 2);
                    ch.cells[(lz * CHUNK + (int)(ay - c0y)) * CHUNK + lx] =
                        skyBlock(sc, band, sc.slabTop, depth, under, slope, strat);
                }
            }
            // ---- 0.5 medium refinement of each band's surface crossing
            // cell (floating islands and mountain meadows get the same
            // half-block smoothing as the overworld; carved tops stay blocky)
            for (int band = 0; band < 3; ++band) {
                const SkySpan& sp = band == 0 ? sc.a : band == 1 ? sc.b : sc.c;
                int64_t topSolid = (int64_t)ceilf(sp.top) - 1;
                if (topSolid < c0y || topSolid >= c0y + CHUNK) continue;
                if (topSolid < GEN_MIN_Y || topSolid > GEN_MAX_Y) continue;
                float frac = sp.top - (float)topSolid;
                if (frac <= 0.02f) continue; // flush: the full block it is
                int idx = (lz * CHUNK + (int)(topSolid - c0y)) * CHUNK + lx;
                uint8_t m = ch.cells[idx];
                if (m == MAT_EMPTY || m == MAT_SUBDIV) continue; // carved off
                SkyCol sxp = skyProfile(ax + 1, az);
                SkyCol sxx = skyProfile(ax + 1, az + 1);
                float t00 = band == 0 ? sc.a.top : band == 1 ? sc.b.top : sc.c.top;
                float t10 = band == 0 ? sxp.a.top : band == 1 ? sxp.b.top : sxp.c.top;
                float t01 = band == 0 ? sn.a.top : band == 1 ? sn.b.top : sn.c.top;
                float t11 = band == 0 ? sxx.a.top : band == 1 ? sxx.b.top : sxx.c.top;
                refineSurfaceCell(ch, lx, (int)(topSolid - c0y), lz,
                                  ax, topSolid, az, m, t00, t10, t01, t11);
            }

            // small plants on the grassy island tops
            for (int band = 0; band < 3; band += 2) {
                SkySpan sp = band == 0 ? sc.a : sc.c;
                int64_t topSolid = (int64_t)ceilf(sp.top) - 1;
                if (topSolid < c0y || topSolid >= c0y + CHUNK) continue;
                if (topSolid < SEA_LEVEL) continue;
                if (hashf2(ax * 3 + 1, az * 3 + 7) < 0.10f) {
                    int sly = (int)(topSolid + 1 - c0y) * SUB_SCALE;
                    plantTuft(ch, lx * SUB_SCALE, sly, lz * SUB_SCALE, ax, az);
                }
            }
        }

    // trees on the sky islands: oaks on the low/high bands, spruces on the
    // mountain meadows. Same re-derivation contract as the overworld: every
    // chunk stamps the parts of the neighbouring columns' trees that reach
    // into it.
    constexpr int TREE_MARGIN = 3;
    for (int lx = -TREE_MARGIN; lx < CHUNK + TREE_MARGIN; ++lx)
        for (int lz = -TREE_MARGIN; lz < CHUNK + TREE_MARGIN; ++lz) {
            int64_t ax = c0x + lx, az = c0z + lz;
            SkyCol sc = skyProfile(ax, az);
            for (int band = 0; band < 3; ++band) {
                bool isTree = band == 1 ? sc.treeB : sc.tree;
                if (!isTree) continue;
                SkySpan sp = band == 0 ? sc.a : band == 1 ? sc.b : sc.c;
                int64_t topSolid = (int64_t)ceilf(sp.top) - 1;
                if (topSolid < SEA_LEVEL) continue;
                if (band == 1 && sp.top >= sc.slabTop + 130.f)
                    continue; // spruces only on the meadows, not the peaks
                TreePlan t{band == 1 ? TREE_SPRUCE : TREE_OAK,
                           sc.treeH,
                           (uint32_t)(ihash2(ax * 37 + 1, az * 17 + 9) >> 32)};
                int64_t y0 = topSolid + 1, y1 = topSolid + 1 + t.height + 2;
                if (y1 < c0y || y0 >= c0y + CHUNK) continue;
                stampTree(ch, c0x, c0y, c0z, ax, topSolid, az, t);
            }
        }
}

// ------------------------------------------------------------------ chunk
void generateChunk(int64_t cx, int64_t cy, int64_t cz, Chunk& ch) {
    if (cy >= SKY_CHUNK) { generateSkyChunk(cx, cy, cz, ch); return; }
    const int64_t c0x = cx * CHUNK, c0y = cy * CHUNK, c0z = cz * CHUNK;
    // The natural heightfield is clamped to h <= 120, so topSolid <= 119.
    // The tallest tree plan has an 11-block trunk and its canopy is bounded
    // by the generator's +2-block tree envelope (see the y1 reach test below),
    // making Y >= 134 empty. Chunk 17 starts at Y=136. At the bottom, chunks
    // ending at GEN_MIN_Y are also empty because generated Y is inclusive.
    // Avoid evaluating the full 2D/3D terrain noise for these guaranteed-empty
    // vertical bands; sky chunks are handled by the separate path above.
    if (cy <= -17 || (cy >= 17 && cy < SKY_CHUNK)) return;
    // The cached column bound also catches the all-air bands just above a
    // low terrain surface (cy 5..16) before computing the shape ring.
    if (terrainChunkGuaranteedEmpty(cx, cy, cz)) return;

    // Keep the hot surface pass on a compact direct-index ring. Tree anchors
    // need samples out to +/-5 columns; cache those lazily so surviving tree
    // candidates reuse overlapping heightfield evaluations instead of
    // recomputing center + four slope probes independently.
    constexpr int TREE_MARGIN = 3;
    constexpr int SHAPE_ORIGIN = TREE_MARGIN + 2;
    constexpr int SHAPE_SIDE = CHUNK + 2 * SHAPE_ORIGIN;
    constexpr int R = CHUNK + 2;
    Shape rs[R][R];
    for (int ix = 0; ix < R; ++ix)
        for (int iz = 0; iz < R; ++iz)
            rs[ix][iz] = blendedShape(c0x + ix - 1, c0z + iz - 1);
    Shape treeShapeCache[SHAPE_SIDE][SHAPE_SIDE];
    bool treeShapeReady[SHAPE_SIDE][SHAPE_SIDE]{};
    auto treeShapeAt = [&](int lx, int lz) -> const Shape& {
        if (lx >= -1 && lx <= CHUNK && lz >= -1 && lz <= CHUNK)
            return rs[lx + 1][lz + 1];
        const int ix = lx + SHAPE_ORIGIN, iz = lz + SHAPE_ORIGIN;
        if (!treeShapeReady[ix][iz]) {
            treeShapeCache[ix][iz] = blendedShape(c0x + lx, c0z + lz);
            treeShapeReady[ix][iz] = true;
        }
        return treeShapeCache[ix][iz];
    };

    // Air chunks above the height/tree bound were already rejected by
    // terrainChunkGuaranteedEmpty() at the top of this function using the
    // cached column bound; no second shape ring is needed here.

    for (int lx = 0; lx < CHUNK; ++lx)
        for (int lz = 0; lz < CHUNK; ++lz) {
            int64_t ax = c0x + lx, az = c0z + lz;
            const Shape& sh = rs[lx + 1][lz + 1];
            float h = sh.h;
            float slope = 0.f;
            slope = fmaxf(slope, fabsf(h - rs[lx][lz + 1].h));
            slope = fmaxf(slope, fabsf(h - rs[lx + 2][lz + 1].h));
            slope = fmaxf(slope, fabsf(h - rs[lx + 1][lz].h));
            slope = fmaxf(slope, fabsf(h - rs[lx + 1][lz + 2].h));

            float flat = flatMask(ax, az);
            int   topSolid = (int)floorf(h) - 1;   // highest solid block Y
            int   topAir   = (int)floorf(h);       // first empty Y
            Climate c = flat >= 0.5f ? Climate{BIOME_TEMPERATE_GRASSLAND, 0.5f, 0.5f}
                                     : climateAt(ax, az, h);

            for (int ly = 0; ly < CHUNK; ++ly) {
                int64_t ay = c0y + ly;
                if (ay < GEN_MIN_Y || ay > GEN_MAX_Y) continue;

                bool solid = ay <= topSolid;
                if (solid) {
                    // Near-surface 3D noise: carves overhangs, hollows and
                    // small cliffs while also making occasional rocky bumps.
                    float carve = (vnoise3((double)ax * 0.045 + 3.7,
                                           (double)ay * 0.045 + 1.3,
                                           (double)az * 0.045 + 5.9) - 0.5f) * 3.5f;
                    if (ay > topSolid + carve) solid = false;

                    // Deep underground: cheese caves + larger caverns.
                    if (solid && ay < topSolid - 4) {
                        float cave  = fbm3((double)ax * 0.11 + 13.7,
                                            (double)ay * 0.11 + 7.1,
                                            (double)az * 0.11 + 3.3, 2);
                        float cave2 = fbm3((double)ax * 0.045 + 19.1,
                                            (double)ay * 0.045 + 11.7,
                                            (double)az * 0.045 + 23.9, 2);
                        if (cave > 0.62f || (cave2 > 0.72f && ay < topSolid - 8))
                            solid = false;
                    }
                }

                if (solid) {
                    int depth = topSolid - (int)ay;
                    float strat = fbm3((double)ax * 0.009 + 41.3,
                                       (double)ay * 0.009 + 17.9,
                                       (double)az * 0.009 + 71.7, 2);
                    uint8_t m = columnBlock(c, h, sh.river, depth, slope,
                                            strat, ax, ay, az);
                    ch.cells[(lz * CHUNK + ly) * CHUNK + lx] = m;
                }
            }

            // ---- 0.5 medium refinement of the surface crossing block.
            // Only dry-land columns in the neutral carve band participate:
            // carved hollows and rocky bumps keep their blocky shape, and
            // ground under the sea stays sealed (the fluid fills only plain
            // empty cells, and a subdivided cell must not trap air pockets).
            if (flat < 0.5f && topSolid >= SEA_LEVEL - 1 &&
                topSolid >= c0y && topSolid < c0y + CHUNK &&
                topSolid <= GEN_MAX_Y) {
                float carveS = (vnoise3((double)ax * 0.045 + 3.7,
                                        (double)topSolid * 0.045 + 1.3,
                                        (double)az * 0.045 + 5.9) - 0.5f) * 3.5f;
                if (carveS >= 0.f && carveS < 1.f) {
                    int idx = (lz * CHUNK + (int)(topSolid - c0y)) * CHUNK + lx;
                    uint8_t m = ch.cells[idx];
                    if (m != MAT_EMPTY && m != MAT_SUBDIV && m != MAT_WATER) {
                        const Shape& s00 = rs[lx + 1][lz + 1]; // (ax, az)
                        const Shape& s10 = rs[lx + 2][lz + 1]; // (ax+1, az)
                        const Shape& s01 = rs[lx + 1][lz + 2]; // (ax, az+1)
                        const Shape& s11 = rs[lx + 2][lz + 2]; // (ax+1, az+1)
                        refineSurfaceCell(ch, lx, (int)(topSolid - c0y), lz,
                                          ax, topSolid, az, m,
                                          s00.h, s10.h, s01.h, s11.h);
                    }
                }
            }

            // Ocean / lake / river water: fill the air column above the sea
            // floor up to the water surface. The flat spawn zone stays dry.
            // Cold biomes freeze: shallow water turns to ice entirely, deep
            // water keeps a floating ice sheet.
            if (flat < 0.5f && SEA_LEVEL > topSolid + 1) {
                int64_t waterTop = SEA_LEVEL - 1;
                int colDepth = (int)(waterTop - topSolid);
                bool freeze = c.biome == BIOME_ICE_SHEET ||
                              c.biome == BIOME_TUNDRA;
                for (int ly = 0; ly < CHUNK; ++ly) {
                    int64_t ay = c0y + ly;
                    if (ay <= topSolid || ay > waterTop) continue;
                    if (ay < GEN_MIN_Y || ay > GEN_MAX_Y) continue;
                    int idx = (lz * CHUNK + ly) * CHUNK + lx;
                    if (ch.cells[idx] != MAT_EMPTY) continue;
                    bool ice = freeze &&
                               (colDepth <= 3 || ay >= waterTop - 1);
                    ch.cells[idx] = ice ? natMats().ice : (uint8_t)MAT_WATER;
                }
            }

            // Scattered boulders above the water line on the first empty
            // layer: stone, granite or gravel depending on the strata noise.
            if (flat < 0.5f && topAir >= SEA_LEVEL &&
                topAir >= c0y && topAir < c0y + CHUNK &&
                topAir <= GEN_MAX_Y &&
                hashf2(ax * 5 + 11, az * 5 + 3) < 0.015f) {
                int li = (lz * CHUNK + (topAir - c0y)) * CHUNK + lx;
                float strat = hashf2(ax * 7 + 1, az * 11 + 4);
                ch.cells[li] = strat < 0.45f ? (uint8_t)MAT_STONE
                             : strat < 0.75f ? natMats().granite
                                             : natMats().gravel;
            }

            // Deterministic small plants on suitable surfaces (denser in the
            // rainforests and the taiga, absent on ice and in the desert).
            float plantChance = 0.f;
            switch (c.biome) {
                case BIOME_TROPICAL_RAINFOREST:     plantChance = 0.30f; break;
                case BIOME_TEMPERATE_RAINFOREST:    plantChance = 0.24f; break;
                case BIOME_TAIGA:                   plantChance = 0.16f; break;
                case BIOME_TROPICAL_SEASONAL_FOREST: plantChance = 0.14f; break;
                case BIOME_TEMPERATE_FOREST:        plantChance = 0.16f; break;
                case BIOME_TEMPERATE_GRASSLAND:     plantChance = 0.12f; break;
                case BIOME_SAVANNA:                 plantChance = 0.10f; break;
                default: break;
            }
            if (flat < 0.5f && plantChance > 0.f &&
                topAir >= SEA_LEVEL &&
                topAir >= c0y && topAir < c0y + CHUNK &&
                topAir <= GEN_MAX_Y &&
                hashf2(ax * 3 + 1, az * 3 + 7) < plantChance) {
                int sly = (int)(topAir - c0y) * SUB_SCALE;
                plantTuft(ch, lx * SUB_SCALE, sly, lz * SUB_SCALE, ax, az);
            }
        }

    // ---- trees. The anchor of a tree is decided per COLUMN by hash, and a
    // tree reaches across chunk borders, so every chunk re-derives the
    // anchors in a margin around itself and stamps only the blocks that
    // land inside it. Trees root up to MAX_TREE_H below the chunk's top and
    // can reach into it from the neighbouring chunks.
    for (int lx = -TREE_MARGIN; lx < CHUNK + TREE_MARGIN; ++lx)
        for (int lz = -TREE_MARGIN; lz < CHUNK + TREE_MARGIN; ++lz) {
            int64_t ax = c0x + lx, az = c0z + lz;
            if (flatMask(ax, az) > 0.5f) continue;   // the spawn zone stays bare
            float roll = hashf2(ax * 17 + 3, az * 29 + 1);
            // cheap pre-filter: no biome's cumulative tree density exceeds it
            if (roll >= 0.12f) continue;

            const Shape& s = treeShapeAt(lx, lz);
            int topSolid = (int)floorf(s.h) - 1;
            if ((int)floorf(s.h) <= SEA_LEVEL) continue;   // dry land only
            Climate c = climateAt(ax, az, s.h);
            TreePlan t = treeForBiome(c, roll,
                                      hashf2(ax * 7 + 13, az * 11 + 5));
            if (t.species == TREE_NONE) continue;

            // no trees on cliffs: the roots would dangle
            float hN = treeShapeAt(lx + 2, lz).h;
            float hS = treeShapeAt(lx - 2, lz).h;
            float hE = treeShapeAt(lx, lz + 2).h;
            float hW = treeShapeAt(lx, lz - 2).h;
            float slope = fmaxf(fmaxf(fabsf(s.h - hN), fabsf(s.h - hS)),
                                fmaxf(fabsf(s.h - hE), fabsf(s.h - hW)));
            if (slope > 1.2f) continue;

            // does the tree's Y span reach into this chunk?
            int64_t y0 = topSolid + 1, y1 = topSolid + 1 + t.height + 2;
            if (y1 < c0y || y0 >= c0y + CHUNK) continue;

            t.seed = (uint32_t)(ihash2(ax * 31 + 7, az * 13 + 3) >> 32);
            stampTree(ch, c0x, c0y, c0z, ax, topSolid, az, t);
        }
}

} // namespace

int biomeAtColumn(int64_t bx, int64_t bz) {
    int top; uint8_t s; bool w;
    terrainLODColumn(bx, bz, top, s, w);
    return climateAt(bx, bz, (float)top).biome;
}

void terrainGenerateChunk(int64_t cx, int64_t cy, int64_t cz, Chunk& ch) {
    generateChunk(cx, cy, cz, ch);
}

// Conservative max terrain top for one XZ chunk column, including the
// tree-anchor margin around it. A 4-way memo is essential during a vertical
// fall: the same XZ columns recur for every chunk layer, so the expensive
// shape evaluation happens once per column instead of once per chunk-y.
static int terrainChunkColumnMaxTop(int64_t cx, int64_t cz) {
    struct Entry { int64_t x=0, z=0; int maxTop=0; bool valid=false; };
    constexpr size_t kWays=4, kBuckets=1u<<14;
    thread_local std::unique_ptr<Entry[]> cache;
    if(!cache) cache=std::make_unique<Entry[]>(kWays*kBuckets);
    const uint64_t h=ihash2(cx,cz);
    Entry* bucket=&cache[(size_t)(h&(kBuckets-1))*kWays];
    for(size_t way=0;way<kWays;++way){
        const Entry& e=bucket[way];
        if(e.valid&&e.x==cx&&e.z==cz)return e.maxTop;
    }
    constexpr int TREE_MARGIN=3;
    const int64_t c0x=cx*CHUNK, c0z=cz*CHUNK;
    int maxTop=INT_MIN;
    for(int lx=-TREE_MARGIN;lx<CHUNK+TREE_MARGIN;++lx)
        for(int lz=-TREE_MARGIN;lz<CHUNK+TREE_MARGIN;++lz) {
            const int top=(int)floorf(blendedShape(c0x+lx,c0z+lz).h)-1;
            if(top>maxTop)maxTop=top;
        }
    Entry& victim=bucket[(h>>32)&(kWays-1)];
    victim.x=cx;victim.z=cz;victim.maxTop=maxTop;victim.valid=true;
    return maxTop;
}

bool terrainChunkGuaranteedEmpty(int64_t cx, int64_t cy, int64_t cz) {
    // Overworld: the generator early-outs below GEN_MIN_Y, above the
    // clamped heightfield, and in the vertical gap before the sky layer.
    if (cy <= -17 || (cy >= 17 && cy < SKY_CHUNK)) return true;
    // Sky: the highest band ends below SKY_TOP_Y (1712), so every chunk
    // starting at or above it is empty.
    if (cy * CHUNK >= SKY_TOP_Y) return true;
    if (cy >= SKY_CHUNK) {
        int minBot = 0, maxTopExcl = 0;
        if (!skyChunkColumnRange(cx, cz, minBot, maxTopExcl)) return true;
        const int64_t yLo = (int64_t)cy * CHUNK;
        const int64_t yHi = yLo + CHUNK;
        if ((int64_t)maxTopExcl <= yLo || (int64_t)minBot >= yHi) return true;
        return false;
    }
    // Above the water line an overworld chunk can only receive solid
    // terrain, trees, boulders or plants up to its local height/tree bound.
    // Once that bound (including the tree margin and the tallest canopy)
    // lies below the chunk, the whole chunk is provably empty.
    if (cy > 0 && cy < SKY_CHUNK && (int64_t)cy * CHUNK > SEA_LEVEL - 1) {
        const int maxTop=terrainChunkColumnMaxTop(cx,cz);
        if ((int64_t)cy * CHUNK > (int64_t)maxTop + 16) return true;
    }
    return false;
}

// coarse spans of one sky column for the far-LOD grid (2D only, no carving)
int skyLODSpans(int64_t bx, int64_t bz, int64_t out[6]) {
    SkyCol sc = skyProfile(bx, bz);
    int n = 0;
    if (sc.a.top > sc.a.bot + 1) { out[n++] = (int64_t)ceilf(sc.a.bot); out[n++] = (int64_t)ceilf(sc.a.top); }
    if (sc.b.top > sc.b.bot + 1) { out[n++] = (int64_t)ceilf(sc.b.bot); out[n++] = (int64_t)ceilf(sc.b.top); }
    if (sc.c.top > sc.c.bot + 1) { out[n++] = (int64_t)ceilf(sc.c.bot); out[n++] = (int64_t)ceilf(sc.c.top); }
    return n / 2; // span count; out holds {bot, top} per span
}

void terrainLODColumn(int64_t bx, int64_t bz, int& top, uint8_t& surface, bool& water) {
    float flat = flatMask(bx, bz);
    Shape s = flat >= 0.5f ? Shape{1.f, 0.f, 0.f} : terrainShape(bx, bz);
    top = (int)floorf(s.h) - 1;
    Climate c = flat >= 0.5f ? Climate{BIOME_TEMPERATE_GRASSLAND, 0.5f, 0.5f}
                             : climateAt(bx, bz, s.h);
    const NatMats M = natMats();
    if (s.river > 0.5f) surface = M.gravel;
    else switch (c.biome) {
        case BIOME_DESERT: surface = MAT_SAND; break;
        case BIOME_BEACH:  surface = MAT_SAND; break;
        case BIOME_ICE_SHEET:
        case BIOME_TUNDRA:
        case BIOME_PEAK:   surface = MAT_SNOW; break;
        case BIOME_MOUNTAIN: surface = MAT_STONE; break;
        case BIOME_TAIGA:  surface = MAT_GRASS; break;
        case BIOME_TEMPERATE_RAINFOREST:
        case BIOME_TROPICAL_RAINFOREST: surface = M.moss; break;
        default:           surface = MAT_GRASS; break;
    }
    // distant trees: the coarse proxy column grows to the canopy top so the
    // forests stay visible from far away
    if (flat <= 0.5f && (int)floorf(s.h) > SEA_LEVEL) {
        float roll = hashf2(bx * 17 + 3, bz * 29 + 1);
        if (roll < 0.10f) {
            Climate cc = c;
            TreePlan t = treeForBiome(cc, roll, hashf2(bx * 7 + 13, bz * 11 + 5));
            if (t.species != TREE_NONE) {
                int topSolid = (int)floorf(s.h) - 1;
                top = topSolid + 1 + t.height;
                surface = t.species == TREE_SPRUCE ? M.spruceLeaves :
                          t.species == TREE_BIRCH ? M.birchLeaves :
                          t.species == TREE_JUNGLE ? M.jungleLeaves :
                          t.species == TREE_ACACIA ? M.acaciaLeaves :
                          t.species == TREE_PALM ? M.palmLeaves :
                          t.species == TREE_CACTUS ? M.cactus : M.leaves;
            }
        }
    }
    water = flat < 0.5f && top < SEA_LEVEL - 1;
}

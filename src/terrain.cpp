#include "terrain.h"
#include "renderer.h"
#include "water.h"
#include "world.h"

#include <cmath>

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

// Natural terrain height (first empty Y above the surface, like the old
// generator). Flat zone returns 1 (ground occupies Y=0). Mountains are kept
// within ~120 blocks so they remain visible in the default 32-chunk window.
float terrainHeight(int64_t bx, int64_t bz) {
    double x = (double)bx, z = (double)bz;
    float flat = flatMask(bx, bz);
    if (flat >= 1.f) return 1.f;

    float cont   = fbm2(x * 0.0008,        z * 0.0008,        4);
    float hills  = fbm2(x * 0.006 + 17.3,  z * 0.006 + 9.1,   4);
    float detail = fbm2(x * 0.02 + 53.7,   z * 0.02 + 31.9,   3);
    float ridge  = 1.f - fabsf(fbm2(x * 0.003 + 7.7, z * 0.003 + 2.9, 4) * 2.f - 1.f);
    ridge = ridge * ridge;

    float oceanMask = 1.f - smoothstepf(0.40f, 0.62f, cont);
    float landMask  = 1.f - oceanMask;
    float mountain  = smoothstepf(0.52f, 0.80f, cont);
    float peak      = smoothstepf(0.72f, 0.92f,
                                  fbm2(x * 0.001 + 3.1, z * 0.001 + 8.3, 4));

    float h = -14.f * oceanMask;
    h += landMask * (1.f + hills * 5.f + detail * 2.f);
    h += landMask * mountain * (18.f + ridge * 55.f);
    h += landMask * peak * peak * 45.f;
    if (h > 120.f) h = 120.f;

    return 1.f + (h - 1.f) * (1.f - flat); // blend out from the flat zone
}

// ------------------------------------------------------------------ biomes
enum Biome {
    BIOME_PLAINS = 0,
    BIOME_FOREST,
    BIOME_DESERT,
    BIOME_SAVANNA,
    BIOME_SNOW,
    BIOME_BEACH,
    BIOME_MOUNTAIN,
    BIOME_PEAK,
};

int biomeAt(int64_t bx, int64_t bz, float h) {
    double x = (double)bx, z = (double)bz;
    float temp = fbm2(x * 0.0012 + 91.7, z * 0.0012 + 44.3, 3);
    float hum  = fbm2(x * 0.0015 + 17.1, z * 0.0015 + 88.2, 3);

    if (h >= 80.f) return BIOME_PEAK;
    if (h >= 55.f) return BIOME_MOUNTAIN;
    if (h <= 2.f)  return BIOME_BEACH;
    if (temp < 0.35f) return BIOME_SNOW;
    if (temp > 0.62f && hum < 0.40f) return BIOME_DESERT;
    if (temp > 0.55f && hum < 0.55f) return BIOME_SAVANNA;
    if (hum > 0.55f) return BIOME_FOREST;
    return BIOME_PLAINS;
}

uint8_t surfaceBlock(int biome, int depth) {
    switch (biome) {
        case BIOME_DESERT:
        case BIOME_BEACH:   return depth <= 3 ? MAT_SAND  : MAT_STONE;
        case BIOME_SNOW:    return depth <= 1 ? MAT_SNOW  : (depth <= 4 ? MAT_DIRT : MAT_STONE);
        case BIOME_MOUNTAIN:
        case BIOME_PEAK:    return MAT_STONE;
        default:            return depth <= 3 ? MAT_DIRT  : MAT_STONE;
    }
}

uint8_t surfaceGrass(int biome) {
    switch (biome) {
        case BIOME_DESERT:
        case BIOME_BEACH:   return MAT_SAND;
        case BIOME_SNOW:    return MAT_SNOW;
        case BIOME_MOUNTAIN:
        case BIOME_PEAK:    return MAT_STONE;
        default:            return MAT_GRASS;
    }
}

// ------------------------------------------------------------------ chunk
void generateChunk(int64_t cx, int64_t cy, int64_t cz, Chunk& ch) {
    const int64_t c0x = cx * CHUNK, c0y = cy * CHUNK, c0z = cz * CHUNK;
    for (int lx = 0; lx < CHUNK; ++lx)
        for (int lz = 0; lz < CHUNK; ++lz) {
            int64_t ax = c0x + lx, az = c0z + lz;
            float h = terrainHeight(ax, az);
            int   topSolid = (int)floorf(h) - 1;   // highest solid block Y
            int   topAir   = (int)floorf(h);       // first empty Y
            float flat     = flatMask(ax, az);
            int   biome    = flat >= 0.5f ? BIOME_PLAINS : biomeAt(ax, az, h);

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
                    uint8_t m = depth <= 0 ? surfaceGrass(biome)
                                           : surfaceBlock(biome, depth);
                    ch.cells[(lz * CHUNK + ly) * CHUNK + lx] = m;
                }
            }

            // Ocean / lake water: fill the air column above the sea floor up
            // to the water surface. The flat spawn zone stays dry.
            if (flat < 0.5f && SEA_LEVEL > topSolid + 1) {
                int64_t waterTop = SEA_LEVEL - 1;
                for (int ly = 0; ly < CHUNK; ++ly) {
                    int64_t ay = c0y + ly;
                    if (ay <= topSolid || ay > waterTop) continue;
                    if (ay < GEN_MIN_Y || ay > GEN_MAX_Y) continue;
                    int idx = (lz * CHUNK + ly) * CHUNK + lx;
                    if (ch.cells[idx] == MAT_EMPTY) ch.cells[idx] = MAT_WATER;
                }
            }

            // Scattered stone boulders above the water line on the first
            // empty layer.
            if (flat < 0.5f && topAir >= SEA_LEVEL &&
                topAir >= c0y && topAir < c0y + CHUNK &&
                topAir <= GEN_MAX_Y &&
                hashf2(ax * 5 + 11, az * 5 + 3) < 0.015f) {
                int li = (lz * CHUNK + (topAir - c0y)) * CHUNK + lx;
                ch.cells[li] = MAT_STONE;
            }

            // Deterministic small plants on suitable surfaces (grass/savanna/
            // forest; denser in forests, absent in desert/snow/mountains).
            float plantChance = 0.f;
            if (biome == BIOME_FOREST) plantChance = 0.22f;
            else if (biome == BIOME_PLAINS) plantChance = 0.12f;
            else if (biome == BIOME_SAVANNA) plantChance = 0.08f;
            if (flat < 0.5f && plantChance > 0.f &&
                topAir >= SEA_LEVEL &&
                topAir >= c0y && topAir < c0y + CHUNK &&
                topAir <= GEN_MAX_Y &&
                hashf2(ax * 3 + 1, az * 3 + 7) < plantChance) {
                int sly = (int)(topAir - c0y) * SUB_SCALE;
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

void terrainGenerateChunk(int64_t cx, int64_t cy, int64_t cz, Chunk& ch) {
    generateChunk(cx, cy, cz, ch);
}

void terrainLODColumn(int64_t bx, int64_t bz, int& top, uint8_t& surface, bool& water) {
    float h = terrainHeight(bx, bz);
    top = (int)floorf(h) - 1;
    surface = surfaceGrass(flatMask(bx, bz) >= 0.5f ? BIOME_PLAINS : biomeAt(bx, bz, h));
    water = flatMask(bx, bz) < 0.5f && top < SEA_LEVEL - 1;
}

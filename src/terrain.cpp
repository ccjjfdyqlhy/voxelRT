#include "terrain.h"
#include "renderer.h"
#include "materials.h"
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

inline float clamp01f(float v) { return v < 0.f ? 0.f : (v > 1.f ? 1.f : v); }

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
float terrainHeight(int64_t bx, int64_t bz) {
    float flat = flatMask(bx, bz);
    if (flat >= 1.f) return 1.f;
    return 1.f + (terrainShape(bx, bz).h - 1.f) * (1.f - flat);
}

// Shape blended by the flat-zone mask (the per-column unit used by the
// chunk generator: one shape evaluation per column, reused for the slope).
Shape blendedShape(int64_t bx, int64_t bz) {
    float flat = flatMask(bx, bz);
    Shape s = terrainShape(bx, bz);
    if (flat >= 1.f) { s.h = 1.f; s.river = 0.f; return s; }
    s.h = 1.f + (s.h - 1.f) * (1.f - flat);
    s.river *= (1.f - flat);
    return s;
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

struct Climate {
    int   biome;
    float temp, hum;
};

Climate climateAt(int64_t bx, int64_t bz, float h) {
    double x = (double)bx, z = (double)bz;
    Climate c;
    c.temp = fbm2(x * 0.0012 + 91.7, z * 0.0012 + 44.3, 3);
    c.hum  = fbm2(x * 0.0015 + 17.1, z * 0.0015 + 88.2, 3);

    if (h >= 80.f)      c.biome = BIOME_PEAK;
    else if (h >= 55.f) c.biome = BIOME_MOUNTAIN;
    else if (h <= 2.f)  c.biome = BIOME_BEACH;
    else if (c.temp < 0.35f) c.biome = BIOME_SNOW;
    else if (c.temp > 0.62f && c.hum < 0.40f) c.biome = BIOME_DESERT;
    else if (c.temp > 0.55f && c.hum < 0.55f) c.biome = BIOME_SAVANNA;
    else if (c.hum > 0.55f) c.biome = BIOME_FOREST;
    else                    c.biome = BIOME_PLAINS;
    return c;
}

// -------------------------------------------------- materials of the table
// The natural series is referenced by NAME, so materials.cfg decides which
// voxel the terrain actually places (a removed material falls back).
uint8_t matOr(const char* name, uint8_t fallback) {
    uint8_t id = matIdByName(name);
    return id ? id : fallback;
}

struct NatMats {
    uint8_t gravel, clay, mud, sandstone, limestone, granite, basalt, moss,
            ice, permafrost;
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
    };
    return m;
}

// ------------------------------------------------------------------ column
// Material of one underground/surface cell. depth = topSolid - y (0 = top).
// slope = max height difference to the four neighbour columns (from the
// chunk's cached height ring), strat = 3D strata noise in [0,1].
uint8_t columnBlock(const Climate& c, float h, float river, int depth,
                    float slope, float strat, int64_t ax, int64_t ay,
                    int64_t az) {
    const NatMats M = natMats();

    // riverbeds: gravel, with sand banks where the channel is shallow
    if (river > 0.5f && depth <= 2)
        return hashf2(ax * 3 + 5, az * 3 + 9) < 0.5f ? M.gravel : MAT_SAND;

    switch (c.biome) {
        case BIOME_DESERT:
            if (depth <= 3) return slope > 1.1f ? M.sandstone : MAT_SAND;
            if (depth <= 8) return M.sandstone;
            break;
        case BIOME_BEACH:
            if (depth == 0) {
                // shore line: clay patches on the sea floor, mud where a wet
                // lowland meets the water, plain sand otherwise
                if (h < SEA_LEVEL - 4)
                    return strat > 0.62f ? M.clay :
                           (strat < 0.34f ? M.gravel : MAT_SAND);
                if (h <= SEA_LEVEL && c.hum > 0.52f && strat > 0.55f)
                    return M.mud;
                return MAT_SAND;
            }
            if (depth <= 3) return MAT_SAND;
            break;
        case BIOME_SNOW:
            if (depth <= 1) return MAT_SNOW;
            if (depth <= 4) return M.permafrost;
            if (depth <= 6 && strat > 0.72f) return M.ice; // frozen ground
            break;
        case BIOME_MOUNTAIN:
            if (depth == 0) {
                // scree: gravel on the steep faces, granite spines on top
                if (slope > 1.1f)
                    return strat > 0.55f ? M.gravel : MAT_STONE;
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
        default:
            if (depth == 0) {
                // forest floors grow moss in the wettest parts
                if (c.biome == BIOME_FOREST && c.hum > 0.62f && strat > 0.58f)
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

// ------------------------------------------------------------------ chunk
void generateChunk(int64_t cx, int64_t cy, int64_t cz, Chunk& ch) {
    const int64_t c0x = cx * CHUNK, c0y = cy * CHUNK, c0z = cz * CHUNK;

    // shape ring: the 8x8 columns plus a 1-wide border (one shape evaluation
    // per column, reused for the slope), blended by the flat-zone mask
    constexpr int R = CHUNK + 2;
    Shape rs[R][R];
    for (int ix = 0; ix < R; ++ix)
        for (int iz = 0; iz < R; ++iz)
            rs[ix][iz] = blendedShape(c0x + ix - 1, c0z + iz - 1);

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
            Climate c = flat >= 0.5f ? Climate{BIOME_PLAINS, 0.5f, 0.5f}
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

            // Ocean / lake / river water: fill the air column above the sea
            // floor up to the water surface. The flat spawn zone stays dry.
            // In the cold biome the surface freezes: shallow water turns to
            // ice entirely, deep water keeps a floating ice sheet.
            if (flat < 0.5f && SEA_LEVEL > topSolid + 1) {
                int64_t waterTop = SEA_LEVEL - 1;
                int colDepth = (int)(waterTop - topSolid);
                bool freeze = c.biome == BIOME_SNOW;
                for (int ly = 0; ly < CHUNK; ++ly) {
                    int64_t ay = c0y + ly;
                    if (ay <= topSolid || ay > waterTop) continue;
                    if (ay < GEN_MIN_Y || ay > GEN_MAX_Y) continue;
                    int idx = (lz * CHUNK + ly) * CHUNK + lx;
                    if (ch.cells[idx] != MAT_EMPTY) continue;
                    bool ice = freeze &&
                               (colDepth <= 3 || ay >= waterTop - 1);
                    ch.cells[idx] = ice ? natMats().ice : MAT_WATER;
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
                ch.cells[li] = strat < 0.45f ? MAT_STONE
                             : strat < 0.75f ? natMats().granite
                                             : natMats().gravel;
            }

            // Deterministic small plants on suitable surfaces (grass/savanna/
            // forest; denser in forests, absent in desert/snow/mountains).
            float plantChance = 0.f;
            if (c.biome == BIOME_FOREST) plantChance = 0.22f;
            else if (c.biome == BIOME_PLAINS) plantChance = 0.12f;
            else if (c.biome == BIOME_SAVANNA) plantChance = 0.08f;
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
    float flat = flatMask(bx, bz);
    Shape s = flat >= 0.5f ? Shape{1.f, 0.f, 0.f} : terrainShape(bx, bz);
    top = (int)floorf(s.h) - 1;
    Climate c = flat >= 0.5f ? Climate{BIOME_PLAINS, 0.5f, 0.5f}
                             : climateAt(bx, bz, s.h);
    if (s.river > 0.5f) surface = natMats().gravel;
    else if (c.biome == BIOME_DESERT || c.biome == BIOME_BEACH) surface = MAT_SAND;
    else if (c.biome == BIOME_SNOW) surface = MAT_SNOW;
    else if (c.biome == BIOME_MOUNTAIN || c.biome == BIOME_PEAK)
        surface = c.biome == BIOME_PEAK ? MAT_SNOW : MAT_STONE;
    else surface = MAT_GRASS;
    water = flat < 0.5f && top < SEA_LEVEL - 1;
}

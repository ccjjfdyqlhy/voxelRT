#pragma once
// Realistic procedural terrain generation (CPU side).
//
// This module replaces the old "rolling hills" generator with a layered,
// deterministic infinite-world model:
//   - multi-octave value-noise fBm heightfield (continents -> hills -> peaks)
//   - biome classification from temperature/humidity/elevation noise
//   - biome-dependent surface materials (grass / sand / snow / stone / dirt)
//   - 3D noise caves, caverns and near-surface overhang carving
//   - deterministic plants and boulders on suitable surfaces
//
// The generator is intentionally self-contained: it only writes into a Chunk
// and uses absolute int64 block coordinates, so it remains exact and seamless
// at any distance from the origin.

#include <cstdint>

struct Chunk;

// Deterministically generate one cubic chunk of natural terrain.
// cy is the chunk index along Y (each chunk is 8 blocks tall); only blocks
// inside [GEN_MIN_Y, GEN_MAX_Y] are written, everything else stays empty.
void terrainGenerateChunk(int64_t cx, int64_t cy, int64_t cz, Chunk& ch);

// True when the procedural generator is guaranteed to leave this chunk
// empty (no terrain, sky band or tree can reach it). Used by the cache
// preloader to avoid allocating and visiting empty air/rock chunks.
bool terrainChunkGuaranteedEmpty(int64_t cx, int64_t cy, int64_t cz);

// Coarse distant terrain column; no full chunks are generated or cached.
void terrainLODColumn(int64_t bx, int64_t bz, int& top, uint8_t& surface, bool& water);

enum Biome {
    BIOME_ICE_SHEET = 0,  // polar ice: frozen ground, frozen sea
    BIOME_TUNDRA,         // cold, dry: permafrost, no trees
    BIOME_TAIGA,          // cold, humid: boreal coniferous forest (spruce)
    BIOME_TEMPERATE_GRASSLAND,
    BIOME_TEMPERATE_FOREST,      // oak + birch
    BIOME_TEMPERATE_RAINFOREST,  // dense, mossy
    BIOME_DESERT,                // hot, dry: sand + cactus
    BIOME_SAVANNA,               // hot, seasonal: acacia
    BIOME_TROPICAL_SEASONAL_FOREST,
    BIOME_TROPICAL_RAINFOREST,   // tall jungle trees
    BIOME_BEACH,
    BIOME_MOUNTAIN,
    BIOME_PEAK,
};

// the climate field of the generator (the same struct the surface materials
// and tree species come from); climateAt itself is internal to terrain.cpp
struct Climate {
    int   biome;
    float temp, hum;
};
// the biome of a column (the weather system reads it)
int biomeAtColumn(int64_t bx, int64_t bz);

// The sky layer: above SKY_BASE_Y the overworld generator gives way to the
// sky biome (floating islands and floating mountain ranges in bands).
// Chunk-aligned, so a chunk is either overworld or sky, never both.
static constexpr int64_t SKY_BASE_Y = 1024;
static constexpr int64_t SKY_TOP_Y  = 1712; // nothing is generated above

// Coarse solid spans of one sky column, as {bot, top} pairs (top exclusive,
// block coords). Returns the span count (up to 3).
int skyLODSpans(int64_t bx, int64_t bz, int64_t out[6]);

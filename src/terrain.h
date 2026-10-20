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

// Coarse distant terrain column; no full chunks are generated or cached.
void terrainLODColumn(int64_t bx, int64_t bz, int& top, uint8_t& surface, bool& water);

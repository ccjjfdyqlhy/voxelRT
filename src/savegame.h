#pragma once
// Chunked incremental save system for the infinite world.
//
// The world is stored in cubic chunks (8x8x8 large blocks); 8x8x8 chunks
// form a "set" (64x64x64 large blocks). Each set is one save file:
//   saves/set_<sx>_<sy>_<sz>.bin  - snapshot of one set (self-contained:
//                                   chunk presence bitmap + chunk cells with
//                                   inline sub-grid data + spheres inside the
//                                   set bounds). Only VISITED chunks are
//                                   present, so the save grows linearly as
//                                   the world is explored. Set files are
//                                   merged on rewrite: chunks that were
//                                   unloaded from the cache are preserved.
//   saves/journal.bin            - appended incremental edit journal
//                                  (absolute int64 coordinate records)
//   saves/state.bin              - world state: total open time, world clock,
//                                  window origin + local player position,
//                                  view/hotbar, etc.
//
// Sets stream into the cache lazily (save_set_load_into, called by
// World::ensureChunk). save_flush() appends the journal and rewrites the
// sets touched since the last flush; when the journal grows past a
// threshold every cached set is rewritten (compaction).

#include "world.h"

struct WorldState {
    double  playSeconds  = 0.0;    // total time the world has been open
    double  dayTime      = 210.0;  // world clock
    // window origin (absolute chunk coords) + window-local player position:
    // absolute position = origin*8 + local, exact at any distance
    int64_t winCX = 0, winCZ = 0;
    float   px = 64.f, py = 1.f, pz = 90.f;
    float   vx = 0, vy = 0, vz = 0;
    float   yaw = 0, pitch = 0;
    float   sphereRadius = 0.5f;
    float   zoomLevel    = 0.22f;
    uint8_t fly = 0, onGround = 0, selected = 0;
    uint8_t slotMat[9]   = {};     // MAT_EMPTY = empty slot
    uint8_t slotShape[9] = {};
};

bool save_state_load(WorldState& s);
bool save_world_exists();               // a V2 save exists
bool save_load_world(World& w);         // journal replay (sets stream lazily)
void save_flush(World& w, const WorldState& s);

// pull one set file into the world's chunk cache (no-op if missing);
// used by World::ensureChunk
bool save_set_load_into(World& w, int64_t sx, int64_t sy, int64_t sz);

// journaling (call after each successful edit; absolute coordinates)
void save_journal_large(int64_t x, int64_t y, int64_t z, uint8_t mat);
void save_journal_small(int64_t sx, int64_t sy, int64_t sz, uint8_t mat);
void save_journal_sphere_add(const SphereD& s);
void save_journal_sphere_remove(const SphereD& s); // matched by value

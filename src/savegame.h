#pragma once
// Chunked incremental save system for the infinite world, with multi-scene
// management.
//
// Each scene is a directory  saves/<sceneName>/  containing:
//   meta.bin    - 'VWM1' scene metadata (name, created/lastOpened time,
//                 total play seconds)
//   state.bin   - 'VWS5' world state (total open time, world clock, window
//                 origin (int64 chunk coords, incl. Y) + local player pos,
//                 view/hotbar/backpack, etc. ('VWS4' files still load -
//                 the backpack comes up empty)
//   journal.bin - 'VWJ2' appended incremental edit journal (absolute int64
//                 coordinate records)
//   atmo.bin    - 'VAT1' optional Revelation atmospheric/volumetric entity
//                 snapshot (world.volEntities; journal adds/removes replay
//                 over it and save_flush rewrites it)
//   set_<sx>_<sy>_<sz>.bin - 'VXS2' snapshot of one 64x64x64-block set
//                 (self-contained: chunk presence bitmap + chunk cells with
//                 inline sub-grid data + spheres inside the set bounds).
//                 Only VISITED chunks are present, so the save grows
//                 linearly as the world is explored. Set files are merged
//                 on rewrite: chunks unloaded from the cache are preserved.
//
// saves/last.txt stores the name of the last opened scene (Continue button).
//
// Sets stream into the cache lazily (save_set_load_into, called by
// World::ensureChunk). save_flush() appends the journal and rewrites the
// sets touched since the last flush; when the journal grows past a
// threshold every cached set is rewritten (compaction).

#include "world.h"
#include <vector>

struct WorldState {
    double  playSeconds  = 0.0;    // total time the world has been open
    double  dayTime      = 210.0;  // world clock
    // window origin (absolute chunk coords) + window-local player position:
    // absolute position = origin*8 + local, exact at any distance
    int64_t winCX = 0, winCY = 0, winCZ = 0;
    float   px = 64.f, py = 1.f, pz = 90.f;
    float   vx = 0, vy = 0, vz = 0;
    float   yaw = 0, pitch = 0;
    float   sphereRadius = 0.5f;
    float   zoomLevel    = 0.22f;
    uint8_t fly = 0, onGround = 0, selected = 0;
    uint8_t slotMat[9]   = {};     // MAT_EMPTY = empty slot
    uint8_t slotShape[9] = {};
    uint8_t invMat[36]   = {};     // the backpack: 4 rows x 9 cols above
    uint8_t invShape[36] = {};     // the hotbar (VWS5; empty in VWS4 saves)
    uint8_t blockSize = 2;         // block placement size (BlockSize)
};

// Scene creation presets. Stored in meta.bin so the game knows how to seed a
// fresh scene; existing 92-byte meta files without the field default to demo.
enum ScenePreset {
    SCENE_PRESET_DEMO   = 0, // current demo terrain + test structures
    SCENE_PRESET_RANDOM = 1, // infinite procedural terrain, no demo structures
    SCENE_PRESET_VOID   = 2, // empty world, only one Light block at (0,0,0)
    SCENE_PRESET_COUNT
};

const char* scenePresetName(int preset);
int         scenePresetFromName(const char* name); // -1 when unknown

struct SceneMeta {
    char     name[64]    = {};
    int64_t  created     = 0;   // unix time
    int64_t  lastOpened  = 0;
    double   playSeconds = 0.0;
    uint8_t  preset      = SCENE_PRESET_DEMO;
};

// ---- current scene (call save_set_scene before any load/save/journal op)
void        save_set_scene(const char* name); // switches the active scene dir
const char* save_current_scene();             // active scene name ("" if none)

// ---- scene management (UI uses these directly)
bool save_scene_list(std::vector<SceneMeta>& out);         // sorted by lastOpened desc
bool save_scene_create(const char* name,
                       int preset = SCENE_PRESET_DEMO);     // fails if invalid/existing
bool save_scene_delete(const char* name);                  // removes the whole dir
bool save_scene_rename(const char* oldName, const char* newName);
bool save_scene_exists(const char* name);
bool save_scene_name_valid(const char* name);              // [A-Za-z0-9 _-], 1..40
bool save_scene_get_meta(const char* name, SceneMeta& out); // read a scene's meta.bin
int  save_scene_preset(const char* name);                  // preset (demo when missing)
bool save_scene_set_preset(const char* name, int preset);  // rewrite meta.bin preset

// last-opened scene (saves/last.txt)
bool save_last_scene(char* out, size_t n);
void save_set_last_scene(const char* name);

// ---- active scene io
bool save_state_load(WorldState& s);
bool save_world_exists();               // a state file exists in the scene
bool save_load_world(World& w);         // journal replay (sets stream lazily)
void save_flush(World& w, const WorldState& s); // also updates meta.bin
// Autosave fast path: state/meta/journal only (journal replay keeps
// edits safe); touched sets are committed separately in budgeted
// steps so a newly visited multi-MB area cannot freeze a frame.
void save_flush_state_only(World& w, const WorldState& s);
// Write at most ~budgetMs worth of touched sets; returns true when
// no touched set remains.
bool save_flush_pending_sets(World& w, double budgetMs);

// ---- incremental journal replay (scene-loading progress bar)
struct JournalReader {
    std::vector<uint8_t> data; // whole journal buffer (magic + records)
    size_t pos = 0;            // next record offset
};
bool  save_journal_begin(JournalReader& r);  // loads journal.bin; false if none
float save_journal_progress(const JournalReader& r); // 0..1 (1 when none/empty)
// applies up to maxRecords records to the world; sets done when finished
size_t save_journal_step(World& w, JournalReader& r, size_t maxRecords,
                         bool& done);

// pull one set file into the world's chunk cache (no-op if missing);
// used by World::ensureChunk
bool save_set_load_into(World& w, int64_t sx, int64_t sy, int64_t sz);

// Scene-load preload: read every set file in the scene and warm the
// world cache with its chunks. All-empty chunks are skipped (later
// lazy set loads still restore them if the player reaches them), so
// preloading does not pay for empty air/underground snapshots. The
// loaded chunks are not marked as explored. progress is called as
// (doneSets, totalSets) when non-null.
size_t save_preload_scene_chunks(World& w,
                                 void (*progress)(int,int) = nullptr);

// journaling (call after each successful edit; absolute coordinates)
void save_journal_large(int64_t x, int64_t y, int64_t z, uint8_t mat);
void save_journal_small(int64_t sx, int64_t sy, int64_t sz, uint8_t mat);
void save_journal_subdiv(int64_t x, int64_t y, int64_t z, const uint8_t* sub);
// medium block = one record for an aligned 4x4x4 small-slot group (sx,sy,sz
// is the group origin in absolute small coordinates)
void save_journal_medium(int64_t sx, int64_t sy, int64_t sz, uint8_t mat);
// a water source for the fluid simulation (the water the player placed).
// The flow that comes out of it is derived, not journalled.
void save_journal_water_source(int64_t x, int64_t y, int64_t z, bool add);
void save_journal_sphere_add(const SphereD& s);
void save_journal_sphere_remove(const SphereD& s); // matched by value
// Revelation atmospheric / volumetric entities (persisted in journal and
// snapshotted to atmo.bin on save_flush).
void save_journal_atmo_add(const VolEntityD& e);
void save_journal_atmo_remove(uint32_t id);
bool save_vol_entities_load(World& w);
bool save_vol_entities_write(World& w);

// Read-only far-LOD snapshots: capture the directory on the main thread, then
// decode coarse saved chunks in a worker without mutating the world cache.
std::string save_scene_directory();
void save_read_far_lod(FarBand& band,const std::string& directory);

#pragma once
// Extensible voxel material table.
//
// Every material used to be hard-coded: a MatId enum here, an albedo switch
// in the renderer, another colour switch in the UI, dielectric tests spelled
// out by id in three places. The table is now data -- a MaterialDef per
// material, defaulted in code (materials.cpp) and overridable per material
// from materials.cfg next to config.cfg. Optical properties (colour, kind,
// IOR, frost, transmission tint, emission) and physical properties (solid,
// liquid, plant, natural category) are both part of the definition, so a new
// voxel is a config section, not a code change.
//
// IDs are stored in saves and the journal, so they are part of the save
// format: built-ins occupy 1..14 (never move them), 16..228 is reserved for
// texture materials (textures/*.ppm are assigned ids from 16 up at load
// time), 229 is the built-in Cloud block, and 246..255 is the natural range
// shipped with the game. A user material may take any free id in 15,
// 230..245 or any texture id above the loaded texture count.
//
// Host side reads this table directly (ui/main/physics/terrain/mesh); the
// GPU gets a packed copy (MaterialGPU in renderer.h) uploaded per device.

#include "core_types.h"

struct MaterialDef {
    uint8_t id    = 0;
    uint8_t kind  = MK_DIFFUSE;
    uint8_t solid   = 1;
    uint8_t liquid  = 0;
    uint8_t plant   = 0;
    uint8_t natural = 0;
    char    name[24] = {};
    // ---- optical
    float color[3] = {0.9f, 0.9f, 0.9f}; // surface albedo (denoiser feature,
                                         // sun-pane tint for dielectrics)
    float icon[3]  = {0.9f, 0.9f, 0.9f}; // flat colour for UI icons + debris
    float tint[3]  = {1.f, 1.f, 1.f};    // metal: per-bounce reflection tint
                                         // dielectric: per-crossing tint
    float ior      = 0.f;                // dielectric index of refraction
    float frost    = 0.f;                // dielectric refraction jitter (0 clear)
    float emission = 0.f;                // emissive radiance scale
    // ---- physics (all configurable from materials.cfg)
    float friction    = 0.5f;  // 0 = slick, 1 = full grip
    float drag        = 0.08f; // linear air drag per second
    float restitution = 0.12f; // normal bounce
    float density     = 2.0f;  // relative mass per unit volume
};

// ---- table access (host)
int               materialCount();          // number of defined materials
const MaterialDef* materialAt(int i);       // defined materials, in id order
const MaterialDef* matDef(uint8_t id);      // nullptr when undefined
const MaterialDef& matById(uint8_t id);     // never null (undefined -> quartz)
uint8_t            matIdByName(const char* name); // 0 when unknown
const char*        matDefName(uint8_t id);

bool matIsSolid(uint8_t id);
bool matIsLiquid(uint8_t id);
bool matIsPlant(uint8_t id);
bool matIsNatural(uint8_t id);
bool matIsMetal(uint8_t id);
bool matIsDielectric(uint8_t id);
bool matIsEmissive(uint8_t id);
bool matIsCloud(uint8_t id);
// ---- physics (rigid bodies, player ground control)
// friction, drag, restitution and density come directly from MaterialDef
// (materials.cfg keys friction / drag / restitution / density). Unknown ids
// use the built-in quartz fallback unless overridden in the config file.
float matFriction(uint8_t id);
float matDrag(uint8_t id);
float matRestitution(uint8_t id);
float matDensity(uint8_t id);
// flat colour used by the UI icons and the break debris
void matIconColor(uint8_t id, float& r, float& g, float& b);

// ---- persistence
// Parse materials.cfg (same directory rules as config.cfg: relative to the
// working directory). Missing file -> the default file is written once so
// the table is discoverable and editable. Unknown sections/keys are warned
// about and skipped; the built-in defaults survive any parse failure.
void materials_load();

// packed 256-entry GPU table (index = material id; undefined ids inherit the
// built-in fallback) -- renderer.cu uploads this per device
#include <vector>
struct MaterialGPU;
void materials_gpu_table(std::vector<MaterialGPU>& out);

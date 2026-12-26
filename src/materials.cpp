#include "materials.h"
#include "renderer.h"
#include "water.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// ------------------------------------------------------------------ table
namespace {

std::vector<MaterialDef> g_mats;      // defined materials, id order
MaterialDef              g_fallback;  // undefined ids render as quartz
// O(1) property bytes used by the hot physics loops. matById() does a linear
// scan of the editable table, which was called millions of times per second
// from fluid/rigid collision code.
uint8_t g_solidFlags[256]{};
uint8_t g_liquidFlags[256]{};
uint8_t g_plantFlags[256]{};
uint8_t g_dielectricFlags[256]{};
uint8_t g_emissiveFlags[256]{};
uint8_t g_cloudFlags[256]{};
void rebuildFlagTable() {
    for (int i = 0; i < 256; ++i) {
        g_solidFlags[i] = g_fallback.solid;
        g_liquidFlags[i] = g_fallback.liquid;
        g_plantFlags[i] = g_fallback.plant;
        g_dielectricFlags[i] = g_fallback.kind == MK_DIELECTRIC;
        g_emissiveFlags[i] = g_fallback.kind == MK_EMISSIVE;
        g_cloudFlags[i] = g_fallback.kind == MK_CLOUD;
    }
    for (const MaterialDef& d : g_mats) {
        g_solidFlags[d.id] = d.solid;
        g_liquidFlags[d.id] = d.liquid;
        g_plantFlags[d.id] = d.plant;
        g_dielectricFlags[d.id] = d.kind == MK_DIELECTRIC;
        g_emissiveFlags[d.id] = d.kind == MK_EMISSIVE;
        g_cloudFlags[d.id] = d.kind == MK_CLOUD;
    }
    // empty is never a solid/optical material
    g_solidFlags[MAT_EMPTY] = 0;
    g_liquidFlags[MAT_EMPTY] = 0;
    g_plantFlags[MAT_EMPTY] = 0;
    g_dielectricFlags[MAT_EMPTY] = 0;
    g_emissiveFlags[MAT_EMPTY] = 0;
    g_cloudFlags[MAT_EMPTY] = 0;
}

MaterialDef base(const char* name, int id, int kind, float r, float g, float b) {
    MaterialDef d;
    d.id = (uint8_t)id;
    d.kind = (uint8_t)kind;
    snprintf(d.name, sizeof(d.name), "%s", name);
    d.color[0] = d.icon[0] = r;
    d.color[1] = d.icon[1] = g;
    d.color[2] = d.icon[2] = b;
    d.tint[0] = d.tint[1] = d.tint[2] = 1.f;
    return d;
}

void addDefault(std::vector<MaterialDef>& v, MaterialDef d) {
    v.push_back(d);
}

// The defaults reproduce the pre-table hard-coded behaviour exactly (the
// albedo/icon colours, the IORs, the acrylic frost jitter, the light
// emission) and add the ten natural solids of the TerraForged-style terrain.
void buildDefaults(std::vector<MaterialDef>& v) {
    v.clear();
    addDefault(v, base("Quartz",  MAT_QUARTZ,  MK_DIFFUSE, 0.92f, 0.91f, 0.88f));
    {
        MaterialDef m = base("Mirror", MAT_MIRROR, MK_METAL, 0.90f, 0.90f, 0.90f);
        m.icon[0] = 0.78f; m.icon[1] = 0.82f; m.icon[2] = 0.88f;
        // the reflection stays untinted; only the icon/denoiser colour is grey
        addDefault(v, m);
    }
    {
        MaterialDef m = base("Gold", MAT_GOLD, MK_METAL, 1.00f, 0.72f, 0.30f);
        m.tint[0] = 1.00f; m.tint[1] = 0.72f; m.tint[2] = 0.30f;
        m.icon[0] = 0.95f; m.icon[1] = 0.72f; m.icon[2] = 0.25f;
        addDefault(v, m);
    }
    {
        MaterialDef m = base("Glass", MAT_GLASS, MK_DIELECTRIC, 0.95f, 0.95f, 0.95f);
        m.ior = 1.52f;
        m.icon[0] = 0.70f; m.icon[1] = 0.85f; m.icon[2] = 0.92f;
        addDefault(v, m);
    }
    {
        MaterialDef m = base("Acrylic", MAT_ACRYLIC, MK_DIELECTRIC, 1.00f, 0.80f, 0.55f);
        m.ior = 1.49f;
        m.frost = 0.06f;
        m.tint[0] = 1.00f; m.tint[1] = 0.80f; m.tint[2] = 0.55f;
        m.icon[0] = 0.95f; m.icon[1] = 0.55f; m.icon[2] = 0.20f;
        addDefault(v, m);
    }
    {
        MaterialDef m = base("Light", MAT_LIGHT, MK_EMISSIVE, 1.00f, 0.92f, 0.78f);
        m.emission = 9.f;
        m.icon[0] = 1.00f; m.icon[1] = 0.90f; m.icon[2] = 0.55f;
        addDefault(v, m);
    }
    addDefault(v, base("Stone", MAT_STONE, MK_DIFFUSE, 0.50f, 0.50f, 0.52f));
    addDefault(v, base("Dirt",   MAT_DIRT,  MK_DIFFUSE, 0.52f, 0.35f, 0.20f));
    {
        MaterialDef m = base("Plant", MAT_PLANT, MK_DIFFUSE, 0.20f, 0.58f, 0.16f);
        m.plant = 1;
        addDefault(v, m);
    }
    addDefault(v, base("Grass", MAT_GRASS, MK_DIFFUSE, 0.30f, 0.55f, 0.22f));
    v.back().natural = 1;
    addDefault(v, base("Sand", MAT_SAND, MK_DIFFUSE, 0.76f, 0.70f, 0.50f));
    v.back().natural = 1;
    addDefault(v, base("Snow", MAT_SNOW, MK_DIFFUSE, 0.92f, 0.94f, 0.97f));
    v.back().natural = 1;
    {
        // water: a real dielectric medium with the wave-field IOR; the icon
        // stays the saturated blue so the UI reads it at a glance
        MaterialDef m = base("Water", MAT_WATER, MK_DIELECTRIC, 0.80f, 0.90f, 1.00f);
        m.ior = WATER_IOR;
        m.icon[0] = 0.25f; m.icon[1] = 0.50f; m.icon[2] = 0.75f;
        m.solid = 0;
        m.liquid = 1;
        m.natural = 1;
        addDefault(v, m);
    }

    {
        // Cloud: a pass-through volumetric block. It has no collision and no
        // opaque surface: the ray tracer integrates it as a participating
        // medium wherever cloud blocks exist.
        MaterialDef m = base("Cloud", MAT_CLOUD, MK_CLOUD, 0.92f, 0.95f, 1.00f);
        m.solid = 0;
        m.icon[0] = 0.90f; m.icon[1] = 0.95f; m.icon[2] = 1.00f;
        m.friction = 0.0f; m.drag = 0.0f; m.restitution = 0.0f;
        m.density = 0.001f;
        addDefault(v, m);
    }

    // ---- tree series (solid colours), ids 230..238: one trunk material and
    // one foliage material per species, so every biome's trees read distinctly
    addDefault(v, base("Wood",          MAT_TREE_BASE + 0, MK_DIFFUSE, 0.42f, 0.30f, 0.18f));
    v.back().natural = 1;
    addDefault(v, base("Leaves",        MAT_TREE_BASE + 1, MK_DIFFUSE, 0.25f, 0.48f, 0.16f));
    v.back().natural = 1;
    addDefault(v, base("SpruceLeaves",  MAT_TREE_BASE + 2, MK_DIFFUSE, 0.14f, 0.30f, 0.18f));
    v.back().natural = 1;
    addDefault(v, base("BirchWood",     MAT_TREE_BASE + 3, MK_DIFFUSE, 0.74f, 0.72f, 0.66f));
    v.back().natural = 1;
    addDefault(v, base("BirchLeaves",   MAT_TREE_BASE + 4, MK_DIFFUSE, 0.45f, 0.58f, 0.20f));
    v.back().natural = 1;
    addDefault(v, base("JungleLeaves",  MAT_TREE_BASE + 5, MK_DIFFUSE, 0.16f, 0.52f, 0.12f));
    v.back().natural = 1;
    addDefault(v, base("AcaciaLeaves",  MAT_TREE_BASE + 6, MK_DIFFUSE, 0.38f, 0.44f, 0.14f));
    v.back().natural = 1;
    addDefault(v, base("PalmLeaves",    MAT_TREE_BASE + 7, MK_DIFFUSE, 0.22f, 0.55f, 0.18f));
    v.back().natural = 1;
    addDefault(v, base("Cactus",        MAT_TREE_BASE + 8, MK_DIFFUSE, 0.30f, 0.48f, 0.28f));
    v.back().natural = 1;

    // ---- natural series (solid colours), ids 246..255
    addDefault(v, base("Gravel",     MAT_NAT_BASE + 0, MK_DIFFUSE, 0.54f, 0.52f, 0.50f));
    v.back().natural = 1;
    addDefault(v, base("Clay",       MAT_NAT_BASE + 1, MK_DIFFUSE, 0.63f, 0.45f, 0.36f));
    v.back().natural = 1;
    addDefault(v, base("Mud",        MAT_NAT_BASE + 2, MK_DIFFUSE, 0.31f, 0.23f, 0.16f));
    v.back().natural = 1;
    addDefault(v, base("Sandstone",  MAT_NAT_BASE + 3, MK_DIFFUSE, 0.78f, 0.66f, 0.44f));
    v.back().natural = 1;
    addDefault(v, base("Limestone",  MAT_NAT_BASE + 4, MK_DIFFUSE, 0.79f, 0.77f, 0.69f));
    v.back().natural = 1;
    addDefault(v, base("Granite",    MAT_NAT_BASE + 5, MK_DIFFUSE, 0.60f, 0.57f, 0.56f));
    v.back().natural = 1;
    addDefault(v, base("Basalt",     MAT_NAT_BASE + 6, MK_DIFFUSE, 0.29f, 0.29f, 0.31f));
    v.back().natural = 1;
    addDefault(v, base("Moss",       MAT_NAT_BASE + 7, MK_DIFFUSE, 0.18f, 0.40f, 0.15f));
    v.back().natural = 1;
    {
        // frozen water: a solid dielectric -- refracts like glass, collides
        // like stone. The faint frost keeps refraction only slightly blurred.
        MaterialDef m = base("Ice", MAT_NAT_BASE + 8, MK_DIELECTRIC, 0.75f, 0.88f, 0.98f);
        m.ior = 1.31f;
        m.frost = 0.03f;
        m.tint[0] = 0.85f; m.tint[1] = 0.95f; m.tint[2] = 1.00f;
        m.natural = 1;
        addDefault(v, m);
    }
    addDefault(v, base("Permafrost", MAT_NAT_BASE + 9, MK_DIFFUSE, 0.51f, 0.55f, 0.58f));
    v.back().natural = 1;

    // Built-in physical defaults: these reproduce the old hard-coded
    // matFriction()/matDrag()/materialPhysics() switch values. They are
    // ordinary MaterialDef fields now, so materials.cfg can override every
    // one of them per material (including user-defined ones).
    auto tune = [&](int id, float friction, float drag) {
        for (MaterialDef& m : v) {
            if (m.id != (uint8_t)id) continue;
            m.friction = friction;
            m.drag = drag;
            return;
        }
    };
    tune(MAT_QUARTZ,  0.40f, 0.05f);
    tune(MAT_MIRROR,  0.25f, 0.05f);
    tune(MAT_GOLD,    0.30f, 0.05f);
    tune(MAT_GLASS,   0.22f, 0.05f);
    tune(MAT_ACRYLIC, 0.35f, 0.05f);
    tune(MAT_LIGHT,   0.40f, 0.05f);
    tune(MAT_STONE,   0.65f, 0.03f);
    tune(MAT_DIRT,    0.75f, 0.03f);
    tune(MAT_PLANT,   0.82f, 0.60f);
    tune(MAT_GRASS,   0.80f, 0.03f);
    tune(MAT_SAND,    0.85f, 0.03f);
    tune(MAT_SNOW,    0.45f, 0.30f);
    tune(MAT_WATER,   0.50f, 0.08f);
    tune(MAT_WOOD,          0.55f, 0.06f);
    tune(MAT_LEAVES,        0.82f, 0.60f);
    tune(MAT_SPRUCE_LEAVES, 0.82f, 0.60f);
    tune(MAT_BIRCH_WOOD,    0.55f, 0.06f);
    tune(MAT_BIRCH_LEAVES,  0.82f, 0.60f);
    tune(MAT_JUNGLE_LEAVES, 0.82f, 0.60f);
    tune(MAT_ACACIA_LEAVES, 0.82f, 0.60f);
    tune(MAT_PALM_LEAVES,   0.82f, 0.60f);
    tune(MAT_CACTUS,        0.70f, 0.06f);
    tune(MAT_NAT_BASE + 0,  0.85f, 0.08f); // Gravel
    tune(MAT_NAT_BASE + 1,  0.70f, 0.08f); // Clay
    tune(MAT_NAT_BASE + 2,  0.95f, 0.08f); // Mud
    tune(MAT_NAT_BASE + 3,  0.70f, 0.08f); // Sandstone
    tune(MAT_NAT_BASE + 4,  0.65f, 0.08f); // Limestone
    tune(MAT_NAT_BASE + 5,  0.60f, 0.08f); // Granite
    tune(MAT_NAT_BASE + 6,  0.60f, 0.08f); // Basalt
    tune(MAT_NAT_BASE + 7,  0.90f, 0.15f); // Moss
    tune(MAT_NAT_BASE + 8,  0.04f, 0.02f); // Ice
    tune(MAT_NAT_BASE + 9,  0.60f, 0.08f); // Permafrost
    for (MaterialDef& m : v) {
        // The old materialPhysics() derived bounce and density from the
        // liquid/plant flags; keep those defaults unless the config sets
        // restitution / density explicitly.
        m.restitution = m.liquid ? 0.f : (m.plant ? 0.04f : 0.12f);
        m.density = m.liquid ? 1.f : 2.f;
    }

    g_fallback = base("?", MAT_QUARTZ, MK_DIFFUSE, 0.92f, 0.91f, 0.88f);
    g_fallback.friction = 0.50f;
    g_fallback.drag = 0.08f;
    g_fallback.restitution = 0.12f;
    g_fallback.density = 2.0f;
}

// Every accessor goes through here: the built-in defaults (including the
// quartz fallback) must exist even in binaries that never load the config,
// or water would stop being liquid and unknown ids would render black.
void ensureBuilt() {
    static bool done = false;
    if (!done) {
        buildDefaults(g_mats);
        rebuildFlagTable();
        done = true;
    }
}

const MaterialDef* lookup(uint8_t id) {
    ensureBuilt();
    for (const MaterialDef& d : g_mats)
        if (d.id == id) return &d;
    return nullptr;
}

bool parseVec3(const char* s, float out[3]) {
    return sscanf(s, "%f %f %f", &out[0], &out[1], &out[2]) == 3;
}

} // namespace

// ------------------------------------------------------------------ access
int materialCount() { ensureBuilt(); return (int)g_mats.size(); }

const MaterialDef* materialAt(int i) {
    return (i >= 0 && i < (int)g_mats.size()) ? &g_mats[i] : nullptr;
}

const MaterialDef* matDef(uint8_t id) { return lookup(id); }

const MaterialDef& matById(uint8_t id) {
    const MaterialDef* d = lookup(id);
    return d ? *d : g_fallback;
}

uint8_t matIdByName(const char* name) {
    if (!name) return 0;
    ensureBuilt();
    for (const MaterialDef& d : g_mats)
        if (!strcmp(d.name, name)) return d.id;
    return 0;
}

const char* matDefName(uint8_t id) { return matById(id).name; }

bool matIsSolid(uint8_t id)      { ensureBuilt(); return g_solidFlags[id] != 0; }
bool matIsLiquid(uint8_t id)     { ensureBuilt(); return g_liquidFlags[id] != 0; }
bool matIsPlant(uint8_t id)      { ensureBuilt(); return g_plantFlags[id] != 0; }
bool matIsNatural(uint8_t id)    { ensureBuilt(); return matById(id).natural; }
bool matIsMetal(uint8_t id)      { ensureBuilt(); return matById(id).kind == MK_METAL; }
bool matIsDielectric(uint8_t id) { ensureBuilt(); return g_dielectricFlags[id] != 0; }
bool matIsEmissive(uint8_t id)   { ensureBuilt(); return g_emissiveFlags[id] != 0; }
bool matIsCloud(uint8_t id)      { ensureBuilt(); return g_cloudFlags[id] != 0; }

// ---- physics ----------------------------------------------------------------
// Friction 0..1 (0 = ice slick, 1 = full grip) and linear air drag per
// second. The values hand-tune to how the materials read: polished metal
// and glass slide, mud grips, foliage drags in the air.
float matFriction(uint8_t id) {
    ensureBuilt();
    float f = matById(id).friction;
    return f < 0.f ? 0.f : f;
}
float matDrag(uint8_t id) {
    ensureBuilt();
    float d = matById(id).drag;
    return d < 0.f ? 0.f : d;
}
float matRestitution(uint8_t id) {
    ensureBuilt();
    float r = matById(id).restitution;
    return r < 0.f ? 0.f : r;
}
float matDensity(uint8_t id) {
    ensureBuilt();
    float d = matById(id).density;
    return d > 0.001f ? d : 0.001f;
}

void matIconColor(uint8_t id, float& r, float& g, float& b) {
    const MaterialDef& d = matById(id);
    r = d.icon[0]; g = d.icon[1]; b = d.icon[2];
}

// ------------------------------------------------------------------ parser
namespace {

// key=value pairs inside [Name] sections; '#' starts a comment. Values keep
// their spaces (colours are three floats on one line).
struct Section {
    std::string name;
    std::vector<std::pair<std::string, std::string>> kv;
};

bool idReserved(int id) {
    if (id <= 0 || id == MAT_SUBDIV) return true;
    if (id >= MAT_TEX_BASE && id <= MAT_TEX_MAX) return true; // texture range
    return false;
}

void applySection(const Section& s) {
    int id = 0;
    for (const auto& p : s.kv)
        if (p.first == "id") id = atoi(p.second.c_str());
    if (idReserved(id)) {
        fprintf(stderr, "materials: [%s] rejected: id %d is reserved "
                        "(built-ins 1..14, SUBDIV 10, textures 16..%d)\n",
                s.name.c_str(), id, MAT_TEX_MAX);
        return;
    }
    // A section whose id already exists overrides that MaterialDef in
    // place. Start from the existing definition so keys omitted from the
    // section keep their built-in defaults (important for existing
    // materials.cfg files written before the physics keys existed).
    const MaterialDef* existing = nullptr;
    for (const MaterialDef& e : g_mats)
        if (e.id == (uint8_t)id) { existing = &e; break; }
    MaterialDef d = existing ? *existing
                             : base(s.name.c_str(), id, MK_DIFFUSE,
                                    0.9f, 0.9f, 0.9f);
    snprintf(d.name, sizeof(d.name), "%s", s.name.c_str());
    bool hasTint = false, hasRestitution = false, hasDensity = false;
    for (const auto& p : s.kv) {
        const std::string& k = p.first;
        const char* v = p.second.c_str();
        if (k == "id") {
        } else if (k == "kind") {
            if (!strcmp(v, "diffuse"))         d.kind = MK_DIFFUSE;
            else if (!strcmp(v, "metal"))      d.kind = MK_METAL;
            else if (!strcmp(v, "dielectric")) d.kind = MK_DIELECTRIC;
            else if (!strcmp(v, "emissive"))   d.kind = MK_EMISSIVE;
            else if (!strcmp(v, "cloud"))      d.kind = MK_CLOUD;
            else fprintf(stderr, "materials: [%s] unknown kind '%s'\n",
                         s.name.c_str(), v);
        } else if (k == "color") {
            parseVec3(v, d.color);
        } else if (k == "icon_color") {
            parseVec3(v, d.icon);
        } else if (k == "tint") {
            parseVec3(v, d.tint);
            hasTint = true;
        } else if (k == "ior") {
            d.ior = (float)atof(v);
        } else if (k == "frost") {
            d.frost = (float)atof(v);
        } else if (k == "emission") {
            d.emission = (float)atof(v);
        } else if (k == "solid") {
            d.solid = atoi(v) != 0;
        } else if (k == "liquid") {
            d.liquid = atoi(v) != 0;
        } else if (k == "plant") {
            d.plant = atoi(v) != 0;
        } else if (k == "natural") {
            d.natural = atoi(v) != 0;
        } else if (k == "friction") {
            d.friction = (float)atof(v);
        } else if (k == "drag") {
            d.drag = (float)atof(v);
        } else if (k == "restitution") {
            d.restitution = (float)atof(v);
            hasRestitution = true;
        } else if (k == "density") {
            d.density = (float)atof(v);
            hasDensity = true;
        } else {
            fprintf(stderr, "materials: [%s] unknown key '%s'\n",
                    s.name.c_str(), k.c_str());
        }
    }
    if (!hasTint) {
        bool kindChanged = !existing || existing->kind != d.kind;
        if (kindChanged) {
            if (d.kind == MK_METAL || d.kind == MK_EMISSIVE) {
                d.tint[0] = d.color[0];
                d.tint[1] = d.color[1];
                d.tint[2] = d.color[2];
            } else {
                d.tint[0] = d.tint[1] = d.tint[2] = 1.f;
            }
        }
    }
    if (!hasRestitution)
        d.restitution = d.liquid ? 0.f : (d.plant ? 0.04f : 0.12f);
    if (!hasDensity)
        d.density = d.liquid ? 1.f : 2.f;
    for (MaterialDef& e : g_mats) {
        if (e.id != d.id) continue;
        e = d; // override in place, keeps the table id-ordered
        return;
    }
    g_mats.push_back(d);
}

void writeDefaultFile(const char* path) {
    FILE* f = fopen(path, "w");
    if (!f) return;
    fprintf(f,
"# V2RT materials.cfg - the extensible voxel material table.\n"
"#\n"
"# One [Section] per material. The section name is the display name; `id`\n"
"# picks the stored voxel id and is part of the SAVE FORMAT:\n"
"#   1..14    built-ins (never move - existing saves reference them)\n"
"#   10       SUBDIV marker, not a material\n"
"#   16..228  reserved for texture materials (textures/*.ppm)\n"
"#   229      built-in Cloud block (pass-through volumetric cloud)\n"
"#   230..239 the tree series (trunks + per-species foliage)\n"
"#   246..255 the natural series shipped with the game\n"
"# Any other free id works for user materials.\n"
"#\n"
"# Optical keys:\n"
"#   kind       diffuse | metal | dielectric | emissive | cloud\n"
"#   color      R G B   surface albedo in 0..1\n"
"#   icon_color R G B   flat colour for the UI icon + break debris\n"
"#                      (defaults to color)\n"
"#   tint       R G B   metal: per-bounce reflection tint;\n"
"#                      dielectric: per-crossing transmission tint\n"
"#                      (defaults to color for metals, white for dielectrics)\n"
"#   ior        dielectric index of refraction (glass 1.52, water 1.333)\n"
"#   frost      dielectric refraction jitter, 0 = perfectly clear\n"
"#   emission   emissive radiance scale (kind = emissive)\n"
"# Physical keys:\n"
"#   solid 1    has collision (0 = passable)\n"
"#   liquid 1   fluid-sim / swimming medium\n"
"#   plant 1    foliage (may be simplified by LOD)\n"
"#   natural 1  natural series: terrain surface, block-only catalog item\n"
"#   friction   0..1 grip (0 = slick, 1 = full grip)\n"
"#   drag       linear air drag per second\n"
"#   restitution normal bounce (0..1)\n"
"#   density    relative mass per unit volume\n"
"#\n"
"# Delete this file to restore the built-in defaults.\n\n");

    for (const MaterialDef& d : g_mats) {
        fprintf(f, "[%s]\nid = %d\nkind = %s\ncolor = %.3f %.3f %.3f\n",
                d.name, d.id,
                d.kind == MK_METAL ? "metal" :
                d.kind == MK_DIELECTRIC ? "dielectric" :
                d.kind == MK_EMISSIVE ? "emissive" :
                d.kind == MK_CLOUD ? "cloud" : "diffuse",
                d.color[0], d.color[1], d.color[2]);
        if (d.icon[0] != d.color[0] || d.icon[1] != d.color[1] ||
            d.icon[2] != d.color[2])
            fprintf(f, "icon_color = %.3f %.3f %.3f\n",
                    d.icon[0], d.icon[1], d.icon[2]);
        if (d.kind == MK_METAL &&
            (d.tint[0] != d.color[0] || d.tint[1] != d.color[1] ||
             d.tint[2] != d.color[2]))
            fprintf(f, "tint = %.3f %.3f %.3f\n",
                    d.tint[0], d.tint[1], d.tint[2]);
        else if (d.kind == MK_DIELECTRIC &&
                 (d.tint[0] != 1.f || d.tint[1] != 1.f || d.tint[2] != 1.f))
            fprintf(f, "tint = %.3f %.3f %.3f\n",
                    d.tint[0], d.tint[1], d.tint[2]);
        if (d.kind == MK_DIELECTRIC) fprintf(f, "ior = %.3f\n", d.ior);
        if (d.frost != 0.f)          fprintf(f, "frost = %.3f\n", d.frost);
        if (d.emission != 0.f)       fprintf(f, "emission = %.3f\n", d.emission);
        if (!d.solid)                fprintf(f, "solid = 0\n");
        if (d.liquid)                fprintf(f, "liquid = 1\n");
        if (d.plant)                 fprintf(f, "plant = 1\n");
        if (d.natural)               fprintf(f, "natural = 1\n");
        fprintf(f, "friction = %.3f\ndrag = %.3f\nrestitution = %.3f\n"
                   "density = %.3f\n",
                d.friction, d.drag, d.restitution, d.density);
        fprintf(f, "\n");
    }
    fclose(f);
}

} // namespace

void materials_load() {
    ensureBuilt();   // marks the default table initialised; later accessors
                     // must not rebuild it over the parsed config sections

    FILE* f = fopen("materials.cfg", "r");
    if (!f) {
        rebuildFlagTable();
        writeDefaultFile("materials.cfg");
        return;
    }

    std::vector<Section> sections;
    Section cur;
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        char* s = line;
        while (*s == ' ' || *s == '\t') ++s;
        if (*s == '#' || *s == '\n' || *s == '\r' || !*s) continue;
        if (*s == '[') {
            char name[64] = {};
            if (sscanf(s + 1, "%63[^]]", name) == 1) {
                if (!cur.name.empty()) sections.push_back(cur);
                cur = Section{};
                cur.name = name;
            }
            continue;
        }
        char* eq = strchr(s, '=');
        if (!eq || cur.name.empty()) continue;
        *eq = 0;
        char* k = s;
        char* v = eq + 1;
        auto trim = [](char* a) {
            while (*a == ' ' || *a == '\t') ++a;
            char* e = a + strlen(a);
            while (e > a && (e[-1] == ' ' || e[-1] == '\t' ||
                             e[-1] == '\n' || e[-1] == '\r')) --e;
            *e = 0;
            return a;
        };
        std::string key = trim(k);
        std::string val = trim(v);
        if (!key.empty()) cur.kv.push_back({key, val});
    }
    if (!cur.name.empty()) sections.push_back(cur);
    fclose(f);

    for (const Section& s : sections) applySection(s);
    rebuildFlagTable();
}

#ifndef __CUDACC__
void materials_gpu_table(std::vector<MaterialGPU>& out) {
    ensureBuilt();
    out.assign(256, MaterialGPU{});
    bool defined[256] = {};
    for (const MaterialDef& d : g_mats) {
        MaterialGPU& m = out[d.id];
        defined[d.id] = true;
        m.albedo   = make_float4(d.color[0], d.color[1], d.color[2], 1.f);
        m.emission = make_float4(d.color[0], d.color[1], d.color[2], d.emission);
        unsigned flags = (d.solid ? MF_SOLID : 0) | (d.liquid ? MF_LIQUID : 0) |
                         (d.plant ? MF_PLANT : 0) | (d.natural ? MF_NATURAL : 0);
        m.optical  = make_float4(d.ior, d.frost, (float)d.kind, (float)flags);
        m.tint     = make_float4(d.tint[0], d.tint[1], d.tint[2], 0.f);
    }
    // undefined ids fall back to quartz so unknown save bytes still render
    const MaterialDef& fb = g_fallback;
    for (int i = 0; i < 256; ++i) {
        if (defined[i]) continue;
        MaterialGPU& m = out[i];
        m.albedo   = make_float4(fb.color[0], fb.color[1], fb.color[2], 1.f);
        m.emission = make_float4(fb.color[0], fb.color[1], fb.color[2], 0.f);
        m.optical  = make_float4(0.f, 0.f, (float)MK_DIFFUSE, (float)MF_SOLID);
        m.tint     = make_float4(1.f, 1.f, 1.f, 0.f);
    }
}
#endif

#pragma once
// Revelation Shaders (temp/shaders) atmospheric / volumetric entities.
//
// These are persistent, placeable volumes that mirror the effects ported from
// the Revelation shader pack:
//
//   cloud       - local cumulus / cirrus / storm cloud volume
//   fog         - local volumetric fog / haze volume
//   light       - local volumetric light shaft (god ray / cone)
//   atmosphere  - local physical scattering / haze bubble
//
// The world stores absolute double coordinates (like SphereD); the renderer
// receives a window-local float mirror (VolEntityGPU) through WorldGPU.

#include "core_types.h"

enum VolEntityKind : uint8_t {
    VOLK_CLOUD = 1,
    VOLK_FOG = 2,
    VOLK_LIGHT = 3,
    VOLK_ATMOSPHERE = 4,
    VOLK_COUNT
};

enum VolCloudType : uint8_t {
    VC_CUMULUS = 0,
    VC_CIRRUS = 1,
    VC_STORM = 2,
    VC_COUNT
};

struct VolEntityD {
    double x = 0.0, y = 0.0, z = 0.0; // absolute block coordinates
    float radius = 32.f;
    float height = 32.f;
    float density = 1.f;
    float coverage = 0.5f;
    float intensity = 1.f;
    float colorR = 1.f, colorG = 1.f, colorB = 1.f;
    float dirX = 0.f, dirY = 1.f, dirZ = 0.f;
    float noiseScale = 1.f;
    float anisotropy = 0.6f;
    uint8_t kind = VOLK_CLOUD;
    uint8_t subtype = VC_CUMULUS;
    uint8_t seed = 0;
    uint8_t flags = 0;
    uint32_t id = 0;
};

// 20 floats = 80 bytes. Keep this POD layout mirrored by render_device.cuh.
struct VolEntityGPU {
    float x, y, z;
    float radius, height;
    float density, coverage, intensity;
    float colorR, colorG, colorB;
    float dirX, dirY, dirZ;
    float noiseScale, anisotropy;
    float kind, subtype, seed, id;
};

static constexpr int MAX_VOL_ENTITIES = 512;

// Human-readable names / parsers shared by the game console and save code.
const char* volEntityKindName(int kind);
int         volEntityKindFromName(const char* name); // -1 when unknown
const char* volCloudTypeName(int type);
int         volCloudTypeFromName(const char* name);  // -1 when unknown

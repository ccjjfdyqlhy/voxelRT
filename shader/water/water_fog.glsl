// rt_shaders - Water absorption — reference for the CUDA model in src/water.h
// License: MIT
//
// Beer-Lambert over the distance the ray actually spends under water. Water
// absorbs red far faster than blue, which is why depth tints toward cyan.
// Reference for waterTransmittance()/waterInScatter() in src/water.h.

#ifndef RT_WATER_FOG_GLSL
#define RT_WATER_FOG_GLSL

#include "../core/math.glsl"

// Extinction per world unit, per channel.
const vec3 WATER_EXTINCTION = vec3(0.38, 0.085, 0.045);
// Single-scattering albedo and the colour light takes when it turns around.
const float WATER_SCATTER = 0.16;
const vec3  WATER_SCATTER_COLOR = vec3(0.35, 0.72, 0.95);

// Fraction of light that survives a submerged path of length d.
vec3 WaterTransmittance(float d) {
    return exp(-WATER_EXTINCTION * d);
}

// Light that is absorbed out of the beam but scattered back toward the eye.
// This is what keeps shallow water from going black and gives it its colour.
vec3 WaterInScatter(float d) {
    return (vec3(1.0) - WaterTransmittance(d)) * WATER_SCATTER * WATER_SCATTER_COLOR;
}

#endif // RT_WATER_FOG_GLSL

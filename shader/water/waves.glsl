// rt_shaders - Water surface — reference for the CUDA model in src/water.h
// License: MIT
//
// The engine's water is NOT drawn from this file: the path tracer evaluates the
// same four waves on the GPU (src/water.h). This file mirrors that model so the
// GLSL side and the CUDA side stay recognisably the same surface.

#ifndef RT_WATER_WAVE_GLSL
#define RT_WATER_WAVE_GLSL

#include "../core/math.glsl"
#include "../core/noise.glsl"

// Four directional waves: wavenumber (kx, kz), angular frequency, amplitude.
// The wavelengths are 16.05, 11.11, 6.52 and 3.09 units; the total slope is
// about 4 degrees, which is what a calm sea does.
#define WATER_WAVE_COUNT 4

// h(x,z) = sum A_i sin(k_i . p - w_i t)
// The gradient is analytic, so the surface normal costs no extra sines.
float GetWaterHeight(vec3 worldPos, float time) {
    vec2 p = worldPos.xz;
    float h = 0.0;
    h += 0.0540 * sin( 0.3696 * p.x + 0.1294 * p.y - 0.85 * time);
    h += 0.0330 * sin( 0.3998 * p.x - 0.3998 * p.y - 1.20 * time);
    h += 0.0165 * sin(-0.2900 * p.x + 0.9183 * p.y - 1.75 * time);
    h += 0.0075 * sin( 1.8241 * p.x + 0.8916 * p.y - 2.60 * time);
    return h;
}

vec2 GetWaterGradient(vec3 worldPos, float time) {
    vec2 p = worldPos.xz;
    vec2 g = vec2(0.0);
    g += 0.0540 * 0.85 * vec2( 0.3696,  0.1294) * cos( 0.3696 * p.x + 0.1294 * p.y - 0.85 * time);
    g += 0.0330 * 1.20 * vec2( 0.3998, -0.3998) * cos( 0.3998 * p.x - 0.3998 * p.y - 1.20 * time);
    g += 0.0165 * 1.75 * vec2(-0.2900,  0.9183) * cos(-0.2900 * p.x + 0.9183 * p.y - 1.75 * time);
    g += 0.0075 * 2.60 * vec2( 1.8241,  0.8916) * cos( 1.8241 * p.x + 0.8916 * p.y - 2.60 * time);
    return g;
}

// Wavelengths, used to fade a wave out once it is shorter than a pixel.
float GetWaterWavelength(int i) {
    if (i == 0) return 16.05;
    if (i == 1) return 11.11;
    if (i == 2) return 6.52;
    return 3.09;
}

// The surface normal is the gradient of the height field, tilted.
vec3 GetWaterNormal(vec3 worldPos, float time, float pixelFootprint) {
    vec2 g = GetWaterGradient(worldPos, time);
    return normalize(vec3(-g.x, 1.0, -g.y));
}

#endif // RT_WATER_WAVE_GLSL

#pragma once
// Shared water model.
//
// ONE wave field drives BOTH the CUDA path tracer and the CPU physics, so the
// player always floats on the surface that is actually drawn. If the two ever
// disagreed you would sink into (or hover over) a visible wave.
//
// ---- floating origin
// The world is infinite and rendering is window-relative: the GPU only ever sees
// coordinates within MAX_WIN_W (1024) units of the window corner, while the
// window corner itself is a float that loses phase precision far from the
// origin. Evaluating sin(k * absoluteX) on the GPU therefore breaks down once
// |originX| grows past ~2^20 blocks. So the GPU never sees an absolute
// coordinate: the host reduces each wave's origin phase in double precision
// (makeWaterParams) and the device adds a window-local coordinate to it. A
// reduced phase plus a small local coordinate is exact to float precision, so
// the surface is stable across window re-centers.
//
// The CPU side has the full double absolute coordinate and evaluates the same
// table directly (waterSampleAbs), so host and device agree to float epsilon.

#include "renderer.h"

// First empty block Y above the water surface: the block at SEA_LEVEL-1 is the
// topmost water block, so the flat water plane sits at y = WATER_SEA_LEVEL.
// Shared with the terrain generator (terrain.cpp) so the two can never drift.
static constexpr int WATER_SEA_LEVEL = 3;

// Largest possible total displacement (sum of the amplitudes below). The
// displaced surface is meant to stay inside the top water block, which spans
// [SEA_LEVEL-1, SEA_LEVEL]; this also bounds the collision probe.
static constexpr float WATER_MAX_AMPLITUDE = 0.42f;

// One directional wave: wavenumber vector, angular frequency and amplitude.
// |k| gives the wavelength 2*pi/|k|; omega sets how fast it travels along k.
struct WaterWave {
    float kx, kz, omega, amp;
    float lambda;   // 2*pi/|k|: the wavelength, kept here so the filter
                    // needs no division or square root per wave
};

// The wave table as a constexpr FUNCTION rather than an array: nvcc cannot
// index a namespace-scope constexpr array with a runtime loop counter in
// device code, but a constexpr accessor folds at compile time everywhere.
//
// long slow swell (lambda ~16), diagonal swell (~11), chop (~6.5) and ripple
// (~3.1). Amplitudes fall with wavelength so the total surface slope stays
// gentle -- about 4 degrees when everything aligns, which is what a calm sea
// does. Steeper waves spread the sun's reflection over the whole surface and
// turn it into a field of single bright pixels instead of the coherent glitter
// path a real sun makes on water. The short waves
// supply the high-frequency detail the normal needs.
HD constexpr WaterWave waterWave(int i) {
    return i == 0 ? WaterWave{ 0.3696f,  0.1294f, 0.85f, 0.0540f, 16.05f }
         : i == 1 ? WaterWave{ 0.3998f, -0.3998f, 1.20f, 0.0330f, 11.11f }
         : i == 2 ? WaterWave{-0.2900f,  0.9183f, 1.75f, 0.0165f,  6.52f }
                  : WaterWave{ 1.8241f,  0.8916f, 2.60f, 0.0075f,  3.09f };
}

// Build the GPU-side parameters from double absolute window coordinates.
// Host-only: the phase reduction needs double precision.
inline WaterParams makeWaterParams(double time, double originX, double originZ) {
    const double TWO_PI = 6.283185307179586476925286766559;
    WaterParams w{};
    w.t = (float)time;
    for (int i = 0; i < WATER_NWAVES; ++i) {
        const WaterWave wv = waterWave(i);
        double a = (double)wv.kx * originX;
        double b = (double)wv.kz * originZ;
        // fmod via truncation (both operands are far below 2^63 in practice)
        a -= TWO_PI * (double)(long long)(a / TWO_PI);
        b -= TWO_PI * (double)(long long)(b / TWO_PI);
        w.px[i] = (float)a;
        w.pz[i] = (float)b;
    }
    return w;
}

// Evaluate the wave field at window-LOCAL (x, z). One pass yields the height
// and its analytic gradient, so the surface normal costs no extra sine calls:
//   h(x,z) = sum_i A_i sin(k_i . p - w_i t)
//   dh/dx  = sum_i A_i kx_i cos(k_i . p - w_i t)
// A wave shorter than the pixel footprint cannot be resolved: it aliases
// into a field of sparkles at the horizon. The wave is faded out once its
// wavelength drops below the footprint.
HD inline float waterWaveAttenuation(float lambda, float footprint) {
    if (footprint <= 0.f) return 1.f;
    const float half = lambda * 0.5f;
    if (footprint >= half) return 0.f;
    return clampf((half - footprint) / half, 0.f, 1.f);
}

// Evaluate the wave field at window-LOCAL (x, z). One pass yields the height
// and its analytic gradient, so the surface normal costs no extra sine calls:
//   h(x,z) = sum_i A_i sin(k_i . p - w_i t)
//   dh/dx  = sum_i A_i kx_i cos(k_i . p - w_i t)
// 'footprint' is the world size of one pixel at this spot (0 = no filtering).
HD inline void waterSampleLocal(const WaterParams& w, float x, float z,
                                float footprint, float& h, float& dhdx,
                                float& dhdz) {
    h = 0.f; dhdx = 0.f; dhdz = 0.f;
    for (int i = 0; i < WATER_NWAVES; ++i) {
        const WaterWave wv = waterWave(i);
        float ph = wv.kx * x + wv.kz * z + w.px[i] + w.pz[i] - wv.omega * w.t;
        float s = sinf(ph), c = cosf(ph);
        const float att = waterWaveAttenuation(wv.lambda, footprint);
        h    += wv.amp * s * att;
        dhdx += wv.amp * wv.kx * c * att;
        dhdz += wv.amp * wv.kz * c * att;
    }
}

// Same, without any filtering.
HD inline void waterSampleLocal(const WaterParams& w, float x, float z,
                                float& h, float& dhdx, float& dhdz) {
    waterSampleLocal(w, x, z, 0.f, h, dhdx, dhdz);
}

// The gradient of the wave field only.
//
// The renderer needs the SURFACE NORMAL and nothing else, and the normal is
// the gradient. Computing the height as well would cost a second sine per
// wave for a value nobody reads -- and the compiler cannot remove it on its
// own, because the height is part of the same function.
HD inline void waterGradientLocal(const WaterParams& w, float x, float z,
                                  float footprint, float& dhdx, float& dhdz) {
    dhdx = 0.f; dhdz = 0.f;
    for (int i = 0; i < WATER_NWAVES; ++i) {
        const WaterWave wv = waterWave(i);
        float ph = wv.kx * x + wv.kz * z + w.px[i] + w.pz[i] - wv.omega * w.t;
        float c = cosf(ph);
        const float att = waterWaveAttenuation(wv.lambda, footprint);
        dhdx += wv.amp * wv.kx * c * att;
        dhdz += wv.amp * wv.kz * c * att;
    }
}

// Same field from double absolute coordinates (host only).
inline void waterSampleAbs(double ax, double az, double t,
                           float& h, float& dhdx, float& dhdz) {
    h = 0.f; dhdx = 0.f; dhdz = 0.f;
    for (int i = 0; i < WATER_NWAVES; ++i) {
        const WaterWave wv = waterWave(i);
        double ph = (double)wv.kx * ax + (double)wv.kz * az - (double)wv.omega * t;
        double s = sin(ph), c = cos(ph);
        h    += (float)((double)wv.amp * s);
        dhdx += (float)((double)wv.amp * (double)wv.kx * c);
        dhdz += (float)((double)wv.amp * (double)wv.kz * c);
    }
}

// Fill CamParams::water. Prefer the double absolute origin (the surface then
// stays exact arbitrarily far from the world origin); the single-argument
// form falls back to the float origin and is meant only for the offline
// harnesses that never leave the origin region.
inline void setWaterParams(CamParams& c, double time, double originX, double originZ) {
    c.water = makeWaterParams(time, originX, originZ);
}
inline void setWaterParams(CamParams& c) {
    c.water = makeWaterParams(c.dayTime, (double)c.originX, (double)c.originZ);
}

// Surface normal of the height field at window-local (x, z).
HD inline float3 waterNormalLocal(const WaterParams& w, float x, float z) {
    float h, dx, dz;
    waterSampleLocal(w, x, z, h, dx, dz);
    return norm3(f3(-dx, 1.f, -dz));
}

// ------------------------------------------------------- optical constants
// Beer-Lambert extinction per world unit, per channel. Water absorbs red far
// faster than blue, so depth tints toward cyan; these are tuned for the
// engine's 1-unit blocks: after 8 units of water the red channel has lost ~95%
// of its energy while blue keeps ~70%.
static constexpr float WATER_EXT_R = 0.38f;
static constexpr float WATER_EXT_G = 0.085f;
static constexpr float WATER_EXT_B = 0.045f;

// Single-scattering albedo of the water body: light that is not absorbed gets
// scattered back toward the eye. This is what keeps shallow water from going
// black and gives the sea its milky turquoise shallows.
static constexpr float WATER_SCATTER = 0.16f;
static constexpr float3 WATER_SCATTER_COLOR = { 0.35f, 0.72f, 0.95f };

// Index of refraction (matches the dielectric table in render_device.cuh).
static constexpr float WATER_IOR = 1.333f;

// Beer-Lambert transmittance over an underwater path length d.
HD inline float3 waterTransmittance(float d) {
    return f3(expf(-WATER_EXT_R * d), expf(-WATER_EXT_G * d),
              expf(-WATER_EXT_B * d));
}

// Energy scattered out of an underwater path of length d: what is removed from
// the direct beam by absorption but is not lost from the image, because part
// of it turns around and comes back as ambient turquoise.
HD inline float3 waterInScatterFrom(const float3& T) {
    return (f3(1.f, 1.f, 1.f) - T) * WATER_SCATTER * WATER_SCATTER_COLOR;
}
HD inline float3 waterInScatter(float d) {
    return waterInScatterFrom(waterTransmittance(d));
}

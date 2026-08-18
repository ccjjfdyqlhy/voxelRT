// CUDA path tracer for the voxel world.
// Two-level DDA traversal: large blocks (1.0 unit) with optional nested
// 8x8x8 small-block grids, plus analytic spheres.

#include "renderer.h"
#include <cstdio>

// ------------------------------------------------------------------ device
namespace {

struct Ray { float3 o, d; };
struct Hit {
    float   t   = 1e30f;
    float3  pos;
    float3  n;
    uint8_t mat = MAT_EMPTY;
    float2  uv  = make_float2(0.f, 0.f); // surface UV (texture sampling)
};

// face-local UV from an axis-aligned face hit: maps the face to [0,1]^2
__device__ inline float2 faceUV(float3 p, float3 origin, float size, float3 n) {
    float3 lp = (p - origin) / size;
    if (fabsf(n.x) > 0.5f) return make_float2(lp.z, 1.f - lp.y);
    if (fabsf(n.y) > 0.5f) return make_float2(lp.x, lp.z);
    return make_float2(lp.x, 1.f - lp.y);
}

// equirectangular (spherical) UV from a unit sphere normal
__device__ inline float2 sphereUV(float3 n) {
    const float PI = 3.14159265358979323846f;
    float u = 0.5f + atan2f(n.z, n.x) / (2.f * PI);
    float v = 0.5f - asinf(clampf(n.y, -1.f, 1.f)) / PI;
    return make_float2(u, v);
}

// ------------------------------------------------------------- rng (pcg)
__device__ inline uint32_t pcg(uint32_t& s) {
    s = s * 747796405u + 2891336453u;
    uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
__device__ inline float rnd(uint32_t& s) { return (pcg(s) >> 8) * (1.0f / 16777216.0f); }

__device__ inline float3 sanitizeDir(float3 d) {
    if (fabsf(d.x) < 1e-9f) d.x = d.x < 0.f ? -1e-9f : 1e-9f;
    if (fabsf(d.y) < 1e-9f) d.y = d.y < 0.f ? -1e-9f : 1e-9f;
    if (fabsf(d.z) < 1e-9f) d.z = d.z < 0.f ? -1e-9f : 1e-9f;
    return d;
}

// ------------------------------------------------------------- helpers
__device__ inline bool rayBox(const Ray& r, float3 bmin, float3 bmax,
                              float& t0, float& t1) {
    float3 inv = f3(1.f / r.d.x, 1.f / r.d.y, 1.f / r.d.z);
    float3 ta = (bmin - r.o) * inv;
    float3 tb = (bmax - r.o) * inv;
    float3 tmin = fmin3(ta, tb), tmax = fmax3(ta, tb);
    t0 = fmaxf(fmaxf(tmin.x, tmin.y), tmin.z);
    t1 = fminf(fminf(tmax.x, tmax.y), tmax.z);
    return t1 >= t0 && t1 > 0.f;
}

__device__ inline float sphereIntersect(const Ray& r, float3 c, float rad) {
    float3 oc = r.o - c;
    float  b  = dot3(oc, r.d);
    float  cc = dot3(oc, oc) - rad * rad;
    float  disc = b * b - cc;
    if (disc < 0.f) return -1.f;
    float sd = sqrtf(disc);
    float t = -b - sd;
    if (t < 1e-4f) t = -b + sd;
    return t < 1e-4f ? -1.f : t;
}

// normal of the cell face closest to a local point (fallback normal)
__device__ inline float3 closestFace(float3 local, float size, int sx, int sy, int sz) {
    float dx = fminf(local.x, size - local.x);
    float dy = fminf(local.y, size - local.y);
    float dz = fminf(local.z, size - local.z);
    if (dx <= dy && dx <= dz) return f3(local.x < size * 0.5f ? -1.f : 1.f, 0, 0);
    if (dy <= dz)             return f3(0, local.y < size * 0.5f ? -1.f : 1.f, 0);
    return f3(0, 0, local.z < size * 0.5f ? -1.f : 1.f);
}

// ------------------------------------------------------------- sub-cell DDA
// Trace an 8x8x8 small-block grid inside one large cell. tEnter/tExit bound
// the ray segment inside the parent cell.
__device__ bool traceSubCell(const Ray& ray, int px, int py, int pz,
                             const uint8_t* sub, float tEnter, float tExit,
                             Hit& hit) {
    const float S = SMALL_SIZE;
    float3 base = f3((float)px, (float)py, (float)pz);
    float3 p = ray.o + ray.d * (tEnter + 1e-4f);
    float3 local = (p - base) * (float)SUB_SCALE;
    int cx = (int)clampf(floorf(local.x), 0.f, 7.f);
    int cy = (int)clampf(floorf(local.y), 0.f, 7.f);
    int cz = (int)clampf(floorf(local.z), 0.f, 7.f);
    int stepx = ray.d.x > 0 ? 1 : -1;
    int stepy = ray.d.y > 0 ? 1 : -1;
    int stepz = ray.d.z > 0 ? 1 : -1;
    float tdx = fabsf(S / ray.d.x), tdy = fabsf(S / ray.d.y), tdz = fabsf(S / ray.d.z);
    float tmx = ((base.x + (float)(cx + (stepx > 0 ? 1 : 0)) * S) - ray.o.x) / ray.d.x;
    float tmy = ((base.y + (float)(cy + (stepy > 0 ? 1 : 0)) * S) - ray.o.y) / ray.d.y;
    float tmz = ((base.z + (float)(cz + (stepz > 0 ? 1 : 0)) * S) - ray.o.z) / ray.d.z;
    float t = tEnter;
    int lastAxis = -1;
    for (int i = 0; i < 26; ++i) {
        uint8_t m = sub[(cz * SUB_SCALE + cy) * SUB_SCALE + cx];
        if (m != MAT_EMPTY) {
            hit.t   = t;
            hit.pos = ray.o + ray.d * t;
            hit.mat = m;
            if (lastAxis == 0)      hit.n = f3(-(float)stepx, 0, 0);
            else if (lastAxis == 1) hit.n = f3(0, -(float)stepy, 0);
            else if (lastAxis == 2) hit.n = f3(0, 0, -(float)stepz);
            else {
                float3 cmin = base + f3(cx * S, cy * S, cz * S);
                hit.n = closestFace(hit.pos - cmin, S, stepx, stepy, stepz);
            }
            hit.uv = faceUV(hit.pos, base + f3(cx * S, cy * S, cz * S), S, hit.n);
            return true;
        }
        if (tmx < tmy && tmx < tmz)      { t = tmx; tmx += tdx; cx += stepx; lastAxis = 0; }
        else if (tmy < tmz)              { t = tmy; tmy += tdy; cy += stepy; lastAxis = 1; }
        else                             { t = tmz; tmz += tdz; cz += stepz; lastAxis = 2; }
        if (t > tExit) return false;
        if ((unsigned)cx > 7u || (unsigned)cy > 7u || (unsigned)cz > 7u) return false;
    }
    return false;
}

// chunk-linear cell index (must match the CPU-side window packing)
__device__ inline int cellIndex(int x, int y, int z, int cX, int cY) {
    int chunk = (((z >> 3) * cY) + (y >> 3)) * cX + (x >> 3);
    return chunk * CHUNK_CELLS + (((z & 7) * CHUNK + (y & 7)) * CHUNK + (x & 7));
}

// ------------------------------------------------------------- voxel DDA
__device__ bool traceVoxels(const WorldGPU& w, const Ray& ray, Hit& hit) {
    const int dimX = w.cX * CHUNK, dimY = w.cY * CHUNK, dimZ = w.cZ * CHUNK;
    float t0, t1;
    if (!rayBox(ray, f3(0, 0, 0), f3((float)dimX, (float)dimY, (float)dimZ), t0, t1))
        return false;
    t0 = fmaxf(t0, 0.f);
    t1 = fminf(t1, w.traceDist); // GPU ray budget
    float3 p = ray.o + ray.d * (t0 + 1e-5f);
    int cx = (int)clampf(floorf(p.x), 0.f, (float)dimX - 1);
    int cy = (int)clampf(floorf(p.y), 0.f, (float)dimY - 1);
    int cz = (int)clampf(floorf(p.z), 0.f, (float)dimZ - 1);
    int stepx = ray.d.x > 0 ? 1 : -1;
    int stepy = ray.d.y > 0 ? 1 : -1;
    int stepz = ray.d.z > 0 ? 1 : -1;
    float tdx = fabsf(1.f / ray.d.x), tdy = fabsf(1.f / ray.d.y), tdz = fabsf(1.f / ray.d.z);
    float tmx = ((float)(cx + (stepx > 0 ? 1 : 0)) - ray.o.x) / ray.d.x;
    float tmy = ((float)(cy + (stepy > 0 ? 1 : 0)) - ray.o.y) / ray.d.y;
    float tmz = ((float)(cz + (stepz > 0 ? 1 : 0)) - ray.o.z) / ray.d.z;
    float t = t0;
    int lastAxis = -1;
    for (int i = 0; i < 1024; ++i) {
        if (t > t1) return false;
        int idx = cellIndex(cx, cy, cz, w.cX, w.cY);
        uint8_t m = w.large[idx];
        if (m == MAT_SUBDIV) {
            int slot = w.subdivIdx[idx];
            if (slot >= 0) {
                float tExit = fminf(fminf(tmx, tmy), tmz);
                if (traceSubCell(ray, cx, cy, cz, w.subpool + (size_t)slot * SUB_CELLS,
                                 t, tExit, hit))
                    return true;
            }
        } else if (m != MAT_EMPTY) {
            hit.t   = t;
            hit.pos = ray.o + ray.d * t;
            hit.mat = m;
            if (lastAxis == 0)      hit.n = f3(-(float)stepx, 0, 0);
            else if (lastAxis == 1) hit.n = f3(0, -(float)stepy, 0);
            else if (lastAxis == 2) hit.n = f3(0, 0, -(float)stepz);
            else hit.n = closestFace(hit.pos - f3((float)cx, (float)cy, (float)cz), 1.f,
                                     stepx, stepy, stepz);
            hit.uv = faceUV(hit.pos, f3((float)cx, (float)cy, (float)cz), 1.f, hit.n);
            return true;
        }
        if (tmx < tmy && tmx < tmz)      { t = tmx; tmx += tdx; cx += stepx; lastAxis = 0; }
        else if (tmy < tmz)              { t = tmy; tmy += tdy; cy += stepy; lastAxis = 1; }
        else                             { t = tmz; tmz += tdz; cz += stepz; lastAxis = 2; }
        if ((unsigned)cx >= (unsigned)dimX || (unsigned)cy >= (unsigned)dimY ||
            (unsigned)cz >= (unsigned)dimZ)
            return false;
    }
    return false;
}

// ------------------------------------------------------------- scene trace
__device__ bool traceScene(const WorldGPU& w, const Ray& ray, Hit& hit) {
    bool any = traceVoxels(w, ray, hit);
    for (int i = 0; i < w.numSpheres; ++i) {
        SphereObj s = w.spheres[i];
        float t = sphereIntersect(ray, f3(s.x, s.y, s.z), s.r);
        if (t > 0.f && t < hit.t && t <= w.traceDist) {
            hit.t   = t;
            hit.pos = ray.o + ray.d * t;
            hit.n   = norm3(hit.pos - f3(s.x, s.y, s.z));
            hit.mat = (uint8_t)s.mat;
            hit.uv  = sphereUV(hit.n);
            any = true;
        }
    }
    return any;
}

// ------------------------------------------------------------- sky / clouds
// day/night cycle + planar cloud layer + volumetric cloud slab

__device__ inline float2 f2(float x, float y) { return make_float2(x, y); }
__device__ inline float2 operator+(float2 a, float2 b) { return f2(a.x+b.x, a.y+b.y); }
__device__ inline float2 operator*(float2 a, float s) { return f2(a.x*s, a.y*s); }
__device__ inline float  fract1(float x) { return x - floorf(x); }
__device__ inline float3 fract3(float3 a) { return f3(fract1(a.x), fract1(a.y), fract1(a.z)); }

__device__ float hash13(float3 p) {
    p = fract3(p * 0.1031f);
    float d = dot3(p, f3(p.z, p.y, p.x) + f3(31.32f, 31.32f, 31.32f));
    p = p + f3(d, d, d);
    return fract1((p.x + p.y) * p.z);
}
__device__ float hash12(float2 p) {
    float3 p3 = fract3(f3(p.x, p.y, 0.f) * 0.1031f);
    float d = dot3(p3, f3(p3.y, p3.z, p3.x) + f3(33.33f, 33.33f, 33.33f));
    p3 = p3 + f3(d, d, d);
    return fract1((p3.x + p3.y) * p3.z);
}

__device__ inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }

__device__ float vnoise3(float3 p) {
    float3 i = f3(floorf(p.x), floorf(p.y), floorf(p.z));
    float3 f = fract3(p);
    float3 u = f * f * (f3(3.f, 3.f, 3.f) - f * 2.f);
    float h000 = hash13(i),                 h100 = hash13(i + f3(1,0,0));
    float h010 = hash13(i + f3(0,1,0)),     h110 = hash13(i + f3(1,1,0));
    float h001 = hash13(i + f3(0,0,1)),     h101 = hash13(i + f3(1,0,1));
    float h011 = hash13(i + f3(0,1,1)),     h111 = hash13(i + f3(1,1,1));
    float x00 = lerpf(h000, h100, u.x), x10 = lerpf(h010, h110, u.x);
    float x01 = lerpf(h001, h101, u.x), x11 = lerpf(h011, h111, u.x);
    return lerpf(lerpf(x00, x10, u.y), lerpf(x01, x11, u.y), u.z);
}
__device__ float fbm3(float3 p, int oct) {
    float a = 0.5f, s = 0.f;
    for (int i = 0; i < oct; ++i) { s += a * vnoise3(p); p = p * 2.03f; a *= 0.5f; }
    return s;
}
__device__ float vnoise2(float2 p) {
    float2 i = f2(floorf(p.x), floorf(p.y));
    float2 f = f2(fract1(p.x), fract1(p.y));
    float2 u = f2(f.x * f.x * (3.f - 2.f * f.x), f.y * f.y * (3.f - 2.f * f.y));
    float h00 = hash12(i),               h10 = hash12(i + f2(1, 0));
    float h01 = hash12(i + f2(0, 1)),    h11 = hash12(i + f2(1, 1));
    float x1 = h00 + (h10 - h00) * u.x, x2 = h01 + (h11 - h01) * u.x;
    return x1 + (x2 - x1) * u.y;
}
__device__ float fbm2(float2 p, int oct) {
    float a = 0.5f, s = 0.f;
    for (int i = 0; i < oct; ++i) { s += a * vnoise2(p); p = p * 2.03f; a *= 0.5f; }
    return s;
}

struct SkyParams {
    float3 sunDir, sunCol;
    float  sunI, daylight, time;
    float  originX, originY, originZ; // absolute window corner: cloud noise
                             // and the cloud layer altitude are evaluated in
                             // absolute space so the sky does not jump when
                             // the render window re-centers
};

__device__ SkyParams makeSky(float t) {
    const float DAY_LEN = 600.f; // seconds per full day at speed 1
    float a = t * 6.2831853f / DAY_LEN;
    SkyParams s;
    s.sunDir = norm3(f3(cosf(a) * 0.71f, sinf(a), 0.32f));
    float dl = clampf((s.sunDir.y + 0.08f) / 0.30f, 0.f, 1.f);
    s.daylight = dl * dl * (3.f - 2.f * dl);
    s.sunI = 2.6f * s.daylight;
    s.sunCol = lerp3(f3(1.0f, 0.96f, 0.88f), f3(1.0f, 0.50f, 0.22f),
                     clampf(1.f - s.sunDir.y * 2.5f, 0.f, 1.f) * 0.8f);
    s.time = t;
    return s;
}

__device__ float3 skyGradient(const SkyParams& s, float3 d) {
    float t = clampf(d.y * 0.5f + 0.5f, 0.f, 1.f);
    float3 hor = lerp3(f3(0.030f, 0.045f, 0.080f), f3(0.70f, 0.78f, 0.86f), s.daylight);
    float3 zen = lerp3(f3(0.008f, 0.012f, 0.030f), f3(0.18f, 0.40f, 0.82f), s.daylight);
    // warm band near the horizon at sunrise / sunset
    float band = clampf(1.f - fabsf(d.y) * 3.f, 0.f, 1.f) *
                 clampf(1.f - fabsf(s.sunDir.y) * 4.f, 0.f, 1.f);
    hor = lerp3(hor, f3(1.0f, 0.42f, 0.16f), band * 0.7f);
    float3 col = lerp3(hor, zen, t);
    // sun disk + glow
    float sdv = dot3(d, s.sunDir);
    if (sdv > 0.f)      col += s.sunCol * powf(sdv, 64.f) * 0.45f * s.daylight;
    if (sdv > 0.9993f)  col += s.sunCol * 24.f * s.daylight;
    // moon (opposite the sun) + faint halo
    float mv = dot3(d, -s.sunDir);
    if (mv > 0.f)       col += f3(0.85f, 0.90f, 1.0f) * powf(mv, 256.f) * 0.10f;
    if (mv > 0.99965f)  col += f3(0.85f, 0.90f, 1.0f) * 0.9f;
    // stars at night
    if (s.daylight < 0.3f) {
        float3 q = d * 400.f;
        float h = hash13(f3(floorf(q.x), floorf(q.y), floorf(q.z)));
        if (h > 0.9985f)
            col += f3(1.f, 1.f, 1.f) * ((h - 0.9985f) / 0.0015f) *
                   (0.3f - s.daylight) * 2.2f;
    }
    return col;
}

// ==================================================================
// Clouds: re-implemented after shader/atmosphere/clouds_*.glsl
// (Derivative Shaders style), scaled to this world's units.
// ==================================================================

struct CloudProps {
    float altitude, thickness, coverage, density;
    float sunlighting, skylighting;
    float noiseScale;
};

__device__ CloudProps cloudProps(float density) {  // clear-weather row
    CloudProps cp;
    cp.altitude    = 38.f;
    cp.thickness   = 14.f;
    cp.coverage    = 1.0f;
    cp.density     = density;
    cp.sunlighting = 1.0f;
    cp.skylighting = 1.0f;
    cp.noiseScale  = 0.055f;          // their 4e-4 is planetary-scale
    return cp;
}

__device__ float3 cloudWind(float t, float speed) {
    return f3(0.02f, 0.002f, 0.01f) * (t * speed);  // wind_speed multiplier
}

// Cornette-Shanks phase (their MiePhaseClouds lobes)
__device__ float csPhase(float cosT, float g) {
    float gg = g * g;
    float a = (1.f - gg) / (2.f + gg) * 3.f * 0.31830989f;
    float b = (1.f + cosT * cosT) * powf(1.f + gg - 2.f * g * cosT, -1.5f);
    return a * b * 0.125f;
}

// their GetNoiseDetail: per-ray detail from direction octaves
__device__ float cloudNoiseDetail(float3 dir, float3 wind) {
    float3 wd = dir * 48.f;
    float p = vnoise3(wd - wind);
    wd = wd + f3(1, 1, 1) * (p * 1e-3f) - wind;
    p += vnoise3(wd * 2.f);
    wd = wd + f3(1, 1, 1) * (p * 1e-3f) - wind;
    p += vnoise3(wd * 4.f) * 0.5f;
    wd = wd + f3(1, 1, 1) * (p * 1e-3f) - wind;
    p += vnoise3(wd * 8.f) * 0.25f;
    wd = wd + f3(1, 1, 1) * (p * 1e-3f) - wind;
    p += vnoise3(wd * 16.f) * 0.125f;
    return p - 0.15f;
}

// their CloudVolumeDensity (octScale 3.0, octWeight 0.5)
__device__ float cloudVolDens(const CloudProps& cp, float3 pos, float3 wind,
                              int steps, float noiseDetail) {
    float3 p = pos * cp.noiseScale - wind;
    float density = noiseDetail * 0.03f;
    float weight = 0.5f;
    for (int i = 0; i < steps; ++i) {
        density += weight * vnoise3(p);
        p = p * 3.f - wind;
        weight *= 0.5f;
    }
    density += 0.5f / 3.f / (float)steps;
    if (density < 1e-6f) return 0.f;

    float nh = clampf((pos.y - cp.altitude) / cp.thickness, 0.f, 1.f);
    float heightAtt = clampf(nh * 6.6f, 0.f, 1.f) *
                      clampf((1.f - nh) * 2.f, 0.f, 1.f);
    // coverage == 1: remap ternary skipped (as in the source)
    density *= heightAtt * 1.9f;
    density -= heightAtt * 0.9f + nh * 0.5f + 0.1f;
    return clampf(density * 3.f * cp.density, 0.f, 1.f);
}

// their CloudVolumeSunLightOD: 4 light samples, doubling step
__device__ float cloudSunOD(const CloudProps& cp, float3 pos, float3 sunDir,
                            float3 wind, float lightNoise) {
    const int N = 4;
    float rayLen = cp.thickness * (0.2f / (float)N);
    float3 st = sunDir * rayLen;
    float3 rp = pos;
    float od = 0.f;
    for (int i = 0; i < N; ++i) {
        rp += st;
        st = st * 2.f;
        float d = cloudVolDens(cp, rp + st * lightNoise, wind, 5, 1.f);
        if (d < 1e-4f) continue;
        od += d;
    }
    return od * rayLen * 0.12f;
}

// their CloudVolumeSkyLightOD: 2 upward samples, doubling step
__device__ float cloudSkyOD(const CloudProps& cp, float3 pos, float3 wind,
                            float lightNoise) {
    const int N = 2;
    float rayLen = cp.thickness * (0.2f / (float)N);
    float3 st = f3(0.f, 1.f, 0.f) * rayLen;
    float3 rp = pos;
    float od = 0.f;
    for (int i = 0; i < N; ++i) {
        rp += st;
        st = st * 2.f;
        float d = cloudVolDens(cp, rp + st * lightNoise, wind, 3, 1.f);
        if (d < 1e-4f) continue;
        od += d;
    }
    return od * rayLen * 0.04f;
}

// volumetric march through the slab (cloud altitude is ABSOLUTE: ro.y is
// converted with the window Y origin)
__device__ float3 volClouds(const SkyParams& s, float3 ro, float3 rd,
                            float3 base, uint32_t& seed, float density,
                            float windSpeed) {
    float tA, tB;
    CloudProps cp = cloudProps(density);
    float hi = cp.altitude + cp.thickness;
    float roy = ro.y + s.originY; // absolute ray height
    if (fabsf(rd.y) < 1e-4f) {
        if (roy < cp.altitude || roy > hi) return base;
        tA = 0.f; tB = 350.f;
    } else {
        tA = (cp.altitude - roy) / rd.y;
        tB = (hi - roy) / rd.y;
        if (tA > tB) { float tmp = tA; tA = tB; tB = tmp; }
        tA = fmaxf(tA, 0.f);
        tB = fminf(tB, 350.f);
        if (tA >= tB) return base;
    }
    float3 wind = cloudWind(s.time, windSpeed);
    const int STEPS = 16;
    float stepLen = (tB - tA) / STEPS;
    float jitter = rnd(seed);
    float lightNoise = rnd(seed);
    float detail = cloudNoiseDetail(rd, wind);
    // forward g = 0.6, backward g = -0.4 (weight 0.25)
    float phase = csPhase(dot3(rd, s.sunDir), 0.6f) +
                  0.25f * csPhase(dot3(rd, s.sunDir), -0.4f);
    float3 amb = lerp3(f3(0.04f, 0.05f, 0.08f), f3(0.55f, 0.60f, 0.70f),
                       s.daylight);
    float T = 1.f;
    float3 L = f3(0, 0, 0);
    for (int i = 0; i < STEPS; ++i) {
        float3 pos = ro + rd * (tA + ((float)i + jitter) * stepLen);
        // density is sampled in ABSOLUTE world coords (window origin added)
        pos.x += s.originX; pos.y += s.originY; pos.z += s.originZ;
        float den = cloudVolDens(cp, pos, wind, 4, detail);
        if (den <= 1e-4f) continue;
        float sunOD = cloudSunOD(cp, pos, s.sunDir, wind, lightNoise);
        float skyOD = cloudSkyOD(cp, pos, wind, lightNoise);
        float sunE = expf(-sunOD * 1.0f) * phase + expf(-sunOD * 0.3f) * 0.25f;
        float skyE = expf(-skyOD * 0.15f) + 0.2f * expf(-skyOD * 0.03f);
        float3 lighting = s.sunCol * (s.sunI * 0.55f * cp.sunlighting * sunE) +
                          amb * (0.6f * cp.skylighting * skyE);
        float powder = (1.f - expf(-den * 2.4f)) * 0.7f;
        powder /= (1.f - powder);
        float sigmaT = den * stepLen * 1.8f;
        L += T * lighting * powder * sigmaT;
        T *= expf(-sigmaT);
        if (T < 0.05f) break;   // minTransmittance
    }
    return base * T + L;
}

// planar cirrus layer at absolute y = 56 (their PlanarSample0, golden FBM)
__device__ float3 flatClouds(const SkyParams& s, float3 ro, float3 d,
                             float3 base, float windSpeed) {
    if (fabsf(d.y) < 0.015f) return base;
    float t = (56.f - (ro.y + s.originY)) / d.y;
    if (t < 0.f || t > 800.f) return base;
    // sample the noise in ABSOLUTE world xz (window origin added back)
    float2 wp = f2(ro.x + d.x * t + s.originX, ro.z + d.z * t + s.originZ);
    // perspective-ish falloff with distance from the camera (their 5e-6 warp)
    float dc = t * sqrtf(d.x * d.x + d.z * d.z);
    float warp = 1.f / (1.f + dc * 5e-4f);
    wp = f2(wp.x * warp, wp.y * warp);
    float3 wind = cloudWind(s.time, windSpeed);
    float2 pos = f2(wp.x * 0.04f - wind.x, wp.y * 0.04f - wind.z);
    float localCov = vnoise2(f2(pos.x * 0.2f + 0.15f, pos.y * 0.2f + 0.15f));

    // golden-angle rotated FBM, 6 octaves
    const float GA = 6.2831853f / (1.61803398874f + 1.f);
    float ca = cosf(GA), sa = sinf(GA);
    float amplitude = 0.5f;
    float noise = vnoise2(pos);
    for (int i = 1; i < 6; ++i) {
        float2 q = f2((pos.x - wind.x) * 3.2f, (pos.y - wind.z) * 3.2f);
        pos = f2(ca * q.x - sa * q.y, sa * q.x + ca * q.y);
        float sq = sqrtf((float)i);
        noise += vnoise2(f2(pos.x * (1.f - 0.35f * sq),
                            pos.y * (1.f + 0.05f * sq))) * amplitude;
        amplitude *= 0.43f;
    }
    noise -= clampf(localCov * 4.f - 1.6f, 0.f, 1.f);
    noise = clampf(noise * 1.36f + 0.5f - 1.7f, 0.f, 1.f) * noise; // COVERY = 0.5
    if (noise < 1e-5f) return base;

    float powder = (1.f - expf(-noise * 2.4f)) * 0.7f;
    powder /= (1.f - powder);
    // multi-lobe Mie phase, g = (-0.2, 0.5, 0.9), w = (0.3, 0.6, 0.1)
    float LdotV = dot3(d, s.sunDir);
    float phase = csPhase(LdotV, -0.2f) * 0.3f + csPhase(LdotV, 0.5f) * 0.6f +
                  csPhase(LdotV, 0.9f) * 0.1f;
    float3 amb = lerp3(f3(0.04f, 0.05f, 0.08f), f3(0.55f, 0.60f, 0.70f),
                       s.daylight);
    float3 lightCol = s.sunCol * (s.sunI * 2.0f * phase) + amb * 0.3f;
    float cov = 1.f - expf(-noise * 1.6f);
    return base * (1.f - cov) + lightCol * (powder * cov);
}

// cloudQuality: 0 = none, 1 = planar, 2 = planar + volumetric
__device__ float3 skyColor(const SkyParams& s, float3 ro, float3 d,
                           uint32_t& seed, int cloudQuality,
                           float density, float windSpeed) {
    float3 col = skyGradient(s, d);
    if (cloudQuality >= 1) col = flatClouds(s, ro, d, col, windSpeed);
    if (cloudQuality >= 2) col = volClouds(s, ro, d, col, seed, density, windSpeed);
    return col;
}

__device__ float3 cosineDir(float3 n, uint32_t& seed) {
    float r1 = rnd(seed) * 6.2831853f;
    float r2 = rnd(seed);
    float r  = sqrtf(r2);
    float3 up = fabsf(n.y) < 0.99f ? f3(0, 1, 0) : f3(1, 0, 0);
    float3 t = norm3(cross3(up, n));
    float3 b = cross3(n, t);
    return norm3(t * (r * cosf(r1)) + b * (r * sinf(r1)) + n * sqrtf(1.f - r2));
}

// feature albedo for the first-hit surface (denoiser edge-stopping)
__device__ float3 featureAlbedo(uint8_t m) {
    switch (m) {
        case MAT_MIRROR:  return f3(0.90f, 0.90f, 0.90f);
        case MAT_GOLD:    return f3(1.00f, 0.72f, 0.30f);
        case MAT_GLASS:   return f3(0.95f, 0.95f, 0.95f);
        case MAT_ACRYLIC: return f3(1.00f, 0.80f, 0.55f);
        case MAT_LIGHT:   return f3(1.00f, 1.00f, 1.00f);
        case MAT_STONE:   return f3(0.50f, 0.50f, 0.52f);
        case MAT_DIRT:    return f3(0.52f, 0.35f, 0.20f);
        case MAT_PLANT:   return f3(0.20f, 0.58f, 0.16f);
        case MAT_GRASS:   return f3(0.30f, 0.55f, 0.22f);
        case MAT_SAND:    return f3(0.76f, 0.70f, 0.50f);
        case MAT_SNOW:    return f3(0.92f, 0.94f, 0.97f);
        case MAT_WATER:   return f3(0.80f, 0.90f, 1.00f);
        default:          return f3(0.92f, 0.91f, 0.89f); // quartz
    }
}

// bilinear sample of a per-voxel texture (wrapping UVs); texId must be valid
__device__ float3 sampleTexture(const WorldGPU& w, int texId, float2 uv) {
    int wpx = w.texSize[texId] & 0xffff;
    int hpx = (w.texSize[texId] >> 16) & 0xffff;
    int off = w.texOffset[texId];
    float u = uv.x - floorf(uv.x);
    float v = uv.y - floorf(uv.y);
    float fx = u * (float)wpx - 0.5f;
    float fy = v * (float)hpx - 0.5f;
    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    float tx = fx - (float)x0, ty = fy - (float)y0;
    auto wrap = [](int c, int n) { int r = c % n; return r < 0 ? r + n : r; };
    auto px = [&](int x, int y) {
        int xx = wrap(x, wpx), yy = wrap(y, hpx);
        uchar4 c = w.texData[off + yy * wpx + xx];
        return f3((float)c.x, (float)c.y, (float)c.z) * (1.f / 255.f);
    };
    float3 a = px(x0, y0),       b = px(x0 + 1, y0);
    float3 c = px(x0, y0 + 1),   d = px(x0 + 1, y0 + 1);
    return lerp3(lerp3(a, b, tx), lerp3(c, d, tx), ty);
}

// surface albedo: texture materials sample their colour map (per-face UV for
// blocks, spherical UV for spheres); built-in materials use their fixed colour
__device__ float3 albedoFor(const WorldGPU& w, uint8_t m, float2 uv) {
    if (matIsTexture(m)) {
        int t = matTexId(m);
        if (t < w.texCount) return sampleTexture(w, t, uv);
        return f3(0.90f, 0.90f, 0.90f);
    }
    return featureAlbedo(m);
}

// ------------------------------------------------------------- path trace
struct RenderOpts {
    int   bounces;      // max path depth (>= 1)
    int   shadows;      // 0/1 sun shadow rays
    int   gi;           // 0/1 indirect ambient light
    int   ao;           // 0/1 contact occlusion sampling
    int   cloudQuality; // 0/1/2 (CQ_*)
    float cloudDensity, windSpeed;
};

__device__ float3 tracePath(const WorldGPU& w, Ray ray, uint32_t& seed,
                            const SkyParams& sky, const RenderOpts& opts,
                            float3& oAlbedo, float3& oNormal, float& oPrimaryT) {
    float3 T = f3(1, 1, 1), L = f3(0, 0, 0);
    oPrimaryT = -1.f; // no primary scene hit (transparent surfaces pass through)
    bool first = true;
    const int maxB = opts.bounces > 0 ? opts.bounces : 1;
    for (int b = 0; b <= maxB; ++b) {
        // on the last bounce, fall back to sky radiance so rays trapped by
        // total internal reflection don't return black
        if (b == maxB) {
            L += T * skyColor(sky, ray.o, ray.d, seed, 0, 1.f, 1.f);
            break;
        }
        ray.d = sanitizeDir(ray.d);
        Hit hit;
        if (!traceScene(w, ray, hit)) {
            // volumetric clouds only for the first rays (cost control)
            int cq = (b <= 1) ? opts.cloudQuality : 0;
            L += T * skyColor(sky, ray.o, ray.d, seed, cq,
                              opts.cloudDensity, opts.windSpeed);
            if (first) { first = false; oAlbedo = f3(0, 0, 0); oNormal = f3(0, 0, 0); }
            break;
        }
        uint8_t m = hit.mat;
        if (b == 0 && m != MAT_GLASS && m != MAT_ACRYLIC && m != MAT_WATER)
            oPrimaryT = hit.t;
        if (first) {
            first = false;
            oNormal = (dot3(ray.d, hit.n) < 0.f) ? hit.n : -hit.n;
            oAlbedo = albedoFor(w, m, hit.uv);
        }
        if (m == MAT_LIGHT) { L += T * f3(1.0f, 0.92f, 0.78f) * 9.f; break; }

        float3 n  = hit.n;
        bool   entering = dot3(ray.d, n) < 0.f;
        float3 nl = entering ? n : -n;

        if (m == MAT_MIRROR) {
            ray.d = norm3(ray.d - nl * (2.f * dot3(ray.d, nl)));
            ray.o = hit.pos + nl * 1e-4f;
            continue;
        }
        if (m == MAT_GOLD) {
            T = T * f3(1.0f, 0.72f, 0.30f);
            ray.d = norm3(ray.d - nl * (2.f * dot3(ray.d, nl)));
            ray.o = hit.pos + nl * 1e-4f;
            continue;
        }
        if (m == MAT_GLASS || m == MAT_ACRYLIC || m == MAT_WATER) {
            float ior = (m == MAT_GLASS) ? 1.52f :
                        (m == MAT_ACRYLIC) ? 1.49f : 1.33f;
            float eta = entering ? 1.f / ior : ior;
            float ci  = -dot3(ray.d, nl);
            float s2  = eta * eta * (1.f - ci * ci);
            bool  doReflect;
            float3 rd;
            if (s2 >= 1.f) {
                doReflect = true;
            } else {
                float ct = sqrtf(1.f - s2);
                float r0 = (ior - 1.f) / (ior + 1.f); r0 *= r0;
                float fr = r0 + (1.f - r0) * powf(1.f - ci, 5.f);
                if (rnd(seed) < fr) doReflect = true;
                else {
                    doReflect = false;
                    rd = ray.d * eta + nl * (eta * ci - ct);
                    if (m == MAT_ACRYLIC) {
                        rd = rd + f3(rnd(seed) - 0.5f, rnd(seed) - 0.5f,
                                     rnd(seed) - 0.5f) * 0.06f;
                        T = T * f3(1.0f, 0.80f, 0.55f);
                    } else if (m == MAT_WATER && entering) {
                        // simple water absorption: red is lost faster than blue
                        T = T * f3(0.72f, 0.86f, 1.00f);
                    }
                }
            }
            if (doReflect) {
                ray.d = norm3(ray.d - nl * (2.f * dot3(ray.d, nl)));
                ray.o = hit.pos + nl * 1e-4f;
            } else {
                ray.d = norm3(rd);
                ray.o = hit.pos - nl * 1e-4f;
            }
            continue;
        }
        // diffuse materials (quartz / stone / dirt / plant / textures)
        float3 albedo = albedoFor(w, m, hit.uv);
        float ndl = dot3(nl, sky.sunDir);
        if (ndl > 0.f && sky.sunI > 0.01f) {
            if (!opts.shadows) {
                // no shadow rays: unoccluded sun light everywhere
                L += T * albedo * sky.sunCol * (ndl * sky.sunI);
            } else {
                // translucent shadow march: glass / acrylic / water let the sun
                // through, dimming (and tinting) it per surface crossed
                // instead of casting an opaque shadow; any other material
                // along the ray still blocks the sun completely
                float3 ts = f3(1.f, 1.f, 1.f);
                Ray sr{ hit.pos + nl * 1e-4f, sky.sunDir };
                Hit sh;
                for (int k = 0; k < 8; ++k) { // cost cap: 8 crossings = 4 panes
                    if (!traceScene(w, sr, sh)) {
                        L += T * albedo * sky.sunCol * (ndl * sky.sunI) * ts;
                        break;
                    }
                    if (sh.mat != MAT_GLASS && sh.mat != MAT_ACRYLIC &&
                        sh.mat != MAT_WATER)
                        break; // opaque blocker: full shadow
                    ts = ts * featureAlbedo(sh.mat);
                    float3 sn = dot3(sr.d, sh.n) < 0.f ? sh.n : -sh.n;
                    sr.o = sh.pos - sn * 1e-4f; // step past the surface
                }
            }
        }
        float3 amb = lerp3(f3(0.05f, 0.06f, 0.10f), f3(0.30f, 0.36f, 0.46f),
                           sky.daylight);
        if (!opts.gi) amb = amb * 0.15f; // no indirect light: faint floor
        if (opts.ao) {
            // cheap contact occlusion: 4 hemisphere rays, 1.5-unit radius
            float occ = 0.f;
            for (int k = 0; k < 4; ++k) {
                Ray sr{ hit.pos + nl * 1e-3f, cosineDir(nl, seed) };
                Hit sh;
                if (traceScene(w, sr, sh) && sh.t < 1.5f) occ += 0.25f;
            }
            amb = amb * (1.f - occ * 0.8f);
        }
        L += T * albedo * amb;
        T = T * albedo;
        ray.d = cosineDir(nl, seed);
        ray.o = hit.pos + nl * 1e-4f;
        if (b >= 2) {
            float p = fmaxf(T.x, fmaxf(T.y, T.z));
            if (p <= 0.f || rnd(seed) > p) break;
            T = T * (1.f / p);
        }
    }
    return L;
}

// RRT + ODT fit applied per component (shared by ACES and AgX)
__device__ inline float3 smoothRRT(float3 x) {
    return f3(
        (x.x * (x.x + 0.0245786f) - 0.000090537f) /
        (x.x * (0.983729f * x.x + 0.4329510f) + 0.238081f),
        (x.y * (x.y + 0.0245786f) - 0.000090537f) /
        (x.y * (0.983729f * x.y + 0.4329510f) + 0.238081f),
        (x.z * (x.z + 0.0245786f) - 0.000090537f) /
        (x.z * (0.983729f * x.z + 0.4329510f) + 0.238081f));
}

// ACES filmic fit (AcademyFit from shader/post/tonemap_aces.glsl)
__device__ inline float3 tonemapAces(float3 c, float exposure) {
    c = fmin3(c * (exposure * 1.4f), f3(48.f, 48.f, 48.f));
    // ACES (AP0) -> AP1
    float r = 1.0498110175f * c.x - 0.4959030231f * c.y;
    float g = 1.3733130458f * c.y;
    float b = -0.0000974845f * c.x + 0.0982400361f * c.y + 0.9912520182f * c.z;
    float3 a = smoothRRT(f3(r, g, b));
    // desaturation toward luminance (0.93)
    float lum = 0.2126f * a.x + 0.7152f * a.y + 0.0722f * a.z;
    a = lerp3(f3(lum, lum, lum), a, 0.93f);
    return f3(powf(a.x, 1.f / 2.2f), powf(a.y, 1.f / 2.2f), powf(a.z, 1.f / 2.2f));
}

// AgX minimal look (from shader/post/tonemap_agx.glsl)
__device__ inline float3 tonemapAgx(float3 c, float exposure) {
    c = fmax3(c * exposure, f3(0.f, 0.f, 0.f));
    c = fmin3(c, f3(48.f, 48.f, 48.f));
    float r = 0.842479f * c.x + 0.078328f * c.y + 0.008922f * c.z;
    float g = 0.042516f * c.x + 0.878968f * c.y + 0.065161f * c.z;
    float b = 0.005125f * c.x + 0.042754f * c.y + 0.925917f * c.z;
    float3 m = smoothRRT(f3(r, g, b));
    return f3(powf(m.x, 2.2f), powf(m.y, 2.2f), powf(m.z, 2.2f));
}

// curve: 0 reinhard (original), 1 aces, 2 agx. Output is display (sRGB) space.
__device__ inline float3 tonemap(float3 c, float exposure, float contrast,
                                 int curve) {
    c = fmin3(c, f3(48.f, 48.f, 48.f));
    float3 t;
    if (curve == 1)      t = tonemapAces(c, exposure);
    else if (curve == 2) t = tonemapAgx(c, exposure);
    else {
        t = f3(powf(1.f - expf(-c.x * exposure), 1.f / 2.2f),
               powf(1.f - expf(-c.y * exposure), 1.f / 2.2f),
               powf(1.f - expf(-c.z * exposure), 1.f / 2.2f));
    }
    // contrast > 1 deepens shadows (shadow strength), < 1 lifts them
    return f3(powf(t.x, contrast), powf(t.y, contrast), powf(t.z, contrast));
}

// ------------------------------------------------------------- kernel
__global__ void renderKernel(CamParams cam, WorldGPU w, float3* accum,
                             float3* albedoAccum, float3* normalAccum,
                             float* depthOut) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int ly = blockIdx.y * blockDim.y + threadIdx.y; // tile-local row
    if (px >= cam.width || ly >= cam.tileH) return;
    int py = cam.tileY0 + ly; // absolute frame row (ray gen + RNG stay global)

    int spp = max(cam.spp, 1);
    SkyParams sky = makeSky(cam.dayTime);
    sky.originX = cam.originX;
    sky.originY = cam.originY;
    sky.originZ = cam.originZ;

    RenderOpts opts;
    opts.bounces      = cam.bounces;
    opts.shadows      = cam.shadows;
    opts.gi           = cam.gi;
    opts.ao           = cam.ao;
    opts.cloudQuality = cam.cloudQuality;
    opts.cloudDensity = cam.cloudDensity;
    opts.windSpeed    = cam.windSpeed;

    uint32_t base;
    if (cam.rngSeed) {
        // fixed seed: deterministic for a given (seed, frame, pixel)
        base = cam.rngSeed * 747796405u +
               (uint32_t)(py * cam.width + px) * 2654435761u +
               cam.frame * 40503u + 277803737u;
    } else {
        base = (uint32_t)(py * cam.width + px) * 747796405u +
               cam.frame * 2891336453u + 277803737u;
    }
    float3 Lsum = f3(0, 0, 0), Asum = f3(0, 0, 0), Nsum = f3(0, 0, 0);
    float dMin = 1e30f; // nearest primary-hit view-space depth (occlusion map)
    for (int s = 0; s < spp; ++s) {
        uint32_t seed = base + s * 2246822519u;
        float jx = rnd(seed) - 0.5f, jy = rnd(seed) - 0.5f;
        float u = ((px + 0.5f + jx) / (float)cam.width  * 2.f - 1.f) *
                  cam.tanHalfFov * cam.aspect;
        float v = (1.f - (py + 0.5f + jy) / (float)cam.height * 2.f) * cam.tanHalfFov;
        Ray ray{ cam.pos, norm3(cam.fwd + cam.right * u + cam.up * v) };
        float3 alb = f3(0, 0, 0), nrm = f3(0, 0, 0);
        float pT = -1.f;
        Lsum += tracePath(w, ray, seed, sky, opts, alb, nrm, pT);
        Asum += alb;
        Nsum += nrm;
        if (pT > 0.f) {
            float d = pT * dot3(ray.d, cam.fwd); // view-space |z| of the hit
            if (d < dMin) dMin = d;
        }
    }
    float inv = 1.f / (float)spp;
    float blend = cam.blend;
    int idx = ly * cam.width + px; // accumulation buffers are tile-local
    accum[idx]       = accum[idx]       * (1.f - blend) + Lsum * inv * blend;
    albedoAccum[idx] = albedoAccum[idx] * (1.f - blend) + Asum * inv * blend;
    normalAccum[idx] = normalAccum[idx] * (1.f - blend) + Nsum * inv * blend;

    // per-pixel depth for the GL particle-occlusion pass (rows bottom-first,
    // matching the glDrawPixels layout); 1 = no solid surface (sky)
    float depthVal = 1.f;
    if (dMin < 1e30f) {
        const float n = GL_NEAR, f = GL_FAR;
        float A = (f + n) / (n - f);
        float B = 2.f * f * n / (n - f);
        depthVal = 0.5f * (1.f - A + B / dMin);
        depthVal = clampf(depthVal, 0.f, 1.f);
    }
    depthOut[((cam.height - 1 - py) * cam.width + px)] = depthVal;
}

// ATrous edge-aware filter weight from color (clamped), normal and albedo
// distance. All features are kept bounded so the sigma is scale-independent.
// Zero normals (sky / unlit pixels) skip the normal term so that sky noise
// (volumetric clouds) gets smoothed; a zero/nonzero pair is an edge.
__device__ inline float atrousW(float3 c0, float3 c1, float3 n0, float3 n1,
                                float3 a0, float3 a1, float strength) {
    float sc = 0.08f * strength;
    float3 q0 = fmin3(c0, f3(1.f, 1.f, 1.f)), q1 = fmin3(c1, f3(1.f, 1.f, 1.f));
    float w = expf(-dot3(q0 - q1, q0 - q1) / (sc * sc));
    float n0l = len3(n0), n1l = len3(n1);
    if (n0l > 1e-6f && n1l > 1e-6f)
        w *= expf(-(1.f - dot3(n0 / n0l, n1 / n1l)) * 40.f);
    else if (n0l > 1e-6f || n1l > 1e-6f)
        w *= 1e-4f; // sky/object boundary: keep the edge
    float sa = 0.04f * strength;
    w *= expf(-dot3(a0 - a1, a0 - a1) / (sa * sa));
    return w;
}

// one ATrous iteration: reads src, writes dst (or the final tonemapped fb).
__global__ void denoiseKernel(CamParams cam, const float3* src,
                              const float3* albedoAccum, const float3* normalAccum,
                              float3* dst, uchar4* fb, int dilation) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int ly = blockIdx.y * blockDim.y + threadIdx.y; // tile-local row
    if (px >= cam.width || ly >= cam.tileH) return;

    int idx = ly * cam.width + px; // feature buffers are tile-local
    float3 c = src[idx];
    float3 a = albedoAccum[idx];
    float3 n = normalAccum[idx];

    float3 sum = f3(0, 0, 0);
    float wt = 0.f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int x = px + dx * dilation;
            int y = ly + dy * dilation;
            if (x < 0) x = 0; else if (x >= cam.width)  x = cam.width - 1;
            if (y < 0) y = 0; else if (y >= cam.tileH)  y = cam.tileH - 1;
            int i = y * cam.width + x;
            float w = atrousW(c, src[i], n, normalAccum[i], a, albedoAccum[i],
                              cam.denoiseStrength);
            sum += src[i] * w;
            wt += w;
        }
    }
    float3 out = sum / wt;
    if (fb) {
        float3 tc = tonemap(out, cam.exposure, cam.contrast, cam.tonemapCurve);
        // fb is full-frame sized (absolute row), so the host can copy each
        // device's owned rows straight out with one contiguous memcpy
        int fi = (cam.tileY0 + ly) * cam.width + px;
        fb[fi] = make_uchar4((unsigned char)(clampf(tc.x, 0, 1) * 255.f),
                             (unsigned char)(clampf(tc.y, 0, 1) * 255.f),
                             (unsigned char)(clampf(tc.z, 0, 1) * 255.f), 255);
    } else {
        dst[idx] = out;
    }
}

// ------------------------------------------------------------- host state
// Multi-GPU split-frame rendering: the frame is cut horizontally between the
// active devices (strategy: single GPU0 / single GPU1 / dual). Each device
// renders a row band [tileY0, tileY0+tileH) of the full frame, with an
// TILE_OVL-row halo into the neighbour's band so the ATrous denoiser sees
// the same pixels it would see in single-GPU mode (seam-free). Only the
// "owned" rows [ownY0, ownY1) are copied back; together they partition the
// frame. Every device keeps a FULL mirror of the world buffers.
int       g_w = 0, g_h = 0;
uchar4*   g_hostfb = nullptr;      // pinned host framebuffer (full frame)
float*    g_hostDepth = nullptr;   // pinned host copy of the depth map
constexpr int TILE_OVL = 8;        // max ATrous dilation = denoise halo

struct DevCtx {
    int       id = -1;             // CUDA device index
    // frame buffers: fb/depth are full-frame sized (absolute row indexing in
    // the kernels); the accum/feature buffers are tile-local
    uchar4*   fb = nullptr;
    float*    depth = nullptr;
    float3*   accum = nullptr;
    float3*   albedo = nullptr;
    float3*   normal = nullptr;
    float3*   scrA = nullptr;
    float3*   scrB = nullptr;
    // full world mirror
    uint8_t*  large = nullptr;
    int32_t*  subdiv = nullptr;
    uint8_t*  subpool = nullptr;
    SphereObj* spheres = nullptr;
    int       numSpheres = 0;
    // per-voxel texture table (RGBA8, one file per texture material)
    uchar4*   texData = nullptr;
    int*      texOffset = nullptr;   // MAX_TEX + 1 entries
    int*      texSize = nullptr;     // MAX_TEX entries
    int       texCount = 0;
    size_t    texDataCap = 0;        // pixels allocated for texData
    int       cX = 32, cY = 32, cZ = 32; // window size in chunks (runtime)
    size_t    worldCap = 0;        // cells the world buffers can hold
    // split geometry (absolute frame rows)
    int       tileY0 = 0, tileH = 0;
    int       ownY0 = 0, ownY1 = 0;
};
DevCtx    g_devs[2];
int       g_ndev = 1;
int       g_gpuMode = 0;           // requested strategy (0/1/2)
int       g_gpuModeEff = 0;        // effective strategy in use
float     g_gpuSplit = 0.5f;       // dual: row fraction rendered by GPU0
int       g_gpuCount = -1;         // cached device probe
char      g_gpuNames[2][256];      // cached device names
float     g_traceDist = 256.f;     // GPU ray budget (blocks)

#define CUDA_CHECK(x)                                                          \
    do { cudaError_t e = (x);                                                  \
         if (e != cudaSuccess) {                                               \
             fprintf(stderr, "CUDA error %s at %s:%d\n",                       \
                     cudaGetErrorString(e), __FILE__, __LINE__);               \
             return false; } } while (0)

bool devAllocFrame(DevCtx& d, int w, int h) {
    cudaSetDevice(d.id);
    CUDA_CHECK(cudaMalloc(&d.fb,    (size_t)w * h * sizeof(uchar4))); // full
    CUDA_CHECK(cudaMalloc(&d.depth, (size_t)w * h * sizeof(float)));  // full
    size_t tile = (size_t)w * d.tileH;                                // local
    CUDA_CHECK(cudaMalloc(&d.accum,  tile * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d.albedo, tile * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d.normal, tile * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d.scrA,   tile * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d.scrB,   tile * sizeof(float3)));
    CUDA_CHECK(cudaMemset(d.accum,  0, tile * sizeof(float3)));
    CUDA_CHECK(cudaMemset(d.albedo, 0, tile * sizeof(float3)));
    CUDA_CHECK(cudaMemset(d.normal, 0, tile * sizeof(float3)));
    return true;
}

void devFreeFrame(DevCtx& d) {
    if (d.id < 0) return;
    cudaSetDevice(d.id);
    cudaFree(d.fb); cudaFree(d.depth);
    cudaFree(d.accum); cudaFree(d.albedo); cudaFree(d.normal);
    cudaFree(d.scrA); cudaFree(d.scrB);
    d.fb = nullptr; d.depth = nullptr; d.accum = nullptr;
    d.albedo = nullptr; d.normal = nullptr; d.scrA = nullptr; d.scrB = nullptr;
}

// world buffers start at the default 32-chunk window and GROW on demand:
// a 128-chunk cubic window needs ~5 GB per device, so it is only allocated
// when actually selected
constexpr size_t INITIAL_WORLD_CELLS = (size_t)32 * 32 * 32 * CHUNK_CELLS;

bool devAllocWorld(DevCtx& d) {
    cudaSetDevice(d.id);
    CUDA_CHECK(cudaMalloc(&d.large,  INITIAL_WORLD_CELLS));
    CUDA_CHECK(cudaMalloc(&d.subdiv, INITIAL_WORLD_CELLS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d.subpool, (size_t)MAX_SUBDIV * SUB_CELLS));
    CUDA_CHECK(cudaMalloc(&d.spheres, MAX_SPHERES * sizeof(SphereObj)));
    CUDA_CHECK(cudaMalloc(&d.texOffset, (MAX_TEX + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d.texSize, MAX_TEX * sizeof(int)));
    CUDA_CHECK(cudaMemset(d.large,  0, INITIAL_WORLD_CELLS));
    CUDA_CHECK(cudaMemset(d.subdiv, 0xFF,
                          INITIAL_WORLD_CELLS * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d.subpool, 0, (size_t)MAX_SUBDIV * SUB_CELLS));
    CUDA_CHECK(cudaMemset(d.texOffset, 0, (MAX_TEX + 1) * sizeof(int)));
    d.numSpheres = 0;
    d.texCount = 0;
    d.texDataCap = 0;
    d.worldCap = INITIAL_WORLD_CELLS;
    return true;
}

// grow the per-cell buffers (large + subdiv) to `cells`. On failure the old
// buffers/window dims stay valid and false is returned (the device keeps
// rendering the previous, smaller window).
bool devGrowWorld(DevCtx& d, size_t cells) {
    if (cells <= d.worldCap) return true;
    cudaSetDevice(d.id);
    uint8_t* nl = nullptr;
    int32_t* ns = nullptr;
    if (cudaMalloc(&nl, cells) != cudaSuccess ||
        cudaMalloc(&ns, cells * sizeof(int32_t)) != cudaSuccess) {
        cudaGetLastError(); // clear the sticky error
        cudaFree(nl); cudaFree(ns);
        fprintf(stderr, "rt: not enough VRAM for a %zu-cell window\n", cells);
        return false;
    }
    cudaMemset(nl, 0, cells);
    cudaMemset(ns, 0xFF, cells * sizeof(int32_t));
    cudaFree(d.large); cudaFree(d.subdiv);
    d.large = nl; d.subdiv = ns;
    d.worldCap = cells;
    return true;
}

void devFreeWorld(DevCtx& d) {
    if (d.id < 0) return;
    cudaSetDevice(d.id);
    cudaFree(d.large); cudaFree(d.subdiv); cudaFree(d.subpool);
    cudaFree(d.spheres);
    cudaFree(d.texData); cudaFree(d.texOffset); cudaFree(d.texSize);
    d.large = nullptr; d.subdiv = nullptr; d.subpool = nullptr;
    d.spheres = nullptr; d.numSpheres = 0; d.worldCap = 0;
    d.texData = nullptr; d.texOffset = nullptr; d.texSize = nullptr;
    d.texCount = 0; d.texDataCap = 0;
}

// split the frame rows between the active devices (with halo overlap)
void layoutTiles() {
    if (g_ndev < 2) {
        g_devs[0].tileY0 = 0; g_devs[0].tileH = g_h;
        g_devs[0].ownY0 = 0;  g_devs[0].ownY1 = g_h;
        return;
    }
    int S = (int)(g_h * g_gpuSplit);
    if (S < 8) S = 8;
    if (S > g_h - 8) S = g_h - 8;
    DevCtx& a = g_devs[0]; // top band, owns [0, S)
    a.tileY0 = 0;
    a.tileH  = (S + TILE_OVL < g_h) ? S + TILE_OVL : g_h;
    a.ownY0  = 0; a.ownY1 = S;
    DevCtx& b = g_devs[1]; // bottom band, owns [S, g_h)
    b.tileY0 = (S - TILE_OVL > 0) ? S - TILE_OVL : 0;
    b.tileH  = g_h - b.tileY0;
    b.ownY0  = S; b.ownY1 = g_h;
}

int effectiveGpuMode(int mode) {
    if (rt_gpu_count() < 2 && mode > 0) return 0;
    return mode;
}

// free + reallocate every per-device buffer for the requested strategy.
// World contents are lost: the caller must re-upload afterwards.
bool configureDevices() {
    for (int i = 0; i < 2; ++i) {
        devFreeFrame(g_devs[i]);
        devFreeWorld(g_devs[i]);
    }
    int eff = effectiveGpuMode(g_gpuMode);
    g_devs[0].id = (eff == 1) ? 1 : 0;
    g_devs[1].id = 1;
    g_ndev = (eff == 2) ? 2 : 1;
    layoutTiles();
    for (int i = 0; i < g_ndev; ++i) {
        if (!devAllocFrame(g_devs[i], g_w, g_h) || !devAllocWorld(g_devs[i])) {
            // degrade gracefully to single GPU0
            for (int k = 0; k < 2; ++k) {
                devFreeFrame(g_devs[k]);
                devFreeWorld(g_devs[k]);
            }
            g_devs[0].id = 0; g_ndev = 1;
            layoutTiles();
            g_gpuModeEff = 0;
            if (!devAllocFrame(g_devs[0], g_w, g_h)) return false;
            return devAllocWorld(g_devs[0]);
        }
    }
    g_gpuModeEff = eff;
    return true;
}

} // namespace

// ------------------------------------------------------------------ host API
int rt_gpu_count() {
    if (g_gpuCount < 0) {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) n = 0;
        g_gpuCount = n > 2 ? 2 : n; // this renderer uses at most two devices
    }
    return g_gpuCount;
}

const char* rt_gpu_name(int i) {
    if (i < 0 || i >= rt_gpu_count()) return "";
    if (!g_gpuNames[i][0]) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) return "";
        snprintf(g_gpuNames[i], sizeof(g_gpuNames[i]), "%s", prop.name);
    }
    return g_gpuNames[i];
}

int rt_gpu_mode() { return g_gpuModeEff; }

int rt_apply_gpu_config(int mode, float split) {
    if (split < 0.25f) split = 0.25f;
    if (split > 0.75f) split = 0.75f;
    g_gpuMode = mode;
    g_gpuSplit = split;
    g_gpuModeEff = effectiveGpuMode(mode);
    if (g_hostfb) configureDevices(); // live: realloc; caller re-uploads world
    return g_gpuModeEff;
}

bool rt_init(int w, int h) {
    g_w = w; g_h = h;
    CUDA_CHECK(cudaMallocHost(&g_hostfb, (size_t)w * h * sizeof(uchar4)));
    CUDA_CHECK(cudaMallocHost(&g_hostDepth, (size_t)w * h * sizeof(float)));
    return configureDevices();
}

bool rt_resize(int w, int h) {
    if (w == g_w && h == g_h) return true;
    for (int i = 0; i < 2; ++i) devFreeFrame(g_devs[i]);
    cudaFreeHost(g_hostfb); cudaFreeHost(g_hostDepth);
    g_hostfb = nullptr; g_hostDepth = nullptr;
    g_w = w; g_h = h;
    layoutTiles(); // world buffers stay valid: no re-upload needed
    CUDA_CHECK(cudaMallocHost(&g_hostfb, (size_t)w * h * sizeof(uchar4)));
    CUDA_CHECK(cudaMallocHost(&g_hostDepth, (size_t)w * h * sizeof(float)));
    for (int i = 0; i < g_ndev; ++i)
        if (!devAllocFrame(g_devs[i], w, h)) return false;
    return true;
}

void rt_shutdown() {
    for (int i = 0; i < 2; ++i) {
        devFreeFrame(g_devs[i]);
        devFreeWorld(g_devs[i]);
    }
    cudaFreeHost(g_hostfb); cudaFreeHost(g_hostDepth);
    g_hostfb = nullptr; g_hostDepth = nullptr;
}

void rt_upload_world(const uint8_t* large, const int32_t* subdivIdx,
                      const uint8_t* subpool, int chunksX, int chunksY,
                      int chunksZ, int poolSlots) {
    size_t cells = (size_t)chunksX * chunksY * chunksZ * CHUNK_CELLS;
    for (int i = 0; i < g_ndev; ++i) { // broadcast the full window mirror
        DevCtx& d = g_devs[i];
        if (!devGrowWorld(d, cells))
            continue; // out of VRAM: this device keeps its previous window
        cudaSetDevice(d.id);
        d.cX = chunksX; d.cY = chunksY; d.cZ = chunksZ;
        cudaMemcpy(d.large, large, cells, cudaMemcpyHostToDevice);
        cudaMemcpy(d.subdiv, subdivIdx, cells * sizeof(int32_t),
                   cudaMemcpyHostToDevice);
        if (poolSlots > 0)
            cudaMemcpy(d.subpool, subpool, (size_t)poolSlots * SUB_CELLS,
                       cudaMemcpyHostToDevice);
    }
}

void rt_set_trace_dist(float d) { g_traceDist = d; }

void rt_upload_chunk(int chunkIdx, const uint8_t* cells,
                      const int32_t* subdivIdx) {
    for (int i = 0; i < g_ndev; ++i) {
        DevCtx& d = g_devs[i];
        // the device may hold a smaller window than the host (VRAM limit)
        if ((size_t)(chunkIdx + 1) * CHUNK_CELLS > d.worldCap) continue;
        cudaSetDevice(d.id);
        cudaMemcpy(d.large + (size_t)chunkIdx * CHUNK_CELLS, cells,
                   CHUNK_CELLS, cudaMemcpyHostToDevice);
        cudaMemcpy(d.subdiv + (size_t)chunkIdx * CHUNK_CELLS, subdivIdx,
                   CHUNK_CELLS * sizeof(int32_t), cudaMemcpyHostToDevice);
    }
}

void rt_upload_pool_slot(int slot, const uint8_t* data) {
    for (int i = 0; i < g_ndev; ++i) {
        DevCtx& d = g_devs[i];
        cudaSetDevice(d.id);
        cudaMemcpy(d.subpool + (size_t)slot * SUB_CELLS, data, SUB_CELLS,
                   cudaMemcpyHostToDevice);
    }
}

void rt_upload_spheres(const SphereObj* s, int n) {
    for (int i = 0; i < g_ndev; ++i) {
        DevCtx& d = g_devs[i];
        cudaSetDevice(d.id);
        d.numSpheres = n < MAX_SPHERES ? n : MAX_SPHERES;
        if (d.numSpheres > 0)
            cudaMemcpy(d.spheres, s, d.numSpheres * sizeof(SphereObj),
                       cudaMemcpyHostToDevice);
    }
}

void rt_upload_textures(const unsigned char* data, const int* offset,
                        const int* size, int count) {
    if (count > MAX_TEX) count = MAX_TEX;
    size_t pixels = (count > 0) ? (size_t)offset[count] : 0;
    for (int i = 0; i < g_ndev; ++i) {
        DevCtx& d = g_devs[i];
        cudaSetDevice(d.id);
        if (pixels > d.texDataCap) {
            cudaFree(d.texData);
            d.texData = nullptr;
            d.texDataCap = 0;
            if (cudaMalloc(&d.texData, pixels * sizeof(uchar4)) != cudaSuccess) {
                d.texData = nullptr;
                d.texCount = 0;
                continue;
            }
            d.texDataCap = pixels;
        }
        if (pixels > 0 && d.texData)
            cudaMemcpy(d.texData, data, pixels * sizeof(uchar4),
                       cudaMemcpyHostToDevice);
        cudaMemcpy(d.texOffset, offset, (count + 1) * sizeof(int),
                   cudaMemcpyHostToDevice);
        if (count > 0)
            cudaMemcpy(d.texSize, size, count * sizeof(int),
                       cudaMemcpyHostToDevice);
        d.texCount = count;
    }
}

void rt_render(const CamParams& cam) {
    dim3 block(16, 16);
    // queue each device's band (kernels + async readback), then sync all:
    // the two GPUs run concurrently
    for (int i = 0; i < g_ndev; ++i) {
        DevCtx& d = g_devs[i];
        cudaSetDevice(d.id);
        CamParams c = cam;
        c.tileY0 = d.tileY0;
        c.tileH  = d.tileH;
        WorldGPU w;
        w.large      = d.large;
        w.subdivIdx  = d.subdiv;
        w.subpool    = d.subpool;
        w.spheres    = d.spheres;
        w.numSpheres = d.numSpheres;
        w.texData    = d.texData;
        w.texOffset  = d.texOffset;
        w.texSize    = d.texSize;
        w.texCount   = d.texCount;
        w.cX = d.cX; w.cY = d.cY; w.cZ = d.cZ;
        w.traceDist  = g_traceDist;
        dim3 grid((g_w + 15) / 16, (d.tileH + 15) / 16);
        renderKernel<<<grid, block>>>(c, w, d.accum, d.albedo, d.normal,
                                      d.depth);
        // ATrous denoise: denoise_radius progressive iterations (ping-pong),
        // final writes fb. dilation 0 collapses every tap to the center pixel,
        // so denoiseRadius 0 is just a tonemap of the raw accumulated buffer.
        int iters = c.denoise ? c.denoiseRadius : 0;
        if (iters < 0) iters = 0;
        if (iters > 4) iters = 4;
        const int dils[4] = { 1, 2, 4, 8 };
        float3* src = d.accum;
        float3* pingA = d.scrA;
        float3* pingB = d.scrB;
        for (int k = 0; k < iters; ++k) {
            bool last = (k == iters - 1);
            denoiseKernel<<<grid, block>>>(c, src, d.albedo, d.normal,
                                           last ? nullptr : pingA,
                                           last ? d.fb : nullptr, dils[k]);
            if (!last) {
                src = pingA;
                float3* tmp = pingA; pingA = pingB; pingB = tmp;
            }
        }
        if (iters == 0)
            denoiseKernel<<<grid, block>>>(c, d.accum, d.albedo, d.normal,
                                           nullptr, d.fb, 0);
        // copy out only the owned rows (absolute offsets into the full frame)
        cudaMemcpyAsync(g_hostfb + (size_t)d.ownY0 * g_w,
                        d.fb + (size_t)d.ownY0 * g_w,
                        (size_t)(d.ownY1 - d.ownY0) * g_w * sizeof(uchar4),
                        cudaMemcpyDeviceToHost);
        // depth rows are bottom-first: [ownY0,ownY1) maps to [g_h-ownY1, ...)
        int dr0 = g_h - d.ownY1;
        cudaMemcpyAsync(g_hostDepth + (size_t)dr0 * g_w,
                        d.depth + (size_t)dr0 * g_w,
                        (size_t)(d.ownY1 - d.ownY0) * g_w * sizeof(float),
                        cudaMemcpyDeviceToHost);
    }
    for (int i = 0; i < g_ndev; ++i) {
        cudaSetDevice(g_devs[i].id);
        cudaDeviceSynchronize();
    }
}

const unsigned char* rt_pixels() { return (const unsigned char*)g_hostfb; }
const float*         rt_depth()  { return g_hostDepth; }
int rt_width()  { return g_w; }
int rt_height() { return g_h; }

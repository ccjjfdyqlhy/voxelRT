// OptiX device programs for the hardware ray tracing backend.
//
// Full path tracing shares render_device.cuh with the CUDA backend. Only
// nearest-hit intersection changes: triangle BLAS and sphere GAS use RT
// traversal; distant coarse chunks use the common LOD traversal. Accumulation,
// materials, clouds, denoising and presentation use the same pipeline.
//
// Compiled separately to PTX (see CMakeLists.txt) and loaded at runtime via
// optixModuleCreateFromPTX.

#include <optix.h>
#include <optix_device.h>
#include <cuda_runtime.h>

#include "renderer.h"

// ------------------------------------------------------------------ payload
// 4 payload words, packed:
//   w0: bits 0-1   hit type (0 miss, 1 voxel, 2 sphere)
//       bits 2-4   voxel normal code (axis<<1)|sign
//       bits 8-15  material
//       bits 16-25 sphere index (sphere hits)
//   w1: t (float bits)
//   w2: u (float bits)  (voxel texture UV)
//   w3: v (float bits)
constexpr unsigned HIT_NONE = 0u, HIT_VOXEL = 1u, HIT_SPHERE = 2u;

// ------------------------------------------------------------------ params
// RtParams layout lives in renderer.h (shared with the host). The device
// symbol is "launchParams" (pipelineLaunchParamsVariableName).
extern "C" {
__constant__ __align__(16) unsigned char launchParams[sizeof(RtParams)];
}
#define params (*reinterpret_cast<const RtParams*>(launchParams))
#define VOXELRT_OPTIX_DEVICE 1
#include "render_device.cuh"

// SBT record data for one chunk mesh (filled by the host)
struct VoxelHitRecord {
    const float3*   verts;
    const float2*   uv;
    const uint32_t* idx;
    const uint8_t*  mat;
    const uint32_t* normal;
};

extern "C" __global__ void __raygen__renderFrame() {
    // OptiX raygen programs may not use shared memory / __syncthreads, so the
    // sky is built per launch index here. The DDA kernel computes it per
    // block instead (see renderKernel in renderer.cu).
    uint3 p=optixGetLaunchIndex();
    SkyParams sky=makeSky(params.cam.dayTime,params.cam.atmo,params.cam.overcast,
                          params.cam.pos.y+params.cam.originY);
    sky.animTime=params.cam.animTime;
    sky.windTime=params.cam.windTime;
    sky.originX=params.cam.originX;
    sky.originY=params.cam.originY;
    sky.originZ=params.cam.originZ;
    renderPixel(params.cam,params.world,(int)p.x,(int)p.y,
                params.accum,params.accumVar,params.albedo,params.normal,
                params.depth,sky);
}

// voxel surfaces: built-in triangle intersection, closest hit writes payload
extern "C" __global__ void __closesthit__voxel() {
    const VoxelHitRecord& rec =
        *(const VoxelHitRecord*)optixGetSbtDataPointer();
    const unsigned tri = optixGetPrimitiveIndex();
    const float2 bc = optixGetTriangleBarycentrics();

    uint32_t w1 = __float_as_uint(optixGetRayTmax());
    uint8_t  m  = rec.mat[tri];
    uint32_t n  = rec.normal[tri];
    // interpolate the vertex UVs
    const uint32_t i0 = rec.idx[tri * 3 + 0];
    const uint32_t i1 = rec.idx[tri * 3 + 1];
    const uint32_t i2 = rec.idx[tri * 3 + 2];
    const float w = 1.f - bc.x - bc.y;
    float2 uv = rec.uv[i0] * w + rec.uv[i1] * bc.x + rec.uv[i2] * bc.y;
    uint32_t w0 = HIT_VOXEL | ((n & 7u) << 2) | ((uint32_t)m << 8);
    optixSetPayload_0(w0);
    optixSetPayload_1(w1);
    optixSetPayload_2(__float_as_uint(uv.x));
    optixSetPayload_3(__float_as_uint(uv.y));
}

// spheres: analytic intersection in a custom AABB primitive
extern "C" __global__ void __intersection__sphere() {
    if (params.numSpheres == 0) return;
    const unsigned idx = optixGetPrimitiveIndex();
    const SphereObj s = params.spheres[min(idx, params.numSpheres - 1u)];
    const float3 o = optixGetWorldRayOrigin();
    const float3 d = optixGetWorldRayDirection();
    const float3 c = f3(s.x, s.y, s.z);
    const float3 oc = o - c;
    const float b = dot3(oc, d);
    const float cc = dot3(oc, oc) - s.r * s.r;
    const float disc = b * b - cc;
    if (disc < 0.f) return;
    float sd = sqrtf(disc);
    float t = -b - sd;
    if (t < 1e-4f) t = -b + sd;
    if (t < 1e-4f) return;
    optixReportIntersection(t,1);
}

extern "C" __global__ void __closesthit__sphere() {
    if (params.numSpheres == 0) { optixSetPayload_0(HIT_NONE); return; }
    const unsigned idx = optixGetPrimitiveIndex();
    const float t = optixGetRayTmax();
    const SphereObj s = params.spheres[min(idx, params.numSpheres - 1u)];
    uint32_t w0 = HIT_SPHERE | ((uint32_t)s.mat << 8) | (idx & 0x3FFu) << 16;
    optixSetPayload_0(w0);
    optixSetPayload_1(__float_as_uint(t));
    optixSetPayload_2(0);
    optixSetPayload_3(0);
}

extern "C" __global__ void __miss__radiance() {
    optixSetPayload_0(HIT_NONE);
    optixSetPayload_1(__float_as_uint(1e30f));
    optixSetPayload_2(0);
    optixSetPayload_3(0);
}

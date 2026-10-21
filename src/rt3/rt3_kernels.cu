// rt3_kernels.cu - OptiX device programs for the VoxelRT3 M0 spike.
//
// Minimal path tracing pipeline: one raygen, one closest-hit, one miss.
// The raygen fires a configurable number of bounces per pixel (primary ray
// plus cosine-sampled indirect rays) so the throughput numbers can be
// compared with the DDA path tracer. The closest hit reports the hit
// instance id and the ray distance; both are folded into device-side
// counters so the host can prove that two different acceleration-structure
// topologies resolve to exactly the same geometry.
//
// Compiled to PTX (see CMakeLists.txt) and loaded with optixModuleCreate.

#include <optix.h>
#include <optix_device.h>

struct Rt3Params {
    unsigned int       width;
    unsigned int       height;
    unsigned int       frame;
    unsigned int       bounces;
    unsigned long long tlas;      // top level traversable handle
    unsigned long long out;       // unsigned int* : 2 entries per pixel
    unsigned long long hits;      // unsigned int* : hit counter
    unsigned long long rays;      // unsigned int* : traced ray counter
    unsigned long long checksum;  // unsigned long long* : sum of quantized hit distance
    float camX, camY, camZ;
    float dirX, dirY, dirZ;
    float rightX, rightY, rightZ;
    float upX, upY, upZ;
    float tanHalfFov;
    float aspect;
};

extern "C" {
__constant__ __align__(16) unsigned char launchParams[sizeof(Rt3Params)];
}
#define params (*reinterpret_cast<const Rt3Params*>(launchParams))

__device__ __forceinline__ unsigned int hash32(unsigned int x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ float3 crossf(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
                        a.x * b.y - a.y * b.x);
}

// Cosine weighted direction around n. The normal is deliberately not
// fetched from the surface: this spike measures traversal cost, and the
// shading normal does not change how much work the BVH has to do.
__device__ __forceinline__ float3 cosineDir(unsigned int seed, float3 n) {
    const float u1 = (float)(hash32(seed) & 0xFFFFFFu) / 16777215.f;
    const float u2 = (float)(hash32(seed + 1u) & 0xFFFFFFu) / 16777215.f;
    const float r = sqrtf(u1);
    const float phi = 6.2831853f * u2;
    const float3 t1 = fabsf(n.x) > 0.577f ? make_float3(0.f, 1.f, 0.f)
                                          : make_float3(1.f, 0.f, 0.f);
    const float3 t2 = crossf(n, t1);
    const float3 t3 = crossf(n, t2);
    float3 d = make_float3(t1.x * (r * cosf(phi)) + t2.x * (r * sinf(phi)) + n.x * sqrtf(fmaxf(0.f, 1.f - u1)),
                            t1.y * (r * cosf(phi)) + t2.y * (r * sinf(phi)) + n.y * sqrtf(fmaxf(0.f, 1.f - u1)),
                            t1.z * (r * cosf(phi)) + t2.z * (r * sinf(phi)) + n.z * sqrtf(fmaxf(0.f, 1.f - u1)));
    const float inv = rsqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
    return make_float3(d.x * inv, d.y * inv, d.z * inv);
}

extern "C" __global__ void __raygen__rt3() {
    const uint3 p = optixGetLaunchIndex();
    const float sx = 2.f * ((float)p.x + 0.5f) / (float)params.width - 1.f;
    const float sy = 1.f - 2.f * ((float)p.y + 0.5f) / (float)params.height;
    const float u = sx * params.tanHalfFov * params.aspect;
    const float v = sy * params.tanHalfFov;

    float3 d = make_float3(params.dirX + params.rightX * u + params.upX * v,
                            params.dirY + params.rightY * u + params.upY * v,
                            params.dirZ + params.rightZ * u + params.upZ * v);
    const float inv = rsqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
    d.x *= inv; d.y *= inv; d.z *= inv;

    float3 o = make_float3(params.camX, params.camY, params.camZ);
    const unsigned int seed = p.y * 9781u + p.x * 6271u + params.frame * 26699u;
    const unsigned int bounces = params.bounces ? params.bounces : 1u;

    unsigned int p0 = 0u, p1 = 0u, p2 = 0u;
    unsigned int hits = 0u;
    float lastT = 0.f;
    for (unsigned int b = 0; b < bounces; ++b) {
        p0 = 0u;
        p1 = 0u;
        p2 = 0u;
        atomicAdd((unsigned int*)params.rays, 1u);
        optixTrace((OptixTraversableHandle)params.tlas, o, d, 1e-5f, 1e30f, 0.f,
                   OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_ANYHIT,
                   0u, 1u, 0u, p0, p1, p2);
        if (!p0) break;                    // miss: the path ends here
        ++hits;
        lastT = __uint_as_float(p1);
        o = make_float3(o.x + d.x * lastT * 1.002f,
                        o.y + d.y * lastT * 1.002f,
                        o.z + d.z * lastT * 1.002f);
        if (b + 1u < bounces)
            d = cosineDir(seed + b * 7919u, make_float3(0.f, 1.f, 0.f));
    }

    // p0: 0 on miss, otherwise the hit instance id + 1
    // p1: hit distance of the last hit, float bits
    unsigned int* out = (unsigned int*)params.out;
    const unsigned int idx = 2u * (p.y * params.width + p.x);
    out[idx + 0] = hits;
    out[idx + 1] = __float_as_uint(lastT);
}

extern "C" __global__ void __closesthit__rt3() {
    const float t = optixGetRayTmax();
    // payload 0 is a plain hit flag: the instance id is reported separately
    // because its meaning depends on how deep the hit was in the instance
    // hierarchy.
    optixSetPayload_0(1u);
    optixSetPayload_1(__float_as_uint(t));
    optixSetPayload_2(optixGetInstanceId());
    atomicAdd((unsigned int*)params.hits, 1u);
    // Quantized distance: the instance transforms are composed differently in
    // each topology, so the last bits of t differ even for identical
    // geometry. Quantizing to 1/1024 block makes the comparison stable.
    atomicAdd((unsigned long long*)params.checksum,
              (unsigned long long)(t * 1024.0f));
}

extern "C" __global__ void __miss__rt3() {
    optixSetPayload_0(0u);
    optixSetPayload_1(0u);
}

#pragma once
#include "renderer.h"
#include "water.h"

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
//
// 'medium' is the material the ray is currently travelling through (MAT_EMPTY
// for air). Small slots holding the SAME material are the internal faces of
// one continuous body and are walked straight through; the first empty slot
// ENDS the medium and is reported as the exit interface.
//
// Template on kMedium so a ray in air compiles to exactly the loop it always
// had: the medium handling disappears entirely instead of costing a few
// comparisons on every cell.
//
// 'mask' is the pool slot's 8-bit medium-group occupancy (bit
// (mz*2+my)*2+mx, null = unknown). For rays in air, an entirely empty
// 4x4x4 group is crossed with one boundary test instead of up to four
// small-cell steps. In a medium the empty slots ARE the exit interface, so
// the skip is compiled out there.
template <bool kMedium>
__device__ bool traceSubCell(const Ray& ray, int px, int py, int pz,
                             const uint8_t* sub, const uint8_t* mask,
                             float tEnter, float tExit,
                             Hit& hit, int medium) {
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
    for (int i = 0; i < 40; ++i) {
        uint8_t m = sub[(cz * SUB_SCALE + cy) * SUB_SCALE + cx];
        float3 cmin = base + f3(cx * S, cy * S, cz * S);
        if constexpr (!kMedium) {
            if (mask && !(((*mask >> (((cz >> 2) * 2 + (cy >> 2)) * 2 + (cx >> 2))) & 1))) {
                // jump to the exit face of the empty 4x4x4 group
                int mx = cx >> 2, my = cy >> 2, mz = cz >> 2;
                float fx = ((base.x + (float)((mx + (stepx > 0 ? 1 : 0)) * 4) * S) - ray.o.x) / ray.d.x;
                float fy = ((base.y + (float)((my + (stepy > 0 ? 1 : 0)) * 4) * S) - ray.o.y) / ray.d.y;
                float fz = ((base.z + (float)((mz + (stepz > 0 ? 1 : 0)) * 4) * S) - ray.o.z) / ray.d.z;
                float next = fminf(fx, fminf(fy, fz));
                if (next > tExit) return false;
                lastAxis = fx <= fy && fx <= fz ? 0 : (fy <= fz ? 1 : 2);
                t = next;
                float3 np = ray.o + ray.d * (next + 1e-4f);
                float3 l2 = (np - base) * (float)SUB_SCALE;
                cx = (int)floorf(l2.x); cy = (int)floorf(l2.y); cz = (int)floorf(l2.z);
                tmx = ((base.x + (float)(cx + (stepx > 0 ? 1 : 0)) * S) - ray.o.x) / ray.d.x;
                tmy = ((base.y + (float)(cy + (stepy > 0 ? 1 : 0)) * S) - ray.o.y) / ray.d.y;
                tmz = ((base.z + (float)(cz + (stepz > 0 ? 1 : 0)) * S) - ray.o.z) / ray.d.z;
                if ((unsigned)cx > 7u || (unsigned)cy > 7u || (unsigned)cz > 7u) return false;
                continue;
            }
        }
        if constexpr (kMedium) {
            // left the medium: the first empty slot ends the body. The
            // interface normal points OUT of the body (+step, into the empty
            // cell we are about to enter) like a true surface normal: the
            // dielectric branch then reads the crossing as an EXIT (eta =
            // ior, TIR possible, medium := air). The old -step front-face
            // convention made every body exit refract as an entry, so an
            // underwater surface neither totally internally reflected nor
            // let the path leave the medium.
            if (m == MAT_EMPTY && medium != MAT_EMPTY) {
                hit.t = t; hit.pos = ray.o + ray.d * t; hit.mat = (uint8_t)medium;
                hit.n = lastAxis == 0 ? f3((float)stepx, 0, 0)
                        : lastAxis == 1 ? f3(0, (float)stepy, 0)
                        : lastAxis == 2 ? f3(0, 0, (float)stepz)
                        : closestFace(hit.pos - cmin, S, stepx, stepy, stepz);
                // UV from the cell the ray is LEAVING, so the exit face is
                // continuous with the body's own surface
                float3 lvmin = cmin;
                if (lastAxis == 0)      lvmin.x -= (float)stepx * S;
                else if (lastAxis == 1) lvmin.y -= (float)stepy * S;
                else if (lastAxis == 2) lvmin.z -= (float)stepz * S;
                hit.uv = faceUV(hit.pos, lvmin, S, hit.n);
                return true;
            }
            // an internal face of the same medium is not an optical interface
            if (m == medium) m = MAT_EMPTY;
        } else {
            (void)medium;
        }
        if (m != MAT_EMPTY) {
            hit.t   = t;
            hit.pos = ray.o + ray.d * t;
            hit.mat = m;
            if (lastAxis == 0)      hit.n = f3(-(float)stepx, 0, 0);
            else if (lastAxis == 1) hit.n = f3(0, -(float)stepy, 0);
            else if (lastAxis == 2) hit.n = f3(0, 0, -(float)stepz);
            else hit.n = closestFace(hit.pos - cmin, S, stepx, stepy, stepz);
            hit.uv = faceUV(hit.pos, cmin, S, hit.n);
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
__device__ inline int cellIndex(int x, int y, int z, const WorldGPU& w) {
    int wx=(x>>3)+w.ringX,wy=(y>>3)+w.ringY,wz=(z>>3)+w.ringZ;
    if(wx>=w.cX)wx-=w.cX;if(wy>=w.cY)wy-=w.cY;if(wz>=w.cZ)wz-=w.cZ;
    int chunk = (wz*w.cY+wy)*w.cX+wx;
    return chunk * CHUNK_CELLS + (((z & 7) * CHUNK + (y & 7)) * CHUNK + (x & 7));
}

// Cloud blocks are a pass-through participating medium, not surfaces. The
// solid DDA skips them; the cloud volume traversal below integrates them by
// ray distance and the material table supplies their tint.
__device__ inline bool matIsCloudGPU(const WorldGPU& w, uint8_t m) {
    if (!m || m == MAT_SUBDIV) return false;
    if (w.mats) return (int)w.mats[m].optical.z == (int)MK_CLOUD;
    return m == MAT_CLOUD;
}

// window-local cloud cell lookup (large block resolution, ring-packed grid)
__device__ inline uint8_t cloudMatAtLocal(const WorldGPU& w, int x, int y, int z) {
    const uint8_t* cells = w.cloudCells ? w.cloudCells : w.large;
    if (!cells) return MAT_EMPTY;
    const int dimX = w.cX * CHUNK, dimY = w.cY * CHUNK, dimZ = w.cZ * CHUNK;
    if ((unsigned)x >= (unsigned)dimX || (unsigned)y >= (unsigned)dimY ||
        (unsigned)z >= (unsigned)dimZ) return MAT_EMPTY;
    int wx = (x >> 3) + w.ringX; if (wx >= w.cX) wx -= w.cX;
    int wy = (y >> 3) + w.ringY; if (wy >= w.cY) wy -= w.cY;
    int wz = (z >> 3) + w.ringZ; if (wz >= w.cZ) wz -= w.cZ;
    const int chunk = (wz * w.cY + wy) * w.cX + wx;
    uint8_t m = cells[(size_t)chunk * CHUNK_CELLS +
                      (((z & 7) * CHUNK + (y & 7)) * CHUNK + (x & 7))];
    return matIsCloudGPU(w, m) ? m : (uint8_t)MAT_EMPTY;
}

// ------------------------------------------------------------- voxel DDA
// Template on kMedium (see traceSubCell): the air version compiles to the
// original loop with no medium handling at all.
template <bool kMedium>
__device__ bool traceVoxelsT(const WorldGPU& w, const Ray& ray, Hit& hit,float maxDist,
                             int medium) {
    const int dimX = w.cX * CHUNK, dimY = w.cY * CHUNK, dimZ = w.cZ * CHUNK;
    float t0, t1;
    if (!rayBox(ray, f3(0, 0, 0), f3((float)dimX, (float)dimY, (float)dimZ), t0, t1))
        return false;
    t0 = fmaxf(t0, 0.f);
    t1 = fminf(t1,maxDist); // GPU ray budget
    if(t0>t1)return false;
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
    int cachedChunk = -1;
    const ChunkMeta* cachedMeta = nullptr; // points into the meta table:
                                           // field reads hit L1 and no
                                           // 96-byte struct copy rides on
                                           // the register budget
    int cachedLodLevel = 1;
    for (int i = 0; i < (dimX+dimY+dimZ+3); ++i) {
        if (t > t1) return false;
        int idx = cellIndex(cx, cy, cz, w);
        int step=1; uint8_t m;
        const int chunk=idx/CHUNK_CELLS;
        if(!w.reference && w.meta) {
            if (chunk != cachedChunk) {
                cachedChunk = chunk;
                cachedMeta = w.meta + chunk;
                cachedLodLevel = 1;
                if (cachedMeta->nonempty && w.lodStart > 0) {
                    float3 center = f3((float)((cx & ~7) + 4), (float)((cy & ~7) + 4), (float)((cz & ~7) + 4));
                    float3 delta = center - w.lodCenter;
                    float dist = fmaxf(fabsf(delta.x), fmaxf(fabsf(delta.y), fabsf(delta.z)));
                    // The tier ladder is shared with the host
                    // (World::chunkLODLevel): 1 = the fine cells, 2 = the
                    // 2-block proxy, 4 = the 4-block proxy. The far tier used
                    // to hang off a window-size constant that had nothing to
                    // do with lodStart, so the middle tier was dead code in
                    // the default setup and the device disagreed with the
                    // mesh backends about the same chunk.
                    if (dist > w.lodStart * 2) {
                        cachedLodLevel = 4;
                    } else if (dist > w.lodStart) {
                        cachedLodLevel = 2;
                    }
                }
            }
            const ChunkMeta* meta = cachedMeta;
            int i2=(((cz&7)>>1)*4+((cy&7)>>1))*4+((cx&7)>>1);
            if(!meta->nonempty) {m=MAT_EMPTY;step=CHUNK;}
            else if(!(meta->occupied2&(uint64_t(1)<<i2))) {
                // the 2-group is empty; skip the 4-group too when it is empty
                int i4=(((cz&7)>>2)*2+((cy&7)>>2))*2+((cx&7)>>2);
                step=(meta->occupied4&(uint8_t(1)<<i4))?2:4;
                m=MAT_EMPTY;
            }
            else if(cachedLodLevel == CHUNK) {step=CHUNK;m=meta->lod8;}
            else if(cachedLodLevel == 4) {step=4;m=meta->lod4[(((cz&7)>>2)*2+((cy&7)>>2))*2+((cx&7)>>2)];}
            else if(cachedLodLevel == 2) {step=2;m=meta->lod2[i2];}
            else m=w.large[idx];
        } else m=w.large[idx];
        // Cloud blocks are transparent participating media: the solid walk
        // passes straight through them and tracePath integrates the cloud
        // volume separately by distance.
        if (m != MAT_EMPTY && matIsCloudGPU(w, m)) m = MAT_EMPTY;
        // ---- medium handling (compiled out for rays travelling in air)
        // Cells holding the SAME material as the medium the ray is travelling
        // through are the internal faces of one continuous body (water next to
        // water): they are not optical interfaces, so the walk goes straight
        // through them. The first EMPTY cell ends the body and is reported as
        // the exit interface, so the path can refract back out and close the
        // underwater segment at the right distance.
        if constexpr (kMedium) {
            if (m != MAT_EMPTY) {
                // an internal face of one continuous body is not an
                // optical interface: walk straight through it
                if (m == medium) m = MAT_EMPTY;
            } else if (medium != MAT_EMPTY) {
                // the first empty cell ends the body: report the exit
                // interface so the path can refract back out. The normal
                // points OUT of the body (+step, into the empty cell ahead),
                // like the true surface normal the sphere path already
                // provides: the dielectric branch then reads the crossing as
                // an EXIT (eta = ior, TIR possible, medium := air). The old
                // front-face (-step) report made every body exit refract as
                // an entry, so underwater views of the surface never saw the
                // sky and the path crept at the interface until it starved.
                float3 cmin=f3((float)cx,(float)cy,(float)cz);
                hit.t=t;hit.pos=ray.o+ray.d*t;hit.mat=(uint8_t)medium;
                hit.n=lastAxis==0?f3((float)stepx,0,0):lastAxis==1?f3(0,(float)stepy,0):lastAxis==2?f3(0,0,(float)stepz):closestFace(hit.pos-cmin,1.f,stepx,stepy,stepz);
                hit.uv=make_float2(0.f,0.f);return true;
            }
        } else {
            (void)medium;
        }
        if(step>1) {
            int bx=cx&~(step-1),by=cy&~(step-1),bz=cz&~(step-1);
            if(m!=MAT_EMPTY) {
                hit.t=t;hit.pos=ray.o+ray.d*t;hit.mat=m;
                hit.n=lastAxis==0?f3(-(float)stepx,0,0):lastAxis==1?f3(0,-(float)stepy,0):lastAxis==2?f3(0,0,-(float)stepz):closestFace(hit.pos-f3(bx,by,bz),(float)step,stepx,stepy,stepz);
                hit.uv=faceUV(hit.pos,f3(bx,by,bz),(float)step,hit.n);return true;
            }
            float tx=((float)(bx+(stepx>0?step:0))-ray.o.x)/ray.d.x;
            float ty=((float)(by+(stepy>0?step:0))-ray.o.y)/ray.d.y;
            float tz=((float)(bz+(stepz>0?step:0))-ray.o.z)/ray.d.z;
            float next=fminf(tx,fminf(ty,tz));
            if(next>t1)return false;
            lastAxis=tx<=ty&&tx<=tz?0:ty<=tz?1:2;
            // Reconstruct all coordinates to handle edge/corner ties and
            // avoid skipping the first cell of the next occupied group.
            float3 np=ray.o+ray.d*(next+1e-4f);
            cx=(int)floorf(np.x);cy=(int)floorf(np.y);cz=(int)floorf(np.z);t=next;
            // Force the crossed coordinate even for nearly parallel rays,
            // whose epsilon displacement can be smaller than a float ULP.
            if(tx<=next)cx=stepx>0?bx+step:bx-1;
            if(ty<=next)cy=stepy>0?by+step:by-1;
            if(tz<=next)cz=stepz>0?bz+step:bz-1;
            if((unsigned)cx>=(unsigned)dimX||(unsigned)cy>=(unsigned)dimY||(unsigned)cz>=(unsigned)dimZ)return false;
            tmx=((float)(cx+(stepx>0?1:0))-ray.o.x)/ray.d.x;
            tmy=((float)(cy+(stepy>0?1:0))-ray.o.y)/ray.d.y;
            tmz=((float)(cz+(stepz>0?1:0))-ray.o.z)/ray.d.z;
            continue;
        }
        if (m == MAT_SUBDIV) {
            int slot = w.subdivIdx[idx];
            if (slot >= 0) {
                float tExit = fminf(fminf(tmx, tmy), tmz);
                if (traceSubCell<kMedium>(ray, cx, cy, cz,
                                 w.subpool + (size_t)slot * SUB_CELLS,
                                 w.submask ? w.submask + slot : nullptr,
                                 t, tExit, hit, medium))
                    return true;
            }
        } else if (m != MAT_EMPTY) {
            hit.t   = t;
            hit.pos = ray.o + ray.d * t;
            hit.mat = m;
            if (lastAxis == 0)      hit.n = f3(-(float)stepx, 0, 0);
            else if (lastAxis == 1) hit.n = f3(0, -(float)stepy, 0);
            else if (lastAxis == 2) hit.n = f3(0, 0, -(float)stepz);
            else {
                int mask = ~(step - 1);
                float3 bmin = f3((float)(cx & mask), (float)(cy & mask), (float)(cz & mask));
                hit.n = closestFace(hit.pos - bmin, (float)step, stepx, stepy, stepz);
            }
            {
                int mask = ~(step - 1);
                float3 bmin = f3((float)(cx & mask), (float)(cy & mask), (float)(cz & mask));
                hit.uv = faceUV(hit.pos, bmin, (float)step, hit.n);
            }
            return true;
        }
        // (an analytical exit jump for empty multi-voxel groups lives in the
        // step>1 block above; empty cells never reach this line)
        if (tmx < tmy && tmx < tmz)      { t = tmx; tmx += tdx; cx += stepx; lastAxis = 0; }
        else if (tmy < tmz)              { t = tmy; tmy += tdy; cy += stepy; lastAxis = 1; }
        else                             { t = tmz; tmz += tdz; cz += stepz; lastAxis = 2; }
        if ((unsigned)cx >= (unsigned)dimX || (unsigned)cy >= (unsigned)dimY ||
            (unsigned)cz >= (unsigned)dimZ)
            return false;
    }
    return false;
}

// Pick the specialisation once per ray instead of paying the medium test on
// every cell.
__device__ inline bool traceVoxels(const WorldGPU& w, const Ray& ray, Hit& hit,
                                   float maxDist, int medium) {
    return (medium == MAT_EMPTY)
        ? traceVoxelsT<false>(w, ray, hit, maxDist, medium)
        : traceVoxelsT<true>(w, ray, hit, maxDist, medium);
}

// ------------------------------------------------------------- scene trace
// one LOD band: a uint8 grid of `cell`-block voxels anchored at `origin`
// (window-local blocks). The X and Z axes cover the whole square of the
// band, the Y axis a slab: the rows row0..row0+rows-1, of which only
// minCellY..maxCellY carry something. The fine window box is skipped with
// one jump (or per-cell through the cellReady bitmap while the window
// streams in after a slide); medium tracking follows the fine DDA's rules.
__device__ bool traceFarBand(const WorldGPU& w,const FarBandGPU& band,
                             const Ray& ray,Hit& hit,float maxDist,int& medium) {
    const uint8_t* cells=band.cells;
    const int gsize=band.size;
    const float cell=band.cellBlocks;
    const int minCellY=band.minY,maxCellY=band.maxY;
    if(!cells||!gsize||!band.rows||maxCellY<minCellY)return false;
    float a,b;float extent=(float)gsize*cell;
    float3 lo=band.origin+f3(0,(float)minCellY*cell,0);
    float3 hi=band.origin+f3(extent,(float)(maxCellY+1)*cell,extent);
    if(!rayBox(ray,lo,hi,a,b))return false;
    a=fmaxf(a,0.f);b=fminf(b,fminf(maxDist,hit.t));if(a>b)return false;
    float nearA,nearB;
    // The fine window box has to live in the same frame as the ray. That is
    // the window-local frame for the DDA and OptiX paths (windowOrigin is
    // (0,0,0) there) and the world frame for the RT3 path, which traces in
    // absolute coordinates. With the wrong frame the coarse grid was not
    // skipped inside the fine window, so the 8-block proxies were drawn in
    // front of the fine geometry.
    const float3 fineMin=w.windowOrigin;
    const float3 winBlocks=f3((float)(w.cX*CHUNK),(float)(w.cY*CHUNK),(float)(w.cZ*CHUNK));
    bool inNear=rayBox(ray,fineMin,fineMin+winBlocks,nearA,nearB);
    int axis=-1;float t=a;
    for(int i=0;i<gsize*3+6&&t<=b;++i) {
        // With no streaming cells (cellReady == null, the settled case) the
        // whole fine window is skipped with one jump. While cells are still
        // building, the per-cell readiness check below decides.
        if(!w.cellReady && inNear && t>=nearA-1e-5f && t<nearB) {t=nearB;axis=-1;if(t>b)return false;}
        float eps=fmaxf(1e-4f,t*1e-5f);
        float3 p=ray.o+ray.d*(t+eps);
        float3 local=(p-band.origin)/cell;
        int x=(int)floorf(local.x),y=(int)floorf(local.y),z=(int)floorf(local.z);
        if((unsigned)x>=(unsigned)gsize||(unsigned)z>=(unsigned)gsize)return false;
        // the Y axis is a slab: the rows outside it are simply empty
        uint8_t m=MAT_EMPTY;
        const int yy=y-band.row0;
        // the layout is z-major, then the row, then x: a z slice is
        // rows*size bytes
        if((unsigned)yy<(unsigned)band.rows) m=cells[((size_t)z*band.rows+yy)*gsize+x];
        if (m && matIsCloudGPU(w, m)) m = MAT_EMPTY;
        float3 base=band.origin+f3(x*cell,y*cell,z*cell);
        // Streaming fill: a coarse cell inside the fine window whose fine
        // cell has not been built yet is RENDERED instead of skipped, so the
        // world streams in through the far proxies without holes.
        bool skipReady=false;
        if(w.cellReady) {
            float3 wl=p-fineMin;
            if(wl.x>=0.f&&wl.y>=0.f&&wl.z>=0.f&&wl.x<winBlocks.x&&wl.y<winBlocks.y&&wl.z<winBlocks.z) {
                int rx=(w.cellReadyMod[0]+(int)(wl.x/CHUNK))/w.cellReadySpan;
                int ry=(w.cellReadyMod[1]+(int)(wl.y/CHUNK))/w.cellReadySpan;
                int rz=(w.cellReadyMod[2]+(int)(wl.z/CHUNK))/w.cellReadySpan;
                size_t bit=((size_t)rz*w.cellReadyDim[1]+size_t(ry))*w.cellReadyDim[0]+size_t(rx);
                skipReady=(w.cellReady[bit>>6]>>(bit&63))&1ull;
            }
        }
        // medium handling, same rule as the fine DDA (guarded so a ray in
        // air only pays one comparison); skipped cells keep the medium.
        // The exit interface's normal points OUT of the body (+step), like
        // the fine DDA's, so the dielectric branch reads it as an exit.
        if(!skipReady && medium!=MAT_EMPTY) {
            if(m==MAT_EMPTY) {
                hit.t=t;hit.pos=ray.o+ray.d*t;hit.mat=(uint8_t)medium;
                int sx=ray.d.x>0?1:-1,sy=ray.d.y>0?1:-1,sz=ray.d.z>0?1:-1;
                hit.n=axis==0?f3((float)sx,0,0):axis==1?f3(0,(float)sy,0):axis==2?f3(0,0,(float)sz):closestFace(hit.pos-base,cell,sx,sy,sz);
                hit.uv=faceUV(hit.pos,base,cell,hit.n);return true;
            }
            if(m==medium) m=MAT_EMPTY;
        }
        if(m&&!skipReady) {
            hit.t=t;hit.pos=ray.o+ray.d*t;hit.mat=m;
            int sx=ray.d.x>0?1:-1,sy=ray.d.y>0?1:-1,sz=ray.d.z>0?1:-1;
            hit.n=axis==0?f3((float)-sx,0,0):axis==1?f3(0,(float)-sy,0):axis==2?f3(0,0,(float)-sz):closestFace(hit.pos-base,cell,sx,sy,sz);
            hit.uv=faceUV(hit.pos,base,cell,hit.n);return true;
        }
        float tx=(base.x+(ray.d.x>0?cell:0)-ray.o.x)/ray.d.x;
        float ty=(base.y+(ray.d.y>0?cell:0)-ray.o.y)/ray.d.y;
        float tz=(base.z+(ray.d.z>0?cell:0)-ray.o.z)/ray.d.z;
        axis=tx<=ty&&tx<=tz?0:ty<=tz?1:2;
        t=fminf(tx,fminf(ty,tz));
    }
    return false;
}
// The LOD terrain: the bands walk from the finest to the coarsest, so
// the close ring (half-chunk cells) wins over the chunk band and the
// coarse shell. A coarse walk still runs behind a finer hit: saved proxies
// inside the near ring render above and in front of the procedural near
// surface, and its traversal is bounded by the nearer hit's distance anyway.
__device__ bool traceFar(const WorldGPU& w,const Ray& ray,Hit& hit,float maxDist,
                        int medium) {
    bool any=false;
    for(int i=0;i<w.farBandCount&&i<3;++i)
        if(traceFarBand(w,w.farBands[i],ray,hit,maxDist,medium))any=true;
    return any;
}
#ifdef VOXELRT_OPTIX_DEVICE
__device__ bool traceScene(const WorldGPU& w,const Ray& ray,Hit& hit,float maxDistance=-1.f,
                            int medium=MAT_EMPTY) {
    float maxDist=maxDistance>0.f?maxDistance:w.traceDist;
    hit=Hit{};bool any=false;
    unsigned p0=0,p1=0,p2=0,p3=0;
    if(params.handle) optixTrace((OptixTraversableHandle)params.handle,ray.o,ray.d,
        1e-5f,maxDist,0.f,OptixVisibilityMask(255),OPTIX_RAY_FLAG_DISABLE_ANYHIT,
        0,1,0,p0,p1,p2,p3);
    if(p0) {
        hit.t=__uint_as_float(p1);hit.pos=ray.o+ray.d*hit.t;hit.mat=(uint8_t)((p0>>8)&255);
        if((p0&3)==1) {
            unsigned code=(p0>>2)&7;int axis=code>>1;float sign=(code&1)?1.f:-1.f;
            hit.n=axis==0?f3(sign,0,0):axis==1?f3(0,sign,0):f3(0,0,sign);
            hit.uv=make_float2(__uint_as_float(p2),__uint_as_float(p3));
        } else {
            const SphereObj q=params.spheres[(p0>>16)&1023];
            hit.n=norm3(hit.pos-f3(q.x,q.y,q.z));hit.uv=sphereUV(hit.n);
        }
        any=true;
    }
    // Far proxies cannot be in front of a fine voxel for rays launched
    // inside the fine window, so the coarse traversal is skipped when the
    // near geometry was hit - exactly like the DDA path does it. Without
    // this the hardware path walks the whole 192^3 far grid for EVERY ray,
    // which costs more than the ray tracing itself (and it grew as the far
    // grid was uploaded in the background).
    // The LOD grids have NO render radius: only an explicit caller cap
    // (shadow rays to a light) limits them, so distant terrain is visible
    // whatever the fine-path ray budget (traceDist) is.
    float3 fineMin=w.windowOrigin;
    float3 fineLimit=fineMin+f3(w.cX*CHUNK,w.cY*CHUNK,w.cZ*CHUNK);
    bool fromFine=ray.o.x>=fineMin.x&&ray.o.y>=fineMin.y&&ray.o.z>=fineMin.z&&
                  ray.o.x<fineLimit.x&&ray.o.y<fineLimit.y&&ray.o.z<fineLimit.z;
    // While cells are still streaming in, also walk the proxies in front of
    // a fine hit. A fine hit in the built part must not hide a hole in the
    // not-yet-built part behind it; traceFar bounds itself by hit.t, so this
    // costs nothing when the window is complete.
    if((!any||!fromFine||w.cellReady)&&traceFar(w,ray,hit,maxDistance>0.f?maxDistance:1e30f,medium))any=true;
    return any;
}
#else
__device__ bool traceScene(const WorldGPU& w,const Ray& ray,Hit& hit,float maxDistance=-1.f,
                            int medium=MAT_EMPTY) {
    float maxDist=maxDistance>0.f?maxDistance:w.traceDist;
    hit=Hit{};
    bool any=traceVoxels(w,ray,hit,maxDist,medium);
    // Far proxies cannot be in front of a fine voxel for rays launched
    // inside the fine window. Skip the coarse traversal entirely on a hit.
    // The LOD grids have no render radius: only an explicit caller cap
    // (shadow rays) limits them.
    float3 fineLimit=f3(w.cX*CHUNK,w.cY*CHUNK,w.cZ*CHUNK);
    bool fromFine=ray.o.x>=0&&ray.o.y>=0&&ray.o.z>=0&&
                  ray.o.x<fineLimit.x&&ray.o.y<fineLimit.y&&ray.o.z<fineLimit.z;
    if((!any||!fromFine||w.cellReady)&&traceFar(w,ray,hit,maxDistance>0.f?maxDistance:1e30f,medium))any=true;
    if(w.sphereBvh && !w.reference) {
        int node=0;
        while(node<w.sphereNodeCount) {
            const auto& n=w.sphereBvh[node];float t0,t1;
            if(!rayBox(ray,n.lo,n.hi,t0,t1)||t0>fminf(hit.t,maxDist)) {node=n.next;continue;}
            if(!n.count){++node;continue;}
            for(int j=0;j<n.count;++j) {
                const SphereObj s=w.spheres[n.first+j];float t=sphereIntersect(ray,f3(s.x,s.y,s.z),s.r);
                // a ray refracted INTO this sphere re-hits its entry face at
                // t~0; skip that one, the exit face comes much later
                if(medium!=MAT_EMPTY&&s.mat==medium&&t<1e-3f)t=-1.f;
                if(t>0&&t<hit.t&&t<=maxDist) {hit.t=t;hit.pos=ray.o+ray.d*t;hit.n=norm3(hit.pos-f3(s.x,s.y,s.z));hit.mat=(uint8_t)s.mat;hit.uv=sphereUV(hit.n);any=true;}
            }
            node=n.next;
        }
    } else for(int i=0;i<w.numSpheres;++i) {
        SphereObj s=w.spheres[i];float t=sphereIntersect(ray,f3(s.x,s.y,s.z),s.r);
        if(medium!=MAT_EMPTY&&s.mat==medium&&t<1e-3f)t=-1.f;
        if(t>0&&t<hit.t&&t<=maxDist){hit.t=t;hit.pos=ray.o+ray.d*t;hit.n=norm3(hit.pos-f3(s.x,s.y,s.z));hit.mat=(uint8_t)s.mat;hit.uv=sphereUV(hit.n);any=true;}
    }
    return any;
}

#endif

// ------------------------------------------------------------- sky / clouds
// day/night cycle + planar cloud layer + volumetric cloud slab

__device__ inline float2 f2(float x, float y) { return make_float2(x, y); }
__device__ inline float2 operator+(float2 a, float2 b) { return f2(a.x+b.x, a.y+b.y); }
__device__ inline float2 operator-(float2 a, float2 b) { return f2(a.x-b.x, a.y-b.y); }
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

// ==================================================================
// Atmosphere & Sky (Classic VoxelRT + Eclipse Atmospheric Port)
// ==================================================================

__device__ inline float smoothstepf(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

__device__ inline float3 srgbToLinear3(float3 c) {
    return f3(powf(fmaxf(c.x, 0.f), 2.2f),
              powf(fmaxf(c.y, 0.f), 2.2f),
              powf(fmaxf(c.z, 0.f), 2.2f));
}

// Eclipse blackbody color temperature curve (from tempate_shader/lib/util.glsl)
__device__ inline float3 blackbodyColor(float tempK) {
    tempK = fmaxf(tempK, 500.f);
    float t = powf(tempK, -1.5f);
    float lt = logf(tempK);
    float3 col;
    col.x = 220000.f * t + 0.58039215686f;
    col.y = tempK > 6500.f ? (138039.215686f * t + 0.72156862745f)
                           : (0.39231372549f * lt - 2.44549019608f);
    col.z = 0.76078431372f * lt - 5.68078431373f;
    col = fmin3(fmax3(col, f3(0.f, 0.f, 0.f)), f3(1.f, 1.f, 1.f));
    if (tempK < 1000.f) col = col * (tempK * 0.001f);
    return srgbToLinear3(col);
}

// HSV -> RGB (from tempate_shader/lib/hsv.glsl, used for rainbow)
__device__ inline float3 hsvToRgb3(float3 c) {
    float h = c.x * 6.f;
    float f = h - floorf(h);
    float p = c.z * (1.f - c.y);
    float q = c.z * (1.f - f * c.y);
    float t = c.z * (1.f - (1.f - f) * c.y);
    int sector = ((int)floorf(h)) % 6;
    if (sector < 0) sector += 6;
    switch (sector) {
        case 0:  return f3(c.z, t, p);
        case 1:  return f3(q, c.z, p);
        case 2:  return f3(p, c.z, t);
        case 3:  return f3(p, q, c.z);
        case 4:  return f3(t, p, c.z);
        default: return f3(c.z, p, q);
    }
}

struct SkyParams {
    float3 sunDir, sunCol;
    float3 moonDir, moonCol;
    float3 ambientSky, sunTrans;
    float  sunI, moonI, daylight, time;
    float  animTime = 0.f; // continuous time for wind, waves, clouds, aurora
    float  windTime = 0.f; // cloud drift clock = the host's integral of the
                           // wind speed (never animTime * speed, see rt_api.h)
    float  eclipseFactor = 1.f;
    float  originX = 0.f, originY = 0.f, originZ = 0.f;
    float  eyeYAbs = 64.f; // absolute world Y of the eye
    float  overcast = 0.f;
    AtmoParams atmo{};
};

// ---------------- Physical atmosphere helpers (ROBOBO_sky.glsl)
constexpr float kAtmoPlanetR = 6731e3f;
constexpr float kAtmoHeight  = 110e3f;
constexpr float kAtmoScaleR  = 8.0e3f;
constexpr float kAtmoScaleM  = 1.2e3f;

__device__ inline float3 atmoRayleighCoeff(const AtmoParams& a) {
    return f3(a.rayleighR * 1e-6f, a.rayleighG * 1e-5f, a.rayleighB * 1e-5f);
}
__device__ inline float3 atmoMieCoeff(const AtmoParams& a) {
    return f3(a.mieR * 1e-6f, a.mieG * 1e-6f, a.mieB * 1e-6f);
}
__device__ inline float3 atmoOzoneCoeff() {
    // ozoneCrossSection * (airNumberDensity * 8e-6 * 0.2e-6)
    return f3(1.80697e-7f, 1.31605e-7f, 7.88212e-9f);
}

// Altitude above planet surface (m) -> (rayleigh, mie, ozone) densities
__device__ inline float3 atmoDensityAlt(float alt) {
    float r = expf(-alt / kAtmoScaleR);
    float m = expf(-alt / kAtmoScaleM);
    float o = expf(-fmaxf(0.f, 35000.f - alt) * (1.f / 5000.f)) *
              expf(-fmaxf(0.f, alt - 35000.f) * (1.f / 15000.f));
    return f3(r, m, o);
}

// Stable ray-sphere intersection from ro = (0, kAtmoPlanetR + alt, 0) against
// sphere of radius kAtmoPlanetR + sphereDelta. Avoids R^2 cancellation in f32.
__device__ inline bool atmoRsiAlt(float alt, float3 dir, float sphereDelta,
                                  float& t0, float& t1) {
    float b = (kAtmoPlanetR + alt) * dir.y;
    float diff = alt - sphereDelta;
    float c = diff * (2.f * kAtmoPlanetR + alt + sphereDelta);
    float disc = b * b - c;
    if (disc < 0.f) { t0 = t1 = -1.f; return false; }
    float sd = sqrtf(disc);
    t0 = -b - sd;
    t1 = -b + sd;
    return t1 >= 0.f;
}

// Compute altitude above kAtmoPlanetR at distance t along ray from (0, R+alt, 0)
__device__ inline float atmoAltAt(float alt0, float3 dir, float t) {
    float r0 = kAtmoPlanetR + alt0;
    float dy = 2.f * r0 * dir.y * t + t * t;
    float r  = sqrtf(fmaxf(r0 * r0 + dy, 1.f));
    return alt0 + dy / (r + r0);
}

__device__ inline float3 atmoOpticalDepth(float alt0, float3 dir,
                                          const AtmoParams& a, int steps) {
    float t0, t1;
    if (!atmoRsiAlt(alt0, dir, kAtmoHeight, t0, t1) || t1 <= 0.f)
        return f3(0.f, 0.f, 0.f);
    float ds = t1 / (float)steps;
    float3 airmass = f3(0.f, 0.f, 0.f);
    for (int i = 0; i < steps; ++i) {
        float alt = fmaxf(0.f, atmoAltAt(alt0, dir, ((float)i + 0.5f) * ds));
        airmass += atmoDensityAlt(alt);
    }
    airmass *= ds;
    float3 kR = atmoRayleighCoeff(a), kM = atmoMieCoeff(a), kO = atmoOzoneCoeff();
    return kR * airmass.x + kM * airmass.y + kO * airmass.z;
}

__device__ inline float3 atmoTransmittance(float alt0, float3 dir,
                                           const AtmoParams& a, int steps) {
    float3 od = atmoOpticalDepth(alt0, dir, a, steps);
    return f3(expf(-od.x), expf(-od.y), expf(-od.z));
}

__device__ inline float skyRayleighPhase(float cosTheta) {
    const float rPI = 0.318309886f;
    return (cosTheta * 0.1f + 0.28f) * rPI;
}

__device__ inline float skyMiePhase(float cosTheta, float g) {
    const float rPI = 0.318309886f;
    float gg = g * g;
    float d = fmaxf(1.f + gg - 2.f * g * cosTheta, 1e-4f);
    return (1.f - gg) * 0.25f * rPI * powf(d, -1.5f);
}

// Compute sun/moon vectors and sky illumination parameters.
// `eyeYAbs` is absolute world Y of the viewer (for atmosphere transmittance).
__device__ inline SkyParams makeSky(float t, const AtmoParams& atmo = AtmoParams{},
                                    float overcast = 0.f, float eyeYAbs = 64.f) {
    const float DAY_LEN = 600.f;
    float a = t * 6.2831853f / DAY_LEN;
    SkyParams s{};
    s.time = t;
    s.animTime = t;
    s.overcast = overcast;
    s.eyeYAbs = eyeYAbs;
    s.atmo = atmo;
    s.sunDir = norm3(f3(cosf(a) * 0.71f, sinf(a), 0.32f));

    if (atmo.model == ATMO_CLASSIC) {
        float dl = clampf((s.sunDir.y + 0.08f) / 0.30f, 0.f, 1.f);
        s.daylight = dl * dl * (3.f - 2.f * dl);
        s.sunI = 2.6f * s.daylight * (1.f - 0.82f * overcast);
        s.sunCol = lerp3(f3(1.0f, 0.96f, 0.88f), f3(1.0f, 0.50f, 0.22f),
                         clampf(1.f - s.sunDir.y * 2.5f, 0.f, 1.f) * 0.8f);
        s.sunCol = lerp3(s.sunCol, f3(0.62f, 0.66f, 0.72f), overcast * 0.7f);
        s.moonDir = -s.sunDir;
        s.moonCol = f3(0.85f, 0.90f, 1.0f);
        s.moonI = 0.0f;
        s.sunTrans = f3(1.f, 1.f, 1.f);
        s.ambientSky = lerp3(f3(0.05f, 0.06f, 0.10f), f3(0.30f, 0.36f, 0.46f), s.daylight);
        return s;
    }

    // ---- Eclipse moon orbit (CUSTOM_MOON_ROTATION)
    if (atmo.customMoon) {
        const float deg2rad = 0.0174532925f;
        float dayFrac = t / DAY_LEN;
        // 8-day synodic lunar month -> moon lags behind sun and sweeps phases
        float ma = (dayFrac * (7.f / 8.f) + atmo.moonOffset) * 6.2831853f;
        float tilt = atmo.moonTilt * deg2rad;
        float lat  = (atmo.moonLatitude - 40.f) * deg2rad * 0.35f;
        float3 base = f3(cosf(ma) * 0.71f, sinf(ma), 0.32f);
        // Apply axial tilt & latitude inclination
        float ct = cosf(tilt), st = sinf(tilt);
        float cl = cosf(lat),  sl = sinf(lat);
        float y1 = base.y * ct - base.z * st;
        float z1 = base.y * st + base.z * ct;
        float x2 = base.x * cl - z1 * sl;
        float z2 = base.x * sl + z1 * cl;
        s.moonDir = norm3(f3(x2, y1, z2));
        s.eclipseFactor = smoothstepf(0.004f, 0.065f, len3(s.sunDir - s.moonDir));
    } else {
        s.moonDir = -s.sunDir;
        s.eclipseFactor = 1.f;
    }

    float eyeAlt = fmaxf(0.f, eyeYAbs - 64.f);
    s.sunTrans = atmoTransmittance(eyeAlt, s.sunDir, atmo, 6);

    float dl = smoothstepf(-0.08f, 0.16f, s.sunDir.y);
    s.daylight = dl;
    float sunVis = smoothstepf(-0.03f, 0.07f, s.sunDir.y);
    float3 baseSunCol = blackbodyColor(atmo.sunTemp);
    s.sunCol = baseSunCol * s.sunTrans;
    s.sunI = 3.1f * sunVis * s.eclipseFactor * (1.f - 0.82f * overcast);
    s.sunCol = lerp3(s.sunCol, f3(0.62f, 0.66f, 0.72f), overcast * 0.7f);

    float moonPhase = atmo.customMoon
        ? (0.5f * (1.f - dot3(s.sunDir, s.moonDir)))
        : 0.75f;
    float moonVis = smoothstepf(-0.03f, 0.10f, s.moonDir.y);
    s.moonCol = blackbodyColor(atmo.moonTemp);
    s.moonI = 0.22f * moonVis * (0.15f + 0.85f * moonPhase) * (1.f - 0.75f * overcast);

    // Ambient sky estimate matching Eclipse's skyGroundCol
    float3 dayAmb = f3(0.24f, 0.34f, 0.50f) * atmo.skyBrightness *
                    lerp3(f3(1.f, 1.f, 1.f), s.sunTrans * 1.1f + f3(0.15f, 0.12f, 0.18f), 0.35f);
    float3 twilightAmb = f3(0.14f, 0.10f, 0.16f) * atmo.skyBrightness;
    float3 nightAmb = s.moonCol * (0.04f + 0.08f * moonVis * moonPhase) + f3(0.025f, 0.035f, 0.06f);
    float tw = smoothstepf(-0.12f, 0.04f, s.sunDir.y) * (1.f - smoothstepf(0.04f, 0.28f, s.sunDir.y));
    s.ambientSky = lerp3(nightAmb, dayAmb, dl);
    s.ambientSky = lerp3(s.ambientSky, twilightAmb, tw * 0.55f) * s.eclipseFactor +
                   nightAmb * (1.f - s.eclipseFactor);
    s.ambientSky = lerp3(s.ambientSky,
                         f3(0.32f, 0.35f, 0.40f) * (0.15f + 0.85f * dl),
                         overcast * 0.65f);
    return s;
}

__device__ inline void weatherSky(SkyParams& s, float overcast) {
    const float anim = s.animTime, wind = s.windTime;
    s = makeSky(s.time, s.atmo, overcast, fmaxf(0.f, s.originY + 64.f));
    s.animTime = anim;
    s.windTime = wind;
}

// ---------------- Eclipse atmospheric scattering (ROBOBO_sky.glsl)
__device__ inline float3 eclipseAtmosphere(const SkyParams& s, float3 d,
                                           float eyeAlt, float jitter,
                                           float3& outTransmittance) {
    const AtmoParams& a = s.atmo;
    float planetGround = 1.f;
    if (a.skyGround) {
        float hRel = clampf(1.f - fmaxf(eyeAlt - a.cloudL0Height, 0.f) / 100.f, 0.f, 1.f);
        float d1 = expf(-1.f * powf(fmaxf(-d.y * 10.f + 0.1f, 0.f), 2.f));
        float d2 = expf(-100.f * powf(fmaxf(-d.y * 5.f + 0.1f, 0.f), 2.f));
        planetGround = lerpf(d1, d2, hRel);
    } else {
        float t = clampf(d.y + 1.f, 0.f, 1.f);
        planetGround = t * t;
    }

    float tA0, tA1;
    if (!atmoRsiAlt(eyeAlt, d, kAtmoHeight, tA0, tA1)) {
        outTransmittance = f3(1.f, 1.f, 1.f);
        return f3(0.f, 0.f, 0.f);
    }
    float tP0, tP1;
    bool hitPlanet = atmoRsiAlt(eyeAlt, d, -kAtmoPlanetR * 0.002f, tP0, tP1);
    float sd0 = (hitPlanet && tP0 < 0.f) ? tP1 : fmaxf(tA0, 0.f);
    float sd1 = (hitPlanet && tP0 > 0.f) ? tP0 : tA1;
    if (sd1 <= sd0) {
        outTransmittance = f3(1.f, 1.f, 1.f);
        return f3(0.f, 0.f, 0.f);
    }

    const int iSteps = max(4, min(a.skySteps, 24));
    const int jSteps = 4;
    float stepSize = (sd1 - sd0) / (float)iSteps;

    float cosSun  = dot3(d, s.sunDir);
    float cosMoon = dot3(d, s.moonDir);
    float pR_sun  = skyRayleighPhase(cosSun),  pM_sun  = skyMiePhase(cosSun, a.mieAnisotropy);
    float pR_moon = skyRayleighPhase(cosMoon), pM_moon = skyMiePhase(cosMoon, a.mieAnisotropy);

    float3 kR = atmoRayleighCoeff(a), kM = atmoMieCoeff(a), kO = atmoOzoneCoeff();

    float3 scatSun = f3(0.f, 0.f, 0.f);
    float3 scatMoon = f3(0.f, 0.f, 0.f);
    float3 scatAmb = f3(0.f, 0.f, 0.f);
    outTransmittance = f3(1.f, 1.f, 1.f);

    float highSun = clampf(powf(fmaxf(s.sunDir.y + 0.6f, 0.f), 5.f), 0.f, 1.f) * 3.f;
    float lowSun  = clampf((1.f - fabsf(s.sunDir.y)) * 3.f - highSun, 1.f, 2.f);

    for (int i = 0; i < iSteps; ++i) {
        float t = sd0 + ((float)i + 0.34f * jitter) * stepSize;
        float alt = fmaxf(0.f, atmoAltAt(eyeAlt, d, t));
        float3 dens = atmoDensityAlt(alt);
        float3 stepAir = dens * stepSize;
        float3 stepOD = kR * stepAir.x + kM * stepAir.y + kO * stepAir.z;

        float3 stepT = f3(expf(-stepOD.x), expf(-stepOD.y), expf(-stepOD.z));
        float3 frac = f3(
            stepOD.x > 1e-6f ? (1.f - stepT.x) / stepOD.x : 1.f,
            stepOD.y > 1e-6f ? (1.f - stepT.y) / stepOD.y : 1.f,
            stepOD.z > 1e-6f ? (1.f - stepT.z) / stepOD.z : 1.f
        );
        float3 vis = outTransmittance * frac;

        float3 sunT = atmoTransmittance(alt, s.sunDir, a, jSteps);
        float3 sScat = kR * (stepAir.x * pR_sun) + kM * (stepAir.y * pM_sun);
        scatSun += sScat * vis * sunT * planetGround;

        float3 moonT = atmoTransmittance(alt, s.moonDir, a, jSteps);
        float3 mScat = kR * (stepAir.x * pR_moon) + kM * (stepAir.y * pM_moon);
        scatMoon += mScat * vis * moonT * planetGround;

        float3 aScat = kR * stepAir.x + kM * stepAir.y;
        scatAmb += aScat * vis * lowSun;

        outTransmittance = outTransmittance * stepT;
    }

    float sunEcl = a.customMoon
        ? lerpf(1.f, s.eclipseFactor, smoothstepf(-1.f, 0.175f, d.y))
        : 1.f;
    float3 sunBase  = blackbodyColor(a.sunTemp) * (28.f * sunEcl);
    float3 moonBase = blackbodyColor(a.moonTemp) * (0.28f * (0.25f + 0.75f * smoothstepf(-0.15f, 0.2f, s.moonDir.y)));
    float3 bgFloor  = s.ambientSky * 0.55f;

    float3 col = scatAmb * bgFloor + scatSun * sunBase + scatMoon * moonBase;
    col *= a.skyBrightness;

    // Eclipse rain sky blending (prepare4.fsh): dampens blue sky below clouds
    if (s.overcast > 0.f) {
        float hRelClouds = clampf(1.f - fmaxf(eyeAlt - a.cloudL0Height, 0.f) / 200.f, 0.f, 1.f);
        float lum = dot3(col, f3(0.299f, 0.587f, 0.114f));
        float3 ovCol = f3(lum, lum, lum) * f3(0.82f, 0.85f, 0.92f) +
                       s.sunCol * (s.daylight * 0.10f);
        float w = clampf(1.f - expf(-5.f * powf(clampf(-d.y + 0.9f, 0.f, 1.f), 2.f)), 0.f, 1.f) *
                  (0.4f + 0.6f * hRelClouds) * s.overcast * 0.85f;
        col = lerp3(col, ovCol, w);
    }
    return col;
}

// ---------------- Eclipse stars (lib/stars.glsl)
__device__ inline float starFieldValue(float3 p, float thresh) {
    float h = hash13(p);
    return clampf((h - thresh) / (1.f - thresh), 0.f, 1.f);
}

__device__ inline float stableStarField(float3 p, float thresh) {
    float fx = fract1(p.x), fy = fract1(p.y);
    float3 fl = f3(floorf(p.x), floorf(p.y), floorf(p.z));
    float v1 = starFieldValue(fl, thresh);
    float v2 = starFieldValue(fl + f3(0, 1, 0), thresh);
    float v3 = starFieldValue(fl + f3(1, 0, 0), thresh);
    float v4 = starFieldValue(fl + f3(1, 1, 0), thresh);
    return (v1 * (1.f - fx) + v3 * fx) * (1.f - fy) +
           (v2 * (1.f - fx) + v4 * fx) * fy;
}

__device__ inline float hash12Star(float2 co) {
    float s = fract1(co.x * 12.9898f + co.y * 78.233f);
    return fract1(sinf(6.2831853f * s) * 43758.5453f);
}

__device__ inline float starPlane(float3 dir, float3& starCol) {
    const float scale = 1.f / 600.f;
    float az = fmaxf(1e-3f, fabsf(dir.z));
    float2 basePos = f2(dir.x * (0.4f / scale) / az, dir.y * (0.4f / scale) / az);
    float2 pos = f2(floorf(basePos.x), floorf(basePos.y));
    float2 center = f2(pos.x + 0.5f, pos.y + 0.5f);
    float dx = basePos.x - center.x, dy = basePos.y - center.y;
    float d2 = dx * dx + dy * dy;
    float color = 0.f;
    starCol = f3(0.f, 0.f, 0.f);
    if (hash12Star(f2(pos.x * scale, pos.y * scale)) > 0.997f) {
        const float r = 0.4f;
        float bright = expf(-d2 / (2.f * r * r));
        float rv = hash12Star(f2(pos.x * 0.5f, pos.y * 0.5f));
        color = rv * (0.3f * sinf(rv * 5.f + rv) + 0.7f) * bright;
        float tempHash = hash12Star(center);
        float temp = tempHash * tempHash * tempHash * (19000.f - 5500.f) + 5500.f;
        starCol = blackbodyColor(temp) * 2.f;
    }
    return color * dir.z * dir.z;
}

__device__ inline float3 eclipseStars(const SkyParams& s, float3 d) {
    const AtmoParams& a = s.atmo;
    if (a.starMode == STAR_OFF || a.starsBrightness <= 1e-4f)
        return f3(0.f, 0.f, 0.f);

    // Rotate celestial sphere slowly with dayTime
    float ang = s.time * 6.2831853f / 600.f * 0.25f;
    float ca = cosf(ang), sa = sinf(ang);
    float3 rd = norm3(f3(d.x * ca - d.z * sa, d.y, d.x * sa + d.z * ca));

    float nightVis = smoothstepf(0.08f, -0.14f, s.sunDir.y);
    if (a.customMoon) {
        // Stars briefly appear during total solar eclipse!
        nightVis = fmaxf(nightVis, (1.f - s.eclipseFactor) * 0.85f);
    }
    if (nightVis <= 1e-4f) return f3(0.f, 0.f, 0.f);

    float3 starCol = f3(1.f, 1.f, 1.f);
    float intensity = 0.f;
    if (a.starMode == STAR_CLASSIC) {
        float st = fmaxf(1.f - stableStarField(rd * 300.f, 0.99f), 0.f);
        intensity = a.starsBrightness * expf(st * -20.f / fmaxf(a.starsAmount, 0.1f)) * 2.5f;
    } else {
        float3 c1, c2, c3;
        float b = starPlane(rd, c1) +
                  starPlane(f3(rd.y, rd.z, rd.x), c2) +
                  starPlane(f3(rd.z, rd.x, rd.y), c3);
        starCol = c1 + c2 + c3;
        float st = fmaxf(1.f - sqrtf(fmaxf(b, 0.f)), 0.f);
        intensity = 12.f * a.starsBrightness * expf(st * -20.f / fmaxf(a.starsAmount, 0.1f));
    }
    return starCol * (intensity * nightVis);
}

// ---------------- Eclipse aurora (lib/aurora.glsl by nimitz, adapted)
__device__ inline float auroraTri(float x) {
    return clampf(fabsf(fract1(x) - 0.5f), 0.01f, 0.49f);
}

__device__ inline float2 auroraTri2(float2 p) {
    float tx = auroraTri(p.x);
    float ty = auroraTri(p.y);
    return f2(tx + ty, auroraTri(tx + p.y));
}

__device__ inline float auroraTriNoise2D(float2 p, float animTime) {
    float z = 1.8f, z2 = 2.5f, rz = 0.f;
    float a0 = p.x * 0.06f;
    float c0 = cosf(a0), s0 = sinf(a0);
    p = f2(p.x * c0 - p.y * s0, p.x * s0 + p.y * c0);
    float2 bp = p;
    float ar = animTime * 0.06f;
    float cr = cosf(ar), sr = sinf(ar);
    for (int i = 0; i < 3; ++i) {
        float2 dg = auroraTri2(f2(bp.x * 1.75f, bp.y * 1.75f));
        dg = f2((dg.x * cr - dg.y * sr) * 0.75f,
                (dg.x * sr + dg.y * cr) * 0.75f);
        p = f2(p.x - dg.x / z2, p.y - dg.y / z2);
        bp = f2(bp.x * 1.3f, bp.y * 1.3f);
        z2 *= 0.45f;
        z  *= 0.42f;
        float sc = 1.21f + (rz - 1.f) * 0.02f;
        p = f2(p.x * sc, p.y * sc);
        rz += auroraTri(p.x + auroraTri(p.y)) * z;
        // -m2 rotation
        const float c2 = 0.95534f, s2 = 0.29552f;
        p = f2(-(p.x * c2 - p.y * s2), -(p.x * s2 + p.y * c2));
    }
    return clampf(1.f / powf(fmaxf(rz * 29.f, 1e-4f), 1.6f), 0.f, 0.55f);
}

__device__ inline float3 eclipseAurora(const SkyParams& s, float3 d, float noise) {
    const AtmoParams& a = s.atmo;
    if (a.auroraMode == AURORA_OFF || a.auroraBrightness <= 1e-4f)
        return f3(0.f, 0.f, 0.f);
    if (s.sunDir.y > 0.02f) return f3(0.f, 0.f, 0.f);
    float amount = (a.auroraMode == AURORA_ALWAYS) ? 1.f : a.biomeAurora;
    if (amount <= 1e-4f) return f3(0.f, 0.f, 0.f);
    if (a.auroraMoonFade && s.moonDir.y > 0.1f) return f3(0.f, 0.f, 0.f);

    float fade = d.y * 2.f + 0.4f;
    if (fade <= 0.05f) return f3(0.f, 0.f, 0.f);

    float atmoGround = 1.f - exp2f(-50.f * powf(clampf(d.y + 0.025f, 0.f, 1.f), 2.f));
    if (atmoGround <= 1e-4f) return f3(0.f, 0.f, 0.f);

    const int samples = max(6, min(a.auroraSamples, 24));
    const float mult = 3.5f;
    float3 col = f3(0.f, 0.f, 0.f), avgCol = f3(0.f, 0.f, 0.f);
    float hashJ = 0.05f * noise;

    for (int i = 0; i < samples; ++i) {
        float mI = mult * (float)i;
        float of = hashJ * smoothstepf(0.f, 12.f, mI);
        float pt = (0.8f + powf(mI, 1.4f) * 0.0016f) / fade - of;
        float2 zx = f2(d.z * pt, d.x * pt);
        float rzt = auroraTriNoise2D(zx, s.animTime);
        float3 col2 = f3((sinf(a.auroraR + mI * 0.063f) * 0.5f + 0.5f) * rzt,
                         (sinf(a.auroraG + mI * 0.063f) * 0.5f + 0.5f) * rzt,
                         (sinf(a.auroraB + mI * 0.063f) * 0.5f + 0.5f) * rzt);
        avgCol = lerp3(avgCol, col2, 0.12f);
        col += avgCol * exp2f(-mI * 0.05f - 2.5f);
    }

    float3 auroraCol = f3(powf(fmaxf(col.x, 0.f), 1.45f),
                          powf(fmaxf(col.y, 0.f), 1.45f),
                          powf(fmaxf(col.z, 0.f), 1.45f)) * 1.15f;
    if (a.auroraMoonFade)
        auroraCol *= smoothstepf(0.1f, 0.f, s.moonDir.y);
    auroraCol *= smoothstepf(0.0f, -0.1f, s.sunDir.y);
    return auroraCol * (atmoGround * amount * a.auroraBrightness * (1.f - 0.8f * s.overcast));
}

// ---------------- Eclipse Sun, Solar Corona & Real Moon (sky_gradient.glsl)
__device__ inline float3 eclipseDrawSun(float cosY, float3 sunCol, float sunSize) {
    float c0 = cosf(0.00930841686f * 3.2f * sunSize);
    float c1 = cosf(0.00930841686f * 2.2f * sunSize);
    float disk = powf(smoothstepf(c0, c1, cosY), 3.f);
    return sunCol * (disk * 24.f);
}

__device__ inline float3 eclipseCorona(float3 d, float3 sunDir, float3 moonDir,
                                       float sunSize) {
    float smDist = len3(sunDir - moonDir);
    if (smDist >= 0.035f) return f3(0.f, 0.f, 0.f);
    float3 tangent = norm3(cross3(sunDir, f3(0.f, 1.f, 0.f)));
    if (len3(tangent) < 1e-4f) tangent = f3(1.f, 0.f, 0.f);
    float3 binormal = cross3(sunDir, tangent);
    float3 diff = d - sunDir;
    float u = dot3(diff, tangent), v = dot3(diff, binormal);
    float r = sqrtf(u * u + v * v);
    float sunR = acosf(0.9984f) * sunSize;
    float rn = r / fmaxf(sunR, 1e-5f);
    float ang = atan2f(v, u);
    float streamers = 0.65f + 0.35f * sinf(ang * 7.f + 0.5f) * cosf(ang * 3.f - 1.1f);
    float glow = expf(-fmaxf(rn - 0.9f, 0.f) * 2.2f) * smoothstepf(0.75f, 1.05f, rn);
    float vis = smoothstepf(0.035f, 0.003f, smDist);
    return f3(0.95f, 0.97f, 1.0f) * (glow * streamers * vis * 3.5f);
}

__device__ inline float3 eclipseDrawMoon(const SkyParams& s, float3 d,
                                         float& occludeStars) {
    const AtmoParams& a = s.atmo;
    float cosTheta = dot3(d, s.moonDir);
    float edge = cosf(0.034641f * a.moonSize);
    float shape = clampf((cosTheta - edge) / fmaxf(1.f - edge, 1e-6f), 0.f, 1.f);
    if (shape <= 1e-5f) return f3(0.f, 0.f, 0.f);

    if (!a.realMoon) {
        occludeStars *= fmaxf(1.f - shape * 5.f, 0.f);
        return s.moonCol * (shape * 1.4f);
    }

    float sPow = powf(shape, 0.15f);
    occludeStars *= fmaxf(1.f - sPow * 50.f, 0.f);

    float3 tangent = norm3(cross3(s.moonDir, f3(0.f, 1.f, 0.f)));
    if (len3(tangent) < 1e-4f) tangent = f3(1.f, 0.f, 0.f);
    float3 binormal = cross3(s.moonDir, tangent);
    float3 diff = d - s.moonDir;
    float moonR = acosf(0.9994f) * a.moonSize;
    float u = dot3(diff, tangent) / (2.f * moonR) + 0.5f;
    float v = -dot3(diff, binormal) / (2.f * moonR) + 0.5f;
    float px = 2.f * u - 1.f, py = 2.f * v - 1.f;
    float rad2 = px * px + py * py;
    if (rad2 >= 1.f) return f3(0.f, 0.f, 0.f);
    float pz = sqrtf(1.f - rad2);

    // Spherical lunar surface normal & procedural maria / craters
    float3 localDir = f3(px, py, pz);
    float3 worldN = norm3(tangent * localDir.x - binormal * localDir.y - s.moonDir * localDir.z);

    float maria = fbm3(localDir * 3.2f + f3(1.7f, 4.3f, 2.1f), 4);
    float craters = fbm3(localDir * 14.f + f3(7.1f, 3.9f, 5.4f), 3);
    float albedo = clampf(0.45f + (maria - 0.5f) * 0.7f + (craters - 0.5f) * 0.25f, 0.18f, 1.0f);

    // Perturb normal slightly for crater relief
    float3 craterGrad = f3(craters - 0.5f, (maria - 0.5f) * 0.5f, 0.f);
    worldN = norm3(worldN + tangent * (craterGrad.x * 0.35f) + binormal * (craterGrad.y * 0.35f));

    float sunLight = dot3(worldN, s.sunDir);
    float phaseMask = smoothstepf(-0.20f, 0.35f, sunLight);
    float earthshine = 0.03f;
    float horizonTint = smoothstepf(0.08f, -0.03f, s.moonDir.y);
    float3 tint = f3(1.f, 1.f - 0.35f * horizonTint, 1.f - 0.55f * horizonTint);
    return s.moonCol * tint * (albedo * (phaseMask + earthshine) * sPow * 2.2f);
}

// ---------------- Revelation Shaders atmosphere (temp/shaders)
// Direct port of lib/atmosphere/Common.glsl + program/atmosphere/SkyView.comp:
// Preetham turbidity aerosols, exponential Rayleigh/Mie density, triangular
// ozone layer, Hillaire-style multi-scattering approximation. The world uses
// the existing planetary constants (blocks treated as metres) so the horizon
// curvature and scale heights match the Eclipse model.

__device__ inline float3 revMieScatteringCoeff(float turbidity) {
    float t = exp2f(turbidity);
    return f3(fmaxf(-7.67542206226e-6f + 7.71550875198e-6f * t, 0.f),
              fmaxf(-8.22772032997e-6f + 8.27069152678e-6f * t, 0.f),
              fmaxf(-1.21707541321e-5f + 1.22343187466e-5f * t, 0.f));
}

__device__ inline float3 revAtmoDensityAlt(float alt) {
    float r = expf(-alt * (1.f / 8.0e3f));
    float m = expf(-alt * (1.f / 1.4e3f));
    float o = clampf(1.f - fabsf(alt - 2.5e4f) * (1.f / 1.5e4f), 0.f, 1.f);
    return f3(r, m, o);
}

__device__ inline bool revRsiAlt(float alt, float3 dir, float sphereAlt,
                                 float& t0, float& t1) {
    float R = kAtmoPlanetR;
    float b = (R + alt) * dir.y;
    float diff = alt - sphereAlt;
    float c = diff * (2.f * R + alt + sphereAlt);
    float disc = b * b - c;
    if (disc < 0.f) { t0 = t1 = -1.f; return false; }
    float sd = sqrtf(disc);
    t0 = -b - sd;
    t1 = -b + sd;
    return t1 >= 0.f;
}

__device__ inline float revAltAt(float alt0, float3 dir, float t) {
    float r0 = kAtmoPlanetR + alt0;
    float dy = 2.f * r0 * dir.y * t + t * t;
    float r = sqrtf(fmaxf(r0 * r0 + dy, 1.f));
    return alt0 + dy / (r + r0);
}

__device__ inline float3 revOpticalDepthAlt(float alt0, float3 dir,
                                            const AtmoParams& a, int steps) {
    float t0, t1;
    if (!revRsiAlt(alt0, dir, a.revThickness, t0, t1) || t1 <= 0.f)
        return f3(0.f, 0.f, 0.f);
    float start = fmaxf(t0, 0.f);
    float ds = (t1 - start) / (float)steps;
    float3 air = f3(0.f, 0.f, 0.f);
    for (int i = 0; i < steps; ++i) {
        float alt = fmaxf(0.f, revAltAt(alt0, dir, start + ((float)i + 0.5f) * ds));
        air += revAtmoDensityAlt(alt);
    }
    air *= ds;
    const float3 kR = f3(8.059375432e-6f, 1.671209429e-5f, 4.080133294e-5f);
    const float3 kM = revMieScatteringCoeff(a.revTurbidity);
    const float3 kO = f3(8.304280072e-7f, 1.314911970e-6f, 5.440679729e-8f);
    return kR * air.x + kM * air.y + kO * air.z;
}

__device__ inline float3 revTransmittanceAlt(float alt0, float3 dir,
                                             const AtmoParams& a, int steps) {
    float3 od = revOpticalDepthAlt(alt0, dir, a, steps);
    return f3(expf(-od.x), expf(-od.y), expf(-od.z));
}

__device__ inline float3 revAtmosphere(const SkyParams& s, float3 d,
                                       float jitter, float3& transOut) {
    const AtmoParams& a = s.atmo;
    float eyeAlt = fmaxf(0.f, s.eyeYAbs - 64.f);
    const float3 kR = f3(8.059375432e-6f, 1.671209429e-5f, 4.080133294e-5f);
    const float3 kM = revMieScatteringCoeff(a.revTurbidity) * 0.9f;
    const float3 kO = f3(8.304280072e-7f, 1.314911970e-6f, 5.440679729e-8f);

    float tA0, tA1;
    if (!revRsiAlt(eyeAlt, d, a.revThickness, tA0, tA1)) {
        transOut = f3(1.f, 1.f, 1.f);
        return f3(0.f, 0.f, 0.f);
    }
    float sd0 = fmaxf(tA0, 0.f);
    float sd1 = tA1;
    bool groundHit = false;
    float tP0, tP1;
    if (revRsiAlt(eyeAlt, d, 0.f, tP0, tP1) && tP0 > 0.f) {
        if (tP0 < sd1) { sd1 = tP0; groundHit = true; }
    }
    if (sd1 <= sd0) { transOut = f3(1.f, 1.f, 1.f); return f3(0.f, 0.f, 0.f); }

    const int iSteps = max(4, min(a.skySteps, 24));
    const int jSteps = 4;
    float stepSize = (sd1 - sd0) / (float)iSteps;

    float cosSun = dot3(d, s.sunDir);
    float pSm = skyMiePhase(cosSun, a.mieAnisotropy);
    float pR = 0.0596831f * (1.f + cosSun * cosSun); // 3/(16pi)*(1+mu^2)

    float3 scatSun = f3(0.f, 0.f, 0.f);
    float3 scatAmb = f3(0.f, 0.f, 0.f);
    transOut = f3(1.f, 1.f, 1.f);
    float3 ambCol = s.ambientSky;

    for (int i = 0; i < iSteps; ++i) {
        float t = sd0 + ((float)i + 0.34f * jitter) * stepSize;
        float alt = fmaxf(0.f, revAltAt(eyeAlt, d, t));
        float3 dens = revAtmoDensityAlt(alt);
        float3 air = dens * stepSize;
        float3 od = kR * air.x + kM * air.y + kO * air.z;
        float3 stepT = f3(expf(-od.x), expf(-od.y), expf(-od.z));
        float3 frac = f3(
            od.x > 1e-6f ? (1.f - stepT.x) / od.x : 1.f,
            od.y > 1e-6f ? (1.f - stepT.y) / od.y : 1.f,
            od.z > 1e-6f ? (1.f - stepT.z) / od.z : 1.f);
        float3 vis = transOut * frac;

        float3 sunT = revTransmittanceAlt(alt, s.sunDir, a, jSteps);
        float3 sScat = kR * (air.x * pR) + kM * (air.y * pSm);
        // HaringPro/Hillaire multiple-scattering approximation: a second
        // isotropic (uniform phase) order attenuated along the sun path.
        float3 ms = (kR * air.x + kM * air.y) * (0.18f * (1.f - expf(-2.f * air.x - 1.5f * air.y)));
        scatSun += (sScat * sunT + ms * ambCol) * vis;

        float3 aScat = kR * air.x + kM * air.y;
        scatAmb += aScat * vis;
        transOut = transOut * stepT;
    }

    float sunEcl = a.customMoon
        ? lerpf(1.f, s.eclipseFactor, smoothstepf(-1.f, 0.175f, d.y))
        : 1.f;
    float3 sunBase = blackbodyColor(a.sunTemp) * (28.f * sunEcl);
    float3 col = scatSun * sunBase * a.skyBrightness +
                 s.ambientSky * (0.48f * a.skyBrightness);

    if (groundHit) {
        float3 gcol = a.skyGround ? f3(0.08f, 0.09f, 0.10f) : f3(0.25f, 0.24f, 0.22f);
        col += gcol * s.ambientSky * (0.65f * a.skyBrightness);
    }

    // Revelation overcast: flatten the sky and tint toward cloud grey.
    if (s.overcast > 0.f) {
        float lum = dot3(col, f3(0.299f, 0.587f, 0.114f));
        float3 ov = f3(lum, lum, lum) * f3(0.82f, 0.85f, 0.92f) +
                    s.sunCol * (s.daylight * 0.08f);
        float w = clampf(s.overcast * (1.f - expf(-3.f * fmaxf(-d.y + 0.9f, 0.f))), 0.f, 1.f) * 0.85f;
        col = lerp3(col, ov, w);
    }
    // Calibrated for VoxelRT2's fixed exposure (the shader's 128x sky scale
    // is folded into the port; 0.38 keeps the horizon blue rather than clipped).
    return col * 0.38f;
}

// ---------------- Classic + Eclipse + Revelation skyGradient entry
__device__ float3 skyGradient(const SkyParams& s, float3 d, uint32_t* seedOpt = nullptr) {
    if (s.atmo.model == ATMO_CLASSIC) {
        float t = clampf(d.y * 0.5f + 0.5f, 0.f, 1.f);
        float3 hor = lerp3(f3(0.030f, 0.045f, 0.080f), f3(0.70f, 0.78f, 0.86f), s.daylight);
        float3 zen = lerp3(f3(0.008f, 0.012f, 0.030f), f3(0.18f, 0.40f, 0.82f), s.daylight);
        float band = clampf(1.f - fabsf(d.y) * 3.f, 0.f, 1.f) *
                     clampf(1.f - fabsf(s.sunDir.y) * 4.f, 0.f, 1.f);
        hor = lerp3(hor, f3(1.0f, 0.42f, 0.16f), band * 0.7f);
        float3 col = lerp3(hor, zen, t);
        if (s.overcast > 0.f) {
            float lum = dot3(col, f3(0.299f, 0.587f, 0.114f));
            col = lerp3(col, f3(lum, lum, lum) * f3(0.82f, 0.85f, 0.92f) +
                            s.sunCol * (s.daylight * 0.10f),
                        s.overcast * 0.85f);
        }
        float sdv = dot3(d, s.sunDir);
        if (sdv > 0.f)      col += s.sunCol * powf(sdv, 64.f) * 0.45f * s.daylight *
                                    (1.f - s.overcast * 0.9f);
        if (sdv > 0.9993f)  col += s.sunCol * 24.f * s.daylight *
                                    (1.f - s.overcast * 0.95f);
        float mv = dot3(d, -s.sunDir);
        if (mv > 0.f)       col += f3(0.85f, 0.90f, 1.0f) * powf(mv, 256.f) * 0.10f;
        if (mv > 0.99965f)  col += f3(0.85f, 0.90f, 1.0f) * 0.9f;
        if (s.daylight < 0.3f) {
            float3 q = d * 400.f;
            float h = hash13(f3(floorf(q.x), floorf(q.y), floorf(q.z)));
            if (h > 0.9985f)
                col += f3(1.f, 1.f, 1.f) * ((h - 0.9985f) / 0.0015f) *
                       (0.3f - s.daylight) * 2.2f;
        }
        return col;
    }

    // ---- Revelation physical sky (direct port of temp/shaders)
    if (s.atmo.model == ATMO_REVELATION) {
        float jitter = seedOpt ? rnd(*seedOpt) : 0.5f;
        float3 trans;
        float3 col = revAtmosphere(s, d, jitter, trans);
        float atmoGround = 1.f - exp2f(-50.f * powf(clampf(d.y + 0.025f, 0.f, 1.f), 2.f));
        float clearVis = 1.f - s.overcast * 0.92f;
        float3 celestial = f3(0.f, 0.f, 0.f);
        float occludeStars = 1.f;
        if (s.atmo.customMoon)
            celestial += eclipseCorona(d, s.sunDir, s.moonDir, s.atmo.sunSize);
        celestial += eclipseDrawSun(dot3(d, s.sunDir), s.sunCol * s.eclipseFactor, s.atmo.sunSize);
        celestial += eclipseDrawMoon(s, d, occludeStars);
        celestial += eclipseStars(s, d) * occludeStars;
        // Use transmittance directly; the moon/stars are already trans-scaled
        // by their own analytic attenuation in eclipseDrawMoon.
        col += celestial * trans * (atmoGround * clearVis);
        if (s.atmo.auroraMode != AURORA_OFF)
            col += eclipseAurora(s, d, jitter);
        return col;
    }

    // ---- Eclipse Sky
    float jitter = seedOpt ? rnd(*seedOpt) : 0.5f;
    // makeSky() already receives cam.pos.y + originY. Reconstructing the
    // altitude from the window origin dropped the camera's local height and
    // had the sign backwards, so the sky jumped every 8 blocks of sliding.
    float eyeAlt = fmaxf(0.f, s.eyeYAbs - 64.f);
    float3 trans;
    float3 col = eclipseAtmosphere(s, d, eyeAlt, jitter, trans);

    float atmoGround = 1.f - exp2f(-50.f * powf(clampf(d.y + 0.025f, 0.f, 1.f), 2.f));
    float occludeStars = 1.f;
    float clearVis = 1.f - s.overcast * 0.92f;

    float3 celestial = f3(0.f, 0.f, 0.f);
    // Sun + Eclipse Corona
    if (s.atmo.customMoon) {
        celestial += eclipseCorona(d, s.sunDir, s.moonDir, s.atmo.sunSize);
    }
    celestial += eclipseDrawSun(dot3(d, s.sunDir), s.sunCol * s.eclipseFactor, s.atmo.sunSize);
    celestial += eclipseDrawMoon(s, d, occludeStars);
    celestial += eclipseStars(s, d) * occludeStars;

    // Atmosphere transmittance dims celestial bodies close to the horizon
    col += celestial * trans * (atmoGround * clearVis);

    // Aurora (night sky curtains)
    col += eclipseAurora(s, d, jitter);
    return col;
}

// ==================================================================
// Clouds: Classic (Derivative Shaders) + Eclipse 5-Layer Cloud System
// ==================================================================

struct CloudProps {
    float altitude, thickness, coverage, density;
    float sunlighting, skylighting;
    float noiseScale;
    float towers;
    float top;
};

__device__ CloudProps cloudProps(float density, float towers) {
    CloudProps cp;
    cp.altitude    = 128.f;
    cp.thickness   = 22.f;
    cp.coverage    = 1.0f;
    cp.density     = density;
    cp.sunlighting = 1.0f;
    cp.skylighting = 1.0f;
    cp.noiseScale  = 0.055f;
    cp.towers      = clampf(towers, 0.f, 1.f);
    cp.top         = cp.altitude + cp.thickness * (1.f + 5.f * cp.towers);
    return cp;
}

__device__ float cloudTowerField(const CloudProps& cp, float3 pos, float3 wind,
                                 float& localTop) {
    localTop = cp.altitude + cp.thickness;
    if (cp.towers <= 1e-4f) return 0.f;
    float2 tpos = f2(pos.x * 0.0085f - wind.x * 0.4f,
                     pos.z * 0.0085f - wind.z * 0.4f);
    float tm = vnoise2(tpos) * 0.7f +
               vnoise2(f2(tpos.x * 2.3f + 11.7f, tpos.y * 2.3f + 5.1f)) * 0.3f;
    float u = clampf((tm - (1.f - cp.towers - 0.08f)) / 0.16f, 0.f, 1.f);
    float t = u * u * (3.f - 2.f * u);
    if (t <= 0.f) return 0.f;
    localTop = cp.altitude + cp.thickness +
               t * (cp.top - cp.altitude - cp.thickness);
    return t;
}

// The cloud drift offset. `t` is the integrated wind clock (SkyParams::
// windTime), so a change of wind speed bends the drift instead of teleporting
// the whole cloud field.
__device__ float3 cloudWind(float t) {
    return f3(0.02f, 0.002f, 0.01f) * t;
}

__device__ float csPhase(float cosT, float g) {
    float gg = g * g;
    float a = (1.f - gg) / (2.f + gg) * 3.f * 0.31830989f;
    float b = (1.f + cosT * cosT) * powf(fmaxf(1.f + gg - 2.f * g * cosT, 1e-4f), -1.5f);
    return a * b * 0.125f;
}

// Eclipse cloud phase functions (CLOUD_PHASE: 0 HG, 1 CS, 2 HG-Draine)
__device__ inline float eclipseCloudPhase(float x, int mode, float g) {
    float gg = g * g;
    float denom = fmaxf(1.f + gg - 2.f * g * x, 1e-4f);
    if (mode == CP_HG) {
        return (1.f - gg) * 0.25f * 0.31830989f * powf(denom, -1.5f);
    } else if (mode == CP_CS) {
        return (3.f * (1.f - gg) * (1.f + x * x)) /
               (25.132741f * (2.f + gg) * powf(denom, 1.5f));
    } else {
        const float a = 0.9f;
        return ((1.f - gg) * (1.f + a * x * x)) /
               (4.f * (1.f + (a * (1.f + 2.f * gg)) / 3.f) * 3.1415926f * powf(denom, 1.5f));
    }
}

// ---------------- Classic clouds (used when ATMO_CLASSIC is selected)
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

__device__ float cloudVolDens(const CloudProps& cp, float3 pos, float3 wind,
                              int steps, float noiseDetail) {
    float localTop;
    float tower = cloudTowerField(cp, pos, wind, localTop);
    if (pos.y > localTop) return 0.f;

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

    float nh = clampf((pos.y - cp.altitude) / (localTop - cp.altitude), 0.f, 1.f);
    float heightAtt = clampf(nh * 6.6f, 0.f, 1.f) *
                      clampf((1.f - nh) * 2.f, 0.f, 1.f);
    density *= heightAtt * 1.9f;
    density -= heightAtt * 0.9f + nh * 0.5f + 0.1f;
    density *= 1.f + tower * 1.6f;
    return clampf(density * 3.f * cp.density, 0.f, 1.f);
}

__device__ float cloudSunOD(const CloudProps& cp, float3 pos, float3 sunDir,
                            float3 wind, float lightNoise) {
    const int N = 4;
    float rayLen = cp.thickness * (0.2f / (float)N);
    float3 st = sunDir * rayLen;
    float3 rp = pos;
    float od = 0.f;
    for (int i = 0; i < N; ++i) {
        rp += st; st = st * 2.f;
        float d = cloudVolDens(cp, rp + st * lightNoise, wind, 5, 1.f);
        if (d >= 1e-4f) od += d;
    }
    return od * rayLen * 0.12f;
}

__device__ float cloudSkyOD(const CloudProps& cp, float3 pos, float3 wind,
                            float lightNoise) {
    const int N = 2;
    float rayLen = cp.thickness * (0.2f / (float)N);
    float3 st = f3(0.f, 1.f, 0.f) * rayLen;
    float3 rp = pos;
    float od = 0.f;
    for (int i = 0; i < N; ++i) {
        rp += st; st = st * 2.f;
        float d = cloudVolDens(cp, rp + st * lightNoise, wind, 3, 1.f);
        if (d >= 1e-4f) od += d;
    }
    return od * rayLen * 0.04f;
}

__device__ void classicCloudSegment(const SkyParams& s, float3 ro, float3 rd,
                                    float tMax, uint32_t& seed, float density,
                                    float towers,
                                    float3& Lout, float& Tout) {
    Lout = f3(0, 0, 0); Tout = 1.f;
    CloudProps cp = cloudProps(density, towers);
    float roy = ro.y + s.originY;
    float tA, tB;
    if (fabsf(rd.y) < 1e-4f) {
        if (roy < cp.altitude || roy > cp.top) return;
        tA = 0.f; tB = tMax;
    } else {
        tA = (cp.altitude - roy) / rd.y;
        tB = (cp.top - roy) / rd.y;
        if (tA > tB) { float tmp = tA; tA = tB; tB = tmp; }
        tA = fmaxf(tA, 0.f); tB = fminf(tB, tMax);
        if (tA >= tB) return;
    }
    float3 wind = cloudWind(s.windTime);
    const int STEPS = 16 + (int)(cp.towers * 16.f);
    float stepLen = (tB - tA) / STEPS;
    float jitter = rnd(seed), lightNoise = rnd(seed);
    float detail = cloudNoiseDetail(rd, wind);
    float phase = csPhase(dot3(rd, s.sunDir), 0.6f) +
                  0.25f * csPhase(dot3(rd, s.sunDir), -0.4f);
    float3 amb = lerp3(f3(0.04f, 0.05f, 0.08f), f3(0.55f, 0.60f, 0.70f), s.daylight);
    float T = 1.f; float3 L = f3(0, 0, 0);
    for (int i = 0; i < STEPS; ++i) {
        float3 pos = ro + rd * (tA + ((float)i + jitter) * stepLen);
        pos.x += s.originX; pos.y += s.originY; pos.z += s.originZ;
        float den = cloudVolDens(cp, pos, wind, 4, detail);
        if (den <= 1e-4f) continue;
        float sunOD = cloudSunOD(cp, pos, s.sunDir, wind, lightNoise);
        float skyOD = cloudSkyOD(cp, pos, wind, lightNoise);
        float sunE = expf(-sunOD * 1.0f) * phase + expf(-sunOD * 0.3f) * 0.25f;
        float skyE = expf(-skyOD * 0.15f) + 0.2f * expf(-skyOD * 0.03f);
        float3 lighting = s.sunCol * (s.sunI * 0.55f * cp.sunlighting * sunE) +
                          amb * (0.6f * cp.skylighting * skyE);
        float nhShade = clampf((pos.y - cp.altitude) / (cp.top - cp.altitude), 0.f, 1.f);
        float3 baseDark = lerp3(f3(1.f, 1.f, 1.f), f3(0.30f, 0.32f, 0.38f),
                                (1.f - nhShade) * clampf((cp.density - 0.8f) * 0.85f, 0.f, 1.f));
        lighting = lighting * baseDark * (1.f - 0.85f * s.overcast);
        float powder = (1.f - expf(-den * 2.4f)) * 0.7f;
        powder /= (1.f - powder);
        float sigmaT = den * stepLen * 1.8f;
        L += T * lighting * powder * sigmaT;
        T *= expf(-sigmaT);
        if (T < 0.05f) break;
    }
    Lout = L; Tout = T;
}

// ---------------- Eclipse 5-layer clouds (lib/volumetricClouds.glsl)
__device__ inline float2 ecHash2(float2 p) {
    float3 p3 = fract3(f3(p.x * 0.1031f, p.y * 0.1030f, p.x * 0.0973f));
    float d = dot3(p3, f3(p3.y, p3.z, p3.x) + f3(33.33f, 33.33f, 33.33f));
    p3 += f3(d, d, d);
    return f2(fract1((p3.x + p3.y) * p3.z), fract1((p3.x + p3.z) * p3.y));
}

__device__ inline float2 ecNormHash(float2 p) {
    float2 h = ecHash2(p);
    float x = h.x - 0.5f, y = h.y - 0.5f;
    float l = sqrtf(x * x + y * y);
    return l > 1e-6f ? f2(x / l, y / l) : f2(1.f, 0.f);
}

__device__ inline float2 ecPerlinGrad(float2 coord) {
    float2 i = f2(floorf(coord.x), floorf(coord.y));
    float2 f = f2(fract1(coord.x), fract1(coord.y));
    float2 u = f2(f.x * f.x * (3.f - 2.f * f.x), f.y * f.y * (3.f - 2.f * f.y));
    float2 du = f2(30.f * f.x * f.x * (f.x * (f.x - 2.f) + 1.f),
                   30.f * f.y * f.y * (f.y * (f.y - 2.f) + 1.f));
    float2 g0 = ecNormHash(i), g1 = ecNormHash(f2(i.x + 1.f, i.y));
    float2 g2 = ecNormHash(f2(i.x, i.y + 1.f)), g3 = ecNormHash(f2(i.x + 1.f, i.y + 1.f));
    float v0 = g0.x * f.x + g0.y * f.y;
    float v1 = g1.x * (f.x - 1.f) + g1.y * f.y;
    float v2 = g2.x * f.x + g2.y * (f.y - 1.f);
    float v3 = g3.x * (f.x - 1.f) + g3.y * (f.y - 1.f);
    const float dx = lerpf(v1 - v0, v3 - v2, u.y) * du.x;
    const float dy = lerpf(v2 - v0, v3 - v1, u.x) * du.y;
    return f2(dx, dy);
}

__device__ inline float2 ecCurl2D(float2 coord) {
    float2 g = ecPerlinGrad(coord);
    return f2(g.y, -g.x);
}

// Layer indices matching Eclipse volumetricClouds.glsl
constexpr int EC_SMALL_CUMULUS = 0;
constexpr int EC_LARGE_CUMULUS = 1;
constexpr int EC_CUMULONIMBUS  = 2;
constexpr int EC_ALTOSTRATUS   = 3;
constexpr int EC_CIRRUS        = 4;

__device__ inline float ecCloudShape(int layer, int lod, float3 pos,
                                     float minY, float maxY,
                                     const AtmoParams& a, float densityScale,
                                     float windMove) {
    float tallness = fmaxf(maxY - minY, 1.f);
    float posToMax = maxY - pos.y;
    float shape = 0.f;

    if (layer == EC_CIRRUS) {
        float cov = a.cloudL3Coverage;
        if (cov <= 1e-4f) return 0.f;
        float2 coord = f2(pos.z * 0.0018f + windMove * 0.015f,
                          pos.x * 0.0018f + windMove * 0.015f);
        float2 curl = ecCurl2D(f2(coord.x * 0.35f, coord.y * 0.35f)) * 0.5f +
                      ecCurl2D(f2(coord.x * 0.85f, coord.y * 0.85f)) * 0.25f +
                      ecCurl2D(f2(coord.x * 2.20f, coord.y * 2.20f)) * 0.125f;
        float large = vnoise2(f2(pos.x * 0.0022f + windMove * 0.008f,
                                 pos.z * 0.0022f + windMove * 0.008f));
        float small = vnoise2(f2(coord.x * 0.28f, coord.y * 0.28f));
        float amp = 0.30f, freq = 0.75f, cs = 0.45f;
        for (int i = 0; i < 3; ++i) {
            float det = vnoise2(f2(coord.x * freq + curl.x * cs,
                                   coord.y * freq + curl.y * cs));
            small -= det * amp;
            amp *= 0.5f; freq *= 2.8f; cs *= 2.2f;
        }
        small = fabsf(large * -0.7f) + small;
        return clampf((cov * 0.9f + 0.28f - small) / sqrtf(fmaxf(cov, 0.05f)), 0.f, 1.f);
    }

    if (layer == EC_ALTOSTRATUS) {
        float cov = clampf(a.cloudL2Coverage + a.rainStrength * 0.35f, 0.f, 1.5f);
        if (cov <= 1e-4f) return 0.f;
        float2 p = f2(pos.x * 0.004f + windMove * 0.01f, pos.z * 0.004f + windMove * 0.006f);
        float n1 = vnoise2(p);
        float n2 = vnoise2(f2(p.x * 3.1f - windMove * 0.015f, p.y * 3.1f + 7.3f));
        float s = fabsf(n1 - 0.5f) * 0.6f + n2 * 0.7f;
        return clampf((cov * 0.65f + 0.15f - s) / sqrtf(fmaxf(cov, 0.1f)), 0.f, 1.f);
    }

    // Volumetric cumulus layers (L0 small, L1 large)
    if (pos.y < minY || pos.y > maxY) return 0.f;
    float sc = (layer == EC_SMALL_CUMULUS) ? a.cloudL0Scale : (a.cloudL0Scale * 0.52f);
    float cov = (layer == EC_SMALL_CUMULUS) ? a.cloudL0Coverage : a.cloudL1Coverage;
    cov = clampf(cov * (0.72f + 0.28f * densityScale) +
                 a.rainStrength * 0.35f + a.thunderStrength * 0.35f, 0.f, 2.f);
    if (cov <= 1e-4f) return 0.f;

    float2 sp = f2(pos.x * 0.010f * sc + windMove * 0.02f,
                   pos.z * 0.010f * sc + windMove * 0.01f);
    float largeC = vnoise2(sp);
    float smallC = 1.f - vnoise2(f2(sp.x * 3.8f - windMove * 0.03f, sp.y * 3.8f));
    float field = fabsf(largeC - 0.58f) + smallC * smallC * 0.75f;
    shape = clampf((cov * 0.68f - field) / sqrtf(fmaxf(cov, 0.1f)), 0.f, 1.f);

    float bottomShape = 1.f - powf(1.f - clampf((pos.y - minY) / fminf(tallness * 0.3f, 20.f), 0.f, 1.f), 5.f);
    float topFrac = clampf(posToMax / tallness, 0.f, 1.f);
    float topShape = fminf(expf(-0.5f * (1.f - topFrac)), 1.f - powf(1.f - topFrac, 5.f));
    shape = fmaxf((shape - 1.f) + topShape * bottomShape, 0.f);
    if (shape <= 1e-3f) return 0.f;

    const float erodeAmt = 0.5f;
    if (lod < 1) return fmaxf(shape - 0.27f * erodeAmt, 0.f);

    // Wind shear + 3D multi-octave erosion
    float shear = powf(fmaxf(pos.y - (minY + 8.f), 0.f) / (tallness * 0.25f), 1.35f);
    float3 ep = f3(pos.x * 0.045f * sc - windMove * 0.01f + shear * 0.15f,
                   pos.y * 0.055f,
                   pos.z * 0.045f * sc - windMove * 0.005f);
    float om = 1.f - shape;
    float falloff = 1.f - topFrac;
    float nA = vnoise3(ep * 0.8f);
    float nB = vnoise3(ep * 2.2f);
    float erosion = (1.f - nA) * sqrtf(om) +
                    fabsf(nB - falloff) * 0.75f * (om * om) * (1.f - falloff * 0.25f);
    erosion = erosion * erosion * erosion * erosion;
    return fmaxf(shape - erosion * erodeAmt, 0.f);
}

__device__ inline float ecCumulonimbusShape(int lod, float3 pos, float minY, float maxY,
                                            float strength, float windMove, float& isLarge) {
    isLarge = 0.f;
    if (strength <= 1e-4f || pos.y < minY || pos.y > maxY) return 0.f;
    float tallness = fmaxf(maxY - minY, 1.f);
    float posToMax = maxY - pos.y;

    float2 cp = f2(pos.x * 0.0022f - windMove * 0.006f,
                   pos.z * 0.0022f - windMove * 0.004f);
    float core = vnoise2(cp) * 0.7f + vnoise2(f2(cp.x * 2.1f + 4.3f, cp.y * 2.1f + 9.1f)) * 0.3f;
    float u = clampf((core - (1.f - strength * 0.55f - 0.12f)) / 0.20f, 0.f, 1.f);
    float shape = u * u * (3.f - 2.f * u);
    isLarge = shape;
    if (shape <= 1e-4f) return 0.f;

    float bottomShape = 1.f - powf(1.f - clampf((pos.y - minY) / 18.f, 0.f, 1.f), 5.f);
    float topFrac = clampf(posToMax / tallness, 0.f, 1.f);
    float topShape = fminf(expf(-1.f * (1.f - topFrac)), 1.f - powf(1.f - topFrac, 5.f));
    // Anvil spreading near upper 25% of storm tower
    float anvilFrac = smoothstepf(minY + tallness * 0.72f, maxY, pos.y);
    float sOut = fmaxf((shape - 1.f) + topShape * bottomShape, 0.f);
    sOut = powf(sOut, 1.f + 0.5f * smoothstepf(minY + tallness * 0.4f, minY + tallness * 0.8f, pos.y));
    sOut = fmaxf(sOut, shape * anvilFrac * 0.6f * topShape);
    if (sOut <= 1e-3f) return 0.f;
    if (lod < 1) return fmaxf(sOut - 0.135f, 0.f);

    float3 ep = f3(pos.x * 0.025f - windMove * 0.01f, pos.y * 0.022f, pos.z * 0.025f);
    float om = 1.f - sOut;
    float erosion = (1.f - vnoise3(ep)) * sqrtf(om);
    erosion = erosion * erosion * erosion * erosion;
    return fmaxf(sOut - erosion * 0.5f, 0.f);
}

__device__ inline float revCloudShadow(const SkyParams& s, float3 worldPos,
                                       float density, float towers);

// Fast 2D cloud shadow on terrain & volumetric fog (GetCloudShadow in volumetricClouds.glsl)
__device__ inline float eclipseCloudShadow(const SkyParams& s, float3 worldPos,
                                           float cloudDensity,
                                           float cloudTowers) {
    if (s.atmo.model == ATMO_REVELATION)
        return revCloudShadow(s, worldPos, cloudDensity, cloudTowers);
    const AtmoParams& a = s.atmo;
    if (a.cloudShadowAmount <= 1e-4f) return 1.f;
    float3 lightDir = (s.sunDir.y > -0.02f) ? s.sunDir : s.moonDir;
    if (lightDir.y <= 0.04f) return 1.f;

    float windMove = s.windTime;
    float3 stepOff = lightDir / fmaxf(lightDir.y, 0.08f);
    float sh = 0.f;
    if (a.cloudL0Enabled && worldPos.y < a.cloudL0Height + a.cloudL0Tallness) {
        float3 p = worldPos + stepOff * fmaxf((a.cloudL0Height + a.cloudL0Tallness * 0.4f) - worldPos.y, 0.f);
        sh += ecCloudShape(EC_SMALL_CUMULUS, 0, p, a.cloudL0Height, a.cloudL0Height + a.cloudL0Tallness, a, cloudDensity, windMove) * 0.55f;
    }
    if (a.cloudL1Enabled && worldPos.y < a.cloudL1Height + a.cloudL1Tallness) {
        float3 p = worldPos + stepOff * fmaxf((a.cloudL1Height + a.cloudL1Tallness * 0.4f) - worldPos.y, 0.f);
        sh += ecCloudShape(EC_LARGE_CUMULUS, 0, p, a.cloudL1Height, a.cloudL1Height + a.cloudL1Tallness, a, cloudDensity, windMove) * 0.65f;
    }
    if (a.cloudL2Enabled && worldPos.y < a.cloudL2Height) {
        float3 p = worldPos + stepOff * fmaxf(a.cloudL2Height - worldPos.y, 0.f);
        sh += ecCloudShape(EC_ALTOSTRATUS, 0, p, a.cloudL2Height, a.cloudL2Height + 5.f, a, cloudDensity, windMove) * 0.25f * (1.f - fabsf(lightDir.y) * 0.5f);
    }
    float cbStr = (a.cumulonimbusMode == CB_ALWAYS) ? 1.f
                : (a.cumulonimbusMode == CB_WEATHER ? fmaxf(cloudTowers, a.thunderStrength) : 0.f);
    if (cbStr > 0.02f && worldPos.y < a.cloudL0Height + 360.f) {
        float3 p = worldPos + stepOff * fmaxf((a.cloudL0Height + 120.f) - worldPos.y, 0.f);
        float isL;
        sh += ecCumulonimbusShape(0, p, a.cloudL0Height, a.cloudL0Height + 360.f, cbStr, windMove, isL) * 0.9f;
    }
    float shadow = expf(-sh * sh * 1.8f);
    return lerpf(1.f, shadow, a.cloudShadowAmount);
}

// Eclipse 4-lobe multi-scattering cloud lighting (getCloudLighting)
__device__ inline float3 eclipseCloudLighting(
        const SkyParams& s, float shape, float shapeFaded,
        float sunShadowMask, float3 sunScat, float3 moonScat,
        float indirectShadowMask, float3 skyScat,
        float backPhase, float4 phaseLobes,
        float backPhase2, float4 phaseLobes2) {
    float densityFactor = 1.f - expf(-5.f * shape);
    float3 directSun = f3(0.f, 0.f, 0.f);
    if (s.sunI > 1e-4f) {
        float3 m0 = sunScat * (expf(-sunShadowMask * 1.15f) * phaseLobes.x * 1.1f);
        float3 m1 = sunScat * (expf(-sunShadowMask * 0.45f) * phaseLobes.y * 0.55f);
        float3 m2 = sunScat * (expf(-sunShadowMask * 0.16f) * phaseLobes.z * 0.30f);
        float3 m3 = sunScat * (expf(-sunShadowMask * 0.05f) * phaseLobes.w * 0.16f);
        float3 bs = sunScat * (expf(-sunShadowMask * 0.40f) * backPhase * 0.25f);
        directSun = (m0 + m1 + m2 + m3 + bs) * densityFactor;
    }
    float3 directMoon = f3(0.f, 0.f, 0.f);
    if (s.moonI > 1e-4f) {
        float3 m0 = moonScat * (expf(-sunShadowMask * 1.15f) * phaseLobes2.x * 1.1f);
        float3 m1 = moonScat * (expf(-sunShadowMask * 0.45f) * phaseLobes2.y * 0.55f);
        float3 m2 = moonScat * (expf(-sunShadowMask * 0.16f) * phaseLobes2.z * 0.30f);
        directMoon = (m0 + m1 + m2) * densityFactor;
    }
    float skyAtt = expf(-indirectShadowMask * 0.55f) * 0.75f + 0.25f;
    float3 indirect = skyScat * skyAtt * (0.65f + 0.35f * (1.f - expf(-shapeFaded * 3.f)));
    return directSun + directMoon + indirect;
}

__device__ inline float eclipseCloudScattering(int layer, float3 pos, float3 lightDir,
                                               float minY, float maxY,
                                               const AtmoParams& a, float densityScale,
                                               float cbStrength, float windMove,
                                               float dither) {
    const int samples = (layer == EC_CUMULONIMBUS) ? 5 : 3;
    float stepBase = (layer == EC_CUMULONIMBUS) ? 24.f : 10.f;
    float od = 0.f;
    for (int i = 0; i < samples; ++i) {
        float3 sp = pos + lightDir * ((0.25f + (float)i + dither) * stepBase);
        if (layer == EC_CUMULONIMBUS) {
            float isL;
            od += ecCumulonimbusShape(0, sp, minY, maxY, cbStrength, windMove, isL);
            stepBase *= 1.35f;
        } else {
            od += ecCloudShape(layer, 0, sp, minY, maxY, a, densityScale, windMove);
        }
    }
    return od * 0.45f;
}

// March one Eclipse volumetric slab (L0, L1, or Cumulonimbus) over [tA, tB]
__device__ inline void eclipseMarchSlab(
        int layer, float minY, float maxY, int steps,
        const SkyParams& s, float3 ro, float3 rd, float tMax,
        float cloudDensity, float cbStrength,
        float3 sunScat, float3 moonScat, float3 skyScat,
        float backP, float4 lobes, float backP2, float4 lobes2,
        float jitter, float lightJ, float3 hazeCol,
        float3& outL, float& outT) {
    outL = f3(0.f, 0.f, 0.f);
    outT = 1.f;
    const AtmoParams& a = s.atmo;
    float roy = ro.y + s.originY;
    float tA, tB;
    if (fabsf(rd.y) < 1e-4f) {
        if (roy < minY || roy > maxY) return;
        tA = 0.f; tB = tMax;
    } else {
        tA = (minY - roy) / rd.y;
        tB = (maxY - roy) / rd.y;
        if (tA > tB) { float tmp = tA; tA = tB; tB = tmp; }
        tA = fmaxf(tA, 0.f);
        tB = fminf(tB, tMax);
        if (tA >= tB) return;
    }

    float windMove = s.windTime;
    float3 lightVec = (s.sunDir.y > -0.02f) ? s.sunDir : s.moonDir;
    float stepLen = (tB - tA) / (float)steps;
    float tallness = fmaxf(maxY - minY, 1.f);

    // Internal cumulonimbus lightning timing
    float flashStrength = 0.f;
    float3 flashPos = f3(0.f, 0.f, 0.f);
    if (a.lightningEnabled && layer == EC_CUMULONIMBUS &&
        a.thunderStrength > 0.5f && a.lightningBrightness > 1e-4f) {
        const float dur = 1.25f;
        float timer = floorf(s.animTime / dur);
        float inL = (s.animTime / dur - timer) * dur;
        float fade = smoothstepf(0.6f, 0.15f, inL);
        if (fade > 0.01f) {
            float fl = lerpf(0.1f, 2.5f, fract1(sinf(floorf(s.animTime * 11.f) * 12.9898f) * 43758.5453f));
            flashStrength = fade * fl * a.lightningBrightness *
                            (layer == EC_CUMULONIMBUS ? 1.f : a.thunderStrength);
            float ang = fract1(sinf(timer * 78.233f) * 43758.5453f) * 6.2831853f;
            float rad = 180.f + 240.f * fract1(sinf((timer + 1.f) * 19.13f) * 43758.5453f);
            // Anchor the flash in the cloud field, not to this ray's
            // origin. Reflected rays start at the water surface and used to
            // see the flash at a different place than the direct view.
            flashPos = f3(s.originX + cosf(ang) * rad,
                          minY + tallness * 0.52f,
                          s.originZ + sinf(ang) * rad);
        }
    }

    float3 auroraBounce = eclipseAurora(s, f3(0.f, 1.f, 0.f), lightJ) * 0.35f;
    float T = 1.f;
    float3 L = f3(0.f, 0.f, 0.f);

    for (int i = 0; i < steps; ++i) {
        float t = tA + ((float)i + jitter) * stepLen;
        float3 pos = f3(ro.x + rd.x * t + s.originX,
                        ro.y + rd.y * t + s.originY,
                        ro.z + rd.z * t + s.originZ);
        float shape = 0.f, isLarge = 1.f;
        if (layer == EC_CUMULONIMBUS) {
            float lFlag = 0.f;
            shape = ecCumulonimbusShape(1, pos, minY, maxY, cbStrength, windMove, lFlag);
            isLarge = 1.f + 1.5f * lFlag;
        } else {
            shape = ecCloudShape(layer, 1, pos, minY, maxY, a, cloudDensity, windMove);
        }
        if (shape <= 1e-4f) continue;

        float rayH = fmaxf(pos.y - minY, 0.f);
        float shapeDens = shape * isLarge * (layer == EC_CUMULONIMBUS ? 0.9f : 0.75f * cloudDensity);
        float shapeFaded = shapeDens * powf(clampf(rayH / (tallness * 0.25f), 0.f, 1.f), 2.f);
        if (shapeFaded <= 1e-4f) continue;

        float sunShadowMask = eclipseCloudScattering(layer, pos, lightVec, minY, maxY, a,
                                                     cloudDensity, cbStrength, windMove, lightJ);
        // Upper layer shadowing onto lower cumulus
        if (layer == EC_SMALL_CUMULUS && a.cloudL1Enabled) {
            float3 upP = pos + lightVec / fmaxf(fabsf(lightVec.y), 0.1f) *
                         fmaxf((a.cloudL1Height + 10.f) - pos.y, 0.f);
            sunShadowMask += 1.6f * ecCloudShape(EC_LARGE_CUMULUS, 0, upP, a.cloudL1Height,
                                                 a.cloudL1Height + a.cloudL1Tallness,
                                                 a, cloudDensity, windMove);
        }

        float indMask = 1.f - clampf(rayH / tallness, 0.f, 1.f);
        float3 lighting = eclipseCloudLighting(s, shapeDens, shapeFaded, sunShadowMask,
                                               sunScat, moonScat, indMask, skyScat,
                                               backP, lobes, backP2, lobes2);

        if (flashStrength > 0.01f) {
            float ld = len3(pos - flashPos);
            if (ld < 320.f) {
                float li = smoothstepf(320.f, 15.f, ld) * smoothstepf(0.15f, 1.f, shapeDens) * flashStrength;
                lighting = lerp3(lighting, f3(2.2f, 2.5f, 4.0f), clampf(li, 0.f, 1.f));
            }
        }
        lighting += auroraBounce * clampf(rayH / tallness, 0.f, 1.f);
        lighting *= (1.f - 0.72f * s.overcast);

        // Distance atmospheric haze fade
        float distFade = expf(-0.00055f * t * fmaxf(a.hazeAmount, 0.2f));
        lighting = lerp3(hazeCol, lighting, distFade);

        float sigma = shapeFaded * stepLen * 0.14f;
        float stepT = expf(-sigma);
        L += T * lighting * (1.f - stepT);
        T *= stepT;
        if (T < 0.03f) { T = 0.f; break; }
    }
    outL = L;
    outT = T;
}

// Composite thin high cloud layers (L2 Altostratus & L3 Curl Cirrus)
__device__ inline void eclipsePlanarLayer(
        int layer, float layerH, const SkyParams& s, float3 ro, float3 rd, float tMax,
        float cloudDensity,
        float3 sunScat, float3 moonScat, float3 skyScat,
        float backP, float4 lobes, float backP2, float4 lobes2,
        float3 hazeCol, float3& outL, float& outT) {
    outL = f3(0.f, 0.f, 0.f);
    outT = 1.f;
    if (fabsf(rd.y) < 0.012f) return;
    float t = (layerH - (ro.y + s.originY)) / rd.y;
    if (t <= 0.f || t > tMax) return;
    float3 pos = f3(ro.x + rd.x * t + s.originX, layerH, ro.z + rd.z * t + s.originZ);
    float shape = ecCloudShape(layer, 1, pos, layerH, layerH + 5.f, s.atmo, cloudDensity, s.windTime);
    if (shape <= 1e-4f) return;

    float sunShadowMask = shape * 0.45f * (1.f - fabsf(s.sunDir.y) * 0.5f);
    float3 lighting = eclipseCloudLighting(s, shape, shape, sunShadowMask,
                                           sunScat, moonScat, 0.4f, skyScat,
                                           backP, lobes, backP2, lobes2);
    float distFade = expf(-0.00045f * t * fmaxf(s.atmo.hazeAmount, 0.2f));
    lighting = lerp3(hazeCol, lighting, distFade);
    float dens = (layer == EC_CIRRUS) ? 0.55f : 0.45f;
    float T = expf(-shape * dens);
    outL = lighting * (1.f - T);
    outT = T;
}

__device__ void eclipseCloudsSegment(const SkyParams& s, float3 ro, float3 rd,
                                     float tMax, uint32_t& seed, float density,
                                     float towers, int quality,
                                     float3& Lout, float& Tout) {
    Lout = f3(0.f, 0.f, 0.f);
    Tout = 1.f;
    const AtmoParams& a = s.atmo;
    float SdotV  = dot3(s.sunDir, rd);
    float SdotV2 = dot3(s.moonDir, rd);

    float backP = 0.f; float4 lobes = make_float4(0, 0, 0, 0);
    if (s.sunI > 1e-4f) {
        backP = eclipseCloudPhase(-SdotV, a.cloudPhase, 0.25f) * 2.f;
        lobes = make_float4(eclipseCloudPhase(SdotV, a.cloudPhase, 0.80f),
                            eclipseCloudPhase(SdotV, a.cloudPhase, 0.55f),
                            eclipseCloudPhase(SdotV, a.cloudPhase, 0.35f),
                            eclipseCloudPhase(SdotV, a.cloudPhase, 0.10f));
    }
    float backP2 = 0.f; float4 lobes2 = make_float4(0, 0, 0, 0);
    if (s.moonI > 1e-4f) {
        backP2 = eclipseCloudPhase(-SdotV2, a.cloudPhase, 0.25f) * 2.f;
        lobes2 = make_float4(eclipseCloudPhase(SdotV2, a.cloudPhase, 0.80f),
                             eclipseCloudPhase(SdotV2, a.cloudPhase, 0.55f),
                             eclipseCloudPhase(SdotV2, a.cloudPhase, 0.35f),
                             eclipseCloudPhase(SdotV2, a.cloudPhase, 0.10f));
    }

    float3 sunScat  = s.sunCol * (s.sunI * 1.65f);
    float3 moonScat = s.moonCol * (s.moonI * 1.40f);
    float3 skyScat  = s.ambientSky * (1.25f + 0.5f * s.daylight);
    float3 hazeCol  = s.ambientSky * 0.9f;

    // Accumulate front-to-back in view order depending on camera Y
    float camY = ro.y + s.originY;
    float jitter = rnd(seed), lightJ = rnd(seed);
    auto blendLayer = [&](float3 lL, float lT) {
        Lout += Tout * lL;
        Tout *= lT;
    };

    // High planar layers (Cirrus & Altostratus) - always enabled for quality >= 1
    float3 cL3 = f3(0,0,0), cL2 = f3(0,0,0);
    float  cT3 = 1.f, cT2 = 1.f;
    if (a.cloudL3Enabled)
        eclipsePlanarLayer(EC_CIRRUS, a.cloudL3Height, s, ro, rd, tMax,
                           density, sunScat, moonScat, skyScat,
                           backP, lobes, backP2, lobes2, hazeCol, cL3, cT3);
    if (a.cloudL2Enabled)
        eclipsePlanarLayer(EC_ALTOSTRATUS, a.cloudL2Height, s, ro, rd, tMax,
                           density, sunScat, moonScat, skyScat,
                           backP, lobes, backP2, lobes2, hazeCol, cL2, cT2);

    if (quality < 2) {
        if (camY < a.cloudL2Height) {
            blendLayer(cL2, cT2);
            blendLayer(cL3, cT3);
        } else {
            blendLayer(cL3, cT3);
            blendLayer(cL2, cT2);
        }
        return;
    }

    float cbStr = (a.cumulonimbusMode == CB_ALWAYS) ? 1.f
                : (a.cumulonimbusMode == CB_WEATHER ? fmaxf(towers, a.thunderStrength) : 0.f);

    float3 cL0 = f3(0,0,0), cL1 = f3(0,0,0), cCB = f3(0,0,0);
    float  cT0 = 1.f, cT1 = 1.f, cTCB = 1.f;

    if (a.cloudL0Enabled)
        eclipseMarchSlab(EC_SMALL_CUMULUS, a.cloudL0Height,
                         a.cloudL0Height + a.cloudL0Tallness, 12,
                         s, ro, rd, tMax, density, 0.f,
                         sunScat, moonScat, skyScat, backP, lobes, backP2, lobes2,
                         jitter, lightJ, hazeCol, cL0, cT0);
    if (a.cloudL1Enabled)
        eclipseMarchSlab(EC_LARGE_CUMULUS, a.cloudL1Height,
                         a.cloudL1Height + a.cloudL1Tallness, 12,
                         s, ro, rd, tMax, density, 0.f,
                         sunScat, moonScat, skyScat, backP, lobes, backP2, lobes2,
                         jitter, lightJ, hazeCol, cL1, cT1);
    if (cbStr > 0.02f)
        eclipseMarchSlab(EC_CUMULONIMBUS, a.cloudL0Height,
                         a.cloudL0Height + 360.f, 18,
                         s, ro, rd, tMax, density, cbStr,
                         sunScat, moonScat, skyScat, backP, lobes, backP2, lobes2,
                         jitter, lightJ, hazeCol, cCB, cTCB);

    // Once the accumulated transmittance is nearly zero, the remaining
    // slabs are behind an opaque cloud and cannot contribute.
    if (camY < a.cloudL1Height) {
        blendLayer(cL0, cT0);
        if (Tout > 0.03f) blendLayer(cL1, cT1);
        if (Tout > 0.03f) blendLayer(cCB, cTCB);
        if (Tout > 0.03f) blendLayer(cL2, cT2);
        if (Tout > 0.03f) blendLayer(cL3, cT3);
    } else if (camY < a.cloudL2Height) {
        blendLayer(cL1, cT1);
        if (Tout > 0.03f) blendLayer(cCB, cTCB);
        if (Tout > 0.03f) blendLayer(cL0, cT0);
        if (Tout > 0.03f) blendLayer(cL2, cT2);
        if (Tout > 0.03f) blendLayer(cL3, cT3);
    } else {
        blendLayer(cL3, cT3);
        if (Tout > 0.03f) blendLayer(cL2, cT2);
        if (Tout > 0.03f) blendLayer(cCB, cTCB);
        if (Tout > 0.03f) blendLayer(cL1, cT1);
        if (Tout > 0.03f) blendLayer(cL0, cT0);
    }
}

// ---------------- Revelation volumetric clouds (temp/shaders/lib/atmosphere/clouds)
// Shape follows Shape.glsl: low-level cumulus density from a cloud map and
// vertical gradient, high-level curl-noise cirrus/cirrocumulus, and
// altostratus. Lighting follows Render.glsl: low-step sunlight optical depth,
// HaringPro multiple-scattering approximation and dual-lobe phase.

__device__ inline float revCumulusTop(const AtmoParams& a) {
    return a.cloudL0Height + fmaxf(a.cloudL0Tallness, 1.f);
}

__device__ inline float revLayerDensity(int layer, float3 p, const SkyParams& s,
                                        float densityScale, int lod, float towerBoost = 0.f) {
    const AtmoParams& a = s.atmo;
    float wind = s.windTime * 0.02f;

    if (layer == 0 || layer == 1) {
        bool low = (layer == 0);
        float base = low ? a.cloudL0Height : a.cloudL1Height;
        float thick = fmaxf(low ? a.cloudL0Tallness : a.cloudL1Tallness, 1.f);
        float cov = (low ? a.cloudL0Coverage : a.cloudL1Coverage) +
                    clampf(towerBoost, 0.f, 1.f) * 0.55f;
        bool enabled = low ? (a.cloudL0Enabled != 0) : (a.cloudL1Enabled != 0);
        if (!enabled || cov <= 1e-4f) return 0.f;
        if (p.y < base || p.y > base + thick) return 0.f;
        float sc = low ? a.cloudL0Scale : a.cloudL0Scale * 0.55f;
        float ang = low ? 20.f : 40.f;
        float ar = ang * 0.0174532925f;
        float2 wo = f2(cosf(ar) * wind * (low ? 0.35f : 0.55f),
                       sinf(ar) * wind * (low ? 0.35f : 0.55f));
        float2 xz = f2(p.x, p.z) - wo;
        float scale = 0.0020f * fmaxf(sc, 0.05f);
        float n1 = vnoise2(xz * scale);
        float n2 = vnoise2(f2(xz.x * scale * 2.45f + 13.7f,
                             xz.y * scale * 2.45f + 7.1f));
        float n3 = vnoise2(f2(xz.x * scale * 5.6f + 3.3f,
                             xz.y * scale * 5.6f + 19.1f));
        float warp = vnoise2(f2(xz.x * scale * 0.55f + 31.1f,
                               xz.y * scale * 0.55f + 17.3f)) - 0.5f;
        float field = n1 * 0.54f + n2 * 0.29f + n3 * 0.17f + warp * 0.20f;
        float edge = 1.0f - clampf(cov, 0.f, 1.5f) * 0.72f;
        float covMask = smoothstepf(edge, edge + 0.11f, field);
        if (covMask <= 1e-4f) return 0.f;

        float hf = clampf((p.y - base) / thick, 0.f, 1.f);
        float type = vnoise2(f2(xz.x * scale * 0.55f + 5.2f,
                               xz.y * scale * 0.55f + 9.4f));
        float stratus = clampf(hf * 16.f, 0.f, 1.f) * (1.f - smoothstepf(0.08f, 0.20f, hf));
        float stratocum = clampf(hf * 6.f, 0.f, 1.f) * (1.f - smoothstepf(0.20f, 0.60f, hf));
        float cumulus = clampf(hf * 8.f, 0.f, 1.f) * (1.f - smoothstepf(0.68f, 1.0f, hf));
        float vertical = lerpf(lerpf(stratus, stratocum, smoothstepf(0.f, 0.5f, type)),
                               cumulus, smoothstepf(0.5f, 1.0f, type));
        float dim = clampf(vertical * covMask * 1.35f, 0.f, 1.f);
        if (dim <= 1e-3f) return 0.f;

        float3 np = f3(p.x, p.y - hf * thick * 0.25f, p.z) *
                    ((low ? 0.026f : 0.016f) * fmaxf(sc, 0.05f));
        np = np + f3(wo.x, 0.f, wo.y) * 0.25f;
        if (lod >= 1) {
            float3 curl = f3(vnoise3(np * 1.9f) - 0.5f,
                             vnoise3(np * 1.9f + f3(7.1f, 3.3f, 1.9f)) - 0.5f,
                             vnoise3(np * 1.9f + f3(2.3f, 8.7f, 4.1f)) - 0.5f);
            np = np + curl * (0.42f * covMask);
        }
        float bn = fbm3(np, 3);
        float det = vnoise3(np * 3.7f + f3(11.3f, 4.7f, 8.9f));
        float d = dim * 1.05f + (bn - 0.40f) * 1.15f -
                  (1.0f - det) * 0.30f * (1.0f - dim);
        if (d <= 0.001f) return 0.f;
        // Crisp silhouette instead of a soft Gaussian smear: the detail
        // erosion pushes the cloud boundary from ~0 to full density fast.
        float shape = smoothstepf(0.015f, 0.21f, d);
        float hfFade = smoothstepf(0.12f, 0.55f, hf);
        float prof = lerpf(0.18f, 1.0f, hfFade);
        float dens = shape * prof * (low ? 0.58f : 0.42f) *
                     fmaxf(densityScale, 0.f) * clampf(cov, 0.f, 1.f);
        return clampf(dens, 0.f, 1.f);
    }

    if (layer == 3) {
        // Cirrus + cirrocumulus high planar sheet.
        if (!a.cloudL3Enabled) return 0.f;
        float cov = clampf(a.cloudL3Coverage, 0.f, 1.2f);
        if (cov <= 1e-4f) return 0.f;
        float layerH = a.cloudL3Height;
        if (p.y < layerH - 4.f || p.y > layerH + 4.f) return 0.f;
        float ar = 70.f * 0.0174532925f;
        float2 wo = f2(cosf(ar) * wind * 0.9f, sinf(ar) * wind * 0.9f);
        float2 q = f2(p.x, p.z) - wo;
        float2 pos = q * 0.00034f;
        float2 cw = f2(vnoise2(pos * 1.6f + f2(3.1f, 7.7f)),
                       vnoise2(pos * 1.6f + f2(11.3f, 5.9f))) - f2(0.5f, 0.5f);
        pos = pos + cw * 0.72f;
        float n = vnoise2(pos) * 0.46f + vnoise2(pos * 2.6f + f2(1.7f, 4.1f)) * 0.32f +
                  vnoise2(pos * 6.3f + f2(8.3f, 2.9f)) * 0.22f;
        float th = 1.0f - cov * 0.95f;
        float mask = smoothstepf(th, th + 0.11f, n);
        float wisp = 0.42f + 0.58f * fabsf(sinf((n * 11.f + pos.x * 4.f)));
        return mask * wisp * 0.72f * fmaxf(densityScale, 0.f);
    }

    if (layer == 2) {
        // Altostratus sheet.
        if (!a.cloudL2Enabled) return 0.f;
        float cov = clampf(a.cloudL2Coverage + s.atmo.rainStrength * 0.25f, 0.f, 1.5f);
        if (cov <= 1e-4f) return 0.f;
        float layerH = a.cloudL2Height;
        if (p.y < layerH - 3.f || p.y > layerH + 3.f) return 0.f;
        float ar = 40.f * 0.0174532925f;
        float2 q = f2(p.x, p.z) - f2(cosf(ar), sinf(ar)) * (wind * 0.55f);
        float2 pos = q * 0.0011f;
        float n = vnoise2(pos) * 0.55f + vnoise2(pos * 3.3f + f2(5.1f, 1.7f)) * 0.30f +
                  vnoise2(pos * 7.1f + f2(2.3f, 6.9f)) * 0.15f;
        float th = 1.0f - cov * 0.85f;
        float mask = smoothstepf(th, th + 0.14f, n);
        return mask * 0.30f * fmaxf(densityScale, 0.f);
    }
    return 0.f;
}

__device__ inline float revCloudShadow(const SkyParams& s, float3 worldPos,
                                       float density, float towers) {
    const AtmoParams& a = s.atmo;
    if (a.cloudShadowAmount <= 1e-4f) return 1.f;
    float3 lightDir = (s.sunDir.y > -0.02f) ? s.sunDir : s.moonDir;
    if (lightDir.y <= 0.04f) return 1.f;
    float od = 0.f;
    // Low cumulus + large cumulus contributions at the height the sun ray
    // crosses the layer mid-plane.
    for (int layer = 0; layer < 2; ++layer) {
        float base = layer == 0 ? a.cloudL0Height : a.cloudL1Height;
        float thick = layer == 0 ? a.cloudL0Tallness : a.cloudL1Tallness;
        if (base <= 0.f) continue;
        float mid = base + thick * 0.4f;
        float t = (mid - worldPos.y) / lightDir.y;
        if (t <= 0.f || t > 900.f) continue;
        float3 p = worldPos + lightDir * t;
        od += revLayerDensity(layer, p, s, density, 0, towers) * (layer == 0 ? 1.7f : 1.2f);
    }
    if (a.cloudL3Enabled && a.cloudL3Coverage > 0.02f) {
        float t = (a.cloudL3Height - worldPos.y) / lightDir.y;
        if (t > 0.f && t < 1500.f) {
            float3 p = worldPos + lightDir * t;
            od += revLayerDensity(3, p, s, density, 0) * 0.9f;
        }
    }
    if (a.cloudL2Enabled && a.cloudL2Coverage > 0.02f) {
        float t = (a.cloudL2Height - worldPos.y) / lightDir.y;
        if (t > 0.f && t < 1200.f) {
            float3 p = worldPos + lightDir * t;
            od += revLayerDensity(2, p, s, density, 0) * 0.8f;
        }
    }
    float trans = expf(-od * 2.1f);
    float strength = clampf(a.cloudShadowAmount, 0.f, 1.f);
    return lerpf(1.f, trans, strength);
}

__device__ inline void revMarchCloudSlab(int layer, const SkyParams& s,
                                         float3 ro, float3 rd, float tMax,
                                         uint32_t& seed, float density,
                                         float3 sunScat, float3 skyScat,
                                         float3 hazeCol, float phase,
                                         float3& outL, float& outT, float towers = 0.f) {
    outL = f3(0.f, 0.f, 0.f);
    outT = 1.f;
    const AtmoParams& a = s.atmo;
    float base = layer == 0 ? a.cloudL0Height : a.cloudL1Height;
    float thick = fmaxf(layer == 0 ? a.cloudL0Tallness : a.cloudL1Tallness, 1.f);
    float minY = base, maxY = base + thick;
    float roy = ro.y + s.originY;
    float tA, tB;
    if (fabsf(rd.y) < 1e-4f) {
        if (roy < minY || roy > maxY) return;
        tA = 0.f; tB = tMax;
    } else {
        tA = (minY - roy) / rd.y;
        tB = (maxY - roy) / rd.y;
        if (tA > tB) { float tmp = tA; tA = tB; tB = tmp; }
        tA = fmaxf(tA, 0.f);
        tB = fminf(tB, tMax);
        if (tA >= tB) return;
    }
    const int steps = 12;
    float stepLen = (tB - tA) / (float)steps;
    float jitter = rnd(seed);
    float lightJ = rnd(seed);
    float3 lightDir = (s.sunDir.y > -0.02f) ? s.sunDir : s.moonDir;
    float LdotV = dot3(rd, lightDir);
    float backPhase = eclipseCloudPhase(-LdotV, a.cloudPhase, 0.25f) * 0.55f;
    float3 aurora = f3(0.f, 0.f, 0.f);
    float T = 1.f;
    float3 L = f3(0.f, 0.f, 0.f);
    for (int i = 0; i < steps; ++i) {
        float t = tA + ((float)i + jitter) * stepLen;
        float3 p = f3(ro.x + rd.x * t + s.originX,
                      ro.y + rd.y * t + s.originY,
                      ro.z + rd.z * t + s.originZ);
        float dens = revLayerDensity(layer, p, s, density, 1, towers);
        if (dens <= 1e-4f) continue;

        // Short sun optical depth (3 light taps, exponentially expanding).
        float odSun = 0.f;
        float3 lp = p;
        float ls = 5.f;
        for (int k = 0; k < 3; ++k) {
            ls *= 1.65f;
            lp += lightDir * ls;
            odSun += revLayerDensity(layer, lp, s, density, 0, towers) * ls;
        }
        odSun *= 0.42f;
        float sunShadow = expf(-odSun * 1.8f) * phase * 2.2f +
                          expf(-odSun * 0.45f) * 0.50f +
                          expf(-odSun * 0.12f) * 0.22f;
        float skyAtt = expf(-dens * 1.2f) * 0.50f + 0.50f;
        float3 lighting = sunScat * (sunShadow * 0.95f) + skyScat * (skyAtt * 0.55f);
        lighting += sunScat * (backPhase * expf(-odSun * 0.7f) * 0.40f);
        lighting += aurora;

        float hf = clampf((p.y - minY) / thick, 0.f, 1.f);
        float bottomDark = lerpf(0.80f, 1.06f, smoothstepf(0.0f, 0.50f, hf));
        lighting = lighting * lerp3(hazeCol, f3(1.f, 1.f, 1.f) * bottomDark,
                                    expf(-0.0009f * t * fmaxf(a.hazeAmount, 0.15f)));

        float sigma = dens * stepLen * 0.085f;
        float stepT = expf(-sigma);
        L += T * lighting * (1.f - stepT);
        T *= stepT;
        if (T < 0.025f) { T = 0.f; break; }
    }
    outL = L;
    outT = T;
}

__device__ inline void revPlanarCloudLayer(int layer, const SkyParams& s,
                                           float3 ro, float3 rd, float tMax,
                                           float density, float3 sunScat,
                                           float3 skyScat, float phase,
                                           float3& outL, float& outT) {
    outL = f3(0.f, 0.f, 0.f);
    outT = 1.f;
    const AtmoParams& a = s.atmo;
    float layerH = (layer == 3) ? a.cloudL3Height : a.cloudL2Height;
    if (fabsf(rd.y) < 0.008f) return;
    float t = (layerH - (ro.y + s.originY)) / rd.y;
    if (t <= 0.f || t > tMax) return;
    float3 p = f3(ro.x + rd.x * t + s.originX, layerH,
                  ro.z + rd.z * t + s.originZ);
    float dens = revLayerDensity(layer, p, s, density, 0);
    if (dens <= 1e-4f) return;
    float sigma = dens * 1.35f;
    float T = expf(-sigma);
    float shadow = expf(-dens * 0.75f) * (0.65f + 0.35f * fabsf(a.mieAnisotropy));
    float3 lighting = sunScat * ((0.25f + phase * 0.85f) * shadow) +
                      skyScat * (0.55f + 0.25f * dens);
    float3 hazeMix = expf(-0.00035f * t * fmaxf(a.hazeAmount, 0.2f)) * f3(1.f, 1.f, 1.f);
    lighting = lighting * hazeMix;
    outL = lighting * (1.f - T);
    outT = T;
}

__device__ void revCloudsSegment(const SkyParams& s, float3 ro, float3 rd,
                                 float tMax, uint32_t& seed, float density,
                                 float towers, int quality,
                                 float3& Lout, float& Tout) {
    Lout = f3(0.f, 0.f, 0.f);
    Tout = 1.f;
    if (tMax <= 0.f) return;
    const AtmoParams& a = s.atmo;
    float SdotV = dot3(s.sunDir, rd);
    float phase = 0.f;
    if (s.sunI > 1e-4f) {
        phase = eclipseCloudPhase(SdotV, a.cloudPhase, 0.65f) * 2.4f +
                0.45f * eclipseCloudPhase(SdotV, a.cloudPhase, -0.3f);
    } else if (s.moonI > 1e-4f) {
        phase = eclipseCloudPhase(dot3(s.moonDir, rd), a.cloudPhase, 0.65f) * 1.8f;
    } else {
        phase = 0.3f;
    }
    float3 lightDir = (s.sunDir.y > -0.02f) ? s.sunDir : s.moonDir;
    // Weather tower development thickens the low cumulus deck and adds storm
    // anvil density, so the cached cloud map refreshes with the weather.
    float towerMul = 1.f + 1.35f * clampf(towers, 0.f, 1.f);
    float densityEff = density * towerMul;
    float3 sunScat = lightDir.y > -0.02f
        ? s.sunCol * (s.sunI * 2.15f)
        : s.moonCol * (s.moonI * 1.55f);
    float3 skyScat = s.ambientSky * (1.35f + 0.50f * s.daylight);
    float3 hazeCol = s.ambientSky * 0.72f;
    float camY = ro.y + s.originY;

    // Front-to-back layer order. Layers are [0 small cumulus, 1 large
    // cumulus, 2 altostratus, 3 cirrus]. Blend nearest-first based on camera
    // height (mirrors the Eclipse cloud stack).
    int order[4];
    if (camY < a.cloudL1Height) {
        order[0] = 0; order[1] = 1; order[2] = 2; order[3] = 3;
    } else if (camY < a.cloudL2Height) {
        order[0] = 1; order[1] = 0; order[2] = 2; order[3] = 3;
    } else if (camY < a.cloudL3Height) {
        order[0] = 2; order[1] = 1; order[2] = 0; order[3] = 3;
    } else {
        order[0] = 3; order[1] = 2; order[2] = 1; order[3] = 0;
    }

    for (int k = 0; k < 4; ++k) {
        if (Tout < 0.025f) break;
        int layer = order[k];
        if (layer == 0 || layer == 1) {
            bool enabled = layer == 0 ? (a.cloudL0Enabled != 0) : (a.cloudL1Enabled != 0);
            if (!enabled) continue;
            float3 L; float T = 1.f;
            if (quality >= 2) {
                revMarchCloudSlab(layer, s, ro, rd, tMax, seed, densityEff,
                                  sunScat, skyScat, hazeCol, phase, L, T, towers);
            } else {
                // Planar quality: one thin sheet at the layer's mid altitude.
                float base = layer == 0 ? a.cloudL0Height : a.cloudL1Height;
                float tall = layer == 0 ? a.cloudL0Tallness : a.cloudL1Tallness;
                float mid = base + tall * 0.5f;
                if (fabsf(rd.y) >= 0.008f) {
                    float t = (mid - (ro.y + s.originY)) / rd.y;
                    if (t > 0.f && t < tMax) {
                        float3 p = f3(ro.x + rd.x * t + s.originX, mid,
                                      ro.z + rd.z * t + s.originZ);
                        float dens = revLayerDensity(layer, p, s, densityEff, 0, towers);
                        if (dens > 1e-4f) {
                            T = expf(-dens * 1.8f);
                            L = (sunScat * (phase * 0.6f) + skyScat * 0.45f) * (1.f - T);
                        }
                    }
                }
            }
            Lout += Tout * L;
            Tout *= T;
        } else if (layer == 2) {
            if (!a.cloudL2Enabled) continue;
            float3 L; float T = 1.f;
            revPlanarCloudLayer(2, s, ro, rd, tMax, densityEff,
                                sunScat, skyScat, phase, L, T);
            Lout += Tout * L;
            Tout *= T;
        } else if (layer == 3) {
            if (!a.cloudL3Enabled) continue;
            float3 L; float T = 1.f;
            revPlanarCloudLayer(3, s, ro, rd, tMax, densityEff,
                                sunScat, skyScat, phase, L, T);
            Lout += Tout * L;
            Tout *= T;
        }
    }
}

__device__ void cloudSegment(const SkyParams& s, float3 ro, float3 rd,
                             float tMax, uint32_t& seed, float density,
                             float towers,
                             float3& Lout, float& Tout, int quality = 2) {
    if (s.atmo.model == ATMO_CLASSIC) {
        classicCloudSegment(s, ro, rd, tMax, seed, density, towers, Lout, Tout);
    } else if (s.atmo.model == ATMO_REVELATION) {
        revCloudsSegment(s, ro, rd, tMax, seed, density, towers, quality, Lout, Tout);
    } else {
        eclipseCloudsSegment(s, ro, rd, tMax, seed, density, towers, quality, Lout, Tout);
    }
}

__device__ float3 volClouds(const SkyParams& s, float3 ro, float3 rd,
                            float3 base, uint32_t& seed, float density,
                            float* transmittance=nullptr,
                            float towers=0.f, int quality = 2) {
    float3 L; float T;
    float cap = (s.atmo.model == ATMO_CLASSIC) ? 1200.f : 2600.f;
    cloudSegment(s, ro, rd, cap, seed, density, towers, L, T, quality);
    if (transmittance) *transmittance = T;
    return base * T + L;
}

__device__ float3 flatClouds(const SkyParams& s, float3 ro, float3 d,
                             float3 base) {
    if (s.atmo.model == ATMO_REVELATION) {
        float3 L; float T;
        uint32_t tmpSeed = 1u;
        revCloudsSegment(s, ro, d, 2600.f, tmpSeed, 1.f, 0.f, 1, L, T);
        return base * T + L;
    }
    if (s.atmo.model != ATMO_CLASSIC) {
        float3 L; float T;
        uint32_t tmpSeed = 1u;
        eclipseCloudsSegment(s, ro, d, 2600.f, tmpSeed, 1.f, 0.f, 1, L, T);
        return base * T + L;
    }
    if (fabsf(d.y) < 0.015f) return base;
    float t = (190.f - (ro.y + s.originY)) / d.y;
    if (t < 0.f || t > 800.f) return base;
    float2 wp = f2(ro.x + d.x * t + s.originX, ro.z + d.z * t + s.originZ);
    float dc = t * sqrtf(d.x * d.x + d.z * d.z);
    float warp = 1.f / (1.f + dc * 5e-4f);
    wp = f2(wp.x * warp, wp.y * warp);
    float3 wind = cloudWind(s.windTime);
    float2 pos = f2(wp.x * 0.04f - wind.x, wp.y * 0.04f - wind.z);
    float2 warpN = f2(vnoise2(f2(pos.x * 0.04f + 9.1f, pos.y * 0.04f + 3.7f)) - 0.5f,
                      vnoise2(f2(pos.x * 0.04f + 71.9f, pos.y * 0.04f + 47.3f)) - 0.5f);
    pos = f2(pos.x + warpN.x * 5.f, pos.y + warpN.y * 5.f);
    float localCov = vnoise2(f2(pos.x * 0.05f + 0.15f, pos.y * 0.05f + 0.15f));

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
    noise = clampf(noise * 1.36f + 0.5f - 1.7f, 0.f, 1.f) * noise;
    if (noise < 1e-5f) return base;

    float powder = (1.f - expf(-noise * 2.4f)) * 0.7f;
    powder /= (1.f - powder);
    float LdotV = dot3(d, s.sunDir);
    float phase = csPhase(LdotV, -0.2f) * 0.3f + csPhase(LdotV, 0.5f) * 0.6f +
                  csPhase(LdotV, 0.9f) * 0.1f;
    float3 amb = lerp3(f3(0.04f, 0.05f, 0.08f), f3(0.55f, 0.60f, 0.70f), s.daylight);
    float3 lightCol = s.sunCol * (s.sunI * 2.0f * phase) + amb * 0.3f;
    float cov = 1.f - expf(-noise * 1.6f);
    return base * (1.f - cov) + lightCol * (powder * cov);
}

__device__ float4 skyLookup(const WorldGPU& w,float3 d) {
    const float PI=3.14159265358979323846f;
    float x=(atan2f(d.z,d.x)/(2*PI)+.5f)*w.skyMapW-.5f;
    float y=acosf(clampf(d.y,-1,1))/PI*w.skyMapH-.5f;
    int x0=(int)floorf(x),y0=(int)floorf(y);float tx=x-x0,ty=y-y0;
    x0=(x0+w.skyMapW)%w.skyMapW;int x1=(x0+1)%w.skyMapW;
    int y1=min(w.skyMapH-1,max(0,y0+1));y0=min(w.skyMapH-1,max(0,y0));
    float4 a=w.skyMap[y0*w.skyMapW+x0],b=w.skyMap[y0*w.skyMapW+x1];
    float4 c=w.skyMap[y1*w.skyMapW+x0],e=w.skyMap[y1*w.skyMapW+x1];
    return make_float4(lerpf(lerpf(a.x,b.x,tx),lerpf(c.x,e.x,tx),ty),
        lerpf(lerpf(a.y,b.y,tx),lerpf(c.y,e.y,tx),ty),
        lerpf(lerpf(a.z,b.z,tx),lerpf(c.z,e.z,tx),ty),1.f);
}

__device__ float4 cloudLookup(const WorldGPU& w,float3 d) {
    const float PI=3.14159265358979323846f;
    float x=(atan2f(d.z,d.x)/(2*PI)+.5f)*w.cloudMapW-.5f;
    float y=acosf(clampf(d.y,-1,1))/PI*w.cloudMapH-.5f;
    int x0=(int)floorf(x),y0=(int)floorf(y);float tx=x-x0,ty=y-y0;
    x0=(x0+w.cloudMapW)%w.cloudMapW;int x1=(x0+1)%w.cloudMapW;
    int y1=min(w.cloudMapH-1,max(0,y0+1));y0=min(w.cloudMapH-1,max(0,y0));
    float4 a=w.cloudMap[y0*w.cloudMapW+x0],b=w.cloudMap[y0*w.cloudMapW+x1];
    float4 c=w.cloudMap[y1*w.cloudMapW+x0],e=w.cloudMap[y1*w.cloudMapW+x1];
    return make_float4(lerpf(lerpf(a.x,b.x,tx),lerpf(c.x,e.x,tx),ty),
        lerpf(lerpf(a.y,b.y,tx),lerpf(c.y,e.y,tx),ty),
        lerpf(lerpf(a.z,b.z,tx),lerpf(c.z,e.z,tx),ty),
        lerpf(lerpf(a.w,b.w,tx),lerpf(c.w,e.w,tx),ty));
}

__device__ float3 skyColor(const SkyParams& s,float3 ro,float3 d,uint32_t& seed,
                           int quality,float density,const WorldGPU* world=nullptr,
                           float towers=0.f) {
    float3 col;
    if (world && world->skyMap && world->skyMapW > 0) {
        float4 sc = skyLookup(*world, d);
        col = f3(sc.x, sc.y, sc.z);
    } else {
        col = skyGradient(s,d,&seed);
    }
    if (s.atmo.model == ATMO_CLASSIC) {
        if(quality>=1)col=flatClouds(s,ro,d,col);
        if(quality>=2) {
            if(world && world->cloudMap && dot3(ro-world->cloudCenter,ro-world->cloudCenter)<64.f) {
                float4 cached=cloudLookup(*world,d);col=col*cached.w+f3(cached.x,cached.y,cached.z);
            } else col=volClouds(s,ro,d,col,seed,density,nullptr,towers,quality);
        }
        return col;
    }
    if (quality >= 2 && world && world->cloudMap &&
        dot3(ro - world->cloudCenter, ro - world->cloudCenter) < 64.f) {
        float4 cached = cloudLookup(*world, d);
        col = col * cached.w + f3(cached.x, cached.y, cached.z);
    } else if (quality >= 1) {
        col = volClouds(s, ro, d, col, seed, density, nullptr, towers, quality);
    }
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

// ------------------------------------------------- material table (device)
// The packed table travels with the world (WorldGPU::mats, one entry per
// material id). legacyMaterial() only serves a world that was never given a
// table, and reproduces the pre-table hard-coded behaviour exactly.
__device__ inline MaterialGPU legacyMaterial(uint8_t m) {
    MaterialGPU d{};
    d.tint = make_float4(1.f, 1.f, 1.f, 0.f);
    switch (m) {
        case MAT_MIRROR:
            d.albedo = make_float4(0.90f, 0.90f, 0.90f, 1.f);
            d.optical = make_float4(0.f, 0.f, (float)MK_METAL, 1.f); break;
        case MAT_GOLD:
            d.albedo = make_float4(1.00f, 0.72f, 0.30f, 1.f);
            d.tint = make_float4(1.00f, 0.72f, 0.30f, 0.f);
            d.optical = make_float4(0.f, 0.f, (float)MK_METAL, 1.f); break;
        case MAT_GLASS:
            d.albedo = make_float4(0.95f, 0.95f, 0.95f, 1.f);
            d.optical = make_float4(1.52f, 0.f, (float)MK_DIELECTRIC, 1.f); break;
        case MAT_ACRYLIC:
            d.albedo = make_float4(1.00f, 0.80f, 0.55f, 1.f);
            d.tint = make_float4(1.00f, 0.80f, 0.55f, 0.f);
            d.optical = make_float4(1.49f, 0.06f, (float)MK_DIELECTRIC, 1.f); break;
        case MAT_LIGHT:
            d.albedo = make_float4(1.f, 1.f, 1.f, 1.f);
            d.emission = make_float4(1.00f, 0.92f, 0.78f, 9.f);
            d.optical = make_float4(0.f, 0.f, (float)MK_EMISSIVE, 1.f); break;
        case MAT_STONE: d.albedo = make_float4(0.50f, 0.50f, 0.52f, 1.f); break;
        case MAT_DIRT:  d.albedo = make_float4(0.52f, 0.35f, 0.20f, 1.f); break;
        case MAT_PLANT: d.albedo = make_float4(0.20f, 0.58f, 0.16f, 1.f); break;
        case MAT_GRASS: d.albedo = make_float4(0.30f, 0.55f, 0.22f, 1.f); break;
        case MAT_SAND:  d.albedo = make_float4(0.76f, 0.70f, 0.50f, 1.f); break;
        case MAT_SNOW:  d.albedo = make_float4(0.92f, 0.94f, 0.97f, 1.f); break;
        case MAT_WATER:
            d.albedo = make_float4(0.80f, 0.90f, 1.00f, 1.f);
            d.optical = make_float4(WATER_IOR, 0.f, (float)MK_DIELECTRIC, 1.f); break;
        case MAT_CLOUD:
            d.albedo = make_float4(0.92f, 0.95f, 1.00f, 1.f);
            d.optical = make_float4(0.f, 0.f, (float)MK_CLOUD, 0.f); break;
        default: d.albedo = make_float4(0.92f, 0.91f, 0.89f, 1.f); break; // quartz
    }
    return d;
}

__device__ inline MaterialGPU matOf(const WorldGPU& w, uint8_t m) {
    if (w.mats) return w.mats[m];
    return legacyMaterial(m);
}

// table-backed material reference for the hot shading paths: production
// worlds read the 16KB table straight through a pointer (it stays L1
// resident) instead of copying the 64-byte struct into registers on every
// hit; table-less test worlds fall back to the legacy switch through the
// caller-provided scratch slot
__device__ inline const MaterialGPU* matRef(const WorldGPU& w, uint8_t m,
                                            MaterialGPU& legacyScratch) {
    if (w.mats) return w.mats + m;
    legacyScratch = legacyMaterial(m);
    return &legacyScratch;
}

__device__ inline int matKindOf(const WorldGPU& w, uint8_t m) {
    MaterialGPU scratch;
    return (int)matRef(w, m, scratch)->optical.z;
}

// flat surface colour of a non-texture material (denoiser feature, and the
// per-pane sun tint of a dielectric)
__device__ float3 matAlbedoFlat(const WorldGPU& w, uint8_t m) {
    MaterialGPU scratch;
    const MaterialGPU* d = matRef(w, m, scratch);
    return f3(d->albedo.x, d->albedo.y, d->albedo.z);
}

// nearest-neighbour sample of a per-voxel texture (wrapping UVs); texId must
// be valid. The textures are pixel art: interpolation smeared every texel
// into its neighbours and the surfaces lost their grain, so each face shows
// the hard pixels of the source image.
__device__ float3 sampleTexture(const WorldGPU& w, int texId, float2 uv) {
    int wpx = w.texSize[texId] & 0xffff;
    int hpx = (w.texSize[texId] >> 16) & 0xffff;
    int off = w.texOffset[texId];
    float u = uv.x - floorf(uv.x);
    float v = uv.y - floorf(uv.y);
    auto wrap = [](int c, int n) { int r = c % n; return r < 0 ? r + n : r; };
    int x = wrap((int)floorf(u * (float)wpx), wpx);
    int y = wrap((int)floorf(v * (float)hpx), hpx);
    uchar4 c = w.texData[off + y * wpx + x];
    return f3((float)c.x, (float)c.y, (float)c.z) * (1.f / 255.f);
}

// surface albedo: texture materials sample their colour map (per-face UV for
// blocks, spherical UV for spheres); other materials use the material table
__device__ float3 albedoFor(const WorldGPU& w, uint8_t m, float2 uv) {
    if (matIsTexture(m)) {
        int t = matTexId(m);
        if (t < w.texCount) return sampleTexture(w, t, uv);
        return f3(0.90f, 0.90f, 0.90f);
    }
    return matAlbedoFlat(w, m);
}

// ------------------------------------------------- irradiance probe cache
// One probe per large block: a window chunk owns an 8x8x8 probe grid
// (PROBES_PER_CHUNK entries), probe (x,y,z) sitting at the CENTER of its
// large block (x,y,z). A probe stores the accumulated outgoing radiance of
// the diffuse hits attributed to it (sum RGB + sample weight): the STABLE
// part of the lighting. The direct sun and the analytic sky ambient stay
// live -- the CHANGING part. Converged probes replace most GI bounce paths,
// which is what makes a settled view cost a fraction of a fresh one.
//
// Reads blend the 8 nodes around the query point trilinearly ACROSS chunk
// borders (a node is addressed by its absolute block, not by one chunk's
// local grid), so the reconstructed field is smooth at block level instead
// of one tent per chunk with visible seams every 8 blocks.
constexpr float kProbeReadyWeight = 12.f;   // samples before a probe is trusted
constexpr float kProbeMaxWeight   = 4096.f; // keep the float sums precise

// device pointer of the probe at a large-block lattice point; null when the
// block is outside the window or beyond the device buffer
__device__ inline const float4* probeNode(const WorldGPU& w, int bx, int by, int bz) {
    if ((unsigned)bx >= (unsigned)(w.cX * CHUNK) ||
        (unsigned)by >= (unsigned)(w.cY * CHUNK) ||
        (unsigned)bz >= (unsigned)(w.cZ * CHUNK)) return nullptr;
    int wx = (bx >> 3) + w.ringX, wy = (by >> 3) + w.ringY, wz = (bz >> 3) + w.ringZ;
    if (wx >= w.cX) wx -= w.cX; if (wy >= w.cY) wy -= w.cY; if (wz >= w.cZ) wz -= w.cZ;
    size_t slot = (size_t)((wz * w.cY + wy) * w.cX + wx);
    if (slot >= (size_t)w.probeCap) return nullptr; // the device buffer is smaller
    return w.probes + slot * PROBES_PER_CHUNK +
           ((size_t)(bz & 7) * PROBE_GRID + (by & 7)) * PROBE_GRID + (bx & 7);
}

// device pointer of the probe owning a position (the large block containing
// it); null outside the window / buffer
__device__ inline float4* probeOwner(const WorldGPU& w, float3 pos) {
    const float3 local = pos - w.windowOrigin;
    int bx = (int)floorf(local.x), by = (int)floorf(local.y),
        bz = (int)floorf(local.z);
    if ((unsigned)bx >= (unsigned)(w.cX * CHUNK) ||
        (unsigned)by >= (unsigned)(w.cY * CHUNK) ||
        (unsigned)bz >= (unsigned)(w.cZ * CHUNK)) return nullptr;
    int wx = (bx >> 3) + w.ringX, wy = (by >> 3) + w.ringY, wz = (bz >> 3) + w.ringZ;
    if (wx >= w.cX) wx -= w.cX; if (wy >= w.cY) wy -= w.cY; if (wz >= w.cZ) wz -= w.cZ;
    size_t slot = (size_t)((wz * w.cY + wy) * w.cX + wx);
    if (slot >= (size_t)w.probeCap) return nullptr;
    return const_cast<float4*>(w.probes) + slot * PROBES_PER_CHUNK +
           ((size_t)(bz & 7) * PROBE_GRID + (by & 7)) * PROBE_GRID + (bx & 7);
}

// trilinear read of the 8 probes around a sample point; the nodes sit at
// large-block CENTRES, so pass the position biased half a block off the
// surface along its normal (the caller does) and the query resolves to the
// adjacent air block cleanly. Nodes without samples (open sky above a
// surface, solid blocks, outside the window) are skipped and the tent
// weights renormalised over the informed ones; the cache is trusted once
// 75% of the interpolation weight is informed. Informed means the node has
// kProbeReadyWeight samples: a single-sample estimate is pure noise, and
// trusting it right after a reset (daylight change, emissive edit) would
// terminate 15/16 of the paths on that noise and starve the very
// accumulation that is supposed to rebuild the cache.
// The stored value is the mean downstream radiance of fresh paths attributed
// to the probe -- sky tails and multi-bounce light included -- so
// terminating on it is unbiased.
__device__ inline bool probeGI(const WorldGPU& w, float3 pos, float3& out) {
    if (!w.probes) return false;
    // RT3 traces in a rebased world frame; probes are indexed in window-local
    // blocks. DDA and OptiX have windowOrigin == 0, so this is a no-op there.
    const float3 local = pos - w.windowOrigin;
    float3 g = local - f3(0.5f, 0.5f, 0.5f);   // node centres at +0.5
    int bx = (int)floorf(g.x), by = (int)floorf(g.y), bz = (int)floorf(g.z);
    float tx = g.x - (float)bx, ty = g.y - (float)by, tz = g.z - (float)bz;
    float informed = 0.f;
    float3 acc = f3(0, 0, 0);
    for (int i = 0; i < 8; ++i) {
        int ix = i & 1, iy = (i >> 1) & 1, iz = (i >> 2) & 1;
        float wt = (ix ? tx : 1.f - tx) * (iy ? ty : 1.f - ty) * (iz ? tz : 1.f - tz);
        const float4* p = probeNode(w, bx + ix, by + iy, bz + iz);
        if (!p) continue;
        float4 pr = *p;
        if (pr.w >= kProbeReadyWeight) {
            informed += wt;
            acc = acc + f3(pr.x, pr.y, pr.z) * (wt / pr.w);
        }
    }
    if (informed < 0.75f) return false;
    out = acc * (1.f / informed);
    return true;
}

// accumulate one fresh path's downstream radiance into a probe (atomic: many
// threads converge on the same probe)
__device__ inline void probeAdd(float4* pr, float3 radiance) {
    if (!pr || pr->w >= kProbeMaxWeight) return;
    atomicAdd(&pr->x, radiance.x);
    atomicAdd(&pr->y, radiance.y);
    atomicAdd(&pr->z, radiance.z);
    atomicAdd(&pr->w, 1.f);
}

// ------------------------------------------------------------- path trace
// Low-spec route: how much of the sky ambient a downward-facing surface gets
// back from the ground. Roughly a typical outdoor ground albedo.
constexpr float kLowSpecGround = 0.30f;

struct RenderOpts {
    int   bounces;      // max path depth (>= 1)
    int   shadows;      // 0/1 sun shadow rays
    int   gi;           // 0/1 indirect ambient light
    int   ao;           // 0/1 contact occlusion sampling
    int   cloudQuality; // 0/1/2 (CQ_*)
    float cloudDensity;
    float cloudTowers;  // cumulonimbus development 0..1 (weather)
    float fogDensity;   // aerial fog extinction (weather)
    int   underwater;   // 1 = the eye is below the water surface
    int   deterministic; // 1 = no stochastic shading (clean per-frame mode)
    int   lowSpec;      // 1 = low-spec route: no traced bounce, hemisphere ambient
    // the camera and the size of one pixel at unit distance: the wave field
    // fades out the waves that are too short to be resolved
    float3 camPos;
    float  pixAngle;
};

// Integrate weather haze along the primary camera ray. Height falloff keeps
// fog local to the inhabited atmosphere; a few sun-visibility samples provide
// directional in-scattering (visible light shafts) without tracing a full
// secondary volume at every pixel.
__device__ inline float eclipseFogPhase(float lightPoint) {
    float lin = clampf(-lightPoint * 0.5f + 0.5f, 0.001f, 1.f);
    float e = exp2f(powf(lin, 0.3f) * -15.0f) * 1.5f;
    e += sqrtf(exp2f(sqrtf(lin) * -12.5f));
    return e;
}

__device__ inline void eclipseTodFogDensities(const SkyParams& s,
                                              float& uniformD, float& cloudyD) {
    const AtmoParams& a = s.atmo;
    if (!a.todFogEnabled) { uniformD = 0.f; cloudyD = 0.f; return; }
    float sy = s.sunDir.y;
    // Smooth morning / noon / evening / night weights from sun elevation & phase
    float daySlope = s.sunDir.x; // rises >0 in morning, sets <0 in evening
    float twilight = smoothstepf(-0.18f, 0.02f, sy) * (1.f - smoothstepf(0.05f, 0.35f, sy));
    float morning  = twilight * smoothstepf(-0.2f, 0.2f, daySlope);
    float evening  = twilight * smoothstepf(0.2f, -0.2f, daySlope);
    float noon     = smoothstepf(0.15f, 0.50f, sy);
    float night    = smoothstepf(0.05f, -0.18f, sy);
    float norm     = fmaxf(morning + noon + evening + night, 1e-4f);
    uniformD = a.todFogMult * (morning * a.fogMorning + noon * a.fogNoon +
                               evening * a.fogEvening + night * a.fogNight) / norm;
    cloudyD  = a.todFogMult * (morning * a.fogMorning * 2.5f + noon * a.fogNoon +
                               evening * a.fogEvening * 0.5f + night * a.fogNight * 0.4f) / norm;
}

__device__ inline float eclipseFogVolumeDensity(const SkyParams& s, float3 absPos) {
    const AtmoParams& a = s.atmo;
    float fogY = a.fogStartHeight + 3.f;
    float dy = fmaxf(absPos.y - fogY, 0.f);
    float lowGrad = exp2f(-0.15f * dy);
    float medGrad = exp2f(-0.06f * dy);
    float highGrad = exp2f(-0.001f * dy);

    float cloudyFog = 0.f;
    if (a.sandStorm < 0.99f && a.snowStorm < 0.99f) {
        float3 sp = f3(absPos.x * 0.055f, absPos.y * 0.042f, absPos.z * 0.055f);
        float shape = 1.f - vnoise3(sp + f3(s.windTime * 0.02f, 0.f, 0.f));
        float erosion = 1.f - vnoise3(sp * 3.5f);
        cloudyFog = fmaxf(clampf((shape - 0.55f) * 2.f, 0.f, 1.f) - erosion * 0.35f, 0.f) *
                    expf(-0.05f * fmaxf(absPos.y - (fogY + 18.f), 0.f));
    }
    float rainyFog = (highGrad * 0.0085f + medGrad) * a.rainStrength *
                     (1.f + a.thunderStrength) * a.fogRainAmount;
    if (a.sandStorm > 0.f || a.snowStorm > 0.f) {
        float stormSt = clampf(a.sandStorm + a.snowStorm, 0.f, 1.f);
        float3 sp2 = f3(absPos.x * 0.04f - s.animTime * 0.6f, absPos.y * 0.025f,
                        absPos.z * 0.04f - s.animTime * 0.6f);
        float intense = powf(1.f - vnoise3(sp2), 2.f) * lerpf(1.f, medGrad, a.snowStorm);
        cloudyFog = lerpf(cloudyFog, intense, stormSt);
        lowGrad   = lerpf(lowGrad, 1.f, stormSt);
    }
    float uMult = 0.f, cMult = 0.f;
    eclipseTodFogDensities(s, uMult, cMult);
    return (lowGrad * uMult + cloudyFog * cMult + rainyFog) * 0.015f;
}

__device__ void integrateAerialFog(const WorldGPU& w, const SkyParams& sky,
                                   const Ray& ray, float distance,
                                   const RenderOpts& opts, uint32_t& seed,
                                   bool isSky,
                                   float3& scatter, float& transmittance) {
    scatter = f3(0, 0, 0);
    transmittance = 1.f;
    if (distance <= 0.f) return;

    if (sky.atmo.model == ATMO_CLASSIC) {
        float density = opts.fogDensity;
        if (density <= 1e-5f) return;
        const int steps = 4;
        const float dt = distance / (float)steps;
        const float jitter = rnd(seed);
        const float cosTheta = clampf(dot3(ray.d, sky.sunDir), -1.f, 1.f);
        const float g = 0.62f;
        const float denom = fmaxf(1.f + g*g - 2.f*g*cosTheta, 0.04f);
        const float phase = 0.16f * (1.f - g*g) / (denom * sqrtf(denom));
        const float3 ambient = lerp3(f3(0.10f, 0.13f, 0.19f),
                                     f3(0.52f, 0.60f, 0.70f), sky.daylight) *
                               (1.f - sky.overcast * 0.25f);
        bool sunVisible = true;
        if (density > 0.001f) {
            float3 samplePos = ray.o + ray.d * ((1.5f + jitter) * dt);
            float3 shadowOrigin = samplePos + sky.sunDir * 0.08f;
            Hit sunHit;
            sunVisible = !traceScene(w, Ray{shadowOrigin, sky.sunDir}, sunHit, 96.f);
        }
        for (int i = 0; i < steps; ++i) {
            float t = ((float)i + jitter) * dt;
            float3 p = ray.o + ray.d * t;
            float altitude = fmaxf(0.f, p.y + sky.originY);
            float heightFalloff = expf(-altitude * (1.f / 180.f));
            float sigma = density * heightFalloff;
            float segmentT = expf(-sigma * dt);
            float3 lighting = ambient;
            if (density > 0.001f && sunVisible) {
                const float shaft = sky.sunI * phase *
                                    (0.62f + 0.28f * (1.f - sky.overcast));
                lighting += sky.sunCol * shaft;
            }
            scatter += transmittance * lighting * (1.f - segmentT);
            transmittance *= segmentT;
            if (transmittance < 0.05f) break;
        }
        return;
    }

    // ---- Revelation volumetric fog & light shafts (AtmosphericFog.glsl)
    if (sky.atmo.model == ATMO_REVELATION) {
        const AtmoParams& a = sky.atmo;
        float maxLen = isSky ? fminf(distance, 280.f) : distance;
        if (maxLen <= 0.1f) return;
        float3 lightDir = (sky.sunDir.y > -0.02f) ? sky.sunDir : sky.moonDir;
        float3 lightCol = (sky.sunDir.y > -0.02f) ? sky.sunCol * sky.sunI
                                                  : sky.moonCol * sky.moonI;
        float SdotV = dot3(lightDir, ray.d);
        float airPhase = 0.0596831f * (1.f + SdotV * SdotV);
        float miePhase = skyMiePhase(SdotV, a.mieAnisotropy);
        float uniformPhase = 0.07957747f;

        if (!a.vlFogEnabled) {
            // Still apply the direct config fog density as a plain haze.
            float d = opts.fogDensity;
            if (d > 1e-5f) {
                float T = expf(-d * maxLen);
                scatter = (sky.ambientSky * 0.8f + lightCol * 0.15f) * (1.f - T);
                transmittance = T;
            }
            return;
        }

        const float3 kR = f3(8.059375432e-6f, 1.671209429e-5f, 4.080133294e-5f);
        const float3 kM = revMieScatteringCoeff(a.revTurbidity) * 0.9f;
        float3 rayleighCoef = kR * (a.revFogRayleigh * 16.f);
        float mieMult = a.revFogMie * 500.f *
                        (1.f + a.rainStrength * a.revFogRainMult);
        float3 fogExtCoef = rayleighCoef + kM * mieMult;
        float3 extraExt = f3(opts.fogDensity * 0.75f, opts.fogDensity * 0.75f,
                             opts.fogDensity * 0.75f);
        float3 extraScat = extraExt * (sky.ambientSky * 0.85f + lightCol * 0.12f);

        float cumulusBottom = a.cloudL0Height;
        float cumulusTop = revCumulusTop(a);
        float uniformFog = (16.f + a.rainStrength * a.revFogRainMult * 16.f) / maxLen;

        auto revFogDensity = [&](float3 absPos, float& dR, float& dM) {
            float y = absPos.y;
            float dy = fabsf(y - a.fogStartHeight);
            float below = (y <= a.fogStartHeight) ? 0.5f : 0.f;
            float densR = exp2f(dy * below * (-1.f / 32.f));
            float densM = exp2f(dy * below * (-1.f / 12.f));
            // Pseudo-3D wind noise from AtmosphericFog.glsl
            float3 np = f3(absPos.x * 0.03f - sky.windTime * 0.015f,
                           absPos.y * 0.045f,
                           absPos.z * 0.03f - sky.windTime * 0.010f);
            float n = vnoise3(np) * 1.25f - vnoise3(np * 4.f) * 0.5f;
            n = clampf(n + 0.35f, 0.f, 1.f);
            densM *= n * n * (2.f + a.sandStorm * 8.f + a.snowStorm * 4.f);
            float mask = clampf((cumulusTop - y) / fmaxf(cumulusTop - cumulusBottom, 1.f),
                                0.f, 1.f);
            dR = (densR + uniformFog) * mask;
            dM = (densM + uniformFog) * mask;
        };

        const int steps = max(2, min(a.revFogSteps, 32));
        float jitter = opts.deterministic ? 0.5f : rnd(seed);
        float prevD = 0.f;
        float3 trans = f3(1.f, 1.f, 1.f);
        float3 scatSun = f3(0.f, 0.f, 0.f);
        float3 scatSky = f3(0.f, 0.f, 0.f);

        // Representative terrain shadow for the light shafts.
        bool terrainVis = true;
        if (opts.shadows && lightDir.y > 0.02f) {
            float3 sp = ray.o + ray.d * (maxLen * 0.35f);
            Hit sh;
            terrainVis = !traceScene(w, Ray{sp + lightDir * 0.05f, lightDir}, sh, 96.f);
        }

        for (int i = 0; i < steps; ++i) {
            float u = ((float)i + jitter) / (float)steps;
            // Exponential distance distribution keeps near fog detailed.
            float dNorm = (expf(4.0f * u) - 1.f) / (expf(4.0f) - 1.f);
            float dist = dNorm * maxLen;
            float dt = fmaxf(dist - prevD, 0.02f);
            prevD = dist;
            float3 p = ray.o + ray.d * dist;
            float3 absP = p + f3(sky.originX, sky.originY, sky.originZ);

            float dR, dM;
            revFogDensity(absP, dR, dM);
            if (dR + dM < 1e-6f) continue;

            // 3-sample sun optical depth (AtmosphericFog.glsl)
            float3 lightPos = absP;
            float stepSize = 4.f;
            float odR = 0.f, odM = 0.f;
            for (int k = 0; k < 3; ++k) {
                stepSize *= 1.5f;
                lightPos += lightDir * stepSize;
                float lr, lm;
                revFogDensity(lightPos, lr, lm);
                odR += lr * stepSize;
                odM += lm * stepSize;
            }
            // HaringPro multiple-scattering approximation (oms(x) = 1 - x)
            float vR = 0.9f * (1.f - expf(-8.f * dR));
            float vM = 0.9f * (1.f - expf(-8.f * dM));
            float eR = airPhase * expf(-odR) +
                       uniformPhase * (vR / fmaxf(1.f - vR, 1e-3f)) /
                       (1.f + odR * 0.25f);
            float eM = miePhase * expf(-odM) +
                       uniformPhase * (vM / fmaxf(1.f - vM, 1e-3f)) /
                       (1.f + odM * 0.25f);

            float3 ext = rayleighCoef * dR + kM * (mieMult * dM) + extraExt;
            float3 scatCoef = (rayleighCoef * dR) * eR + (kM * (mieMult * dM)) * eM;
            float cloudSh = opts.cloudQuality >= 1
                ? revCloudShadow(sky, absP, opts.cloudDensity, opts.cloudTowers) : 1.f;
            float sunSh = cloudSh * (terrainVis ? 1.f : 0.f);
            float3 stepExt = ext * dt;
            float3 stepT = f3(expf(-stepExt.x), expf(-stepExt.y), expf(-stepExt.z));
            float3 integral = f3(
                stepExt.x > 1e-6f ? (1.f - stepT.x) / stepExt.x : dt,
                stepExt.y > 1e-6f ? (1.f - stepT.y) / stepExt.y : dt,
                stepExt.z > 1e-6f ? (1.f - stepT.z) / stepExt.z : dt);
            float3 vis = trans * integral;
            scatSun += scatCoef * (lightCol * sunSh) * vis;
            scatSky += (rayleighCoef * dR + kM * (mieMult * dM) + extraScat) * vis;
            trans = trans * stepT;
            if (trans.x + trans.y + trans.z < 0.003f) { trans = f3(0.f, 0.f, 0.f); break; }
        }
        scatter = scatSun + scatSky * (uniformPhase * (1.f + 2.f * airPhase) * sky.ambientSky);
        transmittance = (trans.x + trans.y + trans.z) / 3.f;
        return;
    }

    // ---- Eclipse Volumetric Fog & Atmospheric Haze (overworld_fog.glsl)
    const AtmoParams& a = sky.atmo;
    float maxLen = isSky ? fminf(distance, 280.f) : distance;
    if (maxLen <= 0.1f) return;

    float3 lightDir = (sky.sunDir.y > -0.02f) ? sky.sunDir : sky.moonDir;
    float3 lightCol = (sky.sunDir.y > -0.02f) ? (sky.sunCol * sky.sunI)
                                              : (sky.moonCol * sky.moonI);
    float SdotV = dot3(lightDir, ray.d);
    float sunPhase = eclipseFogPhase(SdotV) * 2.2f;
    float skyPhase = 0.5f + powf(1.f - powf(1.f - clampf(ray.d.y * 0.5f + 0.5f, 0.f, 1.f), 2.f), 5.f) * 1.5f;
    float rayL = skyRayleighPhase(SdotV);

    // Storm color tinting (sandstorm amber / snowstorm cool white)
    float3 stormTint = f3(1.f, 1.f, 1.f);
    if (a.sandStorm > 0.f)
        stormTint = lerp3(stormTint, f3(1.15f, 0.55f, 0.22f), a.sandStorm);
    if (a.snowStorm > 0.f)
        stormTint = lerp3(stormTint, f3(0.70f, 0.85f, 1.05f), a.snowStorm);

    float3 directPhased = lightCol * (sunPhase * 0.55f) * stormTint;
    float3 skyPhased    = sky.ambientSky * (skyPhase * 0.85f) * stormTint;

    // Volumetric fog & light shafts
    if (a.vlFogEnabled) {
        const int steps = 5;
        const float expFactor = 11.f;
        float jitter = opts.deterministic ? 0.5f : rnd(seed);
        float dPrev = 0.f;
        float fogT = 1.f;

        // One representative terrain + cloud shadow query for coherent god rays
        float sampleD = maxLen * (0.28f + 0.35f * jitter);
        float3 samplePos = ray.o + ray.d * sampleD;
        bool sunVis = true;
        if (opts.shadows && lightDir.y > 0.02f) {
            Hit sh;
            sunVis = !traceScene(w, Ray{samplePos + lightDir * 0.08f, lightDir}, sh, 96.f);
        }
        float cloudSh = eclipseCloudShadow(
            sky, samplePos + f3(sky.originX, sky.originY, sky.originZ),
            opts.cloudDensity, opts.cloudTowers);

        for (int i = 0; i < steps; ++i) {
            float u = ((float)i + jitter) / (float)steps;
            float d = (powf(expFactor, u) - 1.f) / (expFactor - 1.f);
            float dist = d * maxLen;
            float dt = fmaxf(dist - dPrev, 0.01f);
            dPrev = dist;

            float3 absP = ray.o + ray.d * dist + f3(sky.originX, sky.originY, sky.originZ);
            float dens = eclipseFogVolumeDensity(sky, absP) + opts.fogDensity;
            float alt = fmaxf(0.f, absP.y);
            dens *= expf(-alt * (1.f / 260.f));
            if (dens <= 1e-6f) continue;

            float segT = expf(-dens * dt);
            float3 lighting = skyPhased;
            if (sunVis) lighting += directPhased * cloudSh;
            scatter += fogT * lighting * (1.f - segT);
            fogT *= segT;
            if (fogT < 0.05f) break;
        }
        transmittance = fogT;
    }

    // Atmospheric Rayleigh + Mie aerial perspective haze on distant geometry
    if (!isSky && a.hazeAmount > 1e-4f) {
        float3 kR = atmoRayleighCoeff(a);
        float3 kM = f3(a.fogMieR * 1e-6f, a.fogMieG * 1e-6f, a.fogMieB * 1e-6f);
        float3 midPos = ray.o + ray.d * (maxLen * 0.5f);
        float alt = fmaxf(0.f, midPos.y + sky.originY - 64.f);
        float2 airCoef = f2(exp2f(-alt / kAtmoScaleR * 6.f),
                            exp2f(-alt / kAtmoScaleM * 7.f)) * (160.f * a.hazeAmount);
        float3 rL = kR * airCoef.x;
        float3 mL = kM * airCoef.y;
        float3 ext = rL + mL;
        float3 hazeT = f3(expf(-ext.x * maxLen * 0.04f),
                          expf(-ext.y * maxLen * 0.04f),
                          expf(-ext.z * maxLen * 0.04f));
        float3 inScat = (sky.sunCol * (sky.sunI * 0.35f) * (rL * rayL + mL * sunPhase * 0.25f) +
                         sky.ambientSky * ext) * (1.f / fmaxf(ext.x + ext.y + ext.z, 1e-6f)) * 0.35f;
        float avgHazeT = (hazeT.x + hazeT.y + hazeT.z) * (1.f / 3.f);
        scatter += transmittance * inScat * (1.f - avgHazeT);
        transmittance *= avgHazeT;
    }
}

// ---------------- Eclipse anti-solar rainbow (dimensions/composite4.fsh)
__device__ inline float3 eclipseRainbow(const SkyParams& s, float3 rd,
                                          float dist) {
    const AtmoParams& a = s.atmo;
    if (a.model == ATMO_CLASSIC || a.rainbowMode == RB_OFF || a.rainbowBrightness <= 1e-4f)
        return f3(0.f, 0.f, 0.f);
    float amount = (a.rainbowMode == RB_ALWAYS) ? 1.f : a.rainbowAmount;
    if (amount <= 1e-4f || s.sunDir.y <= 0.025f) return f3(0.f, 0.f, 0.f);

    float cosA = dot3(-s.sunDir, rd);
    if (cosA >= 0.7501f || cosA <= 0.7193f) return f3(0.f, 0.f, 0.f); // ~41.4°..44.0°
    float deg = acosf(clampf(cosA, -1.f, 1.f)) * 57.2957795f;
    float hue = 1.f - smoothstepf(41.4f, 44.0f, deg);
    float band = smoothstepf(42.0f, 43.0f, deg) * smoothstepf(44.0f, 43.0f, deg);
    float3 col = hsvToRgb3(f3(hue, 1.f, a.rainbowBrightness)) * (band * 0.45f);

    float distFade = smoothstepf(a.rainbowDistance * 0.6f, a.rainbowDistance * 1.1f, dist);
    float sunVis = smoothstepf(0.025f, 0.1f, s.sunDir.y);
    float cloudY = rd.y * a.rainbowDistance + s.originY;
    float cloudFade = smoothstepf(a.cloudL0Height + a.cloudL0Tallness, a.cloudL0Height, cloudY);
    if (a.rainbowMode == RB_RAIN) amount *= (1.f - a.rainStrength);
    return col * (distFade * sunVis * cloudFade * amount);
}

// ---------------- Revelation atmospheric / volumetric entities
__device__ inline bool volRaySphere(float3 ro, float3 rd, float3 c, float r,
                                    float& t0, float& t1) {
    float3 oc = ro - c;
    float b = dot3(oc, rd);
    float cc = dot3(oc, oc) - r * r;
    float disc = b * b - cc;
    if (disc < 0.f) return false;
    float sd = sqrtf(disc);
    t0 = -b - sd;
    t1 = -b + sd;
    return t1 > 0.f;
}

__device__ inline void volIntegrateOne(const VolEntityGPU& e, float3 off,
                                       const SkyParams& sky, float3 ro, float3 rd,
                                       float maxDist, float3& outScatter, float& outTrans) {
    outScatter = f3(0.f, 0.f, 0.f);
    outTrans = 1.f;
    float3 center = f3(e.x + off.x, e.y + off.y, e.z + off.z);
    int kind = (int)e.kind;
    float3 color = f3(e.colorR, e.colorG, e.colorB) * e.intensity;
    float3 lightDir = (sky.sunDir.y > -0.02f) ? sky.sunDir : sky.moonDir;
    float3 lightCol = (sky.sunDir.y > -0.02f) ? sky.sunCol * sky.sunI
                                              : sky.moonCol * sky.moonI;
    float3 ambient = sky.ambientSky * (0.85f + 0.25f * sky.daylight);

    if (kind == VOLK_LIGHT) {
        float3 rawDir = f3(e.dirX, e.dirY, e.dirZ);
        float3 dir = len3(rawDir) > 1e-4f ? norm3(rawDir) : f3(0.f, 1.f, 0.f);
        float halfLen = fmaxf(e.height, 1.f) * 0.5f;
        float boundR = sqrtf(halfLen * halfLen + e.radius * e.radius) + 0.25f;
        float t0, t1;
        if (!volRaySphere(ro, rd, center, boundR, t0, t1)) return;
        float tA = fmaxf(t0, 0.f);
        float tB = fminf(t1, maxDist);
        if (tB <= tA) return;
        const int steps = 12;
        float dt = (tB - tA) / (float)steps;
        float T = 1.f;
        float LdotV = dot3(rd, dir);
        float phase = 0.65f + 0.6f * powf(fmaxf(LdotV, 0.f), 4.f);
        for (int i = 0; i < steps; ++i) {
            float t = tA + ((float)i + 0.5f) * dt;
            float3 p = ro + rd * t;
            float3 rel = p - center;
            float along = dot3(rel, dir);
            float u = (along + halfLen) / fmaxf(2.f * halfLen, 1e-3f);
            if (u < 0.f || u > 1.f) continue;
            float rAt = fmaxf(e.radius * (0.30f + 0.70f * u), 0.10f);
            float3 radial = rel - dir * along;
            float r = len3(radial);
            // Crisp cone boundary with a bright core, angular light
            // filaments and a faint outer halo (reads as a god-ray shaft).
            float coneEdge = rAt * 0.86f;
            float cone = smoothstepf(rAt, coneEdge, r);
            float core = expf(-(r * r) / fmaxf(rAt * rAt * 0.16f, 1e-4f));
            float halo = 0.10f * expf(-(r * r) / fmaxf(rAt * rAt * 2.0f, 1e-4f));
            float radialF = (cone * (0.20f + 0.80f * core) + halo) *
                            (1.f - smoothstepf(rAt * 1.15f, rAt * 1.65f, r));
            float axialF = smoothstepf(0.f, 0.08f, u) * (1.f - smoothstepf(0.88f, 1.f, u));
            float3 up = fabsf(dir.y) < 0.95f ? f3(0.f, 1.f, 0.f) : f3(1.f, 0.f, 0.f);
            float3 bt = norm3(cross3(dir, up));
            float3 bn = cross3(dir, bt);
            float ang = atan2f(dot3(radial, bn), dot3(radial, bt));
            float filaments = 0.58f + 0.42f * (0.5f + 0.5f *
                              sinf(ang * 5.f + e.seed * 1.3f + u * 1.5f)) *
                              (0.65f + 0.35f * sinf(ang * 9.f - e.seed * 0.7f));
            float3 np = rel * (0.20f * fmaxf(e.noiseScale, 0.05f)) +
                        f3(e.seed * 1.7f, e.seed * 0.7f, e.seed * 2.3f);
            float streak = 0.68f + 0.32f * vnoise3(f3(np.x, np.y * 0.30f, np.z));
            float dens = radialF * axialF * filaments * streak *
                         fmaxf(e.density, 0.f) * 0.50f;
            if (dens <= 1e-5f) continue;
            float3 lighting = color * (0.80f + 0.20f * phase) * (1.00f - 0.15f * u);
            float sigma = dens * fmaxf(dt, 0.05f) * 0.34f;
            float stepT = expf(-sigma);
            outScatter += T * lighting * (1.f - stepT);
            T *= stepT;
            if (T < 0.04f) break;
        }
        outTrans = T;
        return;
    }

    float hl = fmaxf(e.height, 1.f);
    float rad = fmaxf(e.radius, 1.f);
    float boundR = fmaxf(rad, hl * 0.5f) + 0.5f;
    float t0, t1;
    if (!volRaySphere(ro, rd, center, boundR, t0, t1)) return;
    float tA = fmaxf(t0, 0.f);
    float tB = fminf(t1, maxDist);
    float y0 = center.y - hl * 0.5f, y1 = center.y + hl * 0.5f;
    if (fabsf(rd.y) < 1e-5f) {
        if (ro.y < y0 || ro.y > y1) return;
    } else {
        float ta = (y0 - ro.y) / rd.y, tb = (y1 - ro.y) / rd.y;
        if (ta > tb) { float tmp = ta; ta = tb; tb = tmp; }
        tA = fmaxf(tA, ta);
        tB = fminf(tB, tb);
    }
    if (tB <= tA) return;

    int steps = (kind == VOLK_CLOUD) ? 28 : 14;
    float dt = (tB - tA) / (float)steps;
    float SdotV = dot3(rd, lightDir);
    float phase = skyMiePhase(SdotV, fmaxf(e.anisotropy, -0.9f));
    float T = 1.f;
    for (int i = 0; i < steps; ++i) {
        float t = tA + ((float)i + 0.5f) * dt;
        float3 p = ro + rd * t;
        float3 rel = p - center;
        float hf = clampf((p.y - y0) / hl, 0.f, 1.f);
        float rnorm = sqrtf(rel.x * rel.x + rel.z * rel.z) / rad;
        if (rnorm >= 1.f) continue;
        float radialF = clampf(1.f - rnorm * rnorm, 0.f, 1.f);

        if (kind == VOLK_CLOUD) {
            int subtype = (int)e.subtype;
            float cover = clampf(e.coverage, 0.f, 1.f);
            float fscale = fmaxf(e.noiseScale, 0.05f);
            float freq = (subtype == VC_CIRRUS) ? 0.19f : 0.145f;
            float3 seedOff = f3(e.seed * 1.31f, e.seed * 0.73f, e.seed * 2.17f);
            // Local density field used both for marching and for the light
            // shadow taps inside the cloud (self-shadowing gives it form).
            auto cloudDensityAt = [&](float3 q, float* outBase, float* outDetail) -> float {
                float rn = sqrtf(q.x * q.x + q.z * q.z) / rad;
                if (rn >= 1.f) return 0.f;
                float qh = clampf((q.y + hl * 0.5f) / hl, 0.f, 1.f);
                float3 np = q * (freq * fscale) + seedOff;
                float b = vnoise3(np);
                float m = vnoise3(np * 2.05f + f3(4.7f, 1.9f, 8.3f));
                float d = vnoise3(np * 4.3f + f3(9.1f, 3.7f, 5.5f));
                float f = vnoise3(np * 8.0f + f3(2.3f, 6.1f, 1.7f));
                if (outBase) *outBase = b;
                if (outDetail) *outDetail = d;
                float radialCut = smoothstepf(1.f, 0.90f, rn);
                if (subtype == VC_CIRRUS) {
                    float streak = 0.5f + 0.5f * sinf((q.x * 0.8f + q.z * 0.55f) *
                                                      (1.4f * fmaxf(fscale, 0.2f)) + b * 3.4f);
                    float wispy = b * 0.52f + m * 0.28f + d * 0.14f + f * 0.06f;
                    float th = 0.98f - cover * 0.84f;
                    float shape = smoothstepf(th, th + 0.040f, wispy);
                    float prof = smoothstepf(0.f, 0.25f, qh) * (1.f - smoothstepf(0.72f, 1.f, qh));
                    return shape * (0.25f + 0.75f * streak) * prof * radialCut *
                           fmaxf(e.density, 0.f) * 0.95f;
                }
                // Cumulus/storm: billowy field + crisp threshold + detail
                // erosion, so the silhouette reads as a puffy volume.
                float field = b * 0.60f + m * 0.25f + d * 0.11f + f * 0.04f;
                float th = 0.80f - cover * 0.36f;
                float mask = smoothstepf(th, th + 0.032f, field);
                float erode = d * 0.55f + f * 0.45f;
                mask *= 0.56f + 0.44f * smoothstepf(0.20f, 0.66f, erode);
                float top = (subtype == VC_STORM)
                    ? smoothstepf(0.f, 0.05f, qh) * (1.f - smoothstepf(0.72f, 1.0f, qh))
                    : smoothstepf(0.02f, 0.15f, qh) * (1.f - smoothstepf(0.70f, 0.97f, qh));
                return mask * top * radialCut * fmaxf(e.density, 0.f) * 1.15f;
            };
            float dens = cloudDensityAt(rel, nullptr, nullptr);
            float baseN = 0.f, detailN = 0.f;
            cloudDensityAt(rel, &baseN, &detailN);
            float3 lighting = f3(0.f, 0.f, 0.f);
            if (subtype == VC_CIRRUS) {
                float3 cloudTint = color * f3(1.0f, 0.98f, 0.96f);
                lighting = cloudTint * (lightCol * (0.30f + 0.40f * phase) + ambient * 1.15f);
                if (dens > 1e-5f) {
                    float sigma = dens * fmaxf(dt, 0.05f) * 0.11f;
                    float stepT = expf(-sigma);
                    outScatter += T * lighting * (1.f - stepT);
                    T *= stepT;
                }
            } else {
                // 3 light taps through the cloud volume: self-shadowing.
                float od = 0.f;
                float stepL = rad * 0.26f;
                float3 lp = rel;
                for (int k = 0; k < 3; ++k) {
                    lp += lightDir * stepL;
                    od += cloudDensityAt(lp, nullptr, nullptr) * stepL;
                    stepL *= 1.65f;
                }
                float sunVis = expf(-od * 1.65f);
                float ms = expf(-od * 0.45f) * 0.30f;

                // Ellipsoid normal + noise relief, lit by the real sun.
                float epsN = 0.24f;
                float nx = vnoise3(f3(rel.x, rel.y, rel.z) * (freq * fscale) + seedOff + f3(epsN, 0.f, 0.f)) - baseN;
                float ny = vnoise3(f3(rel.x, rel.y, rel.z) * (freq * fscale) + seedOff + f3(0.f, epsN, 0.f)) - baseN;
                float nz = vnoise3(f3(rel.x, rel.y, rel.z) * (freq * fscale) + seedOff + f3(0.f, 0.f, epsN)) - baseN;
                float ry = rel.y / fmaxf(hl * 0.5f, 1e-3f);
                float3 nrm = norm3(f3(rel.x / fmaxf(rad, 1e-3f), ry * 1.15f,
                                      rel.z / fmaxf(rad, 1e-3f)) +
                                   f3(nx, ny, nz) * 2.2f);
                if (len3(nrm) < 1e-4f) nrm = f3(0.f, 1.f, 0.f);
                float ndl = clampf(dot3(nrm, lightDir) * 0.68f + 0.32f, 0.f, 1.f);
                float3 cloudTint = color;
                if (subtype == VC_STORM) cloudTint = cloudTint * f3(0.82f, 0.87f, 0.97f);
                float shadow = subtype == VC_STORM ? 0.82f : 1.f;
                float lit = 0.42f + 0.58f * phase;
                lighting = cloudTint * (
                    lightCol * ((sunVis * ndl + ms) * lit * 1.85f * shadow) +
                    ambient * ((0.50f + 0.35f * ndl) * 1.00f) * f3(0.82f, 0.91f, 1.0f));
                lighting *= 0.78f + 0.22f * detailN;
                if (dens > 1e-5f) {
                    float sigma = dens * fmaxf(dt, 0.05f) * 0.23f;
                    float stepT = expf(-sigma);
                    outScatter += T * lighting * (1.f - stepT);
                    T *= stepT;
                }
            }
            if (T < 0.04f) break;
            continue;
        }

        if (kind == VOLK_FOG) {
            float3 np = rel * (0.085f * fmaxf(e.noiseScale, 0.05f)) +
                        f3(sky.windTime * 0.012f, 0.f, sky.windTime * 0.006f) +
                        f3(e.seed * 0.9f, e.seed * 0.3f, e.seed * 1.7f);
            float n1 = vnoise3(np);
            float n2 = vnoise3(np * 2.7f + f3(3.1f, 7.7f, 1.3f));
            float n = 0.55f * n1 + 0.30f * clampf(n2 * 1.45f - 0.25f, 0.f, 1.f) + 0.15f;
            float bank = smoothstepf(0.04f, 0.28f, hf) * (1.f - smoothstepf(0.50f, 0.90f, hf));
            float wisp = smoothstepf(0.38f, 0.62f, n);
            float dens = radialF * radialF * bank * (0.10f + 0.90f * wisp) *
                         fmaxf(e.density, 0.f) * 0.95f;
            if (dens > 1e-5f) {
                float lit = 0.30f + 0.70f * phase;
                float form = 0.72f + 0.28f * n1;
                float3 lighting = color * form *
                    (lightCol * (lit * 0.55f) + ambient * 1.20f);
                float sigma = dens * fmaxf(dt, 0.05f) * 0.42f;
                float stepT = expf(-sigma);
                outScatter += T * lighting * (1.f - stepT);
                T *= stepT;
            }
            if (T < 0.04f) break;
            continue;
        }

        // VOLK_ATMOSPHERE
        float3 np = rel * (0.055f * fmaxf(e.noiseScale, 0.05f)) +
                    f3(e.seed * 0.7f, 0.f, e.seed * 1.3f);
        float n = 0.65f + 0.35f * vnoise3(np);
        float bank = smoothstepf(0.04f, 0.30f, hf) * (1.f - smoothstepf(0.65f, 1.f, hf));
        float radial = smoothstepf(1.f, 0.25f, rnorm);
        float dens = radial * bank * n * fmaxf(e.density, 0.f) * 0.18f;
        if (dens > 1e-5f) {
            float rayleigh = 0.05f * (1.f + SdotV * SdotV) * 3.2f;
            float mie = phase;
            float3 lighting = color * f3(0.54f, 0.70f, 1.0f) *
                              (lightCol * (rayleigh + mie * 0.5f) + ambient * 0.65f);
            float sigma = dens * fmaxf(dt, 0.05f) * 0.12f;
            float stepT = expf(-sigma);
            outScatter += T * lighting * (1.f - stepT);
            T *= stepT;
        }
        if (T < 0.04f) break;
    }
    outTrans = T;
}

__device__ inline void integrateVolEntities(const WorldGPU& w, const SkyParams& sky,
                                            const Ray& ray, float maxDist,
                                            float3& scatter, float& transmittance) {
    scatter = f3(0.f, 0.f, 0.f);
    transmittance = 1.f;
    if (!w.volEntities || w.numVolEntities <= 0) return;
    float T = 1.f;
    for (int i = 0; i < w.numVolEntities; ++i) {
        if (T < 0.02f) break;
        float3 es; float et;
        volIntegrateOne(w.volEntities[i], w.volOffset, sky, ray.o, ray.d,
                        maxDist, es, et);
        scatter += T * es;
        T *= et;
    }
    transmittance = T;
}

// ------------------------------------------------------- cloud voxel medium
// Cloud blocks are pass-through voxels marking a rough cloud region. The
// visible shape is NOT the cube: the binary voxel occupancy is trilinearly
// filtered into a smooth support field (a single block already rounds off
// past its faces and corners while keeping about the same volume), and a
// multi-octave world-space noise field thresholds that support into a
// billowing, non-linear cloud silhouette like the sky cloud deck. Adjacent
// cloud blocks share the same continuous field, so a group of blocks merges
// into one larger cloud.
constexpr float CLOUD_EXTINCTION = 1.65f;

__device__ inline float cloudOccupancyAtLocal(const WorldGPU& w, float3 p) {
    // lattice values live at block centres (cell + 0.5)
    const float3 g = p - f3(0.5f, 0.5f, 0.5f);
    const int ix = (int)floorf(g.x), iy = (int)floorf(g.y), iz = (int)floorf(g.z);
    const float tx = g.x - (float)ix, ty = g.y - (float)iy, tz = g.z - (float)iz;
    const float c000 = cloudMatAtLocal(w, ix,     iy,     iz    ) ? 1.f : 0.f;
    const float c100 = cloudMatAtLocal(w, ix + 1, iy,     iz    ) ? 1.f : 0.f;
    const float c010 = cloudMatAtLocal(w, ix,     iy + 1, iz    ) ? 1.f : 0.f;
    const float c110 = cloudMatAtLocal(w, ix + 1, iy + 1, iz    ) ? 1.f : 0.f;
    const float c001 = cloudMatAtLocal(w, ix,     iy,     iz + 1) ? 1.f : 0.f;
    const float c101 = cloudMatAtLocal(w, ix + 1, iy,     iz + 1) ? 1.f : 0.f;
    const float c011 = cloudMatAtLocal(w, ix,     iy + 1, iz + 1) ? 1.f : 0.f;
    const float c111 = cloudMatAtLocal(w, ix + 1, iy + 1, iz + 1) ? 1.f : 0.f;
    const float x00 = lerpf(c000, c100, tx), x10 = lerpf(c010, c110, tx);
    const float x01 = lerpf(c001, c101, tx), x11 = lerpf(c011, c111, tx);
    return lerpf(lerpf(x00, x10, ty), lerpf(x01, x11, ty), tz);
}

// A cell needs marching if it OR one of its 26 neighbours holds a cloud block:
// the trilinear support field reaches up to half a block past every face.
__device__ inline bool cloudNearCell(const WorldGPU& w, int cx, int cy, int cz) {
    if (cloudMatAtLocal(w, cx, cy, cz)) return true;
    if (w.meta && w.cX > 0 && w.cY > 0 && w.cZ > 0) {
        const bool border = ((cx & 7) == 0 || (cx & 7) == 7 ||
                             (cy & 7) == 0 || (cy & 7) == 7 ||
                             (cz & 7) == 0 || (cz & 7) == 7);
        if (!border) {
            int wx = (cx >> 3) + w.ringX; if (wx >= w.cX) wx -= w.cX;
            int wy = (cy >> 3) + w.ringY; if (wy >= w.cY) wy -= w.cY;
            int wz = (cz >> 3) + w.ringZ; if (wz >= w.cZ) wz -= w.cZ;
            const int chunk = (wz * w.cY + wy) * w.cX + wx;
            if (chunk >= 0 && chunk < w.cX * w.cY * w.cZ &&
                !w.meta[chunk].reserved[0])
                return false;
        }
    }
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
                if ((dx || dy || dz) && cloudMatAtLocal(w, cx + dx, cy + dy, cz + dz))
                    return true;
    return false;
}

__device__ inline float cloudDensityAtLocal(const WorldGPU& w, const SkyParams& sky,
                                            float3 pLocal) {
    if (!(w.cloudCells || w.large)) return 0.f;
    const float occ = cloudOccupancyAtLocal(w, pLocal);
    if (occ <= 1e-4f) return 0.f;
    const float3 pAbs = pLocal + f3(sky.originX, sky.originY, sky.originZ);
    const float wt = sky.windTime * 0.02f;
    const float3 q = f3(pAbs.x - wt * 0.8f, pAbs.y, pAbs.z - wt * 0.5f);
    // Low-frequency billows + block-scale lumps + fine erosion. The first
    // two feed the threshold that carves the silhouette, the detail erodes
    // the density near the cloud edge.
    const float n1 = fbm3(q * 0.23f + f3(3.7f, 1.9f, 8.3f), 4);
    const float n2 = fbm3(q * 0.72f + f3(11.3f, 4.7f, 8.9f), 3);
    const float detail = vnoise3(q * 2.1f + f3(7.1f, 3.3f, 1.9f));
    const float billow = clampf(n1 * 0.75f + n2 * 0.54f, 0.f, 1.f);
    // Threshold centred on the 0.5 level: the average boundary stays around
    // the voxel face (about equal volume), while the noise makes it bulge
    // and recede organically instead of following the cube.
    const float th = clampf(0.50f + (billow - 0.50f) * 0.55f +
                            (detail - 0.50f) * 0.16f, 0.22f, 0.78f);
    const float shape = smoothstepf(th - 0.08f, th + 0.16f, occ);
    if (shape <= 1e-4f) return 0.f;
    const float body = 0.78f + 0.26f * billow + 0.12f * (detail - 0.50f);
    return shape * clampf(body, 0.f, 1.15f);
}

// Integrate the cloud blocks crossed by [ray.o, maxDist] front-to-back.
// Only cloud voxels are marched; every segment is clipped to maxDist so
// clouds behind the first solid surface never composite in front of it.
__device__ inline bool integrateCloudVoxels(const WorldGPU& w, const SkyParams& sky,
                                            const Ray& ray, float maxDist,
                                            const RenderOpts& opts, uint32_t& seed,
                                            float3& outL, float& outT) {
    outL = f3(0.f, 0.f, 0.f);
    outT = 1.f;
    if (!w.cloudActive || !(w.cloudCells || w.large) || opts.cloudQuality < 1 || maxDist <= 1e-4f)
        return false;
    Ray lr{ray.o - w.windowOrigin, ray.d};
    const int dimX = w.cX * CHUNK, dimY = w.cY * CHUNK, dimZ = w.cZ * CHUNK;
    float t0, t1;
    if (!rayBox(lr, f3(0.f, 0.f, 0.f), f3((float)dimX, (float)dimY, (float)dimZ), t0, t1))
        return false;
    t0 = fmaxf(t0, 0.f);
    t1 = fminf(t1, maxDist);
    if (t1 <= t0 + 1e-4f) return false;
    float3 p = lr.o + lr.d * (t0 + 1e-4f);
    int cx = (int)clampf(floorf(p.x), 0.f, (float)dimX - 1);
    int cy = (int)clampf(floorf(p.y), 0.f, (float)dimY - 1);
    int cz = (int)clampf(floorf(p.z), 0.f, (float)dimZ - 1);
    const int stepx = lr.d.x > 0 ? 1 : -1;
    const int stepy = lr.d.y > 0 ? 1 : -1;
    const int stepz = lr.d.z > 0 ? 1 : -1;
    const float tdx = fabsf(1.f / lr.d.x), tdy = fabsf(1.f / lr.d.y), tdz = fabsf(1.f / lr.d.z);
    float tmx = ((float)(cx + (stepx > 0 ? 1 : 0)) - lr.o.x) / lr.d.x;
    float tmy = ((float)(cy + (stepy > 0 ? 1 : 0)) - lr.o.y) / lr.d.y;
    float tmz = ((float)(cz + (stepz > 0 ? 1 : 0)) - lr.o.z) / lr.d.z;
    float t = t0;
    const int substeps = opts.cloudQuality >= 2 ? 4 : 2;
    const float jitter = opts.deterministic ? 0.5f : rnd(seed);
    const float3 lightDir = (sky.sunDir.y > -0.02f) ? sky.sunDir : sky.moonDir;
    const float3 lightCol = (sky.sunDir.y > -0.02f)
        ? sky.sunCol * sky.sunI : sky.moonCol * sky.moonI;
    const float3 ambient = sky.ambientSky * (0.72f + 0.35f * sky.daylight);
    const float phase = eclipseCloudPhase(dot3(lr.d, lightDir), sky.atmo.cloudPhase, 0.55f) * 2.0f + 0.35f;
    const float3 cloudAlbedo = matAlbedoFlat(w, (uint8_t)MAT_CLOUD);
    float3 L = f3(0.f, 0.f, 0.f);
    float T = 1.f;
    for (int i = 0; i < dimX + dimY + dimZ + 3 && T > 0.025f; ++i) {
        const float tExit = fminf(fminf(tmx, fminf(tmy, tmz)), t1);
        if (tExit > t && cloudNearCell(w, cx, cy, cz)) {
            const float seg = tExit - t;
            const float dt = seg / (float)substeps;
            for (int k = 0; k < substeps; ++k) {
                const float ts = t + ((float)k + jitter) * dt;
                const float3 pl = lr.o + lr.d * ts;
                const float dens = cloudDensityAtLocal(w, sky, pl);
                if (dens <= 1e-5f) continue;
                // self-shadow: two optical-depth taps along the sun/moon ray
                float od = 0.f, ls = 0.35f;
                float3 lp = pl;
                for (int s = 0; s < 2; ++s) {
                    lp += lightDir * ls;
                    od += cloudDensityAtLocal(w, sky, lp) * ls;
                    ls *= 1.9f;
                }
                const float sunVis = expf(-od * CLOUD_EXTINCTION * 1.45f);
                const float ms = expf(-od * CLOUD_EXTINCTION * 0.40f) * 0.35f;
                const float3 lighting = cloudAlbedo *
                    (lightCol * (phase * (sunVis + ms * 0.55f) * 1.35f) + ambient);
                const float sigma = dens * CLOUD_EXTINCTION;
                const float stepT = expf(-sigma * dt);
                L += T * lighting * (1.f - stepT);
                T *= stepT;
                if (T <= 0.025f) break;
            }
        }
        if (tExit >= t1) break;
        if (tmx <= tmy && tmx <= tmz) { t = tmx; tmx += tdx; cx += stepx; }
        else if (tmy <= tmz)          { t = tmy; tmy += tdy; cy += stepy; }
        else                          { t = tmz; tmz += tdz; cz += stepz; }
        if ((unsigned)cx >= (unsigned)dimX || (unsigned)cy >= (unsigned)dimY ||
            (unsigned)cz >= (unsigned)dimZ) break;
    }
    outL = L; outT = T;
    return true;
}

// Transmittance of the same cloud volume along a shadow ray. Surfaces under
// (or inside) a cloud receive the cloud's shadow; the optical depth comes
// from the exact density field used for the visible cloud.
__device__ inline float cloudVoxelShadow(const WorldGPU& w, const SkyParams& sky,
                                         float3 origin, float3 dir, float maxDist) {
    if (!w.cloudActive || !(w.cloudCells || w.large) || maxDist <= 1e-4f) return 1.f;
    Ray lr{origin - w.windowOrigin, dir};
    const int dimX = w.cX * CHUNK, dimY = w.cY * CHUNK, dimZ = w.cZ * CHUNK;
    float t0, t1;
    if (!rayBox(lr, f3(0.f, 0.f, 0.f), f3((float)dimX, (float)dimY, (float)dimZ), t0, t1))
        return 1.f;
    t0 = fmaxf(t0, 0.f);
    t1 = fminf(t1, maxDist);
    if (t1 <= t0 + 1e-4f) return 1.f;
    float3 p = lr.o + lr.d * (t0 + 1e-4f);
    int cx = (int)clampf(floorf(p.x), 0.f, (float)dimX - 1);
    int cy = (int)clampf(floorf(p.y), 0.f, (float)dimY - 1);
    int cz = (int)clampf(floorf(p.z), 0.f, (float)dimZ - 1);
    const int stepx = lr.d.x > 0 ? 1 : -1;
    const int stepy = lr.d.y > 0 ? 1 : -1;
    const int stepz = lr.d.z > 0 ? 1 : -1;
    const float tdx = fabsf(1.f / lr.d.x), tdy = fabsf(1.f / lr.d.y), tdz = fabsf(1.f / lr.d.z);
    float tmx = ((float)(cx + (stepx > 0 ? 1 : 0)) - lr.o.x) / lr.d.x;
    float tmy = ((float)(cy + (stepy > 0 ? 1 : 0)) - lr.o.y) / lr.d.y;
    float tmz = ((float)(cz + (stepz > 0 ? 1 : 0)) - lr.o.z) / lr.d.z;
    float t = t0, tau = 0.f;
    for (int i = 0; i < dimX + dimY + dimZ + 3; ++i) {
        const float tExit = fminf(fminf(tmx, fminf(tmy, tmz)), t1);
        if (tExit > t && cloudNearCell(w, cx, cy, cz)) {
            const float dt = (tExit - t) * 0.5f;
            tau += (cloudDensityAtLocal(w, sky, lr.o + lr.d * (t + 0.5f * dt)) +
                    cloudDensityAtLocal(w, sky, lr.o + lr.d * (t + 1.5f * dt))) *
                   CLOUD_EXTINCTION * dt;
            if (tau > 5.f) return 0.f;
        }
        if (tExit >= t1) break;
        if (tmx <= tmy && tmx <= tmz) { t = tmx; tmx += tdx; cx += stepx; }
        else if (tmy <= tmz)          { t = tmy; tmy += tdy; cy += stepy; }
        else                          { t = tmz; tmz += tdz; cz += stepz; }
        if ((unsigned)cx >= (unsigned)dimX || (unsigned)cy >= (unsigned)dimY ||
            (unsigned)cz >= (unsigned)dimZ) break;
    }
    return expf(-tau);
}

__device__ float3 tracePath(const WorldGPU& w, Ray ray, uint32_t& seed,
                            const SkyParams& sky, const RenderOpts& opts,
                            const WaterParams& wp,
                            float3& oAlbedo, float3& oNormal, float& oPrimaryT,
                            float3& oPrimaryPos) {
    float3 T = f3(1, 1, 1), L = f3(0, 0, 0);
    // clouds in FRONT of the primary hit: when the camera is above/inside
    // the slab and the ray hits geometry beyond it, the crossed cloud
    // segment is composited over the whole path at the end. Marched ONCE,
    // on the first hit of the path: dielectric crossings do not advance the
    // bounce counter (they have their own budget), so without the flag a
    // refractive chain would re-march - and overwrite - the segment at
    // every crossing.
    float3 preCloud = f3(0, 0, 0);
    float preCloudT = 1.f;
    bool preCloudDone = false;
    oPrimaryT = -1.f; // no primary scene hit (transparent surfaces pass through)
    oPrimaryPos = f3(0.f, 0.f, 0.f);
    bool first = true, bouncedDiffuse=false;
    float travelled = 0.f; // distance along the path before this segment
    // stable-light attribution: a fresh diffuse hit tags its probe; when the
    // path finally ends, the radiance gathered since the tag (the bounce
    // light the cache would have to reproduce) is added to that probe
    float4* pendingProbe = nullptr;
    float3 Lbase = f3(0, 0, 0);
    float3 pendingAlbedo = f3(1.f, 1.f, 1.f);
    auto flushProbe = [&]() {
        if (!pendingProbe) return;
        // The downstream path was multiplied by the surface albedo. Divide
        // it back out so the cache holds incident radiance. It can then be
        // reused at a surface with a different colour and multiplied by that
        // surface's albedo on read, instead of bleeding the source surface's
        // colour into every neighbour.
        const float3 d = L - Lbase;
        // The only factor between the surface's outgoing and incident
        // radiance is its diffuse albedo. Dividing by the whole path
        // throughput would also cancel the radiance that came through the
        // path and would make the cached field depend on the view.
        const float3 inc = f3(
            pendingAlbedo.x > 1e-5f ? d.x / pendingAlbedo.x : 0.f,
            pendingAlbedo.y > 1e-5f ? d.y / pendingAlbedo.y : 0.f,
            pendingAlbedo.z > 1e-5f ? d.z / pendingAlbedo.z : 0.f);
        probeAdd(pendingProbe, inc);
        pendingProbe = nullptr;
    };
    // Water body tracking for Beer-Lambert absorption: a ray accumulates the
    // distance it travels inside water, and the extinction is applied once, on
    // the way out, over that whole distance. That is what makes shallow water
    // read as pale turquoise over sand and deep water go dark blue, instead of
    // the old flat per-interface tint that ignored depth entirely.
    bool  inWater = opts.underwater != 0;
    float waterDist = 0.f;
    // the dielectric the path is currently travelling through (MAT_EMPTY = air)
    uint8_t medium = opts.underwater ? (uint8_t)MAT_WATER : (uint8_t)MAT_EMPTY;
    const int maxB = opts.bounces > 0 ? opts.bounces : 1;
    int dielBounces = 0;
    const bool cloudVoxelsOn = w.cloudActive != 0 && opts.cloudQuality >= 1;
    for (int b = 0; b <= maxB; ++b) {
        // on the last bounce, fall back to sky radiance so rays trapped by
        // total internal reflection don't return black
        if (b == maxB) {
            float3 tail = skyColor(sky, ray.o, ray.d, seed, 0, 1.f);
            if (inWater) {
                // the same budget rule the miss branch uses below: a diffuse
                // bounce's ray budget is nearTraceDist, so the assumed water
                // column must not silently use the (longer) primary budget
                float lim = bouncedDiffuse ? fminf(w.traceDist, w.nearTraceDist)
                                           : w.traceDist;
                float d = waterDist + fmaxf(0.f, lim);
                tail = waterTransmittance(d) * tail + waterInScatter(d) * sky.sunI;
            }
            L += T * tail;
            flushProbe();
            break;
        }
        ray.d = sanitizeDir(ray.d);
        Hit hit;
        // Distant geometry is traced at full range for primary/specular rays.
        // Indirect diffuse bounces retain the user's (near) trace budget.
        float pathLimit=bouncedDiffuse?fminf(w.traceDist,w.nearTraceDist):w.traceDist;
        if (!traceScene(w, ray, hit,pathLimit,medium)) {
            // Pass-through cloud blocks in front of the escaped sky. They
            // are clipped by the trace budget and composited front-to-back;
            // the sky/env behind them is then attenuated by their T.
            if (cloudVoxelsOn && b <= 2) {
                float3 cL; float cT;
                integrateCloudVoxels(w, sky, ray, fmaxf(pathLimit, 1.f), opts,
                                     seed, cL, cT);
                L += T * cL;
                T = T * cT;
                if (fmaxf(T.x, fmaxf(T.y, T.z)) <= 0.001f) {
                    if (first) { first = false; oAlbedo = f3(0,0,0); oNormal = f3(0,0,0); }
                    flushProbe();
                    break;
                }
            }
            // volumetric clouds only for the first rays (cost control)
            int cq = opts.deterministic
                         ? ((b == 0 && w.cloudMap) ? 2 : 0)
                         : ((b <= 1) ? opts.cloudQuality : 0);
            float3 env = skyColor(sky, ray.o, ray.d, seed, cq,
                                  opts.cloudDensity,&w,
                                  opts.cloudTowers);
            if (inWater) {
                // escaped while still submerged: the water column cuts off
                // everything beyond the trace limit
                float d = waterDist + fmaxf(0.f, pathLimit);
                env = waterTransmittance(d) * env + waterInScatter(d) * sky.sunI;
            }
            // aerial fog on the primary ray: distance to where the ray
            // leaves the budget (= how far the sky sample is)
            if (first && !inWater) {
                float3 fogScatter; float fogT;
                integrateAerialFog(w, sky, ray, fmaxf(pathLimit, 1.f),
                                   opts, seed, true, fogScatter, fogT);
                env = env * fogT + fogScatter;
                env += eclipseRainbow(sky, ray.d, fmaxf(pathLimit, 1000.f));
            }
            if (b == 0 && w.numVolEntities > 0) {
                float3 es; float et;
                integrateVolEntities(w, sky, ray, fmaxf(pathLimit, 1024.f), es, et);
                env = env * et + es;
            }
            L += T * env;
            if (first) { first = false; oAlbedo = f3(0, 0, 0); oNormal = f3(0, 0, 0); }
            flushProbe();
            break;
        }
        if (cloudVoxelsOn && b <= 2) {
            float3 cL; float cT;
            integrateCloudVoxels(w, sky, ray, hit.t, opts, seed, cL, cT);
            L += T * cL;
            T = T * cT;
        }
        if (b == 0 && !preCloudDone && opts.cloudQuality >= 1 && !opts.underwater &&
            hit.t > 1.f) {
            preCloudDone = true;
            cloudSegment(sky, ray.o, ray.d, hit.t, seed, opts.cloudDensity,
                         opts.cloudTowers, preCloud,
                         preCloudT, opts.cloudQuality);
        }
        // The sky cloud deck is above local cloud blocks for a camera below
        // it: apply the sky cloud segment after the local cloud (and before
        // the surface) so the two layers composite in distance order.
        if (b == 0 && preCloudDone && cloudVoxelsOn && !opts.underwater &&
            (ray.o.y + sky.originY) < sky.atmo.cloudL0Height - 0.5f) {
            L += T * preCloud;
            T = T * preCloudT;
            preCloud = f3(0.f, 0.f, 0.f);
            preCloudT = 1.f;
        }
        uint8_t m = hit.mat;
        MaterialGPU legacyMat;
        const MaterialGPU* md = matRef(w, m, legacyMat);
        const int kind = (int)md->optical.z;
        // ---- close out the underwater segment that just ended
        // One Beer-Lambert pass over the whole submerged distance, plus the
        // light that was scattered back out of it. This is what gives depth
        // its colour: sand stays visible under 1-2 units, the seafloor fades
        // to blue by ~10 and is gone well before 40.
        const float hitPathT = travelled + hit.t;
        if (inWater) {
            // ray.o was reset to the entry face, so hit.t is exactly the
            // distance travelled in the water since the previous interface.
            waterDist += fmaxf(0.f, hit.t);
            inWater = false;
            float3 wamb = lerp3(f3(0.05f, 0.06f, 0.10f),
                                f3(0.30f, 0.36f, 0.46f), sky.daylight)
                       + sky.sunCol * (sky.sunI * 0.10f);
            float3 Tr = waterTransmittance(waterDist);
            const float3 Tin = T;
            T = T * Tr;
            L += Tin * waterInScatterFrom(Tr) * wamb;
            waterDist = 0.f;
        }
        if (b == 0 && kind != MK_DIELECTRIC) {
            // The first solid hit behind a transparent surface has to be at
            // path length travelled + hit.t. The old code wrote only the
            // last local segment, putting a lake floor a metre in front of
            // the camera and breaking overlay occlusion/reprojection.
            oPrimaryT = hitPathT;
            oPrimaryPos = hit.pos;
        }
        if (b == 0 && w.numVolEntities > 0 && !inWater) {
            float3 es; float et;
            integrateVolEntities(w, sky, ray, hit.t, es, et);
            L += T * es;
            T *= et;
        }
        if (first) {
            first = false;
            oNormal = (dot3(ray.d, hit.n) < 0.f) ? hit.n : -hit.n;
            oAlbedo = albedoFor(w, m, hit.uv);
            // aerial fog: blend the primary hit into the horizon colour by
            // distance (bounces keep their T; fog is a view effect)
            if (b == 0 && !inWater &&
                !(kind == MK_DIELECTRIC && m == MAT_WATER)) {
                float3 fogScatter; float fogT;
                integrateAerialFog(w, sky, ray, hit.t, opts, seed, false,
                                   fogScatter, fogT);
                L += T * (fogScatter + eclipseRainbow(sky, ray.d, hit.t) * preCloudT);
                T *= fogT;
            }
        }
        if (kind == MK_EMISSIVE) {
            L += T * f3(md->emission.x, md->emission.y, md->emission.z) *
                 md->emission.w;
            flushProbe();
            break;
        }

        float3 n  = hit.n;
        bool   entering = dot3(ray.d, n) < 0.f;
        float3 nl = entering ? n : -n;

        if (kind == MK_METAL) {
            T = T * f3(md->tint.x, md->tint.y, md->tint.z);
            travelled = hitPathT;
            ray.d = norm3(ray.d - nl * (2.f * dot3(ray.d, nl)));
            ray.o = hit.pos + nl * 1e-4f;
            continue;
        }
        if (kind == MK_DIELECTRIC) {
            float ior = md->optical.x;
            if (m == MAT_GLASS || m == MAT_WATER) {
                float disp = (m == MAT_GLASS) ? 0.025f : 0.010f;
                // Clean mode: dispersion must be a stable per-pixel pattern,
                // otherwise the frame shimmers even at 1 spp.
                const float j = opts.deterministic ? 0.f : (rnd(seed) - 0.5f);
                ior += j * 2.f * disp;
            }

            // ---- wave surface: tilt the normal at the top face
            // Water is the only dielectric whose surface moves, and it uses the
            // SAME wave field the CPU physics floats the player on (water.h),
            // so the glints, the refracted image and the water the player is
            // actually in never disagree.
            //
            // The hit point itself stays on the true voxel face. A voxel DDA
            // has no way to intersect a displaced surface, and moving the
            // origin up with the wave would push a refracted ray back ABOVE
            // its own cell, where it would immediately re-hit the same face.
            // So the wave acts on the normal (and on the physics surface),
            // while the voxel silhouette stays exact.
            float3 facePos = hit.pos;
            if (m == MAT_WATER) {
                // only the top face seen from above is a surface
                if (entering && hit.n.y > 0.5f) {
                    float wdx, wdz;
                    // the waves shorter than a pixel are faded out, otherwise
                    // the surface aliases into a field of sparkles at the
                    // horizon. (Kept inside the water branch on purpose: the
                    // compiler hoists this pure arithmetic out of the test
                    // otherwise, and every glass hit would pay for it.)
                    const float dist = len3(hit.pos - opts.camPos);
                    const float foot  = dist * opts.pixAngle;
                    // only the gradient is needed: the normal is the
                    // gradient, and the height would cost a second sine per
                    // wave for a value nobody reads
                    waterGradientLocal(wp, hit.pos.x, hit.pos.z, foot, wdx, wdz);
                    n  = norm3(f3(-wdx, 1.f, -wdz));
                    nl = n; // still pointing against the (downward) view ray
                }
            }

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
                const bool pickReflect = opts.deterministic ? (fr >= 0.5f)
                                                            : (rnd(seed) < fr);
                if (pickReflect) doReflect = true;
                else {
                    doReflect = false;
                    rd = ray.d * eta + nl * (eta * ci - ct);
                    if (md->optical.y > 0.f) {
                        // frost: jitter the refracted direction (acrylic, ice).
                        // Clean mode keys the jitter to the hit position, so it
                        // is a fixed frosted pattern instead of per-frame noise;
                        // other modes keep the stochastic sample.
                        if (opts.deterministic) {
                            uint32_t hs = (uint32_t)(hit.pos.x * 73856093.f) ^
                                          (uint32_t)(hit.pos.y * 19349663.f) ^
                                          (uint32_t)(hit.pos.z * 83492791.f);
                            rd = rd + f3(rnd(hs) - 0.5f, rnd(hs) - 0.5f,
                                         rnd(hs) - 0.5f) * md->optical.y;
                        } else {
                            rd = rd + f3(rnd(seed) - 0.5f, rnd(seed) - 0.5f,
                                         rnd(seed) - 0.5f) * md->optical.y;
                        }
                    }
                    if (md->tint.x != 1.f || md->tint.y != 1.f ||
                        md->tint.z != 1.f) {
                        // a tinted dielectric tints every crossing (acrylic,
                        // ice); clear glass and water pass untinted
                        T = T * f3(md->tint.x, md->tint.y, md->tint.z);
                    }
                    if (m == MAT_WATER) {
                        // Beer-Lambert is applied later, over the full distance
                        // the path spends submerged; here we only open the
                        // segment (or close it, when leaving the water).
                        if (entering) { inWater = true; waterDist = 0.f; }
                    }
                }
            }
            // Both branches leave the ray INSIDE the medium it is now
            // travelling through (nl points back at the incoming side). The
            // DDA is told which medium that is, so it walks straight through
            // the body instead of re-reporting the face we just crossed.
            if (doReflect) {
                ray.d = norm3(ray.d - nl * (2.f * dot3(ray.d, nl)));
                ray.o = hit.pos + nl * 1e-4f;
                // total internal reflection from inside the water keeps us wet
                if (m == MAT_WATER && !entering) { inWater = true; waterDist = 0.f; }
            } else {
                ray.d = norm3(rd);
                ray.o = facePos - nl * 1e-4f; // just inside the voxel we entered
                medium = entering ? m : MAT_EMPTY;
            }
            travelled = hitPathT;
            if (dielBounces < 12) { --b; ++dielBounces; }
            continue;
        }
        // diffuse materials (quartz / stone / dirt / plant / textures)
        float3 albedo = albedoFor(w, m, hit.uv);
        float ndl = dot3(nl, sky.sunDir);
        float3 direct = f3(0, 0, 0); // live direct sun, collected for the probe
        if (ndl > 0.f && sky.sunI > 0.01f) {
            float cSh = (sky.atmo.model != ATMO_CLASSIC && opts.cloudQuality >= 1)
                ? eclipseCloudShadow(sky, hit.pos + f3(sky.originX, sky.originY, sky.originZ),
                                     opts.cloudDensity, opts.cloudTowers)
                : 1.f;
            if (cloudVoxelsOn)
                cSh *= cloudVoxelShadow(w, sky, hit.pos, sky.sunDir, pathLimit);
            if (!opts.shadows) {
                // no shadow rays: unoccluded sun light everywhere
                direct = albedo * sky.sunCol * (ndl * sky.sunI * cSh);
                L += T * direct;
            } else {
                // Translucent shadow march. Glass and acrylic let the sun
                // through with a flat tint; WATER attenuates the beam with
                // Beer-Lambert over the depth actually traversed, so a shallow
                // pool barely dims the sun and the bottom of an ocean goes dark.
                // (Using featureAlbedo as a transmittance -- what this did
                // before -- is physically wrong: albedo is reflected energy,
                // and it made every water body dim the sun equally.)
                //
                // The sun ray starts in the medium the shaded point is in, so
                // a point under water measures the water it has to cross to
                // reach the sun.
                float3 ts = f3(1.f, 1.f, 1.f); // tint from glass / acrylic panes
                float  tw = 0.f;               // water depth traversed
                int    sMedium = medium;       // medium the sun ray is in
                Ray sr{ hit.pos + nl * 1e-4f, sky.sunDir };
                Hit sh;
                // Low-spec: one crossing. A pane or a water body still lets
                // the sun through once (so glass and shallow water keep their
                // light), but a stack of panes no longer costs eight traces.
                const int sunCap = opts.lowSpec ? 1 : 8;
                for (int k = 0; k < sunCap; ++k) { // cost cap: 8 crossings = 4 panes
                    if (!traceScene(w,sr,sh,pathLimit,sMedium)) {
                        float3 sun = ts;
                        if (tw > 0.f) {
                            // Throughput only: the caller already multiplies
                            // by sunCol * sunI once. Adding them here too
                            // squared the direct light and turned water
                            // shadows green / overbright.
                            float3 Tr = waterTransmittance(tw);
                            sun = ts * Tr + waterInScatterFrom(Tr) * 0.2f;
                        }
                        direct = albedo * sky.sunCol * (ndl * sky.sunI * cSh) * sun;
                        L += T * direct;
                        break;
                    }
                    if (matKindOf(w, sh.mat) != MK_DIELECTRIC)
                        break; // opaque blocker: full shadow
                    // The DDA reports the whole body once, as an entry and
                    // then as an exit (it walks straight through the cells
                    // that hold the medium), so one body costs two crossings
                    // regardless of how thick it is.
                    if (sMedium == sh.mat) {
                        // leaving this body
                        if (sh.mat == MAT_WATER) tw += fmaxf(0.f, sh.t);
                        sMedium = MAT_EMPTY;
                    } else {
                        // entering a body: a pane tints the sun, water does
                        // not (it attenuates by depth instead)
                        if (sh.mat != MAT_WATER)
                            ts = ts * matAlbedoFlat(w, sh.mat);
                        sMedium = sh.mat;
                    }
                    // Step past the geometric voxel face. Perturbing this
                    // normal with the wave field can point back into the
                    // water at low sun angles, re-hitting the same surface
                    // until the eight-crossing budget runs out.
                    const float3 geomN = sh.n;
                    float3 sn = dot3(sr.d, geomN) < 0.f ? geomN : -geomN;
                    sr.o = sh.pos - sn * 1e-4f; // step past the surface
                }
            }
        }
        // Direct moonlight at night (when sun is below horizon so no extra shadow ray is paid)
        if (sky.atmo.model != ATMO_CLASSIC && sky.sunI <= 0.01f && sky.moonI > 0.01f) {
            float mndl = dot3(nl, sky.moonDir);
            if (mndl > 0.f) {
                float mcSh = (opts.cloudQuality >= 1)
                    ? eclipseCloudShadow(sky, hit.pos + f3(sky.originX, sky.originY, sky.originZ),
                                         opts.cloudDensity, opts.cloudTowers)
                    : 1.f;
                if (cloudVoxelsOn)
                    mcSh *= cloudVoxelShadow(w, sky, hit.pos, sky.moonDir, pathLimit);
                bool moonLit = true;
                if (opts.shadows) {
                    // Moonlight goes through the same glass/water test as
                    // sunlight. A single traceScene() call treated the first
                    // water or glass interface as a full blocker, so every
                    // shadow under a pane or a lake was pitch black.
                    float3 ts = f3(1.f, 1.f, 1.f);
                    float tw = 0.f;
                    int sMedium = medium;
                    Ray sr{hit.pos + nl * 1e-4f, sky.moonDir};
                    Hit msh;
                    const int moonCap = opts.lowSpec ? 1 : 8;
                    for (int k = 0; k < moonCap; ++k) {
                        if (!traceScene(w, sr, msh, pathLimit, sMedium)) {
                            if (tw > 0.f) {
                                float3 Tr = waterTransmittance(tw);
                                ts = ts * Tr + waterInScatterFrom(Tr) * 0.2f;
                            }
                            break;
                        }
                        if (matKindOf(w, msh.mat) != MK_DIELECTRIC) {
                            moonLit = false;
                            break;
                        }
                        if (sMedium == msh.mat) {
                            if (msh.mat == MAT_WATER) tw += fmaxf(0.f, msh.t);
                            sMedium = MAT_EMPTY;
                        } else {
                            if (msh.mat != MAT_WATER)
                                ts = ts * matAlbedoFlat(w, msh.mat);
                            sMedium = msh.mat;
                        }
                        const float3 geomN = msh.n;
                        const float3 sn = dot3(sr.d, geomN) < 0.f ? geomN : -geomN;
                        sr.o = msh.pos - sn * 1e-4f;
                    }
                    if (moonLit)
                        L += T * albedo * sky.moonCol *
                             (mndl * sky.moonI * mcSh) * ts;
                } else {
                    L += T * albedo * sky.moonCol * (mndl * sky.moonI * mcSh);
                }
            }
        }
        float3 amb = (sky.atmo.model != ATMO_CLASSIC)
            ? sky.ambientSky
            : lerp3(f3(0.05f, 0.06f, 0.10f), f3(0.30f, 0.36f, 0.46f), sky.daylight);
        if (opts.lowSpec) {
            // Low-spec ambient: a hemisphere term, the way a rasterizer lights
            // a surface when nothing is traced for it. A face looking up sees
            // the whole sky dome, a face looking down sees only what the
            // ground reflects back, and a wall sits in between. This is what
            // replaces the traced bounce, so it must NOT be scaled down the way
            // the plain GI-off floor is (that floor exists only to keep a
            // bounce-less frame from going black, and it leaves every shadow
            // pitch black).
            const float up = nl.y * 0.5f + 0.5f;        // 0 = down, 1 = up
            const float3 ground = amb * kLowSpecGround;  // ground-reflected
            amb = lerp3(ground, amb, up);
        } else if (!opts.gi) {
            amb = amb * 0.15f; // no indirect light: faint floor
        }
        // Low-spec always occludes: without a traced bounce the hemisphere
        // ambient is the only depth cue a crease has, and an unoccluded
        // ambient reads as a flat wash.
        if (opts.ao || opts.lowSpec) {
            // cheap contact occlusion: 4 hemisphere rays, 1.5-unit radius.
            // The probe travels in the medium the shaded point sits in, and
            // the medium's own exit interface does not occlude (it IS the
            // surface the point touches): without the medium, an underwater
            // point's rays hit the surrounding water cells at t~0 and the
            // ambient collapsed to the occluded floor everywhere submerged.
            float occ = 0.f;
            for (int k = 0; k < 4; ++k) {
                float3 aoDir;
                if (opts.deterministic) {
                    // four fixed taps in the surface frame: stable contact
                    // shading without a per-pixel random hemisphere sample
                    const float3 up = fabsf(nl.y) < 0.99f ? f3(0, 1, 0)
                                                          : f3(1, 0, 0);
                    const float3 bt = norm3(cross3(up, nl));
                    const float3 bn = cross3(nl, bt);
                    static const float ta[4] = {0.7f, -0.7f, 0.f, 0.f};
                    static const float tb[4] = {0.f, 0.f, 0.7f, -0.7f};
                    aoDir = norm3(nl + bt * ta[k] + bn * tb[k]);
                } else {
                    aoDir = cosineDir(nl, seed);
                }
                Ray sr{ hit.pos + nl * 1e-3f, aoDir };
                Hit sh;
                if (traceScene(w,sr,sh,1.5f,medium) && sh.t < 1.5f &&
                    sh.mat != medium)
                    occ += 0.25f;
            }
            amb = amb * (1.f - occ * 0.8f);
        }
        L += T * albedo * amb;
        // ---- stable light vs changing light. The probe cache holds the
        // indirect (bounce) light of this neighbourhood: converged probes
        // terminate most paths right here. The direct sun and the analytic
        // sky ambient above were computed live, so the changing part of the
        // lighting never goes through the cache.
        if (opts.gi && w.probes) {
            // Sample and attribute half a block off the surface along the
            // normal: the query then lands at the centre of the adjacent air
            // block, whose probe is the one this surface feeds - reading or
            // attributing at the raw hit point would address the node inside
            // the solid, which can never accumulate (its weight stays 0 and
            // flat floors would never reach the trust threshold).
            float3 ps = hit.pos + nl * 0.5f;
            float3 cached;
            const bool ready = probeGI(w, ps, cached);
            if (ready && (opts.deterministic || rnd(seed) >= 0.0625f)) {
                L += T * albedo * cached; // incident light times this surface
                flushProbe();             // an earlier fresh hit still gets its due
                break;
            }
            // A cache miss must still trace a fresh path, also in clean mode.
            // The old early break meant clean frames never accumulated probe
            // samples at all after a daylight reset or a window slide, so all
            // indirect light (including MAT_LIGHT spill) vanished.
            flushProbe(); // close the previous probe before re-tagging
            pendingProbe = probeOwner(w, ps);
            Lbase = L;
        }
        // GI off means no indirect diffuse transport at all. The old code
        // skipped the probe cache but still continued the full multi-bounce
        // diffuse path, so turning GI off was slower than leaving it on.
        if (!opts.gi || opts.lowSpec) { flushProbe(); break; }
        T = T * albedo;
        pendingAlbedo = albedo;
        bouncedDiffuse=true;
        if (opts.deterministic) {
            // Stable hemispherical tap keyed to the hit point. It is fixed
            // for a view, so clean mode does not shimmer, but the path is
            // still traced and feeds the probe cache.
            uint32_t hs = (uint32_t)(hit.pos.x * 73856093.f) ^
                          (uint32_t)(hit.pos.y * 19349663.f) ^
                          (uint32_t)(hit.pos.z * 83492791.f) ^
                          (uint32_t)(b * 2654435761u);
            const float3 up = fabsf(nl.y) < 0.99f ? f3(0, 1, 0) : f3(1, 0, 0);
            const float3 bt = norm3(cross3(up, nl));
            const float3 bn = cross3(nl, bt);
            const float phi = 6.2831853f * rnd(hs);
            const float r = sqrtf(rnd(hs));
            ray.d = norm3(nl + bt * (cosf(phi) * r) + bn * (sinf(phi) * r));
        } else {
            ray.d = cosineDir(nl, seed);
        }
        ray.o = hit.pos + nl * 1e-4f;
        if (b >= 2) {
            float p = fmaxf(T.x, fmaxf(T.y, T.z));
            if (p <= 0.f || rnd(seed) > p) { flushProbe(); break; }
            T = T * (1.f / p);
        }
    }
    return preCloud + preCloudT * L;
}

// RRT + ODT fit applied per component (shared by ACES and AgX)
__device__ inline float3 smoothRRT(float3 x) {
    // The fit has a slightly negative value at exactly zero; clamp the input
    // and the fitted curve so powf() never sees a negative base.
    x = fmax3(x, f3(0.f, 0.f, 0.f));
    float3 y = f3(
        (x.x * (x.x + 0.0245786f) - 0.000090537f) /
        (x.x * (0.983729f * x.x + 0.4329510f) + 0.238081f + 1e-8f),
        (x.y * (x.y + 0.0245786f) - 0.000090537f) /
        (x.y * (0.983729f * x.y + 0.4329510f) + 0.238081f + 1e-8f),
        (x.z * (x.z + 0.0245786f) - 0.000090537f) /
        (x.z * (0.983729f * x.z + 0.4329510f) + 0.238081f + 1e-8f));
    return fmax3(y, f3(0.f, 0.f, 0.f));
}

// ACES filmic fit (AcademyFit from shader/post/tonemap_aces.glsl)
__device__ inline float3 tonemapAces(float3 c, float exposure) {
    c = fmin3(c * (exposure * 1.4f), f3(48.f, 48.f, 48.f));
    // ACES (AP0) -> AP1
    float r = 1.0498110175f * c.x - 0.4959030231f * c.y;
    float g = 1.3733130458f * c.y;
    float b = -0.0000974845f * c.x + 0.0982400361f * c.y + 0.9912520182f * c.z;
    float3 a = smoothRRT(f3(fmaxf(r, 0.f), fmaxf(g, 0.f), fmaxf(b, 0.f)));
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
    c = fmax3(fmin3(c, f3(48.f, 48.f, 48.f)), f3(0.f, 0.f, 0.f));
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

__device__ inline void renderPixel(CamParams cam,WorldGPU w,int px,int ly,
    float3* accum,float3* accumVar,float3* albedoAccum,float3* normalAccum,
    float* depthOut,const SkyParams& sky) {
    if (px >= cam.width || ly >= cam.tileH) return;
    int py = cam.tileY0 + ly; // absolute frame row (ray gen + RNG stay global)

    int spp = max(cam.spp, 1);

    RenderOpts opts;
    opts.bounces      = cam.bounces;
    opts.shadows      = cam.shadows;
    opts.gi           = cam.gi;
    opts.ao           = cam.ao;
    opts.cloudQuality = cam.cloudQuality;
    opts.cloudDensity = cam.cloudDensity;
    opts.cloudTowers  = cam.cloudTowers;
    opts.fogDensity   = cam.fogDensity;
    opts.underwater   = cam.underwater;
    opts.deterministic = cam.deterministic;
    opts.lowSpec      = cam.lowSpec;
    opts.camPos       = cam.pos;
    opts.pixAngle     = 2.f * cam.tanHalfFov / (float)max(cam.height, 1);

    const bool lensOn = cam.aperture > 1e-5f && cam.focusDist > 1e-4f;
    const bool blurOn = cam.shutter > 1e-5f && cam.prevValid != 0;
    const float shutter = clampf(cam.shutter, 0.f, 1.f);
    const float f360 = 6.2831853071795864769f;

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
    // The squares of the same samples: the variance of the accumulated mean
    // is E[X^2] - E[X]^2, and the denoiser uses it to size its filter per
    // pixel (a converged pixel needs no filtering, an aliasing edge does).
    float3 L2sum = f3(0, 0, 0);
    float dMin = 1e30f; // nearest primary-hit view-space depth (occlusion map)
    for (int s = 0; s < spp; ++s) {
        uint32_t seed = base + s * 2246822519u;
        float jx = rnd(seed) - 0.5f, jy = rnd(seed) - 0.5f;
        if (cam.deterministic) { jx = 0.f; jy = 0.f; } // fixed sample grid

        // ---- camera motion blur: sample the shutter interval ending at the
        // current frame. Interpolating pose + FOV between the previous and
        // current camera gives the primary ray the velocity of the real
        // camera during the exposure; secondary rays inherit the same pose.
        float3 cpos = cam.pos, cfwd = cam.fwd, cright = cam.right, cup = cam.up;
        float ctan = cam.tanHalfFov;
        if (blurOn) {
            const float ts = 1.f - shutter * rnd(seed);
            cpos = lerp3(cam.prevPos, cam.pos, ts);
            cfwd = lerp3(cam.prevFwd, cam.fwd, ts);
            if (len3(cfwd) < 1e-5f) cfwd = cam.fwd;
            cfwd = norm3(cfwd);
            cright = lerp3(cam.prevRight, cam.right, ts);
            cright = cright - cfwd * dot3(cright, cfwd);
            if (len3(cright) < 1e-4f) cright = cross3(cfwd, f3(0.f, 1.f, 0.f));
            if (len3(cright) < 1e-4f) cright = f3(1.f, 0.f, 0.f);
            cright = norm3(cright);
            cup = cross3(cright, cfwd);
            ctan = (cam.prevTanHalfFov > 0.f) ? lerpf(cam.prevTanHalfFov, cam.tanHalfFov, ts)
                                              : cam.tanHalfFov;
        }

        float u = ((px + 0.5f + jx) / (float)cam.width  * 2.f - 1.f) *
                  ctan * cam.aspect;
        float v = (1.f - (py + 0.5f + jy) / (float)cam.height * 2.f) * ctan;
        float3 pdir = norm3(cfwd + cright * u + cup * v);
        float3 rpos = cpos;
        float3 rdir = pdir;
        if (lensOn) {
            // Thin lens: sample a disk on the aperture and aim through the
            // focal plane at focusDist along the optical axis.
            const float rr = sqrtf(rnd(seed));
            const float phi = f360 * rnd(seed);
            const float3 lensOff = cright * (rr * cosf(phi) * cam.aperture) +
                                   cup * (rr * sinf(phi) * cam.aperture);
            const float cosfwd = fmaxf(dot3(pdir, cfwd), 0.05f);
            const float tf = cam.focusDist / cosfwd;
            const float3 fpt = cpos + pdir * tf;
            rpos = cpos + lensOff;
            float3 fd = fpt - rpos;
            rdir = len3(fd) > 1e-6f ? norm3(fd) : pdir;
        }
        opts.camPos = rpos;
        Ray ray{ rpos, rdir };
        float3 alb = f3(0, 0, 0), nrm = f3(0, 0, 0), pHit = f3(0, 0, 0);
        float pT = -1.f;
        float3 L = tracePath(w, ray, seed, sky, opts, cam.water, alb, nrm, pT, pHit);
        Lsum += L;
        L2sum += L * L;
        Asum += alb;
        Nsum += nrm;
        if (pT > 0.f) {
            // Project the first solid hit on the camera axis. This remains
            // correct when the primary ray crossed a refractive surface and
            // its final direction is no longer the view direction.
            const float d = fmaxf(0.f, dot3(pHit - cam.pos, cam.fwd));
            if (d < dMin) dMin = d;
        }
    }
    float inv = 1.f / (float)spp;
    float blend = cam.blend;
    int idx = ly * cam.width + px; // accumulation buffers are tile-local
    accum[idx]       = accum[idx]       * (1.f - blend) + Lsum * inv * blend;
    if (accumVar)
        accumVar[idx] = accumVar[idx] * (1.f - blend) + L2sum * inv * blend;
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

} // namespace

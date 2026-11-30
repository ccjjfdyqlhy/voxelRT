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
    const float farChunkDist = (float)(fmaxf(w.cX, fmaxf(w.cY, w.cZ)) * CHUNK) / 3.f;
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
                    if (dist > w.lodStart * 2) {
                        cachedLodLevel = (dist > farChunkDist) ? CHUNK : 4;
                    } else if (dist > w.lodStart) {
                        cachedLodLevel = 2;
                    }
                }
            }
            const ChunkMeta* meta = cachedMeta;
            int i2=(((cz&7)>>1)*4+((cy&7)>>1))*4+((cx&7)>>1);
            if(!meta->nonempty) {m=MAT_EMPTY;step=CHUNK;}
            else if(!(meta->occupied2&(uint64_t(1)<<i2))) {m=MAT_EMPTY;step=2;}
            else if(cachedLodLevel == CHUNK) {step=CHUNK;m=meta->lod8;}
            else if(cachedLodLevel == 4) {step=4;m=meta->lod4[(((cz&7)>>2)*2+((cy&7)>>2))*2+((cx&7)>>2)];}
            else if(cachedLodLevel == 2) {step=2;m=meta->lod2[i2];}
            else m=w.large[idx];
        } else m=w.large[idx];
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
    if((!any||!fromFine)&&traceFar(w,ray,hit,maxDistance>0.f?maxDistance:1e30f,medium))any=true;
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
    if((!any||!fromFine)&&traceFar(w,ray,hit,maxDistance>0.f?maxDistance:1e30f,medium))any=true;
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
    float  overcast = 0.f;     // weather: sky desaturation 0..1
};

// weather over the sun: overcast eats the direct light and greys its colour
__device__ inline void weatherSky(SkyParams& s, float overcast) {
    s.overcast = overcast;
    s.sunI *= 1.f - 0.82f * overcast;
    s.sunCol = lerp3(s.sunCol, f3(0.62f, 0.66f, 0.72f), overcast * 0.7f);
}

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
    // overcast: the blue is beaten out of the sky and a flat grey sheet
    // takes over (stars and sun glow fade with it via the same blend)
    if (s.overcast > 0.f) {
        float lum = dot3(col, f3(0.299f, 0.587f, 0.114f));
        col = lerp3(col, f3(lum, lum, lum) * f3(0.82f, 0.85f, 0.92f) +
                        s.sunCol * (s.daylight * 0.10f),
                    s.overcast * 0.85f);
    }
    // sun disk + glow
    float sdv = dot3(d, s.sunDir);
    if (sdv > 0.f)      col += s.sunCol * powf(sdv, 64.f) * 0.45f * s.daylight *
                                (1.f - s.overcast * 0.9f);
    if (sdv > 0.9993f)  col += s.sunCol * 24.f * s.daylight *
                                (1.f - s.overcast * 0.95f);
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
    float towers;        // 0..1: cumulonimbus vertical development
    float top;           // march bound: altitude + thickness*(1+5*towers)
};

__device__ CloudProps cloudProps(float density, float towers) {
    CloudProps cp;
    // the slab sits above every overworld summit (peaks reach ~96) so it
    // is always overhead; the sky islands at 1024+ still fly above it
    cp.altitude    = 128.f;
    cp.thickness   = 22.f;
    cp.coverage    = 1.0f;
    cp.density     = density;
    cp.sunlighting = 1.0f;
    cp.skylighting = 1.0f;
    cp.noiseScale  = 0.055f;          // their 4e-4 is planetary-scale
    cp.towers      = clampf(towers, 0.f, 1.f);
    cp.top         = cp.altitude + cp.thickness * (1.f + 5.f * cp.towers);
    return cp;
}

// cumulonimbus mask: a very low-frequency field picks the columns that grow
// towers; inside one, the local slab top rises with a soft dome profile.
// towers == 0 keeps the mask empty everywhere (the classic slab).
__device__ float cloudTowerField(const CloudProps& cp, float3 pos, float3 wind,
                                 float& localTop) {
    localTop = cp.altitude + cp.thickness;
    if (cp.towers <= 1e-4f) return 0.f;
    float2 tpos = f2(pos.x * 0.0085f - wind.x * 0.4f,
                     pos.z * 0.0085f - wind.z * 0.4f);
    float tm = vnoise2(tpos) * 0.7f +
               vnoise2(f2(tpos.x * 2.3f + 11.7f, tpos.y * 2.3f + 5.1f)) * 0.3f;
    // towers grow where the mask exceeds (1 - towers); soft edge
    float u = clampf((tm - (1.f - cp.towers - 0.08f)) / 0.16f, 0.f, 1.f);
    float t = u * u * (3.f - 2.f * u);
    if (t <= 0.f) return 0.f;
    // dome profile: full height across the core, tapering at the rim; the
    // anvil spreads the top out a little (real cumulonimbus behaviour)
    localTop = cp.altitude + cp.thickness +
               t * (cp.top - cp.altitude - cp.thickness);
    return t;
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
    // tower mask first: outside a tower column the local top is the plain
    // slab top, and cells above it drop out immediately (the march bound is
    // the tower ceiling, so this early-out is what keeps towers cheap)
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
    // coverage == 1: remap ternary skipped (as in the source)
    density *= heightAtt * 1.9f;
    density -= heightAtt * 0.9f + nh * 0.5f + 0.1f;
    density *= 1.f + tower * 1.6f;   // convective towers are dense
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
// march the cloud slab over [0, tMax] along the ray: returns the
// in-scattered light and the transmittance of whatever the segment holds.
// Used for the sky (tMax = the distance cap) AND for primary rays that hit
// geometry behind/through the slab - flying above the deck, the terrain hit
// must still be composited under the clouds it is seen through.
// march the cloud slab over [0, tMax] along the ray: returns the
// in-scattered light and the transmittance of the crossed segment. Used
// for the sky (tMax = the distance cap) AND for primary rays that hit
// geometry behind/through the slab - flying above the deck, the terrain
// hit must still be composited under the clouds it is seen through.
__device__ void cloudSegment(const SkyParams& s, float3 ro, float3 rd,
                             float tMax, uint32_t& seed, float density,
                             float windSpeed, float towers,
                             float3& Lout, float& Tout) {
    Lout = f3(0, 0, 0);
    Tout = 1.f;
    CloudProps cp = cloudProps(density, towers);
    float roy = ro.y + s.originY; // absolute ray height
    float tA, tB;
    if (fabsf(rd.y) < 1e-4f) {
        if (roy < cp.altitude || roy > cp.top) return;
        tA = 0.f; tB = tMax;
    } else {
        tA = (cp.altitude - roy) / rd.y;
        tB = (cp.top - roy) / rd.y;
        if (tA > tB) { float tmp = tA; tA = tB; tB = tmp; }
        tA = fmaxf(tA, 0.f);
        tB = fminf(tB, tMax);
        if (tA >= tB) return;
    }
    float3 wind = cloudWind(s.time, windSpeed);
    // tower slabs are up to 6x taller: spend proportionally more steps so
    // the convective shapes keep their detail
    const int STEPS = 16 + (int)(cp.towers * 16.f);
    float stepLen = (tB - tA) / STEPS;
    float jitter = rnd(seed);
    float lightNoise = rnd(seed);
    float detail = cloudNoiseDetail(rd, wind);
    float phase = csPhase(dot3(rd, s.sunDir), 0.6f) +
                  0.25f * csPhase(dot3(rd, s.sunDir), -0.4f);
    float3 amb = lerp3(f3(0.04f, 0.05f, 0.08f), f3(0.55f, 0.60f, 0.70f),
                       s.daylight);
    float T = 1.f;
    float3 L = f3(0, 0, 0);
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
        // dark bases: depth inside the layer darkens the cloud; scales with
        // density so storm decks go charcoal, fair-weather stays white
        float nhShade = clampf((pos.y - cp.altitude) / (cp.top - cp.altitude),
                               0.f, 1.f);
        float3 baseDark = lerp3(f3(1.f, 1.f, 1.f),
                                f3(0.30f, 0.32f, 0.38f),
                                (1.f - nhShade) *
                                clampf((cp.density - 0.8f) * 0.85f, 0.f, 1.f));
        lighting = lighting * baseDark;
        // Wet/overcast decks have much weaker ambient and direct illumination
        // in the reference atmosphere model; without this weather attenuation
        // the thicker rain clouds tone-map to nearly white even in storms.
        lighting = lighting * (1.f - 0.85f * s.overcast);
        float powder = (1.f - expf(-den * 2.4f)) * 0.7f;
        powder /= (1.f - powder);
        float sigmaT = den * stepLen * 1.8f;
        L += T * lighting * powder * sigmaT;
        T *= expf(-sigmaT);
        if (T < 0.05f) break;   // minTransmittance
    }
    Lout = L;
    Tout = T;
}

__device__ float3 volClouds(const SkyParams& s, float3 ro, float3 rd,
                            float3 base, uint32_t& seed, float density,
                            float windSpeed, float* transmittance=nullptr,
                            float towers=0.f) {
    float3 L; float T;
    // The game camera commonly looks close to the horizon. A short 350-unit
    // sky march made the absolute-altitude cloud deck disappear for shallow
    // rays (the intersection was simply beyond the cap), even though the
    // same clouds were visible when looking straight up. Keep the fixed
    // sample count but extend the cap so the deck is present across the sky.
    cloudSegment(s, ro, rd, 1200.f, seed, density, windSpeed, towers, L, T);
    if (transmittance) *transmittance = T;
    return base * T + L;
}

// planar cirrus layer at absolute y = 56 (their PlanarSample0, golden FBM)
__device__ float3 flatClouds(const SkyParams& s, float3 ro, float3 d,
                             float3 base, float windSpeed) {
    if (fabsf(d.y) < 0.015f) return base;
    float t = (190.f - (ro.y + s.originY)) / d.y;
    if (t < 0.f || t > 800.f) return base;
    // sample the noise in ABSOLUTE world xz (window origin added back)
    float2 wp = f2(ro.x + d.x * t + s.originX, ro.z + d.z * t + s.originZ);
    // perspective-ish falloff with distance from the camera (their 5e-6 warp)
    float dc = t * sqrtf(d.x * d.x + d.z * d.z);
    float warp = 1.f / (1.f + dc * 5e-4f);
    wp = f2(wp.x * warp, wp.y * warp);
    float3 wind = cloudWind(s.time, windSpeed);
    float2 pos = f2(wp.x * 0.04f - wind.x, wp.y * 0.04f - wind.z);
    // the reference warps the sample position by a coarse noise field before
    // the fbm -- without it the cirrus reads as smooth blobs instead of
    // crisp filaments -- and its coverage mask lives at continent scale
    // (position * 2e-3 with a 4e-5 base = 0.05 here), not at block scale
    float2 warpN = f2(vnoise2(f2(pos.x * 0.04f + 9.1f, pos.y * 0.04f + 3.7f)) - 0.5f,
                      vnoise2(f2(pos.x * 0.04f + 71.9f, pos.y * 0.04f + 47.3f)) - 0.5f);
    pos = f2(pos.x + warpN.x * 5.f, pos.y + warpN.y * 5.f);
    float localCov = vnoise2(f2(pos.x * 0.05f + 0.15f, pos.y * 0.05f + 0.15f));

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

// Directional cache stores scattering + transmittance, not the sun disc.
// Analytic sky and planar clouds remain evaluated at the actual ray origin.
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
                           int quality,float density,float windSpeed,const WorldGPU* world=nullptr,
                           float towers=0.f) {
    float3 col=skyGradient(s,d);
    if(quality>=1)col=flatClouds(s,ro,d,col,windSpeed);
    if(quality>=2) {
        if(world && world->cloudMap && dot3(ro-world->cloudCenter,ro-world->cloudCenter)<64.f) {
            float4 cached=cloudLookup(*world,d);col=col*cached.w+f3(cached.x,cached.y,cached.z);
        } else col=volClouds(s,ro,d,col,seed,density,windSpeed,nullptr,towers);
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
    int bx = (int)floorf(pos.x), by = (int)floorf(pos.y), bz = (int)floorf(pos.z);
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
    float3 g = pos - f3(0.5f, 0.5f, 0.5f);   // node centres at +0.5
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
struct RenderOpts {
    int   bounces;      // max path depth (>= 1)
    int   shadows;      // 0/1 sun shadow rays
    int   gi;           // 0/1 indirect ambient light
    int   ao;           // 0/1 contact occlusion sampling
    int   cloudQuality; // 0/1/2 (CQ_*)
    float cloudDensity, windSpeed;
    float cloudTowers;  // cumulonimbus development 0..1 (weather)
    float fogDensity;   // aerial fog extinction (weather)
    int   underwater;   // 1 = the eye is below the water surface
    // the camera and the size of one pixel at unit distance: the wave field
    // fades out the waves that are too short to be resolved
    float3 camPos;
    float  pixAngle;
};

// Integrate weather haze along the primary camera ray. Height falloff keeps
// fog local to the inhabited atmosphere; a few sun-visibility samples provide
// directional in-scattering (visible light shafts) without tracing a full
// secondary volume at every pixel.
__device__ void integrateAerialFog(const WorldGPU& w, const SkyParams& sky,
                                   const Ray& ray, float distance,
                                   float density, uint32_t& seed,
                                   float3& scatter, float& transmittance) {
    scatter = f3(0, 0, 0);
    transmittance = 1.f;
    if (density <= 1e-5f || distance <= 0.f) return;
    const int steps = 4;
    const float dt = distance / (float)steps;
    const float jitter = rnd(seed);
    const float cosTheta = clampf(dot3(ray.d, sky.sunDir), -1.f, 1.f);
    const float g = 0.62f;
    const float denom = fmaxf(1.f + g*g - 2.f*g*cosTheta, 0.04f);
    // Forward Mie scattering is the visible volumetric-light/shaft term.
    // Keep a small floor so shaded fog remains readable under an overcast sky.
    const float phase = 0.16f * (1.f - g*g) / (denom * sqrtf(denom));
    const float3 ambient = lerp3(f3(0.10f, 0.13f, 0.19f),
                                 f3(0.52f, 0.60f, 0.70f), sky.daylight) *
                           (1.f - sky.overcast * 0.25f);
    bool sunVisible = true;
    // One representative sun-visibility query per primary ray. Repeating a
    // voxel/OptiX traversal at multiple fog samples doubled the dense-weather
    // render cost while the low-resolution path sample was noisy anyway.
    // Reuse this coherent visibility for all four short integration steps;
    // temporal accumulation smooths the small depth approximation.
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
}

__device__ float3 tracePath(const WorldGPU& w, Ray ray, uint32_t& seed,
                            const SkyParams& sky, const RenderOpts& opts,
                            const WaterParams& wp,
                            float3& oAlbedo, float3& oNormal, float& oPrimaryT) {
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
    bool first = true, bouncedDiffuse=false;
    // stable-light attribution: a fresh diffuse hit tags its probe; when the
    // path finally ends, the radiance gathered since the tag (the bounce
    // light the cache would have to reproduce) is added to that probe
    float4* pendingProbe = nullptr;
    float3 Lbase = f3(0, 0, 0);
    auto flushProbe = [&]() {
        if (pendingProbe) {
            probeAdd(pendingProbe, L - Lbase);
            pendingProbe = nullptr;
        }
    };
    // Water body tracking for Beer-Lambert absorption: a ray accumulates the
    // distance it travels inside water, and the extinction is applied once, on
    // the way out, over that whole distance. That is what makes shallow water
    // read as pale turquoise over sand and deep water go dark blue, instead of
    // the old flat per-interface tint that ignored depth entirely.
    bool  inWater = opts.underwater != 0;
    float waterEnterT = 0.f, waterDist = 0.f;
    // the dielectric the path is currently travelling through (MAT_EMPTY = air)
    uint8_t medium = opts.underwater ? (uint8_t)MAT_WATER : (uint8_t)MAT_EMPTY;
    const int maxB = opts.bounces > 0 ? opts.bounces : 1;
    int dielBounces = 0;
    for (int b = 0; b <= maxB; ++b) {
        // on the last bounce, fall back to sky radiance so rays trapped by
        // total internal reflection don't return black
        if (b == maxB) {
            float3 tail = skyColor(sky, ray.o, ray.d, seed, 0, 1.f, 1.f);
            if (inWater) {
                // the same budget rule the miss branch uses below: a diffuse
                // bounce's ray budget is nearTraceDist, so the assumed water
                // column must not silently use the (longer) primary budget
                float lim = bouncedDiffuse ? fminf(w.traceDist, w.nearTraceDist)
                                           : w.traceDist;
                float d = waterDist + fmaxf(0.f, lim - waterEnterT);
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
            // volumetric clouds only for the first rays (cost control)
            int cq = (b <= 1) ? opts.cloudQuality : 0;
            float3 env = skyColor(sky, ray.o, ray.d, seed, cq,
                                  opts.cloudDensity, opts.windSpeed,&w,
                                  opts.cloudTowers);
            if (inWater) {
                // escaped while still submerged: the water column cuts off
                // everything beyond the trace limit
                float d = waterDist + fmaxf(0.f, pathLimit - waterEnterT);
                env = waterTransmittance(d) * env + waterInScatter(d) * sky.sunI;
            }
            // aerial fog on the primary ray: distance to where the ray
            // leaves the budget (= how far the sky sample is)
            if (first && !inWater) {
                float3 fogScatter; float fogT;
                integrateAerialFog(w, sky, ray, fmaxf(pathLimit, 1.f),
                                   opts.fogDensity, seed, fogScatter, fogT);
                env = env * fogT + fogScatter;
            }
            L += T * env;
            if (first) { first = false; oAlbedo = f3(0, 0, 0); oNormal = f3(0, 0, 0); }
            flushProbe();
            break;
        }
        if (b == 0 && !preCloudDone && opts.cloudQuality >= 2 && !opts.underwater &&
            hit.t > 1.f) {
            preCloudDone = true;
            cloudSegment(sky, ray.o, ray.d, hit.t, seed, opts.cloudDensity,
                         opts.windSpeed, opts.cloudTowers, preCloud,
                         preCloudT);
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
        if (inWater) {
            waterDist += fmaxf(0.f, hit.t - waterEnterT);
            inWater = false;
            float3 wamb = lerp3(f3(0.05f, 0.06f, 0.10f),
                                f3(0.30f, 0.36f, 0.46f), sky.daylight)
                       + sky.sunCol * (sky.sunI * 0.10f);
            float3 Tr = waterTransmittance(waterDist);
            T = T * Tr + waterInScatterFrom(Tr) * wamb;
        }
        if (b == 0 && kind != MK_DIELECTRIC)
            oPrimaryT = hit.t;
        if (first) {
            first = false;
            oNormal = (dot3(ray.d, hit.n) < 0.f) ? hit.n : -hit.n;
            oAlbedo = albedoFor(w, m, hit.uv);
            // aerial fog: blend the primary hit into the horizon colour by
            // distance (bounces keep their T; fog is a view effect)
            if (b == 0 && !inWater &&
                !(kind == MK_DIELECTRIC && m == MAT_WATER)) {
                float3 fogScatter; float fogT;
                integrateAerialFog(w, sky, ray, hit.t, opts.fogDensity,
                                   seed, fogScatter, fogT);
                L += T * fogScatter;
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
            ray.d = norm3(ray.d - nl * (2.f * dot3(ray.d, nl)));
            ray.o = hit.pos + nl * 1e-4f;
            continue;
        }
        if (kind == MK_DIELECTRIC) {
            float ior = md->optical.x;
            if (m == MAT_GLASS || m == MAT_WATER) {
                float disp = (m == MAT_GLASS) ? 0.025f : 0.010f;
                ior += (rnd(seed) - 0.5f) * 2.f * disp;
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
                if (rnd(seed) < fr) doReflect = true;
                else {
                    doReflect = false;
                    rd = ray.d * eta + nl * (eta * ci - ct);
                    if (md->optical.y > 0.f) {
                        // frost: jitter the refracted direction (acrylic, ice)
                        rd = rd + f3(rnd(seed) - 0.5f, rnd(seed) - 0.5f,
                                     rnd(seed) - 0.5f) * md->optical.y;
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
                        if (entering) { inWater = true; waterEnterT = hit.t; }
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
                if (m == MAT_WATER && !entering) { inWater = true; waterEnterT = hit.t; }
            } else {
                ray.d = norm3(rd);
                ray.o = facePos - nl * 1e-4f; // just inside the voxel we entered
                medium = entering ? m : MAT_EMPTY;
            }
            if (dielBounces < 12) { --b; ++dielBounces; }
            continue;
        }
        // diffuse materials (quartz / stone / dirt / plant / textures)
        float3 albedo = albedoFor(w, m, hit.uv);
        float ndl = dot3(nl, sky.sunDir);
        float3 direct = f3(0, 0, 0); // live direct sun, collected for the probe
        if (ndl > 0.f && sky.sunI > 0.01f) {
            if (!opts.shadows) {
                // no shadow rays: unoccluded sun light everywhere
                direct = albedo * sky.sunCol * (ndl * sky.sunI);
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
                for (int k = 0; k < 8; ++k) { // cost cap: 8 crossings = 4 panes
                    if (!traceScene(w,sr,sh,pathLimit,sMedium)) {
                        float3 sun = ts;
                        if (tw > 0.f) {
                            // one exp set for both terms: this runs on EVERY
                            // shadow ray, so the expf cost matters
                            float3 Tr = waterTransmittance(tw);
                            sun = ts * Tr + waterInScatterFrom(Tr) * sky.sunCol *
                                  (sky.sunI * 0.2f);
                        }
                        direct = albedo * sky.sunCol * (ndl * sky.sunI) * sun;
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
                    if (sh.mat == MAT_WATER && sh.n.y > 0.5f) {
                        // the sun crossing the surface sees the swell too
                        float wh, wdx, wdz;
                        waterSampleLocal(wp, sh.pos.x, sh.pos.z, wh, wdx, wdz);
                        sh.n = norm3(f3(-wdx, 1.f, -wdz));
                    }
                    float3 sn = dot3(sr.d, sh.n) < 0.f ? sh.n : -sh.n;
                    sr.o = sh.pos - sn * 1e-4f; // step past the surface
                }
            }
        }
        float3 amb = lerp3(f3(0.05f, 0.06f, 0.10f), f3(0.30f, 0.36f, 0.46f),
                           sky.daylight);
        if (!opts.gi) amb = amb * 0.15f; // no indirect light: faint floor
        if (opts.ao) {
            // cheap contact occlusion: 4 hemisphere rays, 1.5-unit radius.
            // The probe travels in the medium the shaded point sits in, and
            // the medium's own exit interface does not occlude (it IS the
            // surface the point touches): without the medium, an underwater
            // point's rays hit the surrounding water cells at t~0 and the
            // ambient collapsed to the occluded floor everywhere submerged.
            float occ = 0.f;
            for (int k = 0; k < 4; ++k) {
                Ray sr{ hit.pos + nl * 1e-3f, cosineDir(nl, seed) };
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
            if (probeGI(w, ps, cached) && rnd(seed) >= 0.0625f) {
                L += T * cached; // the stable light, loaded from the cache
                flushProbe();    // an earlier fresh hit still gets its due
                break;
            }
            // fresh path: keep the real continuation and attribute its
            // downstream radiance to this hit's probe (1/16 of the hits in
            // converged areas, all of them while the probe is forming)
            pendingProbe = probeOwner(w, ps);
            Lbase = L;
        }
        // GI off only dims the ambient term above; the fresh path must keep
        // going. Terminating here also removed every indirect contribution
        // (bounce light, emissive spill and the specular/refraction chains
        // that reach a diffuse surface first), which the UI/README promise
        // to keep -- the probe path above preserves them through the cache.
        T = T * albedo;
        bouncedDiffuse=true;
        ray.d = cosineDir(nl, seed);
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

__device__ inline void renderPixel(CamParams cam,WorldGPU w,int px,int ly,
    float3* accum,float3* albedoAccum,float3* normalAccum,float* depthOut) {
    if (px >= cam.width || ly >= cam.tileH) return;
    int py = cam.tileY0 + ly; // absolute frame row (ray gen + RNG stay global)

    int spp = max(cam.spp, 1);
    SkyParams sky = makeSky(cam.dayTime);
    sky.originX = cam.originX;
    sky.originY = cam.originY;
    sky.originZ = cam.originZ;
    weatherSky(sky, cam.overcast);

    RenderOpts opts;
    opts.bounces      = cam.bounces;
    opts.shadows      = cam.shadows;
    opts.gi           = cam.gi;
    opts.ao           = cam.ao;
    opts.cloudQuality = cam.cloudQuality;
    opts.cloudDensity = cam.cloudDensity;
    opts.windSpeed    = cam.windSpeed;
    opts.cloudTowers  = cam.cloudTowers;
    opts.fogDensity   = cam.fogDensity;
    opts.underwater   = cam.underwater;
    opts.camPos       = cam.pos;
    opts.pixAngle     = 2.f * cam.tanHalfFov / (float)max(cam.height, 1);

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
        Lsum += tracePath(w, ray, seed, sky, opts, cam.water, alb, nrm, pT);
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

} // namespace

// CUDA path tracer for the voxel world.
// Two-level DDA traversal: large blocks (1.0 unit) with optional nested
// 8x8x8 small-block grids, plus analytic spheres.

#include "renderer.h"
#include "materials.h"
#include "rt3/rt3_backend.h"
#include <cstdio>
#include <algorithm>
#include <vector>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include "platform/gl.h"    // the GL types the CUDA interop header needs
#include <cuda_gl_interop.h>

// ------------------------------------------------------------------ device
#include "render_device.cuh"

namespace {

// ------------------------------------------------------------- kernel
// Launch bounds: the path tracer is a serial DDA dependency chain, so it
// lives or dies by warp-level latency hiding. Without a cap the kernel
// compiles to ~224 registers (2-3 resident warps per SM); the cap trades a
// little spill traffic for occupancy. 80-96 registers keep ~15+ warps
// resident per SM; the 128-thread block matches the production launch (the
// reference test mode launches the same layout now).
__global__ void __launch_bounds__(128, 6)
renderKernel(CamParams cam,WorldGPU w,float3* accum,float3* accumVar,float3* albedo,float3* normal,float* depth) {
    // makeSky is a lot of trigonometry (sun/moon orbits, blackbody colours,
    // atmosphere coefficients). It used to run for every pixel; one copy per
    // block is enough and costs nothing measurable.
    __shared__ char skyMem[sizeof(SkyParams)];
    SkyParams* sky = reinterpret_cast<SkyParams*>(skyMem);
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        *sky = makeSky(cam.dayTime, cam.atmo, cam.overcast, cam.pos.y + cam.originY);
        sky->animTime = cam.animTime;
        sky->windTime = cam.windTime;
        sky->originX = cam.originX;
        sky->originY = cam.originY;
        sky->originZ = cam.originZ;
    }
    __syncthreads();
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    renderPixel(cam,w,x,y,accum,accumVar,albedo,normal,depth,*sky);
}

__global__ void debugTraceKernel(WorldGPU w,const TestRay* rays,TestHit* result,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    Ray ray{rays[i].origin,sanitizeDir(norm3(rays[i].direction))};Hit hit;
    bool found=traceScene(w,ray,hit);result[i]={found?hit.t:1e30f,found?hit.n:f3(0,0,0),found?(int)hit.mat:0};
}

struct ChunkUpload {int slot;ChunkMeta meta;uint8_t cells[CHUNK_CELLS];int32_t subdiv[CHUNK_CELLS];};
struct PoolUpload {int slot;uint8_t mask;uint8_t cells[SUB_CELLS];};
__global__ void scatterChunks(const ChunkUpload* updates,int count,uint8_t* cells,int32_t* subdiv,ChunkMeta* meta) {
    int chunk=blockIdx.x;if(chunk>=count)return;const auto& u=updates[chunk];
    size_t offset=(size_t)u.slot*CHUNK_CELLS;
    for(int i=threadIdx.x;i<CHUNK_CELLS;i+=blockDim.x){cells[offset+i]=u.cells[i];subdiv[offset+i]=u.subdiv[i];}
    if(!threadIdx.x)meta[u.slot]=u.meta;
}
__global__ void scatterPool(const PoolUpload* updates,int count,uint8_t* pool,uint8_t* mask) {
    int slot=blockIdx.x;if(slot>=count)return;const auto& u=updates[slot];
    for(int i=threadIdx.x;i<SUB_CELLS;i+=blockDim.x)pool[(size_t)u.slot*SUB_CELLS+i]=u.cells[i];
    if(!threadIdx.x)mask[u.slot]=u.mask;
}

struct HistoryPixel {float3 radiance,normal,albedo;float depth;int length;};
__global__ void historyCountKernel(const HistoryPixel* history,int pixels,unsigned* count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<pixels&&history[i].length>1&&history[i].depth<1e29f)atomicAdd(count,1u);
}
__device__ float viewDepth(float depth) {
    const float n=GL_NEAR,f=GL_FAR;
    float A=(f+n)/(n-f),B=2*f*n/(n-f);
    return depth<1.f?B/(2*depth-1+A):1e30f;
}
__global__ void historyReprojectKernel(CamParams c,CamParams old,const float3* src,
    const float3* albedo,const float3* normal,const float* depth,const HistoryPixel* history,
    float3* dst,float3* lengths) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=c.width||y>=c.tileH)return;int i=y*c.width+x,py=c.tileY0+y;
    float3 current=src[i];dst[i]=current;lengths[i]=f3(1,0,0);
    float z=viewDepth(depth[(c.height-1-py)*c.width+x]);if(z>=1e29f||len3(normal[i])<.5f)return;
    float u=((x+.5f)/c.width*2-1)*c.tanHalfFov*c.aspect,v=(1-(py+.5f)/c.height*2)*c.tanHalfFov;
    float3 position=c.pos+(c.fwd+c.right*u+c.up*v)*z,delta=position-old.pos;
    float previousZ=dot3(delta,old.fwd);if(previousZ<=GL_NEAR)return;
    float screenX=dot3(delta,old.right)/(previousZ*old.tanHalfFov*old.aspect);
    float screenY=dot3(delta,old.up)/(previousZ*old.tanHalfFov);
    int px=(int)floorf((screenX*.5f+.5f)*old.width),row=(int)floorf((.5f-screenY*.5f)*old.height)-old.tileY0;
    if((unsigned)px>=(unsigned)old.width||(unsigned)row>=(unsigned)old.tileH)return;
    const HistoryPixel h=history[row*old.width+px];
    if(!h.length||fabsf(h.depth-previousZ)>fmaxf(.04f,previousZ*.006f))return;
    float3 n=norm3(normal[i]);
    if(dot3(h.normal,n)<.92f||dot3(h.albedo-albedo[i],h.albedo-albedo[i])>.04f)return;
    float3 lo=current,hi=current;
    // Neighborhood clipping prevents stale lighting/specular history ghosts.
    for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx) {
        int nx=min(c.width-1,max(0,x+dx)),ny=min(c.tileH-1,max(0,y+dy)),j=ny*c.width+nx;
        if(dot3(normal[i],normal[j])>.5f){lo=fmin3(lo,src[j]);hi=fmax3(hi,src[j]);}
    }
    // Keep the clamp box non-negative: a negative lower bound fed a
    // negative exponent to the Reinhard tonemapper later on.
    lo = fmax3(lo, f3(0.f, 0.f, 0.f));
    hi = fmax3(hi, lo);
    const float3 historical=fmin3(hi+f3(.03f,.03f,.03f),
                                   fmax3(lo-f3(.03f,.03f,.03f),h.radiance));
    float weight=fminf(.9f,(float)h.length/(h.length+1.f));
    dst[i]=lerp3(current,historical,weight);lengths[i]=f3((float)min(32,h.length+1),0,0);
}
// Drop the variance of a rewritten accumulator: setting the mean of the
// squares to the square of the mean leaves a variance of zero, which the
// filter reads as "no noise here".
__global__ void varDropKernel(const float3* mean, float3* var, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) var[i] = mean[i] * mean[i];
}

__global__ void historyCommitKernel(CamParams c,const float3* color,const float3* albedo,
    const float3* normal,const float* depth,HistoryPixel* history,const float3* lengths) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=c.width||y>=c.tileH)return;int i=y*c.width+x;
    int count=c.resetHistory?1:lengths?(int)lengths[i].x:min(32,history[i].length+1);
    history[i]={color[i],len3(normal[i])>1e-6f?norm3(normal[i]):f3(0,0,0),albedo[i],viewDepth(depth[(c.height-1-c.tileY0-y)*c.width+x]),count};
}
// Resample the temporal history into a buffer of a different size (the
// render resolution changed). The accumulated samples are kept, so that a
// resolution change does not restart the accumulation.
__global__ void historyResampleKernel(const HistoryPixel* src,int srcW,int srcH,
                                       HistoryPixel* dst,int dstW,int dstH) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=dstW||y>=dstH)return;
    int sx=(int)((x+0.5f)*(float)srcW/(float)dstW);if(sx>=srcW)sx=srcW-1;
    int sy=(int)((y+0.5f)*(float)srcH/(float)dstH);if(sy>=srcH)sy=srcH-1;
    dst[y*dstW+x]=src[sy*srcW+sx];
}
// The same for the accumulated image (the HDR buffer the path tracer
// blends into). It has to survive a resolution change as well: the frame
// is blended with a small factor (spp / accumulated samples), so a cleared
// accumulation buffer would show a nearly black image that slowly fades in.
__global__ void accumResampleKernel(const float3* src,int srcW,int srcH,
                                     float3* dst,int dstW,int dstH) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=dstW||y>=dstH)return;
    int sx=(int)((x+0.5f)*(float)srcW/(float)dstW);if(sx>=srcW)sx=srcW-1;
    int sy=(int)((y+0.5f)*(float)srcH/(float)dstH);if(sy>=srcH)sy=srcH-1;
    dst[y*dstW+x]=src[sy*srcW+sx];
}
__global__ void skyCacheKernel(CamParams cam,float4* cache,int width,int height,int y0,int y1) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=y0+blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=width||y>=y1)return;
    const float PI=3.14159265358979323846f;float phi=((x+.5f)/width-.5f)*2*PI,theta=(y+.5f)/height*PI;
    float3 d=f3(cosf(phi)*sinf(theta),cosf(theta),sinf(phi)*sinf(theta));
    SkyParams sky=makeSky(cam.dayTime,cam.atmo,cam.overcast,cam.pos.y+cam.originY);
    sky.animTime=cam.animTime;
    sky.windTime=cam.windTime;
    sky.originX=cam.originX;sky.originY=cam.originY;sky.originZ=cam.originZ;
    uint32_t seed=(uint32_t)(y*width+x)*747796405u+277803737u;
    float3 c=skyGradient(sky,d,&seed);
    cache[y*width+x]=make_float4(c.x,c.y,c.z,1.f);
}
__global__ void cloudCacheKernel(CamParams cam,float4* cache,int width,int height) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=width||y>=height)return;
    const float PI=3.14159265358979323846f;float phi=((x+.5f)/width-.5f)*2*PI,theta=(y+.5f)/height*PI;
    float3 d=f3(cosf(phi)*sinf(theta),cosf(theta),sinf(phi)*sinf(theta));
    SkyParams sky=makeSky(cam.dayTime,cam.atmo,cam.overcast,cam.pos.y+cam.originY);
    sky.animTime=cam.animTime;
    sky.windTime=cam.windTime;
    sky.originX=cam.originX;sky.originY=cam.originY;sky.originZ=cam.originZ;
    uint32_t seed=(uint32_t)(y*width+x)*747796405u+cam.frame*2891336453u+277803737u;
    float transmission=1.f;float3 scattering=volClouds(sky,cam.pos,d,f3(0,0,0),seed,cam.cloudDensity,&transmission,cam.cloudTowers,cam.cloudQuality);
    cache[y*width+x]=make_float4(scattering.x,scattering.y,scattering.z,transmission);
}

// The filter strength follows the sample count.
//
// A fixed ATrous strength puts a FIXED bias on the picture: the filter can
// only average neighbours, so it always eats a little real detail and always
// leaves a little of its own. That bias does not shrink when more samples
// are accumulated, while the sampling noise does (1/sqrt(N)). Once the noise
// has fallen below the bias, every further sample is paid for and then
// thrown away again: the picture stops getting closer to the truth.
//
// So the strength decays with the effective sample count (sigma ~ 1/sqrt(N),
// which is what the sampling noise does) and the picture hands back to the
// raw accumulation as it converges. The early frames keep the full strength,
// so they stay clean while they are still noisy.
__device__ inline float effectiveDenoiseStrength(const CamParams& cam) {
    float s = cam.denoiseStrength;
    if (s <= 0.f) return 0.f;
    const float n = cam.accumSamples;
    const float k = cam.denoiseFalloff;
    // The law is strength *= falloff/N. It was measured, not guessed: with
    // the exponent 1 the delivered image reaches half the baseline error at
    // 64 samples and a quarter at 256, while the exponent 0.5 (the 1/sqrt(N)
    // noise law) leaves a visible bias and 1.5 adds nothing.
    if (k > 0.f && n > k) s *= k / n;
    if (s < cam.denoiseMinStrength) s = cam.denoiseMinStrength;
    return s;
}

// ATrous edge-aware filter weight from color (clamped), normal and albedo
// distance. All features are kept bounded so the sigma is scale-independent.
// Zero normals (sky / unlit pixels) skip the normal term so that sky noise
// (volumetric clouds) gets smoothed; a zero/nonzero pair is an edge.
// A colour difference that survives HDR. The plain clamp to [0,1] made
// every radiance above 1.0 identical, so in the sunlit part of the picture
// (where most of the HDR radiance sits) the colour gate opened completely
// and the filter averaged there WHATEVER the strength was: the picture
// kept a fixed blur no matter how far the accumulation had converged. The
// relative form keeps the gate meaningful at every exposure, and its range
// is the same [0,1) as the clamped one, so the sigmas above stay valid.
__device__ inline float3 relColor(float3 c) {
    const float l = 0.299f * c.x + 0.587f * c.y + 0.114f * c.z;
    return c * (1.f / (1.f + (l > 0.f ? l : 0.f)));
}

__device__ inline float atrousW(float3 c0, float3 c1, float3 n0, float3 n1,
                                float3 a0, float3 a1, float sc, float sa) {
    float3 q0 = relColor(c0), q1 = relColor(c1);
    float w = expf(-dot3(q0 - q1, q0 - q1) / (sc * sc));
    float n0l = len3(n0), n1l = len3(n1);
    if (n0l > 1e-6f && n1l > 1e-6f)
        w *= expf(-(1.f - dot3(n0 / n0l, n1 / n1l)) * 40.f);
    else if (n0l > 1e-6f || n1l > 1e-6f)
        w *= 1e-4f; // sky/object boundary: keep the edge
    w *= expf(-dot3(a0 - a1, a0 - a1) / (sa * sa));
    return w;
}

// The filter width of one pixel.
//
// A constant width had to be wide enough for the FIRST frame (one sample per
// pixel) and then stayed there, so a converged picture kept a fixed blur
// bias however many samples it held. The variance of the accumulated mean
// says how much noise is left at THIS pixel: an aliasing edge has a lot of
// it, a converged surface has none. The width follows the noise, so the
// filter stops blurring what is already clean and keeps working where the
// picture is still moving.
__device__ inline void atrousWidth(CamParams cam, float3 mean, float3 meanSq,
                                    float strength, float& sc, float& sa) {
    sc = 0.08f * strength;
    sa = 0.04f * strength;
    if (cam.denoiseVarianceGain <= 0.f) return;
    // One sample has no spread: the two-moment estimate of the variance is
    // exactly zero there, so the width would collapse and the frame would
    // come out unfiltered.
    if (cam.accumSamples < 2.f) return;
    const float3 v = fmax3(meanSq - mean * mean, f3(0.f, 0.f, 0.f));
    const float lumV = 0.299f * v.x + 0.587f * v.y + 0.114f * v.z;
    if (lumV <= 0.f) return;              // no noise left: keep the constant
    // meanSq and mean hold the MEANS over the accumulated samples, so the
    // spread above is the spread of the individual samples. The noise of
    // the accumulated MEAN is that spread over the sample count - that is
    // the quantity that says how much noise is left in the picture.
    const float n = cam.accumSamples > 1.f ? cam.accumSamples : 1.f;
    const float lum = 0.299f * mean.x + 0.587f * mean.y + 0.114f * mean.z;
    const float rel = sqrtf(lumV / n) / (1.f + lum);   // the relative noise
    float scVar = cam.denoiseVarianceGain * rel;
    const float cap = 0.08f * cam.denoiseStrength * cam.denoiseVarianceMax;
    if (scVar > cap) scVar = cap;
    // The width never falls below half the constant one: the measured
    // variance of a converged pixel is small, and the picture still wants
    // the noise of the last few samples taken out.
    const float floorW = 0.5f * sc;
    if (scVar < floorW) scVar = floorW;
    sc = scVar;
    sa = sc * 0.5f;                       // the same ratio as the constant
}

// one ATrous iteration: reads src, writes dst (or the final tonemapped fb).
__global__ void denoiseKernel(CamParams cam, const float3* src,
                              const float3* accumMean, const float3* accumVar,
                              const float3* albedoAccum, const float3* normalAccum,
                              float3* dst, uchar4* fb, int dilation) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int ly = blockIdx.y * blockDim.y + threadIdx.y; // tile-local row

    // The strength follows the accumulated sample count: see
    // effectiveDenoiseStrength.
    const float strength = effectiveDenoiseStrength(cam);
    // The width of THIS pixel follows its own noise. The mean and the mean
    // of the squares come from the accumulation buffers, not from src: after
    // the first iteration src holds the FILTERED image, and its variance
    // would say "no noise left" no matter how noisy the frame really is.
    const int cidx = ly * cam.width + px;
    // The launch grid is rounded up to whole 16x16 blocks, so the padding
    // threads would read past the accumulation buffers here - the reads are
    // BEFORE the per-branch bounds check, and an early return is not an
    // option (the dilation==1 branch loads its tile cooperatively and then
    // reaches a barrier). The index is clamped instead: the result of a
    // padding thread is discarded anyway.
    const int safeCidx = cidx < cam.width * cam.tileH ? cidx
                                                       : cam.width * cam.tileH - 1;
    float sigC = 0.08f * strength, sigA = 0.04f * strength;
    if (accumVar) {
        const float3 mean = accumMean ? accumMean[safeCidx] : src[safeCidx];
        atrousWidth(cam, mean, accumVar[safeCidx], strength, sigC, sigA);
    }
    if (sigC < 1e-3f) sigC = 1e-3f;
    if (sigA < 1e-3f) sigA = 1e-3f;

    float3 sum = f3(0, 0, 0);
    float wt = 0.f;

    if (dilation == 1) {
        // Cache 16x16 tile + 1-pixel halo (18x18) in shared memory to avoid
        // redundant global memory reads across the 3x3 neighborhood.
        __shared__ float3 sSrc[18][18];
        __shared__ float3 sAlb[18][18];
        __shared__ float3 sNrm[18][18];

        int tileX0 = blockIdx.x * 16 - 1;
        int tileY0 = blockIdx.y * 16 - 1;
        int tid = threadIdx.y * 16 + threadIdx.x;
        for (int idx = tid; idx < 18 * 18; idx += 256) {
            int sy = idx / 18;
            int sx = idx % 18;
            int gx = tileX0 + sx;
            int gy = tileY0 + sy;
            if (gx < 0) gx = 0; else if (gx >= cam.width) gx = cam.width - 1;
            if (gy < 0) gy = 0; else if (gy >= cam.tileH) gy = cam.tileH - 1;
            int gi = gy * cam.width + gx;
            sSrc[sy][sx] = src[gi];
            sAlb[sy][sx] = albedoAccum[gi];
            sNrm[sy][sx] = normalAccum[gi];
        }
        __syncthreads();

        if (px >= cam.width || ly >= cam.tileH) return;

        int sx0 = threadIdx.x + 1;
        int sy0 = threadIdx.y + 1;
        float3 c = sSrc[sy0][sx0];
        float3 a = sAlb[sy0][sx0];
        float3 n = sNrm[sy0][sx0];

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                float3 sc = sSrc[sy0 + dy][sx0 + dx];
                float3 sn = sNrm[sy0 + dy][sx0 + dx];
                float3 sa = sAlb[sy0 + dy][sx0 + dx];
                float w = atrousW(c, sc, n, sn, a, sa, sigC, sigA);
                sum += sc * w;
                wt += w;
            }
        }
    } else {
        if (px >= cam.width || ly >= cam.tileH) return;

        int idx = ly * cam.width + px; // feature buffers are tile-local
        float3 c = src[idx];
        float3 a = albedoAccum[idx];
        float3 n = normalAccum[idx];

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int x = px + dx * dilation;
                int y = ly + dy * dilation;
                if (x < 0) x = 0; else if (x >= cam.width)  x = cam.width - 1;
                if (y < 0) y = 0; else if (y >= cam.tileH)  y = cam.tileH - 1;
                int i = y * cam.width + x;
                float w = atrousW(c, src[i], n, normalAccum[i], a, albedoAccum[i],
                                  sigC, sigA);
                sum += src[i] * w;
                wt += w;
            }
        }
    }

    float3 out = wt > 1e-20f ? sum / wt : f3(0.f, 0.f, 0.f);
    if (fb) {
        float3 tc = tonemap(out, cam.exposure, cam.contrast, cam.tonemapCurve);
        // fb is full-frame sized (absolute row), so the host can copy each
        // device's owned rows straight out with one contiguous memcpy
        int fi = (cam.tileY0 + ly) * cam.width + px;
        fb[fi] = make_uchar4((unsigned char)(clampf(tc.x, 0, 1) * 255.f),
                             (unsigned char)(clampf(tc.y, 0, 1) * 255.f),
                             (unsigned char)(clampf(tc.z, 0, 1) * 255.f), 255);
    } else {
        dst[ly * cam.width + px] = out;
    }
}

__global__ void tonemapKernel(CamParams cam,const float3* src,uchar4* fb) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=cam.width||y>=cam.tileH)return;
    float3 c=tonemap(src[y*cam.width+x],cam.exposure,cam.contrast,cam.tonemapCurve);
    fb[(y+cam.tileY0)*cam.width+x]=make_uchar4((unsigned char)(clampf(c.x,0,1)*255),(unsigned char)(clampf(c.y,0,1)*255),(unsigned char)(clampf(c.z,0,1)*255),255);
}

// ------------------------------------------------------------------ bloom
// The low-spec route has no traced bounce to give a bright surface its
// glow, so it gets one the cheap way: a downsample/upsample pyramid over the
// HDR frame (the same shape petalwake uses). No threshold - a fixed small
// fraction of ALL light is scattered, which is what a real lens does and
// what keeps the pass free of thresholding artefacts.
//
// Only meaningful on a single device: the pyramid reads the whole frame,
// while a split frame gives each device its own band. postDevice skips it
// when more than one device is active, exactly like the FXAA pass below.

constexpr int kBloomLevels = 5;

// half-resolution 4-tap box downsample of the full-res HDR frame
__global__ void bloomPrefilterKernel(const float3* src, int srcW, int srcH,
                                     float3* dst, int dstW, int dstH) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dstW || y >= dstH) return;
    int sx = x * 2, sy = y * 2;
    auto at = [&](int xx, int yy) {
        xx = xx < 0 ? 0 : (xx >= srcW ? srcW - 1 : xx);
        yy = yy < 0 ? 0 : (yy >= srcH ? srcH - 1 : yy);
        return src[yy * srcW + xx];
    };
    float3 c = at(sx, sy) + at(sx + 1, sy) + at(sx, sy + 1) + at(sx + 1, sy + 1);
    dst[y * dstW + x] = c * 0.25f;
}

// 4-tap box downsample of one pyramid level
__global__ void bloomDownKernel(const float3* src, int srcW, int srcH,
                                float3* dst, int dstW, int dstH) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dstW || y >= dstH) return;
    int sx = x * 2, sy = y * 2;
    auto at = [&](int xx, int yy) {
        xx = xx < 0 ? 0 : (xx >= srcW ? srcW - 1 : xx);
        yy = yy < 0 ? 0 : (yy >= srcH ? srcH - 1 : yy);
        return src[yy * srcW + xx];
    };
    float3 c = at(sx, sy) + at(sx + 1, sy) + at(sx, sy + 1) + at(sx + 1, sy + 1);
    dst[y * dstW + x] = c * 0.25f;
}

// bilinear upsample of a coarser level, ADDED into the finer one. The two
// levels are different buffers, so the read-modify-write is race free and
// the pyramid needs no separate up chain.
__global__ void bloomUpKernel(const float3* src, int srcW, int srcH,
                              float3* dst, int dstW, int dstH) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dstW || y >= dstH) return;
    // destination pixel centre -> source texel space
    float fx = ((float)x + 0.5f) * 0.5f - 0.5f;
    float fy = ((float)y + 0.5f) * 0.5f - 0.5f;
    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    float tx = fx - (float)x0, ty = fy - (float)y0;
    auto at = [&](int xx, int yy) {
        xx = xx < 0 ? 0 : (xx >= srcW ? srcW - 1 : xx);
        yy = yy < 0 ? 0 : (yy >= srcH ? srcH - 1 : yy);
        return src[yy * srcW + xx];
    };
    float3 a = at(x0, y0), b = at(x0 + 1, y0);
    float3 c = at(x0, y0 + 1), d = at(x0 + 1, y0 + 1);
    float3 up = lerp3(lerp3(a, b, tx), lerp3(c, d, tx), ty);
    dst[y * dstW + x] = dst[y * dstW + x] + up;
}

// tonemap with the bloom level 0 added back in (bilinear, because level 0
// is half resolution)
__global__ void tonemapBloomKernel(CamParams cam, const float3* src,
                                   const float3* bloom, int bW, int bH,
                                   float strength, uchar4* fb) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= cam.width || y >= cam.tileH) return;
    float fx = ((float)x + 0.5f) * 0.5f - 0.5f;
    float fy = ((float)y + 0.5f) * 0.5f - 0.5f;
    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    float tx = fx - (float)x0, ty = fy - (float)y0;
    auto at = [&](int xx, int yy) {
        xx = xx < 0 ? 0 : (xx >= bW ? bW - 1 : xx);
        yy = yy < 0 ? 0 : (yy >= bH ? bH - 1 : yy);
        return bloom[yy * bW + xx];
    };
    float3 g = lerp3(lerp3(at(x0, y0), at(x0 + 1, y0), tx),
                     lerp3(at(x0, y0 + 1), at(x0 + 1, y0 + 1), tx), ty);
    float3 c = tonemap(src[y * cam.width + x] + g * strength, cam.exposure,
                       cam.contrast, cam.tonemapCurve);
    fb[(y + cam.tileY0) * cam.width + x] =
        make_uchar4((unsigned char)(clampf(c.x, 0, 1) * 255),
                    (unsigned char)(clampf(c.y, 0, 1) * 255),
                    (unsigned char)(clampf(c.z, 0, 1) * 255), 255);
}

// Plan B antialiasing: a small deterministic FXAA. At 1 spp the image is
// otherwise clean but the silhouette edges are hard, so one post pass blends
// along the dominant edge. It reads the finished RGBA8 frame and never
// touches the HDR buffers.
__device__ inline float fxaaLuma(uchar4 c) {
    return (0.299f * c.x + 0.587f * c.y + 0.114f * c.z) * (1.f / 255.f);
}
__global__ void fxaaKernel(const uchar4* src, uchar4* dst, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    auto at = [&](int xx, int yy) {
        xx = xx < 0 ? 0 : (xx >= w ? w - 1 : xx);
        yy = yy < 0 ? 0 : (yy >= h ? h - 1 : yy);
        return src[yy * w + xx];
    };
    const uchar4 c = src[y * w + x];
    const float lc = fxaaLuma(c);
    const float ln = fxaaLuma(at(x, y - 1)), ls = fxaaLuma(at(x, y + 1));
    const float le = fxaaLuma(at(x - 1, y)), lw = fxaaLuma(at(x + 1, y));
    const float lmin = fminf(lc, fminf(fminf(ln, ls), fminf(le, lw)));
    const float lmax = fmaxf(lc, fmaxf(fmaxf(ln, ls), fmaxf(le, lw)));
    if (lmax - lmin < 0.06f) { dst[y * w + x] = c; return; }
    float3 rgb;
    if (fabsf(lw - le) > fabsf(ln - ls)) {
        const uchar4 a = at(x - 1, y), b = at(x + 1, y);
        rgb = f3((2.f * c.x + a.x + b.x) * 0.25f,
                 (2.f * c.y + a.y + b.y) * 0.25f,
                 (2.f * c.z + a.z + b.z) * 0.25f);
    } else {
        const uchar4 a = at(x, y - 1), b = at(x, y + 1);
        rgb = f3((2.f * c.x + a.x + b.x) * 0.25f,
                 (2.f * c.y + a.y + b.y) * 0.25f,
                 (2.f * c.z + a.z + b.z) * 0.25f);
    }
    dst[y * w + x] = make_uchar4((unsigned char)clampf(rgb.x, 0.f, 255.f),
                                 (unsigned char)clampf(rgb.y, 0.f, 255.f),
                                 (unsigned char)clampf(rgb.z, 0.f, 255.f), 255);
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
constexpr int TILE_OVL = 16;        // 1+2+4+8 filter support + one history-clipping row

struct DevCtx {
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr;
    cudaEvent_t uploaded = nullptr;
    HistoryPixel* history=nullptr;
    bool historyValid=false;
    CamParams previousCam{};
    float4* cloudMap=nullptr;
    int cloudMapW=0,cloudMapH=0;
    bool cloudValid=false;
    CamParams cloudCam{};
    // clear-sky LUT, double buffered: the previous map stays readable while
    // the next one is generated a band at a time
    float4* skyMap[2]={nullptr,nullptr};
    int skyMapW=0,skyMapH=0,skyReadIdx=0,skyBand=0;
    bool skyValid=false;
    CamParams skyCam{};
    ChunkUpload* chunkUpdates=nullptr;PoolUpload* poolUpdates=nullptr;
    int* probeClearSlots=nullptr;
    size_t chunkUpdateCap=0,poolUpdateCap=0,probeClearCap=0;
    ChunkMeta* meta = nullptr;
    size_t metaCap = 0;
    SphereBVHNode* sphereBvh = nullptr;
    int sphereNodeCount = 0;
    // the LOD bands of the far terrain, finest first: half-chunk cells
    // right outside the render window, then a cell per chunk, then a
    // coarser shell for the far distance
    uint8_t* farCells[3] = {nullptr,nullptr,nullptr};
    size_t farCap[3] = {0,0,0};
    FarBandGPU farBands[3];
    int farBandCount = 0;
    float farDistance = 0.f;
    // streaming readiness of the fine window (traceFar's LOD fallback);
    // the DDA/OptiX path owns this -- RT3 uploads its own mask instead
    uint64_t* readyMask = nullptr;
    size_t readyCap = 0;
    int readyModX = 0, readyModY = 0, readyModZ = 0;
    int readyDimX = 0, readyDimY = 0, readyDimZ = 0;
    int readySpan = 0;
    int ringX=0,ringY=0,ringZ=0;
    float lodStart=0;
    float4*   probes = nullptr;        // irradiance probe cache (WorldGPU)
    size_t    probeCap = 0;            // window chunks the buffer holds
    MaterialGPU* mats = nullptr;      // 256-entry material table (materials.h)
    cudaEvent_t mirrorReady = nullptr; // recorded after async mirror scatters:
                                       // readers on OTHER streams (the RT3
                                       // default-stream mesher) wait on it
    // pass timing markers: start, after trace, after history, after post.
    // Recorded only while rt_pass_timing_enabled(), but allocated with the
    // frame buffers so enabling the profiler never touches a live stream.
    cudaEvent_t prof[4] = {nullptr, nullptr, nullptr, nullptr};
    bool        profPending = false;
    int       id = -1;             // CUDA device index
    // frame buffers: fb/depth are full-frame sized (absolute row indexing in
    // the kernels); the accum/feature buffers are tile-local
    uchar4*   fb = nullptr;
    uchar4*   fbAA = nullptr;   // clean-mode FXAA output
    bool      useAA = false;
    float*    depth = nullptr;
    float3*   accum = nullptr;
    float3*   accumVar = nullptr;
    float3*   albedo = nullptr;
    float3*   normal = nullptr;
    float3*   scrA = nullptr;
    float3*   scrB = nullptr;
    // low-spec bloom pyramid, finest first; level i is (w>>(i+1)) x (h>>(i+1))
    float3*   bloomMip[kBloomLevels] = {};
    int       bloomW[kBloomLevels] = {};
    int       bloomH[kBloomLevels] = {};
    // full world mirror
    uint8_t*  large = nullptr;
    int32_t*  subdiv = nullptr;
    uint8_t*  subpool = nullptr;
    uint8_t*  submask = nullptr;  // 1 byte per pool slot (medium occupancy)
    int       poolCap = 0;        // slots allocated in subpool/submask
    SphereObj* spheres = nullptr;
    int       numSpheres = 0;
    VolEntityGPU* volEntities = nullptr;
    int       numVolEntities = 0;
    size_t    volCap = 0;
    uint8_t*  cloudCells = nullptr;   // cell mirror for cloud-volume lookup
    size_t    cloudCap = 0;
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
cudaGraphicsResource* g_glResources[2]{};
cudaStream_t g_glStream=nullptr;
cudaEvent_t g_glDone=nullptr;
int g_glDevice=-1;
bool g_glActive=false,g_glHasFrame=false;
ChunkUpload* g_chunkUpdates=nullptr;PoolUpload* g_poolUpdates=nullptr;
size_t g_chunkUpdateCap=0,g_poolUpdateCap=0;
uint64_t g_frameSerial=0,g_hostSerial=~uint64_t(0);
uint64_t g_worldEpoch=0;
float     g_traceDist = 256.f;     // GPU ray budget (blocks)
int       g_poolSlots = DEFAULT_SUBDIV; // sub-grid pool slots (subdiv_pool_slots)
bool      g_cloudActive = false;       // current window has MAT_CLOUD blocks

// ------------------------------------------------------------- pass timing
// One record per rendered frame, averaged over a short window. The profiler
// synchronizes on the frame's last marker, so it stalls the CPU pipeline; it
// is a measuring tool, not something to leave on while playing.
bool  g_passTiming = false;
struct ProfSample { float trace, history, denoise, present, cpu; };
static constexpr int kProfWindow = 120;
ProfSample g_profRing[kProfWindow]{};
int        g_profAt = 0, g_profCount = 0;
cudaEvent_t g_profPresent[2] = {nullptr, nullptr}; // on the GL stream
bool        g_profPresentPending = false;

#define CUDA_CHECK(x)                                                          \
    do { cudaError_t e = (x);                                                  \
         if (e != cudaSuccess) {                                               \
             fprintf(stderr, "CUDA error %s at %s:%d\n",                       \
                     cudaGetErrorString(e), __FILE__, __LINE__);               \
             return false; } } while (0)

bool devAllocFrame(DevCtx& d, int w, int h) {
    cudaSetDevice(d.id);
    if(!d.stream)CUDA_CHECK(cudaStreamCreateWithFlags(&d.stream,cudaStreamNonBlocking));
    if(!d.done)CUDA_CHECK(cudaEventCreateWithFlags(&d.done,cudaEventDisableTiming));
    if(!d.uploaded)CUDA_CHECK(cudaEventCreateWithFlags(&d.uploaded,cudaEventDisableTiming));
    if(!d.mirrorReady)CUDA_CHECK(cudaEventCreateWithFlags(&d.mirrorReady,cudaEventDisableTiming));
    for (auto& ev : d.prof)
        if (!ev) CUDA_CHECK(cudaEventCreate(&ev)); // timing enabled
    CUDA_CHECK(cudaMalloc(&d.fb,    (size_t)w * h * sizeof(uchar4))); // full
    CUDA_CHECK(cudaMalloc(&d.fbAA,  (size_t)w * h * sizeof(uchar4))); // FXAA
    CUDA_CHECK(cudaMalloc(&d.depth, (size_t)w * h * sizeof(float)));  // full
    size_t tile = (size_t)w * d.tileH;                                // local
    CUDA_CHECK(cudaMalloc(&d.accum,  tile * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d.accumVar, tile * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d.albedo, tile * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d.normal, tile * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d.scrA,   tile * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d.scrB,   tile * sizeof(float3)));
    CUDA_CHECK(cudaMemset(d.accum,  0, tile * sizeof(float3)));
    CUDA_CHECK(cudaMemset(d.accumVar, 0, tile * sizeof(float3)));
    CUDA_CHECK(cudaMemset(d.albedo, 0, tile * sizeof(float3)));
    CUDA_CHECK(cudaMemset(d.normal, 0, tile * sizeof(float3)));
    // bloom pyramid: level 0 is half resolution, each further level halves
    // again. A level smaller than one pixel in either axis is skipped, so a
    // tiny frame simply gets a shorter pyramid.
    int bw = w, bh = h;
    for (int i = 0; i < kBloomLevels; ++i) {
        bw = (bw + 1) / 2; bh = (bh + 1) / 2;
        if (bw < 1 || bh < 1) { d.bloomW[i] = d.bloomH[i] = 0; d.bloomMip[i] = nullptr; continue; }
        CUDA_CHECK(cudaMalloc(&d.bloomMip[i], (size_t)bw * bh * sizeof(float3)));
        CUDA_CHECK(cudaMemset(d.bloomMip[i], 0, (size_t)bw * bh * sizeof(float3)));
        d.bloomW[i] = bw; d.bloomH[i] = bh;
    }
    return true;
}

void devFreeFrame(DevCtx& d) {
    if (d.id < 0) return;
    cudaSetDevice(d.id);
    cudaFree(d.fb); cudaFree(d.fbAA); cudaFree(d.depth);cudaFree(d.history);cudaFree(d.cloudMap);
    cudaFree(d.skyMap[0]); cudaFree(d.skyMap[1]);
    d.history=nullptr;d.cloudMap=nullptr;d.skyMap[0]=d.skyMap[1]=nullptr;
    d.historyValid=d.cloudValid=d.skyValid=false;d.cloudMapW=d.cloudMapH=0;d.skyMapW=d.skyMapH=0;
    cudaFree(d.accum); cudaFree(d.accumVar); cudaFree(d.albedo); cudaFree(d.normal);
    cudaFree(d.scrA); cudaFree(d.scrB);
    for (auto& m : d.bloomMip) { cudaFree(m); m = nullptr; }
    for (int i = 0; i < kBloomLevels; ++i) { d.bloomW[i] = d.bloomH[i] = 0; }
    d.fb = nullptr; d.fbAA = nullptr; d.useAA = false; d.depth = nullptr; d.accum = nullptr; d.accumVar = nullptr;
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
    CUDA_CHECK(cudaMalloc(&d.subpool, (size_t)g_poolSlots * SUB_CELLS));
    CUDA_CHECK(cudaMalloc(&d.submask, (size_t)g_poolSlots));
    d.poolCap = g_poolSlots;
    CUDA_CHECK(cudaMalloc(&d.spheres, MAX_SPHERES * sizeof(SphereObj)));
    CUDA_CHECK(cudaMalloc(&d.volEntities, MAX_VOL_ENTITIES * sizeof(VolEntityGPU)));
    d.numVolEntities = 0;
    d.volCap = MAX_VOL_ENTITIES;
    CUDA_CHECK(cudaMalloc(&d.texOffset, (MAX_TEX + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d.texSize, MAX_TEX * sizeof(int)));
    // irradiance probe cache: 2x2x2 float4 per window chunk (grows with the
    // window in devGrowWorld, like the cell mirrors)
    size_t probeChunks = INITIAL_WORLD_CELLS / CHUNK_CELLS;
    CUDA_CHECK(cudaMalloc(&d.probes, probeChunks * PROBES_PER_CHUNK * sizeof(float4)));
    d.probeCap = probeChunks;
    CUDA_CHECK(cudaMemset(d.probes, 0, probeChunks * PROBES_PER_CHUNK * sizeof(float4)));
    // material table: 256 packed entries, indexed by material id
    if (!d.mats)
        CUDA_CHECK(cudaMalloc(&d.mats, 256 * sizeof(MaterialGPU)));
    {
        std::vector<MaterialGPU> table;
        materials_gpu_table(table);
        CUDA_CHECK(cudaMemcpy(d.mats, table.data(),
                              256 * sizeof(MaterialGPU),
                              cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemset(d.large,  0, INITIAL_WORLD_CELLS));
    CUDA_CHECK(cudaMemset(d.subdiv, 0xFF,
                          INITIAL_WORLD_CELLS * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d.subpool, 0, (size_t)g_poolSlots * SUB_CELLS));
    CUDA_CHECK(cudaMemset(d.submask, 0, (size_t)g_poolSlots));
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
    const size_t needBytes = cells + cells * sizeof(int32_t);
    size_t freeBytes = 0, totalBytes = 0;
    if (cudaMemGetInfo(&freeBytes, &totalBytes) == cudaSuccess &&
        needBytes > freeBytes) {
        fprintf(stderr, "rt: not enough VRAM for a %zu-cell window "
                        "(need %.1f MiB, free %.1f MiB)\n",
                cells, (double)needBytes / (1024.0 * 1024.0),
                (double)freeBytes / (1024.0 * 1024.0));
        return false;
    }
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
    // The device probe grid follows the same 256 MiB budget as the host
    // mirror: a larger window has probes disabled on the host, so there is
    // no point trying to allocate a multi-gigabyte device buffer (a 1.5M
    // chunk window asked for ~11.75 GiB here).
    constexpr size_t PROBE_DEVICE_BUDGET = (size_t)256 << 20;
    size_t probeChunks = cells / CHUNK_CELLS;
    const size_t probeBytes = probeChunks * PROBES_PER_CHUNK * sizeof(float4);
    if (probeBytes > PROBE_DEVICE_BUDGET) {
        if (d.probes) cudaFree(d.probes);
        d.probes = nullptr;
        d.probeCap = 0;
    } else if (probeChunks > d.probeCap) {
        float4* np = nullptr;
        if (cudaMalloc(&np, probeBytes) != cudaSuccess) {
            // a buffer this big does not fit: disable the probe cache
            // outright instead of leaving the window partially covered
            // (a hole in the probe grid would read as a lighting seam)
            cudaGetLastError();
            cudaFree(d.probes);
            d.probes = nullptr;
            d.probeCap = 0;
        } else {
            cudaMemset(np, 0, probeBytes);
            cudaFree(d.probes);
            d.probes = np;
            d.probeCap = probeChunks;
        }
    }
    return true;
}

void devFreeWorld(DevCtx& d) {
    if (d.id < 0) return;
    cudaSetDevice(d.id);
    cudaFree(d.large); cudaFree(d.subdiv); cudaFree(d.subpool); cudaFree(d.submask);
    cudaFree(d.chunkUpdates);cudaFree(d.poolUpdates);cudaFree(d.probeClearSlots);d.chunkUpdates=nullptr;d.poolUpdates=nullptr;d.probeClearSlots=nullptr;d.chunkUpdateCap=d.poolUpdateCap=d.probeClearCap=0;
    cudaFree(d.spheres);cudaFree(d.sphereBvh);cudaFree(d.meta);
    cudaFree(d.volEntities);d.volEntities=nullptr;d.numVolEntities=0;d.volCap=0;
    cudaFree(d.cloudCells);d.cloudCells=nullptr;d.cloudCap=0;
    for(int i=0;i<3;++i){cudaFree(d.farCells[i]);d.farCells[i]=nullptr;d.farCap[i]=0;d.farBands[i]=FarBandGPU{};}
    d.sphereBvh=nullptr;d.sphereNodeCount=0;d.meta=nullptr;d.metaCap=0;d.farBandCount=0;
    cudaFree(d.texData); cudaFree(d.texOffset); cudaFree(d.texSize);
    d.large = nullptr; d.subdiv = nullptr; d.subpool = nullptr; d.submask = nullptr;
    d.poolCap = 0;
    d.spheres = nullptr; d.numSpheres = 0; d.worldCap = 0;
    d.texData = nullptr; d.texOffset = nullptr; d.texSize = nullptr;
    d.texCount = 0; d.texDataCap = 0;
    cudaFree(d.mats); d.mats = nullptr;
    cudaFree(d.probes); d.probes = nullptr; d.probeCap = 0;
    cudaFree(d.readyMask); d.readyMask = nullptr; d.readyCap = 0;
    d.readyModX=d.readyModY=d.readyModZ=0;
    d.readyDimX=d.readyDimY=d.readyDimZ=0;
    d.readySpan=0;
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
    if(rt_backend()==RT_BACKEND_OPTIX) return mode==1&&rt_gpu_count()>1?1:0;
    if (rt_gpu_count() < 2 && mode > 0) return 0;
    return mode;
}

// free + reallocate every per-device buffer for the requested strategy.
// World contents are lost: the caller must re-upload afterwards.
bool configureDevices() {
    ++g_worldEpoch; // only this path discards the device world mirrors
    for (int i = 0; i < 2; ++i) {
        devFreeFrame(g_devs[i]);
        devFreeWorld(g_devs[i]);
        if(g_devs[i].stream)cudaStreamDestroy(g_devs[i].stream);
        if(g_devs[i].done)cudaEventDestroy(g_devs[i].done);
        if(g_devs[i].uploaded)cudaEventDestroy(g_devs[i].uploaded);
        if(g_devs[i].mirrorReady)cudaEventDestroy(g_devs[i].mirrorReady);
        for(auto& e:g_devs[i].prof){if(e)cudaEventDestroy(e);e=nullptr;}
        g_devs[i].profPending=false;
        g_devs[i].stream=nullptr;g_devs[i].done=g_devs[i].uploaded=g_devs[i].mirrorReady=nullptr;
    }
    g_profPresentPending=false;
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
uint64_t rt_world_epoch() { return g_worldEpoch; }

// ------------------------------------------------------------------ backends
int g_backend = RT_BACKEND_DDA; // software DDA path by default

int rt_set_backend(int backend) {
    g_backend = (backend == RT_BACKEND_OPTIX) ? RT_BACKEND_OPTIX
             : (backend == RT_BACKEND_RT3)   ? RT_BACKEND_RT3
             : RT_BACKEND_DDA;
    return g_backend;
}
const char* rt_backend_name(int backend) {
    switch (backend) {
        case RT_BACKEND_OPTIX: return "OptiX";
        case RT_BACKEND_RT3:   return "RT3";
        default:               return "CUDA DDA";
    }
}

int rt_backend() { return g_backend; }

// Switch the renderer backend at runtime. Mirrors rt_apply_gpu_config: the
// old backend is shut down, the devices are reconfigured (which bumps
// rt_world_epoch, so the caller re-uploads the world) and the new backend is
// initialised. Returns the backend actually in use.
int rt_apply_backend(int backend) {
    if (backend != RT_BACKEND_DDA && backend != RT_BACKEND_OPTIX &&
        backend != RT_BACKEND_RT3)
        backend = RT_BACKEND_DDA;
    if (g_hostfb && g_backend != backend) {
        rt_wait();
        rt_gl_unregister_buffers();
        cudaSetDevice(g_devs[0].id);
        if (g_backend == RT_BACKEND_OPTIX) rt_optix_shutdown();
        if (g_backend == RT_BACKEND_RT3) rt3_shutdown();
        g_backend = backend;
        configureDevices();
        cudaSetDevice(g_devs[0].id);
        if (backend == RT_BACKEND_OPTIX) {
            if (!rt_optix_init(g_w, g_h)) {
                rt_optix_shutdown();
                g_backend = RT_BACKEND_DDA;
            }
        }
    } else {
        g_backend = backend;
    }
    return g_backend;
}

int rt_apply_gpu_config(int mode,float split) {
    split=std::max(.25f,std::min(.75f,split));
    int old=g_gpuModeEff;float oldSplit=g_gpuSplit;
    g_gpuMode=mode;g_gpuSplit=split;g_gpuModeEff=effectiveGpuMode(mode);
    if(g_hostfb) {
        rt_wait();rt_gl_unregister_buffers();
        if(old==g_gpuModeEff) {
            if(oldSplit!=split && g_ndev==2) {
                for(int i=0;i<g_ndev;++i)devFreeFrame(g_devs[i]);
                layoutTiles();for(int i=0;i<g_ndev;++i)devAllocFrame(g_devs[i],g_w,g_h);
            }
        } else {
            bool optix=g_backend==RT_BACKEND_OPTIX;
            if(optix){cudaSetDevice(g_devs[0].id);rt_optix_shutdown();}
            configureDevices();
            if(optix){cudaSetDevice(g_devs[0].id);if(!rt_optix_init(g_w,g_h))g_backend=RT_BACKEND_DDA;}
        }
    }
    return g_gpuModeEff;
}
bool rt_init(int w,int h) {
    g_w=w;g_h=h;g_frameSerial=0;g_hostSerial=~uint64_t(0);
    // every frontend (game, voxelbench, voxelshot) honours the same switch
    if(std::getenv("VOXELRT_PASS_TIMING")) rt_set_pass_timing(true);
    CUDA_CHECK(cudaMallocHost(&g_hostfb,(size_t)w*h*sizeof(uchar4)));
    CUDA_CHECK(cudaMallocHost(&g_hostDepth,(size_t)w*h*sizeof(float)));
    if(!configureDevices())return false;
    if(g_backend==RT_BACKEND_OPTIX) {
        cudaSetDevice(g_devs[0].id);
        if(!rt_optix_init(w,h)){rt_optix_shutdown();g_backend=RT_BACKEND_DDA;if(!configureDevices())return false;}
    }
    return true;
}
bool rt_resize(int w,int h) {
    if(w==g_w&&h==g_h)return true;
    rt_wait();rt_gl_unregister_buffers();
    const int oldW=g_w;
    // the tile layout depends on the resolution, so remember the old one
    std::vector<int> oldTileH(g_ndev);
    for(int i=0;i<g_ndev;++i)oldTileH[i]=g_devs[i].tileH;
    g_w=w;g_h=h;
    layoutTiles();
    // Resample the temporal history AND the accumulated image into buffers
    // of the new size. A resolution change must NOT throw the accumulated
    // samples away: the adaptive resolution walks the scale up and down
    // while the view settles, and every step used to restart the
    // accumulation - so the noise re-converged three or four times before
    // the scale settled. (The accumulated image has to move as well: the
    // frame is blended with a small factor, so a cleared buffer would show
    // a nearly black picture that slowly fades in.)
    std::vector<HistoryPixel*> resampled(g_ndev,nullptr);
    std::vector<float3*> savedAccum(g_ndev,nullptr);
    std::vector<float3*> savedAccumVar(g_ndev,nullptr);
    std::vector<float3*> savedAlbedo(g_ndev,nullptr);
    std::vector<float3*> savedNormal(g_ndev,nullptr);
    auto saveFeature=[&](float3* src,float3*& dst,int i){
        if(!src)return;
        if(cudaMalloc(&dst,(size_t)oldW*oldTileH[i]*sizeof(float3))!=cudaSuccess){cudaGetLastError();dst=nullptr;return;}
        cudaMemcpyAsync(dst,src,(size_t)oldW*oldTileH[i]*sizeof(float3),
                        cudaMemcpyDeviceToDevice,g_devs[i].stream);
    };
    for(int i=0;i<g_ndev;++i){
        DevCtx& d=g_devs[i];
        cudaSetDevice(d.id);
        const size_t pixels=(size_t)w*d.tileH;
        saveFeature(d.accum,savedAccum[i],i);
        saveFeature(d.accumVar,savedAccumVar[i],i);
        saveFeature(d.albedo,savedAlbedo[i],i);
        saveFeature(d.normal,savedNormal[i],i);
        if(!d.history)continue;
        HistoryPixel* nh=nullptr;
        if(cudaMalloc(&nh,pixels*sizeof(HistoryPixel))!=cudaSuccess)continue;
        // the clear and the copy run on the device stream: the default
        // stream does not order them against a non-blocking stream
        cudaMemsetAsync(nh,0,pixels*sizeof(HistoryPixel),d.stream);
        dim3 block(16,16),grid((w+15)/16,(d.tileH+15)/16);
        historyResampleKernel<<<grid,block,0,d.stream>>>(d.history,oldW,oldTileH[i],nh,w,d.tileH);
        // the old history is released right after, so the copy has to be done
        cudaStreamSynchronize(d.stream);
        resampled[i]=nh;
    }
    for(int i=0;i<g_ndev;++i)devFreeFrame(g_devs[i]);
    cudaFreeHost(g_hostfb);cudaFreeHost(g_hostDepth);g_hostfb=nullptr;g_hostDepth=nullptr;
    CUDA_CHECK(cudaMallocHost(&g_hostfb,(size_t)w*h*sizeof(uchar4)));
    CUDA_CHECK(cudaMallocHost(&g_hostDepth,(size_t)w*h*sizeof(float)));
    for(int i=0;i<g_ndev;++i)if(!devAllocFrame(g_devs[i],w,h))return false;
    for(int i=0;i<g_ndev;++i){
        DevCtx& d=g_devs[i];
        cudaSetDevice(d.id);
        // the accumulated image: the converged picture moves to the new
        // resolution instead of starting from black
        const dim3 block(16,16),grid((w+15)/16,(d.tileH+15)/16);
        auto resampleFeature=[&](float3* old,float3* dst){
            if(!old)return;
            accumResampleKernel<<<grid,block,0,d.stream>>>(old,oldW,oldTileH[i],
                                                            dst,w,d.tileH);
            cudaStreamSynchronize(d.stream);
            cudaFree(old);
        };
        resampleFeature(savedAccum[i],d.accum);
        resampleFeature(savedAccumVar[i],d.accumVar);
        // The denoiser reads albedo/normal on the next frame even when the
        // blend factor is small. Clearing them made edge preservation fail
        // until the temporal accumulation caught up.
        resampleFeature(savedAlbedo[i],d.albedo);
        resampleFeature(savedNormal[i],d.normal);
        if(resampled[i]){d.history=resampled[i];d.historyValid=true;}
        // The history now lives in the new pixel grid, so the reprojection
        // has to look it up with the new dimensions (it used the width of the
        // previous camera to index the history).
        d.previousCam.width=w;d.previousCam.height=h;
        d.previousCam.tileY0=d.tileY0;d.previousCam.tileH=d.tileH;
    }
    return true;
}
void rt_shutdown() {
    rt_wait();rt_gl_unregister_buffers();
    if(g_backend==RT_BACKEND_OPTIX){cudaSetDevice(g_devs[0].id);rt_optix_shutdown();}
    if(g_backend==RT_BACKEND_RT3){cudaSetDevice(g_devs[0].id);rt3_shutdown();}
    for(int i=0;i<2;++i) {
        auto& d=g_devs[i];devFreeFrame(d);devFreeWorld(d);
        if(d.stream){cudaSetDevice(d.id);cudaStreamDestroy(d.stream);}
        if(d.done)cudaEventDestroy(d.done);if(d.uploaded)cudaEventDestroy(d.uploaded);
        if(d.mirrorReady)cudaEventDestroy(d.mirrorReady);
        for(auto& e:d.prof){if(e)cudaEventDestroy(e);e=nullptr;}
        d.profPending=false;
        d.stream=nullptr;d.done=d.uploaded=d.mirrorReady=nullptr;d.id=-1;
    }
    cudaFreeHost(g_hostfb);cudaFreeHost(g_hostDepth);g_hostfb=nullptr;g_hostDepth=nullptr;
    cudaFreeHost(g_chunkUpdates);cudaFreeHost(g_poolUpdates);g_chunkUpdates=nullptr;g_poolUpdates=nullptr;g_chunkUpdateCap=g_poolUpdateCap=0;
}

void rt_upload_world(const uint8_t* large, const int32_t* subdivIdx,
                      const uint8_t* subpool, const uint8_t* submask,
                      int chunksX, int chunksY,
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
        if (poolSlots > 0) {
            cudaMemcpy(d.subpool, subpool, (size_t)poolSlots * SUB_CELLS,
                       cudaMemcpyHostToDevice);
            cudaMemcpy(d.submask, submask, (size_t)poolSlots,
                       cudaMemcpyHostToDevice);
        }
    }
}

// Resize the sub-grid pool. Every World must follow with a full window
// rebuild (its host mirror is sized separately); the device buffers are
// reallocated here. Safe before rt_init: it only moves the size then.
void rt_set_pool_slots(int slots) {
    if (slots < 1024) slots = 1024;
    if (slots > MAX_SUBDIV_CAP) slots = MAX_SUBDIV_CAP;
    if (slots == g_poolSlots) return;
    g_poolSlots = slots;
    for (int i = 0; i < g_ndev; ++i) {
        DevCtx& d = g_devs[i];
        if (!d.subpool || d.poolCap == slots) continue;
        cudaSetDevice(d.id);
        cudaFree(d.subpool); cudaFree(d.submask);
        if (cudaMalloc(&d.subpool, (size_t)slots * SUB_CELLS) == cudaSuccess &&
            cudaMalloc(&d.submask, (size_t)slots) == cudaSuccess) {
            cudaMemset(d.subpool, 0, (size_t)slots * SUB_CELLS);
            cudaMemset(d.submask, 0, (size_t)slots);
            d.poolCap = slots;
        } else { // allocation failed: keep the previous size working
            cudaGetLastError();
            if (cudaMalloc(&d.subpool, (size_t)d.poolCap * SUB_CELLS) == cudaSuccess &&
                cudaMalloc(&d.submask, (size_t)d.poolCap) == cudaSuccess) {
                cudaMemset(d.subpool, 0, (size_t)d.poolCap * SUB_CELLS);
                cudaMemset(d.submask, 0, (size_t)d.poolCap);
            } else {
                cudaGetLastError();
                d.subpool = nullptr; d.submask = nullptr; d.poolCap = 0;
            }
            g_poolSlots = d.poolCap; // reflect what the devices actually hold
        }
    }
}

int rt_pool_slots() { return g_poolSlots; }

void rt_wait(){
    int current=0;cudaGetDevice(&current);
    if(g_glStream){cudaSetDevice(g_glDevice);cudaStreamSynchronize(g_glStream);}
    for(int i=0;i<g_ndev;++i){
        if(g_devs[i].stream){cudaSetDevice(g_devs[i].id);cudaStreamSynchronize(g_devs[i].stream);}
    }
    cudaSetDevice(current);
}
uint64_t rt_frame_serial(){return g_frameSerial;}
void rt_set_window(int x,int y,int z,int rx,int ry,int rz,float lodStart,float sx,float sy,float sz) {
    for(int i=0;i<g_ndev;++i){auto& d=g_devs[i];d.cX=x;d.cY=y;d.cZ=z;d.ringX=rx;d.ringY=ry;d.ringZ=rz;d.lodStart=lodStart;d.previousCam.pos=d.previousCam.pos-f3(sx,sy,sz);d.cloudCam.pos=d.cloudCam.pos-f3(sx,sy,sz);}
}
void rt_upload_meta(const ChunkMeta* meta,int count) {
    for(int i=0;i<g_ndev;++i){auto& d=g_devs[i];cudaSetDevice(d.id);
        if((size_t)count>d.metaCap){cudaFree(d.meta);d.meta=nullptr;d.metaCap=0;if(cudaMalloc(&d.meta,(size_t)count*sizeof(ChunkMeta))!=cudaSuccess)continue;d.metaCap=count;}
        cudaMemcpy(d.meta,meta,(size_t)count*sizeof(ChunkMeta),cudaMemcpyHostToDevice);
    }
}
void rt_upload_meta_slots(const ChunkMeta* meta,const int* slots,int n) {
    if(!meta||!slots||n<=0)return;
    for(int i=0;i<g_ndev;++i){auto& d=g_devs[i];if(!d.meta)continue;cudaSetDevice(d.id);
        for(int k=0;k<n;++k){int slot=slots[k];
            if(slot<0||(size_t)slot>=d.metaCap)continue;
            cudaMemcpy(d.meta+slot,meta+slot,sizeof(ChunkMeta),cudaMemcpyHostToDevice);
        }
    }
}
void rt_upload_updates(const int* chunks,int n,const uint8_t* large,const int32_t* sub,const ChunkMeta* meta,const int* slots,int ns,const uint8_t* pool,const uint8_t* mask) {
    if(!n&&!ns)return;
    auto checked=[](cudaError_t e){if(e!=cudaSuccess){fprintf(stderr,"update staging: %s\n",cudaGetErrorString(e));std::abort();}};
    bool mirrorTouched=false;
    if(n>16) {
        if((size_t)n>g_chunkUpdateCap){cudaFreeHost(g_chunkUpdates);checked(cudaHostAlloc(&g_chunkUpdates,(size_t)n*sizeof(ChunkUpload),cudaHostAllocPortable));g_chunkUpdateCap=n;}
        for(int i=0;i<n;++i){auto& u=g_chunkUpdates[i];u.slot=chunks[i];u.meta=meta[u.slot];std::memcpy(u.cells,large+(size_t)u.slot*CHUNK_CELLS,CHUNK_CELLS);std::memcpy(u.subdiv,sub+(size_t)u.slot*CHUNK_CELLS,CHUNK_CELLS*sizeof(int32_t));}
    }
    if(ns>16) {
        if((size_t)ns>g_poolUpdateCap){cudaFreeHost(g_poolUpdates);checked(cudaHostAlloc(&g_poolUpdates,(size_t)ns*sizeof(PoolUpload),cudaHostAllocPortable));g_poolUpdateCap=ns;}
        for(int i=0;i<ns;++i){g_poolUpdates[i].slot=slots[i];g_poolUpdates[i].mask=mask?mask[slots[i]]:0;std::memcpy(g_poolUpdates[i].cells,pool+(size_t)slots[i]*SUB_CELLS,SUB_CELLS);}
    }
    for(int dev=0;dev<g_ndev;++dev){auto& d=g_devs[dev];cudaSetDevice(d.id);
        if(n>16) {
            if((size_t)n>d.chunkUpdateCap){cudaFree(d.chunkUpdates);checked(cudaMalloc(&d.chunkUpdates,(size_t)n*sizeof(ChunkUpload)));d.chunkUpdateCap=n;}
            checked(cudaMemcpyAsync(d.chunkUpdates,g_chunkUpdates,(size_t)n*sizeof(ChunkUpload),cudaMemcpyHostToDevice,d.stream));
            scatterChunks<<<n,128,0,d.stream>>>(d.chunkUpdates,n,d.large,d.subdiv,d.meta);
            mirrorTouched=true;
        } else for(int i=0;i<n;){int first=chunks[i],last=first;while(++i<n&&chunks[i]==last+1)last=chunks[i];size_t offset=(size_t)first*CHUNK_CELLS,count=(size_t)(last-first+1)*CHUNK_CELLS;
            checked(cudaMemcpy(d.large+offset,large+offset,count,cudaMemcpyHostToDevice));
            checked(cudaMemcpy(d.subdiv+offset,sub+offset,count*sizeof(int32_t),cudaMemcpyHostToDevice));
            checked(cudaMemcpy(d.meta+first,meta+first,(size_t)(last-first+1)*sizeof(ChunkMeta),cudaMemcpyHostToDevice));
        }
        if(ns>16) {
            if((size_t)ns>d.poolUpdateCap){cudaFree(d.poolUpdates);checked(cudaMalloc(&d.poolUpdates,(size_t)ns*sizeof(PoolUpload)));d.poolUpdateCap=ns;}
            checked(cudaMemcpyAsync(d.poolUpdates,g_poolUpdates,(size_t)ns*sizeof(PoolUpload),cudaMemcpyHostToDevice,d.stream));
            scatterPool<<<ns,128,0,d.stream>>>(d.poolUpdates,ns,d.subpool,d.submask);
            mirrorTouched=true;
        } else for(int i=0;i<ns;){int first=slots[i],last=first;while(++i<ns&&slots[i]==last+1)last=slots[i];size_t offset=(size_t)first*SUB_CELLS,count=(size_t)(last-first+1)*SUB_CELLS;
            checked(cudaMemcpy(d.subpool+offset,pool+offset,count,cudaMemcpyHostToDevice));
            if(mask)checked(cudaMemcpy(d.submask+first,mask+first,(size_t)(last-first+1),cudaMemcpyHostToDevice));}
        if(mirrorTouched)
            checked(cudaEventRecord(d.mirrorReady,d.stream));
    }
}

__global__ void clearProbeSlotsKernel(float4* probes,size_t cap,
                                      const int* slots,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int slot=slots[i];
    if(slot<0||(size_t)slot>=cap)return;
    float4* p=probes+(size_t)slot*PROBES_PER_CHUNK;
    for(int k=0;k<PROBES_PER_CHUNK;++k)p[k]=make_float4(0.f,0.f,0.f,0.f);
}

void rt_upload_probes(const float4* data, int chunkCount,
                      const int* slots, int n) {
    if(!rt_light_cache_enabled())return;
    for(int dev=0;dev<g_ndev;++dev){auto& d=g_devs[dev];cudaSetDevice(d.id);
        if(chunkCount<=0){
            // the window's probe mirror is disabled (budget): release the
            // device copy as well so a disabled cache holds no VRAM
            cudaFree(d.probes);d.probes=nullptr;d.probeCap=0;
            continue;
        }
        if((size_t)chunkCount>d.probeCap){
            // the window outgrew the buffer (a larger render distance, or the
            // OptiX path which never runs devGrowWorld): reallocate it. The
            // previous frame's trace may still be reading the old buffer.
            rt_wait();
            // rt_wait() restores the caller's device, so re-select this
            // device before allocating its probe buffer. Allocating it on
            // the last device in the loop produced a cross-device pointer.
            cudaSetDevice(d.id);
            cudaFree(d.probes);d.probes=nullptr;d.probeCap=0;
            if(cudaMalloc(&d.probes,(size_t)chunkCount*PROBES_PER_CHUNK*sizeof(float4))==cudaSuccess){
                cudaMemset(d.probes,0,(size_t)chunkCount*PROBES_PER_CHUNK*sizeof(float4));
                d.probeCap=chunkCount;
            } else {
                cudaGetLastError();
                continue; // probes stay disabled this frame; probeCap==0 gates them
            }
        }
        if(!slots||n<=0){
            cudaMemcpyAsync(d.probes,data,(size_t)chunkCount*PROBES_PER_CHUNK*sizeof(float4),
                            cudaMemcpyHostToDevice,d.stream);
        } else {
            for(int i=0;i<n;++i){
                int slot=slots[i];
                if(slot<0||(size_t)slot>=d.probeCap)continue;
                cudaMemcpyAsync(d.probes+(size_t)slot*PROBES_PER_CHUNK,
                                data+(size_t)slot*PROBES_PER_CHUNK,
                                PROBES_PER_CHUNK*sizeof(float4),
                                cudaMemcpyHostToDevice,d.stream);
            }
        }
        cudaEventRecord(d.mirrorReady,d.stream);
    }
}

void rt_clear_probes(const int* slots, int n) {
    if(!rt_light_cache_enabled()||!slots||n<=0)return;
    for(int dev=0;dev<g_ndev;++dev){
        auto& d=g_devs[dev];
        if(!d.probes||d.probeCap==0)continue;
        cudaSetDevice(d.id);
        if((size_t)n>d.probeClearCap){
            if(d.probeClearSlots)cudaFree(d.probeClearSlots);
            d.probeClearSlots=nullptr;d.probeClearCap=0;
            if(cudaMalloc(&d.probeClearSlots,(size_t)n*sizeof(int))!=cudaSuccess){
                cudaGetLastError();continue;
            }
            d.probeClearCap=n;
        }
        // small slot list: a synchronous H2D is negligible next to the old
        // one-copy-per-slot path and avoids pageable async semantics
        if(cudaMemcpy(d.probeClearSlots,slots,(size_t)n*sizeof(int),
                      cudaMemcpyHostToDevice)!=cudaSuccess){cudaGetLastError();continue;}
        int threads=256;
        clearProbeSlotsKernel<<<(n+threads-1)/threads,threads,0,d.stream>>>(
            d.probes,d.probeCap,d.probeClearSlots,n);
        cudaError_t ce=cudaPeekAtLastError();
        if(ce!=cudaSuccess){fprintf(stderr,"probe clear kernel: %s\n",cudaGetErrorString(ce));cudaGetLastError();}
        cudaEventRecord(d.mirrorReady,d.stream);
    }
}

void rt_reset_probes() {
    if(!rt_light_cache_enabled())return;
    for(int dev=0;dev<g_ndev;++dev){
        auto& d=g_devs[dev];
        if(!d.probes||d.probeCap==0)continue;
        cudaSetDevice(d.id);
        cudaError_t e=cudaMemsetAsync(d.probes,0,
            d.probeCap*PROBES_PER_CHUNK*sizeof(float4),d.stream);
        if(e!=cudaSuccess){fprintf(stderr,"probe reset: %s\n",cudaGetErrorString(e));cudaGetLastError();continue;}
        cudaEventRecord(d.mirrorReady,d.stream);
    }
}

void rt_read_probes(float4* dst, int chunkCount) {
    // the sums live on the device (the kernels atomicAdd into them); a
    // window slide reads them back so probe progress survives the move
    if(!rt_light_cache_enabled())return;
    rt_wait();
    auto& d=g_devs[0];cudaSetDevice(d.id);
    if((size_t)chunkCount>d.probeCap){memset(dst,0,(size_t)chunkCount*PROBES_PER_CHUNK*sizeof(float4));return;}
    cudaMemcpy(dst,d.probes,(size_t)chunkCount*PROBES_PER_CHUNK*sizeof(float4),cudaMemcpyDeviceToHost);
}

void rt_mirror_wait() {
    // Readers of the device voxel mirror that do NOT run on the per-device
    // upload stream (the RT3 mesher works on the legacy default stream,
    // which does not synchronise with non-blocking streams) must call this
    // first, or they mesh entering chunks before their data has landed --
    // they would bake empty cells that stay invisible until re-dirtied.
    for(int i=0;i<g_ndev;++i){auto& d=g_devs[i];cudaSetDevice(d.id);
        if(d.mirrorReady)cudaStreamWaitEvent(0,d.mirrorReady,0);}
}
// upload the LOD bands. A band whose allocation fails is simply left
// off -- the coarser ones still render the region.
void rt_upload_far(const FarBandUpload* bands,int count,float distance) {
    rt_wait();
    for(int i=0;i<g_ndev;++i){auto& d=g_devs[i];cudaSetDevice(d.id);
        for(int b=0;b<3;++b) {
            const FarBandUpload* s=(b<count&&bands)?&bands[b]:nullptr;
            size_t bytes=(s&&s->cells)?(size_t)s->size*s->size*s->rows:0;
            if(bytes>d.farCap[b]) {
                cudaFree(d.farCells[b]);d.farCells[b]=nullptr;d.farCap[b]=0;
                if(cudaMalloc(&d.farCells[b],bytes)!=cudaSuccess){d.farCells[b]=nullptr;d.farCap[b]=0;}
                else d.farCap[b]=bytes;
            }
            if(bytes&&bytes<=d.farCap[b])
                cudaMemcpy(d.farCells[b],s->cells,bytes,cudaMemcpyHostToDevice);
            const bool on=bytes&&bytes<=d.farCap[b];
            d.farBands[b].cells=on?d.farCells[b]:nullptr;
            d.farBands[b].size=s?s->size:0;
            d.farBands[b].rows=s?s->rows:0;
            d.farBands[b].row0=s?s->row0:0;
            d.farBands[b].origin=s?s->origin:f3(0,0,0);
            d.farBands[b].cellBlocks=(float)(s?s->cellBlocks:8);
            d.farBands[b].minY=s?s->minY:0;
            d.farBands[b].maxY=s?s->maxY:-1;
        }
        d.farBandCount=count>3?3:count;
        d.farDistance=distance;
    }
}
void rt_set_far_origin(int index,float3 origin){
    for(int i=0;i<g_ndev;++i) if(index>=0&&index<3) g_devs[i].farBands[index].origin=origin;
}
void rt_set_cell_ready(const uint64_t* bits,int dimX,int dimY,int dimZ,int span,const int mod[3]) {
    for(int i=0;i<g_ndev;++i){auto& d=g_devs[i];cudaSetDevice(d.id);
        if(!bits){ // settled: free the mask, traceFar takes the fast skip
            if(d.readyMask){cudaFree(d.readyMask);d.readyMask=nullptr;d.readyCap=0;}
            d.readyDimX=d.readyDimY=d.readyDimZ=0;d.readySpan=0;
            continue;
        }
        size_t words=((size_t)dimX*dimY*dimZ+63)/64;
        if(words>d.readyCap){
            if(d.readyMask)cudaFree(d.readyMask);
            d.readyMask=nullptr;d.readyCap=0;
            if(cudaMalloc(&d.readyMask,words*8)==cudaSuccess)d.readyCap=words;
        }
        if(d.readyMask)cudaMemcpy(d.readyMask,bits,words*8,cudaMemcpyHostToDevice);
        d.readyModX=mod[0];d.readyModY=mod[1];d.readyModZ=mod[2];
        d.readyDimX=dimX;d.readyDimY=dimY;d.readyDimZ=dimZ;d.readySpan=span;
    }
}

void rt_set_trace_dist(float d) { g_traceDist = d; }
void rt_set_cloud_active(bool on) { g_cloudActive = on; }
void rt_upload_cloud_cells(const uint8_t* cells, int chunksX, int chunksY, int chunksZ) {
    const size_t need = cells ? (size_t)chunksX * chunksY * chunksZ * CHUNK_CELLS : 0;
    for (int i = 0; i < g_ndev; ++i) {
        DevCtx& d = g_devs[i];
        cudaSetDevice(d.id);
        if (!cells) {
            if (d.cloudCells) cudaFree(d.cloudCells);
            d.cloudCells = nullptr; d.cloudCap = 0;
            continue;
        }
        if (need > d.cloudCap) {
            if (d.cloudCells) cudaFree(d.cloudCells);
            d.cloudCells = nullptr; d.cloudCap = 0;
            if (cudaMalloc(&d.cloudCells, need) != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            d.cloudCap = need;
        }
        if (d.cloudCells) cudaMemcpy(d.cloudCells, cells, need, cudaMemcpyHostToDevice);
    }
}

void rt_apply_low_spec(CamParams& cam) {
    cam.lowSpec       = 1;
    // Lens effects (depth of field / motion blur) integrate over the lens or
    // the shutter, so a single fixed sample cannot represent them. Keep the
    // low-spec lighting/bounce budget, but take a few stochastic samples and
    // denoise them instead.
    const bool lensEffects =
        (cam.aperture > 1e-5f && cam.focusDist > 1e-4f) || cam.shutter > 1e-5f;
    // complete as drawn: one sample, no history, nothing to converge
    cam.deterministic = lensEffects ? 0 : 1;
    cam.spp           = lensEffects ? (cam.spp > 4 ? cam.spp : 4) : 1;
    cam.blend         = 1.f;
    cam.reproject     = 0;
    cam.resetHistory  = 1;
    cam.frame         = 1;
    cam.cloudCache    = 1;
    // a deterministic frame has no noise, so the denoiser has nothing to do
    cam.denoise       = lensEffects ? 1 : 0;
    cam.denoiseRadius = lensEffects ? 2 : 0;
    // no traced bounce: the shader's hemisphere ambient replaces it
    cam.gi            = 0;
    cam.bounces       = 1;
    // The cloud quality is NOT lowered. The deterministic frame reads the
    // clouds from the baked cache instead of marching them per pixel, so the
    // volumetric slab measures the same as the planar one (1.20 vs 1.21 ms at
    // 480x270 with a fast-moving camera) - there is nothing to buy here and
    // the cumulus sky is worth keeping.
    // The bloom pyramid gives the glow the bounce used to provide. With lens
    // effects the denoiser output is needed, so stay on the denoise path.
    if (!lensEffects && cam.bloom <= 0.f) cam.bloom = 0.085f;
}

// ---- stable-light cache switch --------------------------------------------
// The irradiance probe cache (the GI accelerator) can be turned off at
// runtime: the device world then exposes no probe buffer (every GI bounce
// runs fresh) and the CPU side skips all probe upload/readback traffic.
bool g_lightCache = true;
void rt_enable_light_cache(bool on) {
    if (g_lightCache == on) return;
    g_lightCache = on;
    if (!on) {
        // drop the device buffers so VRAM is not held by a disabled cache
        rt_wait();
        for (int i = 0; i < g_ndev; ++i) {
            DevCtx& d = g_devs[i];
            cudaSetDevice(d.id);
            cudaFree(d.probes);
            d.probes = nullptr;
            d.probeCap = 0;
        }
    }
}
bool rt_light_cache_enabled() { return g_lightCache; }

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

void rt_upload_pool_slot(int slot, const uint8_t* data, uint8_t mask) {
    for (int i = 0; i < g_ndev; ++i) {
        DevCtx& d = g_devs[i];
        cudaSetDevice(d.id);
        if ((size_t)(slot + 1) > (size_t)d.poolCap) continue;
        cudaMemcpy(d.subpool + (size_t)slot * SUB_CELLS, data, SUB_CELLS,
                   cudaMemcpyHostToDevice);
        cudaMemcpy(d.submask + slot, &mask, 1, cudaMemcpyHostToDevice);
    }
}

void rt_upload_spheres(const SphereObj* input,int n) {
    n=std::max(0,std::min(MAX_SPHERES,n));
    std::vector<SphereObj> spheres;if(n)spheres.assign(input,input+n);
    std::vector<SphereBVHNode> nodes;
    std::function<int(int,int)> build=[&](int first,int count) {
        int index=(int)nodes.size();nodes.push_back({});
        float3 lo=f3(1e30f,1e30f,1e30f),hi=f3(-1e30f,-1e30f,-1e30f);
        for(int i=first;i<first+count;++i){auto& q=spheres[i];lo=fmin3(lo,f3(q.x-q.r,q.y-q.r,q.z-q.r));hi=fmax3(hi,f3(q.x+q.r,q.y+q.r,q.z+q.r));}
        nodes[index].lo=lo;nodes[index].hi=hi;
        if(count<=4){nodes[index].first=first;nodes[index].count=count;}
        else {float3 extent=hi-lo;int axis=extent.x>=extent.y&&extent.x>=extent.z?0:extent.y>=extent.z?1:2;
            std::nth_element(spheres.begin()+first,spheres.begin()+first+count/2,spheres.begin()+first+count,[axis](const SphereObj&a,const SphereObj&b){return axis==0?a.x<b.x:axis==1?a.y<b.y:a.z<b.z;});
            build(first,count/2);build(first+count/2,count-count/2);}
        nodes[index].next=(int)nodes.size();return index;
    };
    if(n>16)build(0,n);
    for(int i=0;i<g_ndev;++i){auto& d=g_devs[i];cudaSetDevice(d.id);d.numSpheres=n;
        if(n)cudaMemcpy(d.spheres,spheres.data(),n*sizeof(SphereObj),cudaMemcpyHostToDevice);
        if(!d.sphereBvh)cudaMalloc(&d.sphereBvh,MAX_SPHERES*2*sizeof(SphereBVHNode));
        d.sphereNodeCount=(int)nodes.size();
        if(!nodes.empty())cudaMemcpy(d.sphereBvh,nodes.data(),nodes.size()*sizeof(SphereBVHNode),cudaMemcpyHostToDevice);
    }
}

void rt_upload_vol_entities(const VolEntityD* list, int n,
                            double originX, double originY, double originZ) {
    if (n < 0) n = 0;
    if (n > MAX_VOL_ENTITIES) n = MAX_VOL_ENTITIES;
    std::vector<VolEntityGPU> gpu((size_t)n);
    for (int i = 0; i < n; ++i) {
        const VolEntityD& e = list[i];
        VolEntityGPU& g = gpu[(size_t)i];
        g.x = (float)(e.x - originX);
        g.y = (float)(e.y - originY);
        g.z = (float)(e.z - originZ);
        g.radius = e.radius;
        g.height = e.height;
        g.density = e.density;
        g.coverage = e.coverage;
        g.intensity = e.intensity;
        g.colorR = e.colorR; g.colorG = e.colorG; g.colorB = e.colorB;
        g.dirX = e.dirX; g.dirY = e.dirY; g.dirZ = e.dirZ;
        g.noiseScale = e.noiseScale;
        g.anisotropy = e.anisotropy;
        g.kind = (float)e.kind;
        g.subtype = (float)e.subtype;
        g.seed = (float)e.seed;
        g.id = (float)e.id;
    }
    for (int i = 0; i < g_ndev; ++i) {
        auto& d = g_devs[i];
        cudaSetDevice(d.id);
        if (n > 0 && d.volEntities)
            cudaMemcpy(d.volEntities, gpu.data(), (size_t)n * sizeof(VolEntityGPU),
                       cudaMemcpyHostToDevice);
        d.numVolEntities = d.volEntities ? n : 0;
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

namespace {
void gpuCheck(cudaError_t e,const char* operation) {
    if(e!=cudaSuccess){fprintf(stderr,"renderer: %s: %s\n",operation,cudaGetErrorString(e));std::abort();}
}
WorldGPU deviceWorld(const DevCtx& d,const CamParams& cam) {
    WorldGPU w{};w.large=d.large;w.subdivIdx=d.subdiv;w.subpool=d.subpool;w.submask=d.submask;
    w.spheres=d.spheres;w.numSpheres=d.numSpheres;
    w.volEntities=d.volEntities;w.numVolEntities=d.numVolEntities;w.volOffset=f3(0,0,0);
    w.texData=d.texData;w.texOffset=d.texOffset;w.texSize=d.texSize;w.texCount=d.texCount;
    w.mats=d.mats;
    static const bool noProbes=std::getenv("VOXELRT_NO_PROBES")!=nullptr;
    w.probes=(noProbes||!g_lightCache)?nullptr:d.probes;
    w.probeCap=(noProbes||!g_lightCache)?0:d.probeCap;
    w.cX=d.cX;w.cY=d.cY;w.cZ=d.cZ;w.meta=d.meta;w.ringX=d.ringX;w.ringY=d.ringY;w.ringZ=d.ringZ;
    w.cloudMap=cam.cloudCache&&cam.cloudQuality>=2?d.cloudMap:nullptr;w.cloudMapW=d.cloudMapW;w.cloudMapH=d.cloudMapH;
    // The baked sky is a Plan B (deterministic) optimisation; other modes and
    // the reference tests keep the exact analytic gradient.
    w.skyMap=(cam.deterministic&&d.skyValid)?d.skyMap[d.skyReadIdx]:nullptr;
    w.skyMapW=d.skyMapW;w.skyMapH=d.skyMapH;
    w.cloudCenter=cam.pos;
    w.lodCenter=f3(floorf(cam.pos.x/CHUNK)*CHUNK+CHUNK*.5f,
                   floorf(cam.pos.y/CHUNK)*CHUNK+CHUNK*.5f,
                   floorf(cam.pos.z/CHUNK)*CHUNK+CHUNK*.5f);
    w.lodStart=d.lodStart;w.reference=cam.reference;
    w.cloudActive=g_cloudActive?1:0;
    w.cloudCells=d.cloudCells;
    for(int i=0;i<3;++i) w.farBands[i]=d.farBands[i];
    w.farBandCount=d.farBandCount;w.farDistance=d.farDistance;
    // streaming readiness (RT3 overrides these with its own mask later)
    w.cellReady=d.readyMask;w.cellReadySpan=d.readySpan;
    w.cellReadyMod[0]=d.readyModX;w.cellReadyMod[1]=d.readyModY;w.cellReadyMod[2]=d.readyModZ;
    w.cellReadyDim[0]=d.readyDimX;w.cellReadyDim[1]=d.readyDimY;w.cellReadyDim[2]=d.readyDimZ;
    w.nearTraceDist=g_traceDist;w.traceDist=fmaxf(g_traceDist,d.farDistance);w.sphereBvh=d.sphereNodeCount?d.sphereBvh:nullptr;w.sphereNodeCount=d.sphereNodeCount;
    return w;
}
void updateCloudCache(DevCtx& d,const CamParams& c) {
    if(!c.cloudCache||c.cloudQuality<2)return;
    int width=c.width>=1024?512:256,height=width/2;
    if(d.cloudMapW!=width) {
        cudaFree(d.cloudMap);d.cloudMap=nullptr;
        gpuCheck(cudaMalloc(&d.cloudMap,(size_t)width*height*sizeof(float4)),"cloud cache allocation");
        d.cloudMapW=width;d.cloudMapH=height;d.cloudValid=false;
    }
    // In clean mode resetHistory is set on every frame by design. Treating
    // that as a cache invalidation re-baked the whole cloud map 60 times a
    // second. The camera/weather/day comparisons below still catch real
    // changes; a moving sun is also tracked explicitly.
    const bool clean = c.deterministic != 0;
    bool changed=!d.cloudValid || (!clean && c.resetHistory) ||
        len3(c.pos-d.cloudCam.pos)>.05f ||
        c.cloudDensity!=d.cloudCam.cloudDensity||fabsf(c.windTime-d.cloudCam.windTime)>.25f||
        c.cloudTowers!=d.cloudCam.cloudTowers||c.overcast!=d.cloudCam.overcast||
        c.rngSeed!=d.cloudCam.rngSeed||fabsf(c.dayTime-d.cloudCam.dayTime)>.1f||
        fabsf(c.animTime-d.cloudCam.animTime)>.25f||
        memcmp(&c.atmo,&d.cloudCam.atmo,sizeof(c.atmo))!=0||
        (!clean && c.frame%4==0);
    if(changed){dim3 block(16,8),grid((width+15)/16,(height+7)/8);
        cloudCacheKernel<<<grid,block,0,d.stream>>>(c,d.cloudMap,width,height);d.cloudCam=c;d.cloudValid=true;}
}
// Bake the clear sky into a directional LUT. Eight horizontal bands are
// generated per frame, so the sun moving does not create a frame spike; the
// previous map stays bound until the new one is complete.
void updateSkyCache(DevCtx& d, CamParams c) {
    if(!c.deterministic) return;
    const int W=512,H=256;
    if(d.skyMapW!=W) {
        for(auto& p:d.skyMap) if(p) { cudaFree(p); p=nullptr; }
        if(cudaMalloc(&d.skyMap[0],(size_t)W*H*sizeof(float4))!=cudaSuccess||
           cudaMalloc(&d.skyMap[1],(size_t)W*H*sizeof(float4))!=cudaSuccess) {
            cudaGetLastError();
            for(auto& p:d.skyMap) if(p) { cudaFree(p); p=nullptr; }
            d.skyMapW=d.skyMapH=0; d.skyValid=false; return;
        }
        d.skyMapW=W;d.skyMapH=H;d.skyValid=false;d.skyBand=0;d.skyReadIdx=0;
    }
    // A bake in progress is not a parameter change. Treating !skyValid as
    // one restarted the eight-band sequence at band 0 on every frame, so the
    // clean-mode sky LUT never became valid.
    const bool paramsChanged = (!d.skyValid && d.skyBand==0) ||
        fabsf(c.dayTime-d.skyCam.dayTime)>2.f ||
        fabsf((c.pos.y+c.originY)-(d.skyCam.pos.y+d.skyCam.originY))>0.1f ||
        memcmp(&c.atmo,&d.skyCam.atmo,sizeof(c.atmo))!=0 ||
        c.overcast!=d.skyCam.overcast;
    if(paramsChanged && d.skyBand!=0) {
        // The old code kept writing the remaining bands with new parameters
        // into a buffer that already held old bands, producing visible
        // horizontal seams. Restart the whole bake; the previous map stays
        // bound until the new one is complete.
        d.skyBand=0;
        d.skyValid=false;
    }
    if(d.skyBand==0 && paramsChanged) { d.skyCam=c; d.skyValid=false; }
    if(d.skyValid) return;
    const int bands=8, rows=(H+bands-1)/bands;
    const int y0=d.skyBand*rows, y1=std::min(H,y0+rows);
    dim3 block(32,4), grid((W+31)/32,(y1-y0+3)/4);
    skyCacheKernel<<<grid,block,0,d.stream>>>(c,d.skyMap[1-d.skyReadIdx],W,H,y0,y1);
    if(++d.skyBand>=bands) { d.skyReadIdx=1-d.skyReadIdx; d.skyBand=0; d.skyValid=true;
    }
}
void updateHistory(DevCtx& d,CamParams c) {
    // A motion-blurred frame integrates a range of camera poses, so the
    // single-pose reprojection history no longer describes it.
    if(!c.reproject||c.shutter>1e-5f){d.historyValid=false;return;}
    size_t pixels=(size_t)c.width*c.tileH;
    if(!d.history){gpuCheck(cudaMalloc(&d.history,pixels*sizeof(HistoryPixel)),"history allocation");gpuCheck(cudaMemsetAsync(d.history,0,pixels*sizeof(HistoryPixel),d.stream),"history clear");}
    bool motion=d.historyValid&&!c.resetHistory&&c.blend>=.999f&&
        (len3(c.pos-d.previousCam.pos)>1e-5f||len3(c.fwd-d.previousCam.fwd)>1e-5f);
    dim3 block(16,8),grid((c.width+15)/16,(c.tileH+7)/8);
    if(motion) {
        historyReprojectKernel<<<grid,block,0,d.stream>>>(c,d.previousCam,d.accum,d.albedo,d.normal,d.depth,d.history,d.scrA,d.scrB);
        gpuCheck(cudaMemcpyAsync(d.accum,d.scrA,pixels*sizeof(float3),cudaMemcpyDeviceToDevice,d.stream),"history apply");
        // The reprojection rewrote the accumulator, so the variance of the
        // old accumulation no longer describes it. Drop it: the filter falls
        // back to its constant width until the accumulation has built a new
        // variance up.
        if (d.accumVar)
            varDropKernel<<<(pixels+255)/256,256,0,d.stream>>>(d.accum,d.accumVar,(int)pixels);
    }
    historyCommitKernel<<<grid,block,0,d.stream>>>(c,d.accum,d.albedo,d.normal,d.depth,d.history,motion?d.scrB:nullptr);
    d.previousCam=c;d.historyValid=true;
}
void postDevice(DevCtx& d,CamParams c) {
    c.tileY0=d.tileY0;c.tileH=d.tileH;
    dim3 block(16,16),grid((g_w+15)/16,(d.tileH+15)/16);
    int iters=std::max(0,std::min(4,c.denoise?c.denoiseRadius:0));
    const int dilation[4]={1,2,4,8};float3* src=d.accum;float3* dst=d.scrA;float3* spare=d.scrB;
    for(int k=0;k<iters;++k) {
        bool last=k==iters-1;
        denoiseKernel<<<grid,block,0,d.stream>>>(c,src,d.accum,d.accumVar,d.albedo,d.normal,
                                                 last?nullptr:dst,last?d.fb:nullptr,dilation[k]);
        if(!last){src=dst;std::swap(dst,spare);}
    }
    // Low-spec bloom. A split frame cannot run it (see the kernel comment),
    // and the frame has to be at least 2x2 for a pyramid to exist at all.
    bool bloom = c.lowSpec && c.bloom > 0.f && g_ndev == 1 && d.bloomMip[0];
    if (bloom) {
        // level 0: half-res prefilter of the HDR frame
        dim3 b0((d.bloomW[0] + 15) / 16, (d.bloomH[0] + 15) / 16);
        bloomPrefilterKernel<<<b0,block,0,d.stream>>>(d.accum,g_w,g_h,
                                                      d.bloomMip[0],d.bloomW[0],d.bloomH[0]);
        // down the pyramid
        int levels = 1;
        for (int i = 1; i < kBloomLevels; ++i) {
            if (!d.bloomMip[i]) break;
            dim3 bd((d.bloomW[i] + 15) / 16, (d.bloomH[i] + 15) / 16);
            bloomDownKernel<<<bd,block,0,d.stream>>>(d.bloomMip[i-1],d.bloomW[i-1],d.bloomH[i-1],
                                                     d.bloomMip[i],d.bloomW[i],d.bloomH[i]);
            ++levels;
        }
        // back up, adding each coarser level into the finer one
        for (int i = levels - 1; i > 0; --i) {
            dim3 bu((d.bloomW[i-1] + 15) / 16, (d.bloomH[i-1] + 15) / 16);
            bloomUpKernel<<<bu,block,0,d.stream>>>(d.bloomMip[i],d.bloomW[i],d.bloomH[i],
                                                   d.bloomMip[i-1],d.bloomW[i-1],d.bloomH[i-1]);
        }
        // the accumulated pyramid is N times the energy of one level, so the
        // strength is divided by the level count to keep it a fraction
        tonemapBloomKernel<<<grid,block,0,d.stream>>>(c,d.accum,d.bloomMip[0],
                                                      d.bloomW[0],d.bloomH[0],
                                                      c.bloom / (float)levels,d.fb);
    } else if(!iters) {
        tonemapKernel<<<grid,block,0,d.stream>>>(c,d.accum,d.fb);
    }
    d.useAA = false;
    // The kernel reads the full-frame image; with a split frame each device
    // only filled its own band, so FXAA has to stay single-device.
    if (c.deterministic && g_ndev == 1) {
        dim3 aagrid((g_w + 15) / 16, (g_h + 15) / 16);
        fxaaKernel<<<aagrid, block, 0, d.stream>>>(d.fb, d.fbAA, g_w, g_h);
        d.useAA = true;
    }
    gpuCheck(cudaPeekAtLastError(),"postprocess launch");
    gpuCheck(cudaEventRecord(d.done,d.stream),"frame event");
}
void hostReadback() {
    for(int i=0;i<g_ndev;++i) {
        auto& d=g_devs[i];cudaSetDevice(d.id);size_t pixels=(size_t)(d.ownY1-d.ownY0)*g_w;
        const uchar4* src = d.useAA ? d.fbAA : d.fb;
        gpuCheck(cudaMemcpyAsync(g_hostfb+(size_t)d.ownY0*g_w,src+(size_t)d.ownY0*g_w,pixels*sizeof(uchar4),cudaMemcpyDeviceToHost,d.stream),"color readback");
        int row=g_h-d.ownY1;
        gpuCheck(cudaMemcpyAsync(g_hostDepth+(size_t)row*g_w,d.depth+(size_t)row*g_w,pixels*sizeof(float),cudaMemcpyDeviceToHost,d.stream),"depth readback");
    }
    for(int i=0;i<g_ndev;++i){cudaSetDevice(g_devs[i].id);gpuCheck(cudaStreamSynchronize(g_devs[i].stream),"frame completion");}
}
// Read the markers of the frame that just finished. This synchronizes, so it
// only runs while the profiler is on; it never touches the normal path.
void collectPassTimes(double cpuMs) {
    if(!g_passTiming) return;
    float trace=0.f,history=0.f,denoise=0.f,present=0.f;
    bool any=false;
    for(int i=0;i<g_ndev;++i) {
        auto& d=g_devs[i];
        if(!d.profPending) continue;
        cudaSetDevice(d.id);
        if(cudaEventSynchronize(d.prof[3])!=cudaSuccess){cudaGetLastError();d.profPending=false;continue;}
        float a=0.f,b=0.f,c=0.f;
        cudaEventElapsedTime(&a,d.prof[0],d.prof[1]);
        cudaEventElapsedTime(&b,d.prof[1],d.prof[2]);
        cudaEventElapsedTime(&c,d.prof[2],d.prof[3]);
        // the frame waits for the slowest device, so report the maximum
        trace=fmaxf(trace,a);history=fmaxf(history,b);denoise=fmaxf(denoise,c);
        d.profPending=false;any=true;
    }
    if(g_profPresentPending&&g_profPresent[1]) {
        cudaSetDevice(g_glDevice>=0?g_glDevice:g_devs[0].id);
        if(cudaEventSynchronize(g_profPresent[1])==cudaSuccess) {
            float p=0.f;
            cudaEventElapsedTime(&p,g_profPresent[0],g_profPresent[1]);
            present=p;any=true;
        } else cudaGetLastError();
        g_profPresentPending=false;
    }
    if(!any) return;
    g_profRing[g_profAt]=ProfSample{trace,history,denoise,present,(float)cpuMs};
    g_profAt=(g_profAt+1)%kProfWindow;
    if(g_profCount<kProfWindow)++g_profCount;
    if(g_profCount==kProfWindow&&g_profAt==0) {
        // one line per window, so offline runs (voxelbench) get a result too
        double tr=0,hi=0,dn=0,pr=0,cp=0;
        for(int i=0;i<kProfWindow;++i) {
            tr+=g_profRing[i].trace;hi+=g_profRing[i].history;
            dn+=g_profRing[i].denoise;pr+=g_profRing[i].present;
            cp+=g_profRing[i].cpu;
        }
        const double n=(double)kProfWindow;
        fprintf(stderr,"pass timing: trace %.2f  history %.2f  denoise %.2f  present %.2f  cpu %.2f ms (avg %d frames)\n",
                tr/n,hi/n,dn/n,pr/n,cp/n,kProfWindow);
    }
}
bool presentGL() {
    if(!g_glActive)return false;
    cudaSetDevice(g_glDevice);
    if(cudaGraphicsMapResources(2,g_glResources,g_glStream)!=cudaSuccess){cudaGetLastError();g_glActive=false;return false;}
    void* color=nullptr;void* depth=nullptr;size_t colorBytes=0,depthBytes=0;
    cudaError_t error=cudaGraphicsResourceGetMappedPointer(&color,&colorBytes,g_glResources[0]);
    if(error==cudaSuccess)error=cudaGraphicsResourceGetMappedPointer(&depth,&depthBytes,g_glResources[1]);
    if(error==cudaSuccess&&(colorBytes<(size_t)g_w*g_h*4||depthBytes<(size_t)g_w*g_h*4))error=cudaErrorInvalidValue;
    // wait on every device before the copies so the present timing marker
    // measures the copy, not the render it was waiting for
    for(int i=0;i<g_ndev&&error==cudaSuccess;++i)
        error=cudaStreamWaitEvent(g_glStream,g_devs[i].done,0);
    bool prof=g_passTiming;
    if(prof&&(!g_profPresent[0]||!g_profPresent[1])) {
        if(cudaEventCreate(&g_profPresent[0])!=cudaSuccess||
           cudaEventCreate(&g_profPresent[1])!=cudaSuccess) {
            cudaGetLastError();
            if(g_profPresent[0]){cudaEventDestroy(g_profPresent[0]);g_profPresent[0]=nullptr;}
            if(g_profPresent[1]){cudaEventDestroy(g_profPresent[1]);g_profPresent[1]=nullptr;}
            prof=false;
        }
    }
    if(prof&&error==cudaSuccess)cudaEventRecord(g_profPresent[0],g_glStream);
    for(int i=0;i<g_ndev&&error==cudaSuccess;++i) {
        const auto& d=g_devs[i];size_t bytes=(size_t)(d.ownY1-d.ownY0)*g_w*4;
        const uchar4* src = d.useAA ? d.fbAA : d.fb;
        void* cd=(uchar4*)color+(size_t)d.ownY0*g_w;void* dd=(float*)depth+(size_t)(g_h-d.ownY1)*g_w;
        if(d.id==g_glDevice) {
            error=cudaMemcpyAsync(cd,src+(size_t)d.ownY0*g_w,bytes,cudaMemcpyDeviceToDevice,g_glStream);
            if(error==cudaSuccess)error=cudaMemcpyAsync(dd,d.depth+(size_t)(g_h-d.ownY1)*g_w,bytes,cudaMemcpyDeviceToDevice,g_glStream);
        } else {
            error=cudaMemcpyPeerAsync(cd,g_glDevice,src+(size_t)d.ownY0*g_w,d.id,bytes,g_glStream);
            if(error==cudaSuccess)error=cudaMemcpyPeerAsync(dd,g_glDevice,d.depth+(size_t)(g_h-d.ownY1)*g_w,d.id,bytes,g_glStream);
        }
    }
    if(prof&&error==cudaSuccess) {
        cudaEventRecord(g_profPresent[1],g_glStream);
        g_profPresentPending=true;
    }
    cudaError_t unmap=cudaGraphicsUnmapResources(2,g_glResources,g_glStream);
    if(error!=cudaSuccess||unmap!=cudaSuccess){cudaStreamSynchronize(g_glStream);cudaGetLastError();g_glActive=false;return false;}
    gpuCheck(cudaEventRecord(g_glDone,g_glStream),"interop event");g_glHasFrame=true;
    return true;
}
}
int rt_debug_history_reuse() {
    rt_wait();unsigned sum=0;
    for(int i=0;i<g_ndev;++i){auto& d=g_devs[i];if(!d.history)continue;cudaSetDevice(d.id);
        unsigned* counter=nullptr;
        if(cudaMalloc(&counter,sizeof(unsigned))!=cudaSuccess){cudaGetLastError();continue;}
        cudaMemsetAsync(counter,0,sizeof(unsigned),d.stream);
        int pixels=g_w*d.tileH;historyCountKernel<<<(pixels+127)/128,128,0,d.stream>>>(d.history,pixels,counter);
        unsigned n=0;gpuCheck(cudaMemcpyAsync(&n,counter,sizeof(n),cudaMemcpyDeviceToHost,d.stream),"history diagnostic");
        gpuCheck(cudaStreamSynchronize(d.stream),"history diagnostic");sum+=n;
        cudaFree(counter);}
    return (int)sum;
}
bool rt_debug_trace(const TestRay* rays,TestHit* result,int count,bool reference) {
    if(count<=0)return true;if(g_backend!=RT_BACKEND_DDA)return false;
    rt_wait();auto& d=g_devs[0];cudaSetDevice(d.id);cudaStreamSynchronize(0);
    TestRay* dr=nullptr;TestHit* dh=nullptr;
    if(cudaMalloc(&dr,(size_t)count*sizeof(TestRay))!=cudaSuccess)return false;
    if(cudaMalloc(&dh,(size_t)count*sizeof(TestHit))!=cudaSuccess){cudaFree(dr);return false;}
    cudaMemcpy(dr,rays,(size_t)count*sizeof(TestRay),cudaMemcpyHostToDevice);cudaStreamSynchronize(0);
    CamParams cam{};cam.reference=reference;WorldGPU world=deviceWorld(d,cam);
    debugTraceKernel<<<(count+127)/128,128,0,d.stream>>>(world,dr,dh,count);
    bool ok=cudaStreamSynchronize(d.stream)==cudaSuccess && cudaMemcpy(result,dh,(size_t)count*sizeof(TestHit),cudaMemcpyDeviceToHost)==cudaSuccess;
    cudaFree(dr);cudaFree(dh);return ok;
}

bool rt_gl_active(){return g_glActive;}
void rt_gl_unregister_buffers() {
    if(g_glDevice<0)return;
    cudaSetDevice(g_glDevice);if(g_glStream)cudaStreamSynchronize(g_glStream);
    for(auto& resource:g_glResources){if(resource)cudaGraphicsUnregisterResource(resource);resource=nullptr;}
    if(g_glDone)cudaEventDestroy(g_glDone);if(g_glStream)cudaStreamDestroy(g_glStream);
    for(auto& e:g_profPresent){if(e)cudaEventDestroy(e);e=nullptr;}
    g_profPresentPending=false;
    g_glDone=nullptr;g_glStream=nullptr;g_glDevice=-1;g_glActive=g_glHasFrame=false;
}
bool rt_gl_register_buffers(unsigned color,unsigned depth) {
    rt_gl_unregister_buffers();
    if(std::getenv("VOXELRT_NO_INTEROP"))return false;
    unsigned count=0;int devices[2]{};
    if(cudaGLGetDevices(&count,devices,2,cudaGLDeviceListCurrentFrame)!=cudaSuccess||!count){cudaGetLastError();return false;}
    g_glDevice=devices[0];cudaSetDevice(g_glDevice);
    for(int i=0;i<g_ndev;++i)if(g_devs[i].id!=g_glDevice) {
        int peer=0;cudaDeviceCanAccessPeer(&peer,g_glDevice,g_devs[i].id);
        if(!peer){g_glDevice=-1;return false;}
        cudaError_t e=cudaDeviceEnablePeerAccess(g_devs[i].id,0);
        if(e!=cudaSuccess&&e!=cudaErrorPeerAccessAlreadyEnabled){cudaGetLastError();g_glDevice=-1;return false;}cudaGetLastError();
    }
    if(cudaStreamCreateWithFlags(&g_glStream,cudaStreamNonBlocking)!=cudaSuccess||
       cudaEventCreateWithFlags(&g_glDone,cudaEventDisableTiming)!=cudaSuccess||
       cudaGraphicsGLRegisterBuffer(&g_glResources[0],color,cudaGraphicsRegisterFlagsWriteDiscard)!=cudaSuccess||
       cudaGraphicsGLRegisterBuffer(&g_glResources[1],depth,cudaGraphicsRegisterFlagsWriteDiscard)!=cudaSuccess) {
        cudaGetLastError();rt_gl_unregister_buffers();return false;
    }
    g_glActive=true;return true;
}
void rt_render(const CamParams& cam) {
    auto profStart = g_passTiming ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
    if((cam.width!=g_w||cam.height!=g_h)&&cam.width>0&&cam.height>0) {
        // the per-device tile buffers are sized w*tileH: rendering with a
        // camera whose width differs from the frame indexes them out of
        // bounds, so the frame follows the camera
        fprintf(stderr,"renderer: resizing the %dx%d frame to the %dx%d camera\n",
                g_w,g_h,cam.width,cam.height);
        if(!rt_resize(cam.width,cam.height)){fprintf(stderr,"renderer: camera resize failed\n");std::abort();}
    }
    for(int i=0;i<g_ndev;++i) {
        auto& d=g_devs[i];cudaSetDevice(d.id);
        gpuCheck(cudaEventRecord(d.uploaded,0),"upload event");
        gpuCheck(cudaStreamWaitEvent(d.stream,d.uploaded,0),"upload dependency");
        if(g_glActive&&g_glHasFrame)gpuCheck(cudaStreamWaitEvent(d.stream,g_glDone,0),"presentation dependency");
        CamParams c=cam;c.tileY0=d.tileY0;c.tileH=d.tileH;
        if(g_passTiming)cudaEventRecord(d.prof[0],d.stream); // trace (with the cloud cache) starts here
        updateCloudCache(d,c);updateSkyCache(d,c);WorldGPU w=deviceWorld(d,c);
        if(g_backend==RT_BACKEND_OPTIX) {
            if(!rt_optix_launch(c,w,d.accum,d.accumVar,d.albedo,d.normal,d.depth,d.stream)){fprintf(stderr,"OptiX launch failed\n");std::abort();}
        } else if(g_backend==RT_BACKEND_RT3) {
            if(!rt3_sync_device(w,c)||!rt3_launch(c,w,d.accum,d.accumVar,d.albedo,d.normal,d.depth,d.stream)){fprintf(stderr,"RT3 launch failed\n");std::abort();}
        } else {
            dim3 block(32,4),grid((g_w+block.x-1)/block.x,(d.tileH+block.y-1)/block.y); // __launch_bounds__(128,...) fits this layout only
            renderKernel<<<grid,block,0,d.stream>>>(c,w,d.accum,d.accumVar,d.albedo,d.normal,d.depth);
            gpuCheck(cudaPeekAtLastError(),"path trace launch");
        }
        if(g_passTiming)cudaEventRecord(d.prof[1],d.stream);
        updateHistory(d,c);
        if(g_passTiming)cudaEventRecord(d.prof[2],d.stream);
        postDevice(d,c);
        if(g_passTiming){cudaEventRecord(d.prof[3],d.stream);d.profPending=true;}
    }
    bool direct=presentGL();
    if(!direct)hostReadback();
    ++g_frameSerial;if(!direct)g_hostSerial=g_frameSerial;
    if(g_passTiming)
        collectPassTimes(std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-profStart).count());
}
void rt_postprocess(const CamParams& cam) {
    for(int i=0;i<g_ndev;++i){auto& d=g_devs[i];cudaSetDevice(d.id);if(g_glActive&&g_glHasFrame)gpuCheck(cudaStreamWaitEvent(d.stream,g_glDone,0),"postprocess presentation dependency");postDevice(d,cam);}
    bool direct=presentGL();
    if(!direct)hostReadback();
    ++g_frameSerial;if(!direct)g_hostSerial=g_frameSerial;
}
const unsigned char* rt_pixels(){
    if(g_hostfb && g_hostSerial!=g_frameSerial){hostReadback();g_hostSerial=g_frameSerial;}
    return (const unsigned char*)g_hostfb;
}
const float* rt_depth(){
    if(g_hostDepth && g_hostSerial!=g_frameSerial){hostReadback();g_hostSerial=g_frameSerial;}
    return g_hostDepth;
}
int rt_width()  { return g_w; }
int rt_height() { return g_h; }

void rt_set_pass_timing(bool on) {
    if(on==g_passTiming) return;
    g_passTiming=on;
    g_profAt=g_profCount=0;
    g_profPresentPending=false;
    for(int i=0;i<2;++i)g_devs[i].profPending=false;
}
bool rt_pass_timing_enabled() { return g_passTiming; }
RtPassTimes rt_pass_times() {
    RtPassTimes t{};
    if(g_profCount<=0) return t;
    double trace=0,history=0,denoise=0,present=0,cpu=0;
    for(int i=0;i<g_profCount;++i) {
        trace+=g_profRing[i].trace;history+=g_profRing[i].history;
        denoise+=g_profRing[i].denoise;present+=g_profRing[i].present;
        cpu+=g_profRing[i].cpu;
    }
    const double n=(double)g_profCount;
    t.trace=(float)(trace/n);t.history=(float)(history/n);
    t.denoise=(float)(denoise/n);t.present=(float)(present/n);
    t.cpu=(float)(cpu/n);t.frames=g_profCount;
    return t;
}

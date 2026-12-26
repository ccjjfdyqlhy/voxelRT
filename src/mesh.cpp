#include "mesh.h"
#include "world.h"
#include "materials.h"

#include <cmath>
#include <cstring>
#include <algorithm>

namespace {

// defined below; smallAt needs it for the coarse proxy of pool-less cells
uint8_t lodMaterial(const World& w, int x, int y, int z);

// Cloud blocks are volumetric media, not opaque geometry: the mesh
// backends must see through them. They are handled by the shader's cloud
// layer traversal.
inline uint8_t cleanMat(uint8_t m) {
    return matIsCloud(m) ? (uint8_t)MAT_EMPTY : m;
}
// window-local large-cell material (MAT_EMPTY outside the window)
inline uint8_t largeAt(const World& w, int x, int y, int z) {
    if ((unsigned)x >= (unsigned)(w.winChunksX * CHUNK) ||
        (unsigned)y >= (unsigned)(w.winChunksY * CHUNK) ||
        (unsigned)z >= (unsigned)(w.winChunksZ * CHUNK))
        return MAT_EMPTY;
    return cleanMat(w.winLarge[w.windowCellIndex(x,y,z)]);
}

// window-local small-block material (slot from the window pool), or MAT_EMPTY
inline uint8_t smallAt(const World& w, int x, int y, int z) {
    if ((unsigned)x >= (unsigned)(w.winChunksX * CHUNK * SUB_SCALE) ||
        (unsigned)y >= (unsigned)(w.winChunksY * CHUNK * SUB_SCALE) ||
        (unsigned)z >= (unsigned)(w.winChunksZ * CHUNK * SUB_SCALE))
        return MAT_EMPTY;
    int lx = x >> 3, ly = y >> 3, lz = z >> 3;
    int ci = w.windowCellIndex(lx,ly,lz);
    if (w.winLarge[ci] != MAT_SUBDIV) return MAT_EMPTY;
    int slot = w.winSubdiv[ci];
    if (slot < 0) {
        // pool-less (LOD) chunk: the cell renders as its coarse proxy, so an
        // interface face has to cull against that proxy and not against air
        return lodMaterial(w, lx, ly, lz);
    }
    int sx = x & 7, sy = y & 7, sz = z & 7;
    return cleanMat(w.winPool[(size_t)slot * SUB_CELLS + (sz * SUB_SCALE + sy) * SUB_SCALE + sx]);
}

// face directions: index f -> (axis = f>>1, sign = (f&1) ? +1 : -1)
// f: 0 -X, 1 +X, 2 -Y, 3 +Y, 4 -Z, 5 +Z
const int DIR[6][3] = { { -1,0,0 }, { 1,0,0 }, { 0,-1,0 }, { 0,1,0 }, { 0,0,-1 }, { 0,0,1 } };

inline float2 f2(float u, float v) { return make_float2(u, v); }

// 4 face corners in a fixed order (matches emitFace below)
void faceCorners(float ox, float oy, float oz, float s, int axis, int sign,
                 float3 c[4]) {
    if (axis == 0) {
        float v = sign > 0 ? ox + s : ox;
        c[0] = f3(v, oy, oz);          c[1] = f3(v, oy + s, oz);
        c[2] = f3(v, oy + s, oz + s);  c[3] = f3(v, oy, oz + s);
    } else if (axis == 1) {
        float v = sign > 0 ? oy + s : oy;
        c[0] = f3(ox, v, oz);          c[1] = f3(ox + s, v, oz);
        c[2] = f3(ox + s, v, oz + s);  c[3] = f3(ox, v, oz + s);
    } else {
        float v = sign > 0 ? oz + s : oz;
        c[0] = f3(ox, oy, v);          c[1] = f3(ox + s, oy, v);
        c[2] = f3(ox + s, oy + s, v);  c[3] = f3(ox, oy + s, v);
    }
}

// UV of a point on a large face whose origin block is (ox,oy,oz), size `size`.
// (Matches the device-side faceUV in renderer.cu.)
float2 faceUVLocal(float px, float py, float pz,
                   float ox, float oy, float oz, float size, int axis) {
    float lx = (px - ox) / size, ly = (py - oy) / size, lz = (pz - oz) / size;
    if (axis == 0) return f2(lz, 1.f - ly);
    if (axis == 1) return f2(lx, lz);
    return f2(lx, 1.f - ly);
}

// Push one quad (2 triangles) with per-vertex UVs. origin/size are CHUNK-LOCAL.
void emitFace(ChunkMesh& m, float ox, float oy, float oz, float s,
              int axis, int sign, uint8_t mat, const float2 uvs[4]) {
    float3 c[4];
    faceCorners(ox, oy, oz, s, axis, sign, c);
    uint32_t b = (uint32_t)m.verts.size();
    for (int i = 0; i < 4; ++i) {
        m.verts.push_back(c[i]);
        m.uv.push_back(uvs[i]);
    }
    m.idx.push_back(b); m.idx.push_back(b + 1); m.idx.push_back(b + 2);
    m.idx.push_back(b); m.idx.push_back(b + 2); m.idx.push_back(b + 3);
    m.mat.push_back(mat); m.mat.push_back(mat);
    uint32_t n = (uint32_t)(axis << 1) | (sign > 0 ? 1u : 0u);
    m.normal.push_back(n); m.normal.push_back(n);
}

} // namespace

namespace {
bool visibleFace(uint8_t material,uint8_t neighbor);
void meshSmallGrid(const World&,ChunkMesh&,int,int,int,int,int,int,const uint8_t*);
}

static void meshBuildChunkDetailed(const World& w, int wci, ChunkMesh& out) {
    out.clear();
    int wx,wy,wz;w.windowChunkCoords(wci,wx,wy,wz);
    // chunk-local origin (blocks). Vertices are stored CHUNK-LOCAL so a mesh
    // stays valid when the render window slides: only the TLAS instance
    // transform (chunk abs position - window origin) needs to change.
    const int bx0 = wx * CHUNK, by0 = wy * CHUNK, bz0 = wz * CHUNK; // window-local
    const uint8_t* chunkCells = &w.winLarge[(size_t)w.windowChunkIndex(wx,wy,wz)*CHUNK_CELLS];
    auto materialAt = [&](int x, int y, int z) -> uint8_t {
        const int lx=x-bx0,ly=y-by0,lz=z-bz0;
        if ((unsigned)lx<CHUNK && (unsigned)ly<CHUNK && (unsigned)lz<CHUNK)
            return cleanMat(chunkCells[(lz*CHUNK+ly)*CHUNK+lx]);
        return largeAt(w,x,y,z);
    };

    for (int lz = 0; lz < CHUNK; ++lz)
    for (int ly = 0; ly < CHUNK; ++ly)
    for (int lx = 0; lx < CHUNK; ++lx) {
        const int x = bx0 + lx, y = by0 + ly, z = bz0 + lz; // window-local
        const uint8_t m = cleanMat(chunkCells[(lz*CHUNK+ly)*CHUNK+lx]);
        if (m == MAT_SUBDIV) {
            const int ci = w.windowCellIndex(x,y,z);
            const int slot = w.winSubdiv[ci];
            if (slot < 0) continue;
            const uint8_t* sub = &w.winPool[(size_t)slot * SUB_CELLS];
            meshSmallGrid(w,out,x,y,z,lx,ly,lz,sub);
        } else if (m != MAT_EMPTY) {
            for (int f = 0; f < 6; ++f) {
                const int axis = f >> 1;
                const int sign = (f & 1) ? 1 : -1;
                const int nx = x + DIR[f][0], ny = y + DIR[f][1], nz = z + DIR[f][2];
                const uint8_t nm = materialAt(nx, ny, nz);
                if (nm == MAT_SUBDIV) {
                    // Subdivide this face into 8x8 patches so the interface
                    // with the neighbouring small blocks is watertight.
                    for (int a = 0; a < SUB_SCALE; ++a)
                    for (int b = 0; b < SUB_SCALE; ++b) {
                        // sub-cell coords inside the neighbour large cell
                        int sx2, sy2, sz2;
                        if (axis == 0) { sx2 = sign > 0 ? 0 : 7; sy2 = a; sz2 = b; }
                        else if (axis == 1) { sx2 = a; sy2 = sign > 0 ? 0 : 7; sz2 = b; }
                        else { sx2 = a; sy2 = b; sz2 = sign > 0 ? 0 : 7; }
                        const uint8_t sm = smallAt(w, nx * SUB_SCALE + sx2,
                                                   ny * SUB_SCALE + sy2,
                                                   nz * SUB_SCALE + sz2);
                        if(!visibleFace(m,sm))continue;
                        // patch origin in window-local blocks:
                        float wox = (axis == 0) ? (sign > 0 ? (float)(x + 1) : (float)x)
                                                : ((float)nx + a * SMALL_SIZE);
                        float woy = (axis == 1) ? (sign > 0 ? (float)(y + 1) : (float)y)
                                                : ((float)ny + b * SMALL_SIZE);
                        float woz = (axis == 2) ? (sign > 0 ? (float)(z + 1) : (float)z)
                                                : ((float)nz + b * SMALL_SIZE);
                        // UVs come from the LARGE face (the patch is its slice)
                        float3 c[4];
                        wox-=axis==0&&sign>0?SMALL_SIZE:0.f;
                        woy-=axis==1&&sign>0?SMALL_SIZE:0.f;
                        woz-=axis==2&&sign>0?SMALL_SIZE:0.f;
                        faceCorners(wox,woy,woz,SMALL_SIZE,axis,sign,c);
                        float2 uvs[4];
                        for (int k = 0; k < 4; ++k)
                            uvs[k] = faceUVLocal(c[k].x, c[k].y, c[k].z,
                                                 (float)x, (float)y, (float)z,
                                                 1.f, axis);
                        // geometry is stored chunk-local
                        emitFace(out, wox - bx0, woy - by0, woz - bz0,
                                 SMALL_SIZE, axis, sign, m, uvs);
                    }
                } else {
                    // Regular large faces are emitted by the greedy pass.
                }
            }
        }
    }
}

namespace {
bool dielectric(uint8_t m){return matIsDielectric(m);}
bool visibleFace(uint8_t m,uint8_t neighbor) {
    if(matIsCloud(m)) return false;
    if(matIsCloud(neighbor)) neighbor = MAT_EMPTY;
    if(!m||m==MAT_SUBDIV)return false;
    if(!neighbor)return true;
    const bool dm=dielectric(m), dn=dielectric(neighbor);
    // Opaque voxels own their faces next to a medium. Culling the sand
    // face under water (because MAT_WATER has the larger id) made the
    // mesh tracer see through the seafloor.
    if(!dm&&!dn)return false;
    if(!dm)return true;
    if(!dn)return false;
    // Two different dielectrics share one interface; emit it once so the
    // pair does not produce coincident double-sided triangles.
    return m!=neighbor&&m>neighbor;
}
void emitRectangle(ChunkMesh& out,int axis,int sign,float plane,float u,float v,float width,float height,uint8_t mat,float uvScale=1.f) {
    float3 c[4];
    if(axis==0){c[0]=f3(plane,v,u);c[1]=f3(plane,v+height,u);c[2]=f3(plane,v+height,u+width);c[3]=f3(plane,v,u+width);}
    else if(axis==1){c[0]=f3(u,plane,v);c[1]=f3(u+width,plane,v);c[2]=f3(u+width,plane,v+height);c[3]=f3(u,plane,v+height);}
    else {c[0]=f3(u,v,plane);c[1]=f3(u+width,v,plane);c[2]=f3(u+width,v+height,plane);c[3]=f3(u,v+height,plane);}
    uint32_t base=(uint32_t)out.verts.size();
    for(auto p:c){out.verts.push_back(p);out.uv.push_back(axis==0?f2(p.z*uvScale,1-p.y*uvScale):axis==1?f2(p.x*uvScale,p.z*uvScale):f2(p.x*uvScale,1-p.y*uvScale));}
    const uint32_t ids[6]={base,base+1,base+2,base,base+2,base+3};out.idx.insert(out.idx.end(),ids,ids+6);
    for(int i=0;i<2;++i){out.mat.push_back(mat);out.normal.push_back((axis<<1)|(sign>0));}
}
uint8_t lodMaterial(const World& w,int x,int y,int z) {
    if((unsigned)x>=(unsigned)(w.winChunksX*CHUNK)||(unsigned)y>=(unsigned)(w.winChunksY*CHUNK)||(unsigned)z>=(unsigned)(w.winChunksZ*CHUNK))return 0;
    int slot=w.windowChunkIndex(x>>3,y>>3,z>>3),level=w.chunkLODLevel(slot);
    if(level==2)return cleanMat(w.winMeta[slot].lod4[(((z&7)>>2)*2+((y&7)>>2))*2+((x&7)>>2)]);
    if(level==1)return cleanMat(w.winMeta[slot].lod2[(((z&7)>>1)*4+((y&7)>>1))*4+((x&7)>>1)]);
    uint8_t m=w.winLarge[w.windowCellIndex(x,y,z)];return m==MAT_SUBDIV?0:cleanMat(m);
}
void meshSmallGrid(const World& w,ChunkMesh& out,int bx,int by,int bz,int lx,int ly,int lz,const uint8_t* sub) {
    for(int axis=0;axis<3;++axis)for(int sign:{-1,1})for(int slice=0;slice<8;++slice) {
        uint8_t mask[64]{};
        for(int v=0;v<8;++v)for(int u=0;u<8;++u) {
            int x=axis==0?slice:u,y=axis==1?slice:v,z=axis==0?u:axis==1?v:slice;
            uint8_t m=sub[(z*8+y)*8+x];if(!m)continue;
            int nx=x+(axis==0?sign:0),ny=y+(axis==1?sign:0),nz=z+(axis==2?sign:0);
            uint8_t neighbor;
            if((unsigned)nx<8u&&(unsigned)ny<8u&&(unsigned)nz<8u)neighbor=sub[(nz*8+ny)*8+nx];
            else {
                int px=bx+(axis==0?sign:0),py=by+(axis==1?sign:0),pz=bz+(axis==2?sign:0);
                neighbor=largeAt(w,px,py,pz);
                if(neighbor==MAT_SUBDIV)neighbor=smallAt(w,bx*8+nx,by*8+ny,bz*8+nz);
            }
            if(visibleFace(m,neighbor))mask[v*8+u]=m;
        }
        for(int v=0;v<8;++v)for(int u=0;u<8;) {
            uint8_t m=mask[v*8+u];if(!m){++u;continue;}
            int width=1,height=1;while(u+width<8&&mask[v*8+u+width]==m)++width;
            bool extend=true;
            while(v+height<8&&extend){for(int k=0;k<width;++k)if(mask[(v+height)*8+u+k]!=m){extend=false;break;}if(extend)++height;}
            for(int y=0;y<height;++y)for(int x=0;x<width;++x)mask[(v+y)*8+u+x]=0;
            float plane=(axis==0?lx:axis==1?ly:lz)+(slice+(sign>0))*SMALL_SIZE;
            float ou=(axis==0?lz:lx)+u*SMALL_SIZE,ov=(axis==1?lz:ly)+v*SMALL_SIZE;
            emitRectangle(out,axis,sign,plane,ou,ov,width*SMALL_SIZE,height*SMALL_SIZE,m,8.f);u+=width;
        }
    }
}

}
// Append only the small-block geometry of one chunk (see mesh.h). This
// mirrors the MAT_SUBDIV branches of meshBuildChunkDetailed() exactly, so the
// RT3 backend ends up with the same subdiv triangles the CPU/DDA path has.
bool meshAppendSubdivChunk(const World& w, int wci, ChunkMesh& out) {
    const int cX = w.winChunksX, cY = w.winChunksY, cZ = w.winChunksZ;
    (void)cX; (void)cY; (void)cZ;
    int wx,wy,wz; w.windowChunkCoords(wci,wx,wy,wz);
    const int bx0 = wx * CHUNK, by0 = wy * CHUNK, bz0 = wz * CHUNK; // window-local
    bool any = false;
    for (int lz = 0; lz < CHUNK; ++lz)
    for (int ly = 0; ly < CHUNK; ++ly)
    for (int lx = 0; lx < CHUNK; ++lx) {
        const int x = bx0 + lx, y = by0 + ly, z = bz0 + lz; // window-local
        const uint8_t m = largeAt(w, x, y, z);
        if (m == MAT_SUBDIV) {
            const int ci = w.windowCellIndex(x,y,z);
            const int slot = w.winSubdiv[ci];
            if (slot < 0) {
                // pool-less (LOD) chunk: the GPU pass emits no faces around
                // a MAT_SUBDIV cell and there is no fine data to append, so
                // stand the cell in with a solid block of its coarse proxy
                // material - the same value the DDA's meta proxies render.
                // Without it every refined surface cell would be a pit.
                const uint8_t proxy = lodMaterial(w, x, y, z);
                if (!proxy) continue;
                uint8_t solid[SUB_CELLS];
                memset(solid, proxy, sizeof(solid));
                meshSmallGrid(w, out, x, y, z, lx, ly, lz, solid);
                any = true;
                continue;
            }
            const uint8_t* sub = &w.winPool[(size_t)slot * SUB_CELLS];
            meshSmallGrid(w, out, x, y, z, lx, ly, lz, sub);
            any = true;
        } else if (m != MAT_EMPTY) {
            // a large face that borders a subdivided cell is split into 8x8
            // patches so the interface with the small blocks is watertight
            for (int f = 0; f < 6; ++f) {
                const int axis = f >> 1;
                const int sign = (f & 1) ? 1 : -1;
                const int nx = x + DIR[f][0], ny = y + DIR[f][1], nz = z + DIR[f][2];
                const uint8_t nm = largeAt(w, nx, ny, nz);
                if (nm != MAT_SUBDIV) continue;
                for (int a = 0; a < SUB_SCALE; ++a)
                for (int b = 0; b < SUB_SCALE; ++b) {
                    int sx2, sy2, sz2;
                    if (axis == 0) { sx2 = sign > 0 ? 0 : 7; sy2 = a; sz2 = b; }
                    else if (axis == 1) { sx2 = a; sy2 = sign > 0 ? 0 : 7; sz2 = b; }
                    else { sx2 = a; sy2 = b; sz2 = sign > 0 ? 0 : 7; }
                    const uint8_t sm = smallAt(w, nx * SUB_SCALE + sx2,
                                               ny * SUB_SCALE + sy2,
                                               nz * SUB_SCALE + sz2);
                    if (!visibleFace(m, sm)) continue;
                    float wox = (axis == 0) ? (sign > 0 ? (float)(x + 1) : (float)x)
                                            : ((float)nx + a * SMALL_SIZE);
                    float woy = (axis == 1) ? (sign > 0 ? (float)(y + 1) : (float)y)
                                            : ((float)ny + b * SMALL_SIZE);
                    float woz = (axis == 2) ? (sign > 0 ? (float)(z + 1) : (float)z)
                                            : ((float)nz + b * SMALL_SIZE);
                    float3 c[4];
                    wox -= axis == 0 && sign > 0 ? SMALL_SIZE : 0.f;
                    woy -= axis == 1 && sign > 0 ? SMALL_SIZE : 0.f;
                    woz -= axis == 2 && sign > 0 ? SMALL_SIZE : 0.f;
                    faceCorners(wox, woy, woz, SMALL_SIZE, axis, sign, c);
                    float2 uvs[4];
                    for (int k = 0; k < 4; ++k)
                        uvs[k] = faceUVLocal(c[k].x, c[k].y, c[k].z,
                                             (float)x, (float)y, (float)z, 1.f, axis);
                    // chunk-local, like the large geometry
                    emitFace(out, wox - bx0, woy - by0, woz - bz0,
                             SMALL_SIZE, axis, sign, m, uvs);
                    any = true;
                }
            }
        }
    }
    return any;
}

void meshBuildChunk(const World& w,int slot,ChunkMesh& out) {
    out.clear();if(!w.winMeta[slot].nonempty)return;
    int wx,wy,wz;w.windowChunkCoords(slot,wx,wy,wz);
    int bx=wx*CHUNK,by=wy*CHUNK,bz=wz*CHUNK;
    const uint8_t* chunkCells=&w.winLarge[(size_t)slot*CHUNK_CELLS];
    int level=w.chunkLODLevel(slot),step=1<<level,n=CHUNK/step;
    auto materialAt=[&](int x,int y,int z)->uint8_t {
        if(level)return lodMaterial(w,x,y,z);
        const int lx=x-bx,ly=y-by,lz=z-bz;
        if((unsigned)lx<CHUNK&&(unsigned)ly<CHUNK&&(unsigned)lz<CHUNK)
            return cleanMat(chunkCells[(lz*CHUNK+ly)*CHUNK+lx]);
        return largeAt(w,x,y,z);
    };
    if(!level) {
        // Procedural terrain contains many completely filled underground
        // chunks. Once metadata proves a single material fills the chunk,
        // avoid the 6*512-cell greedy scan: only the six boundary faces can
        // be visible. MAT_SUBDIV is excluded because its fine contents and
        // watertight interfaces require the detailed path.
        const uint8_t uniform = w.winMeta[slot].uniform;
        bool hasSubdiv = false;
        if (uniform) {
            for (int i = 0; i < CHUNK_CELLS; ++i)
                if (chunkCells[i] == MAT_SUBDIV) { hasSubdiv = true; break; }
        }
        if (uniform && !hasSubdiv) {
            // A neighbouring fine cell needs the detailed 8x8 patch path; a
            // full quad here would cover that interface and change the
            // watertight large/small-block boundary semantics.
            bool subdivBoundary = false;
            for (int axis = 0; axis < 3 && !subdivBoundary; ++axis)
                for (int sign : {-1, 1}) {
                    for (int v = 0; v < CHUNK && !subdivBoundary; ++v)
                        for (int u = 0; u < CHUNK; ++u) {
                            int x = bx, y = by, z = bz;
                            if (axis == 0) { x += sign > 0 ? CHUNK : -1; y += v; z += u; }
                            else if (axis == 1) { x += u; y += sign > 0 ? CHUNK : -1; z += v; }
                            else { x += u; y += v; z += sign > 0 ? CHUNK : -1; }
                            if (materialAt(x, y, z) == MAT_SUBDIV) {
                                subdivBoundary = true; break;
                            }
                        }
                }
            if (!subdivBoundary) {
                for (int axis = 0; axis < 3; ++axis)
                    for (int sign : {-1, 1}) {
                        const int nx = bx + (axis == 0 ? (sign > 0 ? CHUNK : -1) : 0);
                        const int ny = by + (axis == 1 ? (sign > 0 ? CHUNK : -1) : 0);
                        const int nz = bz + (axis == 2 ? (sign > 0 ? CHUNK : -1) : 0);
                        if (visibleFace(uniform, materialAt(nx, ny, nz)))
                            emitRectangle(out, axis, sign, sign > 0 ? CHUNK : 0,
                                          0, 0, CHUNK, CHUNK, uniform);
                    }
                return;
            }
        }
        meshBuildChunkDetailed(w,slot,out);
    }
    for(int axis=0;axis<3;++axis)for(int sign:{-1,1})for(int slice=0;slice<n;++slice) {
        uint8_t mask[64]{};
        for(int v=0;v<n;++v)for(int u=0;u<n;++u) {
            int x=axis==0?slice:u,y=axis==1?slice:v,z=axis==0?u:axis==1?v:slice;
            x=x*step+bx;y=y*step+by;z=z*step+bz;
            uint8_t m=materialAt(x,y,z);
            int nx=x+(axis==0?sign*step:0),ny=y+(axis==1?sign*step:0),nz=z+(axis==2?sign*step:0);
            uint8_t neighbor=materialAt(nx,ny,nz);
            if(!level && (m==MAT_SUBDIV||neighbor==MAT_SUBDIV))continue;
            // Keep complete coarse faces at a resolution transition. They may
            // overlap a finer surface but cannot expose a crack in the shell.
            bool transition=false;
            if(level && ((nx>>3)!=(x>>3)||(ny>>3)!=(y>>3)||(nz>>3)!=(z>>3))) {
                if((unsigned)nx<(unsigned)(w.winChunksX*8)&&(unsigned)ny<(unsigned)(w.winChunksY*8)&&(unsigned)nz<(unsigned)(w.winChunksZ*8))
                    transition=w.chunkLODLevel(w.windowChunkIndex(nx>>3,ny>>3,nz>>3))!=level;
            }
            if(visibleFace(m,transition?0:neighbor))mask[v*n+u]=m;
        }
        for(int v=0;v<n;++v)for(int u=0;u<n;) {
            uint8_t m=mask[v*n+u];if(!m){++u;continue;}
            int width=1,height=1;while(u+width<n&&mask[v*n+u+width]==m)++width;
            bool extend=true;
            while(v+height<n&&extend){for(int k=0;k<width;++k)if(mask[(v+height)*n+u+k]!=m){extend=false;break;}if(extend)++height;}
            for(int y=0;y<height;++y)for(int x=0;x<width;++x)mask[(v+y)*n+u+x]=0;
            emitRectangle(out,axis,sign,(slice+(sign>0))*step,u*step,v*step,width*step,height*step,m);
            u+=width;
        }
    }
}

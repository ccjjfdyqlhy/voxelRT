// Reproducible offline workloads. Run from a scratch directory: no save writes.
#include "renderer.h"
#include "materials.h"
#include "water.h"
#include "rt3/rt3_backend.h"
#include "mesh.h"
#include "world.h"
#include "terrain.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
static void ppm(const char* path,const unsigned char* p,int w,int h) {
    FILE* f=fopen(path,"wb");if(!f){perror(path);return;}fprintf(f,"P6\n%d %d\n255\n",w,h);
    for(int i=0;i<w*h;++i) fwrite(p+i*4,1,3,f);
    fclose(f);
}
int main(int argc,char** argv) {
    int gpu=0,width=640,height=360,frames=61,spp=2,gi=1,cache=0,history=0,lod=0,reference=0,optix=0,motion=0,golden=0,rt3=0,farRadius=96,clouds=2,shadows=1,ao=0,bounces=6,clean=0,lowspec=0,window=48,skysteps=6;
    // its own declaration: one type-specifier applies to the whole list
    // above, so a float here would be truncated to an int.
    float bloom=-1.f; int cloudq=-1; // -1 = leave the cloud quality alone
    float moveStep=.01f; // camera travel per frame while --motion is on
    const char* workload="demo";const char* image=nullptr;float dayTime=210.f,fog=0.f;
    for(int i=1;i<argc;++i) {
        const char* key=argv[i];if(!strcmp(key,"--help")){puts("voxelbench --time SECONDS --gpu 0|1|2 --width N --height N --frames N --spp N --gi 0|1 --cloud-cache 0|1 --history 0|1 --lod 0|1 --reference 0|1 --optix 0|1 --rt3 0|1 --scene demo|sky|terrain|far|ocean|islands --motion 0|1 --golden 0|1 --clean 0|1 --lowspec 0|1 --bloom STRENGTH --image FILE.ppm --fog DENSITY --far-radius CHUNKS");return 0;}
        if(i+1==argc){fprintf(stderr,"missing value for %s\n",key);return 2;}
        const char* v=argv[++i];
        if(!strcmp(key,"--gpu"))gpu=atoi(v);else if(!strcmp(key,"--cloud"))clouds=atoi(v);else if(!strcmp(key,"--shadows"))shadows=atoi(v);else if(!strcmp(key,"--ao"))ao=atoi(v);else if(!strcmp(key,"--bounces"))bounces=atoi(v);else if(!strcmp(key,"--width"))width=atoi(v);
        else if(!strcmp(key,"--height"))height=atoi(v);else if(!strcmp(key,"--frames"))frames=atoi(v);
        else if(!strcmp(key,"--spp"))spp=atoi(v);else if(!strcmp(key,"--gi"))gi=atoi(v);
        else if(!strcmp(key,"--cloud-cache"))cache=atoi(v);else if(!strcmp(key,"--history"))history=atoi(v);
        else if(!strcmp(key,"--lod"))lod=atoi(v);else if(!strcmp(key,"--reference"))reference=atoi(v);
        else if(!strcmp(key,"--optix"))optix=atoi(v);else if(!strcmp(key,"--rt3"))rt3=atoi(v);else if(!strcmp(key,"--scene"))workload=v;
        else if(!strcmp(key,"--motion"))motion=atoi(v);else if(!strcmp(key,"--golden"))golden=atoi(v);
        else if(!strcmp(key,"--clean"))clean=atoi(v);else if(!strcmp(key,"--lowspec"))lowspec=atoi(v);else if(!strcmp(key,"--bloom"))bloom=(float)atof(v);else if(!strcmp(key,"--window"))window=atoi(v);else if(!strcmp(key,"--skysteps"))skysteps=atoi(v);else if(!strcmp(key,"--cloudq"))cloudq=atoi(v);else if(!strcmp(key,"--movestep"))moveStep=(float)atof(v);else if(!strcmp(key,"--image"))image=v;else if(!strcmp(key,"--far-radius"))farRadius=atoi(v);else if(!strcmp(key,"--time"))dayTime=(float)atof(v);else if(!strcmp(key,"--fog"))fog=(float)atof(v);else {fprintf(stderr,"unknown option %s\n",key);return 2;}
    }
    if(width<16||height<16||width>4096||height>2160||frames<1||frames>10000||spp<1||spp>64)return 2;
    materials_load();   // keep the benchmark on the game's table
    rt_set_backend(rt3?RT_BACKEND_RT3:(optix?RT_BACKEND_OPTIX:RT_BACKEND_DDA));rt_apply_gpu_config(gpu,.7f);
    if(!rt_init(width,height))return 1;
    rt_set_trace_dist(192);
    World w;w.init();w.setWindowChunks(!strcmp(workload,"far")?16:window);
    CamParams c{};c.pos=f3(64,9,88);float3 target=f3(52,1,40);
    c.width=width;c.height=height;c.aspect=float(width)/height;c.tanHalfFov=tanf(.61086524f);
    c.exposure=1.15f;c.contrast=1.2f;c.dayTime=dayTime;c.blend=1;c.frame=1;c.rngSeed=123;c.fogDensity=fog;
    c.spp=spp;c.bounces=bounces;c.gi=gi;c.shadows=shadows;c.ao=ao;c.cloudQuality=2;c.cloudCache=cache;c.reproject=history;c.reference=reference;
    if(lowspec){rt_apply_low_spec(c);rt_set_trace_dist(160);if(bloom>=0.f)c.bloom=bloom;if(cloudq>=0)c.cloudQuality=cloudq;}
    if(clean){c.deterministic=1;c.spp=1;c.blend=1;c.reproject=0;c.cloudCache=1;c.frame=1;if(c.denoiseRadius>1)c.denoiseRadius=1;c.atmo.skySteps=skysteps;c.cloudQuality=cloudq>=0?cloudq:2;rt_set_trace_dist(160);}
    if(!strcmp(workload,"demo")||!strcmp(workload,"sky")) {
        w.buildDemo();if(!strcmp(workload,"sky"))target=f3(64,70,87);
    } else if(!strcmp(workload,"ocean")) {
        // A pool of water with a sandy floor, seen from just above the
        // surface: the scene exercises the wave normals, the refraction and
        // the depth-dependent absorption.
        w.winCX=0;w.winCZ=0;w.winCY=0;
        for(int x=-60;x<60;++x)for(int z=-60;z<60;++z) {
            w.setLargeAbs(x,0,z,MAT_SAND);
            for(int y=1;y<=5;++y) w.setLargeAbs(x,y,z,MAT_WATER);
            for(int y=6;y<=14;++y) w.setLargeAbs(x,y,z,MAT_EMPTY);
        }
        // a few rocks breaking the surface
        for(int i=0;i<6;++i) {
            const int rx=-40+i*17, rz=-30+i*11;
            w.setLargeAbs(rx,1,rz,MAT_STONE);
            w.setLargeAbs(rx,2,rz,MAT_STONE);
        }
        w.windowDirty=true;
        c.pos=f3(6.f,6.6f,44.f);target=f3(-2.f,2.6f,-40.f);if(clouds>=0)c.cloudQuality=clouds;
        c.dayTime=250;
    } else {
        w.winCX=48;w.winCZ=48;int top;uint8_t material;bool water;
        int center=w.winChunksX*CHUNK/2;
        // The coastline of the procedural terrain can sit anywhere around the
        // origin, and the camera must not start at the bottom of the ocean.
        // Search absolute columns for dry land, then move the window there
        // (winCX/winCZ are the absolute window-origin chunks).
        int64_t bx=64,bz=90;bool found=false;
        // pass 0 prefers a summit (the heaviest, most scenic terrain),
        // pass 1 temperate grassland, pass 2 any dry land
        for(int pass=0;pass<3&&!found;++pass){
            for(int r=0;r<=2048&&!found;r+=32){
                for(int a=0;a<8&&!found;++a){
                    int64_t px=64+(r==0?0:(int64_t)(cosf(a*0.7853982f)*r));
                    int64_t pz=90+(r==0?0:(int64_t)(sinf(a*0.7853982f)*r));
                    terrainLODColumn(px,pz,top,material,water);
                    bool dry=!water&&top+1>=WATER_SEA_LEVEL;
                    bool want=pass==0?dry&&top>=55
                             :pass==1?dry&&material==MAT_GRASS
                                     :dry;
                    if(want){bx=px;bz=pz;found=true;}
                }
            }
        }
        w.winCX=bx/8-w.winChunksX/2;w.winCZ=bz/8-w.winChunksZ/2;
        terrainLODColumn(bx,bz,top,material,water);
        w.winCY=(int64_t)floorf((top+12)/8.f)-w.winChunksY/2;
        c.pos=f3((float)center,(float)(top+(!strcmp(workload,"far")?35:12)-w.originBlockY()),(float)center);
        target=c.pos+f3(160,!strcmp(workload,"far")?-12:-20,30);if(clouds>=0)c.cloudQuality=clouds;
        if(!strcmp(workload,"far")) {
            lod=1;int64_t tx=w.originBlockX()+center+400,tz=w.originBlockZ()+center+40;
            for(int z=0;z<16;++z)for(int y=0;y<32;++y)for(int x=0;x<16;++x)
                w.setLargeAbs(tx+x,top+y,tz+z,MAT_LIGHT);
        }
    }
    if(!strcmp(workload,"islands")) {
        // the sky layer: stand on a floating island and look across the
        // band field (low islands, then the floating mountain ranges)
        // pass 0: an island with a floating range rising to its east;
        // pass 1: any island; pass 2: on a summit
        auto peakTop = [](int64_t px, int64_t pz) {
            int64_t sp[6];int n=skyLODSpans(px,pz,sp);
            int64_t best=0;
            for(int i=0;i<n;++i)
                if(sp[i*2+1]>=1280&&sp[i*2+1]<=1568)
                    best=sp[i*2+1];
            return best;
        };
        auto isIslandCol = [](int64_t px, int64_t pz) {
            int64_t sp[6];int n=skyLODSpans(px,pz,sp);
            for(int i=0;i<n;++i)
                if(sp[i*2+1]<=1152&&sp[i*2+1]-sp[i*2]>10)return sp[i*2+1];
            return (int64_t)0;
        };
        int64_t bx=0,bz=0,top=0;bool found=false;
        for(int pass=0;pass<3&&!found;++pass)
        for(int64_t r=0;r<=2048&&!found;r+=16)
            for(int a=0;a<8&&!found;++a){
                int64_t px=64+(r?(int64_t)(cosf(a*0.7853982f)*r):0);
                int64_t pz=90+(r?(int64_t)(sinf(a*0.7853982f)*r):0);
                int64_t t=pass==2?peakTop(px,pz):isIslandCol(px,pz);
                if(!t)continue;
                if(pass==0) { // a floating range rising anywhere to the east
                    bool seen=false;
                    for(int64_t dx=96;dx<=384&&!seen;dx+=96)
                        if(peakTop(px+dx,pz)||peakTop(px+dx,pz+48))seen=true;
                    if(!seen)continue;
                }
                bx=px;bz=pz;top=t;found=true;
            }
        if(!found){fprintf(stderr,"no sky island found\n");return 1;}

        w.winCX=bx/8-w.winChunksX/2;w.winCZ=bz/8-w.winChunksZ/2;
        w.winCY=(int64_t)floorf((float)(top+20)/8.f)-w.winChunksY/2;
        c.pos=f3((float)((bx/8)*8+4-w.originBlockX()),(float)(top+5-w.originBlockY()),(float)((bz/8)*8+4-w.originBlockZ()));
        target=c.pos+f3(190,-8,50);c.cloudQuality=2;
        w.setViewPosition(c.pos);w.setLOD(lod!=0,12,farRadius);
    }
    c.fwd=norm3(target-c.pos);c.right=norm3(cross3(c.fwd,f3(0,1,0)));c.up=norm3(cross3(c.right,c.fwd));
    c.originX=(float)w.originX();c.originY=(float)w.originY();c.originZ=(float)w.originZ();
    setWaterParams(c,(double)c.dayTime,w.originX(),w.originZ());
    w.setViewPosition(c.pos);w.setLOD(lod!=0,12,farRadius);
    auto t=Clock::now();w.syncGPU();rt_wait();printf("initial_sync_ms=%.3f chunks=%zu\n",elapsed(t),w.cache().size());
    if(!strcmp(workload,"islands")) {
        // the profile spans ignore trees and carving: lift the camera out of
        // anything solid before looking around
        int ly=(int)floorf(c.pos.y);
        while(ly<1500 && w.largeAtLocal((int)c.pos.x,ly,(int)c.pos.z)!=MAT_EMPTY) ++ly;
        c.pos.y=(float)ly+4.f;
        target=c.pos+f3(300,55,50); // up at the floating ranges
        w.setViewPosition(c.pos);w.syncGPU();rt_wait();
    }
    if(lod){t=Clock::now();w.waitFarLOD();
        size_t farBytes=0;for(int i=0;i<w.farLOD().bandCount;++i)farBytes+=w.farLOD().bands[i].cells.size();
        printf("far_build_wait_ms=%.3f grid=%d bands=%d memory_bytes=%zu\n",elapsed(t),w.farLOD().size,w.farLOD().bandCount,farBytes);}
    for(int i=0;i<50;++i){++c.frame;rt_render(c);}std::vector<double> times;
    for(int i=0;i<frames;++i){++c.frame;if(history||motion){c.pos.x+=moveStep;c.resetHistory=0;}t=Clock::now();rt_render(c);times.push_back(elapsed(t));}
    std::sort(times.begin(),times.end());double sum=0;for(auto ms:times)sum+=ms;
    printf("scene=%s backend=%s gpu=%d resolution=%dx%d spp=%d gi=%d shadows=%d ao=%d bounces=%d clouds=%d cache=%d history=%d lod=%d reference=%d fog=%.5f median_ms=%.4f mean_ms=%.4f p95_ms=%.4f\n",workload,rt_backend()==RT_BACKEND_OPTIX?"optix":(rt_backend()==RT_BACKEND_RT3?"rt3":"dda"),rt_gpu_mode(),width,height,spp,gi,shadows,ao,bounces,clouds,cache,history,lod,reference,fog,times[times.size()/2],sum/times.size(),times[(times.size()-1)*95/100]);
    if(rt_backend()==RT_BACKEND_RT3) {
        const Rt3Stats& st=rt3_stats();
        printf("rt3_cells=%d rt3_clusters=%d rt3_tris=%d rt3_verts=%d rt3_rebuilt=%d "
               "rt3_mesh_ms=%.3f rt3_gas_ms=%.3f rt3_ias_ms=%.3f rt3_tlas_ms=%.3f rt3_total_ms=%.3f\n",
               st.cells,st.clusters,st.triangles,st.vertices,st.rebuiltCells,
               st.meshMs,st.gasMs,st.iasMs,st.tlasMs,st.totalMs);
    }
    if(image)ppm(image,rt_pixels(),width,height);
    if(golden&&image) {
        c.spp=64;c.reproject=0;c.cloudCache=0;c.resetHistory=1;c.blend=1;rt_render(c);
        std::string path=std::string(image)+".golden.ppm";ppm(path.c_str(),rt_pixels(),width,height);
    }
    t=Clock::now();w.winCX+=1;w.windowDirty=true;w.syncGPU();rt_wait();
    printf("one_chunk_slide_ms=%.3f uploaded_chunks=%zu\n",elapsed(t),w.lastUploadedChunks());
    rt_shutdown();return 0;
}

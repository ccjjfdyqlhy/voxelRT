// Deterministic GPU regressions and bounded performance tests. No X11/saves.
#include "renderer.h"
#include "world.h"
#include "materials.h"
#include "terrain.h"
#include "mesh.h"
#include "savegame.h"
#include "platform.h"   // platMakeTempDir, platSetEnv
#include <filesystem>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

static void require(bool condition,const char* text){if(!condition)throw std::runtime_error(text);}
static CamParams camera(int w=160,int h=90) {
    CamParams c{};c.pos=f3(32,17,50);c.fwd=norm3(f3(32,14,27)-c.pos);
    c.right=norm3(cross3(c.fwd,f3(0,1,0)));c.up=norm3(cross3(c.right,c.fwd));
    c.width=w;c.height=h;c.aspect=float(w)/h;c.tanHalfFov=tanf(.61086524f);
    c.dayTime=210;c.exposure=1.15f;c.blend=1;c.frame=17;c.rngSeed=123;
    c.spp=2;c.bounces=3;c.cloudQuality=0;c.gi=1;return c;
}
static void emptyWorld(World& w,int n=8) {
    w.init();w.setWindowChunks(n);
    for(int z=0;z<n;++z)for(int y=0;y<n;++y)for(int x=0;x<n;++x)
        w.insertChunk(x,y,z,std::make_unique<Chunk>());
}
static void scene(World& w) {
    for(int z=16;z<48;++z)for(int x=16;x<48;++x)w.setLargeAbs(x,10,z,MAT_GRASS);
    for(int y=11;y<25;++y)for(int x=30;x<33;++x)w.setLargeAbs(x,y,26,MAT_STONE);
    for(int y=11;y<17;++y)w.setLargeAbs(24,y,30,MAT_GLASS);
    for(int z=0;z<4;++z)for(int y=0;y<4;++y)for(int x=0;x<4;++x)
        w.setSmallAbs(34*8+x,11*8+y,32*8+z,MAT_QUARTZ);
    // A single distant plant must not expand into a solid LOD cube; fine
    // occupancy must still be conservative enough to hit it up close.
    w.setSmallAbs(20*8,12*8,34*8,MAT_PLANT);
    for(int i=0;i<32;++i)w.addSphereAbs(18+i%8*4,12+i/8*2,38,.35f,(i%3)?MAT_GOLD:MAT_LIGHT);
}
static void compareRays(World& w) {
    std::mt19937 random(4283);std::uniform_real_distribution<float> p(-8,72),d(-1,1);
    std::vector<TestRay> rays(12000);
    for(size_t i=0;i<rays.size();++i) {
        rays[i]={f3(p(random),p(random),p(random)),f3(d(random),d(random),d(random))};
        if(i%7==0)rays[i].direction=f3(1,0,0);
        if(i%11==0)rays[i].direction=f3(0,-1,0);
        if(i%17==0)rays[i].direction=f3(-.001f,1,.0001f);
    }
    std::vector<TestHit> reference(rays.size()),accelerated(rays.size());
    require(rt_debug_trace(rays.data(),reference.data(),(int)rays.size(),true),"reference ray launch");
    require(rt_debug_trace(rays.data(),accelerated.data(),(int)rays.size()),"accelerated ray launch");
    int differences=0;
    for(size_t i=0;i<rays.size();++i)if(reference[i].material!=accelerated[i].material ||
        (reference[i].material && fabsf(reference[i].t-accelerated[i].t)>2e-3f)) {
        if(++differences<5)fprintf(stderr,"ray %zu: reference %d %.6f accelerated %d %.6f\n",i,reference[i].material,reference[i].t,accelerated[i].material,accelerated[i].t);
    }
    require(!differences,"conservative traversal differs from brute force");
    for(int z=0;z<w.winChunksZ*8;++z)for(int y=0;y<w.winChunksY*8;++y)for(int x=0;x<w.winChunksX*8;++x)
        require(w.winLarge[w.windowCellIndex(x,y,z)]==w.largeAtLocal(x,y,z),"ring CPU packing mismatch");
}
static void renderComparison(CamParams c) {
    c.reference=1;rt_render(c);std::vector<unsigned char> ref(rt_pixels(),rt_pixels()+c.width*c.height*4);
    c.reference=0;rt_render(c);int maxError=0;double error=0;
    for(size_t i=0;i<ref.size();++i){int e=abs((int)ref[i]-(int)rt_pixels()[i]);maxError=std::max(maxError,e);error+=e;}
    printf("image reference comparison: mean_abs=%.6f max=%d\n",error/ref.size(),maxError);
    require(error/ref.size()<.35,"accelerated image regression");
}
static double imageDifference(CamParams a,CamParams b) {
    a.reference=0;b.reference=0;a.reproject=b.reproject=0;
    a.denoise=b.denoise=0;a.blend=b.blend=1;
    a.resetHistory=b.resetHistory=1;
    rt_render(a);std::vector<unsigned char> first(rt_pixels(),rt_pixels()+a.width*a.height*4);
    rt_render(b);double sum=0;
    for(size_t i=0;i<first.size();++i)sum+=abs((int)first[i]-(int)rt_pixels()[i]);
    return sum/first.size();
}
static void atmosphereRegression() {
    auto clear=camera();
    clear.pos=f3(32,60,50);clear.fwd=f3(0,1,0);clear.right=f3(1,0,0);clear.up=f3(0,0,-1);
    clear.tanHalfFov=.45f;clear.gi=0;clear.cloudQuality=0;clear.fogDensity=0;
    auto cloudy=clear;cloudy.cloudQuality=2;
    const double cloudDelta=imageDifference(clear,cloudy);
    printf("atmosphere cloud image delta mean_abs=%.4f\n",cloudDelta);
    require(cloudDelta>0.5,"volumetric clouds must visibly affect sky pixels");
    auto horizon=clear;horizon.fwd=norm3(f3(1.f,0.16f,0.f));
    horizon.right=norm3(cross3(horizon.fwd,f3(0,1,0)));
    horizon.up=norm3(cross3(horizon.right,horizon.fwd));
    auto horizonCloudy=horizon;horizonCloudy.cloudQuality=2;
    const double horizonCloudDelta=imageDifference(horizon,horizonCloudy);
    printf("horizon cloud image delta mean_abs=%.4f\n",horizonCloudDelta);
    require(horizonCloudDelta>0.5,"volumetric clouds must remain visible on shallow sky rays");
    // A weather transition must invalidate the cached cloud map, not leave the
    // previous weather visible. Compare two cached weather states directly.
    auto cached=clear;cached.cloudQuality=2;cached.cloudCache=1;cached.cloudTowers=0;
    cached.resetHistory=1;rt_render(cached);
    std::vector<unsigned char> firstWeather(rt_pixels(),rt_pixels()+cached.width*cached.height*4);
    cached.cloudTowers=1;cached.resetHistory=1;rt_render(cached);
    double cacheWeatherDelta=0;
    for(size_t i=0;i<firstWeather.size();++i)
        cacheWeatherDelta+=abs((int)firstWeather[i]-(int)rt_pixels()[i]);
    cacheWeatherDelta/=firstWeather.size();
    printf("cloud cache weather delta mean_abs=%.4f\n",cacheWeatherDelta);
    require(cacheWeatherDelta>0.5,"cloud cache must refresh when cloud tower weather changes");
    auto foggy=clear;foggy.fogDensity=.01f;
    const double fogDelta=imageDifference(clear,foggy);
    printf("atmosphere fog image delta mean_abs=%.4f\n",fogDelta);
    require(fogDelta>0.5,"aerial fog must visibly affect primary-ray pixels");
    // The in-scattered sun term must respond to the sun direction/intensity,
    // not merely tint every fogged ray with a fixed horizon colour. Looking
    // through the same fog toward the sky at day and night makes this a
    // deterministic regression for the volumetric-light contribution.
    auto fogDay=foggy; fogDay.dayTime=210.f;
    auto fogNight=foggy; fogNight.dayTime=510.f;
    const double fogLightDelta=imageDifference(fogDay,fogNight);
    printf("volumetric light day-night image delta mean_abs=%.4f\n",fogLightDelta);
    require(fogLightDelta>0.5,"volumetric fog light must respond to daylight");
}
static double benchmark(CamParams c,int frames) {
    for(int i=0;i<12;++i){++c.frame;rt_render(c);}std::vector<double> t;
    for(int i=0;i<frames;++i){++c.frame;auto start=std::chrono::steady_clock::now();rt_render(c);t.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());}
    std::sort(t.begin(),t.end());return t[t.size()/2];
}
static void savedFarRegression() {
    auto previous=std::filesystem::current_path();
    const std::string temporary=platMakeTempDir("voxelregress-save");
    require(!temporary.empty(),"save fixture directory");
    struct Cleanup {std::filesystem::path previous,temp;~Cleanup(){std::filesystem::current_path(previous);std::error_code ec;std::filesystem::remove_all(temp,ec);}} cleanup{previous,temporary};
    std::filesystem::current_path(temporary);require(save_scene_create("roundtrip"),"save fixture scene");save_set_scene("roundtrip");
    {
        World saved;emptyWorld(saved);saved.setLargeAbs(400,40,16,MAT_LIGHT);save_flush(saved,WorldState{});
        World loaded;emptyWorld(loaded);loaded.setViewPosition(f3(32,44,20));loaded.setLOD(true,2,64);loaded.syncGPU();loaded.waitFarLOD();
        require(loaded.findChunk(50,5,2)==nullptr,"distant saved chunks must not inflate the fine cache");
        auto c=camera();c.pos=f3(32,44,20);c.fwd=f3(1,0,0);c.right=f3(0,0,1);c.up=f3(0,1,0);c.tanHalfFov=.05f;c.denoise=0;c.gi=0;rt_render(c);
        require(rt_pixels()[(45*160+80)*4]>230,"far LOD must preserve saved edits without loading full distant chunks");
    }
    save_set_scene("");
}

// The loading screen prefetches the region BEYOND the render distance: the
// far grid (the coarse proxies) and the real chunks just outside the
// window, so that walking out of the render distance does not have to build
// the terrain on the spot. The prefetched chunks are a cache warm-up: they
// must not make the save grow.
static void farPrefetchRegression() {
    World w;w.init();w.setWindowChunks(8);w.setTerrainEnabled(true);
    w.setViewPosition(f3(32,44,20));
    w.setLOD(true,2,64);w.syncGPU();w.waitFarLOD();
    require(w.farLOD().size>=128,"far LOD generation");
    const size_t touched=w.touchedSets.size();
    w.prefetchBeyondWindow(2,5000.0);
    // The shell below the window is solid terrain and must be warmed into
    // the cache. The shell above it is empty air and must be skipped.
    int solid=0,solidFound=0,airFound=0;
    for(int dz=-1;dz<=1;++dz)for(int dx=-1;dx<=1;++dx){
        const int64_t cx=w.winCX+w.winChunksX+dx;
        const int64_t cz=w.winCZ+w.winChunksZ/2+dz;
        ++solid;
        if(w.findChunk(cx,w.winCY-1,cz))++solidFound; // y=-1 -> underground
        if(w.findChunk(cx,w.winCY+w.winChunksY,cz))++airFound; // y=8 -> air
    }
    require(solidFound==solid,"non-empty chunks beyond the render window must be prefetched");
    require(airFound==0,"empty air chunks must be skipped by the prefetcher");
    require(w.touchedSets.size()==touched,"the prefetch must not mark the chunks as explored");
    require(w.prefetchProgress()>0.99f,"the prefetch progress must reach the end");
}
// While the camera moves fast, only frustum-visible chunks are rebuilt and
// the rest are parked; dropping below the speed threshold releases them and
// the stream drains them at the catch-up budget.
static void highSpeedCullingRegression() {
    World w;w.init();w.setWindowChunks(8);w.setTerrainEnabled(false);
    w.setViewPosition(f3(32,32,32));
    w.setViewFrustum(f3(1,0,0),tanf(.61086524f*.5f),16.f/9.f);
    w.setViewVelocity(f3(0,0,0));
    w.syncGPU();
    // Give the coming entering slabs real content, otherwise the empty-chunk
    // filter would (correctly) resolve them without involving the stream.
    for(int z=0;z<8;++z)for(int y=0;y<8;++y){
        auto c=std::make_unique<Chunk>();c->cells[0]=MAT_STONE;
        w.insertChunk(8,y,z,std::move(c));
    }
    // Slide by one chunk so a whole entering slab is queued.
    w.winCX+=1;w.windowDirty=true;
    w.setViewVelocity(f3(40,0,0));
    w.syncGPU(true);
    require(w.highSpeedStreaming(),"high speed policy must engage");
    require(w.deferredChunkLoads()>0,"non-visible entering chunks must be deferred");
    // Speed drops: the deferred chunks are released and finish streaming.
    w.setViewVelocity(f3(0,0,0));
    require(!w.highSpeedStreaming(),"high speed policy must disengage");
    for(int i=0;i<200&&w.deferredChunkLoads()>0;++i)w.syncGPU(true);
    require(w.deferredChunkLoads()==0,"deferred chunks must load once the speed drops");
    w.syncGPU();
    for(int i=0;i<(int)w.winMeta.size();++i)
        require(w.windowSlotLoaded(i),"every window slot must be loaded after settling");
    // The same policy has to work on a vertical slide while looking straight
    // down (the degenerate-up frustum basis used during a free fall).
    for(int z=0;z<8;++z)for(int x=1;x<=8;++x)
        for(int y=-2;y<=-1;++y){
            auto c=std::make_unique<Chunk>();c->cells[0]=MAT_STONE;
            w.insertChunk(x,y,z,std::move(c));
        }
    w.winCY-=2;w.windowDirty=true;
    w.setViewPosition(f3(32,40,32));
    w.setViewFrustum(f3(0,-1,0),tanf(.61086524f*.5f),16.f/9.f);
    w.setViewVelocity(f3(0,-40,0));
    w.syncGPU(true);
    require(w.deferredChunkLoads()>0,"looking down during a fast fall must still defer unseen chunks");
    w.setViewVelocity(f3(0,0,0));
    for(int i=0;i<200&&w.deferredChunkLoads()>0;++i)w.syncGPU(true);
    require(w.deferredChunkLoads()==0,"vertical deferred chunks must load after the fall stops");
    w.syncGPU(false); // forceAll path drains everything immediately
    for(int i=0;i<(int)w.winMeta.size();++i)
        require(w.windowSlotLoaded(i),"forceAll sync must finish every slot");
}
// A fast vertical slide through guaranteed-empty air must not generate,
// cache, stream or defer a single chunk. This is the free-fall fast path.
static void emptyFastFallRegression() {
    World w;w.init();w.setWindowChunks(8);w.setTerrainEnabled(true);
    w.winCX=0;w.winCY=5;w.winCZ=0; // c0y=40: above the flat spawn terrain
    w.setViewPosition(f3(32,32,32));
    w.setViewFrustum(f3(0,-1,0),tanf(.61086524f*.5f),16.f/9.f);
    w.setViewVelocity(f3(0,-40,0));
    w.syncGPU();
    const size_t cached=w.cache().size();
    w.setViewVelocity(f3(0,-40,0)); // full rebuild resets the mode
    w.winCY=4;w.windowDirty=true;
    w.syncGPU(true);
    require(w.highSpeedStreaming(),"fast fall must engage the high-speed policy");
    require(w.streamChunkLoads()==0&&w.deferredChunkLoads()==0,
            "empty air chunks must not enter the stream or deferred queues");
    require(w.cache().size()==cached,
            "empty air chunks must not be generated or cached during a fast fall");
    w.syncGPU(false);
    for(int i=0;i<(int)w.winMeta.size();++i)
        require(w.windowSlotLoaded(i),"empty window slots still count as resolved");
}
// Loading a scene save must warm real saved chunks outside the initial
// render window, skip all-empty snapshots, and still restore a deliberately
// emptied snapshot when it is approached later.
static void savedScenePreloadRegression() {
    auto previous=std::filesystem::current_path();
    const std::string temporary=platMakeTempDir("voxelregress-preload");
    require(!temporary.empty(),"save preload fixture directory");
    struct Cleanup {std::filesystem::path previous,temp;~Cleanup(){std::filesystem::current_path(previous);std::error_code ec;std::filesystem::remove_all(temp,ec);}} cleanup{previous,temporary};
    std::filesystem::current_path(temporary);
    require(save_scene_create("preload"),"save preload scene");
    save_set_scene("preload");
    {
        World saved;emptyWorld(saved);
        saved.setLargeAbs(160,0,0,MAT_STONE); // chunk (20,0,0), set (2,0,0)
        saved.setLargeAbs(800,0,0,MAT_STONE); // chunk (100,0,0), set (12,0,0)
        // A deliberately all-empty chunk in its own set: the preloader skips
        // it, but the lazy set load must still restore it.
        auto emptyChunk=std::make_unique<Chunk>();
        emptyChunk->dirty=true; // deliberate clearing, must persist
        saved.insertChunk(24,0,0,std::move(emptyChunk));
        saved.touchedSets.insert(I64Key{3,0,0});
        save_flush(saved,WorldState{});
    }
    World loaded;loaded.init();loaded.setWindowChunks(8);loaded.setTerrainEnabled(true);
    loaded.setViewPosition(f3(32,32,32));
    loaded.winCX=0;loaded.winCY=0;loaded.winCZ=0;
    const size_t n=save_preload_scene_chunks(loaded);
    require(n>=2,"saved non-empty chunks must be preloaded beyond the render window");
    require(loaded.findChunk(20,0,0)!=nullptr,"near saved chunk must be preloaded");
    require(loaded.findChunk(100,0,0)!=nullptr,"far saved chunk must be preloaded");
    require(loaded.findChunk(24,0,0)==nullptr,"empty saved snapshots must be skipped by preload");
    Chunk* restored=loaded.ensureChunk(24,0,0);
    require(restored!=nullptr&&restored->isEmpty(),
            "lazy set load must restore a skipped empty saved snapshot");
    save_set_scene("");
}
// The LOD tier ladder is shared between the host (World::chunkLODLevel,
// the mesh backends) and the device DDA (render_device.cuh). The far tier
// used to hang off a window-size constant on the device: the middle tier
// was dead code in the default setup and the two backends disagreed about
// the same chunk. The ladder must stay at three tiers - a fourth (the
// whole-chunk proxy) would swallow the player's edits in the outer window,
// which the RT3 regression checks.
static void lodTierRegression() {
    World w;w.init();w.setWindowChunks(40);w.setTerrainEnabled(false);
    w.setViewPosition(f3(4,44,20));   // snapped into the chunk (0,5,2)
    w.setLOD(true,12,64);w.syncGPU();
    const int vx=0,vz=2;
    auto tier=[&](int d){return w.chunkLODLevel(w.windowChunkIndex(vx+d,5,vz));};
    require(tier(0)==0,"the fine tier must cover the chunks next to the view");
    require(tier(12)==0,"the fine tier ends at lod_start_chunks");
    require(tier(13)==1,"the 2-block tier starts after lod_start_chunks");
    require(tier(24)==1,"the 2-block tier ends at twice lod_start_chunks");
    require(tier(25)==2,"the 4-block tier starts after twice lod_start_chunks");
}
// The loading screen starts the far prefetch with the RESTORED camera (the
// far grid is centred on it), and the recentring that follows must not move
// the grid: a grid that moved would be built a second time, which is
// exactly the work the early prefetch was meant to save.
static void farPrefetchCentringRegression() {
    World w;w.init();w.setWindowChunks(16);w.setTerrainEnabled(true);
    w.winCX=100;w.winCY=0;w.winCZ=0;       // the saved window origin
    w.setViewPosition(f3(1000,20,900));     // the saved local camera
    w.setLOD(true,12,96);
    auto centre=[&]()->int64_t{
        const FarBand& b=w.farLOD().bands[0];
        return b.ox+(int64_t)(b.size*b.cellBlocks/CHUNK)/2;
    };
    auto pump=[&](){
        for(int i=0;i<2000&&!w.farLODReady();++i){
            w.tickFarLOD();
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    };
    w.beginFarLOD();pump();
    require(w.farLOD().size>0,"the far grid must be built");
    const int64_t before=centre();
    // the recentring: the window slides and the camera moves with it, so the
    // far grid has to stay exactly where it is
    w.winCX+=2;
    w.setViewPosition(f3(1000-2*CHUNK,20,900));
    w.beginFarLOD();pump();
    require(centre()==before,"the recentring must not move the far grid");
}
// The sky layer's empty chunks must be skipped without generating them, and
// a streamed full rebuild must queue work instead of freezing in one
// synchronous pass.
static void skyEmptyFastPathRegression() {
    int skipped = 0, checked = 0;
    for (int64_t cx = -3; cx <= 3; ++cx)
        for (int64_t cz = -3; cz <= 3; ++cz)
            for (int64_t cy = 126; cy < 150; ++cy) {
                bool ge = terrainChunkGuaranteedEmpty(cx, cy, cz);
                if (ge) {
                    Chunk ch;
                    terrainGenerateChunk(cx, cy, cz, ch);
                    require(ch.isEmpty(), "sky guaranteed-empty skip must not drop terrain");
                    ++skipped;
                }
                ++checked;
            }
    require(skipped > 0 && checked > 0, "sky fast path must cover some chunks");
}

static void streamedFullRebuildRegression() {
    World w;
    w.init(); w.setWindowChunks(8); w.setTerrainEnabled(true);
    w.setViewPosition(f3(32, 20, 32));
    w.syncGPU(); rt_wait();
    w.winCX = 200 - 4; w.winCY = -4; w.winCZ = 200 - 4;
    w.setViewPosition(f3(32, 20, 32));
    w.windowDirty = true;
    w.syncGPU(true); rt_wait();
    require(w.streamChunkLoads() > 0 || w.deferredChunkLoads() > 0,
            "a full rebuild in stream mode must queue work, not rebuild synchronously");
    for (int i = 0; i < 5000 && (w.streamChunkLoads() > 0 || w.deferredChunkLoads() > 0); ++i)
        w.syncGPU(true);
    require(w.streamChunkLoads() == 0 && w.deferredChunkLoads() == 0,
            "streamed full rebuild must settle");
    for (int i = 0; i < (int)w.winMeta.size(); ++i)
        require(w.windowSlotLoaded(i), "every slot must load after the streamed full rebuild");
}

// Cloud blocks (MAT_CLOUD / MK_CLOUD) are pass-through volumetric cells:
// one block renders a visible cloud volume, a solid wall in front hides it,
// and the material has no collision (not solid).
static void cloudBlockRegression() {
    require(matIsCloud(MAT_CLOUD), "Cloud material must have the cloud kind");
    require(!matIsSolid(MAT_CLOUD), "Cloud blocks must not collide");
    World w; w.init(); w.setWindowChunks(8); w.setTerrainEnabled(false);
    w.winCX = 0; w.winCY = 0; w.winCZ = 0;
    w.setViewPosition(f3(16, 24, 16));
    w.windowDirty = true;
    w.syncGPU(); rt_wait();
    require(w.windowCloudChunks() == 0, "empty world has no cloud chunks");
    CamParams c{};
    c.width = 160; c.height = 90; c.aspect = 160.f / 90.f; c.tanHalfFov = .30f;
    c.pos = f3(16.f, 24.f, 16.f);
    float3 target = f3(32.5f, 24.5f, 32.5f);
    c.fwd = norm3(target - c.pos); c.right = norm3(cross3(c.fwd, f3(0,1,0)));
    c.up = norm3(cross3(c.right, c.fwd));
    c.exposure = .7f; c.contrast = 1.2f; c.dayTime = 210.f; c.blend = 1.f; c.frame = 1; c.rngSeed = 123;
    c.spp = 1; c.bounces = 2; c.gi = 0; c.shadows = 0; c.denoise = 0; c.reproject = 0;
    c.deterministic = 1; c.cloudQuality = 2;
    c.originX = (float)w.originX(); c.originY = (float)w.originY(); c.originZ = (float)w.originZ();
    c.atmo.cloudShadowAmount = 0.f; c.atmo.vlFogEnabled = 0.f;
    c.resetHistory = 1; rt_render(c); rt_wait();
    std::vector<unsigned char> off(rt_pixels(), rt_pixels() + 160 * 90 * 4);
    // place one cloud block directly on the view ray
    w.setLargeAbs(32, 24, 32, MAT_CLOUD);
    w.syncGPU(); rt_wait();
    require(w.windowCloudChunks() > 0, "placing a cloud voxel must activate the cloud layer");
    c.resetHistory = 1; rt_render(c); rt_wait();
    int cloudChanged = 0;
    for (size_t i = 0; i < off.size(); i += 4) {
        int d = abs((int)off[i] - (int)rt_pixels()[i]) +
                abs((int)off[i+1] - (int)rt_pixels()[i+1]) +
                abs((int)off[i+2] - (int)rt_pixels()[i+2]);
        if (d > 3) ++cloudChanged;
    }
    printf("cloud block render delta pixels=%d\n", cloudChanged);
    require(cloudChanged > 5, "a cloud block must render as a visible cloud volume");
    // Now a solid emissive wall in front of the cloud: the cloud must not
    // composite in front of the wall (no cloud pixels may change).
    w.setLargeAbs(32, 24, 32, MAT_EMPTY);
    w.setLargeAbs(24, 24, 24, MAT_LIGHT);
    w.syncGPU(); rt_wait();
    c.resetHistory = 1; rt_render(c); rt_wait();
    std::vector<unsigned char> wallOff(rt_pixels(), rt_pixels() + 160 * 90 * 4);
    w.setLargeAbs(32, 24, 32, MAT_CLOUD);
    w.syncGPU(); rt_wait();
    c.resetHistory = 1; rt_render(c); rt_wait();
    int wallChanged = 0;
    for (size_t i = 0; i < wallOff.size(); ++i)
        if (wallOff[i] != rt_pixels()[i]) ++wallChanged;
    printf("cloud behind wall changed_bytes=%d\n", wallChanged);
    require(wallChanged == 0, "cloud voxels behind the first solid hit must not draw in front");
}

// Revelation clouds must not be composited over geometry that occludes
// them: the cloud slabs are clipped to the first hit distance. An emissive
// roof at y=50 with the cloud deck at 140+ must render identically with
// clouds off and on once cloud shadows/fog are disabled (the emissive hit
// stops the path before any lighting term, so only the cloud segment order
// can differ).
static void cloudDepthRegression() {
    World w;w.init();w.setWindowChunks(8);w.setTerrainEnabled(false);
    w.winCX=-16;w.winCY=0;w.winCZ=46; // covers abs x[-128..-64] z[368..432]
    for(int x=-120;x<-72;++x)for(int z=372;z<420;++z)w.setLargeAbs(x,50,z,MAT_LIGHT);
    w.windowDirty=true;w.syncGPU();rt_wait();
    CamParams c{};
    c.width=160;c.height=90;c.aspect=160.f/90.f;c.tanHalfFov=.25f;
    c.pos=f3(-96.f-w.originX(),8.f-w.originY(),396.f-w.originZ());
    float3 target=f3(-100.f-w.originX(),50.f-w.originY(),400.f-w.originZ());
    c.fwd=norm3(target-c.pos);c.right=norm3(cross3(c.fwd,f3(0,1,0)));
    c.up=norm3(cross3(c.right,c.fwd));
    c.exposure=.05f;c.contrast=1.2f;c.dayTime=210.f;c.blend=1;c.frame=1;c.rngSeed=123;
    c.spp=1;c.bounces=2;c.gi=0;c.shadows=0;c.denoise=0;c.reproject=0;c.deterministic=1;
    c.originX=(float)w.originX();c.originY=(float)w.originY();c.originZ=(float)w.originZ();
    c.atmo.cloudShadowAmount=0.f;c.atmo.vlFogEnabled=0;
    c.cloudQuality=0;c.resetHistory=1;rt_render(c);rt_wait();
    std::vector<unsigned char> off(rt_pixels(),rt_pixels()+160*90*4);
    c.cloudQuality=2;c.resetHistory=1;rt_render(c);rt_wait();
    int changed=0,maxDiff=0;
    for(size_t i=0;i<off.size();++i){
        int d=abs((int)off[i]-(int)rt_pixels()[i]);
        if(d>0)++changed;
        if(d>maxDiff)maxDiff=d;
    }
    printf("cloud depth probe: changed_bytes=%d max_diff=%d\n",changed,maxDiff);
    require(changed==0,"clouds behind the first voxel hit must not composite in front");
}

int main(int argc,char** argv) {
    // the image comparisons require a stateless integrator: the online
    // stable-light probe cache makes renders depend on their history
    platSetEnv("VOXELRT_NO_PROBES", "1");
    int gpu=0;bool optix=false;
    for(int i=1;i<argc;++i){if(!strcmp(argv[i],"--dual"))gpu=2;if(!strcmp(argv[i],"--optix"))optix=true;}
    if(rt_gpu_count()<1 || (gpu==2&&rt_gpu_count()<2)){puts("SKIP: required CUDA devices unavailable");return 77;}
    try {
        rt_set_backend(optix?RT_BACKEND_OPTIX:RT_BACKEND_DDA);rt_apply_gpu_config(gpu,.7f);
        require(rt_init(160,90),"renderer init");if(optix&&rt_backend()!=RT_BACKEND_OPTIX){rt_shutdown();puts("SKIP: OptiX unavailable");return 77;}
        if(gpu==2 && !optix){
            uint64_t before=rt_world_epoch();
            require(rt_apply_gpu_config(2,.5f)==2 && rt_world_epoch()==before,
                    "moving the split must preserve world storage");
            require(rt_apply_gpu_config(2,.7f)==2 && rt_world_epoch()==before,
                    "restoring the split must preserve world storage");
        }
        rt_set_trace_dist(128);World w;emptyWorld(w);scene(w);w.syncGPU();
        require(w.lastUploadedChunks()==512 || optix,"initial upload size");
        auto checkOptixCounts=[&](unsigned expectedSlots) {
            unsigned initialized=0, nonEmpty=0, instances=0; unsigned long long triangles=0;
            require(rt_optix_debug_counts(&initialized,&nonEmpty,&triangles,&instances),"OptiX debug counts");
            require(initialized==expectedSlots,"every window slot has an OptiX mesh state");
            if(instances!=nonEmpty+(w.winSpheres.empty()?0u:1u))fprintf(stderr,"OptiX counts initialized=%u chunks=%u instances=%u spheres=%zu\n",initialized,nonEmpty,instances,w.winSpheres.size());
            require(instances==nonEmpty+(w.winSpheres.empty()?0u:1u),"TLAS instance count matches non-empty chunk/sphere GASes");
            return triangles;
        };
        unsigned long long initialOptixTriangles=0;
        if(optix) initialOptixTriangles=checkOptixCounts((unsigned)(w.winChunksX*w.winChunksY*w.winChunksZ));
        int slot=w.windowChunkIndex(20/8,12/8,34/8);
        int cell=(((34&7)>>1)*4+((12&7)>>1))*4+((20&7)>>1);
        require(w.winMeta[slot].lod2[cell]==MAT_EMPTY && (w.winMeta[slot].occupied2&(uint64_t(1)<<cell)),
                "sparse plants are culled only by coarse LOD, never fine occupancy");
        if(!optix){compareRays(w);renderComparison(camera());}
        else {
            auto switchCam=camera(); switchCam.resetHistory=1; switchCam.spp=8;
            auto meanImageError=[](const std::vector<unsigned char>& a,const unsigned char* b) {
                double e=0; for(size_t p=0;p<a.size();++p)e+=abs((int)a[p]-(int)b[p]);
                return e/a.size();
            };
            rt_render(switchCam); require(rt_pixels()[3]==255,"OptiX full path render");
            std::vector<unsigned char> firstScene(rt_pixels(),rt_pixels()+160*90*4);
            // A full mirror/world switch must remove every old BLAS, including
            // chunks whose replacement is empty, and switching back must
            // restore the original OptiX image exactly.
            World emptyScene; emptyWorld(emptyScene); emptyScene.syncGPU();
            rt_render(switchCam);
            require(meanImageError(firstScene,rt_pixels())>1.0,
                    "OptiX world switch must remove the previous scene geometry");
            w.syncGPU(); rt_render(switchCam);
            require(meanImageError(firstScene,rt_pixels())<2.5,
                    "OptiX world switch back must restore the scene image");
        }
        atmosphereRegression();
        for(int z=0;z<4;++z)for(int y=0;y<4;++y)for(int x=0;x<4;++x)
            w.setSmallAbs(40*8+x,22*8+y,32*8+z,MAT_LIGHT);
        w.prepareWindow();require(w.pendingChunks().size()==1,"64 edits must repack one chunk");w.syncGPU();
        if(!optix)require(w.lastUploadedChunks()==1,"edit uploads must be deduplicated");
        if(optix)require(checkOptixCounts((unsigned)(w.winChunksX*w.winChunksY*w.winChunksZ))>initialOptixTriangles,
                         "edited voxel rebuilds its OptiX BLAS and updates TLAS");
        std::vector<unsigned char> beforeSlide;
        CamParams slideCam=camera(); slideCam.spp=8; slideCam.resetHistory=1;
        if(optix) {
            rt_render(slideCam);
            beforeSlide.assign(rt_pixels(),rt_pixels()+slideCam.width*slideCam.height*4);
        }
        w.winCX+=1;w.windowDirty=true;w.syncGPU();
        // the stream slide uploads the entering slab twice: once cleared (so
        // the stale mirror never renders at the new position), once rebuilt
        if(!optix){require(w.lastUploadedChunks()>=64&&w.lastUploadedChunks()<=128,
                          "one-chunk slide must only touch the entering slab");compareRays(w);}
        w.winCY-=1;w.winCZ-=2;w.windowDirty=true;w.syncGPU();
        if(optix) {
            checkOptixCounts((unsigned)(w.winChunksX*w.winChunksY*w.winChunksZ));
            // Keep the camera at the same absolute world position while the
            // local window origin moves by (+1,-1,-2) chunks.
            slideCam.pos=slideCam.pos+f3(-8,8,16); slideCam.resetHistory=1;
            rt_render(slideCam);
            double slideError=0;
            for(size_t p=0;p<beforeSlide.size();++p)
                slideError+=abs((int)beforeSlide[p]-(int)rt_pixels()[p]);
            slideError/=beforeSlide.size();
            require(slideError<2.5,"OptiX render remains equivalent at the same absolute camera after a multi-axis window slide");
        }
        if(!optix)compareRays(w);
        rt_render(camera());
        // Dirty spheres must reach OptiX as well as the DDA BVH.
        std::vector<unsigned char> beforeSphere(rt_pixels(),rt_pixels()+160*90*4);
        require(w.addSphereAbs(w.originBlockX()+32,w.originBlockY()+17,w.originBlockZ()+40,3,MAT_LIGHT),"sphere addition");w.syncGPU();rt_render(camera());
        require(!std::equal(beforeSphere.begin(),beforeSphere.end(),rt_pixels()),"sphere addition must change the rendered image");
        require(w.removeSphere((int)w.spheres.size()-1),"sphere removal");w.syncGPU();rt_render(camera());
        require(std::equal(beforeSphere.begin(),beforeSphere.end(),rt_pixels()),"sphere removal must restore the previous image");
        w.setLOD(true,2,64);w.setLargeAbs(w.originBlockX()+400,w.originBlockY()+40,w.originBlockZ()+16,MAT_LIGHT);w.syncGPU();w.waitFarLOD();
        require(w.farLOD().size>=128,"far LOD generation");
        auto beforeFineEdit=w.renderVersion();
        w.setSmallAbs(40*8,22*8,32*8,MAT_LIGHT);w.syncGPU();
        require(w.renderVersion()==beforeFineEdit+1,"near edits must not re-upload the far proxy");
        if(!optix) {
            TestRay ray{f3(32,40,16.5f),f3(1,0,0)};TestHit hit{};
            require(rt_debug_trace(&ray,&hit,1),"far trace launch");
            printf("far LOD hit: mat=%d distance=%.3f\n",hit.material,hit.t);
            require(hit.material==MAT_LIGHT&&hit.t>128,"far chunks must render beyond the fine window / trace budget");

        }
        auto farCamera=camera();farCamera.pos=f3(32,44,20);farCamera.fwd=f3(1,0,0);farCamera.right=f3(0,0,1);farCamera.up=f3(0,1,0);
        farCamera.tanHalfFov=.05f;farCamera.denoise=0;farCamera.gi=0;farCamera.spp=1;rt_render(farCamera);
        require(rt_pixels()[(45*160+80)*4]>230,"both backends must shade the distant emissive proxy");
        // Edits above the procedural terrain must expand the coarse bounds.
        w.setLargeAbs(w.originBlockX()+400,w.originBlockY()+160,w.originBlockZ()+16,MAT_LIGHT);
        w.syncGPU();
        auto high=farCamera;
        high.fwd=norm3(f3(404,164,20)-f3(32,44,20));
        high.right=norm3(cross3(high.fwd,f3(0,1,0)));
        high.up=norm3(cross3(high.right,high.fwd));
        rt_render(high);
        require(rt_pixels()[(45*160+80)*4]>230,"far edited chunks above natural terrain must remain visible");
        w.setLOD(false,2,64);w.syncGPU();rt_render(farCamera);
        require(rt_pixels()[(45*160+80)*4]<230,"disabling LOD must remove distant geometry");
        // Greedy sub-grid faces must survive physical ring-slot reuse.
        {
            World small;emptyWorld(small);
            for(int z=0;z<4;++z)for(int y=0;y<4;++y)for(int x=0;x<4;++x)
                small.setSmallAbs(8*8+x,8*8+y,8*8+z,MAT_LIGHT);
            small.syncGPU();ChunkMesh mesh;meshBuildChunk(small,small.windowChunkIndex(1,1,1),mesh);
            require(mesh.idx.size()==36,"4x4x4 sub-grid cube should merge into twelve triangles");
            small.winCX+=1;small.winCY-=1;small.windowDirty=true;small.syncGPU();
            meshBuildChunk(small,small.windowChunkIndex(0,2,1),mesh);
            require(mesh.idx.size()==36,"sub-grid greedy mesh must use physical ring indices");
            auto close=camera();close.pos=f3(.25f,16.25f,16);close.fwd=f3(0,0,-1);close.right=f3(1,0,0);close.up=f3(0,1,0);
            close.tanHalfFov=.03f;close.denoise=0;close.gi=0;rt_render(close);
            require(rt_pixels()[(45*160+80)*4]>230,"ring-shifted small geometry must remain visible");
        }
        farPrefetchRegression();
        highSpeedCullingRegression();
        emptyFastFallRegression();
        savedScenePreloadRegression();
        farPrefetchCentringRegression();
        lodTierRegression();
        w.syncGPU();
        // Motion history is actually reused, and scene invalidations reject it.
        auto moving=camera();moving.reproject=1;moving.resetHistory=1;rt_render(moving);
        require(rt_debug_history_reuse()==0,"history reset must discard old samples");
        moving.resetHistory=0;moving.pos.x+=.03f;++moving.frame;rt_render(moving);
        int reused=rt_debug_history_reuse();printf("history reused_pixels=%d\n",reused);
        require(reused>50,"camera motion should retain compatible history");
        moving.resetHistory=1;rt_render(moving);require(rt_debug_history_reuse()==0,"scene edit history rejection");
        moving.cloudQuality=2;moving.cloudCache=1;rt_render(moving);
        require(rt_pixels()[3]==255,"cloud cache render");
        // Postprocessing must preserve HDR history and allow parameter-only refresh.
        auto c=camera();rt_render(c);std::vector<unsigned char> original(rt_pixels(),rt_pixels()+c.width*c.height*4);auto serial=rt_frame_serial();c.exposure=.5f;rt_postprocess(c);
        require(rt_frame_serial()==serial+1,"postprocess serial");
        c.exposure=1.15f;rt_postprocess(c);require(std::equal(original.begin(),original.end(),rt_pixels()),"tonemap changes must not discard HDR samples");
        require(rt_resize(192,108),"frame resize");
        // The temporal history has to survive a resolution change: the
        // adaptive resolution walks the render scale up and down while the
        // view settles, and dropping the history on every change restarted
        // the accumulation - the noise re-converged three or four times
        // before the scale stopped moving.
        {
            auto resized=moving;resized.width=192;resized.height=108;resized.tileH=108;
            resized.resetHistory=0;++resized.frame;rt_render(resized);
            int reusedAfterResize=rt_debug_history_reuse();
            printf("history reused after resize=%d\n",reusedAfterResize);
            require(reusedAfterResize>50,"a resolution change must keep the temporal history");
            // The accumulated image has to survive as well: the frame is
            // blended with a small factor (spp / accumulated samples), so a
            // cleared accumulation buffer shows a nearly black picture that
            // slowly fades in.
            double sum=0;for(int i=0;i<192*108;++i)sum+=rt_pixels()[i*4+1];
            double mean=sum/(192*108);
            printf("mean luminance after resize=%.2f\n",mean);
            require(mean>10,"a resolution change must not clear the accumulated image");
        }
        {
            // The other case: the view is still, so the frame is blended into
            // the accumulation with a small factor (spp / accumulated
            // samples) and the history is not reprojected. A resolution
            // change then has to carry the accumulated image over, otherwise
            // the picture turns almost black and slowly fades in.
            auto still=camera(192,108);still.blend=.25f;still.reproject=1;
            for(int i=0;i<8;++i){++still.frame;rt_render(still);}
            double before=0;for(int i=0;i<192*108;++i)before+=rt_pixels()[i*4+1];
            require(rt_resize(160,90),"frame resize");
            auto after=still;after.width=160;after.height=90;after.tileH=90;
            ++after.frame;rt_render(after);
            double sum=0;for(int i=0;i<160*90;++i)sum+=rt_pixels()[i*4+1];
            double meanBefore=before/(192*108),meanAfter=sum/(160*90);
            printf("accumulated image: %.2f before the resize, %.2f after\n",meanBefore,meanAfter);
            require(meanAfter>meanBefore*.85,"the accumulated image must survive a resolution change");
        }
        {
            // A frozen frame (the game stops calling rt_render once the image
            // has converged) must still be displayable after a resolution
            // change: the postprocess alone has to produce a valid image from
            // the buffers the resize handed over. It used to come out black,
            // because the fresh frame buffers were empty and the frozen frame
            // never rendered into them.
            auto frozen=camera(192,108);frozen.blend=.05f;frozen.reproject=1;
            for(int i=0;i<10;++i){++frozen.frame;rt_render(frozen);}
            require(rt_resize(160,90),"frame resize");
            auto shown=frozen;shown.width=160;shown.height=90;shown.tileH=90;
            rt_postprocess(shown);   // what a frozen frame does every frame
            double sum=0;for(int i=0;i<160*90;++i)sum+=rt_pixels()[i*4+1];
            double frozenMean=sum/(160*90);
            printf("frozen frame after a resize: %.2f\n",frozenMean);
            require(frozenMean>10,"a frozen frame must still display after a resolution change");
        }
        require(rt_resize(192,108),"frame resize");
        rt_render(camera(192,108));
        double cost=benchmark(camera(192,108),21);printf("backend=%s gpu_mode=%d median_ms=%.4f\n",optix?"optix":"dda",rt_gpu_mode(),cost);
        require(rt_resize(160,90),"save fixture frame resize");savedFarRegression();
        skyEmptyFastPathRegression();
        streamedFullRebuildRegression();
        cloudBlockRegression();
        cloudDepthRegression();
        rt_shutdown();puts("PASS optimization regressions");return 0;
    } catch(const std::exception& e){fprintf(stderr,"FAIL: %s\n",e.what());rt_shutdown();return 1;}
}

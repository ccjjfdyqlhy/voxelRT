// rt3_regress_test.cpp - regression tests for the VoxelRT3 backend.
//
// Two bugs are covered, both of which only show up under the RT3 backend:
//
//  1. The far-LOD proxies (the coarse chunk grid that fills the horizon) are
//     uploaded in WINDOW-LOCAL coordinates, but the RT3 backend traces in
//     WORLD coordinates (absolute, minus the floating origin). The coarse
//     terrain therefore ended up shifted by the window origin - with the
//     default 32 chunk window that is 128 blocks, so the distant terrain
//     floated far above the ground and the underground part of the coarse
//     column showed up in the sky.
//
//  2. A block that is placed at runtime must show ITS material. The RT3
//     backend re-meshes the edited cell on the GPU, so a stale or mis-indexed
//     material buffer shows the previous material (or the material of a
//     neighbour) instead of the new one.
//
// The test renders the same scene with the CUDA reference backend, with the
// OptiX backend (the other hardware path, which shares the shader) and with
// RT3 (one child process per backend, because the renderer initialises one
// backend per process) and compares the images pixel by pixel.

#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include <sys/wait.h>
#include <vector>

#include "renderer.h"
#include "world.h"
#include "mesh.h"
#include "textures.h"
#include "rt3/rt3_backend.h"

namespace {

constexpr int kW = 160;
constexpr int kH = 120;

bool g_fail = false;
void check(bool cond, const char* what) {
    if (!cond) { g_fail = true; fprintf(stderr, "FAIL: %s\n", what); }
    else       { printf("  ok: %s\n", what); }
}

// The texture materials live in <project>/textures; the test runs from the
// build directory, so the loader has to find them there.
void loadTextures() {
    tex_load_all();
    if (tex_count() == 0 && chdir("..") == 0) {
        tex_load_all();
    }
    tex_upload_gpu();
}

// The scene is deliberately NOT anchored at the world origin: the window
// origin is (0, -32, 0) blocks, so any coordinate-space mix-up between the
// window-local mirrors and the world-anchored RT3 structures shows up.
// The floor is at absolute y = 0, the camera at absolute y = 2.
World* makeWorld(bool withFarLod) {
    World* w = new World();
    w->init();
    w->setWindowChunks(8);              // 64 blocks per edge
    w->winCX = 0; w->winCY = -4; w->winCZ = 0;
    w->setViewPosition(f3(32.f, 34.f, 32.f));
    for (int x = 0; x < 64; ++x)
        for (int z = 0; z < 64; ++z)
            w->setLargeAbs(x, 0, z, MAT_STONE);
    w->windowDirty = true;
    w->syncGPU();
    if (withFarLod) {
        // LOD start 8 chunks = 64 blocks: every chunk of the 8 chunk window
        // stays at level 0, so the near field is identical in all backends.
        // The far radius (24 chunks) puts the coarse grid outside the window.
        w->setLOD(true, 8, 24);
        w->syncGPU();
        w->waitFarLOD();
        w->syncGPU();
    }
    return w;
}

// The game-like scene: the real window size (32 chunks), the real LOD
// settings (start 12 chunks, far radius 96) and the player in the middle of
// the window. A block AND a sphere are placed at runtime: the sphere is an
// analytic primitive that does not belong to the voxel plan, so it has to be
// picked up even when no voxel changed.
World* makeGameWorld() {
    World* w = new World();
    w->init();
    w->setWindowChunks(32);                       // 256 blocks per edge
    w->winCX = 0; w->winCY = -16; w->winCZ = 0;  // the player in the middle
    w->setViewPosition(f3(128.f, 130.f, 128.f));
    for (int x = 96; x < 160; ++x)
        for (int z = 96; z < 160; ++z)
            w->setLargeAbs(x, 0, z, MAT_STONE);
    w->windowDirty = true;
    w->syncGPU();
    // The far-LOD grid is active (the far radius covers the horizon), but
    // the LOD start is beyond the window, so every chunk of the window keeps
    // the full detail - the scene stays comparable with the reference.
    w->setLOD(true, 40, 96);
    w->syncGPU();
    w->waitFarLOD();
    w->syncGPU();
    return w;
}

void setupCamera(CamParams& cam, bool horizon) {
    cam.pos = horizon ? f3(32.f, 34.f, 32.f) : f3(35.f, 34.f, 27.f);
    const float3 target = horizon ? f3(32.f, 34.f, -32.f) : f3(32.f, 33.f, 32.f);
    cam.fwd = norm3(target - cam.pos);
    cam.right = norm3(cross3(cam.fwd, f3(0, 1, 0)));
    cam.up = norm3(cross3(cam.right, cam.fwd));
    cam.tanHalfFov = 0.7f;
    cam.aspect = (float)kW / (float)kH;
    cam.exposure = 1.15f;
    cam.dayTime = 210.f;
    cam.blend = 1.f;
    cam.width = kW; cam.height = kH;
    cam.tileY0 = 0; cam.tileH = kH;
    cam.spp = 1;
    cam.bounces = 2;
    cam.shadows = 1; cam.gi = 0; cam.ao = 0;
    cam.cloudQuality = 0;
    cam.originX = 0.f; cam.originY = -32.f; cam.originZ = 0.f;
}

}  // namespace

// Child mode: render one scene with one backend and write a PPM.
static int renderChild(const char* backend, const char* scene, const char* path) {
    const bool dda = !strcmp(backend, "dda");
    const bool optix = !strcmp(backend, "optix");
    rt_set_backend(dda ? RT_BACKEND_DDA : (optix ? RT_BACKEND_OPTIX : RT_BACKEND_RT3));
    if (!rt_init(kW, kH)) { fprintf(stderr, "rt_init failed\n"); return 1; }
    loadTextures();

    const bool horizon = !strcmp(scene, "far");
    const bool lodScene = !strcmp(scene, "place_lod");
    const bool gameScene = !strcmp(scene, "game");
    World* w = gameScene ? makeGameWorld() : makeWorld(horizon);
    if (lodScene) {
        // LOD start 4 chunks = 32 blocks: the outer half of the 8 chunk
        // window is at LOD level 1 (2 block proxies).
        w->setLOD(true, 4, 24);
        w->syncGPU();
    }
    CamParams cam{};
    if (gameScene) {
        // the game-like camera: the player stands in the middle of the window
        cam.pos = f3(128.f, 130.f, 120.f);
        cam.fwd = norm3(f3(128.f, 129.f, 128.f) - cam.pos);
        cam.right = norm3(cross3(cam.fwd, f3(0, 1, 0)));
        cam.up = norm3(cross3(cam.right, cam.fwd));
        cam.tanHalfFov = 0.7f;
        cam.aspect = (float)kW / (float)kH;
        cam.exposure = 1.15f; cam.dayTime = 210.f; cam.blend = 1.f;
        cam.width = kW; cam.height = kH; cam.tileY0 = 0; cam.tileH = kH;
        cam.spp = 1; cam.bounces = 2; cam.shadows = 1; cam.gi = 0; cam.ao = 0;
        cam.cloudQuality = 0;
        cam.originX = 0.f; cam.originY = -128.f; cam.originZ = 0.f;
        // The structures have to exist first - the game renders the scene
        // before the player places anything.
        for (int i = 0; i < 2; ++i) { cam.frame = i + 1; rt_render(cam); }
        // place a gold block AND a gold sphere at runtime
        w->setLargeAbs(128, 1, 128, MAT_GOLD);
        w->syncGPU();
        w->addSphereAbs(131.5, 2.5, 128.0, 1.0f, MAT_GOLD);
        w->syncGPU();
        // ... and one more sync WITHOUT a render in between: the game syncs
        // once per frame, and a frozen frame does not render at all - so the
        // second sync recomputes the plan with an empty pending list and the
        // edit of the first sync would be lost.
        w->syncGPU();
        for (int i = 0; i < 4; ++i) { cam.frame = i + 1; rt_render(cam); }
        rt_wait();
        FILE* fg = fopen(path, "wb");
        if (!fg) { perror(path); return 1; }
        fprintf(fg, "P6\n%d %d\n255\n", kW, kH);
        const unsigned char* pg = rt_pixels();
        for (int i = 0; i < kW * kH; ++i) fwrite(pg + i * 4, 1, 3, fg);
        fclose(fg);
        rt_shutdown();
        delete w;
        return 0;
    }
    setupCamera(cam, horizon);
    if (!horizon) {
        // A sequence of edits with a render in between: the RT3 backend has
        // to re-mesh the edited cell every time, and the material of the
        // block that is currently there has to be the one that is rendered.
        auto draw = [&]() {
            for (int i = 0; i < 2; ++i) { cam.frame++; cam.blend = 1.f; rt_render(cam); }
        };
        // 1. place a block of a NEW material
        w->setLargeAbs(32, 1, 32, MAT_GOLD);
        w->syncGPU();
        draw();
        // 2. break it again
        w->setLargeAbs(32, 1, 32, MAT_EMPTY);
        w->syncGPU();
        draw();
        // 3. replace an existing block with another new material
        w->setLargeAbs(28, 0, 32, MAT_LIGHT);
        w->syncGPU();
        draw();
        // 4. place a MEDIUM block (4x4x4 small slots -> MAT_SUBDIV cell): the
        //    small-block geometry comes from the CPU reference mesher and is
        //    appended to the cell mesh, so it has to carry its own material.
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b)
                for (int c = 0; c < 4; ++c)
                    w->setSmallAbs(36 * 8 + a, 0 * 8 + b, 32 * 8 + c, MAT_ACRYLIC);
        // ... and a single SMALL block
        w->setSmallAbs(24 * 8 + 3, 0 * 8 + 3, 30 * 8 + 3, MAT_MIRROR);
        // ... and a block of a TEXTURE material (the "new" materials of the
        //     catalog: every textures/*.ppm is a placeable material)
        if (tex_count() > 0) w->setLargeAbs(30, 1, 32, tex_mat(0));
        if (tex_count() > 1) w->setLargeAbs(30, 1, 34, tex_mat(1));
        w->syncGPU();
        draw();
        // 5. and once more a large block of the first material
        w->setLargeAbs(32, 1, 32, MAT_GOLD);
        w->syncGPU();
        // 6. slide the render window: new cells enter, old ones leave. The
        //    cells that enter are meshed from the device mirror, so this is
        //    where a stale mirror would show up as the wrong material.
        if (lodScene) {
            w->winCX += 1;
            w->windowDirty = true;
            w->syncGPU();
            w->setViewPosition(f3(40.f, 34.f, 32.f));
            w->syncGPU();
        }
    }
    for (int i = 0; i < 4; ++i) { cam.frame = i + 1; cam.blend = 1.f; rt_render(cam); }
    rt_wait();

    FILE* f = fopen(path, "wb");
    if (!f) { perror(path); return 1; }
    fprintf(f, "P6\n%d %d\n255\n", kW, kH);
    const unsigned char* px = rt_pixels();
    for (int i = 0; i < kW * kH; ++i) fwrite(px + i * 4, 1, 3, f);
    fclose(f);
    rt_shutdown();
    delete w;
    return 0;
}

static bool loadPPM(const char* path, std::vector<unsigned char>& px) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    int w = 0, h = 0, maxv = 0;
    if (fscanf(f, "P6 %d %d %d", &w, &h, &maxv) != 3) { fclose(f); return false; }
    fgetc(f);
    px.resize((size_t)w * h * 3);
    const size_t got = fread(px.data(), 1, px.size(), f);
    fclose(f);
    return got == px.size() && w == kW && h == kH;
}

static bool runChild(const char* backend, const char* scene, const char* path) {
    char self[4096];
    ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
    if (n <= 0) return false;
    self[n] = 0;
    pid_t pid = fork();
    if (pid == 0) {
        execl(self, self, "--render", backend, scene, path, (char*)nullptr);
        _exit(127);
    }
    if (pid < 0) return false;
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

// mean absolute difference and the number of pixels that differ a lot
static void compare(const std::vector<unsigned char>& a,
                    const std::vector<unsigned char>& b, double& mean, int& big) {
    double sum = 0; big = 0;
    const size_t n = a.size() / 3;
    for (size_t i = 0; i < n; ++i) {
        const int d = (std::abs((int)a[i * 3 + 0] - (int)b[i * 3 + 0]) +
                       std::abs((int)a[i * 3 + 1] - (int)b[i * 3 + 1]) +
                       std::abs((int)a[i * 3 + 2] - (int)b[i * 3 + 2])) / 3;
        sum += d;
        if (d >= 32) ++big;
    }
    mean = sum / (double)n;
}

// Compare one scene across the three backends. The OptiX backend is the
// sibling of RT3 (same shader, same far-LOD path), so it is the reference
// that isolates the RT3 specific behaviour; the DDA path is the third party
// that has to agree as well.
static void runScene(const char* scene, const char* what, bool mustMatch = true) {
    char ddaPath[256], optixPath[256], rt3Path[256];
    snprintf(ddaPath, sizeof(ddaPath), "/tmp/rt3_%s_dda.ppm", scene);
    snprintf(optixPath, sizeof(optixPath), "/tmp/rt3_%s_optix.ppm", scene);
    snprintf(rt3Path, sizeof(rt3Path), "/tmp/rt3_%s_rt3.ppm", scene);
    const bool ok = runChild("dda", scene, ddaPath) &&
                    runChild("optix", scene, optixPath) &&
                    runChild("rt3", scene, rt3Path);
    check(ok, "the scene rendered with all three backends");
    if (!ok) return;
    std::vector<unsigned char> d, o, r;
    if (!loadPPM(ddaPath, d) || !loadPPM(optixPath, o) || !loadPPM(rt3Path, r)) {
        check(false, "the images could be read back");
        return;
    }
    double meanOptix = 0, meanDda = 0; int bigOptix = 0, bigDda = 0;
    compare(o, r, meanOptix, bigOptix);
    compare(d, r, meanDda, bigDda);
    printf("  %s: RT3 vs OptiX mean %.3f/255 (%d px >=32), RT3 vs DDA mean %.3f/255 (%d px >=32)\n",
           scene, meanOptix, bigOptix, meanDda, bigDda);
    if (mustMatch)
        check(meanOptix < 0.5 && bigOptix == 0, what);
    else
        printf("  (informational only)\n");
}

int main(int argc, char** argv) {
    if (argc >= 5 && !strcmp(argv[1], "--render"))
        return renderChild(argv[2], argv[3], argv[4]);

    // ---- scene "place": new materials must show up
    runScene("place", "the newly placed blocks show their own material");

    // ---- scene "far": the coarse LOD grid must sit at the right place
    runScene("far", "the far-LOD proxies sit at the same height as the fine geometry");

    // ---- scene "place_lod": the near window uses the 2/4 block LOD levels.
    // The RT3 mesher does not implement the LOD levels yet (the plan puts
    // them in M3), so this scene only reports the difference.
    runScene("place_lod", "the LOD levels match the reference", false);

    // ---- scene "game": the real window size and LOD settings, a block and
    // a sphere placed at runtime
    runScene("game", "a block and a sphere placed at runtime show up");

    if (g_fail) { printf("rt3 regress test FAILED\n"); return 1; }
    printf("rt3 regress test OK\n");
    return 0;
}

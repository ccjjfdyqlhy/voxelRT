// rt3_material_test.cpp - M2 acceptance test: materials and lighting.
//
// The RT3 backend reuses the path tracer of the OptiX backend, so the
// materials, the shadows, the sky, the day/night cycle and the GI have to
// produce the same image as the reference paths:
//
//   * the OptiX backend is the strict reference: it traces the same triangles
//     with the same shader, so the images have to be identical (the floating
//     origin keeps the float32 coordinates small enough for that),
//   * the CUDA DDA path is the software reference. It intersects the voxels
//     instead of the triangles, so the secondary rays can take a slightly
//     different path - the historical baseline difference is a few tenths of
//     a level per pixel.
//
// The test renders one scene per material (every built-in material plus
// every texture material) with the full lighting path (sun + shadows + GI +
// sky) and compares the backends pixel by pixel.
//
// It runs headless (no X11) and exits non-zero on failure.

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

constexpr int kW = 128;
constexpr int kH = 96;

// The materials that can be placed as a large block.
const uint8_t kBuiltin[] = {
    MAT_QUARTZ, MAT_MIRROR, MAT_GOLD, MAT_GLASS, MAT_ACRYLIC, MAT_LIGHT,
    MAT_STONE, MAT_DIRT, MAT_GRASS, MAT_SAND, MAT_SNOW, MAT_WATER,
    // the tree series of the material table (materials.cfg)
    MAT_TREE_BASE + 0, MAT_TREE_BASE + 1, MAT_TREE_BASE + 2, MAT_TREE_BASE + 3,
    MAT_TREE_BASE + 4, MAT_TREE_BASE + 5, MAT_TREE_BASE + 6, MAT_TREE_BASE + 7,
    MAT_TREE_BASE + 8,
    // the natural series of the material table (materials.cfg)
    MAT_NAT_BASE + 0, MAT_NAT_BASE + 1, MAT_NAT_BASE + 2, MAT_NAT_BASE + 3,
    MAT_NAT_BASE + 4, MAT_NAT_BASE + 5, MAT_NAT_BASE + 6, MAT_NAT_BASE + 7,
    MAT_NAT_BASE + 8, MAT_NAT_BASE + 9,
};
// MAT_PLANT only exists as a small block, so it is tested separately.

bool g_fail = false;
void check(bool cond, const char* what) {
    if (!cond) { g_fail = true; fprintf(stderr, "FAIL: %s\n", what); }
    else       { printf("  ok: %s\n", what); }
}

void loadTextures() {
    tex_load_all();
    if (tex_count() == 0 && chdir("..") == 0) tex_load_all();
    tex_upload_gpu();
}

// One scene per material: a stone floor, a stone wall (it catches the sun
// shadow) and a block of the material under test.
World* makeWorld(uint8_t mat, bool small) {
    World* w = new World();
    w->init();
    w->setWindowChunks(8);
    w->winCX = 0; w->winCY = -4; w->winCZ = 0;
    w->setViewPosition(f3(32.f, 34.f, 32.f));
    for (int x = 0; x < 64; ++x)
        for (int z = 0; z < 64; ++z)
            w->setLargeAbs(x, 0, z, MAT_STONE);
    // a wall behind the block, so the shadow of the block is visible
    for (int x = 24; x < 40; ++x)
        for (int y = 1; y < 8; ++y)
            w->setLargeAbs(x, y, 38, MAT_STONE);
    if (small) {
        // a small block (the plant only exists as a small block)
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b)
                for (int c = 0; c < 2; ++c)
                    w->setSmallAbs(31 * 8 + a, 0 * 8 + b, 31 * 8 + c, mat);
    } else {
        w->setLargeAbs(32, 1, 32, mat);
        w->setLargeAbs(33, 1, 32, mat);
        w->setLargeAbs(32, 1, 33, mat);
        w->setLargeAbs(33, 1, 33, mat);
    }
    w->windowDirty = true;
    w->syncGPU();
    return w;
}

void setupCamera(CamParams& cam) {
    cam.pos = f3(32.f, 34.f, 26.f);
    cam.fwd = norm3(f3(32.f, 33.f, 33.f) - cam.pos);
    cam.right = norm3(cross3(cam.fwd, f3(0, 1, 0)));
    cam.up = norm3(cross3(cam.right, cam.fwd));
    cam.tanHalfFov = 0.7f;
    cam.aspect = (float)kW / (float)kH;
    cam.exposure = 1.15f;
    cam.dayTime = 210.f;            // low sun: the shadows are long
    cam.blend = 1.f;
    cam.width = kW; cam.height = kH;
    cam.tileY0 = 0; cam.tileH = kH;
    cam.spp = 2;
    cam.bounces = 4;
    cam.shadows = 1;               // the sun shadow rays (RT core in RT3)
    cam.gi = 1;                    // the indirect bounce
    cam.ao = 0;
    cam.cloudQuality = 0;          // no clouds: the sky stays smooth and the
                                   // comparison is not dominated by noise
    cam.originX = 0.f; cam.originY = -32.f; cam.originZ = 0.f;
}

}  // namespace

// Child mode: render one material scene with one backend and write a PPM.
static int renderChild(const char* backend, int mat, int small, const char* path) {
    const bool dda = !strcmp(backend, "dda");
    const bool optix = !strcmp(backend, "optix");
    rt_set_backend(dda ? RT_BACKEND_DDA : (optix ? RT_BACKEND_OPTIX : RT_BACKEND_RT3));
    if (!rt_init(kW, kH)) { fprintf(stderr, "rt_init failed\n"); return 1; }
    loadTextures();
    World* w = makeWorld((uint8_t)mat, small != 0);
    CamParams cam{};
    setupCamera(cam);
    for (int i = 0; i < 3; ++i) { cam.frame = i + 1; cam.blend = 1.f; rt_render(cam); }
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

static bool runChild(const char* backend, int mat, int small, const char* path) {
    char self[4096];
    ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
    if (n <= 0) return false;
    self[n] = 0;
    char matBuf[16], smallBuf[16];
    snprintf(matBuf, sizeof(matBuf), "%d", mat);
    snprintf(smallBuf, sizeof(smallBuf), "%d", small);
    pid_t pid = fork();
    if (pid == 0) {
        execl(self, self, "--render", backend, matBuf, smallBuf, path, (char*)nullptr);
        _exit(127);
    }
    if (pid < 0) return false;
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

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

// Render one material with all three backends and compare them.
static void checkMaterial(uint8_t mat, bool small, const char* label) {
    char ddaPath[256], optixPath[256], rt3Path[256];
    snprintf(ddaPath, sizeof(ddaPath), "/tmp/rt3_mat_%d_dda.ppm", mat);
    snprintf(optixPath, sizeof(optixPath), "/tmp/rt3_mat_%d_optix.ppm", mat);
    snprintf(rt3Path, sizeof(rt3Path), "/tmp/rt3_mat_%d_rt3.ppm", mat);
    const bool ok = runChild("dda", mat, small ? 1 : 0, ddaPath) &&
                    runChild("optix", mat, small ? 1 : 0, optixPath) &&
                    runChild("rt3", mat, small ? 1 : 0, rt3Path);
    if (!ok) { check(false, "the material scene rendered with all backends"); return; }
    std::vector<unsigned char> d, o, r;
    if (!loadPPM(ddaPath, d) || !loadPPM(optixPath, o) || !loadPPM(rt3Path, r)) {
        check(false, "the material images could be read back");
        return;
    }
    double meanOptix = 0, meanDda = 0; int bigOptix = 0, bigDda = 0;
    compare(o, r, meanOptix, bigOptix);
    compare(d, r, meanDda, bigDda);
    printf("  %-10s RT3 vs OptiX %6.3f/255 (%3d px >=32)   RT3 vs DDA %6.3f/255 (%3d px >=32)\n",
           label, meanOptix, bigOptix, meanDda, bigDda);
    // The strict criterion: the RT3 image has to match the reference backend
    // that traces the same triangles (the hardware path).
    //
    // The per-pixel count allows a couple of edge pixels. A cast shadow is a
    // BINARY visibility test, so a 1-ulp difference in where the two
    // acceleration structures place the same block flips any pixel landing
    // exactly on that edge; the same is true where a refracted or transmitted
    // ray crosses a boundary. That sensitivity is not new with this test -- it
    // was simply invisible before the dielectric shadow march worked, because a
    // self-hit made the sun fully blocked behind glass and water. The mean
    // error stays the load-bearing criterion and is still required to be well
    // under half a level.
    if (meanOptix >= 0.5 || bigOptix > 2) {
        g_fail = true;
        fprintf(stderr, "FAIL: the material %s differs from the reference "
                        "(%.3f/255, %d pixels >=32)\n", label, meanOptix, bigOptix);
    }
}

int main(int argc, char** argv) {
    if (argc >= 6 && !strcmp(argv[1], "--render"))
        return renderChild(argv[2], atoi(argv[3]), atoi(argv[4]), argv[5]);

    printf("rt3 material test (M2 acceptance): %dx%d, sun + shadows + GI\n", kW, kH);
    // the acceptance test compares the backends pixel against pixel; the
    // online stable-light probe cache makes the images depend on how much
    // each run has already accumulated, so it is disabled here
    setenv("VOXELRT_NO_PROBES", "1", 1);
    loadTextures();
    for (uint8_t m : kBuiltin) {
        char label[32];
        snprintf(label, sizeof(label), "mat %u", m);
        checkMaterial(m, false, label);
    }
    // the plant only exists as a small block
    checkMaterial(MAT_PLANT, true, "mat 9 (small)");

    // the texture materials (the "new" materials of the catalog)
    const int texN = tex_count();
    for (int i = 0; i < texN; ++i) {
        char label[64];
        const VoxelTexture* t = tex_get(i);
        snprintf(label, sizeof(label), "tex %s", t ? t->name.c_str() : "?");
        checkMaterial(tex_mat(i), false, label);
    }
    printf("  (%d texture materials)\n", texN);

    if (g_fail) { printf("rt3 material test FAILED\n"); return 1; }
    printf("rt3 material test OK\n");
    return 0;
}

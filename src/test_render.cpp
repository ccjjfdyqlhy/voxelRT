// Offline render test: renders several camera poses of the demo world with
// temporal accumulation and writes PPM images to /tmp for verification.
// No X11/GL needed.

#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include "renderer.h"
#include "world.h"
#include "textures.h"

static void writePPM(const char* path, const unsigned char* px, int w, int h) {
    FILE* f = fopen(path, "wb");
    if(!f){perror(path);return;}
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (int i = 0; i < w * h; ++i)
        fwrite(px + i * 4, 1, 3, f); // drop alpha
    fclose(f);
}

static CamParams makeCam(float3 pos, float3 target, float fovDeg, int w, int h) {
    CamParams c{};
    c.pos = pos;
    c.fwd = norm3(target - pos);
    c.right = norm3(cross3(c.fwd, f3(0, 1, 0)));
    c.up = norm3(cross3(c.right, c.fwd));
    c.tanHalfFov = tanf(fovDeg * 0.5f * 3.14159265f / 180.f);
    c.aspect = (float)w / (float)h;
    c.exposure = 1.15f;
    c.dayTime = 210.f; // mid-morning
    c.blend = 1.f;
    c.width = w; c.height = h;
    c.frame = 1;
    return c;
}

int main() {
    const int W = 640, H = 360, ACCUM = 96;
    // VOXELRT_BACKEND=optix switches the offline test to the RT Core path
    {
        int backend = RT_BACKEND_DDA;
        const char* be = getenv("VOXELRT_BACKEND");
        if (be && (strcmp(be, "optix") == 0 || strcmp(be, "1") == 0))
            backend = RT_BACKEND_OPTIX;
        else if (be && (strcmp(be, "rt3") == 0 || strcmp(be, "2") == 0))
            backend = RT_BACKEND_RT3;
        rt_set_backend(backend);
    }
    if (!rt_init(W, H)) { fprintf(stderr, "rt_init failed\n"); return 1; }

    World w;
    w.init();
    w.buildDemo();
    w.windowDirty = true;
    w.syncGPU(); // rebuilds the window around the origin and uploads it

    // per-voxel textures: load textures/*.ppm, upload, and place a showcase of
    // textured large blocks / small blocks / spheres (material ids MAT_TEX_BASE+i)
    tex_load_all();
    tex_upload_gpu();
    if (tex_count() > 0) {
        int t0 = tex_mat(0);                 // checker
        int t1 = tex_mat(1 < tex_count() ? 1 : 0); // brick
        int t2 = tex_mat(2 < tex_count() ? 2 : 0); // rainbow
        for (int x = 94; x <= 96; ++x)
            for (int y = 3; y <= 5; ++y)
                for (int z = 94; z <= 96; ++z)
                    w.setLargeAbs(x, y, z, (uint8_t)t0);
        for (int x = 97; x <= 99; ++x)
            for (int y = 3; y <= 4; ++y)
                w.setLargeAbs(x, y, 97, (uint8_t)t1);
        w.addSphereAbs(100.0, 5.0, 100.0, 1.5f, t2);
        for (int a = 0; a < 6; ++a)
            w.setSmallAbs(94 * 8 + a, 6 * 8, 96 * 8 + 3, (uint8_t)t1);
        w.windowDirty = true;
        w.syncGPU();
    }

    struct Shot { const char* name; float3 pos, target; };
    Shot shots[] = {
        { "mirror",  f3(52.0f, 3.0f, 50.0f), f3(36.0f, 3.0f, 40.0f) },
        { "gold",    f3(37.5f, 2.5f, 39.0f), f3(37.5f, 2.8f, 33.0f) },
        { "glass",   f3(62.0f, 3.0f, 50.0f), f3(62.0f, 2.5f, 38.0f) },
        { "acrylic", f3(84.0f, 5.0f, 70.0f), f3(84.0f, 2.0f, 59.0f) },
        { "small",   f3(55.5f, 3.5f, 65.0f), f3(60.0f, 2.2f, 65.0f) },
        { "lights",  f3(64.0f, 3.0f, 62.0f), f3(64.0f, 5.5f, 55.0f) },
        { "overview",f3(64.0f, 9.0f, 88.0f), f3(52.0f, 1.0f, 40.0f) },
        { "textures",f3(86.0f, 7.0f, 87.0f), f3(99.0f, 4.0f, 99.0f) },
    };

    for (auto& s : shots) {
        CamParams cam = makeCam(s.pos, s.target, 70.f, W, H);
        for (int f = 1; f <= ACCUM; ++f) {
            cam.frame = f;
            cam.blend = 1.f / (float)f;
            rt_render(cam);
        }
        char path[256];
        const char* dir=getenv("VOXELRT_TEST_OUTPUT_DIR");
        snprintf(path,sizeof(path),"%s/rt_%s.ppm",dir&&*dir?dir:"/tmp",s.name);
        writePPM(path, rt_pixels(), W, H);
        printf("wrote %s\n", path);
    }

    rt_shutdown();
    return 0;
}

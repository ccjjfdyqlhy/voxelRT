// Minimal embedded C++ demo: a plain X11/OpenGL window showing the voxel
// engine's live frame stream as a full-window textured quad. The host owns the
// window, input and presentation; the engine owns CUDA, the world and the
// streaming window; there is no game main loop involved.
//
// Build: cmake --build build --target voxel_engine_demo
// Run:   ./build/voxel_engine_demo [--scene demo|procedural|void|save:NAME]
//                                  [--width 960 --height 540] [--quality 0|1|2]

#include "platform/gl.h"
#include "platform/window.h"
#include "engine/voxel_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace voxelrt;

static void drawFullscreenTexture(unsigned tex, int w, int h) {
    glViewport(0, 0, w, h);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glClearColor(0.f, 0.f, 0.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glEnable(GL_TEXTURE_2D);
    glColor4f(1.f, 1.f, 1.f, 1.f);
    glBindTexture(GL_TEXTURE_2D, tex);
    // Frame row 0 is the top row: map v=0 to the top edge of the quad.
    glBegin(GL_QUADS);
    glTexCoord2f(0.f, 0.f); glVertex2f(-1.f,  1.f);
    glTexCoord2f(1.f, 0.f); glVertex2f( 1.f,  1.f);
    glTexCoord2f(1.f, 1.f); glVertex2f( 1.f, -1.f);
    glTexCoord2f(0.f, 1.f); glVertex2f(-1.f, -1.f);
    glEnd();
    glDisable(GL_TEXTURE_2D);
}

int main(int argc, char** argv) {
    int width = 960, height = 540, quality = VOXEL_ENGINE_QUALITY_REALTIME;
    std::string scene = "demo";
    int renderDist = 16;
    float lensZoom = 1.f, aperture = 0.f, focusDist = 0.f, shutter = 0.f;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--width") && i + 1 < argc) width = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--height") && i + 1 < argc) height = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--quality") && i + 1 < argc) quality = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--scene") && i + 1 < argc) scene = argv[++i];
        else if (!std::strcmp(argv[i], "--dist") && i + 1 < argc) renderDist = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--zoom") && i + 1 < argc) lensZoom = (float)std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--aperture") && i + 1 < argc) aperture = (float)std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--focus") && i + 1 < argc) focusDist = (float)std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--shutter") && i + 1 < argc) shutter = (float)std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--help")) {
            printf("voxel_engine_demo [--scene demo|procedural|void|save:NAME] "
                   "[--width N --height N --quality 0|1|2 --dist CHUNKS]\n"
                   "                 [--zoom 2.0 --aperture 0.15 --focus 0 --shutter 0.5]\n");
            return 0;
        }
    }
    width = std::clamp(width, 160, 4096);
    height = std::clamp(height, 90, 2160);

    if (!windowCreate("VoxelRT2 embedded engine demo", width, height)) {
        fprintf(stderr, "windowCreate failed (is DISPLAY set?)\n");
        return 1;
    }
    windowSetSwapInterval(1);

    EngineConfig cfg = defaultConfig();
    cfg.width = width;
    cfg.height = height;
    cfg.render_distance_chunks = std::clamp(renderDist, 8, 64);
    cfg.quality = quality;
    cfg.max_fps = 60;
    cfg.animate_time = 1;
    cfg.lens_zoom = lensZoom;
    cfg.dof_enabled = aperture > 0.f ? 1 : 0;
    cfg.dof_aperture = aperture > 0.f ? aperture : 0.15f;
    cfg.dof_focus_distance = focusDist;
    cfg.motion_blur_shutter = shutter;

    Engine engine = Engine::create(cfg);
    if (!engine) {
        windowDestroy();
        return 1;
    }

    int sceneKind = VOXEL_ENGINE_SCENE_DEMO;
    std::string saveName;
    if (scene == "procedural") sceneKind = VOXEL_ENGINE_SCENE_PROCEDURAL;
    else if (scene == "void") sceneKind = VOXEL_ENGINE_SCENE_VOID;
    else if (scene.rfind("save:", 0) == 0) {
        sceneKind = VOXEL_ENGINE_SCENE_SAVE;
        saveName = scene.substr(5);
    }
    if (!engine.loadScene(sceneKind, saveName.empty() ? nullptr : saveName.c_str())) {
        fprintf(stderr, "scene load failed\n");
        engine.destroy();
        windowDestroy();
        return 1;
    }

    // The default camera from the scene gives us an orbit target/radius.
    double pos[3]{}, target[3]{};
    float fov = 70.f;
    engine.getCamera(pos, target, &fov);
    double dx = pos[0] - target[0], dz = pos[2] - target[2];
    double radius = std::sqrt(dx * dx + dz * dz);
    if (radius < 1.0) radius = 24.0;
    double angle = std::atan2(dz, dx);
    const double camY = pos[1];
    bool paused = false;

    // Immediately load the visible chunks around the initial view so the very
    // first presented frame is already populated.
    engine.warmup(2000.0);

    GLuint tex = 0;
    int texW = 0, texH = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);

    auto clock = std::chrono::steady_clock::now();
    double lastPrint = 0.0;
    int printed = 0;

    while (!windowShouldClose()) {
        std::vector<WindowEvent> events;
        windowPollEvents(events);
        for (const WindowEvent& ev : events) {
            if (ev.type == WindowEventType::Close) {
                // windowShouldClose() follows the same event; loop exits next.
                break;
            }
            if (ev.type == WindowEventType::KeyDown) {
                if (ev.key == KEY_ESCAPE) { windowDestroy(); engine.destroy(); return 0; }
                if (ev.key == KEY_SPACE) paused = !paused;
            }
            if (ev.type == WindowEventType::Resize && ev.width > 0 && ev.height > 0) {
                width = ev.width; height = ev.height;
                engine.resize(width, height);
            }
        }
        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - clock).count();
        clock = now;
        dt = std::clamp(dt, 0.0, 0.1);
        if (!paused) angle += dt * 0.12;
        const double px = target[0] + std::cos(angle) * radius;
        const double pz = target[2] + std::sin(angle) * radius;
        // A gentle vertical drift exercises the 3-axis sliding window too.
        const double py = camY + std::sin(angle * 0.5) * 2.0;
        engine.setCameraLookAt(px, py, pz, target[0], target[1], target[2], fov);

        if (!engine.render()) continue;
        const unsigned char* rgba = engine.rgba();
        int fw = engine.width(), fh = engine.height();
        if (!rgba || fw <= 0 || fh <= 0) continue;

        glBindTexture(GL_TEXTURE_2D, tex);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        if (fw != texW || fh != texH) {
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, fw, fh, 0,
                         GL_RGBA, GL_UNSIGNED_BYTE, rgba);
            texW = fw; texH = fh;
        } else {
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, fw, fh,
                            GL_RGBA, GL_UNSIGNED_BYTE, rgba);
        }
        drawFullscreenTexture(tex, width, height);
        windowPresent();

        lastPrint += dt;
        if (lastPrint > 1.0) {
            EngineStats st = engine.stats();
            printf("frame %llu  %.2f ms  chunks=%d  stream=%zu  deferred=%zu\n",
                   (unsigned long long)st.frame_serial, st.last_frame_ms,
                   st.loaded_chunks, st.stream_queue, st.deferred_chunks);
            fflush(stdout);
            lastPrint = 0.0;
            if (++printed >= 2) {
                // enough status for an embedding smoke run; keep rendering
            }
        }
    }

    glDeleteTextures(1, &tex);
    engine.destroy();
    windowDestroy();
    return 0;
}

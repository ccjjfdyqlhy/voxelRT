// Headless smoke test for the embeddable engine library.
// Verifies scene load, visible-set streaming, synchronous frames, camera
// motion/slides, quality switching and the async frame callback.

#include "engine/voxel_engine.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

using namespace voxelrt;

static void writePPM(const char* path, const unsigned char* px, int w, int h) {
    if (!path || !px) return;
    FILE* f = fopen(path, "wb");
    if (!f) return;
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (int i = 0; i < w * h; ++i) fwrite(px + i * 4, 1, 3, f);
    fclose(f);
}

static bool frameLooksRendered(const unsigned char* px, int w, int h) {
    if (!px) return false;
    long long sum = 0, nonzero = 0;
    const int n = w * h;
    for (int i = 0; i < n; ++i) {
        const int r = px[i * 4], g = px[i * 4 + 1], b = px[i * 4 + 2];
        sum += r + g + b;
        if (r + g + b > 24) ++nonzero;
    }
    const double mean = (double)sum / (double)(n * 3);
    return mean > 2.0 && nonzero > (long long)n / 20;
}

int main(int argc, char** argv) {
    const char* outPath = argc > 1 ? argv[1] : nullptr;
    const int W = 320, H = 180;

    EngineConfig cfg = defaultConfig();
    cfg.width = W; cfg.height = H;
    cfg.render_distance_chunks = 8;
    cfg.far_lod_radius_chunks = 0; // stream the near window only in the smoke test
    cfg.lod_enabled = 0;
    cfg.subdiv_pool_slots = 1 << 15;
    cfg.quality = VOXEL_ENGINE_QUALITY_REALTIME;
    cfg.visible_only_streaming = 1;
    cfg.animate_time = 0;
    cfg.light_cache = 0;
    cfg.cloud_quality = 1;
    cfg.max_fps = 30;

    Engine engine = Engine::create(cfg);
    if (!engine) { fprintf(stderr, "engine create failed\n"); return 1; }
    printf("backend=%s\n", engine.backendName());

    if (!engine.loadScene(VOXEL_ENGINE_SCENE_DEMO)) {
        fprintf(stderr, "load demo failed\n"); return 1;
    }
    bool warmed = engine.warmup(4000.0);
    EngineStats st = engine.stats();
    printf("warmup_ok=%d warmup_ms=%.2f stream_queue=%zu deferred=%zu chunks=%d\n",
           warmed ? 1 : 0, st.last_warmup_ms, st.stream_queue, st.deferred_chunks,
           st.loaded_chunks);
    if (!warmed) { fprintf(stderr, "warmup did not drain visible queue\n"); return 1; }
    if (st.deferred_chunks == 0) {
        fprintf(stderr, "visible-only streaming parked no chunks (unexpected)\n");
        return 1;
    }

    if (!engine.render()) { fprintf(stderr, "first render failed\n"); return 1; }
    int fw = engine.width(), fh = engine.height();
    if (fw != W || fh != H) { fprintf(stderr, "wrong frame size\n"); return 1; }
    {
        std::vector<unsigned char> buf((size_t)fw * fh * 4);
        int ow = 0, oh = 0; uint64_t os = 0;
        size_t n = engine.copyLatestFrame(buf.data(), buf.size(), &ow, &oh, &os);
        if (n != buf.size() || ow != W || oh != H || os == 0) {
            fprintf(stderr, "copyLatestFrame failed\n"); return 1;
        }
        if (!frameLooksRendered(buf.data(), W, H)) {
            fprintf(stderr, "first frame looks empty\n"); return 1;
        }
        writePPM(outPath, buf.data(), W, H);
    }
    printf("first_frame_ms=%.3f serial=%llu\n", engine.lastFrameMs(),
           (unsigned long long)engine.frameSerial());

    // Lens effects: depth of field, zoom and camera motion blur must all
    // produce valid frames; DOF / zoom must visibly change the picture.
    {
        std::vector<unsigned char> base((size_t)W * H * 4), eff((size_t)W * H * 4);
        if (!engine.copyLatestFrame(base.data(), base.size())) return 1;

        engine.setLens(true, 0.45f, 1.0f); // focus 1 block away: strong bokeh
        for (int i = 0; i < 3; ++i)
            if (!engine.render()) { fprintf(stderr, "dof render failed\n"); return 1; }
        if (!engine.copyLatestFrame(eff.data(), eff.size())) return 1;
        {
            long long sum = 0;
            for (size_t i = 0; i < base.size(); ++i)
                sum += std::abs((int)base[i] - (int)eff[i]);
            const double mad = (double)sum / (double)base.size();
            printf("dof_mean_abs_diff=%.3f\n", mad);
            if (mad < 0.5) { fprintf(stderr, "DOF had no visible effect\n"); return 1; }
        }
        engine.setLens(false, 0.f, 0.f);

        engine.setZoom(2.0f);
        if (!engine.render()) { fprintf(stderr, "zoom render failed\n"); return 1; }
        if (!engine.copyLatestFrame(eff.data(), eff.size())) return 1;
        {
            long long sum = 0;
            for (size_t i = 0; i < base.size(); ++i)
                sum += std::abs((int)base[i] - (int)eff[i]);
            const double mad = (double)sum / (double)base.size();
            printf("zoom_mean_abs_diff=%.3f\n", mad);
            if (mad < 0.5) { fprintf(stderr, "zoom had no visible effect\n"); return 1; }
        }
        engine.setZoom(1.0f);

        float z = 0.f, ap = 0.f, focus = 0.f, sh = 0.f; int dofOn = 0;
        engine.setLens(true, 0.2f, 8.0f);
        engine.setMotionBlur(0.75f);
        engine.getLens(&z, &dofOn, &ap, &focus, &sh);
        if (!dofOn || std::fabs(ap - 0.2f) > 1e-4f ||
            std::fabs(focus - 8.0f) > 1e-3f || std::fabs(sh - 0.75f) > 1e-4f) {
            fprintf(stderr, "getLens mismatch\n"); return 1;
        }
        // Moving camera with shutter: valid blurred frame.
        engine.setLens(false, 0.f, 0.f);
        engine.setCameraLookAt(66.0, 9.0, 88.0, 54.0, 1.0, 40.0, 70.f);
        if (!engine.render()) { fprintf(stderr, "motion blur render failed\n"); return 1; }
        engine.setCameraLookAt(68.0, 9.0, 88.0, 56.0, 1.0, 40.0, 70.f);
        if (!engine.render()) { fprintf(stderr, "motion blur render 2 failed\n"); return 1; }
        if (!engine.copyLatestFrame(eff.data(), eff.size()) ||
            !frameLooksRendered(eff.data(), W, H)) {
            fprintf(stderr, "motion blur frame looks empty\n"); return 1;
        }
        engine.setMotionBlur(0.f);
        // Return to the original view for the slide test below.
        engine.setCameraLookAt(64.0, 9.0, 88.0, 52.0, 1.0, 40.0, 70.f);
        engine.warmup(1000.0);
    }

    // Camera jump: a slide should stream visible chunks and still produce a
    // non-empty frame.
    engine.setCameraLookAt(160.0, 22.0, 160.0, 120.0, 2.0, 90.0, 70.f);
    engine.warmup(3000.0);
    for (int i = 0; i < 3; ++i)
        if (!engine.render()) { fprintf(stderr, "slide render failed\n"); return 1; }
    {
        std::vector<unsigned char> buf((size_t)W * H * 4);
        if (!engine.copyLatestFrame(buf.data(), buf.size()) ||
            !frameLooksRendered(buf.data(), W, H)) {
            fprintf(stderr, "moved frame looks empty\n"); return 1;
        }
        if (argc > 2) writePPM(argv[2], buf.data(), W, H);
    }
    st = engine.stats();
    printf("after_slide chunks=%d stream_queue=%zu deferred=%zu render_version=%llu\n",
           st.loaded_chunks, st.stream_queue, st.deferred_chunks,
           (unsigned long long)st.render_version);

    // Quality switch: balanced path with denoise/history.
    engine.setQuality(VOXEL_ENGINE_QUALITY_BALANCED);
    for (int i = 0; i < 3; ++i)
        if (!engine.render()) { fprintf(stderr, "balanced render failed\n"); return 1; }

    // Async frame stream.
    std::atomic<int> callbacks{0};
    std::atomic<uint64_t> lastSerial{0};
    bool okStart = engine.startAsync(
        [&](const unsigned char* rgba, int w, int h, uint64_t serial, double) {
            if (rgba && w == W && h == H && frameLooksRendered(rgba, w, h)) {
                ++callbacks;
                lastSerial.store(serial);
            }
        }, 30);
    if (!okStart) { fprintf(stderr, "startAsync failed\n"); return 1; }
    auto t0 = std::chrono::steady_clock::now();
    while (callbacks.load() < 3 &&
           std::chrono::steady_clock::now() - t0 < std::chrono::seconds(8)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    engine.stopAsync();
    printf("async_callbacks=%d last_serial=%llu\n", callbacks.load(),
           (unsigned long long)lastSerial.load());
    if (callbacks.load() < 3) { fprintf(stderr, "async stream produced no frames\n"); return 1; }

    // Edit API smoke: place a light block near the camera.
    const int lightId = Engine::materialId("Light");
    if (lightId <= 0) { fprintf(stderr, "Light material missing\n"); return 1; }
    if (!engine.setBlock(155, 15, 155, lightId)) {
        fprintf(stderr, "setBlock failed\n"); return 1;
    }
    if (!engine.render()) { fprintf(stderr, "post-edit render failed\n"); return 1; }

    engine.destroy();

    // A second engine in the same process must re-initialize the process-wide
    // renderer cleanly (destroy -> create -> render).
    {
        Engine again = Engine::create(cfg);
        if (!again) { fprintf(stderr, "second engine create failed\n"); return 1; }
        if (!again.loadScene(VOXEL_ENGINE_SCENE_VOID)) {
            fprintf(stderr, "second load failed\n"); return 1;
        }
        again.setCameraLookAt(8.0, 5.0, 10.0, 0.0, 1.0, 0.0, 70.f);
        again.warmup(1000.0);
        if (!again.render()) { fprintf(stderr, "second render failed\n"); return 1; }
        std::vector<unsigned char> buf((size_t)W * H * 4);
        if (!again.copyLatestFrame(buf.data(), buf.size()) ||
            !frameLooksRendered(buf.data(), W, H)) {
            fprintf(stderr, "second frame looks empty\n"); return 1;
        }
    }

    printf("voxel_engine smoke OK\n");
    return 0;
}

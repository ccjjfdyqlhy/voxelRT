// Embeddable real-time voxel rendering engine implementation.
//
// This is the thin orchestration layer above the existing renderer (rt_*),
// the sliding-window World and the save/terrain modules. It deliberately
// avoids the game's window, UI, physics, config and main-loop code.

#include "engine/voxel_engine_c.h"

#include "renderer.h"
#include "world.h"
#include "terrain.h"
#include "materials.h"
#include "textures.h"
#include "savegame.h"
#include "water.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

inline int64_t floorDivI(int64_t v, int64_t d) {
    return v >= 0 ? v / d : -(((-v) + d - 1) / d);
}
inline int64_t floorI(double v) {
    return (int64_t)std::floor(v);
}
template <typename T>
inline T clampT(T v, T lo, T hi) { return v < lo ? lo : (v > hi ? hi : v); }

double elapsedMs(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct CamSnapshot {
    double pos[3];
    double target[3];
    float fov_deg;
    float exposure;
    float contrast;
    float day_time;
    float anim_time;
    int quality;
    int animate_time;
    float day_time_speed;
    int cloud_quality;
    float cloud_density;
    float fog_density;
    int tonemap_curve;
    int visible_only;
    int history_reprojection;
    int light_cache;
    float trace_distance;
    int has_camera;
    float zoom;
    int dof_enabled;
    float dof_aperture;
    float dof_focus;
    float motion_blur_shutter;
};

float effectiveTraceDistance(const VoxelEngineConfig& cfg, int quality) {
    float td = cfg.trace_distance > 0.f ? cfg.trace_distance
             : (quality == VOXEL_ENGINE_QUALITY_REALTIME ? 160.f
              : quality == VOXEL_ENGINE_QUALITY_BALANCED ? 192.f : 256.f);
    if (quality == VOXEL_ENGINE_QUALITY_REALTIME && td > 160.f) td = 160.f;
    return clampT(td, 32.f, 2048.f);
}

int effectiveWindow(const VoxelEngineConfig& cfg, int axis) {
    if (cfg.window_chunks_x > 0 && cfg.window_chunks_y > 0 && cfg.window_chunks_z > 0) {
        return axis == 0 ? cfg.window_chunks_x : (axis == 1 ? cfg.window_chunks_y : cfg.window_chunks_z);
    }
    return cfg.render_distance_chunks;
}

void setWorldWindow(World& w, const VoxelEngineConfig& cfg) {
    const int wx = effectiveWindow(cfg, 0);
    const int wy = effectiveWindow(cfg, 1);
    const int wz = effectiveWindow(cfg, 2);
    if (wx == wy && wy == wz) w.setWindowChunks(wx);
    else w.setWindowChunks3(wx, wy, wz);
}

} // namespace

struct VoxelEngine {
    VoxelEngineConfig cfg{};

    // Host-requested state, updatable from any thread.
    mutable std::mutex stateMutex;
    double camPos[3]{0, 0, 0};
    double camTarget[3]{0, 0, 0};
    bool hasCamera = false;
    float fovDeg = 70.f;
    float exposure = 1.15f;
    float contrast = 1.2f;
    float dayTime = 210.f;
    float animTime = 0.f;
    int quality = VOXEL_ENGINE_QUALITY_REALTIME;
    bool animateTime = true;
    float dayTimeSpeed = 0.f;
    int cloudQuality = 2;
    float cloudDensity = 1.f;
    float fogDensity = 0.f;
    int tonemapCurve = VOXEL_ENGINE_TONEMAP_REINHARD;
    bool visibleOnly = true;
    bool historyReprojection = true;
    bool lightCache = true;
    float traceDistance = 160.f;
    float zoom = 1.f;
    bool dofEnabled = false;
    float dofAperture = 0.15f;
    float dofFocus = 0.f;
    float motionBlurShutter = 0.f;

    // Render/scene ownership. Everything below is serialized by opMutex.
    std::mutex opMutex;
    std::unique_ptr<World> world;
    bool sceneLoaded = false;
    int sceneKind = VOXEL_ENGINE_SCENE_PROCEDURAL;
    std::string sceneName;
    int width = 0, height = 0;

    bool prevValid = false;
    double prevPos[3]{0, 0, 0};
    float prevFov = 70.f;
    uint64_t prevRenderVersion = 0;
    int prevQuality = -1;
    bool forceHistoryReset = true;
    // Previous rendered pose for camera motion blur (absolute position, world
    // orientation, effective tanHalfFov).
    bool blurPrevValid = false;
    double blurPrevPos[3]{0, 0, 0};
    float3 blurPrevFwd{0, 0, -1}, blurPrevRight{1, 0, 0}, blurPrevUp{0, 1, 0};
    float blurPrevTanHalf = 0.f;
    unsigned accumFrame = 0;
    unsigned accumSamples = 0;
    unsigned rngFrame = 0;
    float windTime = 0.f;
    Clock::time_point lastFrameClock{};
    bool haveLastFrameClock = false;
    uint64_t frameSerial = 0;
    double lastFrameMs = 0.0;
    double lastWarmupMs = 0.0;

    // Latest completed frame (copy), safe to read under frameMutex.
    std::mutex frameMutex;
    std::vector<unsigned char> latest;
    int latestW = 0, latestH = 0;
    uint64_t latestSerial = 0;
    int lastOutW = 0, lastOutH = 0;
    uint64_t lastOutSerial = 0;

    // Async render thread.
    std::mutex asyncMutex;
    std::thread worker;
    std::atomic<bool> stopFlag{false};
    std::atomic<bool> runningFlag{false};
    VoxelEngineFrameCallback callback = nullptr;
    void* callbackUser = nullptr;
    int asyncMaxFps = 60;

    CamSnapshot snapshotState(bool advanceTime, double dt) {
        CamSnapshot s{};
        std::lock_guard<std::mutex> lk(stateMutex);
        if (advanceTime && dt > 0.0) {
            if (animateTime) animTime += (float)dt;
            if (dayTimeSpeed != 0.f) dayTime += (float)dt * dayTimeSpeed;
        }
        s.pos[0] = camPos[0]; s.pos[1] = camPos[1]; s.pos[2] = camPos[2];
        s.target[0] = camTarget[0]; s.target[1] = camTarget[1]; s.target[2] = camTarget[2];
        const float z = clampT(zoom, 0.05f, 64.f);
        s.zoom = z;
        s.fov_deg = clampT(fovDeg / z, 1.f, 170.f);
        s.has_camera = hasCamera ? 1 : 0;
        s.dof_enabled = dofEnabled ? 1 : 0;
        s.dof_aperture = clampT(dofAperture, 0.f, 8.f);
        s.dof_focus = clampT(dofFocus, 0.f, 10000.f);
        s.motion_blur_shutter = clampT(motionBlurShutter, 0.f, 1.f);
        s.exposure = exposure;
        s.contrast = contrast;
        s.day_time = dayTime;
        s.anim_time = animTime;
        s.quality = quality;
        s.animate_time = animateTime ? 1 : 0;
        s.day_time_speed = dayTimeSpeed;
        s.cloud_quality = cloudQuality;
        s.cloud_density = cloudDensity;
        s.fog_density = fogDensity;
        s.tonemap_curve = tonemapCurve;
        s.visible_only = visibleOnly ? 1 : 0;
        s.history_reprojection = historyReprojection ? 1 : 0;
        s.light_cache = lightCache ? 1 : 0;
        s.trace_distance = traceDistance;
        return s;
    }

    // Recenter the sliding window on an absolute camera position. Smaller
    // motions slide in at most two chunks per frame (same hysteresis as the
    // game); a jump or the first frame snaps directly to the destination.
    void recenterFor(World& w, const double pos[3], bool snap) {
        const int64_t pcx = floorDivI(floorI(pos[0]), CHUNK);
        const int64_t pcy = floorDivI(floorI(pos[1]), CHUNK);
        const int64_t pcz = floorDivI(floorI(pos[2]), CHUNK);
        int mx = clampT(w.winChunksX / 4, 2, 8);
        int my = clampT(w.winChunksY / 4, 2, 8);
        int mz = clampT(w.winChunksZ / 4, 2, 8);
        const bool inside =
            pcx >= w.winCX + mx && pcx < w.winCX + w.winChunksX - mx &&
            pcy >= w.winCY + my && pcy < w.winCY + w.winChunksY - my &&
            pcz >= w.winCZ + mz && pcz < w.winCZ + w.winChunksZ - mz;
        if (inside) return;
        const int64_t tcx = pcx - w.winChunksX / 2;
        const int64_t tcy = pcy - w.winChunksY / 2;
        const int64_t tcz = pcz - w.winChunksZ / 2;
        auto step = [&](int64_t target, int64_t current, int64_t span) -> int64_t {
            if (snap) return target;
            int64_t d = target - current;
            const int64_t maxSlide = 2;
            // A teleport larger than half a window jumps directly instead of
            // crawling through dozens of intermediate windows.
            if (std::llabs(d) > std::max<int64_t>(4, span / 2)) return target;
            if (d > maxSlide) d = maxSlide;
            if (d < -maxSlide) d = -maxSlide;
            return current + d;
        };
        const int64_t ncx = step(tcx, w.winCX, w.winChunksX);
        const int64_t ncy = step(tcy, w.winCY, w.winChunksY);
        const int64_t ncz = step(tcz, w.winCZ, w.winChunksZ);
        if (ncx != w.winCX || ncy != w.winCY || ncz != w.winCZ) {
            w.winCX = ncx; w.winCY = ncy; w.winCZ = ncz;
            w.windowDirty = true;
        }
    }

    // Publish the camera to the World (frustum + visible-set streaming). The
    // caller owns opMutex. Returns false when no scene is loaded.
    bool syncWorldForCamera(const CamSnapshot& s, bool snapRecenter,
                            bool advanceVelocity, double dt,
                            float3& outEye, float3& outFwd, float3& outRight,
                            float3& outUp, float3& outVel) {
        if (!sceneLoaded || !world) return false;
        World& w = *world;
        if (!s.has_camera) return false;
        recenterFor(w, s.pos, snapRecenter);
        const double ox = w.originX(), oy = w.originY(), oz = w.originZ();
        outEye = f3((float)(s.pos[0] - ox), (float)(s.pos[1] - oy), (float)(s.pos[2] - oz));
        float3 tgt = f3((float)(s.target[0] - ox), (float)(s.target[1] - oy),
                        (float)(s.target[2] - oz));
        float3 d = tgt - outEye;
        outFwd = len3(d) > 1e-6f ? norm3(d) : f3(0.f, 0.f, -1.f);
        float3 r = cross3(outFwd, f3(0.f, 1.f, 0.f));
        if (len3(r) < 1e-5f) r = f3(1.f, 0.f, 0.f);
        outRight = norm3(r);
        outUp = norm3(cross3(outRight, outFwd));
        outVel = f3(0.f, 0.f, 0.f);
        if (advanceVelocity && prevValid && dt > 1e-5) {
            outVel = f3((float)((s.pos[0] - prevPos[0]) / dt),
                        (float)((s.pos[1] - prevPos[1]) / dt),
                        (float)((s.pos[2] - prevPos[2]) / dt));
            const float sp = len3(outVel);
            if (!std::isfinite(sp)) outVel = f3(0.f, 0.f, 0.f);
            else if (sp > 512.f) outVel = outVel * (512.f / sp);
        }
        if (w.visibleOnlyLoading() != (s.visible_only != 0))
            w.setVisibleOnlyLoading(s.visible_only != 0);
        w.setViewVelocity(outVel);
        const float tanHalf = std::tan(s.fov_deg * 0.5f * 3.14159265358979f / 180.f);
        w.setViewFrustum(outFwd, tanHalf, (float)width / (float)std::max(1, height));
        w.setViewPosition(outEye);
        const bool lod = cfg.lod_enabled && cfg.far_lod_radius_chunks > 0;
        w.setLOD(lod, cfg.lod_start_chunks, cfg.far_lod_radius_chunks);
        return true;
    }

    CamParams buildCam(const CamSnapshot& s, float3 eye, float3 fwd,
                       float3 right, float3 up, bool forceReset,
                       bool moving, bool& resetHistory) {
        World& w = *world;
        CamParams c{};
        c.pos = eye;
        c.fwd = fwd;
        c.right = right;
        c.up = up;
        c.tanHalfFov = std::tan(s.fov_deg * 0.5f * 3.14159265358979f / 180.f);
        c.aspect = (float)width / (float)std::max(1, height);
        c.exposure = s.exposure;
        c.contrast = s.contrast;
        c.dayTime = s.day_time;
        c.animTime = s.anim_time;
        c.windTime = windTime;
        c.originX = (float)w.originX();
        c.originY = (float)w.originY();
        c.originZ = (float)w.originZ();
        c.width = width;
        c.height = height;
        c.spp = 1;
        c.bounces = 6;
        c.shadows = 1;
        c.gi = 1;
        c.ao = 0;
        c.cloudQuality = s.cloud_quality;
        c.cloudDensity = s.cloud_density;
        c.fogDensity = s.fog_density;
        c.tonemapCurve = s.tonemap_curve;
        c.rngSeed = 123;
        c.frame = ++rngFrame;
        c.reproject = s.history_reprojection ? 1 : 0;
        // Thin-lens DOF (resolved focus distance was prepared by renderLocked)
        // and camera motion blur. The previous pose is attached in renderLocked
        // once the window-local frame for this frame's origin is known.
        if (s.dof_enabled && s.dof_aperture > 0.001f && s.dof_focus > 0.f) {
            c.focusDist = s.dof_focus;
            c.aperture = s.dof_aperture;
        }
        c.shutter = s.motion_blur_shutter;
        c.atmo = AtmoParams{};
        setWaterParams(c, (double)s.anim_time, w.originX(), w.originZ());

        const int q = s.quality;
        if (q == VOXEL_ENGINE_QUALITY_REALTIME) {
            rt_apply_low_spec(c);
            // Keep the host's cloud / quality knobs authoritative.
            c.cloudQuality = s.cloud_quality;
            c.cloudDensity = s.cloud_density;
            c.fogDensity = s.fog_density;
            c.tonemapCurve = s.tonemap_curve;
            c.exposure = s.exposure;
            c.contrast = s.contrast;
            resetHistory = true;
            accumFrame = 0;
            accumSamples = 0;
            return c;
        }

        if (q == VOXEL_ENGINE_QUALITY_QUALITY) {
            c.spp = moving ? 1 : 4;
            c.bounces = 6;
            c.denoise = 1;
            c.denoiseRadius = 4;
        } else { // BALANCED
            c.spp = 1;
            c.bounces = 4;
            c.denoise = 1;
            c.denoiseRadius = 4;
        }

        if (forceReset) {
            resetHistory = true;
            accumFrame = 0;
            accumSamples = 0;
            c.blend = 1.f;
            c.resetHistory = 1;
            c.spp = 1; // first frame after a scene switch: cheap clean replacement
            c.accumSamples = 1.f;
        } else if (moving) {
            // A moving view keeps the reprojected history when enabled, which
            // removes most of the denoiser's motion shimmer.
            accumFrame = 1;
            accumSamples = (unsigned)std::max(1, c.spp);
            c.blend = 1.f;
            c.resetHistory = s.history_reprojection ? 0 : 1;
            resetHistory = s.history_reprojection == 0;
        } else if (s.animate_time || s.day_time_speed != 0.f) {
            ++accumFrame;
            accumSamples = std::min<unsigned>(accumSamples + (unsigned)c.spp, 230u);
            c.blend = (q == VOXEL_ENGINE_QUALITY_QUALITY) ? 0.08f : 0.12f;
            c.resetHistory = 0;
            resetHistory = false;
        } else {
            ++accumFrame;
            accumSamples = std::min<unsigned>(accumSamples + (unsigned)c.spp, 128u);
            c.blend = (float)c.spp / (float)std::max(1u, accumSamples);
            c.resetHistory = 0;
            resetHistory = false;
        }
        c.frame = rngFrame;
        c.accumSamples = (float)accumSamples;
        return c;
    }

    void storeLatestFrame(const CamSnapshot&, int w, int h, uint64_t serial,
                          bool skipReadback) {
        if (skipReadback || rt_gl_active()) {
            std::lock_guard<std::mutex> lk(frameMutex);
            lastOutW = w; lastOutH = h; lastOutSerial = serial;
            return;
        }
        const unsigned char* px = rt_pixels();
        if (!px) return;
        const size_t bytes = (size_t)w * (size_t)h * 4;
        {
            std::lock_guard<std::mutex> lk(frameMutex);
            if (latest.size() != bytes) latest.resize(bytes);
            std::memcpy(latest.data(), px, bytes);
            latestW = w; latestH = h; latestSerial = serial;
            lastOutW = w; lastOutH = h; lastOutSerial = serial;
        }
    }

    // Core render, caller holds opMutex.
    int renderLocked() {
        if (!sceneLoaded || !world || width <= 0 || height <= 0) return 0;
        auto t0 = Clock::now();
        double dt = 0.0;
        if (haveLastFrameClock) {
            dt = std::chrono::duration<double>(t0 - lastFrameClock).count();
            dt = clampT(dt, 0.0, 0.25);
        }
        lastFrameClock = t0;
        haveLastFrameClock = true;

        CamSnapshot s = snapshotState(true, dt);
        World& w = *world;

        float3 eye, fwd, right, up, vel;
        if (!syncWorldForCamera(s, !prevValid, true, dt, eye, fwd, right, up, vel))
            return 0;

        // Wind clock integrates the wind speed (as the game does), so wind
        // changes never make the clouds jump.
        if (dt > 0.0) windTime += (float)dt;

        w.syncGPU(true);
        w.tickFarLOD();

        const uint64_t ver = w.renderVersion();
        const bool camMoved = prevValid &&
            (std::fabs(s.pos[0] - prevPos[0]) > 1e-5 ||
             std::fabs(s.pos[1] - prevPos[1]) > 1e-5 ||
             std::fabs(s.pos[2] - prevPos[2]) > 1e-5 ||
             std::fabs(s.fov_deg - prevFov) > 1e-4);
        const bool hardCut = !prevValid || forceHistoryReset || s.quality != prevQuality;
        const bool sceneChanged = hardCut || ver != prevRenderVersion;
        // Resolve auto-focus before building the camera, using the same CPU
        // center ray the game uses for its focus point.
        if (s.dof_enabled && s.dof_aperture > 0.001f) {
            if (s.dof_focus <= 0.f) {
                Pick pk;
                const float maxDist = effectiveTraceDistance(cfg, s.quality);
                if (worldRaycast(w, eye, fwd, maxDist, pk) && pk.hit)
                    s.dof_focus = clampT(pk.t, 0.5f, 512.f);
                else
                    s.dof_focus = 128.f;
            }
        } else {
            s.dof_focus = 0.f;
        }
        forceHistoryReset = false;

        bool resetHistory = false;
        CamParams cam = buildCam(s, eye, fwd, right, up,
                                 sceneChanged, camMoved, resetHistory);
        // Camera motion blur uses the previous rendered pose, expressed in
        // THIS frame's window-local coordinates (a recenter slides the origin
        // between frames; the absolute pose stays continuous).
        const double jump = prevValid ? std::max({
            std::fabs(s.pos[0] - prevPos[0]),
            std::fabs(s.pos[1] - prevPos[1]),
            std::fabs(s.pos[2] - prevPos[2])}) : 1e9;
        if (cam.shutter > 1e-5f && blurPrevValid && !hardCut && jump < 64.0) {
            cam.prevPos = f3((float)(blurPrevPos[0] - w.originX()),
                             (float)(blurPrevPos[1] - w.originY()),
                             (float)(blurPrevPos[2] - w.originZ()));
            cam.prevFwd = blurPrevFwd;
            cam.prevRight = blurPrevRight;
            cam.prevUp = blurPrevUp;
            cam.prevTanHalfFov = blurPrevTanHalf;
            cam.prevValid = 1;
        } else {
            cam.prevValid = 0;
        }
        const float frameTanHalf = cam.tanHalfFov;
        rt_set_trace_dist(effectiveTraceDistance(cfg, s.quality));
        rt_enable_light_cache(s.light_cache != 0);
        rt_render(cam);

        // Remember this rendered pose for the next frame's motion blur.
        blurPrevValid = true;
        blurPrevPos[0] = s.pos[0]; blurPrevPos[1] = s.pos[1]; blurPrevPos[2] = s.pos[2];
        blurPrevFwd = fwd; blurPrevRight = right; blurPrevUp = up;
        blurPrevTanHalf = frameTanHalf;

        frameSerial++;
        lastFrameMs = elapsedMs(t0);
        storeLatestFrame(s, width, height, frameSerial, false);

        prevValid = true;
        prevPos[0] = s.pos[0]; prevPos[1] = s.pos[1]; prevPos[2] = s.pos[2];
        prevFov = s.fov_deg;
        prevRenderVersion = ver;
        prevQuality = s.quality;
        return 1;
    }

    int warmupLocked(double budgetMs) {
        auto t0 = Clock::now();
        if (!sceneLoaded || !world || width <= 0 || height <= 0) return 1;
        CamSnapshot s = snapshotState(false, 0.0);
        if (!s.has_camera) return 0;
        float3 eye, fwd, right, up, vel;
        if (!syncWorldForCamera(s, true, false, 0.0, eye, fwd, right, up, vel))
            return 0;
        World& w = *world;
        w.syncGPU(true);
        w.tickFarLOD();
        const double budget = std::max(1.0, budgetMs);
        while (w.streamChunkLoads() > 0 && elapsedMs(t0) < budget) {
            w.syncGPU(true);
            w.tickFarLOD();
        }
        lastWarmupMs = elapsedMs(t0);
        return w.streamChunkLoads() == 0 ? 1 : 0;
    }

    std::string defaultSceneCamera(int kind, const char* saveName,
                                   float& outDayTime, bool& haveDayTime) {
        haveDayTime = false;
        if (kind == VOXEL_ENGINE_SCENE_SAVE && saveName) {
            WorldState st{};
            if (save_state_load(st)) {
                const double px = (double)st.winCX * 8.0 + st.px;
                const double py = (double)st.winCY * 8.0 + st.py;
                const double pz = (double)st.winCZ * 8.0 + st.pz;
                const double eyeY = py + 1.7; // Player::EYE
                const float cp = std::cos(st.pitch);
                const double fx = std::sin(st.yaw) * cp;
                const double fy = std::sin(st.pitch);
                const double fz = -std::cos(st.yaw) * cp;
                camPos[0] = px; camPos[1] = eyeY; camPos[2] = pz;
                camTarget[0] = px + fx * 16.0;
                camTarget[1] = eyeY + fy * 16.0;
                camTarget[2] = pz + fz * 16.0;
                outDayTime = (float)st.dayTime;
                haveDayTime = true;
                return "saved player";
            }
        }
        if (kind == VOXEL_ENGINE_SCENE_VOID) {
            camPos[0] = 0.0; camPos[1] = 5.0; camPos[2] = 12.0;
            camTarget[0] = 0.0; camTarget[1] = 1.0; camTarget[2] = 0.0;
            return "void staging";
        }
        if (kind == VOXEL_ENGINE_SCENE_DEMO) {
            camPos[0] = 64.0; camPos[1] = 9.0; camPos[2] = 88.0;
            camTarget[0] = 52.0; camTarget[1] = 1.0; camTarget[2] = 40.0;
            return "demo viewpoint";
        }
        // Procedural: stand a little above the terrain near the origin.
        int top = 0; uint8_t surface = 0; bool water = false;
        terrainLODColumn(64, 88, top, surface, water);
        camPos[0] = 64.0; camPos[1] = (double)(top + 10.0); camPos[2] = 88.0;
        camTarget[0] = 52.0; camTarget[1] = (double)(top + 2.0); camTarget[2] = 40.0;
        return "procedural spawn";
    }

    bool loadSceneLocked(int kind, const char* saveName, std::string& err) {
        if (runningFlag.load()) { err = "stop async rendering before loading a scene"; return false; }

        const std::string savedMetaPath =
            (kind == VOXEL_ENGINE_SCENE_SAVE && saveName) ? (std::string("saves/") + saveName + "/meta.bin") : std::string();
        std::vector<unsigned char> metaBackup;
        bool haveMetaBackup = false;
        if (kind == VOXEL_ENGINE_SCENE_SAVE) {
            if (!saveName || !*saveName) { err = "scene name is empty"; return false; }
            if (!save_scene_exists(saveName)) { err = "save scene does not exist"; return false; }
            FILE* mf = fopen(savedMetaPath.c_str(), "rb");
            if (mf) {
                unsigned char buf[512]; size_t n;
                while ((n = fread(buf, 1, sizeof(buf), mf)) > 0)
                    metaBackup.insert(metaBackup.end(), buf, buf + n);
                fclose(mf);
                haveMetaBackup = true;
            }
            save_set_scene(saveName);
        } else {
            // Keep procedural/void/demo scenes isolated from any save data.
            save_set_scene(".menu");
        }

        int preset = SCENE_PRESET_RANDOM;
        if (kind == VOXEL_ENGINE_SCENE_SAVE && saveName) preset = save_scene_preset(saveName);

        auto nw = std::make_unique<World>();
        nw->init();
        nw->setTerrainEnabled(kind != VOXEL_ENGINE_SCENE_VOID && preset != SCENE_PRESET_VOID);
        setWorldWindow(*nw, cfg);
        nw->setVisibleOnlyLoading(cfg.visible_only_streaming != 0);

        if (kind == VOXEL_ENGINE_SCENE_SAVE && saveName) {
            if (save_world_exists()) {
                save_load_world(*nw);
            } else {
                if (preset == SCENE_PRESET_VOID) nw->setLargeAbs(0, 0, 0, MAT_LIGHT);
                else if (preset == SCENE_PRESET_DEMO) nw->buildDemo();
                save_vol_entities_load(*nw);
                JournalReader jr;
                if (save_journal_begin(jr)) {
                    bool done = false;
                    while (!done) save_journal_step(*nw, jr, (size_t)1 << 20, done);
                }
            }
        } else if (kind == VOXEL_ENGINE_SCENE_DEMO) {
            nw->buildDemo();
        } else if (kind == VOXEL_ENGINE_SCENE_VOID) {
            nw->setLargeAbs(0, 0, 0, MAT_LIGHT);
        }

        if (haveMetaBackup) {
            FILE* mf = fopen(savedMetaPath.c_str(), "wb");
            if (mf) { fwrite(metaBackup.data(), 1, metaBackup.size(), mf); fclose(mf); }
        }

        std::lock_guard<std::mutex> slk(stateMutex);
        world = std::move(nw);
        sceneLoaded = true;
        sceneKind = kind;
        sceneName = saveName ? saveName : "";
        forceHistoryReset = true;
        prevValid = false;
        prevRenderVersion = 0;
        prevQuality = -1;
        blurPrevValid = false;
        accumFrame = accumSamples = 0;
        frameSerial = 0;
        haveLastFrameClock = false;
        windTime = 0.f;
        // Clear any stale latest frame from a previous scene.
        {
            std::lock_guard<std::mutex> flk(frameMutex);
            latest.clear();
            latestW = latestH = 0;
            latestSerial = 0;
            lastOutW = lastOutH = 0;
            lastOutSerial = 0;
        }
        float savedDay = dayTime;
        bool haveSavedDay = false;
        std::string desc = defaultSceneCamera(kind, saveName, savedDay, haveSavedDay);
        hasCamera = true;
        // A save scene carries its own clock; procedural scenes use the config.
        if (haveSavedDay) dayTime = savedDay;
        if (!(fovDeg > 0.f)) fovDeg = 70.f;
        fprintf(stderr, "voxel_engine: scene %d (%s), camera: %s\n",
                kind, sceneName.empty() ? "memory" : sceneName.c_str(), desc.c_str());
        return true;
    }
};

namespace {

bool validConfig(const VoxelEngineConfig& c) {
    if (c.abi_version != 0 && c.abi_version != VOXEL_ENGINE_ABI_VERSION) return false;
    if (c.width < 16 || c.height < 16 || c.width > 4096 || c.height > 2160) return false;
    if (c.render_distance_chunks < 8 || c.render_distance_chunks > 128) return false;
    if (c.window_chunks_x || c.window_chunks_y || c.window_chunks_z) {
        if (c.window_chunks_x <= 0 || c.window_chunks_y <= 0 || c.window_chunks_z <= 0) return false;
        if (c.window_chunks_x > 128 || c.window_chunks_y > 128 || c.window_chunks_z > 128) return false;
    }
    if (c.quality < 0 || c.quality > VOXEL_ENGINE_QUALITY_QUALITY) return false;
    if (c.backend < 0 || c.backend > VOXEL_ENGINE_BACKEND_RT3) return false;
    return true;
}

} // namespace

extern "C" {

VoxelEngineConfig voxel_engine_config_default(void) {
    VoxelEngineConfig c{};
    c.abi_version = VOXEL_ENGINE_ABI_VERSION;
    c.width = 960;
    c.height = 540;
    c.render_distance_chunks = 16;
    c.window_chunks_x = c.window_chunks_y = c.window_chunks_z = 0;
    c.lod_enabled = 1;
    c.lod_start_chunks = 8;
    c.far_lod_radius_chunks = 48;
    c.subdiv_pool_slots = 1 << 16;
    c.backend = VOXEL_ENGINE_BACKEND_DDA;
    c.gpu_mode = 0;
    c.gpu_split = 0.5f;
    c.quality = VOXEL_ENGINE_QUALITY_REALTIME;
    c.visible_only_streaming = 1;
    c.history_reprojection = 1;
    c.light_cache = 1;
    c.trace_distance = 0.f; // automatic by quality (160 / 192 / 256)
    c.fov_deg = 70.f;
    c.exposure = 1.15f;
    c.contrast = 1.2f;
    c.day_time = 210.f;
    c.anim_time = 0.f;
    c.animate_time = 1;
    c.day_time_speed = 0.f;
    c.cloud_quality = 2;
    c.cloud_density = 1.f;
    c.fog_density = 0.f;
    c.tonemap_curve = VOXEL_ENGINE_TONEMAP_REINHARD;
    c.max_fps = 60;
    c.lens_zoom = 1.f;
    c.dof_enabled = 0;
    c.dof_aperture = 0.15f;
    c.dof_focus_distance = 0.f;
    c.motion_blur_shutter = 0.f;
    return c;
}

int voxel_engine_abi_version(void) { return VOXEL_ENGINE_ABI_VERSION; }

VoxelEngine* voxel_engine_create(const VoxelEngineConfig* cfg) {
    if (!cfg) return nullptr;
    VoxelEngineConfig c = *cfg;
    c.abi_version = VOXEL_ENGINE_ABI_VERSION;
    if (!validConfig(c)) {
        fprintf(stderr, "voxel_engine: invalid configuration\n");
        return nullptr;
    }
    try {
        auto* e = new VoxelEngine();
        e->cfg = c;
        e->width = c.width;
        e->height = c.height;
        e->fovDeg = c.fov_deg > 0.f ? c.fov_deg : 70.f;
        e->exposure = c.exposure;
        e->contrast = c.contrast;
        e->dayTime = c.day_time;
        e->animTime = c.anim_time;
        e->quality = c.quality;
        e->animateTime = c.animate_time != 0;
        e->dayTimeSpeed = c.day_time_speed;
        e->cloudQuality = c.cloud_quality;
        e->cloudDensity = c.cloud_density;
        e->fogDensity = c.fog_density;
        e->tonemapCurve = c.tonemap_curve;
        e->visibleOnly = c.visible_only_streaming != 0;
        e->historyReprojection = c.history_reprojection != 0;
        e->lightCache = c.light_cache != 0;
        e->traceDistance = c.trace_distance;
        e->cfg.trace_distance = c.trace_distance;
        e->zoom = clampT(c.lens_zoom > 0.f ? c.lens_zoom : 1.f, 0.05f, 64.f);
        e->dofEnabled = c.dof_enabled != 0;
        e->dofAperture = clampT(c.dof_aperture, 0.f, 8.f);
        e->dofFocus = clampT(c.dof_focus_distance, 0.f, 10000.f);
        e->motionBlurShutter = clampT(c.motion_blur_shutter, 0.f, 1.f);
        e->asyncMaxFps = c.max_fps;

        materials_load();
        rt_set_backend(c.backend);
        rt_apply_gpu_config(c.gpu_mode, c.gpu_split);
        rt_set_pool_slots(c.subdiv_pool_slots);
        rt_set_trace_dist(effectiveTraceDistance(c, c.quality));
        if (!rt_init(c.width, c.height)) {
            fprintf(stderr, "voxel_engine: rt_init failed\n");
            delete e;
            return nullptr;
        }
        // Must run after rt_init: disabling the cache frees per-device
        // buffers and would otherwise touch the not-yet-configured device.
        rt_enable_light_cache(e->lightCache);
        rt_set_pass_timing(std::getenv("VOXELRT_PASS_TIMING") != nullptr);
        tex_load_all();
        tex_upload_gpu();
        return e;
    } catch (...) {
        fprintf(stderr, "voxel_engine: exception during create\n");
        return nullptr;
    }
}

void voxel_engine_destroy(VoxelEngine* e) {
    if (!e) return;
    voxel_engine_stop_async(e);
    {
        std::lock_guard<std::mutex> lk(e->opMutex);
        e->world.reset();
        e->sceneLoaded = false;
        rt_shutdown();
    }
    delete e;
}

int voxel_engine_load_scene(VoxelEngine* e, int kind, const char* scene_name) {
    if (!e) return 0;
    if (kind < VOXEL_ENGINE_SCENE_PROCEDURAL || kind > VOXEL_ENGINE_SCENE_SAVE) return 0;
    try {
        std::lock_guard<std::mutex> lk(e->opMutex);
        std::string err;
        if (!e->loadSceneLocked(kind, scene_name, err)) {
            fprintf(stderr, "voxel_engine: load_scene failed: %s\n", err.c_str());
            return 0;
        }
        return 1;
    } catch (...) {
        fprintf(stderr, "voxel_engine: exception during load_scene\n");
        return 0;
    }
}

void voxel_engine_set_camera_lookat(VoxelEngine* e, double px, double py, double pz,
                                    double tx, double ty, double tz, float fov_deg) {
    if (!e) return;
    std::lock_guard<std::mutex> lk(e->stateMutex);
    e->camPos[0] = px; e->camPos[1] = py; e->camPos[2] = pz;
    e->camTarget[0] = tx; e->camTarget[1] = ty; e->camTarget[2] = tz;
    e->hasCamera = true;
    if (fov_deg > 0.f) e->fovDeg = fov_deg;
}

void voxel_engine_set_camera_yaw_pitch(VoxelEngine* e, double px, double py, double pz,
                                       float yaw_rad, float pitch_rad, float fov_deg) {
    if (!e) return;
    const double cp = std::cos(pitch_rad);
    const double fx = std::sin(yaw_rad) * cp;
    const double fy = std::sin(pitch_rad);
    const double fz = -std::cos(yaw_rad) * cp;
    voxel_engine_set_camera_lookat(e, px, py, pz,
                                   px + fx * 16.0, py + fy * 16.0, pz + fz * 16.0,
                                   fov_deg);
}

void voxel_engine_get_camera(VoxelEngine* e, double* pos_xyz, double* target_xyz,
                             float* fov_deg) {
    if (!e) return;
    std::lock_guard<std::mutex> lk(e->stateMutex);
    if (pos_xyz) { pos_xyz[0] = e->camPos[0]; pos_xyz[1] = e->camPos[1]; pos_xyz[2] = e->camPos[2]; }
    if (target_xyz) { target_xyz[0] = e->camTarget[0]; target_xyz[1] = e->camTarget[1]; target_xyz[2] = e->camTarget[2]; }
    if (fov_deg) *fov_deg = e->fovDeg;
}

void voxel_engine_set_fov(VoxelEngine* e, float fov_deg) {
    if (!e || !(fov_deg > 1.f && fov_deg < 170.f)) return;
    std::lock_guard<std::mutex> lk(e->stateMutex);
    e->fovDeg = fov_deg;
}

void voxel_engine_set_time(VoxelEngine* e, float day_time, float anim_time) {
    if (!e) return;
    std::lock_guard<std::mutex> lk(e->stateMutex);
    e->dayTime = day_time;
    e->animTime = anim_time;
}

void voxel_engine_set_animate_time(VoxelEngine* e, int on, float day_time_speed) {
    if (!e) return;
    std::lock_guard<std::mutex> lk(e->stateMutex);
    e->animateTime = on != 0;
    e->dayTimeSpeed = day_time_speed;
}

void voxel_engine_set_exposure(VoxelEngine* e, float exposure, float contrast) {
    if (!e) return;
    std::lock_guard<std::mutex> lk(e->stateMutex);
    e->exposure = exposure;
    e->contrast = contrast;
}

void voxel_engine_set_quality(VoxelEngine* e, int quality) {
    if (!e || quality < 0 || quality > VOXEL_ENGINE_QUALITY_QUALITY) return;
    std::lock_guard<std::mutex> lk(e->stateMutex);
    e->quality = quality;
}

void voxel_engine_set_visible_only_streaming(VoxelEngine* e, int on) {
    if (!e) return;
    std::lock_guard<std::mutex> lk(e->stateMutex);
    e->visibleOnly = on != 0;
}

void voxel_engine_set_atmosphere(VoxelEngine* e, int cloud_quality,
                                 float cloud_density, float fog_density) {
    if (!e) return;
    std::lock_guard<std::mutex> lk(e->stateMutex);
    e->cloudQuality = clampT(cloud_quality, 0, 2);
    e->cloudDensity = std::max(0.f, cloud_density);
    e->fogDensity = std::max(0.f, fog_density);
}

void voxel_engine_set_zoom(VoxelEngine* e, float zoom) {
    if (!e || !std::isfinite(zoom)) return;
    std::lock_guard<std::mutex> lk(e->stateMutex);
    e->zoom = clampT(zoom, 0.05f, 64.f);
}

void voxel_engine_set_lens(VoxelEngine* e, int dof_enabled, float aperture,
                           float focus_distance) {
    if (!e) return;
    std::lock_guard<std::mutex> lk(e->stateMutex);
    e->dofEnabled = dof_enabled != 0;
    if (std::isfinite(aperture)) e->dofAperture = clampT(aperture, 0.f, 8.f);
    if (std::isfinite(focus_distance))
        e->dofFocus = clampT(focus_distance, 0.f, 10000.f);
}

void voxel_engine_set_motion_blur(VoxelEngine* e, float shutter) {
    if (!e || !std::isfinite(shutter)) return;
    std::lock_guard<std::mutex> lk(e->stateMutex);
    e->motionBlurShutter = clampT(shutter, 0.f, 1.f);
}

void voxel_engine_get_lens(VoxelEngine* e, float* out_zoom, int* out_dof_enabled,
                           float* out_aperture, float* out_focus_distance,
                           float* out_shutter) {
    if (!e) return;
    std::lock_guard<std::mutex> lk(e->stateMutex);
    if (out_zoom) *out_zoom = e->zoom;
    if (out_dof_enabled) *out_dof_enabled = e->dofEnabled ? 1 : 0;
    if (out_aperture) *out_aperture = e->dofAperture;
    if (out_focus_distance) *out_focus_distance = e->dofFocus;
    if (out_shutter) *out_shutter = e->motionBlurShutter;
}

int voxel_engine_render(VoxelEngine* e) {
    if (!e) return 0;
    try {
        std::lock_guard<std::mutex> lk(e->opMutex);
        if (e->runningFlag.load()) return 0; // async owns the renderer
        return e->renderLocked();
    } catch (...) {
        fprintf(stderr, "voxel_engine: exception during render\n");
        return 0;
    }
}

int voxel_engine_warmup(VoxelEngine* e, double budget_ms) {
    if (!e) return 0;
    try {
        std::lock_guard<std::mutex> lk(e->opMutex);
        if (e->runningFlag.load()) return 0;
        return e->warmupLocked(budget_ms);
    } catch (...) {
        return 0;
    }
}

const unsigned char* voxel_engine_frame_rgba(VoxelEngine* e) {
    if (!e) return nullptr;
    std::lock_guard<std::mutex> lk(e->frameMutex);
    return e->latest.empty() ? nullptr : e->latest.data();
}

const float* voxel_engine_depth(VoxelEngine* e) {
    if (!e) return nullptr;
    // Depth is only valid in synchronous mode; callers that need it use the
    // renderer directly. Exposed for completeness.
    return rt_depth();
}

int voxel_engine_width(VoxelEngine* e) { return e ? e->width : 0; }
int voxel_engine_height(VoxelEngine* e) { return e ? e->height : 0; }

uint64_t voxel_engine_frame_serial(VoxelEngine* e) { return e ? e->frameSerial : 0; }
double voxel_engine_last_frame_ms(VoxelEngine* e) { return e ? e->lastFrameMs : 0.0; }

int voxel_engine_resize(VoxelEngine* e, int width, int height) {
    if (!e || width < 16 || height < 16 || width > 4096 || height > 2160) return 0;
    if (e->runningFlag.load()) return 0;
    try {
        std::lock_guard<std::mutex> lk(e->opMutex);
        if (width == e->width && height == e->height) return 1;
        if (!rt_resize(width, height)) return 0;
        e->width = width;
        e->height = height;
        e->cfg.width = width;
        e->cfg.height = height;
        e->forceHistoryReset = true;
        e->prevValid = false;
        {
            std::lock_guard<std::mutex> flk(e->frameMutex);
            e->latest.clear();
            e->latestW = e->latestH = 0;
            e->lastOutW = e->lastOutH = 0;
        }
        return 1;
    } catch (...) {
        return 0;
    }
}

int voxel_engine_start_async(VoxelEngine* e, VoxelEngineFrameCallback callback,
                             void* user, int max_fps) {
    if (!e || !callback) return 0;
    std::lock_guard<std::mutex> alk(e->asyncMutex);
    if (e->runningFlag.load()) return 0;
    e->callback = callback;
    e->callbackUser = user;
    e->asyncMaxFps = max_fps > 0 ? max_fps : e->cfg.max_fps;
    e->stopFlag.store(false);
    if (e->worker.joinable()) e->worker.join();
    e->runningFlag.store(true);
    e->worker = std::thread([e]() {
        using namespace std::chrono;
        const double fps = e->asyncMaxFps > 0 ? (double)e->asyncMaxFps : 0.0;
        const auto framePeriod = fps > 0.0
            ? duration_cast<Clock::duration>(duration<double>(1.0 / fps))
            : Clock::duration::zero();
        auto next = Clock::now();
        while (!e->stopFlag.load()) {
            int ok = 0;
            int w = 0, h = 0;
            uint64_t serial = 0;
            double ts = 0.0;
            try {
                std::lock_guard<std::mutex> lk(e->opMutex);
                ok = e->renderLocked();
                if (ok) {
                    std::lock_guard<std::mutex> flk(e->frameMutex);
                    w = e->lastOutW; h = e->lastOutH;
                    serial = e->lastOutSerial;
                    ts = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
                }
            } catch (...) {
                ok = 0;
            }
            if (ok) {
                const unsigned char* px = nullptr;
                {
                    std::lock_guard<std::mutex> flk(e->frameMutex);
                    if (!e->latest.empty()) px = e->latest.data();
                }
                if (px) e->callback(e->callbackUser, px, w, h, serial, ts);
            }
            if (framePeriod > Clock::duration::zero()) {
                next += framePeriod;
                auto now = Clock::now();
                if (next < now) next = now;
                std::this_thread::sleep_until(next);
            } else if (!ok) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        e->runningFlag.store(false);
    });
    return 1;
}

void voxel_engine_stop_async(VoxelEngine* e) {
    if (!e) return;
    std::lock_guard<std::mutex> alk(e->asyncMutex);
    e->stopFlag.store(true);
    if (e->worker.joinable()) {
        if (e->worker.get_id() == std::this_thread::get_id())
            e->worker.detach(); // called from inside the callback
        else
            e->worker.join();
    }
    e->runningFlag.store(false);
}

size_t voxel_engine_copy_latest_frame(VoxelEngine* e, unsigned char* dst,
                                      size_t capacity, int* out_width,
                                      int* out_height, uint64_t* out_serial) {
    if (!e || !dst) return 0;
    std::lock_guard<std::mutex> lk(e->frameMutex);
    if (e->latest.empty()) return 0;
    const size_t bytes = e->latest.size();
    if (capacity < bytes) return 0;
    std::memcpy(dst, e->latest.data(), bytes);
    if (out_width) *out_width = e->latestW;
    if (out_height) *out_height = e->latestH;
    if (out_serial) *out_serial = e->latestSerial;
    return bytes;
}

int voxel_engine_set_block(VoxelEngine* e, int64_t x, int64_t y, int64_t z,
                           int material_id) {
    if (!e || material_id < 0 || material_id > 255) return 0;
    try {
        std::lock_guard<std::mutex> lk(e->opMutex);
        if (!e->sceneLoaded || !e->world) return 0;
        const bool ok = e->world->setLargeAbs(x, y, z, (uint8_t)material_id);
        if (ok) {
            // World::setLargeAbs already invalidates cached light probes when
            // an emissive block appears, vanishes or changes.
            e->forceHistoryReset = true;
        }
        return ok ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

int voxel_engine_material_id(const char* name) {
    if (!name || !*name) return 0;
    return (int)matIdByName(name);
}

int voxel_engine_material_count(void) { return materialCount(); }

const char* voxel_engine_material_name(int material_id) {
    if (material_id < 0 || material_id > 255) return "";
    const MaterialDef* d = matDef((uint8_t)material_id);
    return d ? d->name : "";
}

void voxel_engine_get_stats(VoxelEngine* e, VoxelEngineStats* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    if (!e) return;
    std::lock_guard<std::mutex> lk(e->opMutex);
    out->width = e->width;
    out->height = e->height;
    out->frame_serial = e->frameSerial;
    out->last_frame_ms = e->lastFrameMs;
    out->last_warmup_ms = e->lastWarmupMs;
    out->backend = rt_backend();
    out->scene_kind = e->sceneKind;
    if (e->world) {
        out->loaded_chunks = (int)e->world->cache().size();
        out->stream_queue = e->world->streamChunkLoads();
        out->deferred_chunks = e->world->deferredChunkLoads();
        out->render_version = e->world->renderVersion();
    }
    RtPassTimes pt = rt_pass_times();
    out->pass_trace_ms = pt.trace;
    out->pass_history_ms = pt.history;
    out->pass_denoise_ms = pt.denoise;
    out->pass_present_ms = pt.present;
    out->passes_valid = pt.frames > 0 ? 1 : 0;
}

const char* voxel_engine_backend_name(VoxelEngine* e) {
    return rt_backend_name(e ? rt_backend() : RT_BACKEND_DDA);
}

int voxel_engine_register_gl_buffers(VoxelEngine* e, unsigned color_buffer,
                                     unsigned depth_buffer) {
    if (!e) return 0;
    if (e->runningFlag.load()) return 0;
    std::lock_guard<std::mutex> lk(e->opMutex);
    const bool ok = rt_gl_register_buffers(color_buffer, depth_buffer);
    return ok ? 1 : 0;
}

void voxel_engine_unregister_gl_buffers(VoxelEngine* e) {
    if (!e) return;
    std::lock_guard<std::mutex> lk(e->opMutex);
    rt_gl_unregister_buffers();
}

int voxel_engine_gl_active(VoxelEngine* e) {
    return (e && rt_gl_active()) ? 1 : 0;
}

} // extern "C"

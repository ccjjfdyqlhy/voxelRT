#pragma once
// C++ convenience wrapper around the stable C ABI (voxel_engine_c.h).
// Header-only: link libvoxel_engine and include this file.

#include "voxel_engine_c.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>

namespace voxelrt {

using EngineConfig = VoxelEngineConfig;
using EngineStats  = VoxelEngineStats;

inline EngineConfig defaultConfig() { return voxel_engine_config_default(); }

class Engine {
public:
    Engine() = default;
    ~Engine() { destroy(); }

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    Engine(Engine&& other) noexcept : handle_(other.handle_) {
        other.handle_ = nullptr;
    }
    Engine& operator=(Engine&& other) noexcept {
        if (this != &other) {
            destroy();
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    static Engine create(const EngineConfig& cfg) {
        Engine e;
        e.handle_ = voxel_engine_create(&cfg);
        return e;
    }

    explicit operator bool() const { return handle_ != nullptr; }
    VoxelEngine* handle() const { return handle_; }

    void destroy() {
        if (handle_) {
            voxel_engine_destroy(handle_);
            handle_ = nullptr;
        }
    }

    bool loadScene(int kind, const char* scene_name = nullptr) {
        return handle_ && voxel_engine_load_scene(handle_, kind, scene_name) != 0;
    }
    bool loadScene(const std::string& scene_name) {
        return loadScene(VOXEL_ENGINE_SCENE_SAVE, scene_name.c_str());
    }

    void setCameraLookAt(double px, double py, double pz,
                         double tx, double ty, double tz, float fov_deg = 0.f) {
        if (handle_)
            voxel_engine_set_camera_lookat(handle_, px, py, pz, tx, ty, tz, fov_deg);
    }
    void setCameraYawPitch(double px, double py, double pz,
                           float yaw_rad, float pitch_rad, float fov_deg = 0.f) {
        if (handle_)
            voxel_engine_set_camera_yaw_pitch(handle_, px, py, pz, yaw_rad, pitch_rad, fov_deg);
    }
    void getCamera(double pos[3], double target[3], float* fov_deg = nullptr) const {
        if (handle_)
            voxel_engine_get_camera(handle_, pos, target, fov_deg);
    }
    void setFov(float fov_deg) {
        if (handle_) voxel_engine_set_fov(handle_, fov_deg);
    }
    void setTime(float day_time, float anim_time) {
        if (handle_) voxel_engine_set_time(handle_, day_time, anim_time);
    }
    void setAnimateTime(bool on, float day_time_speed = 0.f) {
        if (handle_) voxel_engine_set_animate_time(handle_, on ? 1 : 0, day_time_speed);
    }
    void setExposure(float exposure, float contrast = 1.f) {
        if (handle_) voxel_engine_set_exposure(handle_, exposure, contrast);
    }
    void setQuality(int quality) {
        if (handle_) voxel_engine_set_quality(handle_, quality);
    }
    void setVisibleOnlyStreaming(bool on) {
        if (handle_) voxel_engine_set_visible_only_streaming(handle_, on ? 1 : 0);
    }
    void setAtmosphere(int cloud_quality, float cloud_density, float fog_density) {
        if (handle_)
            voxel_engine_set_atmosphere(handle_, cloud_quality, cloud_density, fog_density);
    }
    void setZoom(float zoom) {
        if (handle_) voxel_engine_set_zoom(handle_, zoom);
    }
    void setLens(bool dof_enabled, float aperture, float focus_distance = 0.f) {
        if (handle_)
            voxel_engine_set_lens(handle_, dof_enabled ? 1 : 0, aperture, focus_distance);
    }
    void setMotionBlur(float shutter) {
        if (handle_) voxel_engine_set_motion_blur(handle_, shutter);
    }
    void getLens(float* zoom, int* dof_enabled, float* aperture,
                 float* focus_distance, float* shutter) const {
        if (handle_)
            voxel_engine_get_lens(handle_, zoom, dof_enabled, aperture,
                                  focus_distance, shutter);
    }

    bool render() {
        return handle_ && voxel_engine_render(handle_) != 0;
    }
    bool warmup(double budget_ms = 500.0) {
        return handle_ && voxel_engine_warmup(handle_, budget_ms) != 0;
    }

    const unsigned char* rgba() const {
        return handle_ ? voxel_engine_frame_rgba(handle_) : nullptr;
    }
    const float* depth() const {
        return handle_ ? voxel_engine_depth(handle_) : nullptr;
    }
    int width() const { return handle_ ? voxel_engine_width(handle_) : 0; }
    int height() const { return handle_ ? voxel_engine_height(handle_) : 0; }
    uint64_t frameSerial() const {
        return handle_ ? voxel_engine_frame_serial(handle_) : 0;
    }
    double lastFrameMs() const {
        return handle_ ? voxel_engine_last_frame_ms(handle_) : 0.0;
    }
    bool resize(int width, int height) {
        return handle_ && voxel_engine_resize(handle_, width, height) != 0;
    }

    bool startAsync(VoxelEngineFrameCallback cb, void* user,
                    int max_fps = 60) {
        return handle_ && voxel_engine_start_async(handle_, cb, user, max_fps) != 0;
    }
    // std::function wrapper: the callback is copied into the engine and called
    // on the render thread. `fn(rgba, width, height, serial, seconds)`.
    bool startAsync(std::function<void(const unsigned char*, int, int, uint64_t, double)> fn,
                    int max_fps = 60) {
        if (!handle_) return false;
        callback_ = std::make_unique<CallbackHolder>(std::move(fn));
        return voxel_engine_start_async(handle_, &Engine::trampoline, callback_.get(), max_fps) != 0;
    }
    void stopAsync() {
        if (handle_) voxel_engine_stop_async(handle_);
    }
    size_t copyLatestFrame(unsigned char* dst, size_t capacity,
                           int* out_width = nullptr, int* out_height = nullptr,
                           uint64_t* out_serial = nullptr) const {
        return handle_ ? voxel_engine_copy_latest_frame(handle_, dst, capacity,
                                                        out_width, out_height,
                                                        out_serial)
                       : 0;
    }

    bool setBlock(int64_t x, int64_t y, int64_t z, int material_id) {
        return handle_ && voxel_engine_set_block(handle_, x, y, z, material_id) != 0;
    }
    static int materialId(const char* name) {
        return voxel_engine_material_id(name);
    }
    static int materialCount() { return voxel_engine_material_count(); }
    static const char* materialName(int id) {
        return voxel_engine_material_name(id);
    }

    EngineStats stats() const {
        EngineStats s{};
        if (handle_) voxel_engine_get_stats(handle_, &s);
        return s;
    }
    const char* backendName() const {
        return handle_ ? voxel_engine_backend_name(handle_) : "";
    }
    bool registerGlBuffers(unsigned color, unsigned depth) {
        return handle_ && voxel_engine_register_gl_buffers(handle_, color, depth) != 0;
    }
    void unregisterGlBuffers() {
        if (handle_) voxel_engine_unregister_gl_buffers(handle_);
    }
    bool glActive() const {
        return handle_ && voxel_engine_gl_active(handle_) != 0;
    }

private:
    struct CallbackHolder {
        explicit CallbackHolder(std::function<void(const unsigned char*, int, int, uint64_t, double)> f)
            : fn(std::move(f)) {}
        std::function<void(const unsigned char*, int, int, uint64_t, double)> fn;
    };
    static void trampoline(void* user, const unsigned char* rgba,
                           int w, int h, uint64_t serial, double ts) {
        auto* holder = static_cast<CallbackHolder*>(user);
        if (holder && holder->fn) holder->fn(rgba, w, h, serial, ts);
    }

    VoxelEngine* handle_ = nullptr;
    std::unique_ptr<CallbackHolder> callback_;
};

} // namespace voxelrt

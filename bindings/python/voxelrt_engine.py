"""Dependency-free ctypes binding for libvoxel_engine.

The engine renders an off-screen real-time RGBA frame stream; a host (pygame,
tkinter, Qt, a web canvas bridge, ...) only displays the frames. One engine per
process. Set VOXELRT_ENGINE_LIB to the built shared library if it is not in
``build/`` or next to this file.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import threading
from pathlib import Path

# ---- C ABI enums ---------------------------------------------------------
SCENE_PROCEDURAL = 0
SCENE_VOID = 1
SCENE_DEMO = 2
SCENE_SAVE = 3

QUALITY_REALTIME = 0
QUALITY_BALANCED = 1
QUALITY_QUALITY = 2

BACKEND_DDA = 0
BACKEND_OPTIX = 1
BACKEND_RT3 = 2

TONEMAP_REINHARD = 0
TONEMAP_ACES = 1
TONEMAP_AGX = 2

ABI_VERSION = 2


class EngineConfig(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_int),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("render_distance_chunks", ctypes.c_int),
        ("window_chunks_x", ctypes.c_int),
        ("window_chunks_y", ctypes.c_int),
        ("window_chunks_z", ctypes.c_int),
        ("lod_enabled", ctypes.c_int),
        ("lod_start_chunks", ctypes.c_int),
        ("far_lod_radius_chunks", ctypes.c_int),
        ("subdiv_pool_slots", ctypes.c_int),
        ("backend", ctypes.c_int),
        ("gpu_mode", ctypes.c_int),
        ("gpu_split", ctypes.c_float),
        ("quality", ctypes.c_int),
        ("visible_only_streaming", ctypes.c_int),
        ("history_reprojection", ctypes.c_int),
        ("light_cache", ctypes.c_int),
        ("trace_distance", ctypes.c_float),
        ("fov_deg", ctypes.c_float),
        ("exposure", ctypes.c_float),
        ("contrast", ctypes.c_float),
        ("day_time", ctypes.c_float),
        ("anim_time", ctypes.c_float),
        ("animate_time", ctypes.c_int),
        ("day_time_speed", ctypes.c_float),
        ("cloud_quality", ctypes.c_int),
        ("cloud_density", ctypes.c_float),
        ("fog_density", ctypes.c_float),
        ("tonemap_curve", ctypes.c_int),
        ("max_fps", ctypes.c_int),
        ("lens_zoom", ctypes.c_float),
        ("dof_enabled", ctypes.c_int),
        ("dof_aperture", ctypes.c_float),
        ("dof_focus_distance", ctypes.c_float),
        ("motion_blur_shutter", ctypes.c_float),
    ]


class EngineStats(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("frame_serial", ctypes.c_uint64),
        ("last_frame_ms", ctypes.c_double),
        ("last_warmup_ms", ctypes.c_double),
        ("backend", ctypes.c_int),
        ("scene_kind", ctypes.c_int),
        ("loaded_chunks", ctypes.c_int),
        ("stream_queue", ctypes.c_size_t),
        ("deferred_chunks", ctypes.c_size_t),
        ("render_version", ctypes.c_uint64),
        ("pass_trace_ms", ctypes.c_double),
        ("pass_history_ms", ctypes.c_double),
        ("pass_denoise_ms", ctypes.c_double),
        ("pass_present_ms", ctypes.c_double),
        ("passes_valid", ctypes.c_int),
    ]


FRAME_CALLBACK = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_ubyte),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_uint64,
    ctypes.c_double,
)


def _find_library() -> str:
    env = os.environ.get("VOXELRT_ENGINE_LIB")
    if env:
        return env
    here = Path(__file__).resolve()
    candidates = [
        here.parent / "libvoxel_engine.so",
        here.parents[2] / "build" / "libvoxel_engine.so",
        Path.cwd() / "build" / "libvoxel_engine.so",
        Path.cwd() / "libvoxel_engine.so",
        Path.cwd() / "libvoxel_engine.dylib",
        Path.cwd() / "voxel_engine.dll",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    found = ctypes.util.find_library("voxel_engine")
    if found:
        return found
    raise OSError("libvoxel_engine not found; build it or set VOXELRT_ENGINE_LIB")


_lib = None


def _bind():
    global _lib
    if _lib is not None:
        return _lib
    lib = ctypes.CDLL(_find_library())
    lib.voxel_engine_config_default.restype = EngineConfig
    lib.voxel_engine_config_default.argtypes = []
    lib.voxel_engine_abi_version.restype = ctypes.c_int
    lib.voxel_engine_abi_version.argtypes = []
    lib.voxel_engine_create.restype = ctypes.c_void_p
    lib.voxel_engine_create.argtypes = [ctypes.POINTER(EngineConfig)]
    lib.voxel_engine_destroy.restype = None
    lib.voxel_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.voxel_engine_load_scene.restype = ctypes.c_int
    lib.voxel_engine_load_scene.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p]
    lib.voxel_engine_set_camera_lookat.restype = None
    lib.voxel_engine_set_camera_lookat.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_float]
    lib.voxel_engine_set_camera_yaw_pitch.restype = None
    lib.voxel_engine_set_camera_yaw_pitch.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_float, ctypes.c_float, ctypes.c_float]
    lib.voxel_engine_get_camera.restype = None
    lib.voxel_engine_get_camera.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_float)]
    lib.voxel_engine_set_fov.restype = None
    lib.voxel_engine_set_fov.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.voxel_engine_set_time.restype = None
    lib.voxel_engine_set_time.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
    lib.voxel_engine_set_animate_time.restype = None
    lib.voxel_engine_set_animate_time.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
    lib.voxel_engine_set_exposure.restype = None
    lib.voxel_engine_set_exposure.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
    lib.voxel_engine_set_quality.restype = None
    lib.voxel_engine_set_quality.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.voxel_engine_set_visible_only_streaming.restype = None
    lib.voxel_engine_set_visible_only_streaming.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.voxel_engine_set_atmosphere.restype = None
    lib.voxel_engine_set_atmosphere.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.voxel_engine_set_zoom.restype = None
    lib.voxel_engine_set_zoom.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.voxel_engine_set_lens.restype = None
    lib.voxel_engine_set_lens.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.voxel_engine_set_motion_blur.restype = None
    lib.voxel_engine_set_motion_blur.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.voxel_engine_get_lens.restype = None
    lib.voxel_engine_get_lens.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float)]
    lib.voxel_engine_render.restype = ctypes.c_int
    lib.voxel_engine_render.argtypes = [ctypes.c_void_p]
    lib.voxel_engine_warmup.restype = ctypes.c_int
    lib.voxel_engine_warmup.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.voxel_engine_frame_rgba.restype = ctypes.POINTER(ctypes.c_ubyte)
    lib.voxel_engine_frame_rgba.argtypes = [ctypes.c_void_p]
    lib.voxel_engine_width.restype = ctypes.c_int
    lib.voxel_engine_width.argtypes = [ctypes.c_void_p]
    lib.voxel_engine_height.restype = ctypes.c_int
    lib.voxel_engine_height.argtypes = [ctypes.c_void_p]
    lib.voxel_engine_frame_serial.restype = ctypes.c_uint64
    lib.voxel_engine_frame_serial.argtypes = [ctypes.c_void_p]
    lib.voxel_engine_last_frame_ms.restype = ctypes.c_double
    lib.voxel_engine_last_frame_ms.argtypes = [ctypes.c_void_p]
    lib.voxel_engine_resize.restype = ctypes.c_int
    lib.voxel_engine_resize.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.voxel_engine_start_async.restype = ctypes.c_int
    lib.voxel_engine_start_async.argtypes = [
        ctypes.c_void_p, FRAME_CALLBACK, ctypes.c_void_p, ctypes.c_int]
    lib.voxel_engine_stop_async.restype = None
    lib.voxel_engine_stop_async.argtypes = [ctypes.c_void_p]
    lib.voxel_engine_copy_latest_frame.restype = ctypes.c_size_t
    lib.voxel_engine_copy_latest_frame.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64)]
    lib.voxel_engine_set_block.restype = ctypes.c_int
    lib.voxel_engine_set_block.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
    lib.voxel_engine_material_id.restype = ctypes.c_int
    lib.voxel_engine_material_id.argtypes = [ctypes.c_char_p]
    lib.voxel_engine_material_count.restype = ctypes.c_int
    lib.voxel_engine_material_count.argtypes = []
    lib.voxel_engine_material_name.restype = ctypes.c_char_p
    lib.voxel_engine_material_name.argtypes = [ctypes.c_int]
    lib.voxel_engine_get_stats.restype = None
    lib.voxel_engine_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(EngineStats)]
    lib.voxel_engine_backend_name.restype = ctypes.c_char_p
    lib.voxel_engine_backend_name.argtypes = [ctypes.c_void_p]
    lib.voxel_engine_register_gl_buffers.restype = ctypes.c_int
    lib.voxel_engine_register_gl_buffers.argtypes = [
        ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint]
    lib.voxel_engine_unregister_gl_buffers.restype = None
    lib.voxel_engine_unregister_gl_buffers.argtypes = [ctypes.c_void_p]
    lib.voxel_engine_gl_active.restype = ctypes.c_int
    lib.voxel_engine_gl_active.argtypes = [ctypes.c_void_p]
    _lib = lib
    return lib


def default_config() -> EngineConfig:
    return _bind().voxel_engine_config_default()


class Engine:
    """Owns one native VoxelEngine instance."""

    def __init__(self, config: EngineConfig | None = None):
        self._lib = _bind()
        cfg = config if config is not None else default_config()
        self._handle = self._lib.voxel_engine_create(ctypes.byref(cfg))
        if not self._handle:
            raise RuntimeError("voxel_engine_create failed (see stderr)")
        self._width = int(cfg.width)
        self._height = int(cfg.height)
        self._frame_lock = threading.Lock()
        self._latest = None  # (bytes, w, h, serial)
        self._callback = None

    @property
    def valid(self) -> bool:
        return bool(self._handle)

    def close(self):
        if self._handle:
            self.stop_async()
            self._lib.voxel_engine_destroy(self._handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ---- scene / camera --------------------------------------------------
    def load_scene(self, kind: int = SCENE_DEMO, name: str | None = None) -> bool:
        name_b = name.encode("utf-8") if name else None
        return bool(self._lib.voxel_engine_load_scene(self._handle, kind, name_b))

    def set_camera_lookat(self, px, py, pz, tx, ty, tz, fov_deg: float = 0.0):
        self._lib.voxel_engine_set_camera_lookat(
            self._handle, float(px), float(py), float(pz),
            float(tx), float(ty), float(tz), float(fov_deg))

    def set_camera_yaw_pitch(self, px, py, pz, yaw, pitch, fov_deg: float = 0.0):
        self._lib.voxel_engine_set_camera_yaw_pitch(
            self._handle, float(px), float(py), float(pz),
            float(yaw), float(pitch), float(fov_deg))

    def get_camera(self):
        pos = (ctypes.c_double * 3)()
        tgt = (ctypes.c_double * 3)()
        fov = ctypes.c_float()
        self._lib.voxel_engine_get_camera(self._handle, pos, tgt, ctypes.byref(fov))
        return tuple(pos), tuple(tgt), float(fov.value)

    def set_time(self, day_time: float, anim_time: float):
        self._lib.voxel_engine_set_time(self._handle, float(day_time), float(anim_time))

    def set_animate_time(self, on: bool, day_time_speed: float = 0.0):
        self._lib.voxel_engine_set_animate_time(self._handle, 1 if on else 0,
                                                float(day_time_speed))

    def set_exposure(self, exposure: float, contrast: float = 1.0):
        self._lib.voxel_engine_set_exposure(self._handle, float(exposure), float(contrast))

    def set_quality(self, quality: int):
        self._lib.voxel_engine_set_quality(self._handle, int(quality))

    def set_visible_only_streaming(self, on: bool):
        self._lib.voxel_engine_set_visible_only_streaming(self._handle, 1 if on else 0)

    def set_atmosphere(self, cloud_quality: int, cloud_density: float, fog_density: float):
        self._lib.voxel_engine_set_atmosphere(
            self._handle, int(cloud_quality), float(cloud_density), float(fog_density))

    # ---- lens / camera effects -------------------------------------------
    def set_zoom(self, zoom: float):
        self._lib.voxel_engine_set_zoom(self._handle, float(zoom))

    def set_lens(self, dof_enabled: bool, aperture: float,
                 focus_distance: float = 0.0):
        self._lib.voxel_engine_set_lens(
            self._handle, 1 if dof_enabled else 0, float(aperture),
            float(focus_distance))

    def set_motion_blur(self, shutter: float):
        self._lib.voxel_engine_set_motion_blur(self._handle, float(shutter))

    def get_lens(self) -> dict:
        zoom = ctypes.c_float()
        dof = ctypes.c_int()
        ap = ctypes.c_float()
        focus = ctypes.c_float()
        shutter = ctypes.c_float()
        self._lib.voxel_engine_get_lens(
            self._handle, ctypes.byref(zoom), ctypes.byref(dof),
            ctypes.byref(ap), ctypes.byref(focus), ctypes.byref(shutter))
        return {"zoom": float(zoom.value), "dof_enabled": bool(dof.value),
                "aperture": float(ap.value), "focus_distance": float(focus.value),
                "shutter": float(shutter.value)}

    # ---- synchronous rendering / polling ---------------------------------
    def render(self) -> bool:
        return bool(self._lib.voxel_engine_render(self._handle))

    def warmup(self, budget_ms: float = 500.0) -> bool:
        return bool(self._lib.voxel_engine_warmup(self._handle, float(budget_ms)))

    @property
    def width(self) -> int:
        return int(self._lib.voxel_engine_width(self._handle))

    @property
    def height(self) -> int:
        return int(self._lib.voxel_engine_height(self._handle))

    @property
    def frame_serial(self) -> int:
        return int(self._lib.voxel_engine_frame_serial(self._handle))

    @property
    def last_frame_ms(self) -> float:
        return float(self._lib.voxel_engine_last_frame_ms(self._handle))

    def resize(self, width: int, height: int) -> bool:
        ok = bool(self._lib.voxel_engine_resize(self._handle, int(width), int(height)))
        if ok:
            self._width, self._height = int(width), int(height)
        return ok

    def latest_frame(self):
        """Return (rgba_bytes, width, height, serial) or None."""
        w, h = self.width, self.height
        if w <= 0 or h <= 0:
            return None
        buf = (ctypes.c_ubyte * (w * h * 4))()
        ow = ctypes.c_int(0)
        oh = ctypes.c_int(0)
        os = ctypes.c_uint64(0)
        n = self._lib.voxel_engine_copy_latest_frame(
            self._handle, buf, len(buf), ctypes.byref(ow), ctypes.byref(oh),
            ctypes.byref(os))
        if n == 0:
            return None
        return bytes(buf), int(ow.value), int(oh.value), int(os.value)

    def frame_rgba_pointer(self):
        """Low-level: pointer to the last synchronous frame (valid until next render)."""
        return self._lib.voxel_engine_frame_rgba(self._handle)

    # ---- async frame stream ----------------------------------------------
    def start_async(self, callback=None, max_fps: int = 60) -> bool:
        """Start the engine render thread.

        If callback is None, the most recent frame is cached in Python (use
        poll_frame()). The callback (if given) runs on the engine thread and
        receives (rgba_bytes, width, height, serial, seconds). Keep it short.
        """
        if callback is None:
            def callback(rgba, w, h, serial, ts):
                with self._frame_lock:
                    self._latest = (rgba, w, h, serial)
            self._callback = FRAME_CALLBACK(lambda _u, p, w, h, s, t: _copy_cb(
                callback, p, w, h, s, t))
        else:
            def wrapped(rgba, w, h, serial, ts):
                with self._frame_lock:
                    self._latest = (rgba, w, h, serial)
                callback(rgba, w, h, serial, ts)
            self._callback = FRAME_CALLBACK(lambda _u, p, w, h, s, t: _copy_cb(
                wrapped, p, w, h, s, t))
        return bool(self._lib.voxel_engine_start_async(
            self._handle, self._callback, None, int(max_fps)))

    def stop_async(self):
        if self._handle:
            self._lib.voxel_engine_stop_async(self._handle)
            self._callback = None

    def poll_frame(self):
        with self._frame_lock:
            return self._latest

    # ---- edits / stats ---------------------------------------------------
    def set_block(self, x: int, y: int, z: int, material_id: int) -> bool:
        return bool(self._lib.voxel_engine_set_block(
            self._handle, int(x), int(y), int(z), int(material_id)))

    @staticmethod
    def material_id(name: str) -> int:
        return int(_bind().voxel_engine_material_id(name.encode("utf-8")))

    @staticmethod
    def material_count() -> int:
        return int(_bind().voxel_engine_material_count())

    @staticmethod
    def material_name(material_id: int) -> str:
        return _bind().voxel_engine_material_name(int(material_id)).decode("utf-8")

    def stats(self) -> dict:
        st = EngineStats()
        self._lib.voxel_engine_get_stats(self._handle, ctypes.byref(st))
        return {name: getattr(st, name) for name, _ in st._fields_}

    def backend_name(self) -> str:
        return self._lib.voxel_engine_backend_name(self._handle).decode("utf-8")


def _copy_cb(cb, ptr, w, h, serial, ts):
    n = int(w) * int(h) * 4
    data = ctypes.string_at(ptr, n) if ptr else b""
    cb(data, int(w), int(h), int(serial), float(ts))

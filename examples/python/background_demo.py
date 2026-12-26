#!/usr/bin/env python3
"""Live background demo: a pygame window showing the engine's async frame stream.

The engine thread renders and invokes a callback with raw RGBA frames; the
main thread polls the latest frame, uploads it to a pygame Surface and blits it
into the window. Camera motion is pushed from the main thread asynchronously.

Run from the repo root after building libvoxel_engine:
    python3 examples/python/background_demo.py --scene demo
    python3 examples/python/background_demo.py --frames 120 --out /tmp/frame.ppm
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "bindings" / "python"))

import voxelrt_engine as ve  # noqa: E402


def scene_from_arg(value: str):
    if value == "procedural":
        return ve.SCENE_PROCEDURAL, None
    if value == "void":
        return ve.SCENE_VOID, None
    if value == "demo":
        return ve.SCENE_DEMO, None
    if value.startswith("save:"):
        return ve.SCENE_SAVE, value[5:]
    raise SystemExit(f"unknown scene: {value}")


def write_ppm(path: str, rgba: bytes, w: int, h: int):
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
        row = bytearray(w * 3)
        for y in range(h):
            off = y * w * 4
            for x in range(w):
                p = off + x * 4
                q = x * 3
                row[q] = rgba[p]
                row[q + 1] = rgba[p + 1]
                row[q + 2] = rgba[p + 2]
            f.write(row)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="demo")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--quality", type=int, default=ve.QUALITY_REALTIME)
    ap.add_argument("--dist", type=int, default=16)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--frames", type=int, default=0, help="0 = run until the window closes")
    ap.add_argument("--out", default="", help="write the last frame as a PPM")
    ap.add_argument("--sync", action="store_true", help="render synchronously on the main thread")
    ap.add_argument("--zoom", type=float, default=1.0, help="optical zoom multiplier")
    ap.add_argument("--aperture", type=float, default=0.0,
                    help="DOF lens radius in blocks (>0 enables depth of field)")
    ap.add_argument("--focus", type=float, default=0.0,
                    help="focus distance in blocks (0 = auto focus at screen center)")
    ap.add_argument("--shutter", type=float, default=0.0,
                    help="motion blur shutter fraction [0..1] (0 = off)")
    args = ap.parse_args()

    width = max(160, min(4096, args.width))
    height = max(90, min(2160, args.height))

    cfg = ve.default_config()
    cfg.width = width
    cfg.height = height
    cfg.render_distance_chunks = max(8, min(64, args.dist))
    cfg.quality = args.quality
    cfg.max_fps = args.fps
    cfg.animate_time = 1
    cfg.lens_zoom = args.zoom
    cfg.dof_enabled = 1 if args.aperture > 0.0 else 0
    cfg.dof_aperture = args.aperture if args.aperture > 0.0 else 0.15
    cfg.dof_focus_distance = args.focus
    cfg.motion_blur_shutter = args.shutter

    engine = ve.Engine(cfg)
    kind, name = scene_from_arg(args.scene)
    if not engine.load_scene(kind, name):
        print("scene load failed", file=sys.stderr)
        engine.close()
        return 1

    pos, target, fov = engine.get_camera()
    dx, dz = pos[0] - target[0], pos[2] - target[2]
    radius = max(1.0, math.hypot(dx, dz))
    angle = math.atan2(dz, dx)
    cam_y = pos[1]

    if not engine.warmup(2000.0):
        print("timeout while warming visible chunks", file=sys.stderr)
    print(f"backend={engine.backend_name()} warmup_ms={engine.stats()['last_warmup_ms']:.1f}")

    # Try to open a window; with --frames and no display, fall back to an
    # off-screen loop (useful for CI/smoke runs).
    pygame = None
    screen = None
    try:
        import pygame as _pg
        pygame = _pg
        pygame.init()
        flags = pygame.RESIZABLE
        screen = pygame.display.set_mode((width, height), flags)
        pygame.display.set_caption("VoxelRT2 embedded engine - Python background demo")
        clock = pygame.time.Clock()
        pygame.display.flip()
    except Exception as exc:  # no display is fine for a headless run
        if args.frames == 0:
            print(f"pygame display unavailable: {exc}", file=sys.stderr)
            engine.close()
            return 1
        pygame = None

    latest_lock = threading.Lock()
    latest = {"frame": None}

    def on_frame(rgba, w, h, serial, ts):
        # Runs on the engine's render thread. Only copy the bytes here; the
        # main thread owns all SDL/pygame calls.
        with latest_lock:
            latest["frame"] = (rgba, w, h, serial, ts)

    use_async = not args.sync
    if use_async and not engine.start_async(on_frame, max_fps=args.fps):
        print("start_async failed; falling back to sync", file=sys.stderr)
        use_async = False

    running = True
    rendered = 0
    last_out = None
    prev_time = time.perf_counter()
    frame_time = 0.0

    while running:
        now = time.perf_counter()
        dt = max(0.0, min(0.1, now - prev_time))
        prev_time = now
        frame_time += dt
        angle += dt * 0.12
        px = target[0] + math.cos(angle) * radius
        pz = target[2] + math.sin(angle) * radius
        py = cam_y + math.sin(angle * 0.5) * 2.0
        engine.set_camera_lookat(px, py, pz, target[0], target[1], target[2], fov)

        if pygame is not None:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    width, height = event.w, max(1, event.h)
                    screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
                    # resize must not race the engine render thread: stop the
                    # stream, resize, then restart it with the same callback.
                    if use_async:
                        engine.stop_async()
                        engine.resize(width, height)
                        use_async = engine.start_async(on_frame, max_fps=args.fps)
                    else:
                        engine.resize(width, height)
            # Keep rendering while events are handled; camera changes are
            # picked up by the engine's render thread on its next frame.

        frame = None
        if use_async:
            with latest_lock:
                frame = latest["frame"]
        else:
            if engine.render():
                f = engine.latest_frame()
                if f is not None:
                    frame = (f[0], f[1], f[2], f[3], 0.0)

        if frame is not None:
            rgba, w, h, serial, ts = frame
            if screen is not None and pygame is not None:
                surf = pygame.image.frombuffer(rgba, (w, h), "RGBA")
                if surf.get_size() != screen.get_size():
                    surf = pygame.transform.smoothscale(surf, screen.get_size())
                screen.blit(surf, (0, 0))
                pygame.display.flip()
                clock.tick(args.fps if args.fps > 0 else 0)
            last_out = (rgba, w, h)
            rendered += 1
            if args.frames and rendered >= args.frames:
                running = False
        elif not use_async:
            time.sleep(0.002)

        if frame_time >= 1.0:
            st = engine.stats()
            print(f"frame={st['frame_serial']} {st['last_frame_ms']:.2f} ms "
                  f"chunks={st['loaded_chunks']} stream={st['stream_queue']} "
                  f"deferred={st['deferred_chunks']}")
            frame_time = 0.0

    if use_async:
        engine.stop_async()
    if last_out and args.out:
        write_ppm(args.out, *last_out)
    if pygame is not None:
        pygame.quit()
    engine.close()
    print(f"rendered_frames={rendered}")
    return 0 if rendered > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

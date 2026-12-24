# Camera control and image rendering for a voxelRT2 scene.
#
# The heavy lifting is done by the voxelshot binary (src/voxelshot.cpp),
# which loads a save the same way the game does and renders it with the
# game's own ray tracer.  This module finds that binary, drives it, and
# converts the PPM it writes into a PNG (with nothing but zlib, which is in
# the standard library).

import json
import os
import shutil
import struct
import subprocess
import sys
import zlib

from . import constants as C


# ------------------------------------------------------------------ PNG
def write_png(path, width, height, rgb):
    # Minimal PNG writer: 8-bit RGB, filter type 0, one zlib stream.
    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)
        raw += rgb[y * stride:(y + 1) * stride]

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    out = b"\x89PNG\r\n\x1a\n"
    out += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    out += chunk(b"IDAT", zlib.compress(bytes(raw), 6))
    out += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(out)
    return path


def read_ppm(path):
    # -> (width, height, rgb bytes) for a binary P6 file
    with open(path, "rb") as f:
        data = f.read()
    if not data.startswith(b"P6"):
        raise ValueError("not a P6 PPM: %s" % path)
    fields = []
    pos = 2
    while len(fields) < 3:
        while pos < len(data) and data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while pos < len(data) and data[pos:pos + 1] not in (b"\n", b"\r"):
                pos += 1
            continue
        start = pos
        while pos < len(data) and not data[pos:pos + 1].isspace():
            pos += 1
        fields.append(int(data[start:pos]))
    pos += 1                      # the single whitespace after maxval
    width, height, maxval = fields
    if maxval != 255:
        raise ValueError("unsupported PPM maxval: %d" % maxval)
    return width, height, data[pos:pos + width * height * 3]


def ppm_to_png(ppm_path, png_path):
    width, height, rgb = read_ppm(ppm_path)
    write_png(png_path, width, height, rgb)
    return png_path


# ------------------------------------------------------------------ binary
def find_voxelshot(build_dir=None):
    # -> path of the voxelshot binary, or None
    from . import discovery
    candidates = []
    if build_dir:
        candidates.append(os.path.join(build_dir, "voxelshot"))
    env = os.environ.get("VOXELSHOT_BIN")
    if env:
        candidates.append(env)
    for root in discovery.game_roots():
        candidates.append(os.path.join(root, "build", "voxelshot"))
        candidates.append(os.path.join(root, "build", "Release", "voxelshot"))
    found = shutil.which("voxelshot")
    if found:
        candidates.append(found)
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return os.path.abspath(path)
    return None


def build_voxelshot(build_dir=None, jobs=4):
    # Build the binary with the project's own build script.
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(here))
    build = build_dir or os.path.join(repo, "build")
    script = os.path.join(repo, "tools", "build.sh")
    if not os.path.isfile(script):
        raise RuntimeError("build script not found: %s" % script)
    cmd = ["bash", script, build]
    env = dict(os.environ)
    env["JOBS"] = str(jobs)
    proc = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("build failed:\n%s\n%s" % (proc.stdout[-2000:], proc.stderr[-2000:]))
    path = os.path.join(build, "voxelshot")
    if not os.path.isfile(path):
        raise RuntimeError("build finished but %s is missing" % path)
    return path


# ------------------------------------------------------------------ render
def render(scene_dir, scene, camera, out=None, width=960, height=540,
           frames=64, spp=1, dist=32, fov=70.0, exposure=None, contrast=None,
           daytime=None, backend=None, png=True, build_dir=None,
           auto_build=False, win_origin=None, trace_dist=None,
           cloud_cover=None, cloud_towers=None, cloud_density=None, overcast=None,
           cloud_height=None):
    # Render one or more views of a scene.
    #
    #   camera: a dict with
    #       pos:    [x, y, z]      absolute block coordinates
    #       target: [x, y, z]      absolute look-at point (optional)
    #       yaw/pitch: radians     instead of a target (optional)
    #       shots:  [ "px,py,pz,tx,ty,tz", ... ]   extra views (optional)
    #
    # -> {"images": [{"file": ..., "png": ..., "width": ..., ...}], ...}
    binary = find_voxelshot(build_dir)
    if binary is None:
        if not auto_build:
            raise RuntimeError(
                "voxelshot is not built. Run 'tools/build.sh' (needs CUDA) or "
                "pass auto_build=True.")
        binary = build_voxelshot(build_dir)

    out = out or os.path.join("/tmp", "voxelshot.ppm")
    # The game's save code resolves "saves" relative to the working
    # directory, so the directory has to be called "saves".
    if os.path.basename(os.path.abspath(scene_dir)) != "saves":
        raise RuntimeError(
            "the saves directory must be named 'saves' (the game resolves it "
            "that way); got %s" % scene_dir)
    args = [binary, "--scene", scene, "--saves", scene_dir,
            "--width", str(width), "--height", str(height),
            "--frames", str(frames), "--spp", str(spp),
            "--fov", str(fov), "--out", out]
    if isinstance(dist, (list, tuple)) and len(dist) == 3:
        args += ["--win-chunks", "%d,%d,%d" % (int(dist[0]), int(dist[1]), int(dist[2]))]
    elif isinstance(dist, str) and "," in dist:
        args += ["--win-chunks", dist.strip()]
    else:
        args += ["--dist", str(int(dist))]
    if win_origin is not None:
        if isinstance(win_origin, (list, tuple)) and len(win_origin) == 3:
            args += ["--win-origin", "%d,%d,%d" % (int(win_origin[0]), int(win_origin[1]), int(win_origin[2]))]
        elif isinstance(win_origin, str) and "," in win_origin:
            args += ["--win-origin", win_origin.strip()]
    if exposure is not None:
        args += ["--exposure", str(exposure)]
    if contrast is not None:
        args += ["--contrast", str(contrast)]
    if daytime is not None:
        args += ["--daytime", str(daytime)]
    if trace_dist is not None:
        args += ["--trace-dist", str(trace_dist)]
    if cloud_cover is not None:
        args += ["--cloud-cover", str(cloud_cover)]
    if cloud_towers is not None:
        args += ["--cloud-towers", str(cloud_towers)]
    if cloud_density is not None:
        args += ["--cloud-density", str(cloud_density)]
    if overcast is not None:
        args += ["--overcast", str(overcast)]
    if cloud_height is not None:
        args += ["--cloud-height", str(cloud_height)]
    if backend:
        args += ["--backend", backend]
    pos = camera.get("pos")
    target = camera.get("target")
    if pos:
        args += ["--pos", str(pos[0]), str(pos[1]), str(pos[2])]
    if target:
        args += ["--target", str(target[0]), str(target[1]), str(target[2])]
    if camera.get("yaw") is not None:
        args += ["--yaw", str(camera["yaw"])]
    if camera.get("pitch") is not None:
        args += ["--pitch", str(camera["pitch"])]
    if camera.get("player"):
        args += ["--player"]
    shots = camera.get("shots", []) or []
    for shot in shots:
        args += ["--shot", shot]
    # voxelshot wants a --pos/--player origin even when every view is a --shot;
    # mirror the first shot's position so shots-only camera specs work.
    if not pos and not camera.get("player") and shots:
        first = str(shots[0]).split(",")
        if len(first) == 6:
            args += ["--pos", first[0].strip(), first[1].strip(), first[2].strip(),
                     "--target", first[3].strip(), first[4].strip(), first[5].strip()]

    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("voxelshot failed (%d):\n%s\n%s"
                           % (proc.returncode, proc.stdout[-2000:], proc.stderr[-2000:]))
    try:
        summary = json.loads(proc.stdout)
    except ValueError:
        raise RuntimeError("voxelshot printed no JSON summary:\n%s" % proc.stdout[-2000:])

    for image in summary.get("images", []):
        if png and image["file"].endswith(".ppm"):
            png_path = image["file"][:-4] + ".png"
            try:
                ppm_to_png(image["file"], png_path)
                image["png"] = png_path
            except (OSError, ValueError):
                pass
    return summary


def materialize(scene_dir, scene, x0, y0, z0, x1, y1, z1, build_dir=None,
                auto_build=False):
    """Generate procedural chunks in a box and save them with voxelshot."""
    binary = find_voxelshot(build_dir)
    if binary is None:
        if not auto_build:
            raise RuntimeError(
                "voxelshot is not built. Run 'tools/build.sh' (needs CUDA) or "
                "pass auto_build=true.")
        binary = build_voxelshot(build_dir)
    if os.path.basename(os.path.abspath(scene_dir)) != "saves":
        raise RuntimeError(
            "the saves directory must be named 'saves'; got %s" % scene_dir)
    args = [binary, "--scene", scene, "--saves", scene_dir,
            "--materialize", str(int(x0)), str(int(y0)), str(int(z0)),
            str(int(x1)), str(int(y1)), str(int(z1))]
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("voxelshot materialize failed (%d):\n%s\n%s"
                           % (proc.returncode, proc.stdout[-2000:],
                              proc.stderr[-2000:]))
    try:
        return json.loads(proc.stdout)
    except ValueError:
        raise RuntimeError("voxelshot printed no JSON summary:\n%s"
                           % proc.stdout[-2000:])

# VoxelRT2

A voxel sandbox engine built on a CUDA path tracer, with an **infinite**,
procedurally generated world and arbitrary-precision coordinates.

## Features

- **GPU path tracing** (CUDA) with temporal accumulation for progressive
  noise-free images.
- **Infinite world** along X/Z. Rendering, physics and picking work in
  window-local float coordinates, so precision never degrades no matter how
  far you travel; the *absolute* position is reconstructed exactly with GMP
  arbitrary-precision arithmetic and shown in the HUD.
- **Window-relative rendering**: the GPU only ever sees a sliding **cubic**
  window centered (with hysteresis) on the player — the render distance
  (16–128 chunks = 128–1024 blocks) applies to all three axes, Y included.
  World buffers are sized at runtime and grow with the render distance, so
  the 128-chunk maximum only costs memory when actually selected.
- **Two-level voxel model**: 1.0-unit large blocks with optional nested 8×8×8
  small-block sub-grids (0.125 units), plus analytic spheres.
- **9 materials**: Quartz, Mirror, Gold, Glass, Acrylic, emissive Light,
  and the natural Stone, Dirt, Plant. Glass and Acrylic are real
  dielectrics: they refract view rays *and* transmit sunlight and lamp
  light, dimming/tinting shadows instead of blocking them.
- **Day/night cycle** (speed adjustable in options), procedural sky with sun
  and moon, stars at night, and volumetric, wind-driven clouds.
- **Break debris**: destroyed voxels burst into sun-lit particle cubes with
  real voxel collision (they fall, bounce and settle on whatever is below);
  light blocks scatter glowing embers. Debris is occluded correctly by the
  ray-traced scene via a per-pixel depth map.
- **Dual-GPU rendering** (split-frame): two NVIDIA cards can render
  horizontal frame bands concurrently; the strategy (single GPU 0 / GPU 1 /
  dual + split ratio) is configurable in OPTIONS → INFRA and applies live.
- **Infra hardware monitor** (OPTIONS → INFRA): per-GPU model and
  utilization, VRAM and RAM composition bars (other apps / VoxelRT / free),
  powered by NVML loaded with `dlopen` — no hard driver dependency.
- **Sandbox editing**: break and place large blocks, small blocks, and
  resizable spheres; AABB physics with fly mode.
- **Persistence that grows linearly with exploration**: per-set chunk
  snapshots plus an incremental edit journal.
- **Left-docked menus** with borderless translucent glass buttons (teal
  Continue/Resume, colourless otherwise, whitening on hover), rebindable
  keys, and in-game options (FOV, brightness, render scale, render distance,
  cursor thickness, day speed).

## Building

Requirements:

- Linux with X11 and GL/GLX development headers
- NVIDIA GPU with the CUDA Toolkit (sm_75 by default)
- CMake ≥ 3.18, C++17 / CUDA 17
- GMP is **vendored** under `third_party/gmp` (static libs), no system install needed

```sh
cmake -S . -B build
cmake --build build
```

This produces:

- `build/voxelrt`  — the game (X11 + GLX window)
- `build/voxeltest` — offline render test; no display needed, writes PPM
  images of several demo camera shots to `/tmp/`

Run the game:

```sh
./build/voxelrt
```

If your GPU is not Turing (sm_75), pass the right architecture:

```sh
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86
```

## Controls

Defaults, rebindable in `ESC → OPTIONS → KEYBIND`.

| Key | Action |
| --- | --- |
| `W A S D` | Move |
| `Space` | Jump (or fly up while flying) |
| `Shift` | Sprint |
| `F` | Toggle fly mode |
| `C` | Fly down |
| `E` | Item catalog |
| `X` | Clear selected hotbar slot |
| `1..9` / mouse wheel | Select hotbar slot |
| Left mouse | Break block |
| Right mouse | Place block / sphere |
| `V` (hold) | Zoom (telescope); wheel adjusts zoom depth |
| `Shift` + wheel | Sphere radius (when a sphere is selected) |
| `ESC` | Pause menu / back |

## World & persistence

- **Terrain**: a flat zone around the spawn point, rolling hills outside —
  generated deterministically per chunk (hash noise over int64 lattice).
- `config.cfg` — graphics options and key bindings, written on every change.
- `saves/set_<x>_<y>_<z>.bin` — one snapshot per *set* (8×8×8 chunks =
  64×64×64 blocks). Only visited chunks are stored, so saves grow linearly
  with exploration.
- `saves/journal.bin` — incremental journal of absolute-coordinate edits,
  replayed on load; periodically compacted into the set files.
- `saves/state.bin` — world clock, player position/velocity/view and hotbar.

## Project layout

```
src/                 game: main loop, world, physics, UI, renderer, config, savegame
  renderer.cu        CUDA path tracer (voxel DDA, sub-grids, spheres, sky, clouds;
                     multi-GPU split-frame)
  world.cpp          infinite chunked world + terrain generation + picking
  physics.cpp        AABB player physics (large + small blocks + spheres)
  particles.cpp      break-debris particles (voxel collision, GL overlay)
  ui.cpp             hotbar, item catalog, pause/options, infra monitor, HUD
                     (legacy GL; left-docked glass-button menus)
  hwinfo.cpp         NVML (dlopen) + /proc hardware monitor for the Infra tab
  savegame.cpp       per-set snapshots + incremental journal
  test_render.cpp    offline render test (PPM output, no X11)
shader/              GLSL reference shaders for the pipeline implemented in CUDA
tools/bake_font.py   bakes the LanaPixel TTF into src/lanapixel_font.h
third_party/gmp/     vendored GMP static libraries (arbitrary precision)
```

## Architecture notes

- **Infinite coordinates**: the world extends without bounds in X/Z with
  int64 block coordinates. `World` keeps a sparse chunk cache keyed by int64
  chunk coords; the render window is recentered (by whole chunks) when the
  player strays too far. Absolute position = window origin (int64, exact) +
  local offset (float), summed exactly with GMP `mpf` at 256-bit precision.
- **Two-level DDA**: the GPU traces 1-unit large blocks with a 3D DDA; cells
  marked `MAT_SUBDIV` recurse into an 8×8×8 small-block grid traced at
  0.125-unit resolution, then analytic spheres are intersected.
- **Temporal filtering**: camera/world motion triggers a hard reset
  (blend = 1); flowing time uses a small EMA (blend = 0.12) so light changes
  track smoothly without flicker; paused time accumulates truly (blend = 1/N).
- **Translucent shadow march**: the sun shadow ray steps through glass and
  acrylic surfaces, multiplying a per-crossing tint, and only opaque
  materials block the sun completely.
- **Multi-GPU**: the frame is split into horizontal bands (with an 8-row
  halo so the ATrous denoiser is seam-free); each device keeps a full world
  mirror, uploads are broadcast, and both bands render concurrently with
  async readback into one host framebuffer.
- **Particle occlusion**: the path tracer also outputs a per-pixel GL depth
  map; the legacy-GL particle pass blits it into the depth buffer so debris
  is correctly hidden behind blocks.

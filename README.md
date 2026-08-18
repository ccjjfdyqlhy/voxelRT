# VoxelRT2

A voxel sandbox engine built on a CUDA path tracer, with an **infinite**,
procedurally generated world and arbitrary-precision coordinates.

## Features

- **GPU path tracing** (CUDA) with temporal accumulation for progressive
  noise-free images, plus a built-in edge-aware ATrous denoiser.
- **Infinite world along all three axes** (int64 block coordinates). Terrain
  is generated for Y in [-128, 8192] with the horizon at Y = 1. Rendering,
  physics and picking work in window-local float coordinates, so precision
  never degrades no matter how far you travel; the *absolute* position is
  reconstructed exactly with GMP arbitrary-precision arithmetic and shown in
  the HUD (F3).
- **Window-relative rendering**: the GPU only ever sees a sliding **cubic**
  window centered (with hysteresis) on the player — the render distance
  (8–128 chunks = 64–1024 blocks) applies to all three axes, Y included.
  World buffers are sized at runtime and grow with the render distance, so
  the 128-chunk maximum only costs memory when actually selected.
- **Two-level voxel model**: 1.0-unit large blocks with optional nested 8×8×8
  small-block sub-grids (0.125 units), plus analytic spheres. Every block
  material is a single item whose placement size is a mode (`Shift`+wheel):
  large (1.0), medium (0.5) or small (0.125). A medium block fills an aligned
  4×4×4 small-slot group, and all three sizes mix freely inside one large
  cell, each snapped to its own grid (1.0 / 0.5 / 0.125). A large block can
  be placed wherever its cell region is completely empty — including cells
  whose sub-grid was fully broken out, which auto-collapses back to empty.
- **13 built-in materials + texture materials**: Quartz, Mirror, Gold, Glass,
  Acrylic, emissive Light, and the natural Stone, Dirt, Plant, Grass, Sand,
  Snow, Water. Glass, Acrylic and Water are real dielectrics: they refract
  view rays *and* transmit sunlight and lamp light, dimming/tinting shadows
  instead of blocking them. Every `textures/*.ppm` also registers as a
  placeable texture material.
- **Day/night cycle** (speed adjustable in options), procedural sky with sun
  and moon, stars at night, and wind-driven clouds — planar cirrus and a
  volumetric slab, with three quality levels (off / planar / volumetric).
- **Sandbox editing**: one block item per material with a `Shift`+wheel
  adjustable placement size (large / medium / small), plus resizable spheres;
  a semi-transparent placement preview shows the exact target voxel (red when
  blocked), and a full medium block breaks as a unit. AABB physics with fly
  mode (double-tap jump).
- **Break debris**: destroyed voxels burst into sun-lit particle cubes with
  real voxel collision (they fall, bounce and settle on whatever is below);
  light blocks scatter glowing embers. Debris, the voxel outline and the
  placement preview are all occluded correctly by the ray-traced scene via a
  per-pixel depth map.
- **Dual-GPU rendering** (split-frame): two NVIDIA cards can render
  horizontal frame bands concurrently; the strategy (single GPU 0 / GPU 1 /
  dual + split ratio) is configurable in OPTIONS → INFRA and applies live.
- **Infra hardware monitor** (OPTIONS → INFRA): per-GPU model and
  utilization, VRAM and RAM composition bars (other apps / VoxelRT / free),
  powered by NVML loaded with `dlopen` — no hard driver dependency.
- **Multi-scene persistence**: create, rename, delete and open scenes from
  the main menu (Continue resumes the last one). Saves grow linearly with
  exploration: per-set chunk snapshots plus an incremental edit journal.
- **Left-docked menus** with borderless translucent glass buttons (teal
  Continue/Resume, colourless otherwise, whitening on hover), rebindable
  keys, and in-game options grouped in Graphics / Renderer / Overlay / Infra
  / Keybind tabs. The Overlay tab tunes the crosshair, voxel outline and
  placement preview (on/off, width, brightness, opacity).
- **Scene loading with a progress bar**: opening a scene shows a progress UI
  (over the animated menu world) while the edit journal replays incrementally
  and the render window is rebuilt — no more frozen frame on world load.
- **Render pipeline options**: quality presets (Low…Ultra), paths-per-pixel,
  trace distance, bounce depth, sun shadows, indirect GI, contact AO, cloud
  density / wind, tonemap curve (Reinhard / ACES / AgX), denoiser strength
  and radius, fixed RNG seed, temporal accumulation cap, and two temporal
  filtering strategies (Classic EMA vs Fast burst + freeze).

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
| `Shift` + wheel | Sphere radius when a sphere is held; block placement size (large 1.0 / medium 0.5 / small 0.125) when a block is held |
| `F3` | Toggle the info HUD (absolute coordinates, FPS, day time, play time) |
| `ESC` | Pause menu / back (scenes → options → pause hierarchy) |

## World & persistence

- **Terrain**: a flat spawn zone, then a **realistic procedural terrain
  system** — multi-octave fBm value noise for continents, oceans, hills and
  peaks; temperature/humidity/elevation biomes (plains, forest, desert,
  savanna, snow, mountains); biome-specific surfaces (grass, sand, snow, dirt,
  stone); translucent ocean/lake water; 3D-noise caves, caverns and
  near-surface overhangs; deterministic plants and boulders. Generated per
  chunk from int64-lattice hash noise, seamless at any distance and
  persistable.
- **Scenes** live under `saves/<scene>/`:
  - `meta.bin` — scene metadata (name, created / last opened, play time)
  - `state.bin` — world clock, window origin + local player position,
    velocity/view, hotbar, block placement size
  - `journal.bin` — incremental edit journal (absolute coordinates),
    replayed on load; compacted into the set files when it grows large
  - `set_<sx>_<sy>_<sz>.bin` — snapshot of one *set* (8×8×8 chunks =
    64×64×64 blocks). Only visited chunks are stored, so saves grow linearly
    with exploration.
- `saves/last.txt` — the last opened scene, for the Continue button.
- `config.cfg` — graphics / renderer / infra options and key bindings,
  written on every change.

## Project layout

```
src/                 game: main loop, world, physics, UI, renderer, config, savegame
  main.cpp           app flow, X11 window, input, HUD, temporal filtering policy
  renderer.cu        CUDA path tracer (voxel DDA, sub-grids, spheres, sky, clouds,
                     tonemap, ATrous denoiser, multi-GPU split-frame)
  world.cpp          infinite chunked world + picking + savegame interface
  terrain.cpp        realistic terrain system (heightmap, biomes, caves, decor)
  physics.cpp        AABB player physics (large + small blocks + spheres)
  particles.cpp      break-debris particles (voxel collision, GL overlay)
  ui.cpp             hotbar, item catalog, menus/options, infra monitor, HUD
                     (legacy GL; left-docked glass-button menus)
  hwinfo.cpp         NVML (dlopen) + /proc hardware monitor for the Infra tab
  savegame.cpp       per-set snapshots + incremental journal + scene management
  config.cpp         config.cfg load/save, render presets, key bindings
  test_render.cpp    offline render test (PPM output, no X11)
shader/              GLSL reference shaders for the pipeline implemented in CUDA
tools/bake_font.py   bakes the LanaPixel TTF into src/lanapixel_font.h
third_party/gmp/     vendored GMP static libraries (arbitrary precision)
```

## Architecture notes

- **Infinite coordinates**: the world extends without bounds in all three
  axes with int64 block coordinates. `World` keeps a sparse chunk cache keyed
  by int64 chunk coords; the render window is recentered (by whole chunks)
  when the player strays too far. Absolute position = window origin (int64,
  exact) + local offset (float), summed exactly with GMP `mpf` at 256-bit
  precision.
- **Two-level DDA**: the GPU traces 1-unit large blocks with a 3D DDA; cells
  marked `MAT_SUBDIV` recurse into an 8×8×8 small-block grid traced at
  0.125-unit resolution, then analytic spheres are intersected. Medium blocks
  add no representation of their own: they are just 4×4×4 filled small slots,
  which is exactly why different sizes mix and align naturally in one cell.
- **Mixed-size editing**: `World::largeCellEmpty` lets a large block overwrite
  a cell whose sub-grid is fully empty, and `Chunk::setSmall` auto-recycles
  the pool slot of a sub-grid that empties out (reverting it to a plain empty
  cell). A medium placement is journaled as one `REC_MEDIUM` record (the
  aligned 4×4×4 group origin) and replayed as 64 small slots; breaking
  detects a complete same-material group and clears it as a unit.
- **Temporal filtering**: camera/world motion triggers a hard reset
  (blend = 1); the Classic mode uses a small EMA while time flows (blend =
  0.12) and true accumulation when paused (blend = 1/N); the Fast mode bursts
  to convergence in a few frames, then uses a small EMA for the moving sun —
  and can freeze the frame entirely once converged (zero noise, zero GPU
  cost). `max_accum_frames` caps the effective sample count while the RNG
  frame sequence grows independently so continued rendering never re-samples
  the same noise pattern.
- **Translucent shadow march**: the sun shadow ray steps through glass and
  acrylic surfaces, multiplying a per-crossing tint, and only opaque
  materials block the sun completely.
- **ATrous denoiser**: edge-aware filtering driven by color, albedo and
  normal feature buffers, applied before tonemapping.
- **Multi-GPU**: the frame is split into horizontal bands (with an 8-row
  halo so the ATrous denoiser is seam-free); each device keeps a full world
  mirror, uploads are broadcast, and both bands render concurrently with
  async readback into one host framebuffer.
- **GL overlay occlusion**: the path tracer outputs a per-pixel depth map
  that is blitted into the GL depth buffer every frame; break debris, the
  voxel outline and the placement preview draw against it with a real depth
  test, so nothing bleeds through blocks (the outline used to ignore depth
  and could be seen through geometry).

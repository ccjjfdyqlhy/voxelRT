# VoxelRT2

A voxel sandbox engine built on a CUDA path tracer, with an **infinite**,
procedurally generated world and arbitrary-precision coordinates.

<p align="center">
  <img src="https://img.shields.io/badge/license-MIT-2ea44f" alt="MIT License">
  <img src="https://img.shields.io/badge/renderer-CUDA%20path%20tracer-76b5ea" alt="CUDA path tracer">
  <img src="https://img.shields.io/badge/backend-OptiX%20RT%20Core-e8732a" alt="OptiX RT Core backend">
  <img src="https://img.shields.io/badge/coordinates-exact%20int64-8a8a8a" alt="exact int64 coordinates">
  <img src="https://img.shields.io/badge/materials-32%20defined%20%2B%2010%20natural-8a8a8a" alt="32 material definitions plus 10 natural-series materials">
</p>


<p align="right"><a href="README_zh.md">简体中文</a></p>

<p align="center">
  <img src="images/hero.png" alt="A quartz arch bridge running from a sandy bank out over a path-traced lake, with grass, dunes and distant ridges under a blue sky" width="900">
</p>

<p align="center">
  <img src="images/sunset.png" alt="Dusk, close to the water: the bridge and its lamp posts reflected in the surface, a shallow sand bar glowing through the translucent water" width="230">
  <img src="images/causeway.png" alt="Looking straight down the axis of the arch, the bridge reflected in the still lake" width="230">
  <img src="images/aerial.png" alt="Aerial view: the bridge crosses the lake between a grassy shore and the sand bars, all of it procedurally generated" width="230">
  <img src="images/optix.png" alt="The same camera position as the hero shot, rendered with the OptiX hardware ray-tracing backend" width="230">
</p>

<p align="center">
  <sub>Rendered by the engine itself — every frame above is a path-traced image
  produced by <code>voxelshot</code>, the headless renderer, from a save file.
  Rebuild the scene with <code>tools/showcase_build.py</code> and re-render it
  with <a href="tools/shoot.sh">tools/shoot.sh</a>.</sub>
</p>

## Features

- **GPU path tracing** (CUDA) with temporal accumulation for progressive
  noise-free images, plus a built-in edge-aware ATrous denoiser.
- **Infinite world along all three axes** (int64 block coordinates). Terrain
  is generated for Y in [-128, 8192] with the horizon at Y = 1. Rendering,
  physics and picking work in window-local float coordinates, so precision
  never degrades no matter how far you travel; the *absolute* position is
  reconstructed exactly (an int64 block coordinate plus the local offset, two
  decimals) and shown in the HUD (F3).
- **Window-relative rendering**: the GPU only ever sees a sliding **cubic**
  window centered (with hysteresis) on the player — the render distance
  (8–128 chunks = 64–1024 blocks) applies to all three axes, Y included.
  The near-world buffers are sized at runtime. A ring of chunk slots reuses
  the overlapping region when the window moves. Entering chunks are cleared
  at once and then rebuilt **a slice at a time** within a per-frame budget,
  while the far-LOD proxies render the gap (a per-cell readiness mask) — a
  slide never stalls the frame on terrain generation.
- **Distant chunk LOD**: four levels inside the near window -- fine voxels,
  then 2-, 4- and 8-block proxies by distance band -- then a 4-block **near
  band** ringing the window and one 8-block proxy per chunk in the far grid
  beyond it, so fidelity steps down smoothly with
  distance. The far grid overlays player edits read straight from the save:
  every set file carries a per-chunk proxy table (the dominant material,
  written with the set), so edited chunks show their edits in the distance
  without decompressing them.
  Coarse terrain is built asynchronously without allocating a full distant
  voxel window. Resident/saved set edits are overlaid at coarse resolution;
  caves, tiny standalone blocks and plants may be simplified or omitted.
  Analytic spheres outside the fine window are not yet represented by LOD;
  collision and picking still use exact near-world data. Configure LOD start/radius
  under OPTIONS → RENDER; set the far radius to 0 to disable it.
- **Earth-like biome system**: temperature and humidity fields drive a
  Whittaker-style classification - polar ice, tundra, taiga, temperate
  grassland / forest / rainforest, desert, savanna, tropical seasonal forest
  and rainforest, plus shorelines and altitude-driven mountains and peaks.
  Every biome has its own surface materials (permafrost, moss, sandstone,
  clay...) and its own trees.
- **Trees**: oak, birch, spruce, jungle, acacia and palm grow per biome, and
  the desert grows cacti. Species shapes differ (round oak crowns, conical
  spruces, flat acacia discs, leaning palms with drooping fronds) and each
  species has its own foliage material. A tree is anchored per column by
  hash and stamped by every chunk it touches, so canopies cross chunk
  borders seamlessly; the distant LOD grows tree proxies so forests stay
  visible from far away.
- **The sky layer** (above Y=1024): the overworld generator gives way to a
  band field of floating terrain — small classic floating islands, floating
  mountain ranges whose slabs and ridged peaks span ~380 blocks of vertical
  depth, and a sparse high-island band. The sky biome has its own surfaces
  (grass and moss tops, dripping tapered undersides of gravel and stone,
  snow caps above the mountain meadows), oak trees on the islands, spruces
  on the meadows, and the far LOD carries the coarse spans so the floating
  ranges are visible from across the void. Chunk-aligned, so a chunk is
  either overworld or sky, never both.
- **Stable-light cache** (Source-style, online): the indirect light of the
  scene is cached per chunk in a 2x2x2 irradiance-probe grid keyed by
  absolute chunk coordinates - the *stable* light. Converged probes let the
  path tracer terminate most bounce paths (about 20% faster frames, and the
  win grows the longer you stay); probes survive window slides, so returning
  to an area restores its converged lighting instead of re-accumulating. The
  *changing* light - direct sun with its shadow rays and the analytic sky
  ambient - is always computed live; a significant daylight change or a
  block edit invalidates the affected probes, and a low-rate fresh sampling
  keeps the cache honest.
- **Extensible material table**: every voxel's optical properties (colour,
  diffuse / metal / dielectric / emissive kind, IOR, frost, transmission
  tint, emission) and physical properties (solid, liquid, plant, natural
  category, friction, drag, restitution, density) live in `materials.cfg`
  next to `config.cfg` — a new voxel is a config section, not a code change.
  The built-in defaults ship with the file (ids 1..14; 16..229 stays
  reserved for textures); the **natural series** adds ten solid-colour
  terrain voxels (ids 246..255): Gravel, Clay, Mud, Sandstone, Limestone,
  Granite, Basalt, Moss, Ice (a solid dielectric — it refracts like glass
  and collides like stone) and Permafrost. Sections with an existing id
  override the built-in definition. `v2sl` / the MCP server can list, add,
  update and remove material sections in that file.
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
- **Water, as a medium rather than a tint**: the surface is a shared wave
  field (four directional waves, ~4 degree slope) that tilts the normal and
  fades out once a wave is shorter than a pixel, so the sea keeps its
  glitter instead of aliasing into sparkle noise. Light travelling under
  water is attenuated by **Beer-Lambert over the distance actually
  traversed** — pale turquoise over sand, blue-black in the deep — and the
  sun's shadow ray is attenuated by the same depth, not by a flat tint. The
  path tracer tracks the medium it is in, so a body of water is walked
  through as one body (two interfaces, however thick it is) and an eye under
  the surface starts its path already submerged.
- **Swimming**: buoyancy follows Archimedes — the displaced volume pushes up
  in proportion to how much of the player's 0.6 x 2.0 x 0.6 box is under
  water, so a body floats with the head out and has to swim to come up fast.
  Water drags the movement, `Space` swims up and `C` down, entering or
  leaving the surface throws a splash of droplets, and the whole image is
  attenuated and tinted when the eye goes under.
- **Flowing water**: water the player places is a *source* and feeds a
  bounded small-block particle fluid that runs at 120 Hz with a per-tick
  particle budget, so a big spill settles instead of stalling the frame.
  A placed water or sand block breaks into 8^3 small particles. The particles
  are the authoritative state and are voxelized back for rendering and saving;
  water spreads into a layer and evaporates in clear weather, sand keeps a
  pile with an angle of repose. A fluid that comes to rest is *baked*: it
  stops simulating and waits for the world. A block broken or placed next to
  it wakes it up again: the pool flows into the hole, the sand falls, and it
  bakes once more when it has settled. The sea and the lakes are scenery:
  they are not sources and never drain. Sources are journalled with the save,
  the flow
  they produce is derived (and carried by the chunk snapshots), so a reload
  brings the whole thing back.
- **Day/night cycle** (speed adjustable in options), procedural sky with sun
  and moon, stars at night, and wind-driven clouds — planar cirrus and a
  volumetric slab, with three quality levels (off / planar / volumetric).
- **Revelation atmosphere, clouds, volumetric fog & light** (ported from
  `temp/shaders`; `atmo_model 2` / `atmo model revelation`, the default):
  Preetham-turbidity physical sky with exponential Rayleigh/Mie/ozone density
  and a multi-scattering approximation; low cumulus, cirrus/cirrocumulus and
  altostratus cloud layers with cloud shadows; height-falloff wind-noise
  volumetric fog with sun optical depth, cloud shadowing and light shafts.
  Persistent **atmospheric entities** can be spawned at any position with
  parameters: `cloud` (cumulus/cirrus/storm), `fog`, `light` (volumetric god
  ray) and `atmosphere`. In game use `atmo spawn cloud x y z radius=.. height=..
  density=.. coverage=.. color=r,g,b subtype=storm`, `atmo list`,
  `atmo remove <id>`, `atmo clear`; agents use MCP `spawn_atmo_entity` /
  `spawn_volumetric_entity`, `list_atmo_entities`, `remove_atmo_entity` or the
  CLI `atmo-spawn` / `atmo-list` / `atmo-remove`. Entities are journalled as
  `REC_ATMO_ADD/DEL` and snapshotted to `atmo.bin` on save.
- **Sandbox editing**: one block item per material with a `Shift`+wheel
  adjustable placement size (large / medium / small), plus resizable spheres;
  a semi-transparent placement preview shows the exact target voxel (red when
  blocked), and a full medium block breaks as a unit. AABB physics with fly
  mode (double-tap jump).
- **Three edit tools** (`Tab` cycles): **SINGLE** — the classic crosshair,
  break / place one item; **BRUSH** — held-button painting and erasing in
  12 Hz dabs, `B` toggles a free voxel blob and a sphere, `Shift`+wheel
  resizes; **DEFINE** — `CURSOR` drags a box selection that transforms with
  the same ops the Python SDK offers (`R` rotate / `M` mirror, then an axis
  key, `G` nudge onto the face under the crosshair, `S` scale, `P` stamp,
  `Del` clear), while `HAND` right-click physicalizes the selection into a
  rigid body, hold-left grabs and drags one, and a tap shoves it with an
  impulse at the hit point. A bottom-right status panel shows the held item
  and its size, the active tool and the current weather.
- **Inventory (hotbar + backpack, 45 slots)**: the 9-slot hotbar plus a
  4×9 backpack aligned on its columns. Hold `Alt` and the column above the
  selected slot lifts out of it with a staggered slide-up animation; the
  wheel walks a cursor up and down the column, and releasing `Alt`
  collapses it and **swaps** the cell under the cursor with the hotbar slot
  (the cursor starts on the hotbar itself — no scroll, no swap). With the
  catalog open (`E`) the whole backpack shows above the hotbar and items
  **drag** from the catalog into any slot (or move between slots); a click
  on a catalog entry does nothing on its own. The item only lands where it
  is dropped. The catalog is a scrollable grid with category tabs (the
  wheel scrolls it), and the window is laid out in bands (title, tabs, grid,
  backpack, hint line) so nothing ever overlaps.
  The backpack persists with the scene (`state.bin`, `VWS5`).
- **Voxel rigid bodies**: a physicalized region becomes one body — mass
  from the voxel count, centre of mass and box inertia from the voxel
  distribution, quaternion orientation. Collisions resolve with impulses
  applied at the contact point (a corner hit spins the body), body-to-body
  impulse exchange conserves momentum exactly, and bodies sleep and bake
  back into the save when they settle. A body the player created (the
  DEFINE tool's HAND, the console's `bodies spawn`) is never baked: it stays
  a physical entity, keeps its cells in the world and can be grabbed and
  shoved again at any time. The player is a physical entity of
  mass 2.0: shoving a light crate barely slows you, a falling body carries
  real momentum.
- **Per-material ground physics**: every material carries a friction
  (ice 0.04 slick, mud 0.95 full grip) and an air drag (foliage flutters
  down, stone drops). The material under the feet sets the player's grip —
  on slick surfaces the wish velocity blends in slowly and you keep
  sliding after letting go of the keys.
- **Weather**: a biome-driven state machine picks from clear, cloudy,
  overcast, rain, storm, snow and fog, and eases every render parameter
  over ~10 s — cloud density and cumulonimbus towers (dome profile with an
  anvil top, charcoal storm bases), overcast sun dimming and a grey sheet
  of sky, aerial fog on the primary ray, wind, and rain / snow particles
  that only spawn in open air. `VOXELRT_WEATHER=<0..6>` pins a state.
- **Break debris**: destroyed voxels burst into sun-lit particle cubes with
  real voxel collision (they fall, bounce and settle on whatever is below);
  light blocks scatter glowing embers. Debris, the voxel outline and the
  placement preview are all occluded correctly by the ray-traced scene via a
  per-pixel depth map.
- **Rendering optimizations**: empty-chunk occupancy skip, sphere BVH,
  batched edits, separate indirect-ray budget, depth/normal-validated
  motion history, and optional lower-frequency cloud cache (default off;
  faster but softer cloud edges). On compatible single-GPU systems CUDA
  writes directly into GL pixel buffers; unsupported peer access uses a
  safe host-readback fallback.
- **Dual-GPU rendering** (split-frame): two NVIDIA cards can render
  horizontal frame bands concurrently; the strategy (single GPU 0 / GPU 1 /
  dual + split ratio) is configurable in OPTIONS → INFRA and applies live.
- **Infra hardware monitor** (OPTIONS → INFRA): per-GPU model and
  utilization, VRAM and RAM composition bars (other apps / VoxelRT / free),
  powered by NVML loaded with `dlopen` — no hard driver dependency.
- **Multi-scene persistence**: create, rename, delete and open scenes from
  the main menu (Continue resumes the last one). New scenes choose a preset:
  **Demo** (the current procedural world + test platform), **Random**
  (infinite procedural terrain without demo structures) or **Void** (empty
  world with a single Light block at 0,0,0). Saves grow linearly with
  exploration: per-set chunk snapshots plus an incremental edit journal.
  `v2sl` / the MCP server can manage and create scenes with the same presets.
- **Left-docked menus** with borderless translucent glass buttons (teal
  Continue/Resume, colourless otherwise, whitening on hover), rebindable
  keys, and in-game options grouped in Graphics / Renderer / Overlay / Infra
  / Keybind tabs. The Overlay tab tunes the crosshair, voxel outline and
  placement preview (on/off, width, brightness, opacity). The whole UI is
  animated — screens cross-fade and slide, the hotbar selection glides
  between slots, toggles morph between their two colours — and a full-screen
  overlay (pause / options) stops the path tracer entirely: the world holds
  its last frame while the UI runs at 60 Hz, so dragging a slider stays
  smooth even at the heaviest preset.
- **Scene loading with a progress bar**: opening a scene shows a progress UI
  (over the animated menu world) while the edit journal replays incrementally
  and CPU window preparation runs in the background. Saved non-empty chunks
  from the whole scene are preloaded into the cache (empty snapshots are
  skipped); while flying/free-falling fast only chunks inside the camera
  frustum are strongly loaded, and the deferred ones are filled in as soon as
  the speed drops. The final GPU upload can still produce a brief pause.
- **Scrollable scene list**: the scene picker scrolls row by row with the
  wheel and shows a slim scrollbar for the current position.
- **Render pipeline options**: quality presets (Low…Ultra), paths-per-pixel,
  trace distance, bounce depth, sun shadows, indirect GI, contact AO, cloud
  density / wind, tonemap curve (Reinhard / ACES / AgX), denoiser strength
  and radius, fixed RNG seed, temporal accumulation cap, and two temporal
  filtering strategies (Classic EMA vs Fast burst + freeze).
- **A low-spec route for weaker GPUs**: one switch (`LOW SPEC`) turns the
  path tracer into a cheap direct-lighting renderer. No bounce is traced, so
  the indirect light comes from a hemisphere ambient term and cheap contact
  occlusion instead; the frame is deterministic, so it needs no temporal
  history and no denoiser; and a bloom pyramid takes the denoiser's place.
  The sky keeps its volumetric clouds, because the deterministic frame reads
  them from the baked cache. At 1280x720 this is about **4.9x faster** than
  the default (30.8 ms -> 6.2 ms per frame on an RTX 2080 Ti). The mode
  never rewrites the settings you chose: it overrides the frame only, so
  switching it off brings your previous look back untouched.

## Building

Requirements:

- Linux with X11 and GL/GLX development headers
- NVIDIA GPU with the CUDA Toolkit (sm_75 by default)
- CMake ≥ 3.18, C++17 / CUDA 17

```sh
./tools/build.sh
ctest --test-dir build --output-on-failure
# Optional: archive existing settings and saves before installing
VOXELRT_BACKUP_SAVES=1 ./tools/deploy.sh /path/to/runtime
```

This produces:

- `build/voxelrt`  — the game (X11 + GLX window)
- `build/voxeltest` — offline multi-view PPM renderer (no X11)
- `build/voxelregress` — headless GPU regression tests (DDA, dual, OptiX)
- `build/voxelwatertest` — headless water tests: the shared wave field (CPU vs GPU), buoyancy, swimming and the fluid simulation
- `build/entitytest` — headless rigid-body tests: physicalize, fall, impulses, sleep and bake
- `build/voxelbench` — reproducible image and timing benchmarks
- `build/rt3bench` — VoxelRT3 spike: RT-core throughput and acceleration-structure build times (see `docs/rt-core-engine-plan.md`)
- `build/rt3meshbench` — VoxelRT3 GPU mesher: compares the GPU greedy mesher against the CPU mesher chunk by chunk
- `build/rt3_regress_test` — VoxelRT3 backend: the far-LOD proxies, blocks and spheres placed at runtime, window slides
- `build/rt3_material_test` — VoxelRT3 backend: every material against the reference image (sun + shadows + GI + sky)

`voxelbench --rt3 1` renders with the VoxelRT3 backend (cell GAS -> cluster IAS -> TLAS).

Run the game:

```sh
./build/voxelrt
```

If your GPU is not Turing (sm_75), pass the right architecture:

```sh
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86
```

## Frame rate, resolution and render engine

The **RENDER** tab groups everything that changes the render pipeline,
ordered from the largest change to the smallest:

- **TRACE MODE** - `CLEAN` (one deterministic sample per frame, no temporal
  history) or `RANDOM` (path-traced accumulation).
- **LOW SPEC** - the cheap route for weaker GPUs: no traced bounce, a
  hemisphere ambient plus contact occlusion instead, no denoiser, and a
  bloom pyramid. While it is on it overrides the rest of this tab.
- **QUALITY PRESET** - samples / denoiser / temporal scheme.
- **Resolution** - RENDER SCALE, ADAPTIVE RES, RESOLUTION MULT.
- **Ray budget** - TRACE DIST, SAMPLES, BOUNCES.
- **Lighting** - SHADOWS, GI, AO, LIGHT CACHE.
- **Post** - DENOISER, strength/radius, TEMPORAL, REPROJECT, BURST, FREEZE,
  MAX ACCUM, RNG SEED.
- **SKY & CLOUDS** - atmosphere model and scattering, cloud quality, cache
  and the four cloud layers.
- **SUN, MOON, STARS** - blackbody temperatures, moon orbit, star mode,
  aurora.
- **FOG & RAINBOW** - volumetric fog, aerial haze, time-of-day fog, rainbow.
- **WORLD & GEOMETRY** - RENDER DISTANCE, LOD, LOD START, FAR LOD RADIUS,
  SUBDIV POOL.
- **OUTPUT & PACING** - TONEMAP, FOV, BRIGHTNESS, CONTRAST, TIME SPEED,
  MAX FPS, VSYNC, RENDER ENGINE.

The other tabs are **INTERFACE** (crosshair, voxel outline, placement
preview), **HARDWARE** (GPU strategy and the live hardware monitor),
**CONTROLS** (key bindings) and **LEGAL**.

**INTERFACE** also chooses the main-menu background: **HOME BACKGROUND** is
the ray-traced sandbox or a slideshow. The sandbox backdrop is released as
soon as a scene is loaded - it holds a window mirror, a chunk cache and a
probe cache as big as the game's, and it must not compete with the game
world for that memory; the menu builds it again when it is shown. The
slideshow scans
`config/slideshow` next to the executable for PNG files, so you can drop your
own images there and press **RESCAN** to pick them up. **SLIDE SECONDS** sets
the dwell time, **SLIDE ORDER** chooses sequential or random playback, and
every change is a 0.5 s fade through black.

Click the left half of a cycling box to step down, the right half to step up.
Every row is saved instantly.

The third backend, RT3 (cell GAS → cluster IAS → TLAS), left the options UI
— it crashed for players and OptiX covers the hardware path. It stays
reachable for development with `VOXELRT_BACKEND=rt3`; a stale selection in
`config.cfg` migrates back to the DDA.

### ADAPTIVE RES

The controller holds the frame rate of the clock in force: the **MAX FPS**
cap, or the display refresh when it is `UNLIMITED` (60 Hz fallback; the
refresh is read through XRandR). It is deliberately conservative:

- **Only rendered frames are measured.** A frozen frame renders nothing, so
  it looks free on the wall clock. Judging it used to walk the scale back to
  100% right after a freeze - and the frame that froze next was the worst
  one. A frozen frame now never moves the scale.
- **The decision is taken once the view has converged.** While the
  accumulation is still running, the frame cost depends on how much
  path-tracing work is in flight; only the settled cost describes the frame
  that will be frozen.
- **The freeze happens at a scale that fits the budget.** When the frame is
  about to freeze (time paused, FREEZE on) and the settled frame is still
  over budget, the scale keeps stepping down *before* the freeze, instead of
  freezing the first converged frame and leaving it that way.
- **Hysteresis, not oscillation.** A settled frame between 75% and 110% of
  the budget holds the scale; only a clear excess steps it down and only
  persistent headroom (1 s of frames under 75%) steps it up by 5% - then it
  measures again before going further. A view never walks back up while it
  is idle.
- **1 spp while moving** - the temporal filter hard-replaces the frame on
  motion, so the extra samples buy nothing; one path per pixel is traced
  while the camera moves and the configured count returns as soon as the
  view settles. Moving frames never move the scale.

The HUD (F3) shows the frame time, the FPS and the effective render
resolution; the smoke runs report the scale as `adaptive`.

When ADAPTIVE RES is turned off the internal resolution is exactly
**RESOLUTION MULT**, so switching the mode back and forth restores the
hand-picked value instead of inheriting the last scale the controller chose.

### Clean frames

`clean` (or `clean_mode 1` in `config.cfg`) switches the renderer to a
deterministic frame: one sample per pixel, no temporal history and no
stochastic shading. Diffuse GI comes from the irradiance probes, refraction
and frost use stable choices, clouds sample the cached sky, and a small FXAA
pass softens the edges. The image is complete on the frame it is drawn, and
two renders of the same view are byte-identical.

The probes are warmed by the loading screen; after a significant daylight
change they fall back to the analytic sun plus sky ambient until the view is
reloaded. The clear sky is baked into a 512x256 directional LUT in eight
bands per frame while the sun moves. Clean mode also keeps the fine-ray
budget at 160 blocks; the far LOD covers beyond it.

`clean off` returns to the path-traced temporal mode.

The **LEGAL** tab lists the licenses of everything bundled or linked
(LanaPixel, NVIDIA OptiX/CUDA); the same text is in
`THIRD_PARTY_NOTICES.md`.

When a tab is taller than the panel the content scrolls smoothly with the
wheel and a scrollbar shows the position.

## Distant rendering and performance options

Near chunks remain detailed. At the default 12-chunk distance, geometry
progressively switches to 2/4-block proxies. Beyond the window the far LOD
is drawn from concentric bands of cells that get coarser with the distance:

| band | cell | covers |
|---|---|---|
| fine ring | 4 blocks | up to 64 chunks around the view |
| chunk band | 8 blocks (one cell per chunk) | up to 256 chunks |
| coarse shell | 16 blocks, doubled as the radius grows | out to **FAR LOD RADIUS** |

Set **LOD START** and **FAR LOD RADIUS** under OPTIONS → RENDER; a zero far
radius disables both. The far radius now goes up to **1024 chunks**; each
band only stores the Y rows that carry something (the air above the terrain
is not stored at all), and the coarse shell keeps its cell count at 512 per
axis, so even the maximum radius needs a few tens of megabytes rather than
gigabytes. The band that carries one cell per chunk also carries the saved
proxies and the live edits - beyond 256 chunks distant edits are procedural
only. The effective radius is at least the near-window half-width plus
8 chunks. Rays that miss the fine geometry have to cross the whole LOD, so a
very large radius costs frame time roughly in proportion (the default 96 is
unchanged); raise it until the frame rate stops being acceptable.

Distant caves and sparse small plants are omitted; the floating sky islands
are carried by the fine ring only, so they fade out beyond it; saved block
edits are represented coarsely, while physics/picking remain exact.

**REPROJECT** (default on) validates moving history against depth, normals
and a color neighborhood. **CLOUD CACHE** (default off) trades softer cloud
edges for less volumetric-cloud work. GI off only dims the ambient term to
15%: diffuse, specular and refraction bounces keep being traced, so the image
gets slightly darker instead of losing its indirect light. For reproducible
GPU-only (no GL/UI/physics) comparisons:

```sh
./build/voxelbench --scene demo --gi 1 --frames 61
./build/voxelbench --scene demo --gi 0 --lod 1 --gpu 2 --frames 61
./build/voxelbench --scene far --lod 1 --image /tmp/far-lod.ppm
```

For the optional single-GPU RT Core backend, keep
`build/rt_optix_kernels.ptx` next to the executable and set
`VOXELRT_BACKEND=optix`. Initial BLAS/TLAS construction for a large
window can take several seconds, so CUDA remains the default. CUDA/GL
interop falls back to host readback on
unsupported hardware or when `VOXELRT_NO_INTEROP=1`.

## Controls

Defaults, rebindable in `ESC → OPTIONS → CONTROLS`.

| Key | Action |
| --- | --- |
| `W A S D` | Move |
| `Space` | Jump; while submerged, swim up |
| `Shift` | Sprint |
| `F` | Toggle fly mode |
| `C` | Fly down; swim down while submerged |
| `E` | Item catalog + backpack (drag items into slots; wheel scrolls) |
| `Alt` (hold) | Lift the inventory column; wheel selects, release swaps with the hotbar slot |
| `X` | Clear selected hotbar slot |
| `1..9` / mouse wheel | Select hotbar slot |
| `Tab` | Cycle the edit tool (single / brush / define) |
| `B` | Brush: blob ↔ sphere; define: cursor ↔ hand |
| `R` `M` `G` `S` `P` `Del` | Define-cursor transforms: rotate / mirror (then an axis key), nudge onto the crosshair face, scale, stamp, clear the selection |
| Left mouse | Break block |
| Right mouse | Place block / sphere |
| `V` (hold) | Zoom (telescope); wheel adjusts zoom depth |
| `Shift` + wheel | Sphere radius when a sphere is held; block placement size (large 1.0 / medium 0.5 / small 0.125) when a block is held |
| `F3` | Toggle the info HUD (absolute coordinates, FPS, day time, play time) |
| `F11` | Toggle fullscreen (the render target follows the window size) |
| `T` or `/` | Command console (`help`, `mv self X Y Z` to teleport, `~` = relative) |
| `Enter` | Toggle the fullscreen map (wheel zooms, WASD/drag pans, `R` recenters) |
| `M` | Toggle the corner minimap (north-up, live heading arrow) |
| `ESC` | Pause menu / back (scenes → options → pause hierarchy) |

## World & persistence

- **Terrain** (TerraForged-inspired): a flat spawn zone, then a layered
  generator — the input domain is **warped** by its own noise so coastlines
  and ridges never align with the lattice; the height is built from three
  separated modules (continentness, an **erosion** field that decides how
  much relief survives, and a ridged multifractal for mountain chains); a
  river network is carved along the zero line of an independent field and
  floods to the sea level. Underground, 3D-noise **strata** band the rock
  column (granite / limestone / basalt over stone), cliffs expose gravel
  scree by slope, deserts sit on sandstone, the snow biome grows permafrost
  with frozen ground and freezes lakes (shallow ones solid to the bottom,
  deep ones under a floating ice sheet), wet forests grow moss, shorelines
  mix clay and mud, and riverbeds are gravel and sand. Biomes follow
  temperature/humidity/elevation (plains, forest, desert, savanna, snow,
  mountains); 3D-noise caves, caverns and near-surface overhangs carve the
  interior; plants and boulders decorate deterministically. Generated per
  chunk from int64-lattice hash noise, seamless at any distance and
  persistable. Terrain materials are referenced **by name** through the
  material table, so `materials.cfg` decides what the world is made of.
- **Scenes** live under `saves/<scene>/`:
  - `meta.bin` — scene metadata (name, created / last opened, play time,
    creation preset)
  - `state.bin` (`VWS5`) — world clock, window origin + local player
    position, velocity/view, hotbar + 36-slot backpack, block placement
    size. Older `VWS4` files still load (the backpack comes up empty).
  - `journal.bin` — incremental edit journal (absolute coordinates),
    replayed on load; compacted into the set files when it grows large.
    It also carries the `REC_WATER_SOURCE` records, so the fluid simulation
    knows which water was placed by the player after a reload
  - `set_<sx>_<sy>_<sz>.bin` — snapshot of one *set* (8×8×8 chunks =
    64×64×64 blocks). Only visited chunks are stored, so saves grow linearly
    with exploration.
- `saves/last.txt` — the last opened scene, for the Continue button.
- `tools/v2sl/` — the `v2sl` package (V2SL, Save Library) reads and edits these
  files directly, without the game: a JSON CLI, an MCP server, bulk
  selection / transformation of voxels, a ruler and alignment checker, and a
  camera that renders the scene (`src/voxelshot.cpp`). Install it with
  `pip install --user -e .`. See
  [tools/v2sl/README.md](tools/v2sl/README.md).
- `config.cfg` — graphics / renderer / infra options and key bindings,
  written on every change.

## Screenshots

Every image above is rendered by the engine itself. The scene is authored
with the same save-format tooling that `v2sl` exposes to agents, then
rendered headlessly:

```bash
cmake --build build --target voxelshot -j$(nproc)

# 1. author the scene: a quartz arch bridge, a sand bar and lamp posts,
#    written straight into a copy of a save as journal records
python3 tools/showcase_build.py --saves /path/to/saves --scene showcase

# 2. render the camera list
bash tools/shoot.sh
```

`showcase_build.py` writes through the save journal — the same format the game
writes — so the scene can also be opened and walked around in the game itself.
The camera list in `shoot.sh` is plain text:
`name|pos x y z|target x y z|daytime|backend`, and `W`/`H`/`SPP`/`FRAMES`
control the output.

## Project layout

```
src/                 game: main loop, world, physics, UI, renderer, config, savegame
  main.cpp           app flow, X11 window, input, HUD, temporal filtering policy
  materials.h/.cpp   the extensible voxel material table (materials.cfg):
                     optical + physical properties per voxel, defaults and parser
  render_device.cuh  shared CUDA/OptiX integrator, materials, sky and far traversal
  renderer.cu        CUDA kernels, denoising, history and GL interop
  rt_optix.cpp       RT Core acceleration structures and pipeline
  rt_optix_kernels.cu  RT intersection and shared raygen entry point
  mesh.cpp           greedy large/small voxel meshing
  bench_render.cpp   repeatable offline benchmark
  test_optimizations.cpp  GPU regression suite
  world.cpp          infinite chunked world + picking + savegame interface
  terrain.cpp        realistic terrain system (heightmap, biomes, caves, decor)
  physics/           the unified particle physics: one fixed-step clock and one
                     impulse solver for every dynamic entity
  physics/player.cpp capsule player body (large + small blocks + spheres,
                     momentum exchange with the rigid bodies and the fluid)
  physics/debris.cpp break-debris particles (voxel collision, GL overlay)
  physics/physics_world.cpp  fixed-step world, debris particle solver,
                     fluid particle view and buoyancy/drag coupling
  physics/solver.cpp shared equal/opposite impulse contact solver + ledger
  physics/rigid.cpp  voxel rigid bodies: impulse dynamics at the contact
                     point, sleep + bake back into the save
  physics/fluid.cpp  the small-block particle fluid (water pressure, sand
                     falling cells, evaporation, voxelization)
  water.h            the shared wave field + water optics constants
                     (one field for the renderer AND the physics)
  test_water.cpp     headless water tests (waves, buoyancy, swimming, fluid)
  tools.cpp          the three edit tools: single, brush, define/hand
                     (the define transforms mirror the v2sl ops)
  weather.cpp        biome-driven weather state machine (clouds, fog,
                     overcast, precipitation), eased over ~10 s
  test_entities.cpp  headless rigid-body tests (entitytest)
  physics/test_particle_physics.cpp  headless solver/particle tests
                     (particletest)
  ui_engine.h/.cpp   the shared UI engine: animation kernel, drawing
                     primitives, screen manager, input dispatch
  ui_game.cpp        hotbar, the Alt inventory column, the item catalog
  ui_main.cpp        main menu + startup title sequence
  ui_scenes.cpp      scene selection (list, text fields, confirms)
  ui_pause.cpp       pause screen
  ui_options.cpp     options (six tabs; infra monitor, keybinds, legal)
                     (legacy GL; left-docked glass-button menus; every
                     screen animates through the engine's easing kernel)
  console.h/.cpp     in-game command console (T or /): mv self X Y Z
                     teleport with `~` relative coords, pos, history
  mapui.h/.cpp       the maps: corner minimap (M) + fullscreen map (Enter);
                     top-down colour view from terrainLODColumn overlaid
                     with the cached chunks near the player, sampled on a
                     worker thread and drawn as one GL texture
  hwinfo.cpp         NVML (dlopen) + /proc hardware monitor for the Infra tab
  savegame.cpp       per-set snapshots + incremental journal + scene management
  config.cpp         config.cfg load/save, render presets, key bindings
  test_render.cpp    offline render test (PPM output, no X11)
tools/build.sh       reproducible CUDA build (sm_75 default)
tools/v2sl/     agent access to the saves: CLI + MCP server, no build needed
  showcase_build.py  authors the screenshot scene straight into a save (journal)
tools/shoot.sh   renders the screenshot camera list with the headless renderer
  v2sl.sh       launcher for the CLI (JSON output; also an MCP server)
  selftest.py        cross-checks the reader against verify_format.cpp
src/voxelshot.cpp    offline renderer for a save scene (drives `v2sl render`)
shader/              GLSL reference shaders for the pipeline implemented in CUDA
tools/bake_font.py   bakes the LanaPixel TTF into src/lanapixel_font.h
```

## Architecture notes

- **Infinite coordinates**: the world extends without bounds in all three
  axes with int64 block coordinates. `World` keeps a sparse chunk cache keyed
  by int64 chunk coords; the render window is recentered (by whole chunks)
  when the player strays too far. Absolute position = window origin (int64,
  exact) + local offset (float); the HUD prints both with two decimals, so
  no bignum library is needed.
- **Hierarchical DDA**: chunk/group occupancy masks skip empty space,
  then the GPU traces 1-unit large blocks with a 3D DDA; cells
  marked `MAT_SUBDIV` recurse into an 8×8×8 small-block grid traced at
  0.125-unit resolution, then analytic spheres are intersected. Medium blocks
  add no representation of their own: they are just 4×4×4 filled small slots,
  which is exactly why different sizes mix and align naturally in one cell.
- **Medium-aware traversal**: the traversal carries the material the ray is
  currently inside. Cells of that same material are the internal faces of one
  continuous body (water next to water) and are walked straight through, and
  the first empty cell is reported as the **exit interface** — so a body of
  water costs two interfaces however thick it is, a refracted ray actually
  enters the medium instead of re-hitting the face it just crossed, and the
  underwater path length (and therefore the Beer-Lambert absorption) is
  measured exactly. The medium test is specialised at compile time, so a ray
  travelling in air compiles to the traversal it always had.
- **Mixed-size editing**: `World::largeCellEmpty` lets a large block overwrite
  a cell whose sub-grid is fully empty, and `Chunk::setSmall` auto-recycles
  the pool slot of a sub-grid that empties out (reverting it to a plain empty
  cell). A medium placement is journaled as one `REC_MEDIUM` record (the
  aligned 4×4×4 group origin) and replayed as 64 small slots; breaking
  detects a complete same-material group and clears it as a unit.
- **Temporal filtering**: camera/world motion resets per-pixel accumulation,
  but validated motion history can be reused (toggle in Renderer options); the Classic mode uses a small EMA while time flows (blend =
  0.12) and true accumulation when paused (blend = 1/N); the Fast mode bursts
  to convergence in a few frames, then uses a small EMA for the moving sun —
  and can freeze path tracing once converged (zero sampling noise; GL UI
  drawing still occurs). `max_accum_frames` caps the effective sample count while the RNG
  frame sequence grows independently so continued rendering never re-samples
  the same noise pattern.
- **Translucent shadow march**: the sun shadow ray steps through glass and
  acrylic surfaces, multiplying a per-crossing tint, and only opaque
  materials block the sun completely.
- **ATrous denoiser**: edge-aware filtering driven by color, albedo and
  normal feature buffers, applied before tonemapping.
- **Multi-GPU**: the frame is split into horizontal bands (with a 16-row
  halo so the ATrous denoiser is seam-free); each device keeps a full world
  mirror, uploads are broadcast, and both bands render concurrently.
  Readback is used only when GL interop/peer access is unavailable.
- **GL overlay occlusion**: the path tracer outputs a per-pixel depth map
  that is blitted into the GL depth buffer every frame; break debris, the
  voxel outline and the placement preview draw against it with a real depth
  test, so nothing bleeds through blocks (the outline used to ignore depth
  and could be seen through geometry).

Implementation notes and reproducible measurements: [`docs/render-optimization.md`](docs/render-optimization.md).
The water model (optics, swimming, the fluid simulation) and its measurements:
[`docs/water.md`](docs/water.md).
The unified particle physics (water/sand small particles, rigid bodies, debris,
120 Hz clock) and how to test it in game:
[`docs/particle-physics.md`](docs/particle-physics.md).

Next-stage engine plan (RT Core grid ray tracing, VoxelRT3): [`docs/rt-core-engine-plan.md`](docs/rt-core-engine-plan.md).

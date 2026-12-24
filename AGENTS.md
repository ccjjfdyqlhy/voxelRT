# AGENTS.md

Notes for AI agents working on this repository.

## Talking to the game saves

The game stores everything under `saves/<scene>/` in plain binary. There is
a tool for that: **`v2sl`** (V2SL, Save Library) - read the docs in
[tools/v2sl/README.md](tools/v2sl/README.md).

    pip install --user -e .        # or just use ./tools/v2sl.sh

    v2sl scenes                 # list the scenes
    v2sl info --scene 2         # summary of a scene
    v2sl get 100 2 64 --scene 2 # read one voxel
    v2sl region --x 96 --y 0 --z 60 --size 16 --text --scene 2
    v2sl find --material Quartz --limit 20 --scene 2
    v2sl select --shape box --x 20 --y 0 --z 20 --size 8 --scene 2
    v2sl transform --shape box --x 20 --y 0 --z 20 --size 8 --op rotate --axis y --turns 1 --scene 2
    v2sl measure --from 20 0 20 --to 30 5 40 --scene 2
    v2sl align --x 21 --y 0 --z 20 --size 8 --scene 2
    v2sl check --x 16 --y 0 --z 16 --size 16 --scene 2
    v2sl render --pos 64 4 70 --target 52 2 40 --out /tmp/shot.ppm
    v2sl set 100 2 64 Quartz --scene 2     # edit one voxel
    v2sl bake --scene 2 --dry-run           # compact the journal

Output is JSON by default (`--text` for ASCII). No build, no CUDA, no
running game required - except for `render`, which drives the
`voxelshot` binary from the normal CUDA build.

The same core is exposed as an MCP server (`v2sl mcp`) with the tools
`list_scenes`, `create_scene`, `delete_scene`, `rename_scene`,
`set_scene_preset`, `list_materials`, `define_material`, `delete_material`,
`scene_info`, `get_voxel`, `get_region`, `get_heightmap`, `get_surface`,
`get_section`, `edit_terrain`, `terrain_diff`, `materialize_site`,
`check_terrain`, `find_material`,
`set_voxel`, `fill_voxels`, `fill_shape`, `list_journal`,
`rollback_journal`, `place_sphere`, `set_water_source`, `get_state`,
`select_voxels`, `transform_voxels`, `measure_points`, `check_alignment`,
`run_build_script`, `render_view`, `spawn_atmo_entity`,
`spawn_volumetric_entity`, `list_atmo_entities`, `remove_atmo_entity`.

### Coordinates - the one thing to get right

| space | unit | example |
|---|---|---|
| **large** | one full block | `(100, 2, 64)` |
| **small** | 1/8 of a block | `(800, 16, 512)` |

The large block containing small `(sx, sy, sz)` is `(sx // 8, sy // 8, sz // 8)`.
A chunk is 8x8x8 large blocks; a set is 8x8x8 chunks (one file per set).
All coordinates are absolute integers. Only *visited* chunks are stored, so
a coordinate outside the stored chunks is procedural terrain, not empty -
reads report `"source": "unsaved"`.

### Selecting and transforming

Selections are `box`, `frame`, `sphere` or `cylinder`. The transform
ops are `translate`, `rotate`, `mirror`, `scale`, `stamp`,
`replace` and `swap`.

* The source is cleared and the target written, unless `--copy` is given.
* The source is cleared **before** the target is written, so an overlapping
  target ends up with the moved content.
* The maths runs in doubled coordinates, so rotating or mirroring an
  **even-sized** selection still lands on the integer lattice.
* Sub-voxel detail travels with its block and turns with it.

### Editing rules

* Edits are appended to the game's own `journal.bin`; the game replays them
  on its next load. Nothing else in the save is touched.
* Close the game before editing. The tool detects a running `voxelrt` and
  refuses (the game's journal compaction would drop records it never read).
* A corrupt journal tail blocks edits - the game stops replaying there.
* `bake` compacts the journal into the set files. It never bakes a chunk
  that is not already stored, because that would replace procedural terrain
  with empty blocks.

### The camera

`render` takes **absolute** block coordinates and drives `voxelshot`
(`src/voxelshot.cpp`), which loads the scene the same way the game does
and renders it with the game's own ray tracer. A PNG is written next to
the PPM (zlib only, no Pillow).

## Verifying a change

    python3 -m v2sl.selftest

cross-checks the Python reader against `tools/v2sl/verify_format.cpp`,
an independent C++ implementation of the same binary format. If the two
disagree about a single voxel, the test fails. It also checks the transform
geometry against hand-computed expectations. Run it after touching
`tools/v2sl/`, and keep it passing.

## Packaging

`setup.cfg` + `pyproject.toml` install the package as `v2sl`:

    pip install --user -e .     # editable, for development
    pip install --user .        # a wheel

The package has no third-party dependencies and finds the game checkout,
its `saves` directory and its `build/` output on its own (see
`tools/v2sl/discovery.py`). The metadata lives in `setup.cfg` so the
package also installs with the setuptools that ships with the distribution.

## The game itself

* C++17 + CUDA/OptiX. Build with `tools/build.sh`; see `README.md`.
* `src/savegame.cpp` owns the save format, `src/world.cpp` the chunk cache
  and the voxel accessors, `src/renderer.h` the format constants
  (`CHUNK`, `SET_CHUNKS`, `SUB_SCALE`, the material id ranges).
* Material ids are defined by `src/materials.h` / `materials.cfg`: built-ins
  1..14 (stable, saves reference them), 16..229 reserved for texture
  materials, 230..239 the tree series (Wood, per-species foliage, Cactus),
  246..255 the natural series (Gravel..Permafrost). The table is
  user-editable, so treat unknown-but-plausible ids as opaque.
* `tools/v2sl/constants.py` mirrors those constants. If you change one
  side, change the other - the self-test will catch it.
* `src/tools.cpp` is the in-game edit layer: single / brush / define tools,
  where the define-tool transforms are the same ops `v2sl transform` offers
  (on the live window). `src/physics/rigid.cpp` physicalizes a selection into a
  voxel rigid body that settles back into the save; `src/weather.cpp` is
  the biome-driven weather state machine.
* `src/voxelshot.cpp` renders a saved scene offline; it is the binary
  behind `v2sl render`.

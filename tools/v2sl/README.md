# V2SL (Save Library) — agent access to the voxelRT2 save files

Read a scene, inspect its voxels and edit it **without starting the game**
and without a CUDA build.

Everything the game stores is plain binary in
`saves/<scene>/`. This package parses that format directly, reproduces the
game's own "snapshot + journal" resolution, and writes edits back in the
game's own journal format — so the game picks them up on its next load, as
if the player had made them.

Two front ends, one core:

* **`v2sl` CLI** — JSON on stdout, ready for any agent with a shell.
* **`v2sl mcp`** — a dependency-free MCP stdio server for agents that
  speak the Model Context Protocol.

---

## Install

    # from the repository (editable, for development)
    pip install --user -e .

    # or as a plain package
    pip install --user .

    # check that it works
    v2sl doctor

The package has **no third-party dependencies** — the save codec, the PNG
writer and the MCP server are all standard library. It finds the game, its
`saves` directory and its build output on its own (see *Discovery*).

The repository also ships a launcher that needs no install at all:

    ./tools/v2sl.sh scenes

---

## Quick start

```bash
# where are the saves?
export PYTHONPATH=tools

# what is there?
python3 -m v2sl scenes
python3 -m v2sl info --scene 2

# read a voxel (large blocks)
python3 -m v2sl get 100 2 64 --scene 2

# look at a region (ASCII, X across, Y down, one slice per Z)
python3 -m v2sl region --x 96 --y 0 --z 60 --size 16 --text --scene 2

# search
python3 -m v2sl find --material Quartz --limit 20 --scene 2

# edit: appends to the journal, the game applies it on the next load
python3 -m v2sl set 100 2 64 Quartz --scene 2
python3 -m v2sl fill --x 0 --y 2 --z 0 --size 8 Quartz --scene 2

# select a region and see what is in it
python3 -m v2sl select --shape box --x 20 --y 0 --z 20 --size 8 --scene 2

# move a whole region
python3 -m v2sl transform --shape box --x 20 --y 0 --z 20 --size 8 \
    --op translate --dx 5 --dy 0 --dz 0 --scene 2

# how far apart are two points, and is it on the grid?
python3 -m v2sl measure --from 20 0 20 --to 30 5 40 --scene 2
python3 -m v2sl align --x 21 --y 0 --z 20 --size 8 --scene 2

# look at the result
python3 -m v2sl render --pos 64 4 70 --target 52 2 40 --out /tmp/shot.ppm --scene 2
```

The saves directory is auto-detected (`./saves`, then `./build/saves`);
override it with `--saves DIR` or the `VOXELSAVE_SAVES` environment variable.

---

## The coordinate cheat sheet

This is the one thing that trips everybody up, so read it twice.

| space | unit | used for | example |
|---|---|---|---|
| **large** | one full block | big blocks, terrain, buildings | `(100, 2, 64)` |
| **small** | 1/8 of a block | fine detail, sub-voxel decoration | `(800, 16, 512)` |

* The large block that contains small coordinate `(sx, sy, sz)` is
  `(sx // 8, sy // 8, sz // 8)`.
* A **chunk** is 8x8x8 large blocks (512 cells). A **set** is 8x8x8 chunks,
  i.e. 64x64x64 large blocks, i.e. 512x512x512 small blocks. One set is one
  file, `set_<sx>_<sy>_<sz>.bin`.
* All coordinates are **absolute** — integers, negative allowed. There is no
  "relative to the player" mode.
* The game stores only the chunks it has *visited*. A coordinate outside a
  stored chunk is **not empty** — it is procedurally generated terrain that
  the game recreates on load. `v2sl` reports that as
  `"source": "unsaved"`, and refuses to bake it into the save (see below).

Select the space with `--scale large|small` (default `large`).

---

## How the save resolves

A scene directory holds two overlapping layers:

```
saves/<scene>/
  meta.bin            scene metadata
  state.bin           world state (player, window origin, hotbar,
                      backpack, clock)
  journal.bin         append-only log of every edit ever made
  atmo.bin            optional 'VAT1' snapshot of Revelation atmospheric
                      / volumetric entities (cloud, fog, light, atmosphere)
  set_<sx>_<sy>_<sz>.bin   snapshot of one 64x64x64-block set
```

The game resolves them like this (`src/savegame.cpp`):

1. the set file is pulled into the chunk cache first (`save_set_load_into`),
2. the journal is replayed on top of it (`save_journal_step`),
3. **so the journal always wins.**

`v2sl` reproduces exactly that, including the subtleties:

* a large block in a subdivided cell replaces the cell and drops its
  sub-grid;
* a small voxel inside a *solid* large block is silently dropped by the
  game, so `v2sl` refuses to queue it and tells you why;
* a small voxel that empties a sub-grid turns the cell back into empty.

Every read reports where the value came from:

| `source` | meaning |
|---|---|
| `save` | the value is in the set file |
| `journal` | a later journal edit changed it |
| `unsaved` | the chunk was never visited; the game generates terrain there |

---

## Selecting and transforming

`select` describes a region, `transform` changes it. Both work on a
*selection*, which is one of four shapes:

| shape | needs | meaning |
|---|---|---|
| `box` | `--x --y --z --size` | an axis-aligned box |
| `frame` | `--x --y --z --size --thickness` | the shell of that box |
| `sphere` | `--x --y --z --radius` | a ball |
| `cylinder` | `--x --y --z --radius --height` | a ball squashed along Y |

`--size` accepts `8`, `8 4 8` or `8x4x8`.

    # what is in this box?
    v2sl select --shape box --x 20 --y 0 --z 20 --size 8 --text

    # rotate it a quarter turn about the Y axis
    v2sl transform --shape box --x 20 --y 0 --z 20 --size 8 \
        --op rotate --axis y --turns 1 --scene 2

    # mirror it along X, keeping the original
    v2sl transform --shape box --x 20 --y 0 --z 20 --size 8 \
        --op mirror --axis x --copy --scene 2

    # stamp a copy somewhere else
    v2sl transform --shape box --x 20 --y 0 --z 20 --size 8 \
        --op stamp --target 60 0 60 --copy --scene 2

    # double it in size
    v2sl transform --shape box --x 20 --y 0 --z 20 --size 8 \
        --op scale --factor 2 --scene 2

    # recolour everything inside it
    v2sl transform --shape box --x 20 --y 0 --z 20 --size 8 \
        --op replace --material Gold --scene 2

    # swap two materials inside it
    v2sl transform --shape box --x 20 --y 0 --z 20 --size 8 \
        --op swap --material Gold --with-material Mirror --scene 2

| op | options | meaning |
|---|---|---|
| `translate` | `--dx --dy --dz` | move the content |
| `rotate` | `--axis x|y|z --turns N` | turn it in 90 degree steps |
| `mirror` | `--axis x|y|z` | flip it about the centre |
| `scale` | `--factor N [--anchor center|low]` | grow the pattern |
| `stamp` | `--target X Y Z` | copy it somewhere else |
| `replace` | `--material M` | one material everywhere |
| `swap` | `--material A --with-material B` | exchange two materials |

Rules:

* the source is cleared and the target written, unless `--copy` is given;
* the source is always cleared **before** the target is written, so a target
  that overlaps the source ends up with the moved content;
* the maths runs in doubled coordinates, so rotating or mirroring an
  **even-sized** selection still lands on the integer lattice;
* sub-voxel detail travels with its block: a subdivided cell keeps its
  small voxels, and they turn with it;
* `--dry-run` previews the edit without writing anything.

---

## The ruler and the alignment check

`measure` is the ruler between two points: the distance, the direction, the
chunk and the set each point sits in, and how well both line up with the
world grids.

    v2sl measure --from 20 0 20 --to 30 5 40 --text

`align` checks a **box** against the grids the world is built on — the
block, the medium block (half a block), the chunk (8 blocks) and the set
(64 blocks) — and reports how far off each axis is, plus the value it
would have to snap to.

    v2sl align --x 21 --y 0 --z 20 --size 8 --text

`check` compares a box against **its own content**: where the content
really is, whether it is centred in the box, and whether it is symmetric
about each axis.

    v2sl check --x 16 --y 0 --z 16 --size 16 --text

---

## Camera and rendering

`render` loads a scene and renders it with the game's own ray tracer
(`src/voxelshot.cpp`), from any camera. The coordinates are **absolute
block coordinates**, so the agent does not have to know about the internal
window origin.

    # one view
    v2sl render --pos 64 4 70 --target 52 2 40 --out /tmp/shot.ppm

    # from where the player was standing, with the saved view direction
    v2sl render --player --out /tmp/player.ppm

    # several views at once (px,py,pz,tx,ty,tz), repeatable
    v2sl render --pos 64 8 80 --target 52 2 40 \
        --shot "64,8,60,52,2,40" --shot "64,4,40,52,2,40" --out /tmp/views.ppm

The output is a PPM; the tool also writes a **PNG** next to it (the PNG
writer is a few lines of zlib, no Pillow needed).

| option | meaning |
|---|---|
| `--pos X Y Z` | camera position, absolute |
| `--target X Y Z` | what to look at, absolute |
| `--yaw` / `--pitch` | view direction in radians, instead of a target |
| `--player` | use the position and view stored in `state.bin` |
| `--shot` | extra view `px,py,pz,tx,ty,tz`, repeatable |
| `--width` / `--height` | image size (default 960x540) |
| `--frames` | accumulated samples (default 64) |
| `--spp` | paths per pixel per frame |
| `--fov` | field of view in degrees (default 70) |
| `--daytime` | world clock, e.g. 210 for mid-morning |
| `--exposure` / `--contrast` | tone mapping |
| `--dist` | render distance in chunks (default 32) |
| `--backend` | `dda`, `optix` or `rt3` |

Rendering needs the `voxelshot` binary, which is part of the normal CUDA
build (`tools/build.sh`). `v2sl render --auto-build` builds it if it
is missing.

---

## Editing

Every edit is **appended to `journal.bin`** in the game's own record format.
That is the same thing the game does when you place a block, so:

* the game applies the edit on its next load, with no special support code;
* the edit survives a journal compaction, because the game bakes the
  journal into the set files;
* nothing else in the save is touched.

Safety rules the tool enforces:

* it refuses to append when the journal has a **corrupt tail** — the game
  stops replaying there, so appended records would be ignored;
* it warns when the **game is running** (`/proc` scan) because the game's
  own compaction could drop records it never read. Close the game, or pass
  `--force`;
* it writes are `fsync`ed, and the set-file rewrite is atomic
  (write to a temp file, then `rename`).

Use `--dry-run` to preview what an edit would do.

### The `bake` command

The journal grows with every edit. `bake` compacts it into the set files —
the same thing the game does when the journal passes 8 MiB:

```bash
python3 -m v2sl bake --scene 2 --dry-run     # preview
python3 -m v2sl bake --scene 2
```

Rules that keep it safe:

* only chunks that are **already stored** are baked — writing a chunk that
  only exists in the journal would replace procedurally generated terrain
  with empty blocks, so those records stay in the journal;
* water-source, atmospheric-entity add/remove records have no home in the
  set files, so they always stay in the journal (the game snapshots live
  entities to `atmo.bin` on save);
* sphere records are folded into the set files' sphere lists;
* the set files are written **first** and the journal **last**. Replaying a
  record twice writes the same value again, so a crash in the middle stays
  consistent.

---

## Terrain sculpting

The terrain tools edit a small-block height field and compile it to the
cheapest journal records the save format supports. Only changed cells are
written, so a site can be polished repeatedly.

- `get_surface` reads small-block surface heights and top materials for a
  rectangle. `unit="small"` uses 1/8-block coordinates and heights; `unit="large"`
  matches the legacy whole-block heightmap.
- `get_section` reads a vertical material profile along one X or Z line.
- `edit_terrain` opens a tile on large-block XZ bounds and applies structured
  operations in small-block units.
- `check_terrain` reports height range, slope histogram and isolated holes.
- In `run_build_script`, `t = b.terrain(x0, z0, x1, z1)` returns the same tile
  object. Call its methods and the script commits one journal transaction.
  Don't mix `b.terrain` with direct voxel writes in the same script.

Available operations:

| operation | effect |
|---|---|
| `set_height` | set masked columns to one height |
| `add_height` | add a signed height delta |
| `flatten` | blend columns towards a flat height |
| `smooth` | box-smooth the height field |
| `erode` | thermal or slope erosion |
| `terrace` | quantize heights to steps |
| `noise` | add deterministic fbm detail |
| `ramp` / `cliff` | linear height ramp, optional corridor |
| `carve_river` | lower terrain along a polyline |
| `carve_basin` | lower an elliptical basin |
| `paint` | override top material by depth and slope |
| `strata` | top-down material layer stack |
| `preserve` | skip a small-coordinate box during compile |
| `carve_sphere` | carve a 3D sphere (caves, pits) |
| `add_sphere_volume` | add a 3D sphere (overhangs, arches) |
| `volume_sphere` | carve or fill a sphere |
| `carve_tunnel` | carve/fill a capsule between two points |

Masks can be `box`, `ellipse` (with optional `falloff`) or `polygon` in
absolute small-block coordinates.

The compiler emits `REC_LARGE` for uniform cells, `REC_MEDIUM` for aligned
4x4x4 full groups and `REC_SMALL` only for leftovers. When a whole subdivided
cell is cheaper, it emits one `REC_SUBDIV_CELL` record (537 bytes, game
build from this revision required; pass `native_subdiv=false` or
`--legacy-encoding` for older games). It diffs against the current save and
journal state, chooses the cheapest encoding, and reports record counts and
bytes on `dry_run`.

`terrain_diff` previews an op list and returns per-column height deltas
without writing. `edit_terrain` supports `include_diff=true` and
`bake=true` (compact the journal into set files after committing).

`materialize_site` / `v2sl materialize` runs the game's own generator through
`voxelshot --materialize` and writes the requested chunk box into set files.
Use it before reading procedural terrain with `get_surface`, so polishing
operates on the real generated surface. The game must be closed and
`voxelshot` must be rebuilt after this revision.

```bash
v2sl surface --x 0 --z 0 --size 16 --unit small --y-min 0 --y-max 64
v2sl terrain --x0 0 --z0 0 --x1 3 --z1 3 --y-min 0 --y-max 64 \
    --ops '[{"op":"flatten","height":24},{"op":"strata","layers":[["Grass",1],["Dirt",2],["Stone",null]]}]'
v2sl check-terrain --x0 0 --z0 0 --x1 3 --z1 3 --y-min 0 --y-max 64
v2sl materialize --x0 0 --z0 0 --x1 3 --z1 3 --y0 -1 --y1 4
```

## CLI reference

```
v2sl scenes                       list the scenes
v2sl surface --x --z --size N     read small-block surface heights
v2sl terrain --x0 --z0 --x1 --z1 --ops JSON  apply terrain ops
v2sl check-terrain --x0 --z0 --x1 --z1       inspect terrain slopes/holes
v2sl materialize --x0 --z0 --x1 --z1         generate procedural chunks
v2sl scene-create NAME [--preset demo|random|void]
v2sl scene-delete NAME
v2sl scene-rename OLD NEW
v2sl scene-preset NAME PRESET
v2sl materials                    list materials.cfg
v2sl material-define NAME [--json '{...}'] [--kind ...] [--color R G B]
                                  [--friction F] [--density D] ...
v2sl material-delete NAME         remove a section from materials.cfg
v2sl info                         summary of a scene
v2sl get X Y Z [--scale small]    read one voxel
v2sl region --x --y --z --size N  dump a cubic region
v2sl find [--material M]          search for a material
v2sl journal [--limit N] [--tail] list the raw journal records
v2sl select ...                   describe a selection
v2sl transform ... --op OP        transform a whole selection
v2sl measure --from .. --to ..    ruler between two points
v2sl align --x --y --z --size N   grid alignment of a box
v2sl check --x --y --z --size N   content, centring and symmetry of a box
v2sl render ...                   render the scene from a camera
v2sl set X Y Z MATERIAL           write one voxel
v2sl fill --x --y --z --size N M  write a cubic block
v2sl sphere --x --y --z --radius R M [--remove]
v2sl water --x --y --z [--remove] add/remove a water source
v2sl atmo-spawn KIND X Y Z [--radius --height --density --coverage
    --intensity --color r g b --dir x y z --noise-scale --anisotropy
    --subtype cumulus|cirrus|storm --seed N] [--dry-run] [--force]
v2sl atmo-list                    list atmospheric / volumetric entities
v2sl atmo-remove ID               remove an atmospheric entity
v2sl state [--set key=value]      read or patch state.bin
v2sl bake [--dry-run]             compact the journal
v2sl doctor                       check the environment
v2sl mcp                          run the MCP server
```

Global flags work before *and* after the subcommand:
`--saves DIR`, `--scene NAME`, `--text`.

Output is JSON by default. `--text` switches to a human/ASCII rendering.
Exit codes: `0` ok, `1` error, `2` an edit was refused.

### Materials

`Empty`, `Quartz`, `Mirror`, `Gold`, `Glass`, `Acrylic`, `Light`, `Stone`,
`Dirt`, `Plant`, `Grass`, `Sand`, `Snow`, `Water`, plus `Texture<N>` for the
per-voxel textures (ids 16..255). Numeric ids are accepted too.

The table is data in `materials.cfg` (next to `config.cfg`). Each `[Name]`
section accepts optical keys (`kind`, `color`, `icon_color`, `tint`, `ior`,
`frost`, `emission`) and physical keys (`solid`, `liquid`, `plant`,
`natural`, `friction`, `drag`, `restitution`, `density`). The `v2sl`
material tools / `define_material` edit this file while preserving all
other sections and comments; the game picks the changes up on its next
launch and `v2sl` resolves the new names immediately.

### Scene presets

`create_scene` / `scene-create` takes one of three presets:

| preset | fresh scene contents |
|---|---|
| `demo` (default) | current demo world with the test platform / structures |
| `random` | infinite procedural terrain, no demo structures |
| `void` | no procedural terrain; one `Light` block at `(0,0,0)` |

The preset is stored in `meta.bin` (appended after the old 92-byte header,
so older scenes read as `demo`). `delete_scene`, `rename_scene` and
`set_scene_preset` manage existing saves.

---

## Discovery

The package finds the game on its own, so it works from the repository, from
an editable install and from a wheel. In order:

1. `--saves DIR`, then `$VOXELSAVE_SAVES`;
2. `./saves` and `./build/saves` under the working directory;
3. the same under every voxelRT2 checkout found by walking up from the
   working directory and from the package itself (a checkout is recognised
   by `CMakeLists.txt` plus `src/savegame.cpp`);
4. a saves directory that actually contains a scene wins over an empty one.

The `voxelshot` binary is looked up in `$VOXELSHOT_BIN`, then in the
`build/` directory of every checkout found, then on `PATH`.

---

## MCP server

```bash
python3 -m v2sl mcp
```

Client configuration:

```json
{
  "mcpServers": {
    "v2sl": {
      "command": "python3",
      "args": ["-m", "v2sl", "mcp"],
      "cwd": "/path/to/voxelRT2"
    }
  }
}
```

Tools: `list_scenes`, `create_scene`, `delete_scene`, `rename_scene`,
`set_scene_preset`, `list_materials`, `define_material`, `delete_material`,
`scene_info`, `get_voxel`, `get_region`, `get_heightmap`, `get_surface`,
`get_section`, `edit_terrain`, `terrain_diff`, `materialize_site`,
`check_terrain`, `find_material`,
`set_voxel`, `fill_voxels`, `fill_shape`, `list_journal`,
`rollback_journal`, `place_sphere`, `set_water_source`,
`spawn_atmo_entity`, `spawn_volumetric_entity`, `list_atmo_entities`,
`remove_atmo_entity`, `get_state`,
`select_voxels`, `transform_voxels`, `measure_points`, `check_alignment`,
`run_build_script`, `render_view`.

### Atmosphere / volumetric entities

The Revelation Shaders port adds four persisted atmospheric entity kinds,
spawnable at any absolute position with explicit parameters:

| kind | effect |
|---|---|
| `cloud` | local volumetric cumulus / cirrus / storm cloud (`subtype`) |
| `fog` | local volumetric fog / haze volume |
| `light` | volumetric light shaft / god ray (`dir`, `radius`, `height`) |
| `atmosphere` | local physical Rayleigh/Mie scattering bubble |

`v2sl atmo-spawn cloud 55 40 30 --radius 18 --height 20 --density 1.5
--coverage 0.9 --color 1 0.8 0.7 --subtype storm` appends a `REC_ATMO_ADD`
record; the game replays it on load and saves the entity into `atmo.bin`.
The MCP equivalents are `spawn_atmo_entity` (alias
`spawn_volumetric_entity`), `list_atmo_entities` and `remove_atmo_entity`.
Inside the game the console command is `atmo spawn <kind> <x> <y> <z>
[key=value ...]`, with `atmo list`, `atmo remove <id>`, `atmo clear` and
`atmo model classic|eclipse|revelation`.

Resources: `v2sl://guide` (coordinate + workflow guide), `v2sl://materials`
(material table), `v2sl://scene/<name>/info` (scene summary).

### Scene-as-Code for building models

`run_build_script` is the high-bandwidth path for LLM agents: instead of
sending one coordinate per voxel, send a short Python program that uses the
fixed builder SDK (`b.box`, `b.frame`, `b.sphere`, `b.cylinder`, `b.line`,
`b.noise2d`, `b.fbm`, `b.top`, ...). The server rasterizes the primitives,
coalesces writes per cell, drops unchanged cells and appends **one** journal
transaction. Script errors, timeouts, budget overruns or conflicts write
nothing; `dry_run=true` returns stats, bounds, material counts and a
connected-component / floating-part check first.

Typical loop:

1. `get_heightmap` around the site (find ground `y` and material).
2. `run_build_script` with `dry_run=true`, inspect bounds/stats/validation.
3. `run_build_script` to commit; the result includes `journal_bytes_before`
   for `rollback_journal` if you want to undo an iteration.
4. `render_view` with `bounds=[x0,y0,z0,x1,y1,z1]` and
   `views=["iso","front","top"]` for auto-framed PNG feedback (the MCP
   response embeds images as well as file paths).
5. Re-run an edited script: unchanged cells are skipped, so the journal only
   receives the diff.

`get_region` defaults to compact ASCII slices with a material legend and
`axis="y"` for horizontal floor plans; `format="cells"` returns the legacy
per-voxel arrays.

The server is plain JSON-RPC 2.0 over stdio with no third-party
dependencies, so it runs anywhere `python3` does. It caches `Scene` objects
between calls and refreshes them when the save files change.

---

## Python API

```python
from v2sl import Scene, list_scenes
from v2sl import edit, measure, render, discovery

scene = Scene(discovery.find_saves_root(), "2")
scene.info()                        # summary
scene.voxel_large(100, 2, 64)       # {"material": 1, "source": "save", ...}
scene.voxel_small(800, 16, 512)     # 1/8-block resolution
scene.region_grid(x, y, z, 8, 8, 8) # fast nested scan
scene.find("Quartz", limit=50)      # search

records, applied, skipped = scene.plan_set_large(100, 2, 64, 1)
scene.append_records(records)       # raises EditRefused if unsafe

sel = edit.make_selection("box", x=20, y=0, z=20, size=(8, 8, 8))
edit.apply_transform(scene, sel, "rotate", {"axis": "y", "turns": 1})
measure.measure(scene, (20, 0, 20), (30, 5, 40))
render.render(discovery.find_saves_root(), "2",
              camera={"pos": [64, 4, 70], "target": [52, 2, 40]})
```

`plan_*` never touches the disk; `append_records` does.

---

## Correctness

The format was reverse-engineered from `src/savegame.cpp`,
`src/world.cpp` and `src/renderer.h`, and is checked against an independent
C++ implementation of the same format
(`verify_format.cpp`, written from the game's own reader without any game
headers):

```bash
python3 tools/v2sl/selftest.py
```

It compares thousands of random large and small voxels between the two
implementations, round-trips the codecs, and verifies that an edit written
by this tool is visible to the game's own reader.

The C++ side is built with whatever compiler is found: `g++`, `clang++` or
MSVC's `cl` (which needs a developer shell on `PATH`). `verify_format.cpp`
uses `std::filesystem`, so it builds on Linux and Windows alike.

---

## Files

```
tools/v2sl/
  constants.py     format constants and the material table
  codec.py         readers/writers for meta, state, set and journal files
  scene.py         the merged view, queries, edit path and scene presets
  edit.py          selections and bulk transformations
  builder.py       Scene-as-Code build SDK and sandboxed script runner
  terrain.py       small-block height-field ops and batched cell compiler
  materials_cfg.py materials.cfg reader/writer (optical + physics keys)
  measure.py       the ruler, the alignment checker and heightmap
  render.py        camera control, the voxelshot driver and the PNG writer
  discovery.py     finding the game, its saves and its build output
  commands.py      the command handlers
  cli.py           the command line interface
  mcp.py           the MCP stdio server
  selftest.py      cross-checks against the C++ implementation
  verify_format.cpp   independent C++ reader used by the self-test
src/voxelshot.cpp     offline renderer for a save scene
setup.cfg / pyproject.toml   packaging
```

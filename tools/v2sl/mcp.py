# A dependency-free MCP (Model Context Protocol) server over stdio.
#
# The protocol is JSON-RPC 2.0 with newline-delimited messages, which is
# what MCP uses on a stdio transport.  No third-party packages are needed,
# so this runs anywhere python3 does.
#
#   python3 -m v2sl mcp            # or: v2sl mcp
#
# Example client configuration:
#
#   {
#     "mcpServers": {
#       "v2sl": {
#         "command": "python3",
#         "args": ["-m", "v2sl", "mcp"],
#         "cwd": "/path/to/voxelRT2"
#       }
#     }
#   }

import base64
import json
import math
import os
import sys
import time

from . import atmo as atmo_mod
from . import builder as builder_mod
from . import codec
from . import constants as C
from . import edit
from . import materials_cfg
from . import measure
from . import render
from . import scene as scene_mod
from . import terrain as terrain_mod
from .scene import Scene, list_scenes, last_scene, EditRefused

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "v2sl"
SERVER_VERSION = "1.1.0"

# Visible single-character glyphs used for compact region / heightmap views.
_GLYPHS = list(".#@%&*+-=~:;!|/\\?()[]{}<>abcdefghijklmnopqrstuvwxyz"
               "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")

_GUIDE = """# voxelRT2 v2sl MCP guide

Coordinates are absolute integers in large blocks unless `scale="small"`:
  * large: 1 unit = one full block
  * small: 1 unit = 1/8 block; large block of (sx,sy,sz) is (sx//8, sy//8, sz//8)
  * Y is up. Chunks are 8x8x8 large blocks; a set is 64x64x64 large blocks.
  * Unsaved chunks are procedural terrain; edits there warn and `bake` keeps
    them in the journal.

Best workflow for models larger than a handful of blocks:
  1. `get_heightmap` around the site (find ground y and material).
  2. `run_build_script` with a short Scene-as-Code program:
       def build(b):
           b.box(x0, y0, z0, x1, y1, z1, "Stone")
           b.frame(..., "Quartz", thickness=1)
           b.sphere(cx, cy, cz, r, "Gold")
           b.cylinder(cx, cy, cz, r, height, "Wood", axis="y")
           b.line(...); b.set(...); b.fill(...)
       The script gets `b` (alias `v`), `math`, safe builtins and its own
       `print`.  Writes coalesce per cell, unchanged cells are skipped and
       one journal transaction is appended.  Use `dry_run=true` first to
       inspect bounds, material counts and floating-component validation.
  3. `render_view` with `bounds=[x0,y0,z0,x1,y1,z1]` and
     `views=["iso","front","top"]` to auto-frame and get PNG images back.
  4. Iterate with another script (use `journal_bytes_before` for rollback).

Scene saves:
  * `create_scene(name, preset)` creates a save directory.  Presets:
      demo   - current default world with the test platform / demo structures
      random - infinite procedural terrain, no demo structures
      void   - empty world with one Light block at (0,0,0), starts flying near it
  * `delete_scene`, `rename_scene`, `set_scene_preset` manage existing saves;
    `list_scenes` / `scene_info` report the scene preset.

High-resolution terrain:
  * `get_surface` reads small-block surface heights and materials in a
    rectangle (unit='small' uses 1/8-block coordinates; unit='large' matches
    the legacy heightmap).
  * `edit_terrain` opens a small-block terrain tile on large-block XZ bounds
    and applies structured ops: set_height, add_height, flatten, smooth,
    erode, terrace, noise, ramp, cliff, carve_river, carve_basin, paint,
    strata, preserve, carve_sphere, add_sphere_volume, volume_sphere,
    carve_tunnel.  Heights and op x/z/y coordinates are in small-block units.
    dry_run=true reports record counts and bytes without writing;
    include_diff=true adds per-column height deltas.  `terrain_diff` previews
    the same diff without touching the save.
  * `materialize_site` runs the game's own generator for a chunk box and
    writes set files, so procedural terrain can be sampled before polishing.
  * Inside `run_build_script`, `t = b.terrain(x0, z0, x1, z1)` returns the
    same tile object; call the same op methods on it, then the server
    compiles the tile to the cheapest REC_LARGE / REC_MEDIUM / REC_SMALL
    records in one journal transaction.  Do not mix b.terrain with direct
    voxel writes in the same script.
  * `check_terrain` reports slope histogram and isolated holes; use
    `get_section` for a vertical material profile.

Atmosphere & volumetric entities (Revelation Shaders):
  * `spawn_atmo_entity(kind, x, y, z, ...)` (alias `spawn_volumetric_entity`)
    places a persistent atmospheric entity at absolute block coordinates:
    kind = cloud | fog | light | atmosphere.
    Keys: radius, height, density, coverage, intensity, color=[r,g,b],
    dir=[x,y,z], noise_scale, anisotropy, subtype=cumulus|cirrus|storm, seed.
    Written as REC_ATMO_ADD journal records; the game replays them on load.
  * `list_atmo_entities` returns the live atmo.bin + journal entities.
  * `remove_atmo_entity(id)` appends REC_ATMO_DEL.
  * The in-game equivalent is `atmo spawn ...`, `atmo list`, `atmo remove`.

Materials:
  * `list_materials` / `define_material` / `delete_material` edit the game's
    materials.cfg (via the same config file the game loads at startup).
  * Optical keys: kind (diffuse|metal|dielectric|emissive), color, icon_color,
    tint, ior, frost, emission.
  * Physical keys: solid, liquid, plant, natural, friction, drag, restitution,
    density.  New materials auto-pick a free id (15, 239..245); updates of
    built-in names keep their built-in id.  Changes apply on the next game
    launch; v2sl adopts the new names immediately.
"""


def _parse_size(value, default=None, minimum=1, maximum=64):
    if value is None:
        value = default
    if value is None:
        value = (1, 1, 1)
    if isinstance(value, bool):
        raise ValueError("size must be an integer or [x,y,z]")
    if isinstance(value, int):
        nums = [value, value, value]
    elif isinstance(value, str):
        text = value.strip().lower().replace(",", " ")
        if "x" in text:
            parts = [p for p in text.split("x") if p != ""]
        else:
            parts = text.split()
        nums = [int(p, 0) for p in parts]
        if len(nums) == 1:
            nums = nums * 3
    elif isinstance(value, (list, tuple)):
        nums = [int(v) for v in value]
        if len(nums) == 1:
            nums = nums * 3
    else:
        raise ValueError("size must be an integer or [x,y,z]")
    if len(nums) != 3:
        raise ValueError("size must have 1 or 3 values, got %r" % (value,))
    if any(n < minimum or n > maximum for n in nums):
        raise ValueError("size axes must be %d..%d, got %r"
                         % (minimum, maximum, nums))
    return tuple(nums)


def _material(name):
    if isinstance(name, bool):
        raise ValueError("material must be a name or id")
    mid = C.mat_id(name)
    if mid is None:
        raise ValueError("unknown material: %r" % (name,))
    if mid == C.MAT_SUBDIV:
        raise ValueError("Subdiv is an internal marker, not a material")
    return mid


class MCPServer:
    def __init__(self, root, materials_path=None):
        self.root = root
        self.client_info = None
        self._scenes = {}
        self._render_seq = 0
        self._materials_override = materials_path
        try:
            materials_cfg.load_into_constants(self.materials_path())
        except Exception:
            # A broken user materials.cfg must not prevent the server from
            # starting; material tools will report the problem on demand.
            pass

    def materials_path(self):
        if self._materials_override:
            return os.path.abspath(self._materials_override)
        return materials_cfg.find_materials_path()

    # -- helpers -------------------------------------------------------
    def scene(self, name=None):
        if not name:
            name = last_scene(self.root)
        if not name:
            raise ValueError("no scene given and no last scene found in %s" % self.root)
        scene = self._scenes.get(name)
        if scene is not None and scene.exists():
            scene.refresh_if_changed()
            return scene
        scene = Scene(self.root, name)
        if not scene.exists():
            raise ValueError("scene %r not found in %s" % (name, self.root))
        self._scenes[name] = scene
        return scene

    def scene_list(self):
        out = []
        for meta in list_scenes(self.root):
            out.append({
                "name": meta["name"],
                "directory": meta.get("directory"),
                "created": meta.get("created"),
                "lastOpened": meta.get("lastOpened"),
                "playSeconds": meta.get("playSeconds"),
                "preset": meta.get("preset", "demo"),
                "preset_id": meta.get("preset_id", 0),
            })
        return out

    def _render_out(self, scene_name):
        self._render_seq += 1
        folder = os.path.join("/tmp", "v2sl-render",
                              str(scene_name).replace(os.sep, "_") or "scene")
        os.makedirs(folder, exist_ok=True)
        return os.path.join(folder, "view_%d_%d.ppm"
                            % (time.time_ns(), self._render_seq))

    def _camera_from_bounds(self, bounds, views, fov, margin):
        if isinstance(bounds, dict):
            lo = bounds.get("min")
            hi = bounds.get("max")
        elif (isinstance(bounds, (list, tuple)) and len(bounds) == 2
              and isinstance(bounds[0], (list, tuple))):
            lo, hi = bounds[0], bounds[1]
        elif isinstance(bounds, (list, tuple)) and len(bounds) == 6:
            lo, hi = bounds[:3], bounds[3:]
        else:
            raise ValueError("bounds must be [x0,y0,z0,x1,y1,z1] or "
                             "[[x0,y0,z0],[x1,y1,z1]]")
        lo = [float(v) for v in lo]
        hi = [float(v) for v in hi]
        lo, hi = [min(lo[i], hi[i]) for i in range(3)], \
                 [max(lo[i], hi[i]) for i in range(3)]
        center = [(lo[i] + hi[i]) / 2.0 for i in range(3)]
        extent = [hi[i] - lo[i] + 1.0 for i in range(3)]
        radius = max(1.0, 0.5 * sum(e * e for e in extent) ** 0.5)
        half = max(0.05, min(1.55, float(fov) * 0.5 * math.pi / 180.0))
        dist = radius / max(0.05, math.sin(half)) * float(margin)
        dirs = {
            "iso": (1.0, 0.85, 1.0),
            "iso2": (-1.0, 0.85, 1.0),
            "front": (0.0, 0.15, 1.0),
            "back": (0.0, 0.15, -1.0),
            "left": (-1.0, 0.15, 0.0),
            "right": (1.0, 0.15, 0.0),
            "top": (0.0, 1.0, 0.0),
            "bottom": (0.0, -1.0, 0.0),
        }
        if isinstance(views, str):
            views = [views]
        if not views:
            views = ["iso"]
        shots = []
        for view in views:
            if isinstance(view, str) and view.count(",") == 5:
                shots.append(view)
                continue
            vec = dirs.get(str(view).lower())
            if vec is None:
                raise ValueError("unknown view %r (use iso, iso2, front, back, "
                                 "left, right, top, bottom)" % (view,))
            norm = sum(v * v for v in vec) ** 0.5
            pos = [center[i] + vec[i] / norm * dist for i in range(3)]
            shots.append("%.4f,%.4f,%.4f,%.4f,%.4f,%.4f"
                         % (pos[0], pos[1], pos[2],
                            center[0], center[1], center[2]))
        return {"shots": shots}

    def _selection(self, args):
        size = args.get("size")
        if size is not None:
            size = _parse_size(size, minimum=1, maximum=4096)
        return edit.make_selection(
            args.get("shape", "box"),
            x=args.get("x"), y=args.get("y"), z=args.get("z"),
            size=size, radius=args.get("radius"),
            height=args.get("height"), thickness=args.get("thickness", 1),
            scale=args.get("scale", "large"))

    # -- tool schemas --------------------------------------------------
    def tool_defs(self):
        scene_prop = {"type": "string",
                      "description": "scene name (default: the last opened one)"}
        scale_prop = {
            "type": "string", "enum": ["large", "small"], "default": "large",
            "description": "coordinate scale: 'large' = whole blocks (1 unit = 1 "
                           "block); 'small' = 1/8 block (large block = coord//8)"}
        size_prop = {
            "oneOf": [
                {"type": "integer", "minimum": 1},
                {"type": "array", "items": {"type": "integer", "minimum": 1},
                 "minItems": 1, "maxItems": 3},
            ],
            "description": "one edge (cube) or [sx,sy,sz]"}
        vector3_prop = {"type": "array", "items": {"type": "number"},
                        "minItems": 3, "maxItems": 3}
        return [
            {"name": "list_scenes",
             "description": "List the saved scenes of this voxelRT2 install, "
                            "including each scene's creation preset.",
             "inputSchema": {"type": "object", "properties": {}}},
            {"name": "create_scene",
             "description": "Create a new scene save. preset='demo' (default: "
                            "current demo world with test platform), 'random' "
                            "(infinite procedural terrain without demo "
                            "structures), or 'void' (empty world with a single "
                            "Light block at 0,0,0).",
             "inputSchema": {"type": "object",
                              "required": ["name"],
                              "properties": {
                                  "name": {"type": "string",
                                           "description": "1..40 chars: letters, digits, space, _ -"},
                                  "preset": {"type": "string",
                                             "enum": ["demo", "random", "void"],
                                             "default": "demo"}}}},
            {"name": "delete_scene",
             "description": "Delete a scene save directory and all its files.",
             "inputSchema": {"type": "object",
                              "required": ["name"],
                              "properties": {"name": {"type": "string"}}}},
            {"name": "rename_scene",
             "description": "Rename a scene save (updates meta.bin and last.txt).",
             "inputSchema": {"type": "object",
                              "required": ["old_name", "new_name"],
                              "properties": {
                                  "old_name": {"type": "string"},
                                  "new_name": {"type": "string"}}}},
            {"name": "set_scene_preset",
             "description": "Change the stored preset of an existing scene "
                            "(demo / random / void). New terrain only takes "
                            "effect on a fresh scene; void also suppresses "
                            "terrain generation on its next load.",
             "inputSchema": {"type": "object",
                              "required": ["name", "preset"],
                              "properties": {
                                  "name": {"type": "string"},
                                  "preset": {"type": "string",
                                             "enum": ["demo", "random", "void"]}}}},
            {"name": "list_materials",
             "description": "List the material table from materials.cfg "
                            "(optical + physical properties, ids, names, free "
                            "ids available for new materials).",
             "inputSchema": {"type": "object", "properties": {}}},
            {"name": "define_material",
             "description": ("Create or update a material section in "
                             "materials.cfg. Supports optical keys (kind="
                             "diffuse|metal|dielectric|emissive, color, "
                             "icon_color, tint, ior, frost, emission) and "
                             "physical keys (solid, liquid, plant, natural, "
                             "friction, drag, restitution, density). Omit id "
                             "to pick a free id; update a built-in by using its "
                             "name. Changes are written to the config file and "
                             "apply on the next game launch; v2sl resolves the "
                             "new name immediately."),
             "inputSchema": {"type": "object",
                              "required": ["name"],
                              "properties": {
                                  "name": {"type": "string"},
                                  "id": {"type": "integer", "minimum": 1, "maximum": 255},
                                  "kind": {"type": "string",
                                           "enum": ["diffuse", "metal", "dielectric", "emissive"]},
                                  "color": vector3_prop,
                                  "icon_color": vector3_prop,
                                  "tint": vector3_prop,
                                  "ior": {"type": "number"},
                                  "frost": {"type": "number"},
                                  "emission": {"type": "number"},
                                  "solid": {"type": "boolean"},
                                  "liquid": {"type": "boolean"},
                                  "plant": {"type": "boolean"},
                                  "natural": {"type": "boolean"},
                                  "friction": {"type": "number"},
                                  "drag": {"type": "number"},
                                  "restitution": {"type": "number"},
                                  "density": {"type": "number"}}}},
            {"name": "delete_material",
             "description": "Remove a material section (by name or id) from "
                            "materials.cfg. Built-ins removed from the file "
                            "revert to their built-in defaults.",
             "inputSchema": {"type": "object",
                              "required": ["name"],
                              "properties": {"name": {"type": "string"}}}},
            {"name": "scene_info",
             "description": "Summary of a scene: metadata, player state, material "
                            "histogram, chunk bounds and journal status.",
             "inputSchema": {"type": "object",
                              "properties": {"scene": scene_prop}}},
            {"name": "get_voxel",
             "description": "Read one voxel. 'large' coordinates are whole blocks, "
                            "'small' coordinates are 1/8 of a block. Returns the "
                            "material id/name and whether it came from save, "
                            "journal or unsaved procedural terrain.",
             "inputSchema": {"type": "object",
                              "required": ["x", "y", "z"],
                              "properties": {"x": {"type": "integer"},
                                             "y": {"type": "integer"},
                                             "z": {"type": "integer"},
                                             "scale": scale_prop,
                                             "scene": scene_prop}}},
            {"name": "get_region",
             "description": "Read a box of voxels. By default returns a token-"
                            "efficient ASCII slice view (legend + horizontal, "
                            "vertical or side slices via axis='y'|'z'|'x'); set "
                            "format='cells' for the legacy per-cell [material, "
                            "source] arrays. Use axis='y' for floor plans.",
             "inputSchema": {"type": "object",
                              "required": ["x", "y", "z"],
                              "properties": {"x": {"type": "integer"},
                                             "y": {"type": "integer"},
                                             "z": {"type": "integer"},
                                             "size": size_prop,
                                             "scale": scale_prop,
                                             "axis": {"type": "string",
                                                      "enum": ["z", "y", "x"],
                                                      "default": "z",
                                                      "description": "slices are stacked along this axis"},
                                             "format": {"type": "string",
                                                        "enum": ["compact", "cells"],
                                                        "default": "compact"},
                                             "scene": scene_prop}}},
            {"name": "get_heightmap",
             "description": "Find the topmost solid voxel for each column in an "
                            "x/z rectangle. Use this before building to find the "
                            "ground height and material (rows are z_desc, "
                            "columns x_asc; materials use a glyph legend).",
             "inputSchema": {"type": "object",
                              "required": ["x", "z"],
                              "properties": {"x": {"type": "integer"},
                                             "z": {"type": "integer"},
                                             "size": size_prop,
                                             "y_min": {"type": "integer", "default": -32},
                                             "y_max": {"type": "integer", "default": 128},
                                             "ignore": {"type": "array",
                                                        "items": {"type": "string"},
                                                        "description": "materials to skip, e.g. ['Water']"},
                                             "ignore_water": {"type": "boolean", "default": False},
                                             "scene": scene_prop}}},
            {"name": "get_surface",
             "description": "Read small-block surface heights and top materials "
                            "for an x/z rectangle. unit='small' (default) uses "
                            "1/8-block coordinates and heights; unit='large' uses "
                            "whole-block columns. Returns compact material glyphs "
                            "and per-row height arrays.",
             "inputSchema": {"type": "object",
                              "required": ["x", "z"],
                              "properties": {"x": {"type": "integer"},
                                             "z": {"type": "integer"},
                                             "size": size_prop,
                                             "unit": {"type": "string",
                                                      "enum": ["small", "large"],
                                                      "default": "small"},
                                             "y_min": {"type": "integer"},
                                             "y_max": {"type": "integer"},
                                             "ignore": {"type": "array",
                                                        "items": {"type": "string"}},
                                             "ignore_water": {"type": "boolean",
                                                              "default": False},
                                             "scene": scene_prop}}},
            {"name": "get_section",
             "description": "Read a vertical material profile along an X or Z "
                            "line. Returns top-down material layers per column.",
             "inputSchema": {"type": "object",
                              "required": ["axis", "x", "y", "z", "length"],
                              "properties": {"axis": {"type": "string",
                                                      "enum": ["x", "z"],
                                                      "default": "x"},
                                             "x": {"type": "integer"},
                                             "y": {"type": "integer"},
                                             "z": {"type": "integer"},
                                             "length": {"type": "integer",
                                                        "minimum": 1, "maximum": 256},
                                             "depth": {"type": "integer", "default": 64},
                                             "unit": {"type": "string",
                                                      "enum": ["small", "large"],
                                                      "default": "small"},
                                             "ignore": {"type": "array",
                                                        "items": {"type": "string"}},
                                             "scene": scene_prop}}},
            {"name": "edit_terrain",
             "description": ("Edit a small-block height field on large-block XZ "
                             "bounds [x0..x1, z0..z1]. Ops use small-block heights "
                             "and x/z coordinates; materials can have depth layers. "
                             "Available ops: set_height, add_height/raise_height, "
                             "flatten, smooth, erode, terrace, noise, ramp/cliff, "
                             "carve_river, carve_basin, paint, strata, preserve, "
                             "carve_sphere, add_sphere_volume, volume_sphere, "
                             "carve_tunnel (small-block 3D). "
                             "Masks: box, ellipse (with falloff), polygon. Only "
                             "changed cells are encoded (REC_LARGE / REC_MEDIUM / "
                             "REC_SMALL) in one journal transaction. Use dry_run "
                             "first to inspect record counts and bytes."),
             "inputSchema": {"type": "object",
                              "required": ["x0", "z0", "x1", "z1", "ops"],
                              "properties": {
                                  "x0": {"type": "integer"},
                                  "z0": {"type": "integer"},
                                  "x1": {"type": "integer"},
                                  "z1": {"type": "integer"},
                                  "y_min": {"type": "integer",
                                            "description": "small-block y floor"},
                                  "y_max": {"type": "integer",
                                            "description": "small-block y ceiling"},
                                  "base_y": {"type": "integer",
                                             "description": "fill floor for newly created columns"},
                                  "ignore": {"type": "array",
                                             "items": {"type": "string"}},
                                  "ops": {"type": "array",
                                          "items": {"type": "object"}},
                                  "dry_run": {"type": "boolean", "default": False},
                                  "include_diff": {"type": "boolean", "default": False},
                                  "native_subdiv": {"type": "boolean", "default": True,
                                                    "description": "emit REC_SUBDIV_CELL when it is the cheapest encoding (needs updated game)"},
                                  "bake": {"type": "boolean", "default": False,
                                           "description": "compact the journal into set files after committing"},
                                  "scene": scene_prop}}},
            {"name": "terrain_diff",
             "description": "Preview an edit_terrain op list without writing: "
                            "returns record counts and per-column height deltas "
                            "(z_desc rows, small-block units; 0 = unchanged). "
                            "Use this to polish locally and inspect the exact "
                            "height change before committing.",
             "inputSchema": {"type": "object",
                              "required": ["x0", "z0", "x1", "z1", "ops"],
                              "properties": {
                                  "x0": {"type": "integer"},
                                  "z0": {"type": "integer"},
                                  "x1": {"type": "integer"},
                                  "z1": {"type": "integer"},
                                  "y_min": {"type": "integer"},
                                  "y_max": {"type": "integer"},
                                  "base_y": {"type": "integer"},
                                  "ignore": {"type": "array",
                                             "items": {"type": "string"}},
                                  "ops": {"type": "array",
                                          "items": {"type": "object"}},
                                  "native_subdiv": {"type": "boolean",
                                                    "default": True},
                                  "scene": scene_prop}}},
            {"name": "materialize_site",
             "description": ("Generate procedural terrain chunks for a box and "
                             "write them into set files using the game's own "
                             "terrain generator (voxelshot --materialize). "
                             "Requires the game to be closed and an updated "
                             "voxelshot build. Coordinates are large blocks; "
                             "y0/y1 default to -4..8."),
             "inputSchema": {"type": "object",
                              "required": ["x0", "z0", "x1", "z1"],
                              "properties": {"x0": {"type": "integer"},
                                             "y0": {"type": "integer", "default": -4},
                                             "z0": {"type": "integer"},
                                             "x1": {"type": "integer"},
                                             "y1": {"type": "integer", "default": 8},
                                             "z1": {"type": "integer"},
                                             "auto_build": {"type": "boolean",
                                                            "default": False},
                                             "force": {"type": "boolean",
                                                       "default": False},
                                             "scene": scene_prop}}},
            {"name": "check_terrain",
             "description": "Inspect a small-block terrain site: height range, "
                            "slope histogram, steep edges, isolated holes and "
                            "surface material counts.",
             "inputSchema": {"type": "object",
                              "required": ["x0", "z0", "x1", "z1"],
                              "properties": {"x0": {"type": "integer"},
                                             "z0": {"type": "integer"},
                                             "x1": {"type": "integer"},
                                             "z1": {"type": "integer"},
                                             "y_min": {"type": "integer"},
                                             "y_max": {"type": "integer"},
                                             "scene": scene_prop}}},
            {"name": "find_material",
             "description": "Find stored voxels of a material (Quartz, Stone, "
                            "Gold, Water, ...). Omit material to find any non-empty "
                            "voxel. Useful for inspecting or clearing old work.",
             "inputSchema": {"type": "object",
                              "properties": {"material": {"type": "string"},
                                             "limit": {"type": "integer", "default": 50,
                                                       "minimum": 1, "maximum": 2000},
                                             "scale": scale_prop,
                                             "scene": scene_prop}}},
            {"name": "set_voxel",
             "description": "Write one voxel by appending to the game's journal. "
                            "For many voxels prefer run_build_script (one "
                            "transaction). The game applies changes on its next "
                            "load. Use dry_run to preview.",
             "inputSchema": {"type": "object",
                              "required": ["x", "y", "z", "material"],
                              "properties": {"x": {"type": "integer"},
                                             "y": {"type": "integer"},
                                             "z": {"type": "integer"},
                                             "material": {"type": "string"},
                                             "scale": {"type": "string",
                                                       "enum": ["large", "small", "medium"],
                                                       "default": "large",
                                                       "description": "medium = aligned half-block (4x4x4 small slots)"},
                                             "dry_run": {"type": "boolean", "default": False},
                                             "scene": scene_prop}}},
            {"name": "fill_voxels",
             "description": "Write an axis-aligned box of voxels in one journal "
                            "transaction. size accepts one integer (cube) or "
                            "[sx,sy,sz]. Prefer run_build_script for complex "
                            "models, shapes or multiple primitives.",
             "inputSchema": {"type": "object",
                              "required": ["x", "y", "z", "size", "material"],
                              "properties": {"x": {"type": "integer"},
                                             "y": {"type": "integer"},
                                             "z": {"type": "integer"},
                                             "size": size_prop,
                                             "material": {"type": "string"},
                                             "scale": scale_prop,
                                             "dry_run": {"type": "boolean", "default": False},
                                             "scene": scene_prop}}},
            {"name": "fill_shape",
             "description": "Paint a selection shape (box, frame, sphere or "
                            "cylinder) with one material. Unlike transform_voxels "
                            "this does not need existing content. Sphere / "
                            "cylinder / frame use the same parameters as "
                            "select_voxels.",
             "inputSchema": {"type": "object",
                              "required": ["shape", "x", "y", "z", "material"],
                              "properties": {"shape": {"type": "string",
                                                       "enum": ["box", "sphere", "cylinder", "frame"],
                                                       "default": "box"},
                                             "x": {"type": "integer"},
                                             "y": {"type": "integer"},
                                             "z": {"type": "integer"},
                                             "size": size_prop,
                                             "radius": {"type": "number"},
                                             "height": {"type": "number"},
                                             "thickness": {"type": "integer", "default": 1},
                                             "material": {"type": "string"},
                                             "scale": scale_prop,
                                             "dry_run": {"type": "boolean", "default": False},
                                             "scene": scene_prop}}},
            {"name": "list_journal",
             "description": "List the journal records of a scene (the raw edits "
                            "that are replayed over the saved chunks). The returned "
                            "'bytes' can be passed to rollback_journal.",
             "inputSchema": {"type": "object",
                              "properties": {"limit": {"type": "integer", "default": 100},
                                             "scene": scene_prop}}},
            {"name": "rollback_journal",
             "description": "Truncate the journal back to a previous byte offset "
                            "(record boundary), undoing edits made since then. "
                            "Use journal_bytes_before returned by an edit or bytes "
                            "from list_journal. Refuses while the game is running.",
             "inputSchema": {"type": "object",
                              "required": ["to_bytes"],
                              "properties": {"to_bytes": {"type": "integer"},
                                             "force": {"type": "boolean", "default": False},
                                             "scene": scene_prop}}},
            {"name": "place_sphere",
             "description": "Add or remove a smooth analytic sphere object "
                            "(REC_SPH_ADD/DEL). For a voxelized sphere use "
                            "run_build_script / fill_shape.",
             "inputSchema": {"type": "object",
                              "required": ["x", "y", "z", "radius", "material"],
                              "properties": {"x": {"type": "number"},
                                             "y": {"type": "number"},
                                             "z": {"type": "number"},
                                             "radius": {"type": "number"},
                                             "material": {"type": "string"},
                                             "remove": {"type": "boolean", "default": False},
                                             "dry_run": {"type": "boolean", "default": False},
                                             "scene": scene_prop}}},
            {"name": "set_water_source",
             "description": "Add or remove a water source (feeds the fluid simulation).",
             "inputSchema": {"type": "object",
                              "required": ["x", "y", "z"],
                              "properties": {"x": {"type": "integer"},
                                             "y": {"type": "integer"},
                                             "z": {"type": "integer"},
                                             "remove": {"type": "boolean", "default": False},
                                             "dry_run": {"type": "boolean", "default": False},
                                             "scene": scene_prop}}},
            {"name": "spawn_atmo_entity",
             "description": "Spawn a Revelation atmospheric / volumetric entity "
                            "(REC_ATMO_ADD) at absolute block coordinates. "
                            "kind='cloud' (local cumulus/cirrus/storm volume), "
                            "'fog' (volumetric fog volume), 'light' (volumetric "
                            "god-ray/light shaft) or 'atmosphere' (local "
                            "physical haze bubble). Parameters: radius, height, "
                            "density, coverage, intensity, color=[r,g,b], "
                            "dir=[x,y,z], noise_scale, anisotropy, subtype, seed. "
                            "The game applies it on its next load.",
             "inputSchema": {"type": "object",
                             "required": ["kind", "x", "y", "z"],
                             "properties": {
                                 "kind": {"type": "string",
                                          "description": "cloud|fog|light|atmosphere (aliases accepted)"},
                                 "x": {"type": "number"},
                                 "y": {"type": "number"},
                                 "z": {"type": "number"},
                                 "radius": {"type": "number"},
                                 "height": {"type": "number"},
                                 "density": {"type": "number"},
                                 "coverage": {"type": "number"},
                                 "intensity": {"type": "number"},
                                 "color": {"oneOf": [vector3_prop,
                                                     {"type": "string"}]},
                                 "dir": {"oneOf": [vector3_prop,
                                                   {"type": "string"}]},
                                 "direction": {"oneOf": [vector3_prop,
                                                         {"type": "string"}]},
                                 "noise_scale": {"type": "number"},
                                 "anisotropy": {"type": "number"},
                                 "subtype": {"type": "string",
                                             "description": "cumulus|cirrus|storm (cloud only)"},
                                 "seed": {"type": "integer"},
                                 "id": {"type": "integer"},
                                 "dry_run": {"type": "boolean", "default": False},
                                 "scene": scene_prop}}},
            {"name": "spawn_volumetric_entity",
             "description": "Alias of spawn_atmo_entity: spawn a cloud/fog/light/"
                            "atmosphere volumetric entity at the given position.",
             "inputSchema": {"type": "object",
                             "required": ["kind", "x", "y", "z"],
                             "properties": {
                                 "kind": {"type": "string"},
                                 "x": {"type": "number"},
                                 "y": {"type": "number"},
                                 "z": {"type": "number"},
                                 "radius": {"type": "number"},
                                 "height": {"type": "number"},
                                 "density": {"type": "number"},
                                 "coverage": {"type": "number"},
                                 "intensity": {"type": "number"},
                                 "color": {"oneOf": [vector3_prop, {"type": "string"}]},
                                 "dir": {"oneOf": [vector3_prop, {"type": "string"}]},
                                 "noise_scale": {"type": "number"},
                                 "anisotropy": {"type": "number"},
                                 "subtype": {"type": "string"},
                                 "seed": {"type": "integer"},
                                 "dry_run": {"type": "boolean", "default": False},
                                 "scene": scene_prop}}},
            {"name": "list_atmo_entities",
             "description": "List the atmospheric / volumetric entities of a "
                            "scene (atmo.bin snapshot + journal records).",
             "inputSchema": {"type": "object",
                             "properties": {"scene": scene_prop}}},
            {"name": "remove_atmo_entity",
             "description": "Remove an atmospheric entity by id (REC_ATMO_DEL).",
             "inputSchema": {"type": "object",
                             "required": ["id"],
                             "properties": {
                                 "id": {"type": "integer"},
                                 "dry_run": {"type": "boolean", "default": False},
                                 "scene": scene_prop}}},
            {"name": "get_state",
             "description": "Read the world state (player position, window origin, "
                            "hotbar, backpack, world clock).",
             "inputSchema": {"type": "object", "properties": {"scene": scene_prop}}},
            {"name": "select_voxels",
             "description": "Describe a selection of voxels (box, sphere, cylinder "
                            "or frame) and report its bounds and material counts.",
             "inputSchema": {"type": "object",
                              "properties": {
                                  "shape": {"type": "string",
                                            "enum": ["box", "sphere", "cylinder", "frame"],
                                            "default": "box"},
                                  "x": {"type": "integer"}, "y": {"type": "integer"},
                                  "z": {"type": "integer"},
                                  "size": size_prop,
                                  "radius": {"type": "number"},
                                  "height": {"type": "number"},
                                  "thickness": {"type": "integer", "default": 1},
                                  "scale": scale_prop,
                                  "scene": scene_prop}}},
            {"name": "transform_voxels",
             "description": "Transform an existing selection of voxels: translate, "
                            "rotate, mirror, scale, stamp, replace or swap. Source "
                            "is cleared and result written unless copy is true. "
                            "Rotations use 90-degree turns about the selection "
                            "centre. Use dry_run to preview.",
             "inputSchema": {"type": "object",
                              "required": ["op"],
                              "properties": {
                                  "op": {"type": "string",
                                         "enum": ["translate", "rotate", "mirror", "scale",
                                                  "stamp", "replace", "swap"]},
                                  "shape": {"type": "string",
                                            "enum": ["box", "sphere", "cylinder", "frame"],
                                            "default": "box"},
                                  "x": {"type": "integer"}, "y": {"type": "integer"},
                                  "z": {"type": "integer"},
                                  "size": size_prop,
                                  "radius": {"type": "number"},
                                  "height": {"type": "number"},
                                  "thickness": {"type": "integer", "default": 1},
                                  "axis": {"type": "string", "enum": ["x", "y", "z"]},
                                  "turns": {"type": "integer", "default": 1},
                                  "dx": {"type": "integer"}, "dy": {"type": "integer"},
                                  "dz": {"type": "integer"},
                                  "factor": {"type": "integer"},
                                  "anchor": {"type": "string", "enum": ["center", "low"],
                                             "default": "center"},
                                  "target": vector3_prop,
                                  "material": {"type": "string"},
                                  "with_material": {"type": "string"},
                                  "copy": {"type": "boolean", "default": False},
                                  "dry_run": {"type": "boolean", "default": False},
                                  "scale": scale_prop,
                                  "scene": scene_prop}}},
            {"name": "measure_points",
             "description": "Ruler between two points: distance, direction, the "
                            "chunks and sets they sit in, and how well they line "
                            "up with the world grids.",
             "inputSchema": {"type": "object",
                              "required": ["from", "to"],
                              "properties": {"from": vector3_prop,
                                             "to": vector3_prop,
                                             "scale": scale_prop,
                                             "scene": scene_prop}}},
            {"name": "check_alignment",
             "description": "Check a box against the world grids and against its "
                            "own content: grid alignment, the real content bounds, "
                            "whether the content is centred and whether it is "
                            "symmetric.",
             "inputSchema": {"type": "object",
                              "required": ["x", "y", "z"],
                              "properties": {"x": {"type": "integer"},
                                             "y": {"type": "integer"},
                                             "z": {"type": "integer"},
                                             "size": size_prop,
                                             "scale": scale_prop,
                                             "scene": scene_prop}}},
            {"name": "run_build_script",
             "description": (
                 "Scene-as-Code: execute a short Python build script against a "
                 "fixed voxel SDK and append ALL resulting journal records in one "
                 "transaction. Strongly preferred for building models larger than "
                 "a few blocks: write loops/functions/noise instead of voxel "
                 "coordinates.\n\n"
                 "Script environment: builder `b` (alias `v`), `math`, safe "
                 "builtins, captured `print`. Define `def build(b): ...` or use "
                 "`b` at top level. No imports/files/network. Materials are names "
                 "or ids: 'Empty','Quartz','Mirror','Gold','Glass','Acrylic',"
                 "'Light','Stone','Dirt','Plant','Grass','Sand','Snow','Water', "
                 "'Wood','Leaves','Gravel','Basalt','Ice','Texture<N>' etc.\n\n"
                 "SDK (large-block coordinates unless scale='small'):\n"
                 " b.set(x,y,z,material,scale='large')\n"
                 " b.box(x0,y0,z0,x1,y1,z1,material,scale='large')  # inclusive\n"
                 " b.fill(x,y,z,sx,sy,sz,material,scale='large')\n"
                 " b.frame(x0,y0,z0,x1,y1,z1,material,thickness=1,scale='large')\n"
                 " b.sphere(cx,cy,cz,r,material,scale='large',hollow=False,thickness=1)\n"
                 " b.cylinder(cx,cy,cz,r,height,material,axis='y',scale='large')\n"
                 " b.line(x0,y0,z0,x1,y1,z1,material,scale='large')\n"
                 " b.sphere_object(x,y,z,r,material,remove=False)\n"
                 " b.water_source(x,y,z,remove=False)\n"
                 " b.get(x,y,z) -> name; b.get_id; b.is_solid; "
                 "b.top(x,z,y_max=128,y_min=-32,ignore=())\n"
                 " b.hash(x,z,seed=0); b.noise2d(x,z,scale=1,seed=0); "
                 "b.fbm(x,z,scale=1,octaves=4,seed=0)\n"
                 " b.terrain(x0,z0,x1,z1) -> tile with set_height, add_height, "
                 "flatten, smooth, erode, terrace, noise, ramp, carve_river, "
                 "carve_basin, paint, strata, preserve (small-block heights)\n\n"
                 "Writes coalesce per cell and unchanged cells are skipped. "
                 "dry_run=true validates and returns stats/bounds without writing. "
                 "Validation reports connected components and floating parts. "
                 "Nothing is written if the script errors or times out."),
             "inputSchema": {"type": "object",
                              "required": ["code"],
                              "properties": {
                                  "code": {"type": "string",
                                           "description": "Python build script"},
                                  "dry_run": {"type": "boolean", "default": False},
                                  "timeout": {"type": "number", "default": 10,
                                              "description": "seconds, max 60"},
                                  "max_voxels": {"type": "integer", "default": 200000,
                                                 "description": "edit budget, max 2000000"},
                                  "optimize": {"type": "boolean", "default": True,
                                               "description": "skip edits that do not change a voxel"},
                                  "validate": {"type": "boolean", "default": True,
                                               "description": "connected-component / floating check"},
                                  "native_subdiv": {"type": "boolean", "default": True,
                                                    "description": "emit whole-cell REC_SUBDIV_CELL records when cheapest"},
                                  "scene": scene_prop}}},
            {"name": "render_view",
             "description": (
                 "Render the scene with the game's ray tracer (voxelshot) and "
                 "return PNG files AND image content blocks for vision-capable "
                 "agents. Provide pos+target, player=true, or bounds=[x0,y0,z0,"
                 "x1,y1,z1] for automatic framing. With bounds, views=['iso',"
                 "'front','top',...] renders multiple auto-framed views. Use "
                 "frames=8-16 for quick previews; increase for final output."),
             "inputSchema": {"type": "object",
                              "properties": {
                                  "pos": vector3_prop,
                                  "target": vector3_prop,
                                  "yaw": {"type": "number"},
                                  "pitch": {"type": "number"},
                                  "player": {"type": "boolean", "default": False},
                                  "shot": {"type": "array", "items": {"type": "string"},
                                           "description": "extra views 'px,py,pz,tx,ty,tz'"},
                                  "bounds": {"oneOf":
                                             [{"type": "array", "items": {"type": "number"},
                                               "minItems": 6, "maxItems": 6},
                                              {"type": "array", "minItems": 2,
                                               "maxItems": 2,
                                               "items": {"type": "array",
                                                         "items": {"type": "number"},
                                                         "minItems": 3, "maxItems": 3}}],
                                             "description": "box to auto-frame"},
                                  "views": {"type": "array", "items": {"type": "string"},
                                            "description": "with bounds: iso, iso2, front, back, left, right, top, bottom"},
                                  "margin": {"type": "number", "default": 1.15},
                                  "out": {"type": "string"},
                                  "width": {"type": "integer", "default": 960},
                                  "height": {"type": "integer", "default": 540},
                                  "frames": {"type": "integer", "default": 64},
                                  "spp": {"type": "integer", "default": 1},
                                  "dist": {"oneOf": [
                                      {"type": "integer", "default": 32},
                                      {"type": "array", "minItems": 3,
                                       "maxItems": 3,
                                       "items": {"type": "integer"}}],
                                      "description": "render window: a cubic chunk size, or [cx,cy,cz] chunk sizes for a rectangular window"},
                                  "win_origin": {"oneOf": [
                                      {"type": "array", "minItems": 3,
                                       "maxItems": 3,
                                       "items": {"type": "integer"}},
                                      {"type": "string"}],
                                      "description": "optional window chunk origin [cx,cy,cz] (default: centred on the camera)"},
                                  "fov": {"type": "number", "default": 70},
                                  "exposure": {"type": "number"},
                                  "contrast": {"type": "number"},
                                  "daytime": {"type": "number"},
                                  "trace_dist": {"type": "number",
                                                 "description": "GPU ray trace distance in blocks (default 2048 in voxelshot)"},
                                  "cloud_cover": {"type": "number",
                                                  "description": "multiplier for sky cloud layer coverage"},
                                  "cloud_towers": {"type": "number",
                                                   "description": "cumulonimbus tower amount 0..1"},
                                  "cloud_density": {"type": "number"},
                                  "cloud_height": {"type": "number",
                                                   "description": "multiplier for sky cloud layer heights"},
                                  "overcast": {"type": "number"},
                                  "backend": {"type": "string",
                                              "enum": ["dda", "optix", "rt3"]},
                                  "png": {"type": "boolean", "default": True},
                                  "auto_build": {"type": "boolean", "default": False},
                                  "include_images": {"type": "boolean", "default": True,
                                                     "description": "embed PNG base64 content blocks"},
                                  "scene": scene_prop}}},
        ]

    def _get_surface(self, args):
        scene = self.scene(args.get("scene"))
        x, z = int(args["x"]), int(args["z"])
        if args.get("size") is None:
            nx, nz = (8, 8) if args.get("unit", "small") == "large" else (16, 16)
        else:
            raw = args["size"]
            if (isinstance(raw, (list, tuple)) and len(raw) == 2):
                nx, nz = int(raw[0]), int(raw[1])
            else:
                size = _parse_size(raw, minimum=1, maximum=256)
                nx, nz = size[0], size[2]
            if not (1 <= nx <= 256 and 1 <= nz <= 256):
                raise ValueError("surface size axes must be 1..256")
        ignore = list(args.get("ignore") or [])
        if args.get("ignore_water"):
            ignore.append("Water")
        hm = terrain_mod.surface_map(
            scene, x, z, nx, nz, unit=args.get("unit", "small"),
            y_min=args.get("y_min"), y_max=args.get("y_max"),
            ignore=ignore)
        ids = set()
        for row in hm["rows"]:
            ids.update(row["materials"])
        glyph_of, legend = self._glyph_map(ids)
        if glyph_of is None:
            for row in hm["rows"]:
                row["materials"] = [C.mat_name(m) if m else None
                                    for m in row["materials"]]
            hm["material_names"] = True
        else:
            hm["legend"] = legend
            for row in hm["rows"]:
                row["m"] = "".join(glyph_of[m] for m in row["materials"])
                del row["materials"]
        hm["heights"] = [row["y"] for row in hm["rows"]]
        return hm

    def _edit_terrain(self, args):
        scene = self.scene(args.get("scene"))
        tile = terrain_mod.TerrainTile(
            scene, int(args["x0"]), int(args["z0"]),
            int(args["x1"]), int(args["z1"]),
            y_min=args.get("y_min"), y_max=args.get("y_max"),
            base_y=args.get("base_y"), ignore=args.get("ignore") or ())
        op_results = tile.apply_ops(args.get("ops") or [])
        dry = bool(args.get("dry_run", False))
        native = bool(args.get("native_subdiv", True))
        result, _records = terrain_mod.apply_tile(
            scene, tile, dry_run=dry, use_subdiv_record=native)
        out = {
            "scene": scene.name,
            "dry_run": dry,
            "ops": op_results,
            "surface": tile.stats(),
        }
        out.update({k: v for k, v in result.items()
                    if k not in ("scene", "dry_run")})
        if args.get("include_diff"):
            out["diff"] = tile.height_diff()
        if not dry:
            if args.get("bake"):
                bake = scene.bake(dry_run=False)
                out["bake"] = {
                    "baked_sets": len(bake.get("baked_sets", [])),
                    "kept_records": bake.get("kept_records"),
                    "journal_bytes": scene._journal_size or 0,
                }
                out["journal_bytes"] = scene._journal_size or 0
            out["surface_after"] = terrain_mod.terrain_check(
                scene, tile.x0, tile.z0, tile.x1, tile.z1,
                tile.y_min_small, tile.y_max_small)["surface"]
        return out

    def _terrain_diff(self, args):
        scene = self.scene(args.get("scene"))
        tile = terrain_mod.TerrainTile(
            scene, int(args["x0"]), int(args["z0"]),
            int(args["x1"]), int(args["z1"]),
            y_min=args.get("y_min"), y_max=args.get("y_max"),
            base_y=args.get("base_y"), ignore=args.get("ignore") or ())
        op_results = tile.apply_ops(args.get("ops") or [])
        native = bool(args.get("native_subdiv", True))
        records, report = terrain_mod.compile_tile(
            scene, tile, use_subdiv_record=native)
        return {
            "scene": scene.name,
            "dry_run": True,
            "ops": op_results,
            "stats": report,
            "diff": tile.height_diff(),
            "surface_before": {
                "bounds_large": [tile.x0, tile.z0, tile.x1, tile.z1],
                "size_small": [tile.nx, tile.nz],
                "height_min": min((h for h in tile.orig_height
                                   if h is not None), default=None),
                "height_max": max((h for h in tile.orig_height
                                   if h is not None), default=None),
            },
            "would_append": len(records),
        }

    def _materialize_site(self, args):
        scene = self.scene(args.get("scene"))
        running = scene_mod.game_process_running()
        if running and not args.get("force"):
            raise EditRefused([
                "the game (%s) appears to be running - close it before "
                "materializing chunks or pass force" % running])
        y0 = int(args.get("y0", -4))
        y1 = int(args.get("y1", 8))
        result = render.materialize(
            self.root, scene.name,
            int(args["x0"]), y0, int(args["z0"]),
            int(args["x1"]), y1, int(args["z1"]),
            auto_build=bool(args.get("auto_build", False)))
        scene.reload()
        return result

    # -- region / heightmap formatting ---------------------------------
    def _glyph_map(self, ids):
        ids = sorted(set(ids))
        if len(ids) > len(_GLYPHS):
            return None, None
        legend = {}
        glyph_of = {}
        glyphs = list(_GLYPHS)
        if C.MAT_EMPTY in ids and "." in glyphs:
            glyphs.remove(".")
            glyph_of[C.MAT_EMPTY] = "."
            legend["."] = C.mat_name(C.MAT_EMPTY)
        for mid in ids:
            if mid in glyph_of:
                continue
            glyph = glyphs.pop(0)
            glyph_of[mid] = glyph
            legend[glyph] = C.mat_name(mid)
        return glyph_of, legend

    def _get_region(self, args):
        scene = self.scene(args.get("scene"))
        x, y, z = int(args["x"]), int(args["y"]), int(args["z"])
        sx, sy, sz = _parse_size(args.get("size"), default=8, minimum=1, maximum=64)
        scale = args.get("scale", "large")
        grid = scene.region_grid(x, y, z, sx, sy, sz, scale)
        axis = args.get("axis", "z")
        if axis not in ("x", "y", "z"):
            raise ValueError("axis must be x, y or z")
        fmt = args.get("format", "compact")

        counts = {}
        sources = {}
        ids = set()
        for pz in range(sz):
            for py in range(sy):
                for px in range(sx):
                    mat, src = grid[pz][py][px]
                    ids.add(mat)
                    counts[C.mat_name(mat)] = counts.get(C.mat_name(mat), 0) + 1
                    sources[src] = sources.get(src, 0) + 1

        base = {
            "origin": [x, y, z],
            "size": [sx, sy, sz],
            "scale": scale,
            "format": fmt,
            "counts": counts,
            "sources": sources,
        }
        if fmt == "cells":
            base["materials"] = {str(mid): C.mat_name(mid) for mid in sorted(ids)}
            base["material_names"] = [C.mat_name(mid) for mid in sorted(ids)]
            base["planes"] = [
                {"z": z + pz,
                 "rows": [[[grid[pz][py][px][0], grid[pz][py][px][1]]
                           for px in range(sx)] for py in range(sy)]}
                for pz in range(sz)
            ]
            return base

        glyph_of, legend = self._glyph_map(ids)
        if glyph_of is None:
            base["format"] = "cells"
            base["warning"] = "too many distinct materials for compact glyphs"
            return self._get_region(dict(args, format="cells"))

        def cell(px, py, pz):
            return grid[pz][py][px][0]

        planes = []
        if axis == "z":
            row_axis, row_order, col_axis, col_order = "y", "desc", "x", "asc"
            for pz in range(sz):
                rows = []
                for py in range(sy - 1, -1, -1):
                    rows.append("".join(glyph_of[cell(px, py, pz)]
                                        for px in range(sx)))
                planes.append({"z": z + pz, "rows": rows})
        elif axis == "y":
            row_axis, row_order, col_axis, col_order = "z", "desc", "x", "asc"
            for py in range(sy):
                rows = []
                for pz in range(sz - 1, -1, -1):
                    rows.append("".join(glyph_of[cell(px, py, pz)]
                                        for px in range(sx)))
                planes.append({"y": y + py, "rows": rows})
        else:
            row_axis, row_order, col_axis, col_order = "y", "desc", "z", "asc"
            for px in range(sx):
                rows = []
                for py in range(sy - 1, -1, -1):
                    rows.append("".join(glyph_of[cell(px, py, pz)]
                                        for pz in range(sz)))
                planes.append({"x": x + px, "rows": rows})
        base.update({
            "axis": axis,
            "row_axis": row_axis, "row_order": row_order,
            "col_axis": col_axis, "col_order": col_order,
            "legend": legend,
            "planes": planes,
        })
        return base

    def _heightmap(self, args):
        scene = self.scene(args.get("scene"))
        x, z = int(args["x"]), int(args["z"])
        if args.get("size") is None:
            nx, nz = 8, 8
        else:
            raw = args["size"]
            if (isinstance(raw, (list, tuple)) and len(raw) == 2):
                nx, nz = int(raw[0]), int(raw[1])
            else:
                size = _parse_size(raw, minimum=1, maximum=128)
                nx, nz = size[0], size[2]
            if not (1 <= nx <= 128 and 1 <= nz <= 128):
                raise ValueError("heightmap size axes must be 1..128")
        ignore = list(args.get("ignore") or [])
        if args.get("ignore_water"):
            ignore.append("Water")
        hm = measure.heightmap(scene, x, z, nx, nz,
                               y_min=int(args.get("y_min", -32)),
                               y_max=int(args.get("y_max", 128)),
                               ignore=ignore)
        ids = set()
        for row in hm["rows"]:
            ids.update(row["materials"])
        glyph_of, legend = self._glyph_map(ids)
        if glyph_of is None:
            # Fallback: material names as a list per row.
            for row in hm["rows"]:
                row["materials"] = [C.mat_name(m) if m else None
                                    for m in row["materials"]]
            hm["material_names"] = True
        else:
            hm["legend"] = legend
            for row in hm["rows"]:
                row["m"] = "".join(glyph_of[m] for m in row["materials"])
                del row["materials"]
        hm["size"] = [nx, nz]
        return hm

    # -- tool implementations -----------------------------------------
    def call_tool(self, name, args):
        args = args or {}
        scene_name = args.get("scene")
        if name == "list_scenes":
            return {"scenes": self.scene_list(), "saves_root": self.root}
        if name == "create_scene":
            name_arg = args.get("name")
            result = scene_mod.create_scene(self.root, name_arg,
                                            args.get("preset", "demo"))
            self._scenes.pop(name_arg, None)
            return {"scene": result}
        if name == "delete_scene":
            name_arg = args.get("name")
            cached = self._scenes.pop(name_arg, None)
            if cached is not None:
                cached.close()
            result = scene_mod.delete_scene(self.root, name_arg)
            return result
        if name == "rename_scene":
            old = args.get("old_name")
            new = args.get("new_name")
            for key in (old, new):
                cached = self._scenes.pop(key, None)
                if cached is not None:
                    cached.close()
            result = scene_mod.rename_scene(self.root, old, new)
            return {"scene": result}
        if name == "set_scene_preset":
            name_arg = args.get("name")
            result = scene_mod.set_scene_preset(self.root, name_arg,
                                                args.get("preset"))
            if name_arg in self._scenes:
                self._scenes[name_arg].reload()
            return {"scene": result}
        if name == "list_materials":
            path = self.materials_path()
            materials_cfg.load_into_constants(path)
            return {
                "path": path,
                "materials": materials_cfg.load_materials(path),
                "free_ids": materials_cfg.free_ids(path),
                "notes": "Changes apply on the next game launch; "
                         "v2sl adopts the new names immediately.",
            }
        if name == "define_material":
            path = self.materials_path()
            material_name = args.get("name")
            props = {k: v for k, v in args.items()
                     if k in materials_cfg.ALLOWED_KEYS and k != "name"}
            result = materials_cfg.define_material(path, material_name, **props)
            materials_cfg.load_into_constants(path)
            return result
        if name == "delete_material":
            path = self.materials_path()
            result = materials_cfg.delete_material(path, args.get("name"))
            materials_cfg.load_into_constants(path)
            return result
        if name == "scene_info":
            return self.scene(scene_name).info()
        if name == "get_voxel":
            scene = self.scene(scene_name)
            x, y, z = int(args["x"]), int(args["y"]), int(args["z"])
            if args.get("scale", "large") == "small":
                return scene.voxel_small(x, y, z)
            return scene.voxel_large(x, y, z)
        if name == "get_region":
            return self._get_region(args)
        if name == "get_heightmap":
            return self._heightmap(args)
        if name == "get_surface":
            return self._get_surface(args)
        if name == "get_section":
            scene = self.scene(scene_name)
            length = max(1, min(256, int(args["length"])))
            return terrain_mod.section_small(
                scene, args.get("axis", "x"), int(args["x"]), int(args["z"]),
                int(args["y"]), length, depth=int(args.get("depth", 64)),
                unit=args.get("unit", "small"), ignore=args.get("ignore") or ())
        if name == "edit_terrain":
            return self._edit_terrain(args)
        if name == "terrain_diff":
            return self._terrain_diff(args)
        if name == "materialize_site":
            return self._materialize_site(args)
        if name == "check_terrain":
            scene = self.scene(scene_name)
            return terrain_mod.terrain_check(
                scene, int(args["x0"]), int(args["z0"]),
                int(args["x1"]), int(args["z1"]),
                y_min=args.get("y_min"), y_max=args.get("y_max"))
        if name == "find_material":
            scene = self.scene(scene_name)
            material = args.get("material")
            limit = max(1, min(2000, int(args.get("limit", 50))))
            hits = scene.find(material, limit=limit,
                              scale=args.get("scale", "large"))
            return {"material": material, "count": len(hits), "hits": hits}
        if name == "set_voxel":
            scene = self.scene(scene_name)
            mat = _material(args.get("material"))
            x, y, z = int(args["x"]), int(args["y"]), int(args["z"])
            scale = args.get("scale", "large")
            if scale == "medium":
                records, applied, skipped = scene.plan_set_medium(x, y, z, mat)
            elif scale == "small":
                records, applied, skipped = scene.plan_set_small(x, y, z, mat)
            else:
                records, applied, skipped = scene.plan_set_large(x, y, z, mat)
            result = {"applied": applied, "skipped": skipped,
                      "material": mat, "material_name": C.mat_name(mat)}
            if args.get("dry_run"):
                result["dry_run"] = True
                return result
            result.update(scene.append_records(records))
            return result
        if name == "fill_voxels":
            scene = self.scene(scene_name)
            mat = _material(args.get("material"))
            x, y, z = int(args["x"]), int(args["y"]), int(args["z"])
            sx, sy, sz = _parse_size(args.get("size"), default=8,
                                     minimum=1, maximum=64)
            if args.get("scale", "large") == "small":
                records, applied, skipped = scene.plan_fill_small(
                    x, y, z, sx, sy, sz, mat)
            else:
                records, applied, skipped = scene.plan_fill_large(
                    x, y, z, sx, sy, sz, mat)
            result = {"applied": applied, "skipped": skipped,
                      "material": mat, "material_name": C.mat_name(mat),
                      "size": [sx, sy, sz]}
            if args.get("dry_run"):
                result["dry_run"] = True
                result["records"] = len(records)
                return result
            result.update(scene.append_records(records))
            return result
        if name == "fill_shape":
            scene = self.scene(scene_name)
            mat = _material(args.get("material"))
            sel = self._selection(args)
            dry = bool(args.get("dry_run"))
            report, _ = edit.fill_selection(scene, sel, mat, dry_run=dry)
            return report
        if name == "list_journal":
            scene = self.scene(scene_name)
            limit = max(0, int(args.get("limit", 100)))
            records = scene._records
            return {"records": len(records), "bytes": scene._journal_size or 0,
                    "corrupt_tail_offset": scene._journal_corrupt,
                    "entries": [r.to_dict() for r in records[:limit]]}
        if name == "rollback_journal":
            scene = self.scene(scene_name)
            result = scene.rollback_journal(int(args["to_bytes"]),
                                            force=bool(args.get("force", False)))
            result["scene"] = scene.name
            return result
        if name == "place_sphere":
            scene = self.scene(scene_name)
            mat = _material(args.get("material"))
            x, y, z = float(args["x"]), float(args["y"]), float(args["z"])
            radius = float(args["radius"])
            if args.get("remove"):
                records, applied, skipped = scene.plan_sphere_remove(
                    x, y, z, radius, mat)
            else:
                records, applied, skipped = scene.plan_sphere_add(
                    x, y, z, radius, mat)
            result = {"applied": applied, "skipped": skipped}
            if args.get("dry_run"):
                result["dry_run"] = True
                return result
            result.update(scene.append_records(records))
            return result
        if name == "set_water_source":
            scene = self.scene(scene_name)
            records, applied, skipped = scene.plan_water_source(
                int(args["x"]), int(args["y"]), int(args["z"]),
                not args.get("remove"))
            result = {"applied": applied, "skipped": skipped}
            if args.get("dry_run"):
                result["dry_run"] = True
                return result
            result.update(scene.append_records(records))
            return result
        if name in ("spawn_atmo_entity", "spawn_volumetric_entity"):
            scene = self.scene(scene_name)
            pos = args.get("position", args.get("pos"))
            if pos is not None and not all(k in args for k in ("x", "y", "z")):
                if not isinstance(pos, (list, tuple)) or len(pos) != 3:
                    raise ValueError("position must be [x, y, z]")
                x, y, z = pos
            else:
                x, y, z = args["x"], args["y"], args["z"]
            merged = dict(args.get("params") or {})
            merged.update({k: v for k, v in args.items()
                           if k not in ("kind", "x", "y", "z", "pos",
                                        "position", "params", "scene",
                                        "dry_run", "force")})
            ent = atmo_mod.make_entity(args["kind"], x, y, z, **merged)
            ent["id"] = scene.next_atmo_id()
            records, applied, skipped = scene.plan_atmo_add(ent)
            result = {"entity": ent, "applied": applied, "skipped": skipped}
            if args.get("dry_run"):
                result["dry_run"] = True
                return result
            result.update(scene.append_records(records))
            return result
        if name == "list_atmo_entities":
            scene = self.scene(scene_name)
            ents = scene.live_atmo_entities()
            return {"count": len(ents), "entities": ents}
        if name == "remove_atmo_entity":
            scene = self.scene(scene_name)
            eid = int(args["id"])
            present = any(int(e.get("id", 0)) == eid
                          for e in scene.live_atmo_entities())
            if not present:
                raise ValueError("no atmo entity with id %d" % eid)
            records, applied, skipped = scene.plan_atmo_remove(eid)
            result = {"id": eid, "applied": applied, "skipped": skipped}
            if args.get("dry_run"):
                result["dry_run"] = True
                return result
            result.update(scene.append_records(records))
            return result
        if name == "get_state":
            scene = self.scene(scene_name)
            return {"state": scene.state, "path": scene.state_path}
        if name == "select_voxels":
            scene = self.scene(scene_name)
            sel = self._selection(args)
            payload = edit.collect(scene, sel)
            counts = {}
            source = payload.small if sel.scale == "small" else payload.cells
            for mat in source.values():
                key = C.mat_name(mat)
                counts[key] = counts.get(key, 0) + 1
            out = sel.to_dict()
            out["materials"] = counts
            out["filled_voxels"] = payload.count()
            return out
        if name == "transform_voxels":
            scene = self.scene(scene_name)
            sel = self._selection(args)
            op = args.get("op")
            params = {}
            if op == "translate":
                params = {"dx": int(args.get("dx", 0)),
                          "dy": int(args.get("dy", 0)),
                          "dz": int(args.get("dz", 0))}
            elif op == "rotate":
                params = {"axis": args.get("axis", "y"),
                          "turns": int(args.get("turns", 1))}
            elif op == "mirror":
                params = {"axis": args.get("axis", "x")}
            elif op == "scale":
                params = {"factor": int(args.get("factor", 2)),
                          "anchor": args.get("anchor", "center")}
            elif op == "stamp":
                target = args.get("target")
                if not target:
                    raise ValueError("stamp needs a target")
                params = {"target": tuple(target)}
            elif op == "replace":
                params = {"material": _material(args.get("material"))}
            elif op == "swap":
                a = _material(args.get("material"))
                b = _material(args.get("with_material"))
                params = {"from": a, "to": b}
            else:
                raise ValueError("unknown op: %r" % op)
            dry = bool(args.get("dry_run"))
            if op in ("replace", "swap"):
                report, _ = edit.apply_material_op(scene, sel, op, params,
                                                   dry_run=dry)
            else:
                report, _ = edit.apply_transform(scene, sel, op, params,
                                                 copy=bool(args.get("copy")),
                                                 dry_run=dry)
            report["selection"] = sel.to_dict()
            return report
        if name == "measure_points":
            scene = self.scene(scene_name)
            return measure.measure(scene, tuple(args["from"]), tuple(args["to"]),
                                   scale=args.get("scale", "large"))
        if name == "check_alignment":
            scene = self.scene(scene_name)
            size = args.get("size")
            sx, sy, sz = _parse_size(size, default=1, minimum=1, maximum=4096)
            x, y, z = int(args["x"]), int(args["y"]), int(args["z"])
            lo = (x, y, z)
            hi = (x + sx - 1, y + sy - 1, z + sz - 1)
            return {"alignment": measure.align((lo, hi), args.get("scale", "large")),
                    "content": measure.check(scene, (lo, hi), args.get("scale", "large"))}
        if name == "run_build_script":
            scene = self.scene(scene_name)
            code = args.get("code")
            if code is None:
                code = args.get("script")
            max_voxels = max(1, min(2000000, int(args.get("max_voxels", 200000))))
            timeout = max(0.1, min(60.0, float(args.get("timeout", 10))))
            return builder_mod.run_script(
                scene, code, timeout=timeout, max_voxels=max_voxels,
                optimize=bool(args.get("optimize", True)),
                validate=bool(args.get("validate", True)),
                dry_run=bool(args.get("dry_run", False)),
                native_subdiv=bool(args.get("native_subdiv", True)))
        if name == "render_view":
            scene = self.scene(scene_name)
            bounds = args.get("bounds")
            views = args.get("views")
            camera = {}
            if bounds is not None and not (
                    args.get("pos") or args.get("target") or args.get("player")
                    or args.get("shot")):
                camera = self._camera_from_bounds(
                    bounds, views, float(args.get("fov", 70)),
                    float(args.get("margin", 1.15)))
            else:
                for key in ("pos", "target"):
                    if args.get(key):
                        camera[key] = list(args[key])
                if args.get("yaw") is not None:
                    camera["yaw"] = args["yaw"]
                if args.get("pitch") is not None:
                    camera["pitch"] = args["pitch"]
                if args.get("player"):
                    camera["player"] = True
                if args.get("shot"):
                    camera["shots"] = args["shot"]
                if views and bounds:
                    extra = self._camera_from_bounds(
                        bounds, views, float(args.get("fov", 70)),
                        float(args.get("margin", 1.15)))
                    camera.setdefault("shots", []).extend(extra["shots"])
            if not camera:
                raise ValueError("render needs pos+target, player, bounds or shot")
            out = args.get("out") or self._render_out(scene.name)
            raw_dist = args.get("dist", 32)
            if isinstance(raw_dist, (list, tuple)):
                dist_val = [int(v) for v in raw_dist]
            elif isinstance(raw_dist, str) and "," in raw_dist:
                dist_val = raw_dist
            else:
                dist_val = int(raw_dist)
            win_origin = args.get("win_origin")
            return render.render(
                self.root, scene.name, camera, out=out,
                width=int(args.get("width", 960)),
                height=int(args.get("height", 540)),
                frames=int(args.get("frames", 64)),
                spp=int(args.get("spp", 1)),
                dist=dist_val,
                win_origin=win_origin,
                fov=float(args.get("fov", 70)),
                exposure=args.get("exposure"),
                contrast=args.get("contrast"),
                daytime=args.get("daytime"),
                trace_dist=args.get("trace_dist"),
                cloud_cover=args.get("cloud_cover"),
                cloud_towers=args.get("cloud_towers"),
                cloud_density=args.get("cloud_density"),
                cloud_height=args.get("cloud_height"),
                overcast=args.get("overcast"),
                backend=args.get("backend"),
                png=bool(args.get("png", True)),
                auto_build=bool(args.get("auto_build", False)))
        raise ValueError("unknown tool: %s" % name)

    # -- resources -----------------------------------------------------
    def resource_list(self):
        out = [
            {"uri": "v2sl://guide",
             "name": "v2sl agent guide",
             "description": "Coordinate system, Scene-as-Code workflow and model-building tips",
             "mimeType": "text/markdown"},
            {"uri": "v2sl://materials",
             "name": "v2sl material table",
             "description": "Known material names, ids and ranges",
             "mimeType": "application/json"},
        ]
        for meta in list_scenes(self.root):
            name = meta["name"]
            out.append({
                "uri": "v2sl://scene/%s/info" % name,
                "name": "scene %s" % name,
                "description": "Summary of the scene %r" % name,
                "mimeType": "application/json",
            })
        return out

    def resource_read(self, uri):
        if uri == "v2sl://guide":
            return {"mimeType": "text/markdown", "text": _GUIDE}
        if uri == "v2sl://materials":
            path = self.materials_path()
            payload = {
                "path": path,
                "materials": materials_cfg.load_materials(path),
                "free_ids": materials_cfg.free_ids(path),
                "notes": ("Material arguments accept names case-insensitively, "
                          "Texture<N>, or numeric ids. Subdiv (10) is reserved. "
                          "Physics keys friction/drag/restitution/density are "
                          "editable in materials.cfg."),
            }
            return {"mimeType": "application/json",
                    "text": json.dumps(payload, separators=(",", ":"))}
        prefix = "v2sl://scene/"
        if uri.startswith(prefix) and uri.endswith("/info"):
            name = uri[len(prefix):-len("/info")]
            payload = self.scene(name).info()
            return {"mimeType": "application/json",
                    "text": json.dumps(payload, separators=(",", ":"), default=str)}
        raise ValueError("unknown resource: %s" % uri)

    # -- JSON-RPC ------------------------------------------------------
    def handle(self, msg):
        method = msg.get("method")
        params = msg.get("params") or {}
        mid = msg.get("id")
        if method == "initialize":
            self.client_info = params.get("clientInfo")
            return {
                "protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False},
                                 "resources": {"subscribe": False, "listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "instructions": (
                    "Read and edit voxelRT2 saves. Coordinates are absolute "
                    "integers: 'large' = whole blocks, 'small' = 1/8 block; Y is up. "
                    "For building models use get_heightmap, then run_build_script "
                    "(Scene-as-Code SDK b.box/b.frame/b.sphere/b.cylinder/..., "
                    "procedural loops and noise), then render_view with bounds + "
                    "views for multi-angle PNG feedback. For terrain sculpting "
                    "use get_surface, then edit_terrain or b.terrain() height ops "
                    "(small-block resolution, batched REC_MEDIUM encoding), then "
                    "check_terrain. Create scenes with "
                    "create_scene (preset demo / random / void); manage them with "
                    "delete_scene / rename_scene / set_scene_preset. Define or "
                    "tune materials (optical + physical properties) through "
                    "define_material / list_materials; the config file is "
                    "materials.cfg. Read resource v2sl://guide for the full "
                    "workflow. Edits append to the game's journal and are applied "
                    "by the game on its next load."),
            }
        if method in ("notifications/initialized", "initialized"):
            return None
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": self.tool_defs()}
        if method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            try:
                payload = self.call_tool(name, args)
                text = json.dumps(payload, separators=(",", ":"), default=str)
                content = [{"type": "text", "text": text}]
                if (name == "render_view" and args.get("include_images", True)
                        and isinstance(payload, dict)):
                    for image in payload.get("images", []):
                        png_path = image.get("png")
                        if not png_path and str(image.get("file", "")).endswith(".png"):
                            png_path = image["file"]
                        if not png_path or not os.path.isfile(png_path):
                            continue
                        try:
                            with open(png_path, "rb") as f:
                                data = base64.b64encode(f.read()).decode("ascii")
                        except OSError:
                            continue
                        content.append({"type": "image", "data": data,
                                        "mimeType": "image/png"})
                return {"content": content,
                        "structuredContent": payload,
                        "isError": False}
            except EditRefused as exc:
                text = json.dumps({"error": "refused", "problems": exc.problems},
                                  separators=(",", ":"), default=str)
                return {"content": [{"type": "text", "text": text}],
                        "isError": True}
            except Exception as exc:
                text = json.dumps({"error": "%s: %s" % (type(exc).__name__, exc)},
                                  separators=(",", ":"), default=str)
                return {"content": [{"type": "text", "text": text}],
                        "isError": True}
        if method == "resources/list":
            return {"resources": self.resource_list()}
        if method == "resources/read":
            uri = params.get("uri", "")
            try:
                content = self.resource_read(uri)
                return {"contents": [dict({"uri": uri}, **content)]}
            except Exception as exc:
                return {"error": {"code": -32002,
                                  "message": "%s: %s" % (type(exc).__name__, exc)}}
        if method == "prompts/list":
            return {"prompts": []}
        if method == "completion/complete":
            return {"completion": {"values": [], "hasMore": False}}
        if mid is None:
            return None
        return {"error": {"code": -32601, "message": "method not found: %s" % method}}


def serve(root):
    server = MCPServer(root)
    stdin = sys.stdin.buffer
    stdout = sys.stdout
    while True:
        line = stdin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line.decode("utf-8"))
        except ValueError:
            _write(stdout, {"jsonrpc": "2.0", "id": None,
                            "error": {"code": -32700, "message": "parse error"}})
            continue
        if isinstance(msg, list):
            responses = []
            for item in msg:
                result = server.handle(item)
                if result is not None:
                    responses.append({"jsonrpc": "2.0", "id": item.get("id"),
                                      "result": result})
            for response in responses:
                _write(stdout, response)
            continue
        try:
            result = server.handle(msg)
        except Exception as exc:                       # pragma: no cover
            result = {"error": {"code": -32603,
                                "message": "%s: %s" % (type(exc).__name__, exc)}}
        if msg.get("id") is None:
            continue                                  # a notification: no reply
        if result is None:
            _write(stdout, {"jsonrpc": "2.0", "id": msg.get("id"),
                            "result": {}})
            continue
        if "error" in result and isinstance(result.get("error"), dict) and "result" not in result:
            _write(stdout, {"jsonrpc": "2.0", "id": msg.get("id"), "error": result["error"]})
        else:
            _write(stdout, {"jsonrpc": "2.0", "id": msg.get("id"), "result": result})
    return 0


def _write(stream, payload):
    stream.write(json.dumps(payload, default=str) + chr(10))
    stream.flush()

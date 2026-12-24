# Command line interface - the primary agent-facing surface.
#
# Every command prints JSON by default (machine readable); --text switches to
# a human/ASCII rendering.  Exit code is 0 on success, 1 on error, 2 when an
# edit was refused for safety reasons.

import argparse
import json
import os
import re
import sys

from . import atmo as atmo_mod
from . import commands
from . import constants as C
from . import codec
from . import discovery
from . import materials_cfg
from . import render as render_mod
from . import scene as scene_mod
from . import terrain as terrain_mod
from .commands import emit, fail, parse_size, parse_triple
from .scene import (Scene, list_scenes, last_scene, EditRefused,
                    game_process_running, floor_div)

# ASCII glyph per material
GLYPH = {
    C.MAT_EMPTY: ".", C.MAT_QUARTZ: "#", C.MAT_MIRROR: "M", C.MAT_GOLD: "G",
    C.MAT_GLASS: "g", C.MAT_ACRYLIC: "a", C.MAT_LIGHT: "*", C.MAT_STONE: "s",
    C.MAT_DIRT: "d", C.MAT_PLANT: "p", C.MAT_SUBDIV: "+", C.MAT_GRASS: ",",
    C.MAT_SAND: '"', C.MAT_SNOW: "*", C.MAT_WATER: "~",
}


def glyph(mat):
    if mat in GLYPH:
        return GLYPH[mat]
    return "?" if mat >= C.MAT_TEX_BASE else "?"


def find_saves_root(explicit=None):
    # Where the scenes live.  The package finds the game checkout on its own
    # (see discovery.py), so this works from the repository, from an
    # editable install and from a wheel.
    return discovery.find_saves_root(explicit)


def resolve_scene(args):
    root = find_saves_root(getattr(args, "saves", None))
    name = getattr(args, "scene", None)
    if not name:
        name = last_scene(root)
    if not name:
        raise SystemExit("no scene given and no last scene found in %s" % root)
    scene = Scene(root, name)
    if not scene.exists():
        raise SystemExit("scene %r not found in %s" % (name, root))
    return root, scene


def parse_int(value):
    return int(value, 0)


def parse_color(values):
    parts = []
    for value in values:
        parts.extend(str(value).replace(",", " ").split())
    if len(parts) != 3:
        raise ValueError("need three colour floats, got %r" % (values,))
    return tuple(float(p) for p in parts)


# ------------------------------------------------------------- commands
def cmd_scenes(args):
    root = find_saves_root(args.saves)
    scenes = list_scenes(root)
    last = last_scene(root)
    payload = {"saves_root": root, "last": last, "scenes": scenes}
    if args.text:
        lines = ["saves root: %s" % root, "last scene: %s" % (last or "-")]
        for s in scenes:
            lines.append("  %-20s %-6s opened %s  played %.0fs  %s" % (
                s["name"], s.get("preset", "demo"), s.get("lastOpened"),
                s.get("playSeconds", 0.0),
                "<-- last" if s["name"] == last else ""))
        emit(payload, True, "\n".join(lines))
    else:
        emit(payload)
    return 0


def cmd_scene_create(args):
    root = find_saves_root(args.saves)
    try:
        result = scene_mod.create_scene(root, args.name, args.preset)
    except Exception as exc:
        return fail(str(exc))
    emit(result)
    return 0


def cmd_scene_delete(args):
    root = find_saves_root(args.saves)
    try:
        result = scene_mod.delete_scene(root, args.name)
    except Exception as exc:
        return fail(str(exc))
    emit(result)
    return 0


def cmd_scene_rename(args):
    root = find_saves_root(args.saves)
    try:
        result = scene_mod.rename_scene(root, args.old_name, args.new_name)
    except Exception as exc:
        return fail(str(exc))
    emit(result)
    return 0


def cmd_scene_preset(args):
    root = find_saves_root(args.saves)
    try:
        result = scene_mod.set_scene_preset(root, args.name, args.preset)
    except Exception as exc:
        return fail(str(exc))
    emit(result)
    return 0


def cmd_materials(args):
    path = materials_cfg.find_materials_path()
    emit({"path": path, "materials": materials_cfg.load_materials(path),
          "free_ids": materials_cfg.free_ids(path)})
    return 0


def cmd_material_define(args):
    path = materials_cfg.find_materials_path()
    props = {}
    if args.json_data:
        try:
            props = json.loads(args.json_data)
        except ValueError as exc:
            return fail("bad --json: %s" % exc)
    if args.id is not None:
        props["id"] = args.id
    for key in ("kind", "ior", "frost", "emission", "friction", "drag",
                "restitution", "density"):
        value = getattr(args, key)
        if value is not None:
            props[key] = value
    for key in ("color", "icon_color", "tint"):
        value = getattr(args, key)
        if value is not None:
            try:
                props[key] = parse_color(value)
            except ValueError as exc:
                return fail(str(exc))
    for key in ("solid", "liquid", "plant", "natural"):
        value = getattr(args, key)
        if value is not None:
            props[key] = value
    try:
        result = materials_cfg.define_material(path, args.name, **props)
        materials_cfg.load_into_constants(path)
    except Exception as exc:
        return fail(str(exc))
    emit(result)
    return 0


def cmd_material_delete(args):
    path = materials_cfg.find_materials_path()
    try:
        result = materials_cfg.delete_material(path, args.name)
        materials_cfg.load_into_constants(path)
    except Exception as exc:
        return fail(str(exc))
    emit(result)
    return 0


def cmd_surface(args):
    _root, scene = resolve_scene(args)
    raw = args.size
    if isinstance(raw, (list, tuple)):
        raw = " ".join(str(v) for v in raw)
    text = str(raw).lower().replace(",", " ").replace("x", " ")
    nums = [int(p) for p in text.split() if p]
    if len(nums) == 1:
        nx = nz = nums[0]
    elif len(nums) >= 2:
        nx, nz = nums[0], nums[2] if len(nums) >= 3 else nums[1]
    else:
        return fail("bad size: %r" % (args.size,))
    ignore = list(args.ignore or [])
    if args.ignore_water:
        ignore.append("Water")
    result = terrain_mod.surface_map(
        scene, args.x, args.z, nx, nz, unit=args.unit,
        y_min=args.y_min, y_max=args.y_max, ignore=ignore)
    if args.text:
        lines = ["surface at (%d,%d) %dx%d unit=%s" % (
            args.x, args.z, nx, nz, args.unit)]
        for row in result["rows"]:
            cells = []
            for h, m in zip(row["y"], row["materials"]):
                cells.append("." if h is None else ("%d:%s" % (h, C.mat_name(m)[:2])))
            lines.append("z=%d  %s" % (row["z"], " ".join(cells)))
        emit(result, True, "\n".join(lines))
    else:
        emit(result)
    return 0


def cmd_terrain(args):
    _root, scene = resolve_scene(args)
    try:
        ops = json.loads(args.ops)
    except ValueError as exc:
        return fail("--ops must be JSON: %s" % exc)
    tile = terrain_mod.TerrainTile(
        scene, args.x0, args.z0, args.x1, args.z1,
        y_min=args.y_min, y_max=args.y_max, base_y=args.base_y,
        ignore=args.ignore or ())
    op_results = tile.apply_ops(ops)
    result, _records = terrain_mod.apply_tile(
        scene, tile, dry_run=args.dry_run,
        use_subdiv_record=not args.legacy_encoding)
    payload = {"scene": scene.name, "dry_run": bool(args.dry_run),
               "ops": op_results, "surface": tile.stats(),
               "stats": result.get("stats", {})}
    if args.diff:
        payload["diff"] = tile.height_diff()
    for key in ("appended", "bytes", "journal_bytes_before",
                "journal_bytes_after", "journal_bytes"):
        if key in result:
            payload[key] = result[key]
    if args.text:
        st = payload["stats"]
        lines = ["terrain %s: %d records (%d large, %d medium, %d small), %d bytes" % (
            "preview" if args.dry_run else "committed",
            st.get("records", 0), st.get("large_records", 0),
            st.get("medium_records", 0), st.get("small_records", 0),
            st.get("record_bytes", 0))]
        sf = payload["surface"]
        lines.append("columns changed: %d  height: %s..%s" % (
            sf.get("changed_columns"), sf.get("height_min"), sf.get("height_max")))
        emit(payload, True, "\n".join(lines))
    else:
        emit(payload)
    return 0


def cmd_materialize(args):
    root, scene = resolve_scene(args)
    running = game_process_running()
    if running and not args.force:
        return fail("the game (%s) appears to be running - close it first "
                    "or pass --force" % running)
    result = render_mod.materialize(
        root, scene.name, args.x0, args.y0, args.z0,
        args.x1, args.y1, args.z1, auto_build=args.auto_build)
    emit(result)
    return 0


def cmd_check_terrain(args):
    _root, scene = resolve_scene(args)
    result = terrain_mod.terrain_check(
        scene, args.x0, args.z0, args.x1, args.z1,
        y_min=args.y_min, y_max=args.y_max)
    if args.text:
        lines = ["terrain ok=%s  steep_edges=%d  isolated_holes=%d" % (
            result["ok"], result["steep_edges"], result["isolated_holes"]),
            "slopes: %s" % result["slope_histogram_small"]]
        emit(result, True, "\n".join(lines))
    else:
        emit(result)
    return 0


def cmd_info(args):
    _root, scene = resolve_scene(args)
    payload = scene.info()
    if args.text:
        lines = ["scene: %s" % payload["scene"], "dir:   %s" % payload["directory"]]
        st = payload.get("state")
        if st:
            lines.append("player: %s" % st["player"])
            lines.append("window chunk origin: %s" % st["window_chunk_origin"])
            lines.append("day time: %.1f   played: %.0fs" % (st["dayTime"], st["playSeconds"]))
        lines.append("sets: %d   saved chunks: %d   spheres: %d" % (
            payload["sets"], payload["saved_chunks"], payload["spheres"]))
        lines.append("journal: %d records, %d bytes" % (
            payload["journal"]["records"], payload["journal"]["bytes"]))
        lines.append("materials: %s" % payload["material_counts"])
        emit(payload, True, "\n".join(lines))
    else:
        emit(payload)
    return 0


def cmd_get(args):
    _root, scene = resolve_scene(args)
    if args.scale == "small":
        v = scene.voxel_small(args.x, args.y, args.z)
    else:
        v = scene.voxel_large(args.x, args.y, args.z)
    if args.text:
        emit(v, True, "%s (%s) at %s" % (v["material_name"], v["source"],
                                        (v["x"], v["y"], v["z"])))
    else:
        emit(v)
    return 0


def cmd_region(args):
    _root, scene = resolve_scene(args)
    size = args.size
    if size < 1 or size > 256:
        return fail("size must be between 1 and 256")
    grid = scene.region_grid(args.x, args.y, args.z, size, size, size, args.scale)
    payload = {
        "origin": [args.x, args.y, args.z],
        "size": [size, size, size],
        "scale": args.scale,
        "z_planes": [],
    }
    for z, plane in enumerate(grid):
        rows = []
        for y, row in enumerate(plane):
            rows.append([list(cell) for cell in row])
        payload["z_planes"].append({"z": args.z + z, "rows": rows})
    if args.text:
        lines = []
        for z, plane in enumerate(grid):
            lines.append("z = %d" % (args.z + z))
            for y, row in enumerate(plane):
                lines.append("  y=%-5d %s" % (args.y + y, "".join(glyph(c[0]) for c in row)))
        emit(payload, True, "\n".join(lines))
    else:
        emit(payload)
    return 0


def cmd_find(args):
    _root, scene = resolve_scene(args)
    try:
        hits = scene.find(args.material, limit=args.limit, scale=args.scale)
    except ValueError as exc:
        return fail(str(exc))
    payload = {"material": args.material, "count": len(hits), "hits": hits}
    if args.text:
        lines = ["%d hits" % len(hits)]
        for h in hits:
            lines.append("  (%d, %d, %d) %s [%s]" % (h["x"], h["y"], h["z"],
                                                     h["material_name"], h["source"]))
        emit(payload, True, "\n".join(lines))
    else:
        emit(payload)
    return 0


def cmd_journal(args):
    _root, scene = resolve_scene(args)
    records = scene._records
    limit = args.limit if args.limit > 0 else len(records)
    shown = records[-limit:] if args.tail else records[:limit]
    payload = {
        "records": len(records),
        "bytes": scene._journal_size or 0,
        "corrupt_tail_offset": scene._journal_corrupt,
        "entries": [r.to_dict() for r in shown],
    }
    if args.text:
        lines = ["%d records (%d bytes)%s" % (
            len(records), payload["bytes"],
            "  CORRUPT TAIL at %d" % scene._journal_corrupt if scene._journal_corrupt is not None else "")]
        for e in payload["entries"]:
            lines.append("  %4d %-12s %s" % (e["index"], e["type"], e))
        emit(payload, True, "\n".join(lines))
    else:
        emit(payload)
    return 0


def cmd_set(args):
    _root, scene = resolve_scene(args)
    mat = C.mat_id(args.material)
    if mat is None:
        return fail("unknown material: %s" % args.material)
    scale = args.scale
    if scale == "medium":
        records, applied, skipped = scene.plan_set_medium(args.x, args.y, args.z, mat)
    elif scale == "small":
        records, applied, skipped = scene.plan_set_small(args.x, args.y, args.z, mat)
    else:
        records, applied, skipped = scene.plan_set_large(args.x, args.y, args.z, mat)
    payload = {"material": mat, "material_name": C.mat_name(mat),
               "scale": scale, "applied": applied, "skipped": skipped,
               "dry_run": bool(args.dry_run)}
    if skipped:
        payload["warning"] = ("the game ignores small placements inside a solid "
                              "large block - those edits were not queued")
    if args.dry_run:
        payload["records"] = len(records)
        emit(payload)
        return 0
    try:
        result = scene.append_records(records, force=args.force)
    except EditRefused as exc:
        payload["refused"] = exc.problems
        emit(payload)
        sys.stderr.write("refused: %s\n" % exc)
        return 2
    payload.update(result)
    payload["journal"] = scene.journal_path
    emit(payload)
    return 0


def cmd_fill(args):
    _root, scene = resolve_scene(args)
    mat = C.mat_id(args.material)
    if mat is None:
        return fail("unknown material: %s" % args.material)
    if args.scale == "small":
        records, applied, skipped = scene.plan_fill_small(
            args.x, args.y, args.z, args.size, args.size, args.size, mat)
    else:
        records, applied, skipped = scene.plan_fill_large(
            args.x, args.y, args.z, args.size, args.size, args.size, mat)
    payload = {"material": mat, "material_name": C.mat_name(mat),
               "scale": args.scale, "applied": applied, "skipped": skipped,
               "dry_run": bool(args.dry_run)}
    if skipped:
        payload["warning"] = "some cells were skipped (see skipped[])"
    if args.dry_run:
        payload["records"] = len(records)
        emit(payload)
        return 0
    try:
        result = scene.append_records(records, force=args.force)
    except EditRefused as exc:
        payload["refused"] = exc.problems
        emit(payload)
        sys.stderr.write("refused: %s\n" % exc)
        return 2
    payload.update(result)
    emit(payload)
    return 0


def cmd_sphere(args):
    _root, scene = resolve_scene(args)
    mat = C.mat_id(args.material)
    if mat is None:
        return fail("unknown material: %s" % args.material)
    if args.remove:
        records, applied, skipped = scene.plan_sphere_remove(
            args.x, args.y, args.z, args.radius, mat)
    else:
        records, applied, skipped = scene.plan_sphere_add(
            args.x, args.y, args.z, args.radius, mat)
    payload = {"applied": applied, "skipped": skipped, "dry_run": bool(args.dry_run)}
    if args.dry_run:
        emit(payload)
        return 0
    try:
        result = scene.append_records(records, force=args.force)
    except EditRefused as exc:
        payload["refused"] = exc.problems
        emit(payload)
        sys.stderr.write("refused: %s\n" % exc)
        return 2
    payload.update(result)
    emit(payload)
    return 0


def cmd_water(args):
    _root, scene = resolve_scene(args)
    records, applied, skipped = scene.plan_water_source(
        args.x, args.y, args.z, not args.remove)
    payload = {"applied": applied, "skipped": skipped, "dry_run": bool(args.dry_run)}
    if args.dry_run:
        emit(payload)
        return 0
    try:
        result = scene.append_records(records, force=args.force)
    except EditRefused as exc:
        payload["refused"] = exc.problems
        emit(payload)
        sys.stderr.write("refused: %s\n" % exc)
        return 2
    payload.update(result)
    emit(payload)
    return 0


def cmd_atmo_spawn(args):
    _root, scene = resolve_scene(args)
    params = {
        "radius": args.radius, "height": args.height,
        "density": args.density, "coverage": args.coverage,
        "intensity": args.intensity, "color": args.color,
        "dir": args.dir, "noise_scale": args.noise_scale,
        "anisotropy": args.anisotropy, "subtype": args.subtype,
        "seed": args.seed,
    }
    try:
        ent = atmo_mod.make_entity(args.kind, args.x, args.y, args.z,
                                   **{k: v for k, v in params.items() if v is not None})
    except ValueError as exc:
        return fail(str(exc))
    ent["id"] = scene.next_atmo_id()
    records, applied, skipped = scene.plan_atmo_add(ent)
    payload = {"entity": ent, "applied": applied, "skipped": skipped,
               "dry_run": bool(args.dry_run)}
    if args.dry_run:
        emit(payload)
        return 0
    try:
        result = scene.append_records(records, force=args.force)
    except EditRefused as exc:
        payload["refused"] = exc.problems
        emit(payload)
        sys.stderr.write("refused: %s\n" % exc)
        return 2
    payload.update(result)
    emit(payload)
    return 0


def cmd_atmo_list(args):
    _root, scene = resolve_scene(args)
    entities = scene.live_atmo_entities()
    payload = {"scene": scene.name, "count": len(entities), "entities": entities}
    if args.text:
        lines = ["scene %s: %d atmo entities" % (scene.name, len(entities))]
        for e in entities:
            lines.append("  [%s] %s at %.2f %.2f %.2f r=%.1f h=%.1f d=%.2f cov=%.2f" % (
                e.get("id"), e.get("kind"), e.get("x", 0), e.get("y", 0),
                e.get("z", 0), e.get("radius", 0), e.get("height", 0),
                e.get("density", 0), e.get("coverage", 0)))
        emit(payload, True, chr(10).join(lines))
    else:
        emit(payload)
    return 0


def cmd_atmo_remove(args):
    _root, scene = resolve_scene(args)
    present = any(int(e.get("id", 0)) == int(args.id)
                  for e in scene.live_atmo_entities())
    if not present:
        return fail("no atmo entity with id %s" % args.id)
    records, applied, skipped = scene.plan_atmo_remove(args.id)
    payload = {"id": int(args.id), "applied": applied, "skipped": skipped,
               "dry_run": bool(args.dry_run)}
    if args.dry_run:
        emit(payload)
        return 0
    try:
        result = scene.append_records(records, force=args.force)
    except EditRefused as exc:
        payload["refused"] = exc.problems
        emit(payload)
        sys.stderr.write("refused: %s\n" % exc)
        return 2
    payload.update(result)
    emit(payload)
    return 0


def cmd_state(args):
    _root, scene = resolve_scene(args)
    if not args.set:
        payload = {"state": scene.state, "path": scene.state_path}
        emit(payload)
        return 0
    state = dict(scene.state or {})
    for item in args.set:
        if "=" not in item:
            return fail("expected key=value, got %r" % item)
        key, raw = item.split("=", 1)
        if key not in ("playSeconds", "dayTime", "winCX", "winCY", "winCZ",
                       "px", "py", "pz", "vx", "vy", "vz", "yaw", "pitch",
                       "sphereRadius", "zoomLevel", "fly", "onGround",
                       "selected", "blockSize"):
            return fail("unknown state key: %s" % key)
        try:
            value = int(raw, 0) if key in ("winCX", "winCY", "winCZ", "fly",
                                           "onGround", "selected", "blockSize") else float(raw)
        except ValueError:
            return fail("bad value for %s: %r" % (key, raw))
        state[key] = value
    codec.write_state(scene.state_path, state)
    payload = {"state": state, "path": scene.state_path, "written": True}
    emit(payload)
    return 0


def cmd_bake(args):
    _root, scene = resolve_scene(args)
    report = scene.bake(dry_run=args.dry_run)
    if args.text:
        lines = ["baked sets: %d" % len(report["baked_sets"]),
                 "kept journal records: %d" % report["kept_records"],
                 "rewritten files: %d" % len(report["rewritten"])]
        for p in report["rewritten"]:
            lines.append("  %s" % p)
        emit(report, True, chr(10).join(lines))
    else:
        emit(report)
    return 0


def cmd_select(args):
    _root, scene = resolve_scene(args)
    return commands.cmd_select(args, scene, _root)


def cmd_transform(args):
    _root, scene = resolve_scene(args)
    return commands.cmd_transform(args, scene, _root)


def cmd_measure(args):
    _root, scene = resolve_scene(args)
    return commands.cmd_measure(args, scene, _root)


def cmd_align(args):
    _root, scene = resolve_scene(args)
    return commands.cmd_align(args, scene, _root)


def cmd_check(args):
    _root, scene = resolve_scene(args)
    return commands.cmd_check(args, scene, _root)


def cmd_render(args):
    _root, scene = resolve_scene(args)
    return commands.cmd_render(args, scene, _root)


def cmd_doctor(args):
    root = find_saves_root(args.saves)
    payload = {"saves_root": root, "exists": os.path.isdir(root),
               "game_running": game_process_running(),
               "scenes": len(list_scenes(root)),
               "package": os.path.dirname(os.path.abspath(__file__)),
               "game_roots": discovery.game_roots(),
               "build_dirs": discovery.build_dirs(),
               "voxelshot": render_mod.find_voxelshot()}
    if os.path.isdir(root):
        names = sorted(os.listdir(root))
        payload["entries"] = names
    emit(payload)
    return 0


def cmd_mcp(args):
    from .mcp import serve
    root = find_saves_root(args.saves)
    serve(root)
    return 0


# ------------------------------------------------------------- parser
def build_parser():
    p = argparse.ArgumentParser(
        prog="v2sl",
        description="Read and edit voxelRT2 save files without starting the game.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""coordinate systems
  large  integer coordinates of full blocks (1 unit = 1 block)
  small  integer coordinates of 1/8 blocks (1 unit = 1/8 block); the large
         block containing small coordinate (sx, sy, sz) is (sx//8, sy//8, sz//8)
  a chunk is 8x8x8 large blocks, a set is 8x8x8 chunks = 64x64x64 large blocks

examples
  v2sl scenes
  v2sl info --scene 2
  v2sl get 100 2 64 --scene 2
  v2sl region --x 96 --y 0 --z 60 --size 16 --text --scene 2
  v2sl find --material Quartz --limit 20 --scene 2
  v2sl set 100 2 64 Quartz --scene 2
  v2sl fill --x 0 --y 2 --z 0 --size 8 Quartz --scene 2
""")
    p.add_argument("--saves", help="saves directory (default: auto-detect)")
    p.add_argument("--scene", help="scene name (default: the last opened one)")
    p.add_argument("--text", action="store_true", help="human readable output")

    # The same options are accepted after the subcommand as well, so that
    # "v2sl get 1 2 3 --text" works just as well as the global form.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--saves", default=argparse.SUPPRESS,
                        help="saves directory (default: auto-detect)")
    common.add_argument("--scene", default=argparse.SUPPRESS,
                        help="scene name (default: the last opened one)")
    common.add_argument("--text", action="store_true", default=argparse.SUPPRESS,
                        help="human readable output")

    sub = p.add_subparsers(dest="command")

    s = sub.add_parser("scenes", help="list the scenes", parents=[common])
    s.set_defaults(func=cmd_scenes)

    s = sub.add_parser("scene-create", help="create a scene save",
                       parents=[common])
    s.add_argument("name")
    s.add_argument("--preset", default="demo",
                   choices=("demo", "random", "void"))
    s.set_defaults(func=cmd_scene_create)

    s = sub.add_parser("scene-delete", help="delete a scene save",
                       parents=[common])
    s.add_argument("name")
    s.set_defaults(func=cmd_scene_delete)

    s = sub.add_parser("scene-rename", help="rename a scene save",
                       parents=[common])
    s.add_argument("old_name")
    s.add_argument("new_name")
    s.set_defaults(func=cmd_scene_rename)

    s = sub.add_parser("scene-preset", help="change a scene's preset",
                       parents=[common])
    s.add_argument("name")
    s.add_argument("preset", choices=("demo", "random", "void"))
    s.set_defaults(func=cmd_scene_preset)

    s = sub.add_parser("materials", help="list materials.cfg", parents=[common])
    s.set_defaults(func=cmd_materials)

    s = sub.add_parser("material-define",
                       help="create/update a material in materials.cfg",
                       parents=[common])
    s.add_argument("name")
    s.add_argument("--json", dest="json_data", default=None,
                   help="JSON object with material properties")
    s.add_argument("--id", type=int, default=None)
    s.add_argument("--kind", choices=("diffuse", "metal", "dielectric",
                                      "emissive"), default=None)
    s.add_argument("--color", nargs="+", default=None)
    s.add_argument("--icon-color", dest="icon_color", nargs="+", default=None)
    s.add_argument("--tint", nargs="+", default=None)
    s.add_argument("--ior", type=float, default=None)
    s.add_argument("--frost", type=float, default=None)
    s.add_argument("--emission", type=float, default=None)
    s.add_argument("--friction", type=float, default=None)
    s.add_argument("--drag", type=float, default=None)
    s.add_argument("--restitution", type=float, default=None)
    s.add_argument("--density", type=float, default=None)
    s.add_argument("--solid", type=int, choices=(0, 1), default=None)
    s.add_argument("--liquid", type=int, choices=(0, 1), default=None)
    s.add_argument("--plant", type=int, choices=(0, 1), default=None)
    s.add_argument("--natural", type=int, choices=(0, 1), default=None)
    s.set_defaults(func=cmd_material_define)

    s = sub.add_parser("material-delete",
                       help="remove a material section from materials.cfg",
                       parents=[common])
    s.add_argument("name")
    s.set_defaults(func=cmd_material_delete)

    s = sub.add_parser("info", help="summary of a scene", parents=[common])
    s.set_defaults(func=cmd_info)

    s = sub.add_parser("get", help="read one voxel", parents=[common])
    s.add_argument("x", type=parse_int)
    s.add_argument("y", type=parse_int)
    s.add_argument("z", type=parse_int)
    s.add_argument("--scale", choices=("large", "small"), default="large")
    s.set_defaults(func=cmd_get)

    s = sub.add_parser("region", help="dump a cubic region", parents=[common])
    s.add_argument("--x", type=parse_int, required=True)
    s.add_argument("--y", type=parse_int, required=True)
    s.add_argument("--z", type=parse_int, required=True)
    s.add_argument("--size", type=int, default=16)
    s.add_argument("--scale", choices=("large", "small"), default="large")
    s.set_defaults(func=cmd_region)

    s = sub.add_parser("find", help="search for a material", parents=[common])
    s.add_argument("--material", default=None)
    s.add_argument("--limit", type=int, default=100)
    s.add_argument("--scale", choices=("large", "small"), default="large")
    s.set_defaults(func=cmd_find)

    s = sub.add_parser("journal", help="list the journal records", parents=[common])
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--tail", action="store_true",
                   help="show the newest records instead of the oldest")
    s.set_defaults(func=cmd_journal)

    s = sub.add_parser("set", help="write one voxel", parents=[common])
    s.add_argument("x", type=parse_int)
    s.add_argument("y", type=parse_int)
    s.add_argument("z", type=parse_int)
    s.add_argument("material")
    s.add_argument("--scale", choices=("large", "small", "medium"), default="large")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--force", action="store_true",
                   help="append even if the game seems to be running")
    s.set_defaults(func=cmd_set)

    s = sub.add_parser("fill", help="write a cubic block of voxels", parents=[common])
    s.add_argument("--x", type=parse_int, required=True)
    s.add_argument("--y", type=parse_int, required=True)
    s.add_argument("--z", type=parse_int, required=True)
    s.add_argument("--size", type=int, default=8)
    s.add_argument("--scale", choices=("large", "small"), default="large")
    s.add_argument("material")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_fill)

    s = sub.add_parser("sphere", help="add or remove a sphere", parents=[common])
    s.add_argument("--x", type=float, required=True)
    s.add_argument("--y", type=float, required=True)
    s.add_argument("--z", type=float, required=True)
    s.add_argument("--radius", type=float, required=True)
    s.add_argument("material")
    s.add_argument("--remove", action="store_true")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_sphere)

    s = sub.add_parser("water", help="add or remove a water source", parents=[common])
    s.add_argument("--x", type=parse_int, required=True)
    s.add_argument("--y", type=parse_int, required=True)
    s.add_argument("--z", type=parse_int, required=True)
    s.add_argument("--remove", action="store_true")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_water)

    s = sub.add_parser("atmo-spawn",
                       help="spawn a Revelation cloud/fog/light/atmosphere entity",
                       parents=[common])
    s.add_argument("kind", help="cloud | fog | light | atmosphere")
    s.add_argument("x", type=float)
    s.add_argument("y", type=float)
    s.add_argument("z", type=float)
    s.add_argument("--radius", type=float, default=None)
    s.add_argument("--height", type=float, default=None)
    s.add_argument("--density", type=float, default=None)
    s.add_argument("--coverage", type=float, default=None)
    s.add_argument("--intensity", type=float, default=None)
    s.add_argument("--color", nargs="+", default=None,
                   help="r g b or r,g,b")
    s.add_argument("--dir", nargs="+", default=None,
                   help="direction x y z or x,y,z")
    s.add_argument("--noise-scale", dest="noise_scale", type=float, default=None)
    s.add_argument("--anisotropy", type=float, default=None)
    s.add_argument("--subtype", default=None,
                   help="cloud subtype: cumulus | cirrus | storm")
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_atmo_spawn)

    s = sub.add_parser("atmo-list", help="list atmospheric entities",
                       parents=[common])
    s.set_defaults(func=cmd_atmo_list)

    s = sub.add_parser("atmo-remove", help="remove an atmospheric entity by id",
                       parents=[common])
    s.add_argument("id", type=int)
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_atmo_remove)

    s = sub.add_parser("state", help="read or patch state.bin", parents=[common])
    s.add_argument("--set", action="append", metavar="KEY=VALUE")
    s.set_defaults(func=cmd_state)

    s = sub.add_parser("bake", help="compact the journal into the set files",
                       parents=[common])
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(func=cmd_bake)

    # ---- selection and transformation
    def add_selection_args(p):
        p.add_argument("--shape", choices=("box", "sphere", "cylinder", "frame"),
                       default="box")
        p.add_argument("--x", type=parse_int)
        p.add_argument("--y", type=parse_int)
        p.add_argument("--z", type=parse_int)
        p.add_argument("--size", nargs="+", default=None)
        p.add_argument("--radius", type=float, default=None)
        p.add_argument("--height", type=float, default=None)
        p.add_argument("--thickness", type=int, default=1)
        p.add_argument("--scale", choices=("large", "small"), default="large")

    s = sub.add_parser("select", help="describe a selection and its content",
                       parents=[common])
    add_selection_args(s)
    s.set_defaults(func=cmd_select)

    s = sub.add_parser("transform", help="transform a whole selection of voxels",
                       parents=[common])
    add_selection_args(s)
    s.add_argument("--op", required=True,
                   choices=("translate", "rotate", "mirror", "scale", "stamp",
                            "replace", "swap"))
    s.add_argument("--axis", choices=("x", "y", "z"), default=None)
    s.add_argument("--turns", type=int, default=None)
    s.add_argument("--dx", type=int, default=0)
    s.add_argument("--dy", type=int, default=0)
    s.add_argument("--dz", type=int, default=0)
    s.add_argument("--factor", type=int, default=None)
    s.add_argument("--anchor", choices=("center", "low"), default="center")
    s.add_argument("--target", nargs="+", default=None)
    s.add_argument("--material", default=None)
    s.add_argument("--with-material", default=None)
    s.add_argument("--copy", action="store_true",
                   help="keep the source (copy instead of move)")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_transform)

    # ---- ruler and alignment
    s = sub.add_parser("measure", help="ruler between two points", parents=[common])
    s.add_argument("--from", dest="frm", nargs="+", required=True)
    s.add_argument("--to", nargs="+", required=True)
    s.add_argument("--scale", choices=("large", "small"), default="large")
    s.set_defaults(func=cmd_measure)

    s = sub.add_parser("align", help="check a box against the world grids",
                       parents=[common])
    s.add_argument("--x", type=parse_int, required=True)
    s.add_argument("--y", type=parse_int, required=True)
    s.add_argument("--z", type=parse_int, required=True)
    s.add_argument("--size", nargs="+", default=None)
    s.add_argument("--scale", choices=("large", "small"), default="large")
    s.set_defaults(func=cmd_align)

    s = sub.add_parser("check", help="check a box against its own content",
                       parents=[common])
    s.add_argument("--x", type=parse_int, required=True)
    s.add_argument("--y", type=parse_int, required=True)
    s.add_argument("--z", type=parse_int, required=True)
    s.add_argument("--size", nargs="+", default=None)
    s.add_argument("--scale", choices=("large", "small"), default="large")
    s.set_defaults(func=cmd_check)

    # ---- camera and rendering
    s = sub.add_parser("render", help="render the scene from a camera",
                       parents=[common])
    s.add_argument("--pos", nargs="+", default=None)
    s.add_argument("--target", nargs="+", default=None)
    s.add_argument("--yaw", type=float, default=None)
    s.add_argument("--pitch", type=float, default=None)
    s.add_argument("--player", action="store_true",
                   help="use the saved player position and view")
    s.add_argument("--shot", action="append", default=None,
                   help="extra view 'px,py,pz,tx,ty,tz' (repeatable)")
    s.add_argument("--out", default=None)
    s.add_argument("--width", type=int, default=960)
    s.add_argument("--height", type=int, default=540)
    s.add_argument("--frames", type=int, default=64)
    s.add_argument("--spp", type=int, default=1)
    s.add_argument("--dist", type=int, default=32)
    s.add_argument("--fov", type=float, default=70.0)
    s.add_argument("--exposure", type=float, default=None)
    s.add_argument("--contrast", type=float, default=None)
    s.add_argument("--daytime", type=float, default=None)
    s.add_argument("--backend", choices=("dda", "optix", "rt3"), default=None)
    s.add_argument("--no-png", action="store_true")
    s.add_argument("--auto-build", action="store_true",
                   help="build voxelshot if it is missing")
    s.set_defaults(func=cmd_render)

    s = sub.add_parser("surface", help="read small-block surface heights",
                       parents=[common])
    s.add_argument("--x", type=parse_int, required=True)
    s.add_argument("--z", type=parse_int, required=True)
    s.add_argument("--size", nargs="+", default=["8"])
    s.add_argument("--unit", choices=("small", "large"), default="small")
    s.add_argument("--y-min", type=int, default=None)
    s.add_argument("--y-max", type=int, default=None)
    s.add_argument("--ignore", action="append", default=None)
    s.add_argument("--ignore-water", action="store_true")
    s.set_defaults(func=cmd_surface)

    s = sub.add_parser("terrain", help="apply terrain heightfield ops",
                       parents=[common])
    s.add_argument("--x0", type=parse_int, required=True)
    s.add_argument("--z0", type=parse_int, required=True)
    s.add_argument("--x1", type=parse_int, required=True)
    s.add_argument("--z1", type=parse_int, required=True)
    s.add_argument("--y-min", type=int, default=None)
    s.add_argument("--y-max", type=int, default=None)
    s.add_argument("--base-y", type=int, default=None)
    s.add_argument("--ignore", action="append", default=None)
    s.add_argument("--ops", required=True,
                   help="JSON array of terrain operations")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--diff", action="store_true",
                   help="include per-column height deltas")
    s.add_argument("--legacy-encoding", action="store_true",
                   help="do not emit REC_SUBDIV_CELL records")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_terrain)

    s = sub.add_parser("materialize",
                       help="generate procedural chunks into set files",
                       parents=[common])
    s.add_argument("--x0", type=parse_int, required=True)
    s.add_argument("--y0", type=parse_int, default=-4)
    s.add_argument("--z0", type=parse_int, required=True)
    s.add_argument("--x1", type=parse_int, required=True)
    s.add_argument("--y1", type=parse_int, default=8)
    s.add_argument("--z1", type=parse_int, required=True)
    s.add_argument("--auto-build", action="store_true")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_materialize)

    s = sub.add_parser("check-terrain", help="inspect a small-block terrain site",
                       parents=[common])
    s.add_argument("--x0", type=parse_int, required=True)
    s.add_argument("--z0", type=parse_int, required=True)
    s.add_argument("--x1", type=parse_int, required=True)
    s.add_argument("--z1", type=parse_int, required=True)
    s.add_argument("--y-min", type=int, default=None)
    s.add_argument("--y-max", type=int, default=None)
    s.set_defaults(func=cmd_check_terrain)

    s = sub.add_parser("doctor", help="check the environment", parents=[common])
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("mcp", help="run the MCP stdio server", parents=[common])
    s.set_defaults(func=cmd_mcp)
    return p


def main(argv=None):
    try:
        materials_cfg.load_into_constants(materials_cfg.find_materials_path())
    except Exception:
        pass
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except SystemExit:
        raise
    except BrokenPipeError:
        return 0
    except Exception as exc:                      # pragma: no cover
        return fail("%s: %s" % (type(exc).__name__, exc))


if __name__ == "__main__":
    sys.exit(main())

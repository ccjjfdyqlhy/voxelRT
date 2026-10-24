# The agent-facing commands: selection, transformation, ruler, alignment
# check and camera rendering.  They are wired into cli.py.

import json
import os
import re
import sys

from . import constants as C
from . import edit, measure as measure_mod, render as render_mod
from .scene import Scene


def emit(obj, as_text=False, text=None):
    # Every command prints JSON by default; --text switches to a readable form.
    if as_text and text is not None:
        sys.stdout.write(text if text.endswith(chr(10)) else text + chr(10))
    else:
        json.dump(obj, sys.stdout, indent=1, sort_keys=False, default=str)
        sys.stdout.write(chr(10))


def fail(message, code=1, payload=None):
    payload = payload if payload is not None else {"error": message}
    json.dump(payload, sys.stdout, indent=1, default=str)
    sys.stdout.write(chr(10))
    sys.stderr.write("error: %s" % message + chr(10))
    return code


def parse_triple(values):
    # "--pos 1 2 3" or "--pos 1,2,3" -> (x, y, z)
    if values is None:
        return None
    parts = []
    for value in values:
        parts.extend(str(value).replace(",", " ").split())
    if len(parts) != 3:
        raise ValueError("need three numbers, got %r" % (values,))
    try:
        return tuple(int(p, 0) for p in parts)
    except ValueError:
        raise ValueError("need three integers, got %r" % (values,))


def parse_size(values):
    # "--size 8" or "--size 8 4 8" or "--size 8x4x8" -> (sx, sy, sz)
    if values is None:
        return None
    parts = []
    for value in values:
        text = str(value)
        match = re.fullmatch(r"(\d+)[x,](\d+)[x,](\d+)", text)
        if match:
            parts.extend(match.groups())
        else:
            parts.extend(text.replace(",", " ").split())
    try:
        nums = [int(p, 0) for p in parts]
    except ValueError:
        raise ValueError("need integers, got %r" % (values,))
    if len(nums) == 1:
        nums = nums * 3
    if len(nums) != 3:
        raise ValueError("need one or three sizes, got %r" % (values,))
    if any(n < 1 for n in nums):
        raise ValueError("sizes must be positive")
    return tuple(nums)


def _selection(args):
    size = parse_size(args.size)
    return edit.make_selection(
        args.shape,
        x=args.x, y=args.y, z=args.z,
        size=size, radius=args.radius,
        height=args.height, thickness=args.thickness,
        scale=args.scale)


def _box(args):
    size = parse_size(args.size)
    if size is None:
        size = (1, 1, 1)
    lo = (args.x, args.y, args.z)
    hi = (lo[0] + size[0] - 1, lo[1] + size[1] - 1, lo[2] + size[2] - 1)
    return lo, hi


# ------------------------------------------------------------- selection
def cmd_select(args, scene, root):
    sel = _selection(args)
    payload = edit.collect(scene, sel)
    counts = {}
    if sel.scale == "small":
        for mat in payload.small.values():
            counts[C.mat_name(mat)] = counts.get(C.mat_name(mat), 0) + 1
    else:
        for mat in payload.cells.values():
            counts[C.mat_name(mat)] = counts.get(C.mat_name(mat), 0) + 1
    payload_out = sel.to_dict()
    payload_out["materials"] = counts
    payload_out["filled_voxels"] = payload.count()
    if args.text:
        lines = ["shape %s  scale %s" % (sel.shape, sel.scale),
                 "bounds %s .. %s" % (sel.bounds[0], sel.bounds[1]),
                 "size %s" % (sel.size,),
                 "voxels %d (filled %d)" % (sel.count(), payload.count()),
                 "materials %s" % counts]
        emit(payload_out, True, chr(10).join(lines))
    else:
        emit(payload_out)
    return 0


# ------------------------------------------------------------- transform
def cmd_transform(args, scene, root):
    sel = _selection(args)
    op = args.op
    params = {}
    if op == "translate":
        params = {"dx": args.dx or 0, "dy": args.dy or 0, "dz": args.dz or 0}
    elif op == "rotate":
        if not args.axis:
            raise ValueError("rotate needs --axis x|y|z")
        params = {"axis": args.axis, "turns": args.turns if args.turns is not None else 1}
    elif op == "mirror":
        if not args.axis:
            raise ValueError("mirror needs --axis x|y|z")
        params = {"axis": args.axis}
    elif op == "scale":
        if not args.factor or args.factor < 1:
            raise ValueError("scale needs --factor N (N >= 1)")
        params = {"factor": args.factor, "anchor": args.anchor}
    elif op == "stamp":
        if args.target is None:
            raise ValueError("stamp needs --target X Y Z")
        params = {"target": parse_triple(args.target)}
    elif op == "replace":
        mat = C.mat_id(args.material)
        if mat is None:
            raise ValueError("unknown material: %r" % args.material)
        params = {"material": mat}
    elif op == "swap":
        a = C.mat_id(args.material)
        b = C.mat_id(args.with_material)
        if a is None or b is None:
            raise ValueError("swap needs two known materials")
        params = {"from": a, "to": b}
    else:
        raise ValueError("unknown op: %s" % op)

    if op in ("replace", "swap"):
        report, _records = edit.apply_material_op(scene, sel, op, params,
                                                  dry_run=args.dry_run)
    else:
        report, _records = edit.apply_transform(scene, sel, op, params,
                                                 copy=args.copy, dry_run=args.dry_run)
    report["selection"] = sel.to_dict()
    if args.text:
        lines = ["op %s %s" % (op, params),
                 "source voxels: %d" % report["source_voxels"],
                 "records: %d" % report["records"]]
        if report.get("skipped"):
            lines.append("skipped: %d" % len(report["skipped"]))
        emit(report, True, chr(10).join(lines))
    else:
        emit(report)
    return 0


# ------------------------------------------------------------- ruler
def cmd_measure(args, scene, root):
    if args.to is None:
        raise ValueError("measure needs --from X Y Z --to X Y Z")
    result = measure_mod.measure(scene, parse_triple(args.frm),
                                  parse_triple(args.to), scale=args.scale)
    if args.text:
        lines = ["from %s to %s" % (result["from"], result["to"]),
                 "delta %s blocks" % result["delta_blocks"],
                 "distance %.4f blocks (%s)" % (result["distance_blocks"],
                                               result["direction"]),
                 "chunks %s -> %s   sets %s -> %s" % (
                     result["from_chunk"], result["to_chunk"],
                     result["from_set"], result["to_set"])]
        emit(result, True, chr(10).join(lines))
    else:
        emit(result)
    return 0


def cmd_align(args, scene, root):
    lo, hi = _box(args)
    result = measure_mod.align((lo, hi), scale=args.scale)
    if args.text:
        lines = ["box %s .. %s" % (lo, hi),
                 "aligned to chunk grid: %s" % result["aligned_to_chunk"],
                 "aligned to set grid:   %s" % result["aligned_to_set"]]
        for axis in result["axes"]:
            for g in axis["grids"]:
                if not g["aligned"]:
                    lines.append("  %s axis is off the %s grid by %+.4f blocks "
                                 "(snapped: %g)" % (axis["axis"], g["name"],
                                                    g["offset_blocks"], g["snapped"]))
        emit(result, True, chr(10).join(lines))
    else:
        emit(result)
    return 0


def cmd_check(args, scene, root):
    lo, hi = _box(args)
    result = measure_mod.check(scene, (lo, hi), scale=args.scale)
    if args.text:
        lines = ["box %s .. %s" % (lo, hi),
                 "filled %d voxels" % result["filled"],
                 "materials %s" % result["material_counts"]]
        if result.get("content_bounds"):
            lines.append("content bounds %s .. %s" % (
                result["content_bounds"]["min"], result["content_bounds"]["max"]))
            lines.append("centre offset %s" % result["centred"]["offset"])
        for name, sym in result["symmetry"].items():
            lines.append("symmetry %s: %s (%d mismatches)" % (
                name, "yes" if sym["symmetric"] else "no", sym["mismatches"]))
        emit(result, True, chr(10).join(lines))
    else:
        emit(result)
    return 0


# ------------------------------------------------------------- render
def cmd_render(args, scene, root):
    camera = {}
    if args.pos:
        camera["pos"] = list(parse_triple(args.pos))
    if args.target:
        camera["target"] = list(parse_triple(args.target))
    if args.yaw is not None:
        camera["yaw"] = args.yaw
    if args.pitch is not None:
        camera["pitch"] = args.pitch
    if args.player:
        camera["player"] = True
    if args.shot:
        camera["shots"] = args.shot
    if not camera:
        raise ValueError("render needs --pos/--target, --player or --shot")
    out = args.out or os.path.join("/tmp", "voxelshot.ppm")
    summary = render_mod.render(
        root, scene.name, camera, out=out,
        width=args.width, height=args.height, frames=args.frames,
        spp=args.spp, dist=args.dist, fov=args.fov,
        exposure=args.exposure, contrast=args.contrast,
        daytime=args.daytime, backend=args.backend,
        png=not args.no_png, auto_build=args.auto_build)
    if args.text:
        lines = ["scene %s" % summary.get("scene")]
        for image in summary.get("images", []):
            lines.append("  %s%s" % (image.get("png") or image["file"],
                                     "" if image.get("png") else ""))
        emit(summary, True, chr(10).join(lines))
    else:
        emit(summary)
    return 0

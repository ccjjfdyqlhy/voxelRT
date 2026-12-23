# Bulk selection and transformation of voxels.
#
# A Selection is a shape in the world (box, sphere, cylinder, frame).  A
# Transform moves or reshapes the voxels inside a selection and writes the
# result back through the game's journal, the same way a hand edit would be
# written.
#
# The maths runs in "doubled" coordinates so that rotations and mirrors of
# even-sized selections still land on the integer lattice:
#
#   c2 = lo + hi                 (twice the centre of the selection)
#   d  = 2*p - c2                (offset from the centre, doubled)
#   p' = (c2 + R(d)) / 2         (exact, R preserves the parity of d)
#
# Rotation about +Y by a quarter turn maps (dx, dz) -> (dz, -dx), which is
# the counter-clockwise turn seen from above (+Y down at the map).

import math

from . import codec
from . import constants as C


# ------------------------------------------------------------------ shapes
class Selection:
    # A set of voxel coordinates, described by a shape and its bounds.
    #
    #   bounds = (lo, hi) inclusive, in the working scale
    def __init__(self, shape, bounds, scale="large", **params):
        self.shape = shape
        self.bounds = bounds          # ((x0, y0, z0), (x1, y1, z1))
        self.scale = scale
        self.params = params

    @property
    def lo(self):
        return self.bounds[0]

    @property
    def hi(self):
        return self.bounds[1]

    @property
    def size(self):
        lo, hi = self.bounds
        return tuple(hi[i] - lo[i] + 1 for i in range(3))

    def count(self):
        if self.shape == "box":
            sx, sy, sz = self.size
            return sx * sy * sz
        if self.shape == "frame":
            sx, sy, sz = self.size
            t = self.params.get("thickness", 1)
            inner = (max(0, sx - 2 * t), max(0, sy - 2 * t), max(0, sz - 2 * t))
            return sx * sy * sz - inner[0] * inner[1] * inner[2]
        n = 0
        for _ in self.coords():
            n += 1
        return n

    def coords(self):
        # -> generator of (x, y, z) in the working scale
        (x0, y0, z0), (x1, y1, z1) = self.bounds
        shape = self.shape
        if shape == "box":
            for z in range(z0, z1 + 1):
                for y in range(y0, y1 + 1):
                    for x in range(x0, x1 + 1):
                        yield (x, y, z)
            return
        if shape == "frame":
            t = self.params.get("thickness", 1)
            for z in range(z0, z1 + 1):
                for y in range(y0, y1 + 1):
                    for x in range(x0, x1 + 1):
                        if (x < x0 + t or x >= x1 - t + 1 or
                                y < y0 + t or y >= y1 - t + 1 or
                                z < z0 + t or z >= z1 - t + 1):
                            yield (x, y, z)
            return
        if shape in ("sphere", "cylinder"):
            cx, cy, cz = self.params["center"]
            r = self.params["radius"]
            r2 = r * r
            height = self.params.get("height", 0)
            for z in range(z0, z1 + 1):
                if shape == "cylinder" and abs(z - cz) > height:
                    continue
                for y in range(y0, y1 + 1):
                    for x in range(x0, x1 + 1):
                        dx = x - cx
                        dy = y - cy
                        dz = z - cz
                        if dx * dx + dy * dy + dz * dz <= r2 + 1e-9:
                            yield (x, y, z)
            return
        raise ValueError("unknown selection shape: %s" % shape)

    def to_dict(self):
        lo, hi = self.bounds
        return {
            "shape": self.shape,
            "scale": self.scale,
            "bounds": {"min": list(lo), "max": list(hi)},
            "size": list(self.size),
            "count": self.count(),
            "params": {k: list(v) if isinstance(v, tuple) else v
                       for k, v in self.params.items()},
        }


def make_selection(shape, x=None, y=None, z=None, size=None, radius=None,
                   height=None, thickness=None, scale="large"):
    # Build a selection from CLI-ish arguments.
    if shape in ("box", "frame"):
        if x is None or y is None or z is None:
            raise ValueError("%s selection needs --x --y --z" % shape)
        if size is None:
            size = (1, 1, 1)
        elif isinstance(size, int):
            size = (size, size, size)
        sx, sy, sz = size
        if sx < 1 or sy < 1 or sz < 1:
            raise ValueError("size must be positive")
        sel = Selection(shape, ((x, y, z), (x + sx - 1, y + sy - 1, z + sz - 1)),
                        scale=scale, thickness=thickness or 1)
        return sel
    if shape in ("sphere", "cylinder"):
        if x is None or y is None or z is None or radius is None:
            raise ValueError("%s selection needs --x --y --z --radius" % shape)
        h = height if height is not None else radius
        lo = (int(math.floor(x - radius)), int(math.floor(y - radius)),
              int(math.floor(z - radius)))
        hi = (int(math.ceil(x + radius)), int(math.ceil(y + radius)),
              int(math.ceil(z + radius)))
        sel = Selection(shape, (lo, hi), scale=scale,
                        center=(x, y, z), radius=radius, height=h)
        return sel
    raise ValueError("unknown selection shape: %s" % shape)


# ------------------------------------------------------------------ payload
class Payload:
    # The content of a selection.
    #
    #   cells: (x, y, z) -> material            (large scale)
    #   subs:  (x, y, z) -> {(i, j, k): material} (sub-voxel detail)
    #   small: (sx, sy, sz) -> material          (small scale)
    def __init__(self, scale):
        self.scale = scale
        self.cells = {}
        self.subs = {}
        self.small = {}

    def empty(self):
        if self.scale == "small":
            return not self.small
        return not self.cells

    def count(self):
        if self.scale == "small":
            return len(self.small)
        return len(self.cells)


def collect(scene, sel):
    # Read the content of a selection out of the world.
    payload = Payload(sel.scale)
    grid = scene.region_grid(sel.lo[0], sel.lo[1], sel.lo[2],
                             sel.size[0], sel.size[1], sel.size[2], sel.scale)
    wanted = set(sel.coords())
    for zi, plane in enumerate(grid):
        for yi, row in enumerate(plane):
            for xi, (mat, src) in enumerate(row):
                p = (sel.lo[0] + xi, sel.lo[1] + yi, sel.lo[2] + zi)
                if p not in wanted:
                    continue
                if sel.scale == "small":
                    if mat:
                        payload.small[p] = mat
                    continue
                if mat == C.MAT_SUBDIV:
                    payload.cells[p] = C.MAT_SUBDIV
                    sub = collect_sub(scene, p)
                    if sub:
                        payload.subs[p] = sub
                elif mat:
                    payload.cells[p] = mat
    return payload


def collect_sub(scene, cell):
    # The sub-voxel content of one subdivided large cell.
    x, y, z = cell
    out = {}
    for k in range(C.SUB_SCALE):
        for j in range(C.SUB_SCALE):
            for i in range(C.SUB_SCALE):
                mat = scene.voxel_small(x * C.SUB_SCALE + i,
                                        y * C.SUB_SCALE + j,
                                        z * C.SUB_SCALE + k)["material"]
                if mat:
                    out[(i, j, k)] = mat
    return out


# ------------------------------------------------------------------ transform
def _center2(bounds):
    lo, hi = bounds
    return tuple(lo[i] + hi[i] for i in range(3))


def map_point(p, op, params, c2, lo):
    # Map one point of the working scale through the transform.
    # Returns the new point (still in the working scale).
    if op == "translate":
        return (p[0] + params["dx"], p[1] + params["dy"], p[2] + params["dz"])
    if op == "mirror":
        axis = params["axis"]
        out = list(p)
        i = "xyz".index(axis)
        # c2 is lo + hi, i.e. twice the centre: the mirror of p is c2 - p
        out[i] = c2[i] - p[i]
        return tuple(out)
    if op == "rotate":
        axis = params["axis"]
        turns = params["turns"] % 4
        d = tuple(2 * p[i] - c2[i] for i in range(3))
        out = list(p)
        if axis == "y":
            # (dx, dz) -> (dz, -dx) per quarter turn, seen from above
            for _ in range(turns):
                dx, dz = d[0], d[2]
                d = (dz, d[1], -dx)
        elif axis == "x":
            # (dy, dz) -> (dz, -dy)
            for _ in range(turns):
                dy, dz = d[1], d[2]
                d = (d[0], dz, -dy)
        else:
            # (dx, dy) -> (dy, -dx)
            for _ in range(turns):
                dx, dy = d[0], d[1]
                d = (dy, -dx, d[2])
        for i in range(3):
            out[i] = (c2[i] + d[i]) // 2
        return tuple(out)
    if op == "scale":
        factor = params["factor"]
        anchor = params.get("anchor", "center")
        out = list(p)
        for i in range(3):
            if anchor == "low":
                out[i] = lo[i] + (p[i] - lo[i]) * factor
            else:
                d = 2 * p[i] - c2[i]
                out[i] = (c2[i] + d * factor) // 2
        return tuple(out)
    if op == "stamp":
        t = params["target"]
        out = list(p)
        for i in range(3):
            out[i] = t[i] + (p[i] - lo[i])
        return tuple(out)
    raise ValueError("unknown transform: %s" % op)


def map_sub_offset(off, op, params):
    # Map the offset inside a large cell (0..7 on each axis) through the
    # same transform, so the detail turns with the cell it belongs to.
    if op in ("translate", "stamp"):
        return off
    if op == "mirror":
        axis = "xyz".index(params["axis"])
        out = list(off)
        out[axis] = C.SUB_SCALE - 1 - out[axis]
        return tuple(out)
    if op == "rotate":
        axis = params["axis"]
        turns = params["turns"] % 4
        out = list(off)
        if axis == "y":
            for _ in range(turns):
                i, k = out[0], out[2]
                out[0], out[2] = k, C.SUB_SCALE - 1 - i
        elif axis == "x":
            for _ in range(turns):
                j, k = out[1], out[2]
                out[1], out[2] = k, C.SUB_SCALE - 1 - j
        else:
            for _ in range(turns):
                i, j = out[0], out[1]
                out[0], out[1] = j, C.SUB_SCALE - 1 - i
        return tuple(out)
    if op == "scale":
        factor = params["factor"]
        return tuple(min(C.SUB_SCALE - 1, o * factor) for o in off)
    return off


def transform_payload(payload, sel, op, params):
    # -> (new payload, mapping function)
    lo = sel.lo
    c2 = _center2(sel.bounds)
    new = Payload(payload.scale)
    mapping = {}

    if payload.scale == "small":
        for p, mat in payload.small.items():
            q = map_point(p, op, params, c2, lo)
            mapping[p] = q
            new.small[q] = mat
        return new, mapping

    for p, mat in payload.cells.items():
        q = map_point(p, op, params, c2, lo)
        mapping[p] = q
        new.cells[q] = mat
    for p, sub in payload.subs.items():
        q = mapping.get(p, map_point(p, op, params, c2, lo))
        newsub = {}
        for off, mat in sub.items():
            newoff = map_sub_offset(off, op, params)
            newsub[newoff] = mat
        new.subs[q] = newsub
    return new, mapping


# ------------------------------------------------------------------ writing
def plan_clear(scene, payload, sel):
    # Records that empty the source of a transform.
    records = []
    skipped = []
    if payload.scale == "small":
        for p in payload.small:
            recs, applied, skip = scene.plan_set_small(p[0], p[1], p[2], C.MAT_EMPTY)
            records.extend(recs)
            skipped.extend(skip)
        return records, skipped
    for p in payload.cells:
        recs, applied, skip = scene.plan_set_large(p[0], p[1], p[2], C.MAT_EMPTY)
        records.extend(recs)
        skipped.extend(skip)
    return records, skipped


def plan_write(scene, payload, sel):
    # Records that write the transformed content.
    records = []
    skipped = []
    if payload.scale == "small":
        for p, mat in payload.small.items():
            recs, applied, skip = scene.plan_set_small(p[0], p[1], p[2], mat)
            records.extend(recs)
            skipped.extend(skip)
        return records, skipped
    for p, mat in payload.cells.items():
        if mat == C.MAT_SUBDIV:
            # the subdivision marker is not a material: the cell is written
            # empty and the sub-voxels carry the content
            recs, applied, skip = scene.plan_set_large(p[0], p[1], p[2], C.MAT_EMPTY)
            records.extend(recs)
            skipped.extend(skip)
        else:
            recs, applied, skip = scene.plan_set_large(p[0], p[1], p[2], mat)
            records.extend(recs)
            skipped.extend(skip)
    for cell, sub in payload.subs.items():
        base = (cell[0] * C.SUB_SCALE, cell[1] * C.SUB_SCALE, cell[2] * C.SUB_SCALE)
        for off, mat in sub.items():
            p = (base[0] + off[0], base[1] + off[1], base[2] + off[2])
            recs, applied, skip = scene.plan_set_small(p[0], p[1], p[2], mat)
            records.extend(recs)
            skipped.extend(skip)
    return records, skipped


def fill_selection(scene, sel, mat, dry_run=False, optimize=True):
    # Paint every voxel of a selection with one material.
    #
    # This is the non-destructive counterpart to transform: it writes the
    # selected shape itself (a box, a hollow frame, a sphere or a cylinder)
    # instead of moving existing content.  Cells that already hold the
    # requested material are skipped when optimize is true.
    records = []
    skipped = []
    changed = 0
    unchanged = 0
    if sel.scale == "small":
        for p in sel.coords():
            if optimize:
                cur = scene.voxel_small(p[0], p[1], p[2])["material"]
                if cur == mat:
                    unchanged += 1
                    continue
            recs, applied, skip = scene.plan_set_small(p[0], p[1], p[2], mat)
            if applied:
                changed += 1
            records.extend(recs)
            skipped.extend(skip)
    else:
        for p in sel.coords():
            if optimize:
                cur = scene.voxel_large(p[0], p[1], p[2])["material"]
                if cur == mat:
                    unchanged += 1
                    continue
            records.append(codec.encode_record(
                C.REC_LARGE, x=p[0], y=p[1], z=p[2], mat=mat))
            changed += 1
    report = {
        "op": "fill_shape",
        "shape": sel.shape,
        "scale": sel.scale,
        "material": mat,
        "material_name": C.mat_name(mat),
        "selected_voxels": sel.count(),
        "changed": changed,
        "unchanged": unchanged,
        "records": len(records),
        "skipped": skipped,
        "dry_run": bool(dry_run),
        "selection": sel.to_dict(),
    }
    if dry_run:
        return report, records
    result = scene.append_records(records)
    report.update(result)
    return report, records


def apply_material_op(scene, sel, op, params, dry_run=False):
    # A material operation inside a selection: "replace" or "swap".
    payload = collect(scene, sel)
    records = []
    skipped = []
    changed = 0
    if payload.scale == "small":
        items = list(payload.small.items())
    else:
        items = list(payload.cells.items())
    for p, mat in items:
        if op == "replace":
            if mat == params["material"]:
                continue
            new_mat = params["material"]
        elif op == "swap":
            if mat == params["from"]:
                new_mat = params["to"]
            elif mat == params["to"]:
                new_mat = params["from"]
            else:
                continue
        else:
            raise ValueError("unknown material op: %s" % op)
        changed += 1
        if payload.scale == "small":
            recs, applied, skip = scene.plan_set_small(p[0], p[1], p[2], new_mat)
        else:
            recs, applied, skip = scene.plan_set_large(p[0], p[1], p[2], new_mat)
        records.extend(recs)
        skipped.extend(skip)
    report = {
        "op": op,
        "params": {k: v for k, v in params.items()},
        "scale": sel.scale,
        "source_voxels": payload.count(),
        "changed": changed,
        "records": len(records),
        "skipped": skipped,
        "dry_run": bool(dry_run),
    }
    if dry_run:
        return report, records
    result = scene.append_records(records)
    report.update(result)
    return report, records


def apply_transform(scene, sel, op, params, copy=False, dry_run=False):
    # Read the selection, transform it, write it back.
    #
    # The source is cleared first and the target written afterwards, so a
    # target that overlaps the source ends up with the moved content.
    payload = collect(scene, sel)
    new, mapping = transform_payload(payload, sel, op, params)

    records = []
    skipped = []
    if not copy:
        clear_records, clear_skipped = plan_clear(scene, payload, sel)
        records.extend(clear_records)
        skipped.extend(clear_skipped)
    write_records, write_skipped = plan_write(scene, new, sel)
    records.extend(write_records)
    skipped.extend(write_skipped)

    report = {
        "op": op,
        "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()},
        "scale": sel.scale,
        "copy": copy,
        "source_voxels": payload.count(),
        "written_voxels": new.count(),
        "records": len(records),
        "skipped": skipped,
        "dry_run": bool(dry_run),
    }
    if dry_run:
        return report, records
    result = scene.append_records(records)
    report.update(result)
    return report, records

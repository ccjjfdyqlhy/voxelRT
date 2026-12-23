# The ruler and the alignment checker.
#
# "measure" answers the ruler question: how far apart are two points, in
# which direction, and where do they sit on the chunk / set grid.
#
# "align" checks a box against the grids the world is built on (the block,
# the medium block, the chunk and the set) and reports how far off it is.
#
# "check" compares a box against its own content: where the content really
# is, whether it is centred in the box, and whether it is symmetric.

import math

from . import constants as C
from .scene import floor_div

# The grids a structure can be aligned to, in large blocks.
GRIDS = [
    ("block", 1.0),
    ("medium", 0.5),
    ("chunk", float(C.CHUNK)),
    ("set", float(C.SET_LARGE)),
]


def _grid_report(value, size):
    # How well does a coordinate sit on a grid of the given size?
    if size <= 0:
        return None
    frac = value / size
    nearest = round(frac)
    offset = frac - nearest
    return {
        "grid_size": size,
        "aligned": abs(offset) < 1e-9,
        "offset_blocks": offset * size,
        "snapped": nearest * size,
    }


def measure(scene, p1, p2, scale="large"):
    # The ruler between two points.
    unit = 1.0 if scale == "large" else 1.0 / C.SUB_SCALE
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dz = p2[2] - p1[2]
    distance = math.sqrt(dx * dx + dy * dy + dz * dz) * unit
    axes = [name for name, d in (("x", dx), ("y", dy), ("z", dz)) if abs(d) > 1e-12]
    if not axes:
        direction = "none"
    elif len(axes) == 1:
        direction = axes[0]
    elif len(axes) == 2:
        direction = "".join(axes) + "-diagonal"
    else:
        direction = "space-diagonal"

    def chunk_of(p):
        if scale == "small":
            span = C.CHUNK * C.SUB_SCALE
            return (floor_div(p[0], span), floor_div(p[1], span), floor_div(p[2], span))
        return (floor_div(p[0], C.CHUNK), floor_div(p[1], C.CHUNK), floor_div(p[2], C.CHUNK))

    def set_of(p):
        c = chunk_of(p)
        return (floor_div(c[0], C.SET_CHUNKS), floor_div(c[1], C.SET_CHUNKS),
                floor_div(c[2], C.SET_CHUNKS))

    out = {
        "from": list(p1),
        "to": list(p2),
        "scale": scale,
        "delta": [dx, dy, dz],
        "delta_blocks": [dx * unit, dy * unit, dz * unit],
        "distance_blocks": distance,
        "manhattan_blocks": (abs(dx) + abs(dy) + abs(dz)) * unit,
        "direction": direction,
        "from_chunk": list(chunk_of(p1)),
        "to_chunk": list(chunk_of(p2)),
        "from_set": list(set_of(p1)),
        "to_set": list(set_of(p2)),
        "chunks_spanned": [
            abs(chunk_of(p2)[i] - chunk_of(p1)[i]) for i in range(3)],
        "sets_spanned": [
            abs(set_of(p2)[i] - set_of(p1)[i]) for i in range(3)],
    }
    grids = []
    for name, size in GRIDS:
        rep = {"name": name}
        rep["from"] = _grid_report(p1[0] * unit, size)
        rep["to"] = _grid_report(p2[0] * unit, size)
        grids.append(rep)
    out["grid"] = grids
    return out


def align(box, scale="large"):
    # Alignment of a box against the world grids.
    unit = 1.0 if scale == "large" else 1.0 / C.SUB_SCALE
    lo, hi = box
    size = [hi[i] - lo[i] + 1 for i in range(3)]
    out = {
        "bounds": {"min": list(lo), "max": list(hi)},
        "size": size,
        "scale": scale,
        "axes": [],
    }
    worst = 0.0
    for i, name in enumerate("xyz"):
        axis = {"axis": name,
                "min": lo[i] * unit,
                "max": hi[i] * unit,
                "size": size[i] * unit}
        grids = []
        for gname, gsize in GRIDS:
            rep = _grid_report(lo[i] * unit, gsize)
            rep["name"] = gname
            rep["end_aligned"] = abs(((hi[i] + 1) * unit / gsize)
                                     - round((hi[i] + 1) * unit / gsize)) < 1e-9
            grids.append(rep)
            if not rep["aligned"] and not rep["end_aligned"]:
                worst = max(worst, abs(rep["offset_blocks"]))
        axis["grids"] = grids
        out["axes"].append(axis)
    out["worst_offset_blocks"] = worst
    out["aligned_to_chunk"] = all(
        g["aligned"] for a in out["axes"] for g in a["grids"] if g["name"] == "chunk")
    out["aligned_to_set"] = all(
        g["aligned"] for a in out["axes"] for g in a["grids"] if g["name"] == "set")
    return out


def heightmap(scene, x, z, nx=1, nz=1, y_min=-32, y_max=128, ignore=()):
    # The topmost non-empty voxel of each (x, z) column in a rectangle.
    #
    # Rows are returned from high z to low z and columns from low x to high x,
    # matching the way get_region draws horizontal slices.  Coordinates that
    # have no solid voxel in the scanned range get y = None.
    ignore_ids = set()
    for name in ignore or ():
        mid = C.mat_id(name)
        if mid is None:
            raise ValueError("unknown material to ignore: %r" % name)
        ignore_ids.add(mid)
    rows = []
    counts = {}
    for zz in range(z + nz - 1, z - 1, -1):
        ys = []
        mats = []
        for xx in range(x, x + nx):
            found_y = None
            found_mat = C.MAT_EMPTY
            for yy in range(int(y_max), int(y_min) - 1, -1):
                mat = scene.voxel_large(xx, yy, zz)["material"]
                if mat != C.MAT_EMPTY and mat not in ignore_ids:
                    found_y = yy
                    found_mat = mat
                    break
            ys.append(found_y)
            mats.append(found_mat)
            key = C.mat_name(found_mat) if found_y is not None else None
            counts[key] = counts.get(key, 0) + 1
        rows.append({"z": zz, "y": ys, "materials": mats})
    return {
        "origin": [x, z],
        "size": [nx, nz],
        "y_range": [y_min, y_max],
        "ignore": list(ignore or ()),
        "row_order": "z_desc",
        "col_order": "x_asc",
        "counts": counts,
        "rows": rows,
    }


def check(scene, box, scale="large"):
    # Compare a box with its own content.
    lo, hi = box
    nx = hi[0] - lo[0] + 1
    ny = hi[1] - lo[1] + 1
    nz = hi[2] - lo[2] + 1
    grid = scene.region_grid(lo[0], lo[1], lo[2], nx, ny, nz, scale)

    content = {}
    counts = {}
    for zi, plane in enumerate(grid):
        for yi, row in enumerate(plane):
            for xi, (mat, src) in enumerate(row):
                p = (lo[0] + xi, lo[1] + yi, lo[2] + zi)
                if mat and mat != C.MAT_SUBDIV:
                    content[p] = mat
                    counts[mat] = counts.get(mat, 0) + 1
                elif mat == C.MAT_SUBDIV:
                    content[p] = mat
                    counts[mat] = counts.get(mat, 0) + 1

    out = {
        "bounds": {"min": list(lo), "max": list(hi)},
        "size": [nx, ny, nz],
        "scale": scale,
        "filled": len(content),
        "material_counts": {C.mat_name(m): c for m, c in sorted(counts.items())},
    }
    if content:
        cmin = [min(p[i] for p in content) for i in range(3)]
        cmax = [max(p[i] for p in content) for i in range(3)]
        out["content_bounds"] = {"min": cmin, "max": cmax}
        # how far the content is off the centre of the box, in half blocks
        centre = [(lo[i] + hi[i]) / 2.0 for i in range(3)]
        ccentre = [(cmin[i] + cmax[i]) / 2.0 for i in range(3)]
        out["centred"] = {
            "box_centre": centre,
            "content_centre": ccentre,
            "offset": [ccentre[i] - centre[i] for i in range(3)],
        }
        out["content_alignment"] = align((cmin, cmax), scale)
    else:
        out["content_bounds"] = None
        out["centred"] = None

    # symmetry about the centre of the box, per axis
    symmetry = {}
    for i, name in enumerate("xyz"):
        mismatches = 0
        compared = 0
        examples = []
        for p, mat in content.items():
            q = list(p)
            q[i] = lo[i] + hi[i] - p[i]
            q = tuple(q)
            if q == p:
                continue
            compared += 1
            other = content.get(q)
            if other != mat:
                mismatches += 1
                if len(examples) < 5:
                    examples.append({"a": list(p), "b": list(q),
                                     "a_material": C.mat_name(mat),
                                     "b_material": C.mat_name(other) if other is not None else None})
        symmetry[name] = {
            "symmetric": mismatches == 0,
            "mismatches": mismatches,
            "compared": compared,
            "examples": examples,
        }
    out["symmetry"] = symmetry
    out["aligned_to_chunk"] = out.get("content_alignment", {}).get("aligned_to_chunk")
    out["aligned_to_set"] = out.get("content_alignment", {}).get("aligned_to_set")
    return out

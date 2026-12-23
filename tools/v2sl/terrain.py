# High-resolution terrain editing for v2sl.
#
# Agents edit a TerrainTile (a small-block height field with material layers)
# instead of emitting one REC_SMALL per voxel.  compile_tile() turns the tile
# into the cheapest journal records the save format supports: REC_LARGE for
# uniform cells, REC_MEDIUM for aligned 4x4x4 full groups and REC_SMALL only
# for leftovers.  Only cells that actually change are written.

import math
import re

from . import codec
from . import constants as C
from .scene import floor_div, chunk_of_large

_AB = C.SUB_SCALE


def _round_height(value):
    if value is None:
        return None
    return int(round(float(value)))


def _mat(material):
    if isinstance(material, bool):
        raise ValueError("material must be a name or id")
    mid = C.mat_id(material)
    if mid is None:
        raise ValueError("unknown material: %r" % (material,))
    if mid == C.MAT_SUBDIV:
        raise ValueError("Subdiv is an internal marker, not a material")
    return mid


def _hash01(x, z, seed=0):
    s = math.sin(x * 127.1 + z * 311.7 + seed * 74.7 + 0.123) * 43758.5453123
    return s - math.floor(s)


def _value_noise(x, z, scale=1.0, seed=0):
    scale = float(scale) or 1.0
    fx, fz = float(x) / scale, float(z) / scale
    ix, iz = math.floor(fx), math.floor(fz)
    tx, tz = fx - ix, fz - iz
    ux = tx * tx * (3.0 - 2.0 * tx)
    uz = tz * tz * (3.0 - 2.0 * tz)
    a = _hash01(ix, iz, seed)
    b = _hash01(ix + 1, iz, seed)
    c = _hash01(ix, iz + 1, seed)
    d = _hash01(ix + 1, iz + 1, seed)
    return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz


def _fbm(x, z, scale=1.0, octaves=4, seed=0):
    total = 0.0
    amp = 1.0
    norm = 0.0
    freq = 1.0
    for i in range(max(1, int(octaves))):
        total += amp * _value_noise(x, z, float(scale) / freq, seed + i * 17)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / norm if norm else 0.0


# ------------------------------------------------------------- surface reads
def top_small(scene, sx, sz, y_min=-256, y_max=1024, ignore=(), views=None):
    """Highest non-empty small voxel at a horizontal small coordinate."""
    ignore = set(ignore or ())
    if views is None:
        views = {}
    lx_world = floor_div(sx, _AB)
    lz_world = floor_div(sz, _AB)
    ox, oz = sx % _AB, sz % _AB
    ly_hi = floor_div(int(y_max), _AB)
    ly_lo = floor_div(int(y_min), _AB)
    for ly_world in range(ly_hi, ly_lo - 1, -1):
        cx, cy, cz = chunk_of_large(lx_world, ly_world, lz_world)
        key = (cx, cy, cz)
        view = views.get(key)
        if view is None:
            view = scene.chunk_view(cx, cy, cz)
            views[key] = view
        lx = lx_world & (C.CHUNK - 1)
        ly = ly_world & (C.CHUNK - 1)
        lz = lz_world & (C.CHUNK - 1)
        ci = (lz * C.CHUNK + ly) * C.CHUNK + lx
        mat = view.cells[ci]
        if mat == C.MAT_EMPTY:
            continue
        if mat == C.MAT_SUBDIV:
            sub = view.subs.get(ci)
            if sub is None:
                continue
            for oy in range(_AB - 1, -1, -1):
                y = ly_world * _AB + oy
                if y < y_min or y > y_max:
                    continue
                sm = sub[(oz * _AB + oy) * _AB + ox]
                if sm != C.MAT_EMPTY and sm not in ignore:
                    return y, sm
        else:
            if mat in ignore:
                continue
            top = min(ly_world * _AB + _AB - 1, int(y_max))
            if top >= int(y_min):
                return top, mat
    return None


def surface_map(scene, x, z, nx, nz, unit="small", y_min=None, y_max=None,
                ignore=()):
    """Read a rectangle of surface heights and top materials.

    unit='small': x, z, nx, nz and the returned heights use 1/8-block units.
    unit='large': x, z, nx, nz and heights use whole blocks (one cell per
    column, matching the legacy heightmap).
    """
    unit = str(unit or "small").lower()
    if unit not in ("small", "large"):
        raise ValueError("unit must be 'small' or 'large'")
    ignore_ids = set()
    for name in ignore or ():
        mid = C.mat_id(name)
        if mid is None:
            raise ValueError("unknown material to ignore: %r" % (name,))
        ignore_ids.add(mid)
    if unit == "small":
        ymin = -256 if y_min is None else int(y_min)
        ymax = 1024 if y_max is None else int(y_max)
    else:
        ymin = -32 if y_min is None else int(y_min)
        ymax = 128 if y_max is None else int(y_max)
    views = {}
    rows = []
    counts = {}
    for zz in range(z + nz - 1, z - 1, -1):
        ys = []
        mats = []
        for xx in range(x, x + nx):
            if unit == "small":
                hit = top_small(scene, xx, zz, ymin, ymax, ignore_ids, views)
            else:
                hit = None
                for yy in range(ymax, ymin - 1, -1):
                    mid = scene.voxel_large(xx, yy, zz)["material"]
                    if mid != C.MAT_EMPTY and mid not in ignore_ids:
                        hit = (yy, mid)
                        break
            if hit is None:
                ys.append(None)
                mats.append(C.MAT_EMPTY)
                key = None
            else:
                ys.append(hit[0])
                mats.append(hit[1])
                key = C.mat_name(hit[1])
            counts[str(key)] = counts.get(str(key), 0) + 1
        rows.append({"z": zz, "y": ys, "materials": mats})
    return {
        "origin": [x, z],
        "size": [nx, nz],
        "unit": unit,
        "height_unit": unit,
        "y_range": [ymin, ymax],
        "ignore": list(ignore or ()),
        "row_order": "z_desc",
        "col_order": "x_asc",
        "counts": counts,
        "rows": rows,
    }


def section_small(scene, axis, x, z, y, length, depth=64, unit="small",
                  ignore=()):
    """Return a vertical profile along one horizontal line at fixed height range."""
    # axis 'x': walk x..x+length-1 at fixed z; axis 'z': walk z..z+length-1.
    out = []
    y_top = y if unit == "small" else y * _AB
    y_bot = y_top - (depth if unit == "small" else depth * _AB)
    ignore_ids = set()
    for name in ignore or ():
        mid = C.mat_id(name)
        if mid is None:
            raise ValueError("unknown material to ignore: %r" % (name,))
        ignore_ids.add(mid)
    for i in range(length):
        if axis == "x":
            sx, sz = (x + i, z) if unit == "small" else ((x + i) * _AB + 4, z * _AB + 4)
        else:
            sx, sz = (x, z + i) if unit == "small" else (x * _AB + 4, (z + i) * _AB + 4)
        samples = []
        last = None
        run = 0
        for sy in range(y_top, y_bot - 1, -1):
            mid = scene.voxel_small(sx, sy, sz)["material"]
            if mid == C.MAT_SUBDIV:
                mid = C.MAT_EMPTY
            if mid in ignore_ids:
                mid = C.MAT_EMPTY
            if mid == last:
                run += 1
                continue
            if last is not None:
                samples.append({"material": C.mat_name(last), "thickness": run})
            last = mid
            run = 1
        if last is not None:
            samples.append({"material": C.mat_name(last), "thickness": run})
        out.append({"coord": (x + i) if axis == "x" else (z + i),
                    "layers": samples})
    return {"axis": axis, "unit": unit, "origin": [x, y, z],
            "length": length, "depth": depth, "columns": out}


# ------------------------------------------------------------- masks
def _mask_weights(tile, mask):
    n = tile.nx * tile.nz
    if mask is None:
        return [1.0] * n
    if mask is True:
        return [1.0] * n
    if not isinstance(mask, dict):
        raise ValueError("mask must be a dict or None")
    kind = str(mask.get("type", mask.get("shape", "box"))).lower()
    weights = [0.0] * n
    if kind == "box":
        x0 = float(mask.get("x0", tile.x0 * _AB))
        z0 = float(mask.get("z0", tile.z0 * _AB))
        x1 = float(mask.get("x1", (tile.x1 + 1) * _AB - 1))
        z1 = float(mask.get("z1", (tile.z1 + 1) * _AB - 1))
        for iz in range(tile.nz):
            az = tile.z0 * _AB + iz + 0.5
            if az < z0 or az > z1 + 1:
                continue
            for ix in range(tile.nx):
                ax = tile.x0 * _AB + ix + 0.5
                if x0 <= ax <= x1 + 1:
                    weights[iz * tile.nx + ix] = 1.0
    elif kind == "ellipse":
        cx = float(mask["x"])
        cz = float(mask["z"])
        rx = float(mask["rx"])
        rz = float(mask.get("rz", rx))
        falloff = float(mask.get("falloff", 0.0))
        for iz in range(tile.nz):
            az = tile.z0 * _AB + iz + 0.5
            dz = (az - cz) / max(rz, 1e-9)
            for ix in range(tile.nx):
                ax = tile.x0 * _AB + ix + 0.5
                dx = (ax - cx) / max(rx, 1e-9)
                d = math.sqrt(dx * dx + dz * dz)
                if d > 1.0:
                    continue
                if falloff > 0:
                    inner = max(0.0, 1.0 - falloff)
                    if d <= inner:
                        w = 1.0
                    else:
                        w = max(0.0, (1.0 - d) / max(1e-9, falloff))
                else:
                    w = 1.0
                weights[iz * tile.nx + ix] = w
    elif kind == "polygon":
        pts = [(float(p[0]), float(p[1])) for p in mask.get("points", [])]
        if len(pts) < 3:
            raise ValueError("polygon mask needs at least 3 points")
        for iz in range(tile.nz):
            az = tile.z0 * _AB + iz + 0.5
            for ix in range(tile.nx):
                ax = tile.x0 * _AB + ix + 0.5
                inside = False
                j = len(pts) - 1
                for i in range(len(pts)):
                    xi, zi = pts[i]
                    xj, zj = pts[j]
                    if ((zi > az) != (zj > az)) and (
                            ax < (xj - xi) * (az - zi) / (zj - zi + 1e-30) + xi):
                        inside = not inside
                    j = i
                weights[iz * tile.nx + ix] = 1.0 if inside else 0.0
    else:
        raise ValueError("unknown mask type: %r" % kind)
    return weights


def _parse_layer_list(layers):
    out = []
    if layers is None:
        return out
    for item in layers:
        if isinstance(item, dict):
            mat = _mat(item.get("material", item.get("mat")))
            thick = item.get("thickness", item.get("depth"))
        elif isinstance(item, (list, tuple)):
            if not item:
                raise ValueError("empty strata entry")
            mat = _mat(item[0])
            thick = item[1] if len(item) > 1 else None
        else:
            raise ValueError("strata entries need [material, thickness]")
        if thick is not None:
            thick = int(thick)
            if thick < 1:
                raise ValueError("strata thickness must be positive")
        out.append((mat, thick))
    return out


class TerrainTile:
    """A small-block height field with material layers for one XZ site."""

    def __init__(self, scene, x0, z0, x1, z1, y_min=None, y_max=None,
                 base_y=None, ignore=(), max_cells=None):
        x0, z0, x1, z1 = int(x0), int(z0), int(x1), int(z1)
        if x1 < x0 or z1 < z0:
            raise ValueError("terrain bounds are inside out")
        cells = (x1 - x0 + 1) * (z1 - z0 + 1)
        if max_cells is not None and cells > int(max_cells):
            raise ValueError("terrain site spans %d large blocks (max %d)"
                             % (cells, int(max_cells)))
        self.scene = scene
        self.x0, self.z0, self.x1, self.z1 = x0, z0, x1, z1
        self.nx = (x1 - x0 + 1) * _AB
        self.nz = (z1 - z0 + 1) * _AB
        self.y_min_small = -256 if y_min is None else int(y_min)
        self.y_max_small = 1024 if y_max is None else int(y_max)
        if self.y_min_small > self.y_max_small:
            raise ValueError("y_min must be <= y_max")
        self.layers = []
        self.paint_mat = [0] * (self.nx * self.nz)
        self.paint_depth = [0] * (self.nx * self.nz)
        self.preserve = []           # small-coordinate boxes (x0,y0,z0,x1,y1,z1)
        self.override_by_cell = {}   # large cell -> {sub_index: material}
        self.override = {}           # (sx,sy,sz) -> material (for 3D ops)
        self.default_mat = C.MAT_STONE
        self.base_y = base_y
        self._read_surface(ignore)
        self.orig_height = list(self.height)

    # -- reading -------------------------------------------------------
    def _read_surface(self, ignore):
        ignore_ids = set()
        for name in ignore or ():
            mid = C.mat_id(name)
            if mid is None:
                raise ValueError("unknown material to ignore: %r" % (name,))
            ignore_ids.add(mid)
        views = {}
        n = self.nx * self.nz
        self.height = [None] * n
        self.top_mat = [C.MAT_EMPTY] * n
        top_counts = {}
        for iz in range(self.nz):
            az = self.z0 * _AB + iz
            for ix in range(self.nx):
                ax = self.x0 * _AB + ix
                hit = top_small(self.scene, ax, az, self.y_min_small,
                                self.y_max_small, ignore_ids, views)
                if hit is not None:
                    self.height[iz * self.nx + ix] = hit[0]
                    self.top_mat[iz * self.nx + ix] = hit[1]
                    top_counts[hit[1]] = top_counts.get(hit[1], 0) + 1
        if top_counts:
            self.default_mat = max(top_counts, key=top_counts.get)
            if self.base_y is None:
                lows = [h for h in self.height if h is not None]
                self.base_y = (min(lows) - _AB) if lows else self.y_min_small
        elif self.base_y is None:
            self.base_y = self.y_min_small

    # -- helpers -------------------------------------------------------
    def _idx(self, ix, iz):
        return iz * self.nx + ix

    def small_x(self, ix):
        return self.x0 * _AB + ix

    def small_z(self, iz):
        return self.z0 * _AB + iz

    def stats(self):
        changed = 0
        min_h = None
        max_h = None
        total = 0
        for i, h in enumerate(self.height):
            if h != self.orig_height[i]:
                changed += 1
            if h is not None:
                r = _round_height(h)
                min_h = r if min_h is None else min(min_h, r)
                max_h = r if max_h is None else max(max_h, r)
                total += r
        filled = sum(1 for h in self.height if h is not None)
        return {
            "bounds_large": [self.x0, self.z0, self.x1, self.z1],
            "size_small": [self.nx, self.nz],
            "changed_columns": changed,
            "filled_columns": filled,
            "height_min": min_h,
            "height_max": max_h,
            "height_mean": (total / filled) if filled else None,
            "base_y": self.base_y,
            "y_range": [self.y_min_small, self.y_max_small],
            "override_voxels": len(self.override),
            "material_counts": {
                C.mat_name(m): c for m, c in
                sorted(self._material_counts().items())
            },
        }

    def _material_counts(self):
        counts = {}
        for m in self.top_mat:
            if m:
                counts[m] = counts.get(m, 0) + 1
        return counts

    # -- geometry operations ------------------------------------------
    def set_height(self, height, mask=None):
        """Set every masked column to one small-block surface height."""
        h = None if height is None else int(round(float(height)))
        if h is not None and not (self.y_min_small <= h <= self.y_max_small):
            raise ValueError("height %d is outside y range [%d, %d]"
                             % (h, self.y_min_small, self.y_max_small))
        w = _mask_weights(self, mask)
        n_changed = 0
        for i, wt in enumerate(w):
            if wt >= 0.5:
                if self.height[i] != h:
                    self.height[i] = h
                    n_changed += 1
        return {"op": "set_height", "height": h, "columns_changed": n_changed}

    def add_height(self, dy, mask=None, falloff=0.0):
        """Add a signed height delta to masked columns (float-safe)."""
        w = _mask_weights(self, mask)
        changed = 0
        for i, wt in enumerate(w):
            if wt <= 0 or self.height[i] is None:
                continue
            if falloff > 0:
                wt = wt * wt
            nh = float(self.height[i]) + float(dy) * wt
            lim = min(self.y_max_small, max(self.y_min_small, self.y_max_small))
            if nh > lim:
                nh = lim
            if nh < self.y_min_small:
                nh = self.y_min_small
            if nh != self.height[i]:
                self.height[i] = nh
                changed += 1
        return {"op": "add_height", "dy": float(dy), "columns_changed": changed}

    raise_height = add_height

    def flatten(self, y, mask=None):
        """Blend masked columns to height y (mask falloff gives soft edges)."""
        h = int(round(float(y)))
        w = _mask_weights(self, mask)
        changed = 0
        for i, wt in enumerate(w):
            if wt <= 0:
                continue
            cur = self.height[i]
            if cur is None:
                nh = float(h) if wt >= 1.0 else None
            else:
                nh = float(cur) * (1.0 - wt) + float(h) * wt
            if nh != cur:
                self.height[i] = nh
                changed += 1
        return {"op": "flatten", "height": h, "columns_changed": changed}

    def smooth(self, radius=4, strength=0.5, iterations=1, mask=None):
        """Box-smooth the height field. Preserves None (empty) columns."""
        r = max(1, int(radius))
        strength = max(0.0, min(1.0, float(strength)))
        w = _mask_weights(self, mask)
        changed = 0
        for _ in range(max(1, int(iterations))):
            old = list(self.height)
            new = list(old)
            for iz in range(self.nz):
                z0 = max(0, iz - r)
                z1 = min(self.nz, iz + r + 1)
                for ix in range(self.nx):
                    i = iz * self.nx + ix
                    if w[i] <= 0 or old[i] is None:
                        continue
                    x0 = max(0, ix - r)
                    x1 = min(self.nx, ix + r + 1)
                    total = 0.0
                    count = 0
                    for zz in range(z0, z1):
                        base = zz * self.nx
                        for xx in range(x0, x1):
                            v = old[base + xx]
                            if v is not None:
                                total += v
                                count += 1
                    if count:
                        target = total / count
                        nh = old[i] + (target - old[i]) * strength * w[i]
                        if nh != old[i]:
                            new[i] = nh
                            changed += 1
            self.height = new
        return {"op": "smooth", "radius": r, "strength": strength,
                "iterations": int(iterations), "columns_changed": changed}

    def erode(self, iterations=10, rate=0.3, thermal=True, talus=0.5,
              mask=None):
        """Thermal / slope erosion on the height field."""
        iters = max(1, int(iterations))
        rate = max(0.0, min(1.0, float(rate)))
        w = _mask_weights(self, mask)
        changed = 0
        deltas = [0.0] * (self.nx * self.nz)
        for _ in range(iters):
            for i in range(len(deltas)):
                deltas[i] = 0.0
            for iz in range(self.nz):
                for ix in range(self.nx):
                    i = iz * self.nx + ix
                    h = self.height[i]
                    if h is None or w[i] <= 0:
                        continue
                    for dix, diz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx_ = ix + dix
                        nz_ = iz + diz
                        if nx_ < 0 or nx_ >= self.nx or nz_ < 0 or nz_ >= self.nz:
                            continue
                        j = nz_ * self.nx + nx_
                        hn = self.height[j]
                        if hn is None:
                            continue
                        diff = h - hn
                        if thermal:
                            excess = diff - float(talus)
                            if excess > 0:
                                move = excess * 0.25 * rate * w[i]
                                deltas[i] -= move
                                deltas[j] += move
                        else:
                            # flow erosion: steep cells lose a little height and
                            # deposit it on lower neighbours.
                            if diff > 0:
                                move = min(diff * 0.25, diff * 0.25 * rate)
                                move *= w[i]
                                deltas[i] -= move * 0.1
                                deltas[j] += move * 0.05
            for i, d in enumerate(deltas):
                if d:
                    h = self.height[i]
                    if h is not None:
                        self.height[i] = h + d * 0.1 if not thermal else h + d
                        changed += 1
        return {"op": "erode", "iterations": iters, "rate": rate,
                "thermal": bool(thermal), "columns_changed": changed}

    def terrace(self, step=4, stiffness=0.8, mask=None):
        """Quantize heights to steps in small-block units."""
        step = max(1, int(step))
        stiff = max(0.0, min(1.0, float(stiffness)))
        w = _mask_weights(self, mask)
        changed = 0
        for i, wt in enumerate(w):
            h = self.height[i]
            if h is None or wt <= 0:
                continue
            q = round(float(h) / step) * step
            nh = h + (q - h) * stiff * wt
            if nh != h:
                self.height[i] = nh
                changed += 1
        return {"op": "terrace", "step": step, "columns_changed": changed}

    def noise(self, amp=1.0, scale=32.0, octaves=4, seed=0, mask=None):
        """Add deterministic fbm detail to the height field."""
        w = _mask_weights(self, mask)
        changed = 0
        for iz in range(self.nz):
            az = self.small_z(iz)
            for ix in range(self.nx):
                i = iz * self.nx + ix
                h = self.height[i]
                if h is None or w[i] <= 0:
                    continue
                ax = self.small_x(ix)
                perlin = _fbm(ax, az, scale=float(scale), octaves=int(octaves),
                              seed=int(seed))
                nh = float(h) + (perlin * 2.0 - 1.0) * float(amp) * w[i]
                if nh != h:
                    self.height[i] = nh
                    changed += 1
        return {"op": "noise", "amp": float(amp), "scale": float(scale),
                "octaves": int(octaves), "seed": int(seed),
                "columns_changed": changed}

    def ramp(self, x0, z0, h0, x1, z1, h1, width=0, mask=None):
        """Linear height ramp along a segment, optionally confined to a corridor."""
        if mask is None and width and width > 0:
            # corridor mask along the segment
            w = [0.0] * (self.nx * self.nz)
            for iz in range(self.nz):
                az = self.small_z(iz)
                for ix in range(self.nx):
                    ax = self.small_x(ix)
                    d = _dist_segment(ax, az, x0, z0, x1, z1)
                    if d <= width:
                        wt = 1.0 if d <= width * 0.5 else \
                            max(0.0, 1.0 - (d - width * 0.5) / (width * 0.5))
                        w[iz * self.nx + ix] = wt
        else:
            w = _mask_weights(self, mask)
        dx, dz = float(x1 - x0), float(z1 - z0)
        denom = dx * dx + dz * dz
        changed = 0
        for iz in range(self.nz):
            az = self.small_z(iz)
            for ix in range(self.nx):
                i = iz * self.nx + ix
                wt = w[i]
                if wt <= 0:
                    continue
                ax = self.small_x(ix)
                if denom <= 1e-9:
                    t = 0.0
                else:
                    t = ((ax - x0) * dx + (az - z0) * dz) / denom
                    t = max(0.0, min(1.0, t))
                target = float(h0) + (float(h1) - float(h0)) * t
                cur = self.height[i]
                nh = target if cur is None else cur + (target - cur) * wt
                if nh != cur:
                    self.height[i] = nh
                    changed += 1
        return {"op": "ramp", "columns_changed": changed}

    cliff = ramp

    def carve_river(self, points, depth=2.0, width=3.0, mask=None):
        """Lower the terrain along a polyline (a stream or trench)."""
        pts = [(float(p[0]), float(p[1])) for p in points]
        if len(pts) < 2:
            raise ValueError("carve_river needs at least two points")
        w = _mask_weights(self, mask)
        changed = 0
        for iz in range(self.nz):
            az = self.small_z(iz)
            for ix in range(self.nx):
                i = iz * self.nx + ix
                h = self.height[i]
                if h is None or w[i] <= 0:
                    continue
                ax = self.small_x(ix)
                best = 1e30
                for k in range(len(pts) - 1):
                    d = _dist_segment(ax, az, pts[k][0], pts[k][1],
                                      pts[k + 1][0], pts[k + 1][1])
                    if d < best:
                        best = d
                if best > width:
                    continue
                wt = 1.0 if best <= width * 0.4 else \
                    max(0.0, 1.0 - (best - width * 0.4) / (width * 0.6))
                nh = float(h) - float(depth) * wt * w[i]
                if nh != h:
                    self.height[i] = nh
                    changed += 1
        return {"op": "carve_river", "depth": float(depth),
                "width": float(width), "columns_changed": changed}

    def carve_basin(self, x, z, rx, rz, depth=3.0, falloff=0.6, mask=None):
        """Lower an elliptical basin with a soft rim."""
        w = _mask_weights(self, mask)
        cx, cz = float(x), float(z)
        rx, rz = max(1e-9, float(rx)), max(1e-9, float(rz))
        falloff = max(0.0, min(1.0, float(falloff)))
        changed = 0
        for iz in range(self.nz):
            az = self.small_z(iz)
            dz = (az - cz) / rz
            for ix in range(self.nx):
                i = iz * self.nx + ix
                h = self.height[i]
                if h is None or w[i] <= 0:
                    continue
                ax = self.small_x(ix)
                dx = (ax - cx) / rx
                d = math.sqrt(dx * dx + dz * dz)
                if d > 1.0:
                    continue
                if d <= 1.0 - falloff or falloff <= 0:
                    wt = 1.0
                else:
                    wt = max(0.0, (1.0 - d) / falloff)
                nh = float(h) - float(depth) * wt * w[i]
                if nh != h:
                    self.height[i] = nh
                    changed += 1
        return {"op": "carve_basin", "depth": float(depth),
                "columns_changed": changed}

    def paint(self, material, depth=1, where=None, mask=None):
        """Override the top material for a depth (in small blocks)."""
        mid = _mat(material)
        depth = max(1, int(depth))
        w = _mask_weights(self, mask)
        slope = self._slope_map()
        cond = _parse_where(where)
        changed = 0
        for i, wt in enumerate(w):
            if wt < 0.5 or self.height[i] is None:
                continue
            if cond is not None and not cond(slope[i]):
                continue
            if self.paint_mat[i] != mid or self.paint_depth[i] != depth:
                changed += 1
            self.paint_mat[i] = mid
            self.paint_depth[i] = depth
        return {"op": "paint", "material": C.mat_name(mid),
                "depth": depth, "columns_changed": changed}

    def strata(self, layers):
        """Set a top-down material layer stack, e.g. [('Grass',1),('Dirt',3),('Stone',None)]."""
        self.layers = _parse_layer_list(layers)
        return {"op": "strata",
                "layers": [[C.mat_name(m), t] for m, t in self.layers]}

    def _set_override(self, sx, sy, sz, mat):
        cell = (floor_div(sx, _AB), floor_div(sy, _AB), floor_div(sz, _AB))
        idx = ((sz & 7) * _AB + (sy & 7)) * _AB + (sx & 7)
        self.override[(sx, sy, sz)] = mat
        self.override_by_cell.setdefault(cell, {})[idx] = mat

    def _clip_small(self, x0, x1, z0, z1):
        lo_x = self.x0 * _AB
        hi_x = (self.x1 + 1) * _AB - 1
        lo_z = self.z0 * _AB
        hi_z = (self.z1 + 1) * _AB - 1
        return max(x0, lo_x), min(x1, hi_x), max(z0, lo_z), min(z1, hi_z)

    def volume_sphere(self, x, y, z, radius, material=None, mode="carve"):
        """Carve or fill a sphere in small-block volume coordinates."""
        r = float(radius)
        if r <= 0:
            raise ValueError("sphere radius must be positive")
        if mode == "carve" and material in (None, "", "Empty", "empty"):
            mat = C.MAT_EMPTY
        else:
            mat = _mat(material if material not in (None, "") else "Stone")
        cx, cy, cz = float(x), float(y), float(z)
        x0, x1, z0, z1 = self._clip_small(
            int(math.floor(cx - r)), int(math.ceil(cx + r)),
            int(math.floor(cz - r)), int(math.ceil(cz + r)))
        ylo = max(self.y_min_small, int(math.floor(cy - r)))
        yhi = min(self.y_max_small, int(math.ceil(cy + r)))
        changed = 0
        r2 = r * r + 1e-9
        for az in range(z0, z1 + 1):
            dz = az - cz
            for ay in range(ylo, yhi + 1):
                dy = ay - cy
                for ax in range(x0, x1 + 1):
                    dx = ax - cx
                    if dx * dx + dy * dy + dz * dz <= r2:
                        self._set_override(ax, ay, az, mat)
                        changed += 1
        return {"op": "volume_sphere", "mode": mode,
                "material": C.mat_name(mat), "voxels": changed}

    def carve_sphere(self, x, y, z, radius, material=None):
        return self.volume_sphere(x, y, z, radius, material, mode="carve")

    def add_sphere_volume(self, x, y, z, radius, material="Stone"):
        return self.volume_sphere(x, y, z, radius, material, mode="add")

    def carve_tunnel(self, x0, y0, z0, x1, y1, z1, radius=3.0,
                     material=None):
        """Carve/fill a capsule between two small-block points."""
        r = float(radius)
        if r <= 0:
            raise ValueError("tunnel radius must be positive")
        if material in (None, "", "Empty", "empty"):
            mat = C.MAT_EMPTY
        else:
            mat = _mat(material)
        x0, y0, z0 = float(x0), float(y0), float(z0)
        x1, y1, z1 = float(x1), float(y1), float(z1)
        bx0, bx1, bz0, bz1 = self._clip_small(
            int(math.floor(min(x0, x1) - r)), int(math.ceil(max(x0, x1) + r)),
            int(math.floor(min(z0, z1) - r)), int(math.ceil(max(z0, z1) + r)))
        by0 = max(self.y_min_small, int(math.floor(min(y0, y1) - r)))
        by1 = min(self.y_max_small, int(math.ceil(max(y0, y1) + r)))
        dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
        denom = dx * dx + dy * dy + dz * dz
        r2 = r * r + 1e-9
        changed = 0
        for az in range(bz0, bz1 + 1):
            for ay in range(by0, by1 + 1):
                for ax in range(bx0, bx1 + 1):
                    if denom <= 1e-9:
                        t = 0.0
                    else:
                        t = ((ax - x0) * dx + (ay - y0) * dy +
                             (az - z0) * dz) / denom
                        t = max(0.0, min(1.0, t))
                    qx, qy, qz = x0 + dx * t, y0 + dy * t, z0 + dz * t
                    ex, ey, ez = ax - qx, ay - qy, az - qz
                    if ex * ex + ey * ey + ez * ez <= r2:
                        self._set_override(ax, ay, az, mat)
                        changed += 1
        return {"op": "carve_tunnel", "radius": r,
                "material": C.mat_name(mat), "voxels": changed}

    def height_diff(self):
        """Return per-column height deltas (z_desc rows) and a summary."""
        rows = []
        changed = 0
        dmin = None
        dmax = None
        for iz in range(self.nz - 1, -1, -1):
            row = []
            for ix in range(self.nx):
                i = iz * self.nx + ix
                old = self.orig_height[i]
                new = _round_height(self.height[i])
                oy = 0 if old is None else int(round(old))
                ny = 0 if new is None else new
                d = ny - oy
                if d:
                    changed += 1
                    dmin = d if dmin is None else min(dmin, d)
                    dmax = d if dmax is None else max(dmax, d)
                row.append(d)
            rows.append({"z": self.small_z(iz), "delta": row})
        return {"row_order": "z_desc", "col_order": "x_asc",
                "changed_columns": changed,
                "delta_min": dmin, "delta_max": dmax,
                "rows": rows}

    def preserve(self, box):
        """Keep a small-coordinate box untouched during compile."""
        if len(box) != 6:
            raise ValueError("preserve box must be [x0,y0,z0,x1,y1,z1]")
        x0, y0, z0, x1, y1, z1 = [int(v) for v in box]
        lo = (min(x0, x1), min(y0, y1), min(z0, z1))
        hi = (max(x0, x1), max(y0, y1), max(z0, z1))
        self.preserve.append((lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]))
        return {"op": "preserve", "box": [*lo, *hi]}

    def _slope_map(self):
        slopes = [0.0] * (self.nx * self.nz)
        for iz in range(self.nz):
            for ix in range(self.nx):
                i = iz * self.nx + ix
                h = self.height[i]
                if h is None:
                    continue
                best = 0.0
                for dix, diz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx_, nz_ = ix + dix, iz + diz
                    if 0 <= nx_ < self.nx and 0 <= nz_ < self.nz:
                        hn = self.height[nz_ * self.nx + nx_]
                        if hn is not None:
                            best = max(best, abs(float(h) - float(hn)))
                slopes[i] = best
        return slopes

    # -- structured op dispatcher -------------------------------------
    def apply_op(self, spec):
        if not isinstance(spec, dict):
            raise ValueError("terrain op must be an object: %r" % (spec,))
        op = str(spec.get("op", "")).lower()
        if op == "set_height":
            return self.set_height(spec.get("height", spec.get("y")),
                                   spec.get("mask"))
        if op in ("add_height", "raise_height", "add"):
            return self.add_height(spec.get("dy", spec.get("delta", 0)),
                                   spec.get("mask"), float(spec.get("falloff", 0.0)))
        if op == "flatten":
            return self.flatten(spec.get("height", spec.get("y")),
                                spec.get("mask"))
        if op == "smooth":
            return self.smooth(spec.get("radius", 4),
                               spec.get("strength", 0.5),
                               spec.get("iterations", 1), spec.get("mask"))
        if op == "erode":
            return self.erode(spec.get("iterations", 10),
                              spec.get("rate", 0.3),
                              spec.get("thermal", True),
                              spec.get("talus", 0.5), spec.get("mask"))
        if op == "terrace":
            return self.terrace(spec.get("step", 4),
                                spec.get("stiffness", 0.8), spec.get("mask"))
        if op == "noise":
            return self.noise(spec.get("amp", 1.0), spec.get("scale", 32.0),
                              spec.get("octaves", 4), spec.get("seed", 0),
                              spec.get("mask"))
        if op in ("ramp", "cliff"):
            return self.ramp(spec["x0"], spec["z0"], spec["h0"],
                             spec["x1"], spec["z1"], spec["h1"],
                             spec.get("width", 0), spec.get("mask"))
        if op == "carve_river":
            return self.carve_river(spec.get("points", []),
                                    spec.get("depth", 2.0),
                                    spec.get("width", 3.0), spec.get("mask"))
        if op == "carve_basin":
            return self.carve_basin(spec["x"], spec["z"], spec["rx"],
                                    spec.get("rz", spec.get("rx")),
                                    spec.get("depth", 3.0),
                                    spec.get("falloff", 0.6), spec.get("mask"))
        if op == "carve_sphere":
            return self.carve_sphere(spec["x"], spec["y"], spec["z"],
                                     spec["radius"], spec.get("material"))
        if op in ("add_sphere_volume", "fill_sphere"):
            return self.add_sphere_volume(spec["x"], spec["y"], spec["z"],
                                          spec["radius"],
                                          spec.get("material", "Stone"))
        if op == "volume_sphere":
            return self.volume_sphere(spec["x"], spec["y"], spec["z"],
                                      spec["radius"], spec.get("material"),
                                      spec.get("mode", "carve"))
        if op == "carve_tunnel":
            return self.carve_tunnel(spec["x0"], spec["y0"], spec["z0"],
                                     spec["x1"], spec["y1"], spec["z1"],
                                     spec.get("radius", 3.0),
                                     spec.get("material"))
        if op == "paint":
            return self.paint(spec.get("material"), spec.get("depth", 1),
                              spec.get("where"), spec.get("mask"))
        if op == "strata":
            return self.strata(spec.get("layers", []))
        if op == "preserve":
            return self.preserve(spec.get("box"))
        raise ValueError("unknown terrain op: %r" % op)

    def apply_ops(self, ops):
        results = []
        for spec in ops or ():
            results.append(self.apply_op(spec))
        return results


def _dist_segment(px, pz, x0, z0, x1, z1):
    dx, dz = x1 - x0, z1 - z0
    denom = dx * dx + dz * dz
    if denom <= 1e-9:
        return math.hypot(px - x0, pz - z0)
    t = ((px - x0) * dx + (pz - z0) * dz) / denom
    t = max(0.0, min(1.0, t))
    qx, qz = x0 + dx * t, z0 + dz * t
    return math.hypot(px - qx, pz - qz)


def _parse_where(text):
    if text is None:
        return None
    if callable(text):
        return text
    s = str(text).strip().lower().replace(" ", "")
    m = re.match(r"^slope(<=|>=|<|>|==)(-?[0-9.]+)$", s)
    if not m:
        raise ValueError("where must look like 'slope < 2' or 'slope >= 3'")
    op, val = m.group(1), float(m.group(2))
    if op == "<":
        return lambda v: v < val
    if op == "<=":
        return lambda v: v <= val
    if op == ">":
        return lambda v: v > val
    if op == ">=":
        return lambda v: v >= val
    return lambda v: v == val


# ------------------------------------------------------------- compiling
def _cell_view_state(scene, cell):
    x, y, z = cell
    cx, cy, cz = chunk_of_large(x, y, z)
    view = scene.chunk_view(cx, cy, cz)
    lx, ly, lz = x & (C.CHUNK - 1), y & (C.CHUNK - 1), z & (C.CHUNK - 1)
    ci = (lz * C.CHUNK + ly) * C.CHUNK + lx
    mat = view.cells[ci]
    if mat == C.MAT_SUBDIV:
        sub = view.subs.get(ci)
        return "sub", bytes(sub) if sub is not None else bytes(C.SUB_CELLS), view
    return "uniform", mat, view


def _encode_subgrid_from_zero(cell, sub):
    # cell: large coords, sub: bytes(512), target cell is known empty.
    bx, by, bz = cell[0] * _AB, cell[1] * _AB, cell[2] * _AB
    records = []
    small_count = 0
    medium_count = 0
    for gy in (0, 4):
        for gz in (0, 4):
            for gx in (0, 4):
                first = sub[((gz * 8) + gy) * 8 + gx]
                uniform = True
                for dz in range(4):
                    base = ((gz + dz) * 8 + gy) * 8 + gx
                    for dy in range(4):
                        row = base + dy * 8
                        for dx in range(4):
                            if sub[row + dx] != first:
                                uniform = False
                                break
                        if not uniform:
                            break
                    if not uniform:
                        break
                if uniform:
                    if first != C.MAT_EMPTY:
                        records.append(codec.encode_record(
                            C.REC_MEDIUM, x=bx + gx, y=by + gy,
                            z=bz + gz, mat=first))
                        medium_count += 1
                    continue
                for dz in range(4):
                    for dy in range(4):
                        for dx in range(4):
                            m = sub[((gz + dz) * 8 + gy + dy) * 8 + gx + dx]
                            if m != C.MAT_EMPTY:
                                records.append(codec.encode_record(
                                    C.REC_SMALL, x=bx + gx + dx,
                                    y=by + gy + dy, z=bz + gz + dz, mat=m))
                                small_count += 1
    return records, medium_count, small_count


def _encode_subgrid_patch(cell, old_sub, new_sub):
    bx, by, bz = cell[0] * _AB, cell[1] * _AB, cell[2] * _AB
    records = []
    small_count = 0
    medium_count = 0
    for gy in (0, 4):
        for gz in (0, 4):
            for gx in (0, 4):
                first = new_sub[((gz * 8) + gy) * 8 + gx]
                uniform = True
                for dz in range(4):
                    base = ((gz + dz) * 8 + gy) * 8 + gx
                    for dy in range(4):
                        row = base + dy * 8
                        for dx in range(4):
                            if new_sub[row + dx] != first:
                                uniform = False
                                break
                        if not uniform:
                            break
                    if not uniform:
                        break
                if uniform:
                    differs = False
                    for dz in range(4):
                        base = ((gz + dz) * 8 + gy) * 8 + gx
                        for dy in range(4):
                            row = base + dy * 8
                            for dx in range(4):
                                if old_sub[row + dx] != first:
                                    differs = True
                                    break
                            if differs:
                                break
                        if differs:
                            break
                    if differs:
                        records.append(codec.encode_record(
                            C.REC_MEDIUM, x=bx + gx, y=by + gy,
                            z=bz + gz, mat=first))
                        medium_count += 1
                    continue
                for dz in range(4):
                    for dy in range(4):
                        for dx in range(4):
                            idx = ((gz + dz) * 8 + gy + dy) * 8 + gx + dx
                            m = new_sub[idx]
                            if old_sub[idx] != m:
                                records.append(codec.encode_record(
                                    C.REC_SMALL, x=bx + gx + dx,
                                    y=by + gy + dy, z=bz + gz + dz, mat=m))
                                small_count += 1
    return records, medium_count, small_count


def encode_cell_transition(cell, old_kind, old_data, target_kind, target_data,
                           use_subdiv_record=True):
    """Return (records, counts_dict) turning one large cell into the target.

    old_kind/target_kind are 'uniform' (data is a material id) or 'sub'
    (data is bytes of length 512).  When Native REC_SUBDIV_CELL support is on,
    the compiler picks the cheapest byte encoding among the legacy patches
    and one whole-cell subdivision record.
    """
    counts = {"large": 0, "medium": 0, "small": 0, "subdiv": 0}
    records = []
    if target_kind == "uniform":
        if old_kind == "uniform" and old_data == target_data:
            return records, counts
        records.append(codec.encode_record(C.REC_LARGE, x=cell[0], y=cell[1],
                                           z=cell[2], mat=target_data))
        counts["large"] += 1
        return records, counts

    # target is a subdivided cell
    candidates = []
    # legacy encoding
    if old_kind == "uniform":
        legacy = []
        lc = {"large": 0, "medium": 0, "small": 0, "subdiv": 0}
        if old_data != C.MAT_EMPTY:
            legacy.append(codec.encode_record(C.REC_LARGE, x=cell[0],
                                              y=cell[1], z=cell[2],
                                              mat=C.MAT_EMPTY))
            lc["large"] += 1
        recs, med, small = _encode_subgrid_from_zero(cell, target_data)
        legacy.extend(recs)
        lc["medium"] += med
        lc["small"] += small
        candidates.append((sum(len(r) for r in legacy), legacy, lc))
    else:
        patch_recs, pmed, psmall = _encode_subgrid_patch(cell, old_data, target_data)
        pc = {"large": 0, "medium": pmed, "small": psmall, "subdiv": 0}
        candidates.append((sum(len(r) for r in patch_recs), patch_recs, pc))
        rebuild = [codec.encode_record(C.REC_LARGE, x=cell[0], y=cell[1],
                                       z=cell[2], mat=C.MAT_EMPTY)]
        rrecs, rmed, rsmall = _encode_subgrid_from_zero(cell, target_data)
        rebuild.extend(rrecs)
        rc = {"large": 1, "medium": rmed, "small": rsmall, "subdiv": 0}
        candidates.append((sum(len(r) for r in rebuild), rebuild, rc))
    if use_subdiv_record:
        native = [codec.encode_record(C.REC_SUBDIV_CELL, x=cell[0], y=cell[1],
                                      z=cell[2], sub=target_data)]
        nc = {"large": 0, "medium": 0, "small": 0, "subdiv": 1}
        candidates.append((len(native[0]), native, nc))
    candidates.sort(key=lambda item: item[0])
    _bytes, best, bc = candidates[0]
    for k in counts:
        counts[k] += bc[k]
    return best, counts


def _in_preserve(tile, cell):
    x0, y0, z0 = cell[0] * _AB, cell[1] * _AB, cell[2] * _AB
    x1, y1, z1 = x0 + _AB - 1, y0 + _AB - 1, z0 + _AB - 1
    for px0, py0, pz0, px1, py1, pz1 in tile.preserve:
        if not (x1 < px0 or x0 > px1 or y1 < py0 or y0 > py1
                or z1 < pz0 or z0 > pz1):
            return True
    return False


def _layer_material(tile, depth):
    if not tile.layers:
        return None
    remaining = depth
    for mat, thick in tile.layers:
        if thick is None:
            return mat
        if remaining < thick:
            return mat
        remaining -= thick
    return tile.layers[-1][0]


def compile_tile(scene, tile, optimize=True, use_subdiv_record=True):
    """Compile a TerrainTile to journal records and a report."""
    counts = {"large": 0, "medium": 0, "small": 0, "subdiv": 0}
    records = []
    changed_cells = set()
    preserved_cells = 0
    unsaved_cells = 0
    touched_columns = 0
    heights = [_round_height(h) for h in tile.height]
    orig = [None if h is None else int(round(h)) for h in tile.orig_height]

    # Which large cells can have changed? Walk changed columns and collect
    # every cell between the old and new surface (plus the fill floor for
    # newly created columns).
    cells = set()
    for iz in range(tile.nz):
        for ix in range(tile.nx):
            i = iz * tile.nx + ix
            nh = heights[i]
            oh = orig[i]
            if nh == oh:
                continue
            touched_columns += 1
            ax = tile.small_x(ix)
            az = tile.small_z(iz)
            lx, lz = floor_div(ax, _AB), floor_div(az, _AB)
            if oh is None:
                lo = tile.base_y if nh is not None else None
                hi = nh
            elif nh is None:
                lo = oh
                hi = oh
            else:
                lo = min(oh, nh)
                hi = max(oh, nh)
            if lo is None or hi is None:
                continue
            ly0 = floor_div(int(lo), _AB)
            ly1 = floor_div(int(hi), _AB)
            for ly in range(ly0, ly1 + 1):
                cells.add((lx, ly, lz))
    # Paint/strata changes can also affect cells on unchanged columns.
    for iz in range(tile.nz):
        for ix in range(tile.nx):
            i = iz * tile.nx + ix
            if heights[i] is None:
                continue
            if not (tile.paint_mat[i] or tile.layers):
                continue
            ax = tile.small_x(ix)
            az = tile.small_z(iz)
            lx, lz = floor_div(ax, _AB), floor_div(az, _AB)
            max_depth = max(tile.paint_depth[i] if tile.paint_mat[i] else 0,
                            max((t[1] for t in tile.layers if t[1] is not None),
                                default=1))
            top_cell = floor_div(heights[i], _AB)
            bottom_cell = floor_div(heights[i] - max(0, max_depth - 1), _AB)
            for ly in range(min(top_cell, bottom_cell), max(top_cell, bottom_cell) + 1):
                cells.add((lx, ly, lz))

    for cell in tile.override_by_cell:
        if cell[0] >= tile.x0 and cell[0] <= tile.x1 and \
                cell[2] >= tile.z0 and cell[2] <= tile.z1:
            cells.add(cell)

    old_cache = {}
    for cell in sorted(cells):
        if _in_preserve(tile, cell):
            preserved_cells += 1
            continue
        old_kind, old_data, view = _cell_view_state(scene, cell)
        old_cache[cell] = (old_kind, old_data)
        if not view.saved and cell not in view.journal_cells:
            unsaved_cells += 1
        # Build target subgrid for this cell.
        sub = bytearray(C.SUB_CELLS)
        bx, by, bz = cell[0] * _AB, cell[1] * _AB, cell[2] * _AB
        for oz in range(_AB):
            iz = (bz + oz) - tile.z0 * _AB
            for ox in range(_AB):
                ix = (bx + ox) - tile.x0 * _AB
                idx = iz * tile.nx + ix
                nh = heights[idx]
                oh = orig[idx]
                if nh is None:
                    continue
                ax = bx + ox
                az = bz + oz
                old_top_mat = tile.top_mat[idx]
                pm = tile.paint_mat[idx]
                pd = tile.paint_depth[idx]
                for oy in range(_AB):
                    y = by + oy
                    if y > nh:
                        continue
                    depth = nh - y
                    old_mat = C.MAT_EMPTY
                    if old_kind == "uniform":
                        old_mat = old_data if old_data != C.MAT_SUBDIV else C.MAT_EMPTY
                    else:
                        old_mat = old_data[((oz * _AB + oy) * _AB + ox)]
                    m = None
                    if pm and depth < pd:
                        m = pm
                    else:
                        lm = _layer_material(tile, depth)
                        if lm is not None:
                            m = lm
                    if m is None:
                        if oh is not None and y <= oh and old_mat != C.MAT_EMPTY:
                            m = old_mat
                        elif old_top_mat != C.MAT_EMPTY:
                            m = old_top_mat
                        else:
                            m = tile.default_mat
                    sub[((oz * _AB + oy) * _AB + ox)] = m
        for oidx, omat in tile.override_by_cell.get(cell, {}).items():
            sub[oidx] = omat
        # Detect uniform target.
        first = sub[0]
        uniform = all(b == first for b in sub)
        if uniform:
            target_kind, target_data = "uniform", first
        else:
            target_kind, target_data = "sub", bytes(sub)
        if optimize:
            if old_kind == target_kind and old_data == target_data:
                continue
        recs, cc = encode_cell_transition(cell, old_kind, old_data,
                                          target_kind, target_data,
                                          use_subdiv_record=use_subdiv_record)
        if recs:
            records.extend(recs)
            changed_cells.add(cell)
            for k in counts:
                counts[k] += cc[k]

    report = {
        "large_records": counts["large"],
        "medium_records": counts["medium"],
        "small_records": counts["small"],
        "subdiv_records": counts["subdiv"],
        "records": len(records),
        "record_bytes": sum(len(r) for r in records),
        "changed_cells": len(changed_cells),
        "touched_columns": touched_columns,
        "preserved_cells": preserved_cells,
        "skipped_noop": 0,
        "warnings": [],
        "columns": tile.stats(),
    }
    if unsaved_cells:
        report["warnings"].append(
            "%d edited cell(s) start in unsaved chunks (procedural terrain)"
            % unsaved_cells)
    if preserved_cells:
        report["warnings"].append(
            "%d cell(s) skipped inside preserved boxes" % preserved_cells)
    return records, report


def terrain_check(scene, x0, z0, x1, z1, y_min=None, y_max=None):
    """Read-only terrain summary: slope histogram and support sanity."""
    tile = TerrainTile(scene, x0, z0, x1, z1, y_min=y_min, y_max=y_max)
    heights = tile.height
    bins = {"flat_or_1": 0, "2_3": 0, "4_7": 0, "8_or_more": 0,
            "no_surface": 0}
    steep_edges = 0
    holes = 0
    for iz in range(tile.nz):
        for ix in range(tile.nx):
            i = iz * tile.nx + ix
            h = heights[i]
            if h is None:
                bins["no_surface"] += 1
                continue
            slope = 0.0
            for dix, diz in ((1, 0), (0, 1)):
                nx_, nz_ = ix + dix, iz + diz
                if nx_ < tile.nx and nz_ < tile.nz:
                    hn = heights[nz_ * tile.nx + nx_]
                    if hn is not None:
                        slope = max(slope, abs(float(h) - float(hn)))
            if slope <= 1:
                bins["flat_or_1"] += 1
            elif slope <= 3:
                bins["2_3"] += 1
            elif slope <= 7:
                bins["4_7"] += 1
            else:
                bins["8_or_more"] += 1
                steep_edges += 1
    # isolated pit/hole: a column with no surface surrounded by four filled ones
    for iz in range(1, tile.nz - 1):
        for ix in range(1, tile.nx - 1):
            i = iz * tile.nx + ix
            if heights[i] is not None:
                continue
            if all(heights[j] is not None for j in (
                    i - 1, i + 1, i - tile.nx, i + tile.nx)):
                holes += 1
    stats = tile.stats()
    return {
        "bounds_large": [x0, z0, x1, z1],
        "slope_histogram_small": bins,
        "steep_edges": steep_edges,
        "isolated_holes": holes,
        "surface": stats,
        "ok": holes == 0 and bins["no_surface"] == 0,
    }


def apply_tile(scene, tile, dry_run=False, use_subdiv_record=True):
    """Compile and append a tile's changes in one journal transaction."""
    records, report = compile_tile(scene, tile,
                                   use_subdiv_record=use_subdiv_record)
    result = {"scene": scene.name, "dry_run": bool(dry_run),
              "stats": report}
    if dry_run:
        result["could_append"] = len(records)
        result["appended"] = 0
        result["bytes"] = report["record_bytes"]
        return result, records
    result.update(scene.append_records(records))
    result["journal_bytes"] = scene._journal_size or 0
    return result, records

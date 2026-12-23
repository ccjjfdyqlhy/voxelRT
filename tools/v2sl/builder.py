# Scene-as-Code: a compact builder SDK for LLM agents.
#
# Instead of emitting a coordinate for every voxel, an agent writes a short
# Python program that drives this fixed SDK.  The engine (this module)
# rasterises the primitives, coalesces writes, drops no-op edits, validates
# the result and appends one journal transaction.  Thousands of voxels can be
# authored from a few dozen lines of code.

import ast
import inspect
import math
import signal
import threading
import time
import traceback

from . import codec
from . import constants as C
from . import terrain as terrain_mod
from .scene import floor_div, chunk_of_large


class BuildError(Exception):
    """A build script failed before anything was written."""


class SandboxError(BuildError):
    """The script used something outside the safe builder environment."""


# ---------------------------------------------------------------- materials
def _mat_id(material):
    if isinstance(material, bool):
        raise BuildError("material must be a name or id, not bool")
    if isinstance(material, int):
        mid = material
    else:
        mid = C.mat_id(str(material))
    if mid is None:
        raise BuildError("unknown material: %r" % (material,))
    if mid == C.MAT_SUBDIV:
        raise BuildError("Subdiv is an internal marker; use ordinary materials")
    if not (0 <= mid <= 255):
        raise BuildError("material id out of range: %r" % (material,))
    return mid


def _as_ignore(ignore):
    if ignore is None:
        return set()
    if isinstance(ignore, (str, int)):
        ignore = (ignore,)
    return {_mat_id(v) for v in ignore}


# ---------------------------------------------------------------- Builder
class Builder:
    """A transactional voxel-world editor exposed to build scripts.

    Coordinates are absolute large-block coordinates unless ``scale="small"``
    is passed (then coordinates are 1/8-block sub-voxel coordinates).  Every
    method only records the intended final state; nothing touches the save
    until :func:`run_script` commits the plan in one journal append.
    """

    def __init__(self, scene, max_edits=200000, use_subdiv_record=True):
        self._scene = scene
        self._use_subdiv_record = bool(use_subdiv_record)
        self._max_edits = int(max_edits)
        self._spent = 0
        self._large = {}          # (x, y, z) -> material id
        self._small = {}          # large cell -> {(ox, oy, oz): material id}
        self._auto_cleared = set()
        self._sphere_ops = []     # (remove, x, y, z, radius, mat)
        self._water_ops = []      # (x, y, z, add)
        self._tiles = []          # TerrainTile objects

    # -- limits --------------------------------------------------------
    def _spend(self, n=1):
        self._spent += int(n)
        if self._spent > self._max_edits:
            raise BuildError(
                "build exceeds max_voxels=%d (raise max_voxels if needed)"
                % self._max_edits)

    # -- write primitives ---------------------------------------------
    def _put_large(self, x, y, z, mat):
        cell = (int(x), int(y), int(z))
        self._large[cell] = mat
        # A full block write replaces the whole cell and drops pending
        # sub-voxel detail, matching the game's REC_LARGE semantics.
        self._small.pop(cell, None)

    def _put_small(self, sx, sy, sz, mat):
        sx, sy, sz = int(sx), int(sy), int(sz)
        cell = (floor_div(sx, C.SUB_SCALE), floor_div(sy, C.SUB_SCALE),
                floor_div(sz, C.SUB_SCALE))
        if cell in self._large:
            if self._large[cell] != C.MAT_EMPTY:
                raise BuildError(
                    "small voxel at (%d,%d,%d) conflicts with a pending large "
                    "block at %s; clear the cell first (or use scale='large')"
                    % (sx, sy, sz, cell))
        else:
            current = self._scene.voxel_large(*cell)["material"]
            if current not in (C.MAT_EMPTY, C.MAT_SUBDIV):
                # The game ignores small placements inside a solid block.
                # Clearing the large cell first is the only legal way to
                # introduce sub-voxel detail there.
                self._large[cell] = C.MAT_EMPTY
                self._auto_cleared.add(cell)
        off = (sx % C.SUB_SCALE, sy % C.SUB_SCALE, sz % C.SUB_SCALE)
        self._small.setdefault(cell, {})[off] = mat

    def set(self, x, y, z, material, scale="large"):
        """Write one voxel (scale: 'large' or 'small')."""
        mat = _mat_id(material)
        if scale == "small":
            self._spend(1)
            self._put_small(x, y, z, mat)
        elif scale == "medium":
            # 4x4x4 small slots = a half-block cube aligned to 4 small units.
            self._spend(512)
            self._put_medium(int(x), int(y), int(z), mat)
        elif scale == "large":
            self._spend(1)
            self._put_large(x, y, z, mat)
        else:
            raise BuildError("unknown scale: %r" % (scale,))

    def _put_medium(self, sx, sy, sz, mat):
        # Align like the game's medium placement and expand to small writes.
        ax, ay, az = sx - (sx % 4), sy - (sy % 4), sz - (sz % 4)
        cell = (floor_div(ax, C.SUB_SCALE), floor_div(ay, C.SUB_SCALE),
                floor_div(az, C.SUB_SCALE))
        if cell in self._large and self._large[cell] != C.MAT_EMPTY:
            raise BuildError("medium placement conflicts with pending large cell %s"
                             % (cell,))
        for dz in range(4):
            for dy in range(4):
                for dx in range(4):
                    self._put_small(ax + dx, ay + dy, az + dz, mat)

    def fill(self, x, y, z, sx, sy, sz, material, scale="large"):
        """Fill an origin+size box (sx/sy/sz positive cell counts)."""
        sx, sy, sz = int(sx), int(sy), int(sz)
        if sx < 1 or sy < 1 or sz < 1:
            raise BuildError("fill size must be positive")
        return self.box(x, y, z, x + sx - 1, y + sy - 1, z + sz - 1,
                        material, scale=scale)

    def box(self, x0, y0, z0, x1, y1, z1, material, scale="large"):
        """Fill an inclusive axis-aligned box."""
        mat = _mat_id(material)
        x0, y0, z0, x1, y1, z1 = (int(round(v)) for v in
                                  (x0, y0, z0, x1, y1, z1))
        lo_x, hi_x = min(x0, x1), max(x0, x1)
        lo_y, hi_y = min(y0, y1), max(y0, y1)
        lo_z, hi_z = min(z0, z1), max(z0, z1)
        self._spend((hi_x - lo_x + 1) * (hi_y - lo_y + 1) * (hi_z - lo_z + 1))
        put = self._put_small if scale == "small" else self._put_large
        if scale not in ("large", "small"):
            raise BuildError("unknown scale: %r" % (scale,))
        for z in range(lo_z, hi_z + 1):
            for y in range(lo_y, hi_y + 1):
                for x in range(lo_x, hi_x + 1):
                    put(x, y, z, mat)

    def frame(self, x0, y0, z0, x1, y1, z1, material, thickness=1,
              scale="large"):
        """Hollow box shell (inclusive bounds)."""
        mat = _mat_id(material)
        x0, y0, z0, x1, y1, z1 = (int(round(v)) for v in
                                  (x0, y0, z0, x1, y1, z1))
        lo_x, hi_x = min(x0, x1), max(x0, x1)
        lo_y, hi_y = min(y0, y1), max(y0, y1)
        lo_z, hi_z = min(z0, z1), max(z0, z1)
        t = max(1, int(thickness))
        volume = (hi_x - lo_x + 1) * (hi_y - lo_y + 1) * (hi_z - lo_z + 1)
        self._spend(volume)
        put = self._put_small if scale == "small" else self._put_large
        if scale not in ("large", "small"):
            raise BuildError("unknown scale: %r" % (scale,))
        for z in range(lo_z, hi_z + 1):
            for y in range(lo_y, hi_y + 1):
                for x in range(lo_x, hi_x + 1):
                    if (x < lo_x + t or x > hi_x - t or
                            y < lo_y + t or y > hi_y - t or
                            z < lo_z + t or z > hi_z - t):
                        put(x, y, z, mat)

    def sphere(self, cx, cy, cz, radius, material, scale="large",
               hollow=False, thickness=1):
        """Fill a ball (or a hollow shell when hollow=True)."""
        mat = _mat_id(material)
        r = float(radius)
        if r <= 0:
            raise BuildError("sphere radius must be positive")
        cx, cy, cz = float(cx), float(cy), float(cz)
        x0, x1 = int(math.floor(cx - r)), int(math.ceil(cx + r))
        y0, y1 = int(math.floor(cy - r)), int(math.ceil(cy + r))
        z0, z1 = int(math.floor(cz - r)), int(math.ceil(cz + r))
        self._spend((x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1))
        r2 = r * r
        inner = max(0.0, r - float(thickness))
        inner2 = inner * inner
        put = self._put_small if scale == "small" else self._put_large
        if scale not in ("large", "small"):
            raise BuildError("unknown scale: %r" % (scale,))
        for z in range(z0, z1 + 1):
            dz = z - cz
            for y in range(y0, y1 + 1):
                dy = y - cy
                for x in range(x0, x1 + 1):
                    dx = x - cx
                    d2 = dx * dx + dy * dy + dz * dz
                    if d2 <= r2 + 1e-9 and not (hollow and d2 <= inner2):
                        put(x, y, z, mat)

    def cylinder(self, cx, cy, cz, radius, height, material, axis="y",
                 scale="large"):
        """Fill a cylinder centered at (cx,cy,cz); height is layer count."""
        mat = _mat_id(material)
        r = float(radius)
        if r <= 0:
            raise BuildError("cylinder radius must be positive")
        h = int(round(float(height)))
        if h < 1:
            raise BuildError("cylinder height must be at least 1")
        axis = str(axis).lower()
        if axis not in ("x", "y", "z"):
            raise BuildError("cylinder axis must be x, y or z")
        cx, cy, cz = float(cx), float(cy), float(cz)
        c = {"x": cx, "y": cy, "z": cz}[axis]
        a0 = int(math.floor(c - (h - 1) / 2.0))
        a1 = a0 + h - 1
        p0 = int(math.floor(cx - r)), int(math.ceil(cx + r))
        q0 = int(math.floor(cy - r)), int(math.ceil(cy + r))
        s0 = int(math.floor(cz - r)), int(math.ceil(cz + r))
        if axis == "x":
            bounds = ((a0, a1), q0, s0)
        elif axis == "y":
            bounds = (p0, (a0, a1), s0)
        else:
            bounds = (p0, q0, (a0, a1))
        (x0, x1), (y0, y1), (z0, z1) = bounds
        self._spend((x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1))
        r2 = r * r
        put = self._put_small if scale == "small" else self._put_large
        if scale not in ("large", "small"):
            raise BuildError("unknown scale: %r" % (scale,))
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                for z in range(z0, z1 + 1):
                    if axis == "x":
                        d0, d1 = y - cy, z - cz
                    elif axis == "y":
                        d0, d1 = x - cx, z - cz
                    else:
                        d0, d1 = x - cx, y - cy
                    if d0 * d0 + d1 * d1 <= r2 + 1e-9:
                        put(x, y, z, mat)

    def line(self, x0, y0, z0, x1, y1, z1, material, scale="large"):
        """Voxel line between two endpoints (inclusive)."""
        mat = _mat_id(material)
        a = [int(round(v)) for v in (x0, y0, z0)]
        b = [int(round(v)) for v in (x1, y1, z1)]
        steps = max(abs(b[i] - a[i]) for i in range(3))
        self._spend(steps + 1)
        put = self._put_small if scale == "small" else self._put_large
        if scale not in ("large", "small"):
            raise BuildError("unknown scale: %r" % (scale,))
        if steps == 0:
            put(a[0], a[1], a[2], mat)
            return
        for i in range(steps + 1):
            t = i / float(steps)
            p = [int(round(a[j] + (b[j] - a[j]) * t)) for j in range(3)]
            put(p[0], p[1], p[2], mat)

    def terrain(self, x0, z0, x1, z1, y_min=None, y_max=None,
                base_y=None, ignore=(), max_cells=65536):
        """Open a small-block terrain tile on large-block XZ bounds."""
        tile = terrain_mod.TerrainTile(
            self._scene, x0, z0, x1, z1, y_min=y_min, y_max=y_max,
            base_y=base_y, ignore=ignore, max_cells=max_cells)
        self._tiles.append(tile)
        return tile

    def sphere_object(self, x, y, z, radius, material, remove=False):
        """Add/remove a smooth analytic sphere (REC_SPH_ADD/DEL)."""
        mat = _mat_id(material)
        r = float(radius)
        if r <= 0:
            raise BuildError("sphere radius must be positive")
        self._spend(1)
        self._sphere_ops.append((bool(remove), float(x), float(y), float(z),
                                r, mat))

    def water_source(self, x, y, z, remove=False):
        """Add or remove a water source feeding the fluid simulation."""
        self._spend(1)
        self._water_ops.append((int(x), int(y), int(z), not bool(remove)))

    # -- read-only queries (see pending edits too) --------------------
    def get_id(self, x, y, z, scale="large"):
        """Material id at a coordinate, including pending writes."""
        if scale == "small":
            sx, sy, sz = int(x), int(y), int(z)
            cell = (floor_div(sx, C.SUB_SCALE), floor_div(sy, C.SUB_SCALE),
                    floor_div(sz, C.SUB_SCALE))
            off = (sx % C.SUB_SCALE, sy % C.SUB_SCALE, sz % C.SUB_SCALE)
            if cell in self._small and off in self._small[cell]:
                return self._small[cell][off]
            return self._scene.voxel_small(sx, sy, sz)["material"]
        cell = (int(x), int(y), int(z))
        if cell in self._small and any(self._small[cell].values()):
            return C.MAT_SUBDIV
        if cell in self._large:
            return self._large[cell]
        return self._scene.voxel_large(*cell)["material"]

    def get(self, x, y, z, scale="large"):
        """Material name at a coordinate ('Empty', 'Quartz', ...)."""
        return C.mat_name(self.get_id(x, y, z, scale=scale))

    def is_solid(self, x, y, z, scale="large"):
        mid = self.get_id(x, y, z, scale=scale)
        return mid not in (C.MAT_EMPTY, C.MAT_WATER)

    def top(self, x, z, y_max=128, y_min=-32, ignore=()):
        """Highest non-empty y at (x,z), scanning y_max down to y_min."""
        ignored = _as_ignore(ignore)
        x, z = int(x), int(z)
        for y in range(int(y_max), int(y_min) - 1, -1):
            mid = self.get_id(x, y, z)
            if mid != C.MAT_EMPTY and mid not in ignored:
                return y
        return int(y_min) - 1

    surface = top

    # -- deterministic noise ------------------------------------------
    def hash(self, x, z=0, seed=0):
        """Deterministic 0..1 hash of two coordinates."""
        s = math.sin(x * 127.1 + z * 311.7 + seed * 74.7 + 0.123) * 43758.5453123
        return s - math.floor(s)

    def noise2d(self, x, z, scale=1.0, seed=0):
        """Smooth deterministic value noise in 0..1."""
        scale = float(scale) or 1.0
        fx, fz = float(x) / scale, float(z) / scale
        ix, iz = math.floor(fx), math.floor(fz)
        tx, tz = fx - ix, fz - iz
        ux = tx * tx * (3.0 - 2.0 * tx)
        uz = tz * tz * (3.0 - 2.0 * tz)
        a = self.hash(ix, iz, seed)
        b = self.hash(ix + 1, iz, seed)
        c = self.hash(ix, iz + 1, seed)
        d = self.hash(ix + 1, iz + 1, seed)
        return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz

    def fbm(self, x, z, scale=1.0, octaves=4, seed=0):
        """Fractal Brownian motion built from noise2d, roughly 0..1."""
        total = 0.0
        amp = 1.0
        norm = 0.0
        freq = 1.0
        for i in range(max(1, int(octaves))):
            total += amp * self.noise2d(x, z, scale=float(scale) / freq,
                                        seed=seed + i * 17)
            norm += amp
            amp *= 0.5
            freq *= 2.0
        return total / norm if norm else 0.0

    # -- planning / stats ---------------------------------------------
    def plan(self, optimize=True):
        """Turn the recorded overlays into journal records + a report."""
        if self._tiles:
            if self._large or self._small:
                raise BuildError(
                    "cannot mix b.terrain() with direct voxel writes in one "
                    "script; run them as separate scripts")
            records = []
            counts = {"large": 0, "medium": 0, "small": 0, "subdiv": 0}
            changed_cells = 0
            total_bytes = 0
            warnings = []
            bounds = None
            columns = []
            for tile in self._tiles:
                recs, rep = terrain_mod.compile_tile(
                    self._scene, tile, optimize=optimize,
                    use_subdiv_record=self._use_subdiv_record)
                records.extend(recs)
                for k in counts:
                    counts[k] += rep["%s_records" % k]
                changed_cells += rep["changed_cells"]
                total_bytes += rep["record_bytes"]
                warnings.extend(rep["warnings"])
                columns.append(rep["columns"])
                if rep["changed_cells"]:
                    b = [tile.x0 * C.SUB_SCALE, tile.y_min_small,
                         tile.z0 * C.SUB_SCALE,
                         (tile.x1 + 1) * C.SUB_SCALE - 1,
                         tile.y_max_small,
                         (tile.z1 + 1) * C.SUB_SCALE - 1]
                    if bounds is None:
                        bounds = [[b[0], b[1], b[2]], [b[3], b[4], b[5]]]
                    else:
                        for i in range(3):
                            bounds[0][i] = min(bounds[0][i], b[i])
                            bounds[1][i] = max(bounds[1][i], b[i + 3])
            report = {
                "large_records": counts["large"],
                "medium_records": counts["medium"],
                "small_records": counts["small"],
                "subdiv_records": counts["subdiv"],
                "sphere_records": 0,
                "water_records": 0,
                "records": len(records),
                "record_bytes": total_bytes,
                "changed_cells": changed_cells,
                "skipped_noop": 0,
                "material_counts": {},
                "bounds": ({"min": bounds[0], "max": bounds[1]}
                           if bounds else None),
                "warnings": warnings,
                "terrain": columns,
            }
            return records, report

        records = []
        counts = {}
        large_edits = 0
        small_edits = 0
        medium_edits = 0
        subdiv_edits = 0
        skipped_noop = 0
        skipped_small_noop = 0
        bounds = None
        changed_cells = set()
        warnings = []
        unsaved_cells = 0

        def note_bounds(p):
            nonlocal bounds
            if bounds is None:
                bounds = [list(p), list(p)]
            else:
                for i in range(3):
                    bounds[0][i] = min(bounds[0][i], p[i])
                    bounds[1][i] = max(bounds[1][i], p[i])

        old_large = {}
        for cell in sorted(self._large):
            mat = self._large[cell]
            if mat == C.MAT_SUBDIV:
                raise BuildError("cannot write the Subdiv marker as a material")
            old = self._scene.voxel_large(*cell)
            old_mat = old["material"]
            old_large[cell] = old_mat
            if cell in self._small and mat == C.MAT_EMPTY:
                # the subgrid transition below emits the clearing REC_LARGE
                continue
            if optimize and old_mat == mat:
                skipped_noop += 1
                continue
            x, y, z = cell
            records.append(codec.encode_record(C.REC_LARGE, x=x, y=y, z=z,
                                               mat=mat))
            large_edits += 1
            changed_cells.add(cell)
            key = C.mat_name(mat)
            counts[key] = counts.get(key, 0) + 1
            note_bounds(cell)
            if old.get("source") == "unsaved":
                unsaved_cells += 1

        for cell in sorted(self._small):
            edits = self._small[cell]
            if not edits:
                continue
            if cell in self._large and self._large[cell] != C.MAT_EMPTY:
                raise BuildError(
                    "small voxel edits conflict with solid large cell %s"
                    % (cell,))
            old_mat = old_large.get(cell,
                                    self._scene.voxel_large(*cell)["material"])
            cleared_here = cell not in self._large
            if cell in self._large:
                # a clear is part of the transition (large loop skipped it)
                old_kind, old_data = "uniform", old_mat
            elif old_mat == C.MAT_SUBDIV:
                view = self._scene.chunk_view(*chunk_of_large(*cell))
                span_lx = cell[0] & 7
                span_ly = cell[1] & 7
                span_lz = cell[2] & 7
                ci = (span_lz * C.CHUNK + span_ly) * C.CHUNK + span_lx
                sub = view.subs.get(ci)
                old_data = bytes(sub) if sub is not None else bytes(C.SUB_CELLS)
                old_kind = "sub"
            elif old_mat == C.MAT_EMPTY:
                old_kind, old_data = "uniform", C.MAT_EMPTY
            else:
                raise BuildError(
                    "cell %s is solid %s; clear it before writing small "
                    "voxels" % (cell, C.mat_name(old_mat)))
            if old_kind == "uniform":
                base = bytearray(C.SUB_CELLS)
            else:
                base = bytearray(old_data)
            # apply the sparse edits
            applied_edits = 0
            for off in sorted(edits):
                mat = edits[off]
                idx = ((off[2] & 7) * C.SUB_SCALE + (off[1] & 7)) * C.SUB_SCALE + (off[0] & 7)
                cur = base[idx]
                if optimize and cur == mat:
                    skipped_small_noop += 1
                    continue
                base[idx] = mat
                applied_edits += 1
                key = C.mat_name(mat)
                counts[key] = counts.get(key, 0) + 1
                note_bounds(cell)
            first = base[0]
            if all(b == first for b in base):
                target_kind, target_data = "uniform", first
            else:
                target_kind, target_data = "sub", bytes(base)
            recs, cc = terrain_mod.encode_cell_transition(
                cell, old_kind, old_data, target_kind, target_data,
                use_subdiv_record=self._use_subdiv_record)
            if recs:
                records.extend(recs)
                large_edits += cc["large"]
                medium_edits += cc["medium"]
                small_edits += cc["small"]
                subdiv_edits += cc["subdiv"]
                changed_cells.add(cell)
            if old_mat == C.MAT_EMPTY:
                unsaved = self._scene.voxel_large(*cell).get("source") == "unsaved"
                if unsaved:
                    unsaved_cells += 1

        for remove, x, y, z, r, mat in self._sphere_ops:
            rtype = C.REC_SPH_DEL if remove else C.REC_SPH_ADD
            records.append(codec.encode_record(rtype, rx=x, ry=y, rz=z,
                                               rr=r, rmat=mat))
        for x, y, z, add in self._water_ops:
            records.append(codec.encode_record(C.REC_WATER_SOURCE, x=x, y=y,
                                               z=z, flag=1 if add else 0))

        if self._auto_cleared:
            warnings.append(
                "auto-cleared %d solid cell(s) to host small voxels"
                % len(self._auto_cleared))
        if unsaved_cells:
            warnings.append(
                "%d edited cell(s) start in unsaved chunks (procedural terrain)"
                % unsaved_cells)

        report = {
            "large_records": large_edits,
            "medium_records": medium_edits,
            "small_records": small_edits,
            "subdiv_records": subdiv_edits,
            "sphere_records": len(self._sphere_ops),
            "water_records": len(self._water_ops),
            "records": len(records),
            "record_bytes": sum(len(r) for r in records),
            "changed_cells": len(changed_cells),
            "skipped_noop": skipped_noop + skipped_small_noop,
            "material_counts": counts,
            "bounds": ({"min": bounds[0], "max": bounds[1]}
                       if bounds else None),
            "warnings": warnings,
        }
        return records, report

    def validate(self, max_cells=200000):
        """Heuristic geometry check: connected components and floating parts."""
        if self._tiles and not self._large and not self._small:
            filled = sum(t.stats()["filled_columns"] for t in self._tiles)
            return {"checked": True, "solid_cells": filled,
                    "components": 1 if filled else 0,
                    "floating_components": 0, "all_supported": True,
                    "floating_examples": [], "terrain_tiles": len(self._tiles)}
        solid = set()
        for cell, mat in self._large.items():
            if mat not in (C.MAT_EMPTY, C.MAT_WATER):
                solid.add(cell)
        for cell, edits in self._small.items():
            if any(mat not in (C.MAT_EMPTY, C.MAT_WATER)
                   for mat in edits.values()):
                if cell in self._large and self._large[cell] not in (
                        C.MAT_EMPTY, C.MAT_WATER):
                    continue
                solid.add(cell)
        if len(solid) > max_cells:
            return {"checked": False,
                    "reason": "too many cells (%d > %d)" % (len(solid), max_cells),
                    "solid_cells": len(solid)}

        neighbors = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                     (0, 0, 1), (0, 0, -1))

        def world_mat(p):
            if p in self._small and any(self._small[p].values()):
                return C.MAT_SUBDIV
            if p in self._large:
                return self._large[p]
            return self._scene.voxel_large(*p)["material"]

        visited = set()
        components = 0
        floating = []
        for start in sorted(solid):
            if start in visited:
                continue
            components += 1
            stack = [start]
            visited.add(start)
            size = 0
            anchored = False
            sample = []
            while stack:
                p = stack.pop()
                size += 1
                if len(sample) < 3:
                    sample.append(list(p))
                for dx, dy, dz in neighbors:
                    q = (p[0] + dx, p[1] + dy, p[2] + dz)
                    if q in solid:
                        if q not in visited:
                            visited.add(q)
                            stack.append(q)
                    else:
                        mat = world_mat(q)
                        if mat not in (C.MAT_EMPTY, C.MAT_WATER):
                            anchored = True
            if not anchored:
                floating.append({"size": size, "sample": sample})
        floating.sort(key=lambda c: -c["size"])
        return {
            "checked": True,
            "solid_cells": len(solid),
            "components": components,
            "floating_components": len(floating),
            "all_supported": not floating,
            "floating_examples": floating[:5],
        }


# ---------------------------------------------------------------- sandbox
_FORBIDDEN_NODES = tuple(n for n in (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal,
    ast.ClassDef, ast.With, ast.AsyncFunctionDef, ast.AsyncFor,
    ast.AsyncWith, ast.Await, ast.Yield, ast.YieldFrom,
) if isinstance(n, type))

_FORBIDDEN_NAMES = {
    "__import__", "open", "exec", "eval", "compile", "input", "help",
    "exit", "quit", "globals", "locals", "vars", "dir", "getattr",
    "setattr", "delattr", "memoryview", "breakpoint", "object", "type",
    "classmethod", "staticmethod", "property", "super", "__builtins__",
}


def _safe_builtins(print_fn):
    allowed = {
        "abs": abs, "all": all, "any": any, "bool": bool, "chr": chr,
        "dict": dict, "divmod": divmod, "enumerate": enumerate,
        "filter": filter, "float": float, "frozenset": frozenset,
        "int": int, "isinstance": isinstance, "len": len, "list": list,
        "map": map, "max": max, "min": min, "ord": ord, "range": range,
        "reversed": reversed, "round": round, "set": set, "slice": slice,
        "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
        "zip": zip, "print": print_fn,
        "Exception": Exception, "ValueError": ValueError,
        "RuntimeError": RuntimeError, "TypeError": TypeError,
        "AssertionError": AssertionError,
    }
    return allowed


def _validate_ast(tree):
    for node in ast.walk(tree):
        if _FORBIDDEN_NODES and isinstance(node, _FORBIDDEN_NODES):
            raise SandboxError("not allowed in build script: %s"
                               % type(node).__name__)
        if isinstance(node, ast.Name):
            name = node.id
            if name.startswith("_") or name in _FORBIDDEN_NAMES:
                raise SandboxError("forbidden name: %s" % name)
        if isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("_") or attr in ("format", "format_map"):
                raise SandboxError("forbidden attribute: %s" % attr)


def _format_exc(exc):
    frames = traceback.extract_tb(exc.__traceback__)
    line = None
    for frame in reversed(frames):
        if frame.filename == "<build_script>":
            line = frame.lineno
            break
    msg = "%s: %s" % (type(exc).__name__, exc)
    if line is not None:
        msg += " (line %d)" % line
    return msg


def run_script(scene, code, timeout=10.0, max_voxels=200000,
               optimize=True, validate=True, dry_run=False,
               native_subdiv=True):
    """Execute a build script in a restricted environment and commit its plan.

    Returns the build report.  Any syntax, sandbox, runtime or timeout error
    raises :class:`BuildError` before touching the save.
    """
    if not isinstance(code, str) or not code.strip():
        raise BuildError("build script is empty")
    timeout = max(0.1, min(60.0, float(timeout)))
    try:
        tree = ast.parse(code, filename="<build_script>", mode="exec")
    except SyntaxError as exc:
        raise BuildError("SyntaxError: %s (line %s)"
                         % (exc.msg, exc.lineno))
    _validate_ast(tree)

    builder = Builder(scene, max_edits=max_voxels,
                      use_subdiv_record=native_subdiv)
    output_lines = []

    def captured_print(*args, sep=" ", end="\n"):
        text = sep.join(str(a) for a in args) + end
        if len(output_lines) < 200 and sum(map(len, output_lines)) < 8000:
            output_lines.append(text)
        elif not output_lines or output_lines[-1] != "...(output truncated)\n":
            output_lines.append("...(output truncated)\n")

    builtins_map = _safe_builtins(captured_print)
    env = {
        "__builtins__": builtins_map,
        "b": builder, "v": builder, "math": math,
    }

    class _Timeout(Exception):
        pass

    use_alarm = (hasattr(signal, "SIGALRM")
                 and hasattr(signal, "setitimer")
                 and threading.current_thread() is threading.main_thread())
    old_handler = None
    started = time.time()

    def _on_alarm(signum, frame):
        raise _Timeout("build script timed out after %.1fs" % timeout)

    try:
        compiled = compile(tree, "<build_script>", "exec")
        if use_alarm:
            old_handler = signal.signal(signal.SIGALRM, _on_alarm)
            signal.setitimer(signal.ITIMER_REAL, timeout)
        exec(compiled, env, env)
        func = env.get("build")
        if callable(func):
            try:
                params = list(inspect.signature(func).parameters.values())
            except (TypeError, ValueError):
                params = []
            if params:
                func(builder)
            else:
                func()
    except _Timeout as exc:
        raise BuildError("%s%s" % (exc, _output_suffix(output_lines)))
    except BuildError as exc:
        raise BuildError("%s%s" % (exc, _output_suffix(output_lines)))
    except Exception as exc:
        raise BuildError("%s%s" % (_format_exc(exc), _output_suffix(output_lines)))
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)

    elapsed_ms = int((time.time() - started) * 1000)
    records, plan = builder.plan(optimize=optimize)
    if validate:
        validation = builder.validate()
    else:
        validation = {"checked": False, "reason": "validate=false"}

    report = {
        "scene": scene.name,
        "dry_run": bool(dry_run),
        "elapsed_ms": elapsed_ms,
        "stats": plan,
        "validation": validation,
        "output": "".join(output_lines),
    }
    if dry_run:
        report["would_append"] = len(records)
        report["appended"] = 0
        report["bytes"] = plan["record_bytes"]
        return report
    result = scene.append_records(records)
    report.update(result)
    report["journal_bytes"] = scene._journal_size or 0
    return report


def _output_suffix(output_lines):
    if not output_lines:
        return ""
    text = "".join(output_lines)
    if len(text) > 2000:
        text = text[:2000] + "\n...(truncated)"
    return "\nscript output:\n" + text

# The merged view of a voxelRT2 scene and the safe edit path.
#
# A scene directory holds two overlapping layers of voxel data:
#
#   set_<sx>_<sy>_<sz>.bin   snapshots of the visited chunks
#   journal.bin              the append-only log of every edit ever made
#
# The game resolves them like this (src/savegame.cpp):
#
#   * the set file is pulled into the chunk cache first (save_set_load_into),
#   * the journal is replayed on top of it (save_journal_step),
#   * so the journal always wins.
#
# This module reproduces that resolution exactly, so an agent can ask "what
# is at (x, y, z)?" without starting the game, and can append edits to the
# journal in the game's own format - which the game then replays on the next
# load, exactly as if the player had made the edit.

import errno
import os
import re
import shutil
import struct
import time

try:
    import fcntl
except ImportError:                                   # pragma: no cover
    fcntl = None

from . import constants as C
from . import codec


# --------------------------------------------------------------- helpers
def floor_div(v, d):
    # floor division (the game uses floorDiv for chunk/set maths)
    return v // d if v >= 0 else -((-v + d - 1) // d)


def chunk_of_large(x, y, z):
    return (floor_div(x, C.CHUNK), floor_div(y, C.CHUNK), floor_div(z, C.CHUNK))


def chunk_of_small(sx, sy, sz):
    span = C.CHUNK * C.SUB_SCALE
    return (floor_div(sx, span), floor_div(sy, span), floor_div(sz, span))


def set_of_chunk(cx, cy, cz):
    return (floor_div(cx, C.SET_CHUNKS), floor_div(cy, C.SET_CHUNKS),
            floor_div(cz, C.SET_CHUNKS))


class ChunkView:
    # The materialised state of one chunk: 512 large cells plus the
    # sub-grids of the cells that are subdivided.
    __slots__ = ("cells", "subs", "saved", "journal_cells", "journal_subs")

    def __init__(self):
        self.cells = bytearray(C.CHUNK_CELLS)
        self.subs = {}          # cell index -> bytearray(512)
        self.saved = False      # the chunk came out of a set file
        self.journal_cells = set()
        self.journal_subs = set()

    def cell_index(self, lx, ly, lz):
        return (lz * C.CHUNK + ly) * C.CHUNK + lx

    def sub_index(self, slx, sly, slz):
        return ((slz & 7) * C.SUB_SCALE + (sly & 7)) * C.SUB_SCALE + (slx & 7)


def apply_small(view, asx, asy, asz, mat):
    # Mirrors Chunk::setSmall: a small voxel can only go into an empty cell
    # or into an already subdivided one.  A solid large block rejects it -
    # the game silently drops such an edit, so we do too.
    span = C.CHUNK * C.SUB_SCALE
    slx = asx % span
    sly = asy % span
    slz = asz % span
    ci = view.cell_index(slx >> 3, sly >> 3, slz >> 3)
    if view.cells[ci] != C.MAT_SUBDIV:
        if view.cells[ci] != C.MAT_EMPTY:
            return False
        if mat == C.MAT_EMPTY:
            return True
        view.cells[ci] = C.MAT_SUBDIV
        view.subs[ci] = bytearray(C.SUB_CELLS)
    sub = view.subs[ci]
    sub[view.sub_index(slx, sly, slz)] = mat
    if mat == C.MAT_EMPTY and not any(sub):
        view.cells[ci] = C.MAT_EMPTY
        del view.subs[ci]
    view.journal_subs.add(ci)
    return True


# --------------------------------------------------------------- scene
class Scene:
    # One scene directory: saves/<name>/

    def __init__(self, root, name):
        self.root = os.path.abspath(root)
        self.name = name
        self.dir = os.path.join(self.root, name)
        self._sets = {}           # (sx,sy,sz) -> codec.SetFile
        self._chunks = {}         # (cx,cy,cz) -> ChunkView
        self._set_coords = None
        self._chunk_coords = None
        self._records = []
        self._journal_corrupt = None
        self._journal_mtime = None
        self._journal_size = None
        self._records_by_chunk = {}
        self._live_spheres = None
        self._water_sources = None
        self._live_atmo = None
        self._disk_sig = None
        self.reload()

    # -- lifetime ------------------------------------------------------
    def close(self):
        # Release the open set-file handles.
        #
        # The set files are kept open for the lifetime of the scene, because
        # a scene can hold tens of thousands of chunks and re-opening per
        # chunk dominates the runtime.  On Windows an open file cannot be
        # deleted, so a caller that wants to remove the scene directory (a
        # temp copy in the self-test, for example) has to close it first.
        for setf in self._sets.values():
            setf.close()
        self._sets = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # -- paths ---------------------------------------------------------
    def path(self, name):
        return os.path.join(self.dir, name)

    @property
    def journal_path(self):
        return self.path("journal.bin")

    @property
    def state_path(self):
        return self.path("state.bin")

    @property
    def meta_path(self):
        return self.path("meta.bin")

    def exists(self):
        return os.path.isdir(self.dir)

    # -- loading -------------------------------------------------------
    def reload(self):
        # Re-read everything from disk (the game may have saved meanwhile).
        self.close()          # the old set files are replaced, drop the handles
        self._chunks = {}
        self._set_coords = None
        self._chunk_coords = None
        self._live_spheres = None
        self._water_sources = None
        self._live_atmo = None
        self.meta = codec.read_meta(self.meta_path)
        self.state = codec.read_state(self.state_path)
        self._load_journal()
        self._disk_sig = self._disk_signature()
        return self

    def _disk_signature(self):
        # Cheap fingerprint of everything in the scene directory that can
        # change the merged view.  The directory mtime catches set files
        # being created or atomically replaced, the file stats catch journal
        # appends and state/meta updates.
        sig = []
        for path in (self.dir, self.journal_path, self.meta_path, self.state_path,
                     self.path("atmo.bin")):
            try:
                st = os.stat(path)
                sig.append((st.st_mtime_ns, st.st_size))
            except OSError:
                sig.append(None)
        return tuple(sig)

    def _load_journal(self):
        self._records = []
        self._journal_corrupt = None
        self._records_by_chunk = {}
        self._journal_mtime = None
        self._journal_size = None
        try:
            with open(self.journal_path, "rb") as f:
                data = f.read()
        except OSError:
            data = b""
        self._journal_size = len(data)
        try:
            self._journal_mtime = os.stat(self.journal_path).st_mtime
        except OSError:
            pass
        records, corrupt = codec.parse_journal(data)
        self._records = records
        self._journal_corrupt = corrupt
        for rec in records:
            if rec.type in (C.REC_LARGE, C.REC_SUBDIV_CELL):
                key = chunk_of_large(rec.x, rec.y, rec.z)
            elif rec.type in (C.REC_SMALL, C.REC_MEDIUM):
                key = chunk_of_small(rec.sx, rec.sy, rec.sz)
            else:
                continue
            self._records_by_chunk.setdefault(key, []).append(rec)

    def refresh_if_changed(self):
        # Cheap check: has anything on disk changed since we loaded?
        if self._disk_sig is None:
            return False
        if self._disk_signature() != self._disk_sig:
            self.reload()
            return True
        return False

    def _get_set(self, sx, sy, sz):
        key = (sx, sy, sz)
        setf = self._sets.get(key)
        if setf is None:
            path = os.path.join(self.dir, "set_%d_%d_%d.bin" % key)
            setf = codec.SetFile(path)
            setf.index()
            self._sets[key] = setf
        else:
            setf.index()
        return setf

    # -- chunk materialisation ----------------------------------------
    def chunk_view(self, cx, cy, cz):
        key = (cx, cy, cz)
        view = self._chunks.get(key)
        if view is not None:
            return view
        view = ChunkView()
        sx, sy, sz = set_of_chunk(cx, cy, cz)
        setf = self._get_set(sx, sy, sz)
        if setf is not None and setf.chunks:
            lx = cx - sx * C.SET_CHUNKS
            ly = cy - sy * C.SET_CHUNKS
            lz = cz - sz * C.SET_CHUNKS
            data = setf.read_chunk(setf.chunk_index(lx, ly, lz))
            if data is not None:
                cells, subs = data
                view.cells = bytearray(cells)
                view.saved = True
                it = iter(subs)
                for ci in range(C.CHUNK_CELLS):
                    if view.cells[ci] == C.MAT_SUBDIV:
                        try:
                            view.subs[ci] = bytearray(next(it))
                        except StopIteration:
                            break
        for rec in self._records_by_chunk.get(key, ()):
            self._apply_record(view, rec)
        self._chunks[key] = view
        return view

    def _apply_record(self, view, rec):
        if rec.type == C.REC_LARGE:
            lx = rec.x % C.CHUNK
            ly = rec.y % C.CHUNK
            lz = rec.z % C.CHUNK
            ci = view.cell_index(lx, ly, lz)
            view.cells[ci] = rec.mat
            view.subs.pop(ci, None)
            view.journal_cells.add(ci)
        elif rec.type == C.REC_SMALL:
            apply_small(view, rec.sx, rec.sy, rec.sz, rec.mat)
        elif rec.type == C.REC_MEDIUM:
            for dz in range(4):
                for dy in range(4):
                    for dx in range(4):
                        apply_small(view, rec.sx + dx, rec.sy + dy, rec.sz + dz, rec.mat)
        elif rec.type == C.REC_SUBDIV_CELL:
            lx = rec.x % C.CHUNK
            ly = rec.y % C.CHUNK
            lz = rec.z % C.CHUNK
            ci = view.cell_index(lx, ly, lz)
            if any(rec.sub):
                view.cells[ci] = C.MAT_SUBDIV
                view.subs[ci] = bytearray(rec.sub)
                view.journal_subs.add(ci)
            else:
                view.cells[ci] = C.MAT_EMPTY
                view.subs.pop(ci, None)
            view.journal_cells.add(ci)

    # -- queries -------------------------------------------------------
    def voxel_large(self, x, y, z):
        cx, cy, cz = chunk_of_large(x, y, z)
        view = self.chunk_view(cx, cy, cz)
        ci = view.cell_index(x % C.CHUNK, y % C.CHUNK, z % C.CHUNK)
        mat = view.cells[ci]
        if ci in view.journal_cells:
            source = "journal"
        elif view.saved:
            source = "save"
        else:
            source = "unsaved"
        out = {
            "x": x, "y": y, "z": z, "scale": "large",
            "material": mat, "material_name": C.mat_name(mat),
            "source": source, "chunk": [cx, cy, cz],
            "subdivided": mat == C.MAT_SUBDIV,
        }
        if mat == C.MAT_SUBDIV and ci in view.subs:
            sub = view.subs[ci]
            filled = sum(1 for b in sub if b)
            out["sub_filled"] = filled
            out["sub_total"] = C.SUB_CELLS
        return out

    def voxel_small(self, sx, sy, sz):
        cx, cy, cz = chunk_of_small(sx, sy, sz)
        view = self.chunk_view(cx, cy, cz)
        span = C.CHUNK * C.SUB_SCALE
        lx, ly, lz = sx % span, sy % span, sz % span
        ci = view.cell_index(lx >> 3, ly >> 3, lz >> 3)
        if view.cells[ci] == C.MAT_SUBDIV:
            sub = view.subs.get(ci)
            if sub is None:
                mat = C.MAT_EMPTY
            else:
                mat = sub[view.sub_index(lx, ly, lz)]
            source = "journal" if ci in view.journal_subs else ("save" if view.saved else "unsaved")
        else:
            # a solid large block covers the whole small slot
            mat = view.cells[ci]
            source = "journal" if ci in view.journal_cells else ("save" if view.saved else "unsaved")
        return {
            "x": sx, "y": sy, "z": sz, "scale": "small",
            "material": mat, "material_name": C.mat_name(mat),
            "source": source, "chunk": [cx, cy, cz],
            "in_solid_block": view.cells[ci] != C.MAT_SUBDIV and view.cells[ci] != C.MAT_EMPTY,
        }

    def region_large(self, x, y, z, sx=1, sy=1, sz=1):
        # -> {"voxels": [[[voxel,...]]]} indexed [z][y][x]
        out = []
        for dz in range(sz):
            plane = []
            for dy in range(sy):
                row = []
                for dx in range(sx):
                    row.append(self.voxel_large(x + dx, y + dy, z + dz))
                plane.append(row)
            out.append(plane)
        return out

    def region_grid(self, x, y, z, nx=1, ny=1, nz=1, scale="large"):
        # Fast region scan -> nested list [z][y][x] of (material, source).
        grid = []
        cache = {}
        if scale == "small":
            span = C.CHUNK * C.SUB_SCALE
            for dz in range(nz):
                plane = []
                for dy in range(ny):
                    row = []
                    for dx in range(nx):
                        ax, ay, az = x + dx, y + dy, z + dz
                        key = chunk_of_small(ax, ay, az)
                        view = cache.get(key)
                        if view is None:
                            view = self.chunk_view(*key)
                            cache[key] = view
                        lx, ly, lz = ax % span, ay % span, az % span
                        ci = view.cell_index(lx >> 3, ly >> 3, lz >> 3)
                        if view.cells[ci] == C.MAT_SUBDIV:
                            sub = view.subs.get(ci)
                            mat = sub[view.sub_index(lx, ly, lz)] if sub is not None else C.MAT_EMPTY
                            src = ("journal" if ci in view.journal_subs
                                   else ("save" if view.saved else "unsaved"))
                        else:
                            mat = view.cells[ci]
                            src = ("journal" if ci in view.journal_cells
                                   else ("save" if view.saved else "unsaved"))
                        row.append((mat, src))
                    plane.append(row)
                grid.append(plane)
        else:
            for dz in range(nz):
                plane = []
                for dy in range(ny):
                    row = []
                    for dx in range(nx):
                        ax, ay, az = x + dx, y + dy, z + dz
                        key = chunk_of_large(ax, ay, az)
                        view = cache.get(key)
                        if view is None:
                            view = self.chunk_view(*key)
                            cache[key] = view
                        ci = view.cell_index(ax % C.CHUNK, ay % C.CHUNK, az % C.CHUNK)
                        mat = view.cells[ci]
                        src = ("journal" if ci in view.journal_cells
                               else ("save" if view.saved else "unsaved"))
                        row.append((mat, src))
                    plane.append(row)
                grid.append(plane)
        return grid

    def region_small(self, sx, sy, sz, nx=1, ny=1, nz=1):
        out = []
        for dz in range(nz):
            plane = []
            for dy in range(ny):
                row = []
                for dx in range(nx):
                    row.append(self.voxel_small(sx + dx, sy + dy, sz + dz))
                plane.append(row)
            out.append(plane)
        return out

    def set_files(self):
        # -> list of (sx, sy, sz) for every set file in the scene
        if self._set_coords is not None:
            return self._set_coords
        coords = []
        if os.path.isdir(self.dir):
            for name in sorted(os.listdir(self.dir)):
                if not name.startswith("set_") or not name.endswith(".bin"):
                    continue
                try:
                    sx, sy, sz = (int(v) for v in name[4:-4].split("_"))
                except ValueError:
                    continue
                coords.append((sx, sy, sz))
        self._set_coords = coords
        return coords

    def saved_chunk_coords(self):
        # Every chunk that exists in a set file (i.e. is really stored).
        if self._chunk_coords is not None:
            return self._chunk_coords
        coords = []
        for key in self.set_files():
            setf = self._get_set(*key)
            for idx in sorted(setf.chunks):
                coords.append(setf.chunk_coords(idx))
        self._chunk_coords = coords
        return coords

    def find(self, material=None, limit=100, scale="large"):
        # Scan the stored chunks for voxels of a given material.
        wanted = None
        if material is not None:
            wanted = C.mat_id(material)
            if wanted is None:
                raise ValueError("unknown material: %r" % material)
        results = []
        for (cx, cy, cz) in self.saved_chunk_coords():
            view = self.chunk_view(cx, cy, cz)
            if scale == "large":
                for ci in range(C.CHUNK_CELLS):
                    mat = view.cells[ci]
                    if mat == C.MAT_EMPTY or mat == C.MAT_SUBDIV:
                        continue
                    if wanted is not None and mat != wanted:
                        continue
                    lx = ci % C.CHUNK
                    ly = (ci // C.CHUNK) % C.CHUNK
                    lz = ci // (C.CHUNK * C.CHUNK)
                    results.append({
                        "x": cx * C.CHUNK + lx, "y": cy * C.CHUNK + ly,
                        "z": cz * C.CHUNK + lz, "scale": "large",
                        "material": mat, "material_name": C.mat_name(mat),
                        "source": "journal" if ci in view.journal_cells else "save",
                    })
                    if len(results) >= limit:
                        return results
            else:
                for ci, sub in view.subs.items():
                    lx = ci % C.CHUNK
                    ly = (ci // C.CHUNK) % C.CHUNK
                    lz = ci // (C.CHUNK * C.CHUNK)
                    for si in range(C.SUB_CELLS):
                        mat = sub[si]
                        if mat == C.MAT_EMPTY:
                            continue
                        if wanted is not None and mat != wanted:
                            continue
                        sx = (cx * C.CHUNK + lx) * C.SUB_SCALE + (si % C.SUB_SCALE)
                        sy = (cy * C.CHUNK + ly) * C.SUB_SCALE + ((si // C.SUB_SCALE) % C.SUB_SCALE)
                        sz = (cz * C.CHUNK + lz) * C.SUB_SCALE + (si // (C.SUB_SCALE * C.SUB_SCALE))
                        results.append({
                            "x": sx, "y": sy, "z": sz, "scale": "small",
                            "material": mat, "material_name": C.mat_name(mat),
                            "source": "journal" if ci in view.journal_subs else "save",
                        })
                        if len(results) >= limit:
                            return results
        return results

    def live_spheres(self):
        # The sphere list the game would end up with: every sphere stored
        # in the set files, plus the journal's additions, minus its deletions.
        if self._live_spheres is not None:
            return self._live_spheres
        spheres = {}
        for name in sorted(os.listdir(self.dir)) if os.path.isdir(self.dir) else []:
            if not name.startswith("set_") or not name.endswith(".bin"):
                continue
            try:
                sx, sy, sz = (int(v) for v in name[4:-4].split("_"))
            except ValueError:
                continue
            for s in self._get_set(sx, sy, sz).spheres:
                spheres[(s["x"], s["y"], s["z"], s["r"], s["mat"])] = dict(s)
        for rec in self._records:
            if rec.type == C.REC_SPH_ADD:
                key = (rec.rx, rec.ry, rec.rz, rec.rr, rec.rmat)
                spheres[key] = {"x": rec.rx, "y": rec.ry, "z": rec.rz,
                                "r": rec.rr, "mat": rec.rmat}
            elif rec.type == C.REC_SPH_DEL:
                key = (rec.rx, rec.ry, rec.rz, rec.rr, rec.rmat)
                spheres.pop(key, None)
        self._live_spheres = list(spheres.values())
        return self._live_spheres

    def water_sources(self):
        if self._water_sources is not None:
            return self._water_sources
        out = set()
        for rec in self._records:
            if rec.type == C.REC_WATER_SOURCE:
                if rec.flag:
                    out.add((rec.x, rec.y, rec.z))
                else:
                    out.discard((rec.x, rec.y, rec.z))
        self._water_sources = out
        return out
    def live_atmo_entities(self):
        # Revelation atmospheric/volumetric entities: the game's atmo.bin
        # snapshot overlaid with the journal's add/remove records.
        if self._live_atmo is not None:
            return self._live_atmo
        ents = {}
        for e in codec.read_atmo_file(self.path("atmo.bin")):
            ents[int(e["id"])] = dict(e)
        for rec in self._records:
            if rec.type == C.REC_ATMO_ADD and rec.entity is not None:
                e = dict(rec.entity)
                ents[int(e["id"])] = e
            elif rec.type == C.REC_ATMO_DEL:
                ents.pop(int(rec.atmo_id), None)
        self._live_atmo = [ents[k] for k in sorted(ents)]
        return self._live_atmo

    def next_atmo_id(self):
        ids = [int(e["id"]) for e in self.live_atmo_entities()]
        return (max(ids) + 1) if ids else 1

    # -- summary -------------------------------------------------------
    def info(self):
        counts = {}
        chunks = 0
        subdivided = 0
        bounds = None
        for (cx, cy, cz) in self.saved_chunk_coords():
            chunks += 1
            view = self.chunk_view(cx, cy, cz)
            cells = view.cells
            for mat in range(1, C.MAT_COUNT):
                n = cells.count(mat)
                if n:
                    counts[C.mat_name(mat)] = counts.get(C.mat_name(mat), 0) + n
            subdivided += cells.count(C.MAT_SUBDIV)
            for sub in view.subs.values():
                for mat in range(1, C.MAT_COUNT):
                    n = sub.count(mat)
                    if n:
                        key = C.mat_name(mat)
                        counts[key] = counts.get(key, 0) + n
            b = (cx, cy, cz)
            if bounds is None:
                bounds = [list(b), list(b)]
            else:
                bounds[0][0] = min(bounds[0][0], b[0])
                bounds[0][1] = min(bounds[0][1], b[1])
                bounds[0][2] = min(bounds[0][2], b[2])
                bounds[1][0] = max(bounds[1][0], b[0])
                bounds[1][1] = max(bounds[1][1], b[1])
                bounds[1][2] = max(bounds[1][2], b[2])
        state = self.state or {}
        return {
            "scene": self.name,
            "directory": self.dir,
            "meta": self.meta,
            "state": {
                "playSeconds": state.get("playSeconds"),
                "dayTime": state.get("dayTime"),
                "window_chunk_origin": [state.get("winCX"), state.get("winCY"), state.get("winCZ")],
                "player": {"x": state.get("px"), "y": state.get("py"), "z": state.get("pz"),
                           "yaw": state.get("yaw"), "pitch": state.get("pitch"),
                           "fly": bool(state.get("fly")), "onGround": bool(state.get("onGround"))},
                "hotbar": list(state.get("slotMat", []) or []),
                "blockSize": state.get("blockSize"),
            } if state else None,
            "sets": len(self._sets),
            "saved_chunks": chunks,
            "subdivided_cells": subdivided,
            "chunk_bounds": bounds,
            "material_counts": counts,
            "journal": {
                "records": len(self._records),
                "bytes": self._journal_size or 0,
                "corrupt_tail_offset": self._journal_corrupt,
                "compaction_threshold": C.JOURNAL_COMPACT_BYTES,
                "needs_compaction": (self._journal_size or 0) > C.JOURNAL_COMPACT_BYTES,
            },
            "spheres": len(self.live_spheres()),
            "water_sources": len(self.water_sources()),
            "atmo_entities": len(self.live_atmo_entities()),
            "atmo_entity_list": self.live_atmo_entities(),
        }

    # -- editing -------------------------------------------------------
    def plan_set_large(self, x, y, z, mat):
        # -> (records, applied, skipped)
        rec = codec.encode_record(C.REC_LARGE, x=x, y=y, z=z, mat=mat)
        return [rec], 1, []

    def plan_set_small(self, sx, sy, sz, mat):
        view = self.chunk_view(*chunk_of_small(sx, sy, sz))
        span = C.CHUNK * C.SUB_SCALE
        ci = view.cell_index((sx % span) >> 3, (sy % span) >> 3, (sz % span) >> 3)
        if view.cells[ci] != C.MAT_SUBDIV and view.cells[ci] != C.MAT_EMPTY:
            # the game drops small placements inside a solid large block
            return [], 0, [{"x": sx, "y": sy, "z": sz,
                            "reason": "cell holds %s" % C.mat_name(view.cells[ci])}]
        rec = codec.encode_record(C.REC_SMALL, x=sx, y=sy, z=sz, mat=mat)
        return [rec], 1, []

    def plan_set_medium(self, sx, sy, sz, mat):
        # a 4x4x4 group of small slots, aligned like the game aligns it
        ax = sx - (sx % 4)
        ay = sy - (sy % 4)
        az = sz - (sz % 4)
        view = self.chunk_view(*chunk_of_small(ax, ay, az))
        span = C.CHUNK * C.SUB_SCALE
        skipped = []
        for dz in range(4):
            for dy in range(4):
                for dx in range(4):
                    cx_, cy_, cz_ = ax + dx, ay + dy, az + dz
                    ci = view.cell_index((cx_ % span) >> 3, (cy_ % span) >> 3, (cz_ % span) >> 3)
                    if view.cells[ci] != C.MAT_SUBDIV and view.cells[ci] != C.MAT_EMPTY:
                        skipped.append({"x": cx_, "y": cy_, "z": cz_,
                                        "reason": "cell holds %s" % C.mat_name(view.cells[ci])})
        if skipped:
            return [], 0, skipped
        rec = codec.encode_record(C.REC_MEDIUM, x=ax, y=ay, z=az, mat=mat)
        return [rec], 1, []

    def plan_fill_large(self, x, y, z, sx, sy, sz, mat):
        records = []
        for dz in range(sz):
            for dy in range(sy):
                for dx in range(sx):
                    records.append(codec.encode_record(
                        C.REC_LARGE, x=x + dx, y=y + dy, z=z + dz, mat=mat))
        return records, len(records), []

    def plan_fill_small(self, sx, sy, sz, nx, ny, nz, mat):
        records = []
        skipped = []
        for dz in range(nz):
            for dy in range(ny):
                for dx in range(nx):
                    recs, applied, skip = self.plan_set_small(sx + dx, sy + dy, sz + dz, mat)
                    records.extend(recs)
                    skipped.extend(skip)
        return records, len(records), skipped

    def plan_sphere_add(self, x, y, z, r, mat):
        return [codec.encode_record(C.REC_SPH_ADD, rx=x, ry=y, rz=z, rr=r, rmat=mat)], 1, []

    def plan_sphere_remove(self, x, y, z, r, mat):
        return [codec.encode_record(C.REC_SPH_DEL, rx=x, ry=y, rz=z, rr=r, rmat=mat)], 1, []

    def plan_water_source(self, x, y, z, add):
        return [codec.encode_record(C.REC_WATER_SOURCE, x=x, y=y, z=z, flag=1 if add else 0)], 1, []
    def plan_atmo_add(self, entity):
        ent = dict(entity)
        if not ent.get("id"):
            ent["id"] = self.next_atmo_id()
        return [codec.encode_record(C.REC_ATMO_ADD, entity=ent)], 1, []

    def plan_atmo_remove(self, entity_id):
        return [codec.encode_record(C.REC_ATMO_DEL, atmo_id=int(entity_id))], 1, []

    # -- appending -----------------------------------------------------
    def append_records(self, records, force=False):
        # Append raw journal records, exactly like the game does.
        #
        # The game reads the journal once at load time and replays it over
        # the set snapshots, so a record appended here is applied by the
        # next launch of the game.  Appending is safe while the game runs
        # (both sides append), but the game's journal compaction can drop
        # records it never saw - hence the running-game check.
        if not records:
            size = self._journal_size or 0
            return {"appended": 0, "bytes": 0,
                    "journal_bytes_before": size, "journal_bytes_after": size}
        problems = self.preflight()
        if problems and not force:
            raise EditRefused(problems)
        before = self._journal_size or 0
        total = sum(len(r) for r in records)
        with open(self.journal_path, "ab") as f:
            for rec in records:
                f.write(rec)
            f.flush()
            os.fsync(f.fileno())
        self._chunks = {}
        self._live_spheres = None
        self._water_sources = None
        self._live_atmo = None
        self._load_journal()
        self._disk_sig = self._disk_signature()
        return {"appended": len(records), "bytes": total,
                "journal_bytes_before": before,
                "journal_bytes_after": self._journal_size or 0}

    def rollback_journal(self, target_bytes, force=False):
        # Truncate the journal back to a known record boundary.
        #
        # This is safe for an agent that wants to undo edits it made in this
        # session: pass the `journal_bytes_before` value an edit returned (or
        # `bytes` from list_journal) as `target_bytes`.  The target must be
        # an exact record boundary; a corrupt tail can also be removed by
        # targeting the last valid boundary before it.
        if not os.path.isdir(self.dir):
            raise EditRefused(["scene directory does not exist: %s" % self.dir])
        running = game_process_running()
        if running and not force:
            raise EditRefused([
                "the game (%s) appears to be running - close it before "
                "rolling back the journal or pass force" % running])
        try:
            with open(self.journal_path, "rb") as f:
                data = f.read()
        except OSError:
            data = b""
        target = int(target_bytes)
        if target < 0 or target > len(data):
            raise ValueError("target_bytes %d is outside the journal (0..%d)"
                             % (target, len(data)))
        if len(data) >= 4 and data[:4] == struct.pack("<I", C.JRN_MAGIC):
            if target < 4:
                raise ValueError("target_bytes would cut the journal magic header")
            expected_prefix = 4
        else:
            expected_prefix = 0
        prefix = data[:target]
        recs, corrupt = codec.parse_journal(prefix)
        if corrupt is not None:
            raise ValueError("target_bytes %d is not a valid record boundary "
                             "(corrupt prefix at byte %d)" % (target, corrupt))
        consumed = expected_prefix + sum(1 + C.RECORD_PAYLOAD[r.type] for r in recs)
        if consumed != target:
            raise ValueError("target_bytes %d is not a record boundary (a "
                             "record is split at that offset)" % target)
        removed_records = max(0, len(self._records) - len(recs))
        if target != len(data):
            tmp = self.journal_path + ".tmp.%d" % os.getpid()
            with open(tmp, "wb") as f:
                f.write(prefix)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.journal_path)
            self._chunks = {}
            self._live_spheres = None
            self._water_sources = None
            self._live_atmo = None
            self._load_journal()
            self._disk_sig = self._disk_signature()
        return {"removed_bytes": len(data) - target,
                "removed_records": removed_records,
                "journal_bytes": target}

    def _chunk_is_stored(self, cx, cy, cz):
        sx, sy, sz = set_of_chunk(cx, cy, cz)
        setf = self._get_set(sx, sy, sz)
        if not setf.chunks:
            return False
        lx = cx - sx * C.SET_CHUNKS
        ly = cy - sy * C.SET_CHUNKS
        lz = cz - sz * C.SET_CHUNKS
        return setf.chunk_index(lx, ly, lz) in setf.chunks

    def _set_chunks(self, key):
        # The merged content of one set: the stored chunks with the journal
        # applied on top.
        setf = self._get_set(*key)
        chunks = {}
        for idx in sorted(setf.chunks):
            cx, cy, cz = setf.chunk_coords(idx)
            view = self.chunk_view(cx, cy, cz)
            cells = bytes(view.cells)
            subs = []
            for ci in range(C.CHUNK_CELLS):
                if cells[ci] == C.MAT_SUBDIV:
                    sub = view.subs.get(ci)
                    subs.append(bytes(sub) if sub is not None else bytes(C.SUB_CELLS))
            chunks[idx] = (cells, subs)
        return chunks

    def _set_spheres(self, key):
        # The live spheres that fall into this set.
        x0 = key[0] * C.SET_LARGE
        y0 = key[1] * C.SET_LARGE
        z0 = key[2] * C.SET_LARGE
        return [s for s in self.live_spheres()
                if x0 <= s["x"] < x0 + C.SET_LARGE
                and y0 <= s["y"] < y0 + C.SET_LARGE
                and z0 <= s["z"] < z0 + C.SET_LARGE]

    def bake(self, dry_run=False):
        # Compact the journal into the set files - the same thing the game
        # does when the journal grows past its threshold.
        #
        # Rules:
        #   * only chunks that are already stored are baked.  A chunk that
        #     exists only in the journal lives in procedurally generated
        #     terrain; writing it would replace that terrain with empty
        #     blocks, so its records stay in the journal.
        #   * water source records have no home in the set files, so they
        #     always stay in the journal.
        #   * sphere records are folded into the set files' sphere lists.
        kept = []
        baked_sets = set()
        for rec in self._records:
            if rec.type in (C.REC_WATER_SOURCE, C.REC_ATMO_ADD, C.REC_ATMO_DEL):
                kept.append(rec)
                continue
            if rec.type in (C.REC_SPH_ADD, C.REC_SPH_DEL):
                continue
            if rec.type == C.REC_LARGE:
                key = chunk_of_large(rec.x, rec.y, rec.z)
            else:
                key = chunk_of_small(rec.sx, rec.sy, rec.sz)
            if self._chunk_is_stored(*key):
                baked_sets.add(set_of_chunk(*key))
            else:
                kept.append(rec)

        # a set also changes when the live sphere list differs from the one
        # stored in it
        for key in self.set_files():
            live = sorted(self._set_spheres(key), key=lambda s: (s["x"], s["y"], s["z"]))
            stored = sorted(self._get_set(*key).spheres, key=lambda s: (s["x"], s["y"], s["z"]))
            if len(live) != len(stored) or any(
                    abs(a["x"] - b["x"]) > 1e-9 or abs(a["y"] - b["y"]) > 1e-9
                    or abs(a["z"] - b["z"]) > 1e-9 or abs(a["r"] - b["r"]) > 1e-6
                    or a["mat"] != b["mat"] for a, b in zip(live, stored)):
                baked_sets.add(key)

        report = {"baked_sets": sorted(baked_sets), "kept_records": len(kept),
                  "dry_run": bool(dry_run), "rewritten": []}
        if dry_run:
            return report

        # 1. write the set files first.  The journal still holds every
        #    record, so a crash here stays consistent: replaying a record
        #    twice writes the same value again.
        for key in sorted(baked_sets):
            payload = codec.encode_set(key[0], key[1], key[2],
                                       self._set_chunks(key), self._set_spheres(key))
            path = os.path.join(self.dir, "set_%d_%d_%d.bin" % key)
            try:
                with open(path, "rb") as f:
                    old = f.read()
            except OSError:
                old = None
            if old == payload:
                continue
            codec.write_set(path, key[0], key[1], key[2],
                            self._set_chunks(key), self._set_spheres(key))
            report["rewritten"].append(path)

        # 2. now the journal can be rewritten with what could not be baked
        blob = bytearray()
        blob += struct.pack("<I", C.JRN_MAGIC)
        for rec in kept:
            if rec.type == C.REC_ATMO_ADD:
                blob += codec.encode_record(rec.type, entity=rec.entity)
            elif rec.type == C.REC_ATMO_DEL:
                blob += codec.encode_record(rec.type, atmo_id=rec.atmo_id)
            else:
                blob += codec.encode_record(
                    rec.type, x=rec.x, y=rec.y, z=rec.z, mat=rec.mat,
                    rx=rec.rx, ry=rec.ry, rz=rec.rz, rr=rec.rr, rmat=rec.rmat,
                    flag=rec.flag)
        tmp = self.journal_path + ".tmp.%d" % os.getpid()
        with open(tmp, "wb") as f:
            f.write(bytes(blob))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.journal_path)

        self.reload()
        report["journal_bytes"] = self._journal_size or 0
        report["journal_records"] = len(self._records)
        return report

    def preflight(self):
        # Problems that make an append unsafe or pointless.
        problems = []
        if not os.path.isdir(self.dir):
            problems.append("scene directory does not exist: %s" % self.dir)
            return problems
        if self._journal_corrupt is not None:
            problems.append(
                "journal has a corrupt tail at byte %d - the game stops replaying "
                "there, so appended records would be ignored" % self._journal_corrupt)
        running = game_process_running()
        if running:
            problems.append(
                "the game (%s) appears to be running - it may compact the journal "
                "and discard records it never read; close it first or use --force"
                % running)
        return problems


class EditRefused(Exception):
    def __init__(self, problems):
        super().__init__("; ".join(problems))
        self.problems = problems


SCENE_NAME_RE = re.compile(r"^[A-Za-z0-9 _-]{1,40}$")
SCENE_PRESETS = ("demo", "random", "void")


def scene_name_valid(name):
    return bool(name) and isinstance(name, str) and bool(SCENE_NAME_RE.match(name))


def normalize_preset(preset):
    return codec.normalize_preset(preset)


def default_state():
    # Matches the defaults in savegame.h WorldState.
    return {
        "playSeconds": 0.0, "dayTime": 210.0,
        "winCX": 0, "winCY": 0, "winCZ": 0,
        "px": 64.0, "py": 1.0, "pz": 90.0,
        "vx": 0.0, "vy": 0.0, "vz": 0.0,
        "yaw": 0.0, "pitch": 0.0,
        "sphereRadius": 0.5, "zoomLevel": 0.22,
        "fly": 0, "onGround": 0, "selected": 0,
        "slotMat": [0] * 9, "slotShape": [0] * 9,
        "blockSize": 2,
        "invMat": [0] * 36, "invShape": [0] * 36,
    }


def scene_meta_path(root, name):
    return os.path.join(os.path.abspath(root), name, "meta.bin")


def get_scene_meta(root, name):
    return codec.read_meta(scene_meta_path(root, name))


def create_scene(root, name, preset="demo", now=None):
    """Create a scene directory with a preset.

    Presets:
      demo   - current behaviour: meta.bin only; the game builds the demo
               platform world on first open.
      random - infinite procedural terrain; writes a default state.bin so
               the game/offline renderer treats it as an existing world.
      void   - no terrain; one Light block at (0,0,0), journaled immediately
               so v2sl/voxelshot see it before the game has saved once.
    """
    if not scene_name_valid(name):
        raise ValueError("invalid scene name %r (allowed: letters, digits, "
                         "space, _ -, 1..40 chars)" % (name,))
    preset_name = normalize_preset(preset)
    root = os.path.abspath(root)
    directory = os.path.join(root, name)
    if os.path.exists(directory):
        raise FileExistsError("scene %r already exists" % name)
    os.makedirs(root, exist_ok=True)
    os.makedirs(directory, exist_ok=False)
    stamp = int(time.time() if now is None else now)
    meta = {"name": name, "created": stamp, "lastOpened": stamp,
            "playSeconds": 0.0, "preset": preset_name}
    try:
        codec.write_meta(os.path.join(directory, "meta.bin"), meta)
        files = ["meta.bin"]
        if preset_name in ("random", "void"):
            state = default_state()
            if preset_name == "void":
                state.update({
                    "px": 4.0, "py": 4.0, "pz": 8.0,
                    "yaw": -0.4636, "pitch": -0.45,
                    "fly": 1, "onGround": 0,
                })
            codec.write_state(os.path.join(directory, "state.bin"), state)
            files.append("state.bin")
        if preset_name == "void":
            rec = codec.encode_record(C.REC_LARGE, x=0, y=0, z=0,
                                      mat=C.MAT_LIGHT)
            with open(os.path.join(directory, "journal.bin"), "wb") as f:
                f.write(struct.pack("<I", C.JRN_MAGIC))
                f.write(rec)
            files.append("journal.bin")
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    meta["directory"] = directory
    meta["files"] = files
    meta["preset_id"] = codec.SCENE_PRESETS.index(preset_name)
    return meta


def delete_scene(root, name):
    if not scene_name_valid(name):
        raise ValueError("invalid scene name %r" % (name,))
    directory = os.path.join(os.path.abspath(root), name)
    if not os.path.isdir(directory):
        raise FileNotFoundError("scene %r does not exist" % name)
    files = sorted(os.listdir(directory))
    shutil.rmtree(directory)
    # If the deleted scene was the Continue target, clear it (the game's
    # save_last_scene() also ignores a missing scene, this keeps the root
    # tidy for v2sl).
    last_path = os.path.join(os.path.abspath(root), "last.txt")
    try:
        with open(last_path, "r") as f:
            last = f.read().strip()
        if last == name:
            with open(last_path, "w") as f:
                f.write("")
    except OSError:
        pass
    return {"name": name, "removed_files": len(files), "directory": directory}


def rename_scene(root, old_name, new_name):
    if not scene_name_valid(old_name) or not scene_name_valid(new_name):
        raise ValueError("invalid scene name")
    root = os.path.abspath(root)
    old_dir = os.path.join(root, old_name)
    new_dir = os.path.join(root, new_name)
    if not os.path.isdir(old_dir):
        raise FileNotFoundError("scene %r does not exist" % old_name)
    if os.path.exists(new_dir):
        raise FileExistsError("scene %r already exists" % new_name)
    meta = codec.read_meta(os.path.join(old_dir, "meta.bin"))
    if meta is None:
        raise ValueError("scene %r has no valid meta.bin" % old_name)
    os.rename(old_dir, new_dir)
    meta["name"] = new_name
    codec.write_meta(os.path.join(new_dir, "meta.bin"), meta)
    last_path = os.path.join(root, "last.txt")
    try:
        with open(last_path, "r") as f:
            last = f.read().strip()
        if last == old_name:
            with open(last_path, "w") as f:
                f.write(new_name + "\n")
    except OSError:
        pass
    meta["directory"] = new_dir
    return meta


def set_scene_preset(root, name, preset):
    if not scene_name_valid(name):
        raise ValueError("invalid scene name %r" % (name,))
    preset_name = normalize_preset(preset)
    path = scene_meta_path(root, name)
    meta = codec.read_meta(path)
    if meta is None:
        raise FileNotFoundError("scene %r does not exist" % name)
    meta["preset"] = preset_name
    meta["preset_id"] = codec.SCENE_PRESETS.index(preset_name)
    codec.write_meta(path, meta)
    return meta


def game_process_running():
    # Best-effort check for a running voxelRT2 process.
    # -> None or a short description of the process found.
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    me = os.getpid()
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == me:
            continue
        try:
            with open("/proc/%d/comm" % pid, "r") as f:
                comm = f.read().strip()
        except OSError:
            continue
        if comm.startswith("voxelrt"):
            return "%s (pid %d)" % (comm, pid)
    return None


def list_scenes(root):
    # -> list of dicts, newest first (the order the game's menu uses)
    out = []
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        if name.startswith("."):
            continue
        directory = os.path.join(root, name)
        if not os.path.isdir(directory):
            continue
        meta = codec.read_meta(os.path.join(directory, "meta.bin"))
        if meta is None:
            continue
        meta["directory"] = directory
        out.append(meta)
    out.sort(key=lambda m: m.get("lastOpened", 0), reverse=True)
    return out


def last_scene(root):
    try:
        with open(os.path.join(root, "last.txt"), "r") as f:
            name = f.read().strip()
    except OSError:
        return None
    return name or None

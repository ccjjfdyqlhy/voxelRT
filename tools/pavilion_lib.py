# tools/pavilion_lib.py - small builder helpers on top of v2sl.
#
# Collects large-block and small-voxel edits in memory, then writes them to
# the scene journal in one batch (one fsync, one record set).
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2sl import discovery, scene as sc, constants as C, codec

Q = C.MAT_QUARTZ
G = C.MAT_GOLD
EMPTY = C.MAT_EMPTY


class Build:
    def __init__(self, scene_name="2"):
        self.scene = sc.Scene(discovery.find_saves_root(), scene_name)
        self.V = {}   # large (x,y,z) -> mat
        self.S = {}   # small (sx,sy,sz) -> mat

    # -------- primitives
    def L(self, x, y, z, m):
        self.V[(int(x), int(y), int(z))] = m

    def S1(self, sx, sy, sz, m):
        self.S[(int(sx), int(sy), int(sz))] = m

    def block(self, x0, y0, z0, x1, y1, z1, m):
        for x in range(int(x0), int(x1) + 1):
            for y in range(int(y0), int(y1) + 1):
                for z in range(int(z0), int(z1) + 1):
                    self.V[(x, y, z)] = m

    def shell(self, x0, y0, z0, x1, y1, z1, m):
        for x in range(int(x0), int(x1) + 1):
            for y in range(int(y0), int(y1) + 1):
                for z in range(int(z0), int(z1) + 1):
                    if x in (x0, x1) or y in (y0, y1) or z in (z0, z1):
                        self.V[(x, y, z)] = m

    # ---- small-voxel helpers (absolute small coords)
    def sbox(self, sx0, sy0, sz0, sx1, sy1, sz1, m):
        for x in range(sx0, sx1 + 1):
            for y in range(sy0, sy1 + 1):
                for z in range(sz0, sz1 + 1):
                    self.S[(x, y, z)] = m

    def scentre(self, x0, y0, z0, x1, y1, z1, m):
        # fill a large block's small grid and clear it again, touching only 'm' cells
        for cx in range(x0, x1 + 1):
            for cy in range(y0, y1 + 1):
                for cz in range(z0, z1 + 1):
                    self.S1(cx * 8, cy * 8, cz * 8, m)  # placeholder; replaced by apply()

    def sfill_cells(self, cells, m):
        for (cx, cy, cz) in cells:
            for oy in range(8):
                for oz in range(8):
                    for ox in range(8):
                        self.S[(cx * 8 + ox, cy * 8 + oy, cz * 8 + oz)] = m

    # -------- apply
    def apply(self, force=False):
        # A small voxel cannot live inside a solid large block, so: any large
        # cell that receives small edits must itself be empty. Emit the large
        # records first (they reset the cell), then the small ones.
        recs = []
        for (x, y, z), m in self.V.items():
            recs.append(codec.encode_record(C.REC_LARGE, x=x, y=y, z=z, mat=m))
        for (x, y, z), m in self.S.items():
            recs.append(codec.encode_record(C.REC_SMALL, x=x, y=y, z=z, mat=m))
        out = self.scene.append_records(recs, force=force)
        out["large"] = len(self.V)
        out["small"] = len(self.S)
        return out

    # -------- preview
    def slice_xy(self, z, x0, x1, y0, y1, small=False):
        g = {"#": "Q", "G": "G", "+": "+", ".": "."}
        names = {Q: "#", G: "G", EMPTY: "."}
        rows = []
        for y in reversed(range(y0, y1 + 1)):
            r = ""
            for x in range(x0, x1 + 1):
                k = (x, y, z)
                r += names.get(self.V.get(k, -1), "?")
            rows.append("y=%3d %s" % (y, r))
        return "\n".join(rows)

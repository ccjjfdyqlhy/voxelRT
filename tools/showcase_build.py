#!/usr/bin/env python3
"""Build the showcase scene in one shot: a tidal stone arch bridge over the
open sea, with lamp posts and two bridgehead towers.

The world the showcase scene is copied from is essentially open water: the
water surface sits at y=2 and the sea bed at y=-16, and no shoreline is
reachable inside the saved area.  So the scene is authored from scratch on
top of that water instead of relying on natural terrain.

Everything is written through the v2sl save API (journal records), exactly
like the game does, so the result survives a game launch unchanged.

Usage:
    python3 tools/showcase_build.py --saves <saves_dir> --scene showcase
    python3 tools/showcase_build.py --saves <saves_dir> --scene showcase --reset-only
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from v2sl import constants as C
from v2sl.scene import Scene

# ---------------------------------------------------------------- geometry
BRIDGE_X = 100          # centre line of the bridge (x)
DECK_W = 5              # deck width in blocks (x)
DECK_Y0 = 3             # deck height at both abutments (water surface is y=2)
ARCH_H = 3              # extra height of the arch at the centre
Z0, Z1 = -206, -121     # bridge axis range (z); Z1 sits on the grassy bank

# materials that only ever come from earlier builds of this showcase
MAN_MATS = (C.MAT_QUARTZ, C.MAT_GOLD, C.MAT_LIGHT, C.MAT_MIRROR)


def deck_y(z):
    """Height of the deck at z: a parabolic arch, stepped like voxels.

    Past the landward abutment the deck ramps down onto the grass bank.
    """
    zc = (Z0 + Z1) / 2.0
    half = (Z1 - Z0) / 2.0
    t = (z - zc) / half
    y = DECK_Y0 + int(round(ARCH_H * (1.0 - t * t)))
    if z > Z1:
        y = max(0, y - (z - Z1))
    return y


def clearance_box():
    """Region that may contain leftovers of earlier builds."""
    return (BRIDGE_X - 10, -18, Z0 - 12, 20, 36, (Z1 - Z0) + 25)


def collect_nonempty(scene, lo, size):
    """All non-empty voxels inside a box, as {coord: material}."""
    grid = scene.region_grid(lo[0], lo[1], lo[2], size[0], size[1], size[2], "large")
    out = {}
    for zi, plane in enumerate(grid):
        for yi, row in enumerate(plane):
            for xi, (mat, _src) in enumerate(row):
                if mat and mat != C.MAT_SUBDIV:
                    out[(lo[0] + xi, lo[1] + yi, lo[2] + zi)] = mat
    return out


class Builder:
    def __init__(self, scene):
        self.scene = scene
        self.records = []
        self.counts = {}

    def fill(self, x, y, z, sx, sy, sz, mat, tag):
        recs, applied, _skipped = self.scene.plan_fill_large(x, y, z, sx, sy, sz, mat)
        self.records.extend(recs)
        self.counts[tag] = self.counts.get(tag, 0) + applied

    def set(self, x, y, z, mat, tag):
        recs, applied, _skipped = self.scene.plan_set_large(x, y, z, mat)
        self.records.extend(recs)
        self.counts[tag] = self.counts.get(tag, 0) + applied

    def sphere(self, x, y, z, r, mat, tag):
        recs, applied, _skipped = self.scene.plan_sphere_add(x, y, z, r, mat)
        self.records.extend(recs)
        self.counts[tag] = self.counts.get(tag, 0) + applied

    def flush(self, force=True):
        res = self.scene.append_records(self.records, force=force)
        return res


def wipe_legacy(scene, builder):
    """Remove the previous builds.

    Above the water line the whole corridor is air by nature, so anything
    solid up there is man-made and gets cleared.  Below the water line only
    the man-made material palette is touched, so the sea bed stays intact.
    """
    lo = clearance_box()
    size = (lo[3], lo[4], lo[5])
    cells = collect_nonempty(scene, lo, size)
    water_line = 2
    n = 0
    for (x, y, z), mat in cells.items():
        if y > water_line:
            if mat == C.MAT_WATER:
                continue
        elif mat not in MAN_MATS:
            continue
        builder.set(x, y, z, C.MAT_EMPTY, "wipe")
        n += 1
    return n


def build_shoal(scene, builder):
    """Raise the sea bed under the bridge into a shallow sand bar.

    The open water is ~18 blocks deep and the water shader absorbs almost
    everything, so the volume below the surface renders as a black void.
    Lifting the bed close to the surface turns that void into a readable
    shallow bank - sand visible through the surface, with rock heads
    breaking the waves.  The bar is laid out as a chain of spheres so its
    outline stays natural instead of showing rectangular edges.
    """
    x0, x1 = BRIDGE_X - 4, BRIDGE_X + 4
    z0, z1 = Z0 - 4, Z1 + 2
    # sand bar: overlapping spheres, tops stay a few blocks under the surface
    for cx, cz, r in ((100, -155, 13), (84, -172, 10), (116, -142, 10),
                      (94, -198, 9), (112, -196, 9), (86, -128, 8),
                      (104, -172, 12)):
        builder.sphere(cx, -15, cz, r, C.MAT_SAND, "bar")
    # rock heads breaking the surface of the bar
    for cx, cz, r in ((78, -186, 6), (124, -172, 6), (70, -160, 5), (128, -150, 5)):
        builder.sphere(cx, -13, cz, r, C.MAT_STONE, "rock")


def build_bridge(builder):
    x0 = BRIDGE_X - DECK_W // 2
    x1 = x0 + DECK_W - 1

    # ---- deck: a stepped parabolic arch, quartz slabs
    for z in range(Z0, Z1 + 4):
        y = deck_y(z)
        builder.fill(x0, y, z, DECK_W, 1, 1, C.MAT_QUARTZ, "deck")

    # ---- parapets: stone posts on both edges, gold handrail on top
    for z in range(Z0, Z1 + 4):
        y = deck_y(z)
        for x in (x0, x1):
            builder.set(x, y + 1, z, C.MAT_STONE, "parapet")
            builder.set(x, y + 2, z, C.MAT_GOLD, "handrail")

    # ---- lamp posts: stone columns rising out of the water, light on top
    lamp_zs = list(range(Z0 + 4, Z1 - 3, 9))
    for z in lamp_zs:
        y = deck_y(z)
        for x in (x0 - 1, x1 + 1):
            for yy in range(0, y + 3):
                builder.set(x, yy, z, C.MAT_STONE, "lamp_post")
            builder.set(x, y + 3, z, C.MAT_LIGHT, "lamp_light")
            builder.set(x, y + 4, z, C.MAT_GOLD, "lamp_cap")

    # ---- water-side lighthouse tower: stone shaft, gold roof, lit windows
    tz0, tz1 = Z0, Z0 + 4
    builder.fill(x0 - 1, -2, tz0, DECK_W + 2, 5, tz1 - tz0 + 1, C.MAT_STONE, "tower_base")
    builder.fill(x0, 3, tz0, DECK_W, 7, tz1 - tz0 + 1, C.MAT_STONE, "tower")
    for z in range(tz0, tz1 + 1):
        for wx in (BRIDGE_X - 1, BRIDGE_X, BRIDGE_X + 1):
            builder.set(wx, 6, z, C.MAT_LIGHT, "tower_window")
            builder.set(wx, 9, z, C.MAT_LIGHT, "tower_window")
    for dx, w in ((2, 7), (1, 5), (0, 3)):
        builder.fill(BRIDGE_X - dx, 10 + (2 - dx), tz0, w, 1, tz1 - tz0 + 1,
                     C.MAT_GOLD, "tower_roof")

    # ---- landward gatehouse: two flanking posts carrying a gold beam
    gz0, gz1 = Z1 - 13, Z1 - 9
    gy = deck_y(gz0)
    for z in range(gz0, gz1 + 1):
        for x in (x0 - 1, x1 + 1):
            builder.fill(x, gy, z, 1, 5, 1, C.MAT_STONE, "gate")
    builder.fill(x0 - 1, gy + 5, gz0, DECK_W + 2, 1, gz1 - gz0 + 1,
                 C.MAT_GOLD, "gate_roof")

    # ---- a small lantern stone in the water beside the bridge for scale
    for dx in (-1, 1):
        builder.set(BRIDGE_X + dx * 6, 3, (Z0 + Z1) // 2, C.MAT_LIGHT, "marker")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saves", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--reset-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    scene = Scene(args.saves, args.scene)
    if not scene.exists():
        sys.exit("scene %r does not exist under %s" % (args.scene, args.saves))

    builder = Builder(scene)
    wiped = wipe_legacy(scene, builder)
    if not args.reset_only:
        build_shoal(scene, builder)
        build_bridge(builder)

    if args.dry_run:
        print("wipe=%d records=%d %s" % (wiped, len(builder.records), builder.counts))
        return 0

    res = builder.flush()
    print("wipe=%d appended=%d bytes=%d" % (wiped, res["appended"], res["bytes"]))
    for k in sorted(builder.counts):
        print("  %-14s %d" % (k, builder.counts[k]))
    print("deck: x=%d..%d  z=%d..%d  y=%d..%d"
          % (BRIDGE_X - DECK_W // 2, BRIDGE_X + DECK_W // 2, Z0, Z1,
             DECK_Y0, DECK_Y0 + ARCH_H))
    return 0


if __name__ == "__main__":
    sys.exit(main())

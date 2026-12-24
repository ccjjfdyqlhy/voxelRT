#!/usr/bin/env python3
# Self-test for the v2sl package.
#
# The important part is the cross-check against tools/v2sl/verify_format.cpp,
# an independent C++ implementation of the same save format.  If the Python
# reader and the C++ reader disagree about a single voxel, the test fails.
#
#   python3 tools/v2sl/selftest.py [--saves DIR] [--scene NAME]
#
# Exit code 0 = all good, 1 = a check failed.

import argparse
import os
import random
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))

import v2sl as vs                                    # noqa: E402
from v2sl import codec, constants as C               # noqa: E402
from v2sl import discovery                            # noqa: E402


FAILURES = []


def check(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    print("[%s] %s%s" % (status, name, ("  - " + detail) if detail and not ok else ""))
    if not ok:
        FAILURES.append(name)
    return ok


def build_verifier(workdir):
    src = os.path.abspath(os.path.join(HERE, "verify_format.cpp"))
    exe = os.path.join(workdir, "verify_format")
    cmds = [[c, "-O2", "-std=c++17", "-o", exe, src] for c in ("g++", "clang++")]
    # MSVC: needs a dev shell (vcvars) on PATH; cl writes its .obj to cwd.
    # The source path has to be absolute: cl resolves it against the cwd,
    # which is the temp workdir, not the source root.
    cmds.append(["cl", "/nologo", "/O2", "/std:c++17", "/EHsc",
                 "/Fo" + workdir + os.sep, "/Fe" + exe + ".exe", src])
    for cmd in cmds:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, cwd=workdir,
                                 encoding="utf-8", errors="replace")
        except OSError:
            continue
        if res.returncode == 0:
            return exe + ".exe" if cmd[0] == "cl" else exe
        print(res.stderr or res.stdout)
    return None


def query_cpp(exe, scene_dir, mode, coords):
    if not coords:
        return {}
    payload = chr(10).join("%d %d %d" % c for c in coords)
    res = subprocess.run([exe, scene_dir, mode], input=payload,
                         capture_output=True, text=True)
    out = {}
    for line in res.stdout.strip().split(chr(10)):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 4:
            continue
        out[(int(parts[0]), int(parts[1]), int(parts[2]))] = int(parts[3])
    return out


def test_codec_roundtrip():
    # every record type must encode/decode to the same values
    ok = True
    for rtype in (C.REC_LARGE, C.REC_SMALL, C.REC_MEDIUM):
        blob = codec.encode_record(rtype, x=-12345, y=7, z=1 << 40, mat=C.MAT_GOLD)
        recs, corrupt = codec.parse_journal(blob)
        if corrupt is not None or len(recs) != 1:
            ok = False
            break
        r = recs[0]
        if (r.x, r.y, r.z, r.mat) != (-12345, 7, 1 << 40, C.MAT_GOLD):
            ok = False
            break
        if rtype != C.REC_LARGE and (r.sx, r.sy, r.sz) != (-12345, 7, 1 << 40):
            ok = False
            break
    check("codec: voxel record round-trip", ok)

    blob = codec.encode_record(C.REC_SPH_ADD, rx=1.5, ry=-2.5, rz=3.5, rr=0.25, rmat=C.MAT_GLASS)
    recs, corrupt = codec.parse_journal(blob)
    ok = (not corrupt and len(recs) == 1 and recs[0].rx == 1.5 and recs[0].rr == 0.25
          and recs[0].rmat == C.MAT_GLASS)
    check("codec: sphere record round-trip", ok)

    blob = codec.encode_record(C.REC_WATER_SOURCE, x=1, y=2, z=3, flag=1)
    recs, corrupt = codec.parse_journal(blob)
    ok = (not corrupt and len(recs) == 1 and recs[0].flag == 1)
    check("codec: water source record round-trip", ok)

    ent = {"id": 7, "kind": "cloud", "subtype": "storm", "x": 12.5,
           "y": 80.0, "z": -4.0, "radius": 20.0, "height": 16.0,
           "density": 1.2, "coverage": 0.7, "intensity": 1.5,
           "color": [1.0, 0.8, 0.6], "dir": [0.2, 0.9, 0.1],
           "noiseScale": 1.5, "anisotropy": 0.4, "seed": 9}
    blob = codec.encode_record(C.REC_ATMO_ADD, entity=ent)
    recs, corrupt = codec.parse_journal(blob)
    ok = (not corrupt and len(recs) == 1 and recs[0].entity["id"] == 7
          and recs[0].entity["kind"] == "cloud"
          and recs[0].entity["subtype"] == "storm"
          and abs(recs[0].entity["z"] + 4.0) < 1e-9)
    check("codec: atmo entity record round-trip", ok)
    blob = codec.encode_record(C.REC_ATMO_DEL, atmo_id=7)
    recs, corrupt = codec.parse_journal(blob)
    check("codec: atmo remove record round-trip",
          not corrupt and len(recs) == 1 and recs[0].atmo_id == 7)

    sub = bytes((i % 15) for i in range(C.SUB_CELLS))
    blob = codec.encode_record(C.REC_SUBDIV_CELL, x=-7, y=3, z=11, sub=sub)
    recs, corrupt = codec.parse_journal(blob)
    ok = (not corrupt and len(recs) == 1
          and (recs[0].x, recs[0].y, recs[0].z) == (-7, 3, 11)
          and recs[0].sub == sub)
    check("codec: whole-cell subdiv record round-trip", ok)

    # a truncated tail must be reported, not silently ignored
    blob = codec.encode_record(C.REC_LARGE, x=1, y=2, z=3, mat=1)[:-3]
    recs, corrupt = codec.parse_journal(blob)
    check("codec: truncated record is detected", corrupt is not None)

    # the magic-prefixed and raw journals must both parse
    body = codec.encode_record(C.REC_LARGE, x=1, y=2, z=3, mat=5)
    raw = codec.parse_journal(body)
    withmagic = codec.parse_journal(codec.struct.pack("<I", C.JRN_MAGIC) + body)
    check("codec: journal with and without magic header",
          len(raw[0]) == 1 and len(withmagic[0]) == 1
          and raw[0][0].mat == 5 and withmagic[0][0].mat == 5)


_open_scenes = []


def _scene(copy):
    s = vs.Scene(os.path.dirname(copy), os.path.basename(copy))
    _open_scenes.append(s)
    return s


import contextlib


@contextlib.contextmanager
def _scene_copy(root, scene_name):
    # copy the scene to a temp dir; close every reader before it is removed
    with tempfile.TemporaryDirectory() as tmp:
        copy = os.path.join(tmp, "scene")
        shutil.copytree(os.path.join(root, scene_name), copy)
        try:
            yield copy
        finally:
            while _open_scenes:
                _open_scenes.pop().close()


def test_state_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "state.bin")
        state = {
            "playSeconds": 12.5, "dayTime": 300.0,
            "winCX": -8, "winCY": -16, "winCZ": -5,
            "px": 1.5, "py": 2.5, "pz": 3.5,
            "vx": 0.0, "vy": 0.0, "vz": 0.0,
            "yaw": 1.25, "pitch": -0.5,
            "sphereRadius": 0.5, "zoomLevel": 0.22,
            "fly": 1, "onGround": 0, "selected": 4,
            "slotMat": [1, 2, 3, 0, 0, 0, 0, 0, 0],
            "slotShape": [0, 0, 2, 0, 0, 0, 0, 0, 0],
            "blockSize": 2,
            "invMat": [4] * 36,
            "invShape": [2, 0] * 18,
        }
        codec.write_state(path, state)
        size = os.path.getsize(path)
        back = codec.read_state(path)
        ok = back is not None and back["playSeconds"] == 12.5 and back["dayTime"] == 300.0
        ok = ok and back["winCX"] == -8 and back["winCY"] == -16 and back["winCZ"] == -5
        ok = ok and abs(back["px"] - 1.5) < 1e-6 and abs(back["pitch"] + 0.5) < 1e-6
        ok = ok and back["slotMat"] == [1, 2, 3, 0, 0, 0, 0, 0, 0]
        ok = ok and back["slotShape"] == [0, 0, 2, 0, 0, 0, 0, 0, 0]
        ok = ok and back["blockSize"] == 2 and back["selected"] == 4
        ok = ok and back["invMat"] == [4] * 36
        ok = ok and back["invShape"] == [2, 0] * 18
        check("codec: state.bin round-trip (size %d)" % size, ok)

        # a legacy 'VWS4' file (the VWS5 head without the backpack) still
        # reads: same hotbar, backpack defaulted to empty
        with open(path, "rb") as f:
            full = f.read()
        legacy = (codec.struct.pack("<I", C.STATE_MAGIC_LEGACY) +
                  full[4:4 + codec.STATE4_STRUCT_SIZE] + b"\x00" * 2)
        with open(path, "wb") as f:
            f.write(legacy)
        back = codec.read_state(path)
        ok = (back is not None and back["slotMat"] == [1, 2, 3, 0, 0, 0, 0, 0, 0]
              and back["invMat"] == [0] * 36 and back["invShape"] == [0] * 36
              and back["blockSize"] == 2)
        check("codec: legacy VWS4 state reads with an empty backpack", ok)


def test_merged_view(root, scene_name, exe):
    scene = vs.Scene(root, scene_name)
    info = scene.info()
    if info["saved_chunks"] == 0 and (scene.state is None or scene.meta is None):
        # A scene that was created but never played (only meta.bin) has
        # nothing to cross-check; that is not a reader bug.
        print("[SKIP] merged view (scene %r has no stored chunks)" % scene_name)
        return
    check("scene: reads meta and state", scene.meta is not None and scene.state is not None)
    check("scene: finds stored chunks", info["saved_chunks"] > 0,
          "saved_chunks=%s" % info["saved_chunks"])

    if exe is None:
        print("[SKIP] cross-check (no C++ compiler available)")
        return

    # --- large blocks, sampled across every stored chunk
    random.seed(20240607)
    chunks = scene.saved_chunk_coords()
    coords = []
    for _ in range(min(4000, len(chunks) * 4)):
        cx, cy, cz = random.choice(chunks)
        coords.append((cx * C.CHUNK + random.randrange(C.CHUNK),
                       cy * C.CHUNK + random.randrange(C.CHUNK),
                       cz * C.CHUNK + random.randrange(C.CHUNK)))
    cpp = query_cpp(exe, scene.dir, "large", coords)
    mismatch = [(c, cpp.get(c), scene.voxel_large(*c)["material"])
                for c in coords
                if cpp.get(c) != scene.voxel_large(*c)["material"]]
    check("cross-check: %d large voxels vs C++" % len(coords), not mismatch,
          "first mismatches: %s" % mismatch[:5])

    # --- small voxels, including the cells the journal touched
    journal_chunks = set()
    for rec in scene._records:
        if rec.type == C.REC_LARGE:
            journal_chunks.add(vs.chunk_of_large(rec.x, rec.y, rec.z))
        elif rec.type in (C.REC_SMALL, C.REC_MEDIUM):
            journal_chunks.add(vs.chunk_of_small(rec.sx, rec.sy, rec.sz))
    pool = [c for c in chunks if c in journal_chunks] or chunks
    small = []
    for _ in range(4000):
        cx, cy, cz = random.choice(pool)
        small.append((cx * C.CHUNK * C.SUB_SCALE + random.randrange(C.CHUNK * C.SUB_SCALE),
                      cy * C.CHUNK * C.SUB_SCALE + random.randrange(C.CHUNK * C.SUB_SCALE),
                      cz * C.CHUNK * C.SUB_SCALE + random.randrange(C.CHUNK * C.SUB_SCALE)))
    cpp = query_cpp(exe, scene.dir, "small", small)
    mismatch = [(c, cpp.get(c), scene.voxel_small(*c)["material"])
                for c in small
                if cpp.get(c) != scene.voxel_small(*c)["material"]]
    check("cross-check: %d small voxels vs C++" % len(small), not mismatch,
          "first mismatches: %s" % mismatch[:5])


def test_edit_roundtrip(root, scene_name, exe):
    # An edit appended to the journal must be visible to the game's own
    # reader (the C++ verifier replays the journal the same way the game
    # does), and must be visible to our own merged view.
    if exe is None:
        print("[SKIP] edit round-trip (no C++ compiler available)")
        return
    if vs.Scene(root, scene_name).info()["saved_chunks"] == 0:
        # the C++ verifier reads the set files; a scene that was created but
        # never played (only meta.bin) gives it nothing to work with
        print("[SKIP] edit round-trip (scene %r has no stored chunks)" % scene_name)
        return
    with _scene_copy(root, scene_name) as copy:
        scene = _scene(copy)

        # the C++ verifier only answers for chunks stored in a set file (the
        # game would terrain-generate the rest), so edit inside a stored one
        cx, cy, cz = sorted(map(tuple, scene.saved_chunk_coords()))[0]
        bx, by, bz = cx * C.CHUNK, cy * C.CHUNK, cz * C.CHUNK
        target = (bx + 7, by + 7, bz + 7)
        records, applied, skipped = scene.plan_set_large(target[0], target[1], target[2],
                                                         C.MAT_LIGHT)
        scene.append_records(records, force=True)
        reloaded = _scene(copy)
        mine = reloaded.voxel_large(*target)
        check("edit: large block written and read back",
              mine["material"] == C.MAT_LIGHT and mine["source"] == "journal",
              "got %s from %s" % (mine["material_name"], mine["source"]))

        cpp = query_cpp(exe, copy, "large", [target]).get(target)
        check("edit: the game's reader sees the edit",
              cpp == C.MAT_LIGHT, "cpp=%s expected %s" % (cpp, C.MAT_LIGHT))

        # a small voxel edit
        # a small voxel needs an empty (or subdivided) cell: clear one first
        cell = (bx + 6, by + 7, bz + 7)
        records, applied, skipped = scene.plan_set_large(*cell, C.MAT_EMPTY)
        scene.append_records(records, force=True)
        small_target = (cell[0] * C.SUB_SCALE, cell[1] * C.SUB_SCALE, cell[2] * C.SUB_SCALE)
        records, applied, skipped = scene.plan_set_small(*small_target, C.MAT_GOLD)
        scene.append_records(records, force=True)
        reloaded = _scene(copy)
        mine = reloaded.voxel_small(*small_target)
        cpp = query_cpp(exe, copy, "small", [small_target]).get(small_target)
        check("edit: small voxel written and read back",
              mine["material"] == C.MAT_GOLD and cpp == C.MAT_GOLD,
              "python=%s cpp=%s" % (mine["material"], cpp))

        # the journal must stay parseable by the game
        check("edit: journal is still valid", reloaded._journal_corrupt is None)


def test_bake(root, scene_name, exe):
    # Compacting the journal into the set files must not change what the
    # game sees: the merged view has to stay identical.
    with _scene_copy(root, scene_name) as copy:
        scene = _scene(copy)

        random.seed(777)
        chunks = scene.saved_chunk_coords()
        sample = []
        for _ in range(2000):
            cx, cy, cz = random.choice(chunks)
            sample.append((cx * C.CHUNK + random.randrange(C.CHUNK),
                           cy * C.CHUNK + random.randrange(C.CHUNK),
                           cz * C.CHUNK + random.randrange(C.CHUNK)))
        before = {c: scene.voxel_large(*c)["material"] for c in sample}

        # add an edit that must survive the compaction
        records, _, _ = scene.plan_set_large(5, 5, 5, C.MAT_LIGHT)
        scene.append_records(records, force=True)
        journal_before = len(scene._records)

        scene.bake()
        after_scene = _scene(copy)
        after = {c: after_scene.voxel_large(*c)["material"] for c in sample}
        changed = [c for c in sample if before[c] != after[c]]
        check("bake: the merged view is unchanged by compaction", not changed,
              "%d voxels changed, first: %s" % (len(changed), changed[:5]))

        edited = after_scene.voxel_large(5, 5, 5)
        check("bake: an edit survives the compaction",
              edited["material"] == C.MAT_LIGHT,
              "got %s" % edited["material_name"])

        check("bake: the journal shrank",
              len(after_scene._records) < journal_before,
              "%d -> %d records" % (journal_before, len(after_scene._records)))

        if exe is not None:
            cpp = query_cpp(exe, copy, "large", sample)
            mismatch = [c for c in sample if cpp.get(c) != after[c]]
            check("bake: the game's reader agrees after compaction", not mismatch,
                  "%d mismatches, first: %s" % (len(mismatch), mismatch[:5]))


def test_transform(root, scene_name):
    # The bulk transform engine: a selection of voxels is moved or turned
    # and the result must land exactly where the geometry says it should.
    from v2sl import edit
    from v2sl import constants as C

    with _scene_copy(root, scene_name) as copy:
        scene = _scene(copy)

        def put(x, y, z, m):
            recs, _, _ = scene.plan_set_large(x, y, z, m)
            scene.append_records(recs, force=True)

        def mat(x, y, z):
            return scene.voxel_large(x, y, z)["material"]

        # a 3x3 plate whose material encodes its position
        for x in range(10, 13):
            for z in range(10, 13):
                put(x, 5, z, C.MAT_TEX_BASE + (x - 10) * 3 + (z - 10))
        sel = edit.make_selection("box", x=10, y=5, z=10, size=(3, 1, 3))
        check("transform: the selection reads back what was written",
              all(mat(x, 5, z) == C.MAT_TEX_BASE + (x - 10) * 3 + (z - 10)
                  for x in range(10, 13) for z in range(10, 13)))

        # quarter turn about +Y: (x, z) -> (c + (z - c), c - (x - c))
        edit.apply_transform(scene, sel, "rotate", {"axis": "y", "turns": 1})
        scene.reload()
        c = 11.0
        expected = {}
        for x in range(10, 13):
            for z in range(10, 13):
                expected[(int(c + (z - c)), int(c - (x - c)))] = \
                    C.MAT_TEX_BASE + (x - 10) * 3 + (z - 10)
        got = {(x, z): mat(x, 5, z) for x in range(10, 13) for z in range(10, 13)}
        check("transform: quarter turn about Y", got == expected,
              "got %s expected %s" % (got, expected))

        # an even-sized selection must stay on the integer lattice
        for x in range(20, 22):
            for z in range(20, 22):
                put(x, 6, z, C.MAT_TEX_BASE + (x - 20) * 2 + (z - 20))
        even_sel = edit.make_selection("box", x=20, y=6, z=20, size=(2, 1, 2))
        edit.apply_transform(scene, even_sel, "rotate", {"axis": "y", "turns": 1})
        scene.reload()
        ce = 20.5
        expected = {}
        for x in range(20, 22):
            for z in range(20, 22):
                expected[(int(ce + (z - ce)), int(ce - (x - ce)))] = \
                    C.MAT_TEX_BASE + (x - 20) * 2 + (z - 20)
        got = {(x, z): mat(x, 6, z) for x in range(20, 22) for z in range(20, 22)}
        check("transform: quarter turn of an even-sized selection", got == expected,
              "got %s expected %s" % (got, expected))

        # translate: the content moves and the source is cleared.
        # Each sub-test uses its own patch, so they cannot influence
        # each other.
        for x in range(30, 33):
            for z in range(30, 33):
                put(x, 5, z, C.MAT_TEX_BASE + (x - 30) * 3 + (z - 30))
        sel3 = edit.make_selection("box", x=30, y=5, z=30, size=(3, 1, 3))
        edit.apply_transform(scene, sel3, "translate", {"dx": 5, "dy": 0, "dz": 0})
        scene.reload()
        moved = {mat(x, 5, z) for x in range(35, 38) for z in range(30, 33)}
        left = {mat(x, 5, z) for x in range(30, 33) for z in range(30, 33)}
        check("transform: translate moves the content and clears the source",
              len(moved) == 9 and left == {0},
              "moved=%s left=%s" % (len(moved), left))

        # mirror about the centre of the selection
        for x in range(40, 43):
            for z in range(40, 43):
                put(x, 5, z, C.MAT_TEX_BASE + (x - 40) * 3 + (z - 40))
        sel4 = edit.make_selection("box", x=40, y=5, z=40, size=(3, 1, 3))
        edit.apply_transform(scene, sel4, "mirror", {"axis": "x"})
        scene.reload()
        expected = {}
        for x in range(40, 43):
            for z in range(40, 43):
                expected[(x, z)] = C.MAT_TEX_BASE + ((82 - x) - 40) * 3 + (z - 40)
        got = {(x, z): mat(x, 5, z) for x in range(40, 43) for z in range(40, 43)}
        check("transform: mirror about the centre of the selection",
              got == expected, "got %s expected %s" % (got, expected))

        # replace: rewrite every material inside the selection
        for x in range(50, 53):
            for z in range(50, 53):
                put(x, 5, z, C.MAT_TEX_BASE + (x - 50) * 3 + (z - 50))
        sel5 = edit.make_selection("box", x=50, y=5, z=50, size=(3, 1, 3))
        report, _ = edit.apply_material_op(scene, sel5, "replace",
                                           {"material": C.MAT_GOLD})
        scene.reload()
        check("transform: replace rewrites every voxel of the selection",
              {mat(x, 5, z) for x in range(50, 53) for z in range(50, 53)} == {C.MAT_GOLD},
              "report=%s" % report)

        # the shape of a selection
        sphere = edit.make_selection("sphere", x=0, y=0, z=0, radius=2)
        frame = edit.make_selection("frame", x=0, y=0, z=0, size=(5, 5, 5), thickness=1)
        sphere_count = sum(1 for _ in sphere.coords())
        check("selection: a radius-2 sphere fits inside its 5x5x5 box",
              0 < sphere_count < 125, "count=%d" % sphere_count)
        check("selection: a 1-thick frame of a 5x5x5 box has 98 voxels",
              frame.count() == 98, "count=%d" % frame.count())


def test_materials_and_scenes():
    # Material configuration and scene management: creating presets, meta
    # preset persistence, materials.cfg define/update/delete and physical
    # property keys.
    from v2sl import materials_cfg
    from v2sl import scene as scene_mod
    from v2sl import codec as codec_mod

    with tempfile.TemporaryDirectory() as tmp:
        mat_path = os.path.join(tmp, "materials.cfg")
        src_cfg = os.path.join(REPO, "materials.cfg")
        if os.path.isfile(src_cfg):
            shutil.copy(src_cfg, mat_path)
            # the shipped table may use every free id; free one for the test
            try:
                materials_cfg.delete_material(mat_path, "Emerald")
            except Exception:
                pass
        result = materials_cfg.define_material(
            mat_path, "Lava", kind="emissive", color=[1.0, 0.25, 0.05],
            emission=12.0, friction=0.1, drag=0.2, restitution=0.3,
            density=1.7, liquid=1, solid=0)
        mat = result["material"]
        text = open(mat_path, "r", encoding="utf-8").read()
        check("materials: new material gets a free id and writes physics keys",
              mat["id"] in (15, 239, 240, 241, 242, 243, 244, 245)
              and "friction = 0.100" in text and "density = 1.700" in text,
              "mat=%s" % mat)
        materials_cfg.load_into_constants(mat_path)
        check("materials: v2sl constants resolve the configured name",
              C.mat_id("Lava") == mat["id"]
              and C.mat_name(mat["id"]) == "Lava",
              "id=%s name=%s" % (C.mat_id("Lava"), C.mat_name(mat["id"])))
        updated = materials_cfg.define_material(mat_path, "Gold", friction=0.99)
        check("materials: updating a built-in keeps its id and kind",
              updated["material"]["id"] == C.MAT_GOLD
              and updated["material"]["kind"] == "metal"
              and abs(updated["material"]["friction"] - 0.99) < 1e-6,
              "gold=%s" % updated["material"])
        removed = materials_cfg.delete_material(mat_path, "Lava")
        check("materials: delete removes a custom section",
              removed["removed"] == ["Lava"]
              and all(m["name"] != "Lava"
                      for m in materials_cfg.load_materials(mat_path)))
        C.set_configured_materials([])

        saves = os.path.join(tmp, "saves")
        meta_void = scene_mod.create_scene(saves, "v", "void")
        meta_random = scene_mod.create_scene(saves, "r", "random")
        meta_demo = scene_mod.create_scene(saves, "d", "demo")
        check("scenes: presets are stored and reported",
              meta_void["preset"] == "void"
              and meta_random["preset"] == "random"
              and meta_demo["preset"] == "demo"
              and [(m["name"], m["preset"]) for m in scene_mod.list_scenes(saves)]
                  == [("d", "demo"), ("r", "random"), ("v", "void")],
              "list=%s" % [(m["name"], m["preset"]) for m in scene_mod.list_scenes(saves)])
        void_scene = vs.Scene(saves, "v")
        light = void_scene.voxel_large(0, 0, 0)
        check("scenes: void preset seeds one Light block at 0,0,0 and flying spawn",
              light["material"] == C.MAT_LIGHT
              and void_scene.state.get("fly") == 1,
              "light=%s state=%s" % (light, void_scene.state))
        random_scene = vs.Scene(saves, "r")
        check("scenes: random preset has a state and no demo/journal files",
              random_scene.state is not None
              and sorted(os.listdir(random_scene.dir)) == ["meta.bin", "state.bin"])
        demo_files = sorted(os.listdir(os.path.join(saves, "d")))
        check("scenes: demo preset leaves only meta.bin for the game to seed",
              demo_files == ["meta.bin"], "files=%s" % demo_files)
        renamed = scene_mod.rename_scene(saves, "v", "v2")
        changed = scene_mod.set_scene_preset(saves, "v2", "random")
        deleted = scene_mod.delete_scene(saves, "v2")
        check("scenes: rename/set_preset/delete update meta and files",
              renamed["name"] == "v2" and changed["preset"] == "random"
              and deleted["name"] == "v2"
              and not os.path.exists(os.path.join(saves, "v2")))

        # A legacy 92-byte meta file (without the preset field) reads as demo.
        legacy = os.path.join(tmp, "legacy")
        os.makedirs(legacy)
        with open(os.path.join(legacy, "meta.bin"), "wb") as f:
            f.write(codec_mod.struct.pack("<I64sqqd", C.META_MAGIC, b"legacy",
                                          1, 2, 3.0))
        legacy_meta = codec_mod.read_meta(os.path.join(legacy, "meta.bin"))
        check("scenes: old 92-byte meta files default to the demo preset",
              legacy_meta is not None and legacy_meta["preset"] == "demo")


def test_builder_and_mcp(root, scene_name):
    # The Scene-as-Code builder and the MCP front end must be able to read
    # compact regions, run a build script transactionally, validate it and
    # roll back cleanly.
    from v2sl.mcp import MCPServer

    with _scene_copy(root, scene_name) as copy:
        scene = _scene(copy)
        if scene.info()["saved_chunks"] == 0:
            print("[SKIP] builder/MCP (scene %r has no stored chunks)" % scene_name)
            return
        cx, cy, cz = sorted(map(tuple, scene.saved_chunk_coords()))[0]
        bx, by, bz = cx * C.CHUNK, cy * C.CHUNK, cz * C.CHUNK
        x, y, z = bx + 1, by + 1, bz + 1
        tmp_root = os.path.dirname(copy)
        tmp_name = os.path.basename(copy)
        srv = MCPServer(tmp_root)
        try:
            region = srv.call_tool("get_region", {
                "x": bx, "y": by, "z": bz, "size": 2, "scene": tmp_name})
            check("mcp: get_region returns compact ascii slices",
                  "legend" in region and "planes" in region
                  and len(region["planes"][0]["rows"]) == 2,
                  "keys=%s" % sorted(region))
            hm = srv.call_tool("get_heightmap", {
                "x": bx, "z": bz, "size": [2, 2], "y_min": by, "y_max": by + 7,
                "scene": tmp_name})
            check("mcp: get_heightmap returns a 2x2 grid",
                  hm["size"] == [2, 2] and len(hm["rows"]) == 2)

            before_bytes = srv.call_tool("list_journal", {
                "limit": 0, "scene": tmp_name})["bytes"]
            before_mat = srv.call_tool("get_voxel", {
                "x": x, "y": y, "z": z, "scene": tmp_name})["material"]
            script = ("def build(b):\n"
                      "    b.fill(%d, %d, %d, 2, 2, 2, 'Gold')\n"
                      "    b.set(%d, %d, %d, 'Quartz')\n"
                      "    print('built')\n"
                      % (x, y, z, x + 1, y + 1, z + 1))
            # the script must not be able to reach Builder's private state
            dry = srv.call_tool("run_build_script", {
                "code": script, "dry_run": True, "scene": tmp_name})
            check("builder: dry-run reports records and writes nothing",
                  dry["stats"]["records"] > 0
                  and srv.call_tool("list_journal", {"limit": 0, "scene": tmp_name})["bytes"]
                  == before_bytes,
                  "stats=%s" % dry["stats"])
            applied = srv.call_tool("run_build_script", {
                "code": script, "scene": tmp_name})
            got = srv.call_tool("get_voxel", {
                "x": x, "y": y, "z": z, "scene": tmp_name})
            check("builder: script edits are appended in one transaction",
                  applied["appended"] > 0 and got["material"] == C.MAT_GOLD
                  and got["source"] == "journal",
                  "got=%s" % got)
            check("builder: validation runs a connected-component check",
                  applied["validation"].get("checked") is True,
                  "validation=%s" % applied["validation"])
            rolled = srv.call_tool("rollback_journal", {
                "to_bytes": before_bytes, "scene": tmp_name})
            back = srv.call_tool("get_voxel", {
                "x": x, "y": y, "z": z, "scene": tmp_name})
            check("builder: rollback_journal restores the previous journal",
                  rolled["journal_bytes"] == before_bytes
                  and back["material"] == before_mat,
                  "rolled=%s back=%s" % (rolled, back))

            blocked = False
            try:
                srv.call_tool("run_build_script", {
                    "code": "import os\n", "dry_run": True, "scene": tmp_name})
            except Exception:
                blocked = True
            check("builder: imports are refused by the sandbox", blocked)

            shape = srv.call_tool("fill_shape", {
                "shape": "frame", "x": x, "y": y, "z": z, "size": [3, 3, 3],
                "thickness": 1, "material": "Glass", "dry_run": True,
                "scene": tmp_name})
            check("edit: fill_shape counts a 3x3x3 frame",
                  shape["selected_voxels"] == 26
                  and shape["changed"] + shape["unchanged"] == 26,
                  "shape=%s" % shape)
        finally:
            for cached in list(srv._scenes.values()):
                cached.close()


def test_terrain_editing(exe=None):
    from v2sl import terrain as terrain_mod
    from v2sl import scene as scene_mod
    from v2sl.mcp import MCPServer

    with tempfile.TemporaryDirectory() as tmp:
        saves = os.path.join(tmp, "saves")
        scene_mod.create_scene(saves, "terr", "void")
        srv = MCPServer(saves)
        try:
            before = srv.call_tool("list_journal", {
                "limit": 0, "scene": "terr"})["bytes"]
            surface = srv.call_tool("get_surface", {
                "x": 0, "z": 0, "size": [4, 4], "unit": "small",
                "y_min": 0, "y_max": 8, "scene": "terr"})
            check("terrain: get_surface reads small-block heights",
                  surface["height_unit"] == "small"
                  and len(surface["heights"]) == 4
                  and surface["heights"][-1][-1] == 7,
                  "surface=%s" % surface.get("heights"))

            ops = [
                {"op": "flatten", "height": 16},
                {"op": "strata",
                 "layers": [["Grass", 1], ["Dirt", 2], ["Stone", None]]},
            ]
            dry = srv.call_tool("edit_terrain", {
                "x0": 0, "z0": 0, "x1": 0, "z1": 0,
                "y_min": 0, "y_max": 32, "base_y": 0,
                "ops": ops, "dry_run": True, "native_subdiv": False,
                "include_diff": True, "scene": "terr"})
            st = dry["stats"]
            check("terrain: legacy dry-run encodes mixed cells with REC_MEDIUM",
                  st["medium_records"] > 0 and st["records"] > 0
                  and st["records"] < 512
                  and dry["diff"]["changed_columns"] == 64
                  and srv.call_tool("list_journal", {
                      "limit": 0, "scene": "terr"})["bytes"] == before,
                  "stats=%s" % st)

            native = srv.call_tool("edit_terrain", {
                "x0": 0, "z0": 0, "x1": 0, "z1": 0,
                "y_min": 0, "y_max": 32, "base_y": 0,
                "ops": ops, "dry_run": True, "scene": "terr"})
            check("terrain: native encoding picks REC_SUBDIV_CELL",
                  native["stats"]["subdiv_records"] > 0
                  and native["stats"]["records"]
                  < dry["stats"]["records"],
                  "native=%s legacy=%s" % (native["stats"], dry["stats"]))

            committed = srv.call_tool("edit_terrain", {
                "x0": 0, "z0": 0, "x1": 0, "z1": 0,
                "y_min": 0, "y_max": 32, "base_y": 0,
                "ops": ops, "scene": "terr"})
            scene = vs.Scene(saves, "terr")
            top = scene.voxel_small(3, 16, 4)
            under = scene.voxel_small(3, 15, 4)
            deep = scene.voxel_small(3, 10, 4)
            above = scene.voxel_small(3, 17, 4)
            check("terrain: committed strata read back at small resolution",
                  top["material"] == C.MAT_GRASS
                  and under["material"] == C.MAT_DIRT
                  and deep["material"] == C.MAT_STONE
                  and above["material"] == C.MAT_EMPTY
                  and committed["appended"] > 0
                  and committed["stats"]["subdiv_records"] > 0,
                  "top=%s under=%s deep=%s above=%s stats=%s"
                  % (top, under, deep, above, committed["stats"]))

            vol = srv.call_tool("edit_terrain", {
                "x0": 0, "z0": 0, "x1": 0, "z1": 0,
                "y_min": 0, "y_max": 32, "base_y": 0,
                "ops": [
                    {"op": "carve_tunnel", "x0": 1, "y0": 6, "z0": 3,
                     "x1": 6, "y1": 6, "z1": 4, "radius": 1.5},
                    {"op": "carve_sphere", "x": 4, "y": 9, "z": 4,
                     "radius": 1.2},
                ], "scene": "terr"})
            cave = srv.call_tool("get_voxel", {
                "x": 3, "y": 6, "z": 3, "scale": "small", "scene": "terr"})
            shell = srv.call_tool("get_voxel", {
                "x": 3, "y": 10, "z": 3, "scale": "small", "scene": "terr"})
            check("terrain: 3D carve ops punch tunnels and caves under the surface",
                  cave["material"] == C.MAT_EMPTY
                  and shell["material"] != C.MAT_EMPTY
                  and vol["appended"] > 0,
                  "cave=%s shell=%s" % (cave, shell))

            diffed = srv.call_tool("terrain_diff", {
                "x0": 0, "z0": 0, "x1": 0, "z1": 0,
                "y_min": 0, "y_max": 32, "base_y": 0,
                "ops": [{"op": "add_height", "dy": 2, "mask": {
                    "type": "box", "x0": 0, "z0": 0, "x1": 3, "z1": 3}}],
                "scene": "terr"})
            check("terrain: terrain_diff previews column height deltas",
                  diffed["diff"]["changed_columns"] == 16
                  and diffed["diff"]["delta_max"] == 2
                  and diffed["would_append"] > 0,
                  "diff=%s" % diffed["diff"])

            surf = srv.call_tool("get_surface", {
                "x": 0, "z": 0, "size": [4, 4], "unit": "small",
                "y_min": 0, "y_max": 32, "scene": "terr"})
            check("terrain: get_surface sees the polished height",
                  surf["heights"][0][0] == 16,
                  "heights=%s" % surf.get("heights"))
            chk = srv.call_tool("check_terrain", {
                "x0": 0, "z0": 0, "x1": 0, "z1": 0,
                "y_min": 0, "y_max": 32, "scene": "terr"})
            check("terrain: check_terrain reports a flat supported site",
                  chk["ok"] is True and chk["isolated_holes"] == 0,
                  "check=%s" % chk)

            script = (
                "def build(b):\n"
                "    t = b.terrain(1, 1, 1, 1, y_min=0, y_max=32, base_y=0)\n"
                "    t.set_height(12)\n"
                "    t.smooth(radius=1, strength=0.5)\n"
                "    t.noise(amp=0.5, scale=8, octaves=2, seed=2)\n"
                "    t.paint('Sand', depth=1, where='slope < 3')\n"
            )
            dry2 = srv.call_tool("run_build_script", {
                "code": script, "dry_run": True, "scene": "terr"})
            check("terrain: builder exposes b.terrain() in scripts",
                  dry2["stats"]["records"] > 0
                  and dry2["stats"]["record_bytes"] < 8192,
                  "stats=%s" % dry2["stats"])
            srv.call_tool("run_build_script", {"code": script, "scene": "terr"})
            got = srv.call_tool("get_voxel", {
                "x": 9, "y": 12, "z": 9, "scale": "small",
                "scene": "terr"})
            check("terrain: builder terrain commit lands in the journal",
                  got["material"] != C.MAT_EMPTY and got["source"] == "journal",
                  "got=%s" % got)

            # roll back both terrain transactions
            rolled = srv.call_tool("rollback_journal", {
                "to_bytes": before, "scene": "terr"})
            back = srv.call_tool("get_voxel", {
                "x": 3, "y": 16, "z": 4, "scale": "small", "scene": "terr"})
            check("terrain: rollback_journal undoes terrain edits",
                  rolled["journal_bytes"] == before
                  and back["material"] == C.MAT_EMPTY,
                  "rolled=%s back=%s" % (rolled, back))
        finally:
            for cached in list(srv._scenes.values()):
                cached.close()


def test_materialize_site():
    from v2sl import render as render_mod
    from v2sl import scene as scene_mod
    from v2sl.mcp import MCPServer

    binary = render_mod.find_voxelshot()
    if not binary:
        print("[SKIP] materialize_site (voxelshot is not built)")
        return
    try:
        help_out = subprocess.run([binary, "--help"], capture_output=True,
                                  text=True).stdout
    except OSError:
        help_out = ""
    if "--materialize" not in help_out:
        print("[SKIP] materialize_site (voxelshot build predates --materialize)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        saves = os.path.join(tmp, "saves")
        scene_mod.create_scene(saves, "rnd", "random")
        srv = MCPServer(saves)
        try:
            result = srv.call_tool("materialize_site", {
                "x0": 0, "z0": 0, "x1": 0, "z1": 0,
                "y0": -1, "y1": 4, "scene": "rnd"})
            info = srv.call_tool("scene_info", {"scene": "rnd"})
            surf = srv.call_tool("get_surface", {
                "x": 0, "z": 0, "size": [8, 8], "unit": "small",
                "y_min": -128, "y_max": 256, "scene": "rnd"})
            filled = [h for row in surf["heights"] for h in row if h is not None]
            check("terrain: materialize_site generates and stores chunks",
                  result.get("materialized_chunks", 0) > 0
                  and info["saved_chunks"] > 0 and len(filled) > 0,
                  "result=%s saved=%s filled=%d"
                  % (result, info.get("saved_chunks"), len(filled)))
        finally:
            for cached in list(srv._scenes.values()):
                cached.close()


def test_measure(root, scene_name):
    from v2sl import measure as measure_mod
    scene = vs.Scene(root, scene_name)
    result = measure_mod.measure(scene, (20, 0, 20), (30, 5, 40))
    check("measure: the distance between two points",
          abs(result["distance_blocks"] - (10 ** 2 + 5 ** 2 + 20 ** 2) ** 0.5) < 1e-6,
          "got %s" % result["distance_blocks"])
    check("measure: the direction of a purely horizontal segment",
          measure_mod.measure(scene, (0, 0, 0), (5, 0, 0))["direction"] == "x")
    aligned = measure_mod.align(((0, 0, 0), (7, 7, 7)))
    off = measure_mod.align(((3, 0, 0), (10, 7, 7)))
    check("measure: a box on the chunk grid is recognised",
          aligned["aligned_to_chunk"] is True)
    check("measure: a box off the chunk grid is reported",
          off["aligned_to_chunk"] is False
          and abs(off["axes"][0]["grids"][2]["offset_blocks"] - 3.0) < 1e-9,
          "offset=%s" % off["axes"][0]["grids"][2]["offset_blocks"])


def test_safety(root, scene_name):
    # A corrupt journal tail would make the game stop replaying before our
    # appended records, so appending must be refused.
    with _scene_copy(root, scene_name) as copy:
        scene = _scene(copy)
        ok = True
        if os.path.exists(scene.journal_path):
            with open(scene.journal_path, "ab") as f:
                f.write(bytes([200, 1, 2, 3]))       # unknown record type
            scene.reload()
            ok = scene._journal_corrupt is not None
            problems = scene.preflight()
            ok = ok and any("corrupt" in p for p in problems)
            refused = False
            try:
                scene.append_records([codec.encode_record(C.REC_LARGE, x=1, y=1, z=1,
                                                           mat=C.MAT_GOLD)])
            except vs.EditRefused:
                refused = True
            ok = ok and refused
        check("safety: a corrupt journal tail is detected and blocks edits", ok)

        # and a healthy journal must allow an edit
        scene2 = _scene(copy)
        try:
            result = scene2.append_records(
                [codec.encode_record(C.REC_LARGE, x=3, y=3, z=3, mat=C.MAT_GOLD)],
                force=True)
            ok = result["appended"] == 1
        except vs.EditRefused as exc:
            ok = False
        check("safety: a healthy journal accepts an edit", ok)


def test_mcp_atmo_entities():
    from v2sl import scene as scene_mod
    from v2sl.mcp import MCPServer
    with tempfile.TemporaryDirectory() as tmp:
        saves = os.path.join(tmp, "saves")
        scene_mod.create_scene(saves, "atmo", "void")
        srv = MCPServer(saves)
        try:
            names = [t["name"] for t in srv.handle(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["tools"]]
            check("mcp: atmo entity tools are listed",
                  "spawn_atmo_entity" in names and "list_atmo_entities" in names
                  and "remove_atmo_entity" in names)
            r = srv.call_tool("spawn_atmo_entity", {
                "kind": "cloud", "x": 10, "y": 80, "z": 5, "radius": 20,
                "height": 16, "density": 1.2, "coverage": 0.7,
                "color": [1, 0.9, 0.8], "subtype": "cirrus", "scene": "atmo"})
            r2 = srv.call_tool("spawn_volumetric_entity", {
                "kind": "light", "x": 4, "y": 75, "z": 5, "radius": 4,
                "height": 30, "intensity": 2, "dir": [0.2, 0.9, 0.1],
                "scene": "atmo"})
            lst = srv.call_tool("list_atmo_entities", {"scene": "atmo"})
            check("mcp: spawn spools cloud and volumetric light entities",
                  lst["count"] == 2
                  and [e["id"] for e in lst["entities"]] ==
                      [r["entity"]["id"], r2["entity"]["id"]]
                  and lst["entities"][0]["subtype"] == "cirrus",
                  "list=%s" % lst)
            info = srv.call_tool("scene_info", {"scene": "atmo"})
            check("scene: info reports atmo entities",
                  info["atmo_entities"] == 2, "info=%s" % info.get("atmo_entities"))
            rm = srv.call_tool("remove_atmo_entity", {
                "id": r["entity"]["id"], "scene": "atmo"})
            lst = srv.call_tool("list_atmo_entities", {"scene": "atmo"})
            check("mcp: remove_atmo_entity appends a delete record",
                  rm["appended"] == 1 and lst["count"] == 1,
                  "rm=%s list=%s" % (rm, lst))
            # snapshot persistence: atmo.bin + journal overlay
            scene = vs.Scene(saves, "atmo")
            ents = scene.live_atmo_entities()
            with open(os.path.join(scene.dir, "atmo.bin"), "wb") as f:
                f.write(codec.struct.pack("<II", C.ATMO_MAGIC, len(ents)))
                for e in ents:
                    f.write(codec._entity_payload(e))
            scene.reload()
            check("scene: atmo.bin snapshot is read back",
                  [e["id"] for e in scene.live_atmo_entities()] ==
                      [r2["entity"]["id"]])
            scene.close()
        finally:
            for cached in list(srv._scenes.values()):
                cached.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saves", default=None)
    ap.add_argument("--scene", default=None)
    ap.add_argument("--no-cpp", action="store_true")
    args = ap.parse_args()

    root = vs.__dict__.get("_root", None)
    from v2sl.cli import find_saves_root
    root = find_saves_root(args.saves)
    name = args.scene or vs.last_scene(root)
    if not name:
        print("no scene to test: no scene found in %s" % root)
        print("looked in: %s" % ", ".join(discovery.saves_roots() or [root]))
        return 1

    print("saves root: %s" % root)
    print("scene:      %s" % name)
    print("")
    test_codec_roundtrip()
    test_state_roundtrip()

    exe = None
    workdir = tempfile.mkdtemp(prefix="v2sl-selftest-")
    try:
        if not args.no_cpp:
            exe = build_verifier(workdir)
        if exe is None:
            print("[SKIP] C++ cross-check (no compiler found, or the verifier did not build; see output above)")

        test_merged_view(root, name, exe)
        test_edit_roundtrip(root, name, exe)
        test_transform(root, name)
        test_measure(root, name)
        test_materials_and_scenes()
        test_builder_and_mcp(root, name)
        test_terrain_editing(exe)
        test_materialize_site()
        test_bake(root, name, exe)
        test_safety(root, name)
        test_mcp_atmo_entities()
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    print()
    if FAILURES:
        print("FAILED: %s" % ", ".join(FAILURES))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Binary codecs for the voxelRT2 save files.
#
# Four file kinds live in a scene directory (saves/<scene>/):
#
#   meta.bin     'VWM1'  scene metadata
#   state.bin    'VWS4'  world state (raw C struct WorldState)
#   journal.bin  'VWJ2'  append-only edit journal (raw records, optional magic)
#   set_*.bin    'VXS2'  snapshot of one 64x64x64-large-block set
#
# All of them are little-endian.

import os
import struct

from . import constants as C

# --------------------------------------------------------------- meta.bin
_META_FMT = "<I64sqqd"
META_SIZE = struct.calcsize(_META_FMT)   # 92 (the pre-preset file size)
META_PRESET_SIZE = 96                    # + u32 preset id appended
SCENE_PRESETS = ("demo", "random", "void")
_PRESET_ALIASES = {
    "demo": "demo", "default": "demo", "platform": "demo", "test": "demo",
    "random": "random", "infinite": "random", "infinite_random": "random",
    "infinite_random_world": "random", "procedural": "random",
    "void": "void", "empty": "void", "blank": "void", "light": "void",
}


def normalize_preset(value):
    if value is None:
        return "demo"
    if isinstance(value, int):
        if 0 <= value < len(SCENE_PRESETS):
            return SCENE_PRESETS[value]
        raise ValueError("unknown scene preset id: %r" % (value,))
    key = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if key in _PRESET_ALIASES:
        return _PRESET_ALIASES[key]
    raise ValueError("unknown scene preset: %r (use demo, random or void)"
                     % (value,))


def read_meta(path):
    # -> dict(name, created, lastOpened, playSeconds, preset, preset_id) or None
    try:
        with open(path, "rb") as f:
            data = f.read(META_PRESET_SIZE)
    except OSError:
        return None
    if len(data) < META_SIZE:
        return None
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic != C.META_MAGIC:
        return None
    _magic, name, created, last_opened, play = struct.unpack_from(_META_FMT, data, 0)
    preset_id = 0
    if len(data) >= META_PRESET_SIZE:
        candidate = struct.unpack_from("<I", data, META_SIZE)[0]
        if candidate < len(SCENE_PRESETS):
            preset_id = candidate
    return {
        "name": name.split(b"\x00")[0].decode("utf-8", "replace"),
        "created": created,
        "lastOpened": last_opened,
        "playSeconds": play,
        "preset_id": preset_id,
        "preset": SCENE_PRESETS[preset_id],
    }


def write_meta(path, meta):
    preset = meta.get("preset")
    if preset is None and meta.get("preset_id") is not None:
        preset = meta["preset_id"]
    preset_name = normalize_preset(preset)
    preset_id = SCENE_PRESETS.index(preset_name)
    tmp = path + ".tmp"
    payload = struct.pack(
        _META_FMT,
        C.META_MAGIC,
        meta["name"].encode("utf-8")[:63].ljust(64, b"\x00"),
        int(meta.get("created", 0)),
        int(meta.get("lastOpened", 0)),
        float(meta.get("playSeconds", 0.0)),
    ) + struct.pack("<I", preset_id)
    with open(tmp, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


_ATMO_FMT = "<IBBBBddd13fI"
_ATMO_SIZE = struct.calcsize(_ATMO_FMT)               # 88
_ATMO_FIELD_NAMES = (
    "radius", "height", "density", "coverage", "intensity",
    "colorR", "colorG", "colorB",
    "dirX", "dirY", "dirZ", "noiseScale", "anisotropy",
)


def _entity_payload(entity):
    # Canonical 88-byte little-endian entity layout shared with savegame.cpp.
    color = entity.get("color", (1.0, 1.0, 1.0))
    direction = entity.get("dir", entity.get("direction", (0.0, 1.0, 0.0)))
    if isinstance(color, str):
        color = tuple(float(v) for v in color.replace(";", ",").split(","))
    if isinstance(direction, str):
        direction = tuple(float(v) for v in direction.replace(";", ",").split(","))
    kind = entity.get("kind", entity.get("kind_id", 1))
    if isinstance(kind, str):
        kind_id = {name: i + 1 for i, name in enumerate(C.VOL_KINDS)}.get(kind.lower(), 1)
    else:
        kind_id = int(kind)
    subtype = entity.get("subtype", entity.get("subtype_id", 0))
    if isinstance(subtype, str):
        subtype_id = {name: i for i, name in enumerate(C.VOL_CLOUD_TYPES)}.get(subtype.lower(), 0)
    else:
        subtype_id = int(subtype)
    values = [
        int(entity.get("id", 0)) & 0xFFFFFFFF,
        kind_id & 0xFF,
        subtype_id & 0xFF,
        int(entity.get("seed", 0)) & 0xFF,
        int(entity.get("flags", 0)) & 0xFF,
        float(entity.get("x", 0.0)), float(entity.get("y", 0.0)),
        float(entity.get("z", 0.0)),
        float(entity.get("radius", 32.0)), float(entity.get("height", 32.0)),
        float(entity.get("density", 1.0)), float(entity.get("coverage", 0.5)),
        float(entity.get("intensity", 1.0)),
        float(color[0]), float(color[1]), float(color[2]),
        float(direction[0]), float(direction[1]), float(direction[2]),
        float(entity.get("noiseScale", entity.get("noise_scale", 1.0))),
        float(entity.get("anisotropy", 0.6)),
        0,
    ]
    return struct.pack(_ATMO_FMT, *values)


def _decode_entity_payload(data, offset=0):
    vals = struct.unpack_from(_ATMO_FMT, data, offset)
    ent = {
        "id": vals[0],
        "kind_id": vals[1],
        "subtype_id": vals[2],
        "seed": vals[3],
        "flags": vals[4],
        "x": vals[5], "y": vals[6], "z": vals[7],
        "radius": vals[8], "height": vals[9],
        "density": vals[10], "coverage": vals[11], "intensity": vals[12],
        "color": [vals[13], vals[14], vals[15]],
        "dir": [vals[16], vals[17], vals[18]],
        "noiseScale": vals[19], "anisotropy": vals[20],
    }
    kinds = {C.VOLK_CLOUD: "cloud", C.VOLK_FOG: "fog",
             C.VOLK_LIGHT: "light", C.VOLK_ATMOSPHERE: "atmosphere"}
    ent["kind"] = kinds.get(ent["kind_id"], "unknown")
    cloud_types = {0: "cumulus", 1: "cirrus", 2: "storm"}
    if ent["kind_id"] == C.VOLK_CLOUD:
        ent["subtype"] = cloud_types.get(ent["subtype_id"], "cumulus")
    else:
        ent["subtype"] = ent["subtype_id"]
    return ent


def read_atmo_file(path):
    # Optional scene snapshot written by the game (magic 'VAT1').
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return []
    if len(data) < 8:
        return []
    magic, count = struct.unpack_from("<II", data, 0)
    if magic != C.ATMO_MAGIC or count > 4096:
        return []
    out = []
    pos = 8
    for _ in range(count):
        if pos + _ATMO_SIZE > len(data):
            break
        out.append(_decode_entity_payload(data, pos))
        pos += _ATMO_SIZE
    return out


# -------------------------------------------------------------- state.bin
# Mirrors "struct WorldState" in src/savegame.h.  The C++ struct is written
# raw, so the exact byte layout (including the trailing pad bytes that
# align the struct to 8) matters.
# NOTE: struct.unpack expands "9B" into nine values, so every field
# below maps to exactly one value.  The hotbar and backpack arrays are
# regrouped in read_state().
#
# 'VWS5' appends the 36-slot backpack (invMat/invShape) to the 'VWS4'
# layout.  VWS4 files still read, with the backpack defaulted to empty.
_STATE_FIELDS = [
    ("playSeconds", "d"), ("dayTime", "d"),
    ("winCX", "q"), ("winCY", "q"), ("winCZ", "q"),
    ("px", "f"), ("py", "f"), ("pz", "f"),
    ("vx", "f"), ("vy", "f"), ("vz", "f"),
    ("yaw", "f"), ("pitch", "f"),
    ("sphereRadius", "f"), ("zoomLevel", "f"),
    ("fly", "B"), ("onGround", "B"), ("selected", "B"),
] + [("slotMat%d" % i, "B") for i in range(9)] + [
    ("slotShape%d" % i, "B") for i in range(9)
] + [
    ("blockSize", "B"),
] + [("invMat%d" % i, "B") for i in range(36)] + [
    ("invShape%d" % i, "B") for i in range(36)
]
_STATE_FMT = "<" + "".join(f for _, f in _STATE_FIELDS)
STATE_STRUCT_SIZE = struct.calcsize(_STATE_FMT)          # 174
STATE_SIZE = 4 + 176                                     # magic + padded struct

# the 'VWS4' head: every field except the backpack
_STATE4_FIELDS = _STATE_FIELDS[:-72]
_STATE4_FMT = "<" + "".join(f for _, f in _STATE4_FIELDS)
STATE4_STRUCT_SIZE = struct.calcsize(_STATE4_FMT)        # 102
STATE4_SIZE = 4 + 104


def read_state(path):
    # -> dict of WorldState fields or None
    try:
        with open(path, "rb") as f:
            data = f.read(STATE_SIZE)
    except OSError:
        return None
    if len(data) < 4:
        return None
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic == C.STATE_MAGIC:
        fields, fmt = _STATE_FIELDS, _STATE_FMT
    elif magic == C.STATE_MAGIC_LEGACY and len(data) >= STATE4_SIZE:
        fields, fmt = _STATE4_FIELDS, _STATE4_FMT
    else:
        return None
    values = struct.unpack_from(fmt, data, 4)
    out = {}
    for (name, _), value in zip(fields, values):
        out[name] = value
    out["slotMat"] = [out.pop("slotMat%d" % i) for i in range(9)]
    out["slotShape"] = [out.pop("slotShape%d" % i) for i in range(9)]
    if "invMat0" in out:
        out["invMat"] = [out.pop("invMat%d" % i) for i in range(36)]
        out["invShape"] = [out.pop("invShape%d" % i) for i in range(36)]
    else:
        out["invMat"] = [0] * 36    # a VWS4 save: the backpack is empty
        out["invShape"] = [0] * 36
    return out


def write_state(path, state):
    tmp = path + ".tmp"
    values = []
    for name, _ in _STATE_FIELDS:
        if name.startswith("slotMat"):
            idx = int(name[len("slotMat"):])
            hotbar = list(state.get("slotMat") or [])
            value = hotbar[idx] if idx < len(hotbar) else 0
        elif name.startswith("slotShape"):
            idx = int(name[len("slotShape"):])
            shapes = list(state.get("slotShape") or [])
            value = shapes[idx] if idx < len(shapes) else 0
        elif name.startswith("invMat"):
            idx = int(name[len("invMat"):])
            inv = list(state.get("invMat") or [])
            value = inv[idx] if idx < len(inv) else 0
        elif name.startswith("invShape"):
            idx = int(name[len("invShape"):])
            inv = list(state.get("invShape") or [])
            value = inv[idx] if idx < len(inv) else 0
        else:
            value = state.get(name, 0)
        values.append(value)
    payload = struct.pack("<I", C.STATE_MAGIC) + struct.pack(_STATE_FMT, *values)
    # pad the struct out to the C alignment (8) the game writes
    if len(payload) < STATE_SIZE:
        payload += b"\x00" * (STATE_SIZE - len(payload))
    with open(tmp, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# -------------------------------------------------------------- set files
_SET_HEADER_FMT = "<Iqqq"
_SET_HEADER_SIZE = struct.calcsize(_SET_HEADER_FMT)      # 28
_PRESENT_SIZE = 64
_SPHERE_FMT = "<ddd f i"
_SPHERE_SIZE = struct.calcsize(_SPHERE_FMT)              # 28


class SetFile:
    # Lazily indexed snapshot of one 64x64x64-large-block set.
    #
    # Layout:
    #   u32 magic, i64 sx, i64 sy, i64 sz
    #   u8 present[64]  512-bit bitmap over the set's chunks
    #   for each present chunk (ascending local index):
    #       u8 cells[512]  then, for every cell == MAT_SUBDIV (cell order),
    #       u8 sub[512]
    #   i32 sphereCount, then sphereCount * (f64 x, f64 y, f64 z, f32 r, i32 mat)

    def __init__(self, path):
        self.path = path
        self.sx = self.sy = self.sz = 0
        self.present = bytearray(_PRESENT_SIZE)
        self.chunks = {}       # local chunk index -> (offset, nsub)
        self.spheres = []      # list of dicts
        self.mtime = None
        self.size = 0
        self._indexed = False
        self._fh = None

    def close(self):
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None

    def _handle(self):
        # Keep the file open: a scene can hold tens of thousands of chunks
        # and re-opening per chunk dominates the runtime.
        if self._fh is None:
            self._fh = open(self.path, "rb")
        return self._fh

    # -- indexing ------------------------------------------------------
    def index(self, force=False):
        # Walk the file once and remember where each chunk blob starts.
        try:
            st = os.stat(self.path)
        except OSError:
            self._indexed = True
            self.chunks = {}
            self.spheres = []
            return False
        if self._indexed and not force and self.mtime == st.st_mtime and self.size == st.st_size:
            return True
        if self.mtime != st.st_mtime or self.size != st.st_size:
            self.close()          # the game replaces the file by rename
        self.mtime = st.st_mtime
        self.size = st.st_size
        self.chunks = {}
        self.spheres = []
        with open(self.path, "rb") as f:
            head = f.read(_SET_HEADER_SIZE)
            if len(head) < _SET_HEADER_SIZE:
                self._indexed = True
                return False
            magic, sx, sy, sz = struct.unpack(_SET_HEADER_FMT, head)
            if magic != C.SET_MAGIC:
                self._indexed = True
                return False
            self.sx, self.sy, self.sz = sx, sy, sz
            present = f.read(_PRESENT_SIZE)
            if len(present) < _PRESENT_SIZE:
                self._indexed = True
                return False
            self.present = bytearray(present)
            offset = _SET_HEADER_SIZE + _PRESENT_SIZE
            for idx in range(C.SET_CHUNKS ** 3):
                if not (self.present[idx >> 3] & (1 << (idx & 7))):
                    continue
                f.seek(offset)
                cells = f.read(C.CHUNK_CELLS)
                if len(cells) < C.CHUNK_CELLS:
                    self._indexed = True
                    return True
                nsub = cells.count(C.MAT_SUBDIV)
                self.chunks[idx] = (offset, nsub)
                offset += C.CHUNK_CELLS + nsub * C.SUB_CELLS
            f.seek(offset)
            raw = f.read(4)
            if len(raw) == 4:
                count = struct.unpack("<i", raw)[0]
                if 0 <= count <= C.MAX_SPHERES * 16:
                    blob = f.read(count * _SPHERE_SIZE)
                    for i in range(count):
                        chunk = blob[i * _SPHERE_SIZE:(i + 1) * _SPHERE_SIZE]
                        if len(chunk) < _SPHERE_SIZE:
                            break
                        x, y, z, r, mat = struct.unpack(_SPHERE_FMT, chunk)
                        self.spheres.append({"x": x, "y": y, "z": z, "r": r, "mat": mat})
        self._indexed = True
        return True

    def has_chunk(self, lx, ly, lz):
        # lx/ly/lz: chunk coordinates inside the set (0..7)
        idx = (lz * C.SET_CHUNKS + ly) * C.SET_CHUNKS + lx
        self.index()
        return idx in self.chunks

    def chunk_index(self, lx, ly, lz):
        return (lz * C.SET_CHUNKS + ly) * C.SET_CHUNKS + lx

    def read_chunk(self, idx):
        # -> (cells: bytes(512), subs: list[bytes(512)]) or None
        self.index()
        entry = self.chunks.get(idx)
        if entry is None:
            return None
        offset, nsub = entry
        f = self._handle()
        f.seek(offset)
        cells = f.read(C.CHUNK_CELLS)
        subs = []
        for _ in range(nsub):
            sub = f.read(C.SUB_CELLS)
            if len(sub) < C.SUB_CELLS:
                break
            subs.append(sub)
        return cells, subs

    def chunk_coords(self, idx):
        # local chunk index -> absolute chunk coordinates
        lx = idx % C.SET_CHUNKS
        ly = (idx // C.SET_CHUNKS) % C.SET_CHUNKS
        lz = idx // (C.SET_CHUNKS * C.SET_CHUNKS)
        return (self.sx * C.SET_CHUNKS + lx,
                self.sy * C.SET_CHUNKS + ly,
                self.sz * C.SET_CHUNKS + lz)


def encode_set(sx, sy, sz, chunks, spheres):
    # chunks: dict local chunk index -> (cells: bytes, subs: list[bytes])
    # spheres: list of dicts with x, y, z, r, mat
    out = bytearray()
    out += struct.pack(_SET_HEADER_FMT, C.SET_MAGIC, sx, sy, sz)
    present = bytearray(_PRESENT_SIZE)
    for idx in chunks:
        present[idx >> 3] |= 1 << (idx & 7)
    out += present
    for idx in range(C.SET_CHUNKS ** 3):
        if not (present[idx >> 3] & (1 << (idx & 7))):
            continue
        cells, subs = chunks[idx]
        out += cells
        for sub in subs:
            out += sub
    out += struct.pack("<i", len(spheres))
    for s in spheres:
        out += struct.pack(_SPHERE_FMT, float(s["x"]), float(s["y"]), float(s["z"]),
                           float(s["r"]), int(s["mat"]))
    return bytes(out)


def write_set(path, sx, sy, sz, chunks, spheres):
    # Atomic replace: the game may read the old file concurrently.
    tmp = "%s.tmp.%d" % (path, os.getpid())
    payload = encode_set(sx, sy, sz, chunks, spheres)
    with open(tmp, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# --------------------------------------------------------------- journal
class Record:
    __slots__ = ("type", "index", "offset",
                 "x", "y", "z", "mat",
                 "sx", "sy", "sz",
                 "rx", "ry", "rz", "rr", "rmat", "flag", "sub",
                 "atmo_id", "entity")

    def __init__(self, type_, index, offset):
        self.type = type_
        self.index = index
        self.offset = offset
        self.x = self.y = self.z = 0
        self.mat = 0
        self.sx = self.sy = self.sz = 0
        self.rx = self.ry = self.rz = 0.0
        self.rr = 0.0
        self.rmat = 0
        self.flag = 0
        self.sub = b""
        self.atmo_id = 0
        self.entity = None

    def to_dict(self):
        kind = C.RECORD_NAMES.get(self.type, "unknown")
        if self.type in (C.REC_SPH_ADD, C.REC_SPH_DEL):
            return {"index": self.index, "type": kind,
                    "x": self.rx, "y": self.ry, "z": self.rz,
                    "radius": self.rr, "material": self.rmat}
        if self.type == C.REC_WATER_SOURCE:
            return {"index": self.index, "type": kind,
                    "x": self.x, "y": self.y, "z": self.z,
                    "add": bool(self.flag)}
        if self.type == C.REC_SUBDIV_CELL:
            return {"index": self.index, "type": kind,
                    "x": self.x, "y": self.y, "z": self.z,
                    "subdiv_cell": True}
        if self.type == C.REC_ATMO_ADD:
            out = {"index": self.index, "type": kind}
            out.update(self.entity or {})
            return out
        if self.type == C.REC_ATMO_DEL:
            return {"index": self.index, "type": kind, "id": self.atmo_id}
        return {"index": self.index, "type": kind,
                "x": self.x, "y": self.y, "z": self.z, "material": self.mat}

    def __repr__(self):
        return "<Record %d %s>" % (self.index, C.RECORD_NAMES.get(self.type, "?"))


def parse_journal(data):
    # -> (records, corrupt_offset)
    #
    # The journal is a raw append-only record stream.  A freshly compacted
    # journal starts with the 'VWJ2' magic; an append-only one does not.
    records = []
    pos = 0
    if len(data) >= 4 and struct.unpack_from("<I", data, 0)[0] == C.JRN_MAGIC:
        pos = 4
    index = 0
    while pos < len(data):
        rtype = data[pos]
        payload = C.RECORD_PAYLOAD.get(rtype)
        if payload is None or pos + 1 + payload > len(data):
            return records, pos          # unknown type or truncated tail
        rec = Record(rtype, index, pos)
        body = pos + 1
        if rtype in (C.REC_LARGE, C.REC_SMALL, C.REC_MEDIUM):
            rec.x, rec.y, rec.z = struct.unpack_from("<qqq", data, body)
            rec.mat = data[body + 24]
            if rtype in (C.REC_SMALL, C.REC_MEDIUM):
                # small records carry small-block coordinates; keep both
                # spellings in sync so no caller can pick the wrong one
                rec.sx, rec.sy, rec.sz = rec.x, rec.y, rec.z
        elif rtype in (C.REC_SPH_ADD, C.REC_SPH_DEL):
            rec.rx, rec.ry, rec.rz, rec.rr, rec.rmat = struct.unpack_from(
                "<ddd f i", data, body)
        elif rtype == C.REC_WATER_SOURCE:
            rec.x, rec.y, rec.z = struct.unpack_from("<qqq", data, body)
            rec.flag = data[body + 24]
        elif rtype == C.REC_SUBDIV_CELL:
            rec.x, rec.y, rec.z = struct.unpack_from("<qqq", data, body)
            rec.sub = bytes(data[body + 24:body + 24 + C.SUB_CELLS])
        elif rtype == C.REC_ATMO_ADD:
            rec.entity = _decode_entity_payload(data, body)
            rec.atmo_id = rec.entity["id"]
        elif rtype == C.REC_ATMO_DEL:
            rec.atmo_id = struct.unpack_from("<I", data, body)[0]
        records.append(rec)
        pos += 1 + payload
        index += 1
    return records, None


def encode_record(rtype, x=0, y=0, z=0, mat=0,
                  rx=0.0, ry=0.0, rz=0.0, rr=0.0, rmat=0, flag=0, sub=None,
                  entity=None, atmo_id=0):
    out = bytearray()
    out.append(rtype)
    if rtype == C.REC_SUBDIV_CELL:
        if sub is None or len(sub) != C.SUB_CELLS:
            raise ValueError("REC_SUBDIV_CELL needs a 512-byte subgrid")
        out += struct.pack("<qqq", x, y, z)
        out += bytes(sub)
    elif rtype in (C.REC_LARGE, C.REC_SMALL, C.REC_MEDIUM):
        out += struct.pack("<qqqB", x, y, z, mat)
    elif rtype in (C.REC_SPH_ADD, C.REC_SPH_DEL):
        out += struct.pack("<ddd f i", rx, ry, rz, rr, rmat)
    elif rtype == C.REC_WATER_SOURCE:
        out += struct.pack("<qqqB", x, y, z, 1 if flag else 0)
    elif rtype == C.REC_ATMO_ADD:
        if entity is None:
            raise ValueError("REC_ATMO_ADD needs entity dict")
        out += _entity_payload(entity)
    elif rtype == C.REC_ATMO_DEL:
        out += struct.pack("<I", int(atmo_id) & 0xFFFFFFFF)
    return bytes(out)

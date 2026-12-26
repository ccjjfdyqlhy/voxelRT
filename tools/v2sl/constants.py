# On-disk constants of the voxelRT2 save format.
#
# Everything here mirrors src/renderer.h, src/savegame.h and src/savegame.cpp
# of the game.  The values are duplicated (not generated) on purpose: this
# package must be usable without building the C++ game, which needs CUDA.

# ---------------------------------------------------------------- geometry
CHUNK = 8                     # large blocks per chunk edge (cubic chunk)
CHUNK_CELLS = CHUNK ** 3      # 512 large cells per chunk
SET_CHUNKS = 8                # chunks per set edge
SET_LARGE = CHUNK * SET_CHUNKS   # 64 large blocks per set edge
SUB_SCALE = 8                 # small blocks per large-block edge
SUB_CELLS = SUB_SCALE ** 3    # 512 small voxels per subdivided large cell
SMALL_PER_LARGE = SUB_CELLS

# ---------------------------------------------------------------- magics
STATE_MAGIC = 0x35535756         # 'VWS5'  world state (adds the backpack)
STATE_MAGIC_LEGACY = 0x34535756  # 'VWS4'  world state (hotbar only)
SET_MAGIC = 0x32535856        # 'VXS2'  set snapshot
JRN_MAGIC = 0x324A5756        # 'VWJ2'  edit journal
META_MAGIC = 0x314D5756       # 'VWM1'  scene metadata

# ---------------------------------------------------------------- materials
MAT_EMPTY = 0
MAT_QUARTZ = 1
MAT_MIRROR = 2
MAT_GOLD = 3
MAT_GLASS = 4
MAT_ACRYLIC = 5
MAT_LIGHT = 6
MAT_STONE = 7
MAT_DIRT = 8
MAT_PLANT = 9
MAT_SUBDIV = 10               # large cell subdivided into small blocks
MAT_GRASS = 11
MAT_SAND = 12
MAT_SNOW = 13
MAT_WATER = 14
MAT_CLOUD = 229               # built-in pass-through cloud block
MAT_COUNT = 15
MAT_TEX_BASE = 16             # texture materials: 16..228
MAT_TEX_MAX = 228
MAT_TREE_BASE = 230           # tree series (materials.cfg): 230..238
MAT_WOOD = 230
MAT_LEAVES = 231
MAT_SPRUCE_LEAVES = 232
MAT_BIRCH_WOOD = 233
MAT_BIRCH_LEAVES = 234
MAT_JUNGLE_LEAVES = 235
MAT_ACACIA_LEAVES = 236
MAT_PALM_LEAVES = 237
MAT_CACTUS = 238
MAT_NAT_BASE = 246            # natural series (materials.cfg): 246..255
MAT_GRAVEL = 246
MAT_CLAY = 247
MAT_MUD = 248
MAT_SANDSTONE = 249
MAT_LIMESTONE = 250
MAT_GRANITE = 251
MAT_BASALT = 252
MAT_MOSS = 253
MAT_ICE = 254
MAT_PERMAFROST = 255

MATERIAL_NAMES = {
    MAT_EMPTY: "Empty",
    MAT_QUARTZ: "Quartz",
    MAT_MIRROR: "Mirror",
    MAT_GOLD: "Gold",
    MAT_GLASS: "Glass",
    MAT_ACRYLIC: "Acrylic",
    MAT_LIGHT: "Light",
    MAT_STONE: "Stone",
    MAT_DIRT: "Dirt",
    MAT_PLANT: "Plant",
    MAT_SUBDIV: "Subdiv",
    MAT_GRASS: "Grass",
    MAT_SAND: "Sand",
    MAT_SNOW: "Snow",
    MAT_WATER: "Water",
    MAT_CLOUD: "Cloud",
    MAT_GRAVEL: "Gravel",
    MAT_CLAY: "Clay",
    MAT_MUD: "Mud",
    MAT_SANDSTONE: "Sandstone",
    MAT_LIMESTONE: "Limestone",
    MAT_GRANITE: "Granite",
    MAT_BASALT: "Basalt",
    MAT_MOSS: "Moss",
    MAT_ICE: "Ice",
    MAT_PERMAFROST: "Permafrost",
    MAT_WOOD: "Wood",
    MAT_LEAVES: "Leaves",
    MAT_SPRUCE_LEAVES: "SpruceLeaves",
    MAT_BIRCH_WOOD: "BirchWood",
    MAT_BIRCH_LEAVES: "BirchLeaves",
    MAT_JUNGLE_LEAVES: "JungleLeaves",
    MAT_ACACIA_LEAVES: "AcaciaLeaves",
    MAT_PALM_LEAVES: "PalmLeaves",
    MAT_CACTUS: "Cactus",
}

_BASE_MATERIAL_NAMES = dict(MATERIAL_NAMES)


def set_configured_materials(entries):
    # Replace the custom-name layer with the names from materials.cfg.
    # `entries` is an iterable of (material_id, name) pairs; built-ins keep
    # their defaults when the config does not mention them.
    MATERIAL_NAMES.clear()
    MATERIAL_NAMES.update(_BASE_MATERIAL_NAMES)
    for mid, name in entries:
        try:
            mid = int(mid)
        except (TypeError, ValueError):
            continue
        if not (0 <= mid <= 255) or not name:
            continue
        MATERIAL_NAMES[mid] = str(name)


# ---------------------------------------------------------------- journal
REC_LARGE = 0          # one large cell
REC_SMALL = 1          # one small voxel
REC_SPH_ADD = 2        # add a sphere
REC_SPH_DEL = 3        # remove a sphere
REC_MEDIUM = 4         # aligned 4x4x4 small-slot group
REC_WATER_SOURCE = 5   # add/remove a water source
REC_SUBDIV_CELL = 6    # whole subdivided large cell (512-byte subgrid)
REC_ATMO_ADD = 7       # Revelation atmospheric/volumetric entity
REC_ATMO_DEL = 8       # remove entity by id
ATMO_MAGIC = 0x31544156  # 'VAT1' scene entity snapshot

VOLK_CLOUD = 1
VOLK_FOG = 2
VOLK_LIGHT = 3
VOLK_ATMOSPHERE = 4
VOL_KINDS = ("cloud", "fog", "light", "atmosphere")
VOL_CLOUD_TYPES = ("cumulus", "cirrus", "storm")

RECORD_NAMES = {
    REC_LARGE: "large",
    REC_SMALL: "small",
    REC_SPH_ADD: "sphere_add",
    REC_SPH_DEL: "sphere_del",
    REC_MEDIUM: "medium",
    REC_WATER_SOURCE: "water_source",
    REC_SUBDIV_CELL: "subdiv_cell",
    REC_ATMO_ADD: "atmo_add",
    REC_ATMO_DEL: "atmo_del",
}

# payload size in bytes of each record type (type byte excluded)
RECORD_PAYLOAD = {
    REC_LARGE: 25,         # i64 x, i64 y, i64 z, u8 mat
    REC_SMALL: 25,
    REC_MEDIUM: 25,
    REC_SPH_ADD: 32,       # f64 x, f64 y, f64 z, f32 r, i32 mat
    REC_SPH_DEL: 32,
    REC_WATER_SOURCE: 25,  # i64 x, i64 y, i64 z, u8 add
    REC_SUBDIV_CELL: 536,  # i64 cell x, y, z + 512 small-block materials
    REC_ATMO_ADD: 88,      # entity payload (see codec._ATMO_FMT)
    REC_ATMO_DEL: 4,       # u32 id
}

# ---------------------------------------------------------------- limits
MAX_SPHERES = 1024
JOURNAL_COMPACT_BYTES = 8 * 1024 * 1024   # game compacts the journal above this

# ---------------------------------------------------------------- placement
BSIZE_SMALL = 0      # one small slot (1/8 block)
BSIZE_MEDIUM = 1     # 4x4x4 small-slot group (half a block)
BSIZE_LARGE = 2      # one full large block


def mat_name(m):
    # Human name of a material id (textures are reported as Texture<N>).
    if m in MATERIAL_NAMES:
        return MATERIAL_NAMES[m]
    if m >= MAT_TEX_BASE:
        return "Texture%d" % (m - MAT_TEX_BASE)
    return "Unknown(%d)" % m


def mat_id(name):
    # Resolve a material name (case-insensitive) to its id, or None.
    if name is None:
        return None
    n = str(name).strip().lower()
    if n in ("empty", "air", "none", "void"):
        return MAT_EMPTY
    if n in ("subdiv", "subdivide", "subdivided"):
        return MAT_SUBDIV
    for mid, mname in MATERIAL_NAMES.items():
        if mname.lower() == n:
            return mid
    if n.startswith("texture"):
        try:
            return MAT_TEX_BASE + int(n[len("texture"):])
        except ValueError:
            return None
    if n.startswith("tex"):
        try:
            return MAT_TEX_BASE + int(n[3:])
        except ValueError:
            return None
    try:
        v = int(n, 0)
    except ValueError:
        return None
    if 0 <= v <= 255:
        return v
    return None

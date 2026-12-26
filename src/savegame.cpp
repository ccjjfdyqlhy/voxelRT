#include "savegame.h"
#include "platform.h"   // platPid
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <string>
#include <cstring>
#include <ctime>
#include <chrono>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

// fixed little-endian layout shared with tools/v2sl/codec.py
void volEntityEncode(const VolEntityD& e, uint8_t* out);
bool volEntityDecode(const uint8_t* p, size_t n, VolEntityD& e);

namespace {

const char* SAVE_ROOT = "saves";

const uint32_t STATE_MAGIC = 0x35535756;        // 'VWS5' (adds the backpack)
const uint32_t STATE_MAGIC_LEGACY = 0x34535756; // 'VWS4': loads, backpack empty
constexpr size_t LEGACY_STATE_BYTES = 104;      // sizeof(WorldState) at VWS4
const uint32_t SET_MAGIC   = 0x32535856; // 'VXS2'
const uint32_t SET_FARLOD_TAG = 0x464C4431; // "FLD1": far-LOD proxy section
const uint32_t JRN_MAGIC   = 0x324A5756; // 'VWJ2'
const uint32_t META_MAGIC  = 0x314D5756; // 'VWM1'

enum RecType : uint8_t { REC_LARGE = 0, REC_SMALL = 1, REC_SPH_ADD = 2, REC_SPH_DEL = 3,
                         REC_MEDIUM = 4,     // aligned 4x4x4 small-slot group
                         REC_WATER_SOURCE = 5, // a water source for the fluid
                         REC_SUBDIV_CELL = 6,  // whole 8x8x8 subdivided large cell
                         REC_ATMO_ADD = 7,     // Revelation atmospheric entity
                         REC_ATMO_DEL = 8 };   // remove entity by id
constexpr size_t ATMO_ENTITY_PAYLOAD = 88;
const uint32_t ATMO_MAGIC = 0x31544156; // 'VAT1' scene entity snapshot

const long JOURNAL_COMPACT_BYTES = 8L * 1024 * 1024;

// active scene directory; before any scene is opened this points at an
// empty scratch dir so the menu background world never reads save data
char g_sceneDir[256] = "saves/.menu";
char g_sceneName[64] = "";

std::vector<uint8_t> g_journal;

template <typename T>
void jput(const T& v) {
    const uint8_t* p = (const uint8_t*)&v;
    g_journal.insert(g_journal.end(), p, p + sizeof(T));
}

// These paths are built with std::string and copied with an explicit bound.
// snprintf was doing the same job, but GCC cannot prove the caller's buffer
// is large enough and warns on every call site.
void copyPath(char* out, size_t n, const std::string& p) {
    if (!n) return;
    size_t c = std::min(p.size(), n - 1);
    memcpy(out, p.data(), c);
    out[c] = 0;
}

void scenePath(char* out, size_t n, const char* file) {
    copyPath(out, n, std::string(g_sceneDir) + "/" + file);
}

void setPath(char* out, size_t n, int64_t sx, int64_t sy, int64_t sz) {
    copyPath(out, n, std::string(g_sceneDir) + "/set_" +
                       std::to_string((long long)sx) + "_" +
                       std::to_string((long long)sy) + "_" +
                       std::to_string((long long)sz) + ".bin");
}

void sceneDirPath(char* out, size_t n, const char* name) {
    copyPath(out, n, std::string(SAVE_ROOT) + "/" + name);
}

long fileSize(const char* path) {
    std::error_code ec;
    const auto size = fs::file_size(path, ec);
    if (ec) return -1L;
    return (long)size;
}

inline int64_t floorDivS(int64_t v, int64_t d) {
    return v >= 0 ? v / d : -(((-v) + d - 1) / d);
}

// ------------------------------------------------------------- scene meta
bool writeMetaFile(const char* dir, const SceneMeta& m) {
    char path[320];
    snprintf(path, sizeof(path), "%s/meta.bin", dir);
    FILE* f = fopen(path, "wb");
    if (!f) return false;
    fwrite(&META_MAGIC, 4, 1, f);
    fwrite(m.name, 1, sizeof(m.name), f);
    fwrite(&m.created, 8, 1, f);
    fwrite(&m.lastOpened, 8, 1, f);
    fwrite(&m.playSeconds, 8, 1, f);
    // Appended field: older 92-byte meta files lack it and default to demo.
    uint32_t preset = (uint32_t)m.preset;
    fwrite(&preset, 4, 1, f);
    fclose(f);
    return true;
}

bool readMetaFile(const char* dir, SceneMeta& m) {
    const std::string path = std::string(dir) + "/meta.bin";
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    uint32_t magic = 0;
    bool ok = fread(&magic, 4, 1, f) == 1 && magic == META_MAGIC &&
              fread(m.name, 1, sizeof(m.name), f) == sizeof(m.name) &&
              fread(&m.created, 8, 1, f) == 1 &&
              fread(&m.lastOpened, 8, 1, f) == 1 &&
              fread(&m.playSeconds, 8, 1, f) == 1;
    m.preset = SCENE_PRESET_DEMO;
    if (ok) {
        uint32_t preset = 0;
        if (fread(&preset, 4, 1, f) == 1 && preset < SCENE_PRESET_COUNT)
            m.preset = (uint8_t)preset;
    }
    fclose(f);
    m.name[sizeof(m.name) - 1] = 0;
    return ok;
}

// ------------------------------------------------------------- chunk codec
void serializeChunk(const Chunk& c, std::vector<uint8_t>& out) {
    out.assign(c.cells, c.cells + CHUNK_CELLS);
    for (int i = 0; i < CHUNK_CELLS; ++i) {
        if (c.cells[i] != MAT_SUBDIV) continue;
        int slot = c.subdiv[i];
        if (slot >= 0) {
            const uint8_t* p = &c.sub[(size_t)slot * SUB_CELLS];
            out.insert(out.end(), p, p + SUB_CELLS);
        } else { // corrupted: keep the layout with zeros
            out.insert(out.end(), SUB_CELLS, 0);
        }
    }
}

bool deserializeChunk(Chunk& c, const uint8_t*& p, const uint8_t* end) {
    if (end - p < CHUNK_CELLS) return false;
    c.snapshot=true;
    std::memcpy(c.cells, p, CHUNK_CELLS);
    p += CHUNK_CELLS;
    for (int i = 0; i < CHUNK_CELLS; ++i) {
        if (c.cells[i] != MAT_SUBDIV) continue;
        if (end - p < SUB_CELLS) return false;
        int slot = c.allocSlot();
        std::memcpy(&c.sub[(size_t)slot * SUB_CELLS], p, SUB_CELLS);
        p += SUB_CELLS;
        c.subdiv[i] = slot;
    }
    return true;
}

// ------------------------------------------------------------- set io
// Per set file:
//   u32 magic, i64 sx, i64 sy, i64 sz
//   u8 present[64]  (512-bit bitmap, set-local chunk order lz,ly,lx)
//   for each present chunk (ascending local index):
//     512 bytes large-cell materials; then, for every cell == MAT_SUBDIV
//     (in cell order), 512 bytes of sub-grid data
//   i32 sphereCount, then sphereCount * (f64 x, f64 y, f64 z, f32 r, i32 mat)

struct SetData {
    std::unordered_map<int, std::vector<uint8_t>> blobs; // localIdx -> chunk
    std::vector<SphereD> spheres;
    // far-LOD proxy table (SET_FARLOD_TAG section): the dominant material of
    // each stored chunk, so the distant view can overlay player edits from
    // the save without decompressing the chunks. 512 entries, one per chunk
    // slot; only meaningful for slots whose blob is present.
    std::vector<uint8_t> proxies;
};

// dominant material of a serialized chunk (LIGHT wins, a sparse plant
// sub-grid counts as empty) -- the far-LOD proxy of that chunk
static uint8_t blobProxy(const std::vector<uint8_t>& blob) {
    int counts[256]{}; int best = 0; size_t sub = CHUNK_CELLS;
    for (int j = 0; j < CHUNK_CELLS; ++j) {
        uint8_t m = blob[j];
        if (m == MAT_SUBDIV) {
            int local[256]{}; int representative = 0;
            for (int k = 0; k < SUB_CELLS && sub < blob.size(); ++k) {
                uint8_t sm = blob[sub++];
                if (sm && ++local[sm] > local[representative]) representative = sm;
            }
            m = (uint8_t)representative;
            if (m == MAT_PLANT && local[MAT_PLANT] < SUB_CELLS / 4) m = MAT_EMPTY;
        }
        if (m == MAT_CLOUD) continue;
        if (m == MAT_LIGHT) return MAT_LIGHT;
        if (m && ++counts[m] > counts[best]) best = m;
    }
    return (uint8_t)best;
}

bool readSetFile(int64_t sx, int64_t sy, int64_t sz, SetData& out,const char* directory=nullptr) {
    char path[256];
    if(directory)snprintf(path,sizeof(path),"%s/set_%lld_%lld_%lld.bin",directory,(long long)sx,(long long)sy,(long long)sz);
    else setPath(path, sizeof(path), sx, sy, sz);
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    uint32_t magic = 0;
    int64_t  hx = 0, hy = 0, hz = 0;
    bool ok = fread(&magic, 4, 1, f) == 1 && magic == SET_MAGIC &&
              fread(&hx, 8, 1, f) == 1 && fread(&hy, 8, 1, f) == 1 &&
              fread(&hz, 8, 1, f) == 1 && hx == sx && hy == sy && hz == sz;
    uint8_t present[64] = {};
    if (ok) ok = fread(present, 1, 64, f) == 64;
    if (ok) {
        for (int idx = 0; idx < 512 && ok; ++idx) {
            if (!(present[idx >> 3] & (1 << (idx & 7)))) continue;
            std::vector<uint8_t> raw;
            raw.reserve(CHUNK_CELLS * 2);
            uint8_t buf[SUB_CELLS];
            if (fread(buf, 1, CHUNK_CELLS, f) != CHUNK_CELLS) break;
            raw.insert(raw.end(), buf, buf + CHUNK_CELLS);
            int nsub = 0;
            for (int i = 0; i < CHUNK_CELLS; ++i)
                if (buf[i] == MAT_SUBDIV) ++nsub;
            bool good = true;
            for (int i = 0; i < nsub; ++i) {
                if (fread(buf, 1, SUB_CELLS, f) != SUB_CELLS) { good = false; break; }
                raw.insert(raw.end(), buf, buf + SUB_CELLS);
            }
            if (good) out.blobs[idx] = std::move(raw);
            else break;
        }
    }
    int32_t count = 0;
    if (fread(&count, 4, 1, f) == 1 && count >= 0 && count <= MAX_SPHERES * 16) {
        for (int i = 0; i < count; ++i) {
            SphereD s;
            if (fread(&s.x, 8, 1, f) != 1 || fread(&s.y, 8, 1, f) != 1 ||
                fread(&s.z, 8, 1, f) != 1 || fread(&s.r, 4, 1, f) != 1 ||
                fread(&s.mat, 4, 1, f) != 1) break;
            out.spheres.push_back(s);
        }
    }
    // optional trailing section (saves written before it lack it entirely)
    uint32_t tag = 0;
    if (fread(&tag, 4, 1, f) == 1 && tag == SET_FARLOD_TAG) {
        out.proxies.resize(512);
        if (fread(out.proxies.data(), 1, 512, f) != 512) out.proxies.clear();
    }
    fclose(f);
    return true;
}

// merged rewrite: old file chunks preserved unless the cache has a newer copy
bool writeSetMerged(World& w, int64_t sx, int64_t sy, int64_t sz) {
    SetData data;
    readSetFile(sx, sy, sz, data); // old content (if any)

    // overlay with every cached chunk of this set
    int64_t cx0 = sx * SET_CHUNKS, cy0 = sy * SET_CHUNKS, cz0 = sz * SET_CHUNKS;
    for (int lz = 0; lz < SET_CHUNKS; ++lz)
        for (int ly = 0; ly < SET_CHUNKS; ++ly)
            for (int lx = 0; lx < SET_CHUNKS; ++lx) {
                Chunk* c = w.findChunk(cx0 + lx, cy0 + ly, cz0 + lz);
                if (!c) continue;
                // Pure procedural empty chunks (generated air/sky bands that
                // the player never touched) carry no information: do not
                // write them back. A dirty empty chunk is a deliberate edit
                // and a snapshot empty chunk is already in data.blobs.
                if (c->isEmpty() && !c->dirty) continue;
                serializeChunk(*c, data.blobs[(lz * SET_CHUNKS + ly) * SET_CHUNKS + lx]);
            }

    // spheres: the live list is authoritative (deleted spheres stay deleted)
    double x0 = (double)sx * SET_LARGE, y0 = (double)sy * SET_LARGE,
           z0 = (double)sz * SET_LARGE;
    data.spheres.clear();
    for (const SphereD& s : w.spheres)
        if (s.x >= x0 && s.x < x0 + SET_LARGE && s.y >= y0 &&
            s.y < y0 + SET_LARGE && s.z >= z0 && s.z < z0 + SET_LARGE)
            data.spheres.push_back(s);

    char path[512];
    setPath(path, sizeof(path), sx, sy, sz);
    // A far-LOD worker may read this set concurrently. Write a complete
    // replacement, then atomically expose it without truncating the old one.
    char temporary[576];
    snprintf(temporary,sizeof(temporary),"%s.tmp.%ld",path,platPid());
    FILE* f=fopen(temporary,"wb");
    if(!f)return false;
    fwrite(&SET_MAGIC, 4, 1, f);
    fwrite(&sx, 8, 1, f); fwrite(&sy, 8, 1, f); fwrite(&sz, 8, 1, f);
    uint8_t present[64] = {};
    for (auto& kv : data.blobs) present[kv.first >> 3] |= (uint8_t)(1 << (kv.first & 7));
    fwrite(present, 1, 64, f);
    for (int idx = 0; idx < 512; ++idx) {
        auto it = data.blobs.find(idx);
        if (it == data.blobs.end()) continue;
        fwrite(it->second.data(), 1, it->second.size(), f);
    }
    int32_t count = (int32_t)data.spheres.size();
    fwrite(&count, 4, 1, f);
    for (const SphereD& s : data.spheres) {
        fwrite(&s.x, 8, 1, f); fwrite(&s.y, 8, 1, f); fwrite(&s.z, 8, 1, f);
        fwrite(&s.r, 4, 1, f); fwrite(&s.mat, 4, 1, f);
    }
    // the far-LOD proxy table: computed here so the distant view overlays
    // this set's edits without decompressing the chunks ever again
    uint32_t farlodTag = SET_FARLOD_TAG;
    fwrite(&farlodTag, 4, 1, f);
    uint8_t proxies[512] = {};
    for (auto& kv : data.blobs) proxies[kv.first] = blobProxy(kv.second);
    fwrite(proxies, 1, 512, f);
    bool complete=ferror(f)==0 && fflush(f)==0;
    if(fclose(f)!=0)complete=false;
    if(complete){ std::error_code ec; fs::rename(temporary, path, ec); complete = !ec; }
    if(!complete){ std::error_code ec; fs::remove(temporary, ec); }
    return complete;
}

bool writeAllCachedSets(World& w) {
    std::unordered_set<I64Key, I64Hash> keys = w.touchedSets;
    for (const auto& kv : w.cache())
        keys.insert(I64Key{floorDivS(kv.first.x, SET_CHUNKS),
                           floorDivS(kv.first.y, SET_CHUNKS),
                           floorDivS(kv.first.z, SET_CHUNKS)});
    bool ok=true;
    for (const I64Key& k : keys)if(!writeSetMerged(w,k.x,k.y,k.z))ok=false;
    return ok;
}

bool truncateJournal() {
    char path[320],temporary[352];
    scenePath(path,sizeof(path),"journal.bin");
    snprintf(temporary,sizeof(temporary),"%s.tmp.%ld",path,platPid());
    FILE* f=fopen(temporary,"wb");
    if(!f)return false;
    bool complete=fwrite(&JRN_MAGIC,4,1,f)==1 && fflush(f)==0;
    if(fclose(f)!=0)complete=false;
    if(complete){ std::error_code ec; fs::rename(temporary, path, ec); complete = !ec; }
    if(!complete){ std::error_code ec; fs::remove(temporary, ec); }
    return complete;
}

// apply one record at *p (which must hold type + payload); returns bytes
// consumed (>= 1) or 0 when the record is truncated/invalid
size_t applyJournalRecord(World& w, uint8_t type, const uint8_t* p,
                          size_t remaining) {
    auto take = [&](size_t n) -> bool { return remaining >= n; };
    if (type == REC_ATMO_ADD) {
        if (!take(ATMO_ENTITY_PAYLOAD)) return 0;
        VolEntityD e;
        if (!volEntityDecode(p, ATMO_ENTITY_PAYLOAD, e)) return 0;
        w.addVolEntityAbs(e);
        return ATMO_ENTITY_PAYLOAD;
    }
    if (type == REC_ATMO_DEL) {
        if (!take(4)) return 0;
        uint32_t id = 0;
        std::memcpy(&id, p, 4);
        w.removeVolEntityId(id);
        return 4;
    }
    if (type == REC_LARGE || type == REC_SMALL || type == REC_MEDIUM) {
        if (!take(25)) return 0;
        int64_t x, y, z; uint8_t m;
        std::memcpy(&x, p, 8);      p += 8;
        std::memcpy(&y, p, 8);      p += 8;
        std::memcpy(&z, p, 8);      p += 8;
        m = *p;                     p += 1;
        if (type == REC_LARGE)      w.setLargeAbs(x, y, z, m);
        else if (type == REC_MEDIUM)
            for (int dz = 0; dz < 4; ++dz)
                for (int dy = 0; dy < 4; ++dy)
                    for (int dx = 0; dx < 4; ++dx)
                        w.setSmallAbs(x + dx, y + dy, z + dz, m);
        else                        w.setSmallAbs(x, y, z, m);
        return 25;
    }
    if (type == REC_SUBDIV_CELL) {
        if (!take(536)) return 0;
        int64_t x, y, z;
        std::memcpy(&x, p, 8);      p += 8;
        std::memcpy(&y, p, 8);      p += 8;
        std::memcpy(&z, p, 8);      p += 8;
        w.setSubdivAbs(x, y, z, p);
        return 536;
    }
    if (type == REC_SPH_ADD || type == REC_SPH_DEL) {
        if (!take(32)) return 0;
        SphereD s;
        std::memcpy(&s.x, p, 8);   p += 8;
        std::memcpy(&s.y, p, 8);   p += 8;
        std::memcpy(&s.z, p, 8);   p += 8;
        std::memcpy(&s.r, p, 4);   p += 4;
        std::memcpy(&s.mat, p, 4); p += 4;
        if (type == REC_SPH_ADD) w.addSphereAbs(s.x, s.y, s.z, s.r, s.mat);
        else                     w.removeSphereNear(s);
        return 32;
    }
    if (type == REC_WATER_SOURCE) {
        if (!take(25)) return 0;
        int64_t x, y, z;
        std::memcpy(&x, p, 8); p += 8;
        std::memcpy(&y, p, 8); p += 8;
        std::memcpy(&z, p, 8); p += 8;
        const uint8_t add = *p; p += 1;
        if (add) w.addWaterSourceAbs(x, y, z);
        else     w.removeWaterSourceAbs(x, y, z);
        return 25;
    }
    return 0; // unknown record type: stop
}

void replayJournal(World& w) {
    JournalReader r;
    if (!save_journal_begin(r)) return;
    bool done = false;
    while (!done) save_journal_step(w, r, (size_t)1 << 20, done);
}

} // namespace

void volEntityEncode(const VolEntityD& e, uint8_t* out) {
    size_t o = 0;
    auto u32 = [&](uint32_t v) { std::memcpy(out + o, &v, 4); o += 4; };
    auto f32 = [&](float v) { std::memcpy(out + o, &v, 4); o += 4; };
    auto f64 = [&](double v) { std::memcpy(out + o, &v, 8); o += 8; };
    u32(e.id);
    out[o++] = e.kind; out[o++] = e.subtype;
    out[o++] = e.seed; out[o++] = e.flags;
    f64(e.x); f64(e.y); f64(e.z);
    f32(e.radius); f32(e.height);
    f32(e.density); f32(e.coverage); f32(e.intensity);
    f32(e.colorR); f32(e.colorG); f32(e.colorB);
    f32(e.dirX); f32(e.dirY); f32(e.dirZ);
    f32(e.noiseScale); f32(e.anisotropy); f32(0.f);
}

bool volEntityDecode(const uint8_t* p, size_t n, VolEntityD& e) {
    if (!p || n < ATMO_ENTITY_PAYLOAD) return false;
    e = VolEntityD{};
    size_t o = 0;
    std::memcpy(&e.id, p + o, 4); o += 4;
    e.kind = p[o++]; e.subtype = p[o++]; e.seed = p[o++]; e.flags = p[o++];
    std::memcpy(&e.x, p + o, 8); o += 8;
    std::memcpy(&e.y, p + o, 8); o += 8;
    std::memcpy(&e.z, p + o, 8); o += 8;
    float* fs[] = { &e.radius, &e.height, &e.density, &e.coverage,
                    &e.intensity, &e.colorR, &e.colorG, &e.colorB,
                    &e.dirX, &e.dirY, &e.dirZ, &e.noiseScale, &e.anisotropy };
    for (float* f : fs) { std::memcpy(f, p + o, 4); o += 4; }
    if (e.kind < VOLK_CLOUD || e.kind > VOLK_ATMOSPHERE) return false;
    return true;
}

// ------------------------------------------------------------- journal replay
bool save_journal_begin(JournalReader& r) {
    char path[320];
    scenePath(path, sizeof(path), "journal.bin");
    long sz = fileSize(path);
    if (sz <= 0) return false;
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    std::vector<uint8_t> buf((size_t)sz);
    bool ok = fread(buf.data(), 1, (size_t)sz, f) == (size_t)sz;
    fclose(f);
    if (!ok || buf.size() < 4) return false;
    r.data = std::move(buf);
    // a compacted journal starts with the magic header; a fresh append-only
    // journal holds raw records only - accept both
    uint32_t magic = 0;
    std::memcpy(&magic, r.data.data(), 4);
    r.pos = (magic == JRN_MAGIC) ? 4 : 0;
    return true;
}

float save_journal_progress(const JournalReader& r) {
    if (r.data.empty()) return 1.f;
    float t = (float)r.pos / (float)r.data.size();
    return t < 0.f ? 0.f : (t > 1.f ? 1.f : t);
}

size_t save_journal_step(World& w, JournalReader& r, size_t maxRecords,
                         bool& done) {
    size_t applied = 0;
    while (r.pos < r.data.size() && applied < maxRecords) {
        uint8_t type = r.data[r.pos++];
        size_t n = applyJournalRecord(w, type, r.data.data() + r.pos,
                                      r.data.size() - r.pos);
        if (n == 0) { r.pos = r.data.size(); break; } // corrupt tail: stop
        r.pos += n;
        ++applied;
    }
    done = (r.pos >= r.data.size());
    return applied;
}

// ------------------------------------------------------------- scenes
void save_set_scene(const char* name) {
    snprintf(g_sceneName, sizeof(g_sceneName), "%s", name ? name : "");
    sceneDirPath(g_sceneDir, sizeof(g_sceneDir), g_sceneName);
    { std::error_code ec; fs::create_directory(SAVE_ROOT, ec); }
    { std::error_code ec; fs::create_directory(g_sceneDir, ec); }
    g_journal.clear();
    // refresh lastOpened in the meta
    SceneMeta m;
    if (readMetaFile(g_sceneDir, m)) {
        m.lastOpened = (int64_t)time(nullptr);
        writeMetaFile(g_sceneDir, m);
    }
}

const char* save_current_scene() { return g_sceneName; }

const char* scenePresetName(int preset) {
    switch (preset) {
        case SCENE_PRESET_DEMO:   return "demo";
        case SCENE_PRESET_RANDOM: return "random";
        case SCENE_PRESET_VOID:   return "void";
        default:                  return "demo";
    }
}

int scenePresetFromName(const char* name) {
    if (!name || !*name) return -1;
    std::string s(name);
    for (char& c : s) c = (char)tolower((unsigned char)c);
    if (s == "demo" || s == "default" || s == "platform" || s == "test")
        return SCENE_PRESET_DEMO;
    if (s == "random" || s == "infinite" || s == "infinite_random" ||
        s == "infinite_random_world" || s == "procedural")
        return SCENE_PRESET_RANDOM;
    if (s == "void" || s == "empty" || s == "blank" || s == "light")
        return SCENE_PRESET_VOID;
    return -1;
}

bool save_scene_name_valid(const char* name) {
    if (!name || !*name) return false;
    size_t n = strlen(name);
    if (n > 40) return false;
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)name[i];
        if (!(isalnum(c) || c == ' ' || c == '_' || c == '-')) return false;
    }
    return true;
}

bool save_scene_exists(const char* name) {
    char dir[320];
    sceneDirPath(dir, sizeof(dir), name);
    SceneMeta m;
    return readMetaFile(dir, m);
}

bool save_scene_list(std::vector<SceneMeta>& out) {
    out.clear();
    std::error_code ec;
    fs::directory_iterator it(SAVE_ROOT, ec);
    if (ec) return false;
    for (const fs::directory_entry& e : it) {
        const std::string name = e.path().filename().string();
        if (name.empty() || name[0] == '.') continue;
        char dir[320];
        sceneDirPath(dir, sizeof(dir), name.c_str());
        SceneMeta m;
        if (readMetaFile(dir, m)) out.push_back(m);
    }
    std::sort(out.begin(), out.end(), [](const SceneMeta& a, const SceneMeta& b) {
        return a.lastOpened > b.lastOpened;
    });
    return true;
}

bool save_scene_create(const char* name, int preset) {
    if (!save_scene_name_valid(name) || save_scene_exists(name)) return false;
    if (preset < 0 || preset >= SCENE_PRESET_COUNT) return false;
    char dir[320];
    sceneDirPath(dir, sizeof(dir), name);
    { std::error_code ec; fs::create_directory(SAVE_ROOT, ec); }
    { std::error_code ec; if (!fs::create_directory(dir, ec)) return false; }
    SceneMeta m;
    snprintf(m.name, sizeof(m.name), "%s", name);
    m.created = m.lastOpened = (int64_t)time(nullptr);
    m.playSeconds = 0.0;
    m.preset = (uint8_t)preset;
    return writeMetaFile(dir, m);
}

bool save_scene_get_meta(const char* name, SceneMeta& out) {
    if (!save_scene_name_valid(name)) return false;
    char dir[320];
    sceneDirPath(dir, sizeof(dir), name);
    return readMetaFile(dir, out);
}

int save_scene_preset(const char* name) {
    SceneMeta m;
    if (!save_scene_get_meta(name, m)) return SCENE_PRESET_DEMO;
    return (int)m.preset;
}

bool save_scene_set_preset(const char* name, int preset) {
    if (preset < 0 || preset >= SCENE_PRESET_COUNT) return false;
    SceneMeta m;
    if (!save_scene_get_meta(name, m)) return false;
    m.preset = (uint8_t)preset;
    char dir[320];
    sceneDirPath(dir, sizeof(dir), name);
    return writeMetaFile(dir, m);
}

bool save_scene_delete(const char* name) {
    char dir[320];
    sceneDirPath(dir, sizeof(dir), name);
    std::error_code ec;
    fs::directory_iterator it(dir, ec);
    if (ec) return false;
    for (const fs::directory_entry& e : it) {
        const std::string entry = e.path().filename().string();
        if (entry.empty() || entry[0] == '.') continue;
        std::error_code rmEc;
        fs::remove(e.path(), rmEc);
    }
    std::error_code rmEc;
    fs::remove(dir, rmEc);
    return !rmEc;
}

bool save_scene_rename(const char* oldName, const char* newName) {
    if (!save_scene_name_valid(newName) || save_scene_exists(newName)) return false;
    char oldDir[320], newDir[320];
    sceneDirPath(oldDir, sizeof(oldDir), oldName);
    sceneDirPath(newDir, sizeof(newDir), newName);
    SceneMeta m;
    if (!readMetaFile(oldDir, m)) return false;
    { std::error_code ec; fs::rename(oldDir, newDir, ec); if (ec) return false; }
    snprintf(m.name, sizeof(m.name), "%s", newName);
    return writeMetaFile(newDir, m);
}

bool save_last_scene(char* out, size_t n) {
    char path[320];
    snprintf(path, sizeof(path), "%s/last.txt", SAVE_ROOT);
    FILE* f = fopen(path, "r");
    if (!f) return false;
    bool ok = fgets(out, (int)n, f) != nullptr;
    fclose(f);
    if (ok) {
        size_t l = strlen(out);
        while (l > 0 && (out[l - 1] == '\n' || out[l - 1] == '\r')) out[--l] = 0;
    }
    return ok && out[0] && save_scene_exists(out);
}

void save_set_last_scene(const char* name) {
    { std::error_code ec; fs::create_directory(SAVE_ROOT, ec); }
    char path[320];
    snprintf(path, sizeof(path), "%s/last.txt", SAVE_ROOT);
    FILE* f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "%s\n", name);
    fclose(f);
}

// ------------------------------------------------------------- active scene io
bool save_state_load(WorldState& s) {
    char path[320];
    scenePath(path, sizeof(path), "state.bin");
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    uint32_t magic = 0;
    bool ok = fread(&magic, 4, 1, f) == 1 &&
              (magic == STATE_MAGIC || magic == STATE_MAGIC_LEGACY);
    if (ok) {
        // VWS4 is the head of VWS5 (the backpack was appended): a legacy
        // file fills the head and leaves the backpack fields at their
        // default (empty slots)
        size_t want = magic == STATE_MAGIC ? sizeof(WorldState)
                                           : LEGACY_STATE_BYTES;
        ok = fread(&s, want, 1, f) == 1;
    }
    fclose(f);
    return ok;
}

static void writeState(const WorldState& s) {
    char path[320];
    scenePath(path, sizeof(path), "state.bin");
    FILE* f = fopen(path, "wb");
    if (!f) return;
    fwrite(&STATE_MAGIC, 4, 1, f);
    fwrite(&s, sizeof(WorldState), 1, f);
    fclose(f);
}

bool save_world_exists() {
    char path[320];
    scenePath(path, sizeof(path), "state.bin");
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    uint32_t magic = 0;
    bool ok = fread(&magic, 4, 1, f) == 1 &&
              (magic == STATE_MAGIC || magic == STATE_MAGIC_LEGACY);
    fclose(f);
    return ok;
}

bool save_load_world(World& w) {
    if (!save_world_exists()) return false;
    save_vol_entities_load(w);
    replayJournal(w);
    return true;
}

bool save_vol_entities_load(World& w) {
    char path[320];
    scenePath(path, sizeof(path), "atmo.bin");
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    uint32_t magic = 0, count = 0;
    bool ok = fread(&magic, 4, 1, f) == 1 && magic == ATMO_MAGIC &&
              fread(&count, 4, 1, f) == 1 && count <= (uint32_t)MAX_VOL_ENTITIES * 4;
    for (uint32_t i = 0; i < count && ok; ++i) {
        uint8_t payload[ATMO_ENTITY_PAYLOAD];
        if (fread(payload, 1, ATMO_ENTITY_PAYLOAD, f) != ATMO_ENTITY_PAYLOAD) break;
        VolEntityD e;
        if (volEntityDecode(payload, ATMO_ENTITY_PAYLOAD, e))
            w.addVolEntityAbs(e);
    }
    fclose(f);
    return ok;
}

bool save_vol_entities_write(World& w) {
    char path[320], tmp[352];
    scenePath(path, sizeof(path), "atmo.bin");
    snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", path, platPid());
    FILE* f = fopen(tmp, "wb");
    if (!f) return false;
    uint32_t magic = ATMO_MAGIC;
    uint32_t count = (uint32_t)std::min<size_t>(w.volEntities.size(), MAX_VOL_ENTITIES);
    bool ok = fwrite(&magic, 4, 1, f) == 1 && fwrite(&count, 4, 1, f) == 1;
    for (uint32_t i = 0; i < count && ok; ++i) {
        uint8_t payload[ATMO_ENTITY_PAYLOAD];
        volEntityEncode(w.volEntities[i], payload);
        ok = fwrite(payload, 1, ATMO_ENTITY_PAYLOAD, f) == ATMO_ENTITY_PAYLOAD;
    }
    if (fflush(f) != 0) ok = false;
    if (fclose(f) != 0) ok = false;
    if (ok) {
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        ok = !ec;
    }
    if (!ok) { std::error_code ec; std::filesystem::remove(tmp, ec); }
    return ok;
}

bool save_set_load_into(World& w, int64_t sx, int64_t sy, int64_t sz) {
    SetData data;
    if (!readSetFile(sx, sy, sz, data)) return false;
    int64_t cx0 = sx * SET_CHUNKS, cy0 = sy * SET_CHUNKS, cz0 = sz * SET_CHUNKS;
    for (auto& kv : data.blobs) {
        int idx = kv.first;
        int lx = idx % SET_CHUNKS, ly = (idx / SET_CHUNKS) % SET_CHUNKS,
            lz = idx / (SET_CHUNKS * SET_CHUNKS);
        auto c = std::make_unique<Chunk>();
        const uint8_t* p = kv.second.data();
        const uint8_t* end = p + kv.second.size();
        if (!deserializeChunk(*c, p, end)) continue;
        w.insertChunk(cx0 + lx, cy0 + ly, cz0 + lz, std::move(c));
    }
    for (const SphereD& s : data.spheres)
        w.addSphereAbs(s.x, s.y, s.z, s.r, s.mat); // dedupes on re-read
    return true;
}

// Scene-load preload of real saved chunks. The render window only pulls the
// sets it touches and leaves the rest on disk; a save with a larger explored
// area therefore started with just the first render-distance worth of real
// chunks. This walks every set file in the scene so those chunks are in the
// cache before the player flies/falls into them. All-empty snapshots are
// skipped (they would only waste memory here); the set is then left marked
// unloaded so the normal lazy path can still restore an intentionally
// emptied chunk verbatim if the player gets close.
size_t save_preload_scene_chunks(World& w, void (*progress)(int,int)) {
    struct SetRef { int64_t sx, sy, sz; };
    std::vector<SetRef> sets;
    std::error_code dirEc;
    fs::directory_iterator it(w.sceneDirectory(), dirEc);
    if (dirEc) { if (progress) progress(1, 1); return 0; }
    for (const fs::directory_entry& entry : it) {
        const std::string name = entry.path().filename().string();
        long long sx, sy, sz; char suffix;
        if (sscanf(name.c_str(), "set_%lld_%lld_%lld.bin%c",
                   &sx, &sy, &sz, &suffix) != 3) continue;
        sets.push_back(SetRef{(int64_t)sx, (int64_t)sy, (int64_t)sz});
    }
    // nearest sets first, so an interrupted preload still helps where the
    // player actually is
    const int64_t ccx = w.winCX + w.winChunksX / 2;
    const int64_t ccy = w.winCY + w.winChunksY / 2;
    const int64_t ccz = w.winCZ + w.winChunksZ / 2;
    std::sort(sets.begin(), sets.end(), [&](const SetRef& a, const SetRef& b) {
        auto d2 = [&](const SetRef& s) {
            const int64_t dx = s.sx - ccx, dy = s.sy - ccy, dz = s.sz - ccz;
            return dx * dx + dy * dy + dz * dz;
        };
        return d2(a) < d2(b);
    });
    const int total = (int)sets.size();
    if (progress) progress(0, total);
    size_t loaded = 0;
    int done = 0;
    for (const SetRef& ref : sets) {
        if (w.setLoaded(ref.sx, ref.sy, ref.sz)) {
            if (progress) progress(++done, total);
            continue;
        }
        SetData data;
        if (!readSetFile(ref.sx, ref.sy, ref.sz, data)) {
            if (progress) progress(++done, total);
            continue;
        }
        const int64_t cx0 = ref.sx * SET_CHUNKS;
        const int64_t cy0 = ref.sy * SET_CHUNKS;
        const int64_t cz0 = ref.sz * SET_CHUNKS;
        bool skippedEmpty = false;
        for (auto& kv : data.blobs) {
            const int idx = kv.first;
            const int lx = idx % SET_CHUNKS;
            const int ly = (idx / SET_CHUNKS) % SET_CHUNKS;
            const int lz = idx / (SET_CHUNKS * SET_CHUNKS);
            auto c = std::make_unique<Chunk>();
            const uint8_t* p = kv.second.data();
            const uint8_t* end = p + kv.second.size();
            if (!deserializeChunk(*c, p, end)) continue;
            if (c->isEmpty()) { skippedEmpty = true; continue; }
            if (!w.findChunk(cx0 + lx, cy0 + ly, cz0 + lz)) ++loaded;
            w.insertChunk(cx0 + lx, cy0 + ly, cz0 + lz, std::move(c));
        }
        for (const SphereD& s : data.spheres)
            w.addSphereAbs(s.x, s.y, s.z, s.r, s.mat);
        // If an empty snapshot was skipped, do not mark the set loaded:
        // ensureChunk() must be able to re-read it later and restore the
        // exact saved content (including deliberately emptied chunks).
        if (!skippedEmpty) w.markSetLoaded(ref.sx, ref.sy, ref.sz);
        if (progress) progress(++done, total);
    }
    return loaded;
}

// Shared head of a save: state, atmospheric entities, scene metadata and
// the tail of the append-only journal. The set snapshot rewrite is separate
// so the in-game autosave can budget it across frames.
static void flushStateJournal(World& w, const WorldState& s) {
    writeState(s);
    save_vol_entities_write(w);
    SceneMeta m;
    if (readMetaFile(g_sceneDir, m)) {
        m.lastOpened = (int64_t)time(nullptr);
        m.playSeconds = s.playSeconds;
        writeMetaFile(g_sceneDir, m);
    }
    if (g_journal.empty()) return;
    char jpath[320];
    scenePath(jpath, sizeof(jpath), "journal.bin");
    FILE* f = fopen(jpath, "ab");
    if (!f) return;
    fwrite(g_journal.data(), 1, g_journal.size(), f);
    fclose(f);
    g_journal.clear();
}

void save_flush_state_only(World& w, const WorldState& s) {
    flushStateJournal(w, s);
}

bool save_flush_pending_sets(World& w, double budgetMs) {
    const auto t0 = std::chrono::steady_clock::now();
    for (auto it = w.touchedSets.begin(); it != w.touchedSets.end();) {
        const I64Key key = *it;
        if (writeSetMerged(w, key.x, key.y, key.z)) it = w.touchedSets.erase(it);
        else ++it;
        if (std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count() >= budgetMs)
            break;
    }
    return w.touchedSets.empty();
}

void save_flush(World& w, const WorldState& s) {
    writeState(s);
    save_vol_entities_write(w);
    // refresh scene metadata (last opened + total play time)
    SceneMeta m;
    if (readMetaFile(g_sceneDir, m)) {
        m.lastOpened = (int64_t)time(nullptr);
        m.playSeconds = s.playSeconds;
        writeMetaFile(g_sceneDir, m);
    }
    char jpath[320];
    scenePath(jpath, sizeof(jpath), "journal.bin");
    if (fileSize(jpath) > JOURNAL_COMPACT_BYTES) {
        if(writeAllCachedSets(w)) { // only compact after every set committed
            if(truncateJournal()) {g_journal.clear();w.touchedSets.clear();return;}
        }
    }
    for(auto it=w.touchedSets.begin();it!=w.touchedSets.end();) {
        const I64Key key=*it;
        if(writeSetMerged(w,key.x,key.y,key.z))it=w.touchedSets.erase(it);
        else ++it;
    }
    if (g_journal.empty()) return;
    FILE* f = fopen(jpath, "ab");
    if (!f) return;
    fwrite(g_journal.data(), 1, g_journal.size(), f);
    fclose(f);
    g_journal.clear();
}

void save_journal_large(int64_t x, int64_t y, int64_t z, uint8_t mat) {
    jput((uint8_t)REC_LARGE);
    jput(x); jput(y); jput(z);
    jput(mat);
}

void save_journal_small(int64_t sx, int64_t sy, int64_t sz, uint8_t mat) {
    jput((uint8_t)REC_SMALL);
    jput(sx); jput(sy); jput(sz);
    jput(mat);
}

void save_journal_subdiv(int64_t x, int64_t y, int64_t z, const uint8_t* sub) {
    jput((uint8_t)REC_SUBDIV_CELL);
    jput(x); jput(y); jput(z);
    if (sub) g_journal.insert(g_journal.end(), sub, sub + SUB_CELLS);
}

void save_journal_medium(int64_t sx, int64_t sy, int64_t sz, uint8_t mat) {
    jput((uint8_t)REC_MEDIUM);
    jput(sx); jput(sy); jput(sz);
    jput(mat);
}

void save_journal_water_source(int64_t x, int64_t y, int64_t z, bool add) {
    jput((uint8_t)REC_WATER_SOURCE);
    jput(x); jput(y); jput(z);
    jput((uint8_t)(add ? 1 : 0));
}

void save_journal_sphere_add(const SphereD& s) {
    jput((uint8_t)REC_SPH_ADD);
    jput(s.x); jput(s.y); jput(s.z); jput(s.r); jput(s.mat);
}

void save_journal_sphere_remove(const SphereD& s) {
    jput((uint8_t)REC_SPH_DEL);
    jput(s.x); jput(s.y); jput(s.z); jput(s.r); jput(s.mat);
}

void save_journal_atmo_add(const VolEntityD& e) {
    jput((uint8_t)REC_ATMO_ADD);
    uint8_t payload[ATMO_ENTITY_PAYLOAD];
    volEntityEncode(e, payload);
    g_journal.insert(g_journal.end(), payload, payload + ATMO_ENTITY_PAYLOAD);
}

void save_journal_atmo_remove(uint32_t id) {
    jput((uint8_t)REC_ATMO_DEL);
    jput(id);
}

std::string save_scene_directory(){return std::filesystem::absolute(g_sceneDir).string();}
// The save's far-LOD proxies overlay the band that carries one cell per
// chunk: every visited chunk keeps the material its far LOD would show.
void save_read_far_lod(FarBand& band,const std::string& directory) {
    if(band.size<=0||band.rows<=0)return;
    std::error_code dirEc;
    fs::directory_iterator dirIt(directory, dirEc); if(dirEc)return;
    const int64_t cc=std::max<int64_t>(1,band.cellBlocks/CHUNK);
    const int64_t x1=band.ox+(int64_t)band.size*cc;
    // the Y axis is a slab: the kept rows start at row0
    const int64_t y0=band.oy+(int64_t)band.row0*cc;
    const int64_t y1=band.oy+(int64_t)(band.row0+band.rows)*cc;
    const int64_t z1=band.oz+(int64_t)band.size*cc;
    for(const fs::directory_entry& entry : dirIt) {
        const std::string entryName = entry.path().filename().string();
        long long sx,sy,sz;char suffix;
        if(sscanf(entryName.c_str(),"set_%lld_%lld_%lld.bin%c",&sx,&sy,&sz,&suffix)!=3)continue;
        if(sx*SET_CHUNKS>=x1||(sx+1)*SET_CHUNKS<=band.ox ||
           sy*SET_CHUNKS>=y1||(sy+1)*SET_CHUNKS<=y0 ||
           sz*SET_CHUNKS>=z1||(sz+1)*SET_CHUNKS<=band.oz)continue;
        SetData data;if(!readSetFile(sx,sy,sz,data,directory.c_str()))continue;
        bool cached=data.proxies.size()==512;
        for(const auto& record:data.blobs) {
            int i=record.first;
            const int64_t cx=sx*SET_CHUNKS+i%8, cy=sy*SET_CHUNKS+(i/8)%8, cz=sz*SET_CHUNKS+i/64;
            int x,row,z;
            if(!band.cellOf(cx,cy,cz,x,row,z))continue;
            if(!band.growTo(row))continue;
            // the save carries each chunk's far-LOD proxy: the dominant
            // material is read straight from the table instead of being
            // recomputed from the (decompressed) chunk data
            uint8_t best = cached ? data.proxies[i] : blobProxy(record.second);
            band.set(x,row,z,best);
            if(best){band.minY=std::min(band.minY,row);band.maxY=std::max(band.maxY,row);}
        }
    }
}

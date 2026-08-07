#include "savegame.h"
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>
#include <sys/stat.h>

namespace {

const char* SAVE_DIR    = "saves";
const char* STATE_FILE  = "saves/state.bin";
const char* JOURNAL_FILE= "saves/journal.bin";

const uint32_t STATE_MAGIC = 0x32535756; // 'VWS2'
const uint32_t SET_MAGIC   = 0x32535856; // 'VXS2'
const uint32_t JRN_MAGIC   = 0x324A5756; // 'VWJ2'

enum RecType : uint8_t { REC_LARGE = 0, REC_SMALL = 1, REC_SPH_ADD = 2, REC_SPH_DEL = 3 };

const long JOURNAL_COMPACT_BYTES = 8L * 1024 * 1024;

std::vector<uint8_t> g_journal;

template <typename T>
void jput(const T& v) {
    const uint8_t* p = (const uint8_t*)&v;
    g_journal.insert(g_journal.end(), p, p + sizeof(T));
}

void setPath(char* out, size_t n, int64_t sx, int64_t sy, int64_t sz) {
    snprintf(out, n, "%s/set_%lld_%lld_%lld.bin", SAVE_DIR,
             (long long)sx, (long long)sy, (long long)sz);
}

long fileSize(const char* path) {
    struct stat st;
    return stat(path, &st) == 0 ? (long)st.st_size : -1L;
}

inline int64_t floorDivS(int64_t v, int64_t d) {
    return v >= 0 ? v / d : -(((-v) + d - 1) / d);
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
};

bool readSetFile(int64_t sx, int64_t sy, int64_t sz, SetData& out) {
    char path[192];
    setPath(path, sizeof(path), sx, sy, sz);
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
    fclose(f);
    return true;
}

// merged rewrite: old file chunks preserved unless the cache has a newer copy
void writeSetMerged(World& w, int64_t sx, int64_t sy, int64_t sz) {
    SetData data;
    readSetFile(sx, sy, sz, data); // old content (if any)

    // overlay with every cached chunk of this set
    int64_t cx0 = sx * SET_CHUNKS, cy0 = sy * SET_CHUNKS, cz0 = sz * SET_CHUNKS;
    for (int lz = 0; lz < SET_CHUNKS; ++lz)
        for (int ly = 0; ly < SET_CHUNKS; ++ly)
            for (int lx = 0; lx < SET_CHUNKS; ++lx) {
                Chunk* c = w.findChunk(cx0 + lx, cy0 + ly, cz0 + lz);
                if (!c) continue;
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

    char path[192];
    setPath(path, sizeof(path), sx, sy, sz);
    FILE* f = fopen(path, "wb");
    if (!f) return;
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
    fclose(f);
}

void writeAllCachedSets(World& w) {
    std::unordered_set<I64Key, I64Hash> keys = w.touchedSets;
    for (const auto& kv : w.cache())
        keys.insert(I64Key{floorDivS(kv.first.x, SET_CHUNKS),
                           floorDivS(kv.first.y, SET_CHUNKS),
                           floorDivS(kv.first.z, SET_CHUNKS)});
    for (const I64Key& k : keys) writeSetMerged(w, k.x, k.y, k.z);
}

void truncateJournal() {
    FILE* f = fopen(JOURNAL_FILE, "wb");
    if (!f) return;
    fwrite(&JRN_MAGIC, 4, 1, f);
    fclose(f);
}

void replayJournal(World& w) {
    FILE* f = fopen(JOURNAL_FILE, "rb");
    if (!f) return;
    uint32_t magic = 0;
    if (fread(&magic, 4, 1, f) != 1 || magic != JRN_MAGIC) { fclose(f); return; }
    for (;;) {
        uint8_t type;
        if (fread(&type, 1, 1, f) != 1) break;
        if (type == REC_LARGE || type == REC_SMALL) {
            int64_t x, y, z; uint8_t m;
            if (fread(&x, 8, 1, f) != 1 || fread(&y, 8, 1, f) != 1 ||
                fread(&z, 8, 1, f) != 1 || fread(&m, 1, 1, f) != 1) break;
            if (type == REC_LARGE) w.setLargeAbs(x, y, z, m);
            else                   w.setSmallAbs(x, y, z, m);
        } else if (type == REC_SPH_ADD || type == REC_SPH_DEL) {
            SphereD s;
            if (fread(&s.x, 8, 1, f) != 1 || fread(&s.y, 8, 1, f) != 1 ||
                fread(&s.z, 8, 1, f) != 1 || fread(&s.r, 4, 1, f) != 1 ||
                fread(&s.mat, 4, 1, f) != 1) break;
            if (type == REC_SPH_ADD) w.addSphereAbs(s.x, s.y, s.z, s.r, s.mat);
            else                     w.removeSphereNear(s);
        } else break;
    }
    fclose(f);
}

} // namespace

// ------------------------------------------------------------- public API
bool save_state_load(WorldState& s) {
    FILE* f = fopen(STATE_FILE, "rb");
    if (!f) return false;
    uint32_t magic = 0;
    bool ok = fread(&magic, 4, 1, f) == 1 && magic == STATE_MAGIC &&
              fread(&s, sizeof(WorldState), 1, f) == 1;
    fclose(f);
    return ok;
}

static void writeState(const WorldState& s) {
    mkdir(SAVE_DIR, 0755);
    FILE* f = fopen(STATE_FILE, "wb");
    if (!f) return;
    fwrite(&STATE_MAGIC, 4, 1, f);
    fwrite(&s, sizeof(WorldState), 1, f);
    fclose(f);
}

bool save_world_exists() {
    FILE* f = fopen(STATE_FILE, "rb");
    if (!f) return false;
    uint32_t magic = 0;
    bool ok = fread(&magic, 4, 1, f) == 1 && magic == STATE_MAGIC;
    fclose(f);
    return ok;
}

bool save_load_world(World& w) {
    if (!save_world_exists()) return false;
    replayJournal(w);
    return true;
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

void save_flush(World& w, const WorldState& s) {
    mkdir(SAVE_DIR, 0755);
    writeState(s);
    if (fileSize(JOURNAL_FILE) > JOURNAL_COMPACT_BYTES) {
        writeAllCachedSets(w); // snapshots include journaled edits already
        truncateJournal();
        g_journal.clear();
        w.touchedSets.clear();
        return;
    }
    for (const I64Key& k : w.touchedSets) writeSetMerged(w, k.x, k.y, k.z);
    w.touchedSets.clear();
    if (g_journal.empty()) return;
    FILE* f = fopen(JOURNAL_FILE, "ab");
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

void save_journal_sphere_add(const SphereD& s) {
    jput((uint8_t)REC_SPH_ADD);
    jput(s.x); jput(s.y); jput(s.z); jput(s.r); jput(s.mat);
}

void save_journal_sphere_remove(const SphereD& s) {
    jput((uint8_t)REC_SPH_DEL);
    jput(s.x); jput(s.y); jput(s.z); jput(s.r); jput(s.mat);
}

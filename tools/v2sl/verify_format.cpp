// Standalone cross-check reader for the voxelRT2 save format.
//
// This is an independent C++ implementation of the save format, written
// directly from the game's own src/savegame.cpp (readSetFile,
// applyJournalRecord) and src/world.cpp (Chunk::setSmall / setLargeCell).
// It deliberately includes no CUDA or game headers, so it can be compiled
// with a plain g++ and used to verify the Python implementation in
// tools/v2sl.
//
//   usage: verify_format <scene-dir>
//          verify_format <scene-dir> large  <x> <y> <z> ...
//          verify_format <scene-dir> small  <sx> <sy> <sz> ...
//          verify_format <scene-dir> count

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include <tuple>
#include <algorithm>
#include <filesystem>

namespace {

// ------------------------------------------------------------------ consts
const int    CHUNK       = 8;
const int    CHUNK_CELLS = CHUNK * CHUNK * CHUNK;   // 512
const int    SET_CHUNKS  = 8;
const int    SUB_SCALE   = 8;
const int    SUB_CELLS   = SUB_SCALE * SUB_SCALE * SUB_SCALE;  // 512

const uint32_t SET_MAGIC  = 0x32535856;   // 'VXS2'
const uint32_t JRN_MAGIC  = 0x324A5756;   // 'VWJ2'

const uint8_t MAT_EMPTY  = 0;
const uint8_t MAT_SUBDIV = 10;

enum RecType : uint8_t { REC_LARGE = 0, REC_SMALL = 1, REC_SPH_ADD = 2,
                         REC_SPH_DEL = 3, REC_MEDIUM = 4, REC_WATER_SOURCE = 5,
                         REC_SUBDIV_CELL = 6, REC_ATMO_ADD = 7,
                         REC_ATMO_DEL = 8 };

inline int64_t floorDivS(int64_t v, int64_t d) {
    return v >= 0 ? v / d : -(((-v) + d - 1) / d);
}
inline int floorModS(int64_t v, int64_t d) {
    int r = int(v % d);
    return r < 0 ? r + d : r;
}

// ------------------------------------------------------------------ chunk
// Mirrors src/world.cpp's Chunk closely enough to reproduce the journal
// replay semantics.
struct Chunk {
    uint8_t              cells[CHUNK_CELLS];
    std::vector<uint8_t> sub;          // SUB_CELLS bytes per subdivided cell
    std::vector<int32_t> subdiv;       // slot per cell, -1 = none
    bool                 saved = false;

    Chunk() {
        std::memset(cells, 0, sizeof(cells));
        subdiv.assign(CHUNK_CELLS, -1);
    }
    int allocSlot() {
        int s = int(sub.size() / SUB_CELLS);
        sub.resize(sub.size() + SUB_CELLS, 0);
        return s;
    }
    uint8_t smallAt(int slx, int sly, int slz) const {
        int ci = ((slz >> 3) * CHUNK + (sly >> 3)) * CHUNK + (slx >> 3);
        uint8_t m = cells[ci];
        if (m != MAT_SUBDIV) return m;
        int slot = subdiv[ci];
        if (slot < 0) return MAT_EMPTY;
        return sub[size_t(slot) * SUB_CELLS +
                   ((slz & 7) * SUB_SCALE + (sly & 7)) * SUB_SCALE + (slx & 7)];
    }
    bool setSmall(int slx, int sly, int slz, uint8_t m) {
        int ci = ((slz >> 3) * CHUNK + (sly >> 3)) * CHUNK + (slx >> 3);
        if (cells[ci] != MAT_SUBDIV) {
            if (cells[ci] != MAT_EMPTY) return false;
            if (m == MAT_EMPTY) return true;
            int slot = allocSlot();
            cells[ci] = MAT_SUBDIV;
            subdiv[ci] = slot;
        }
        sub[size_t(subdiv[ci]) * SUB_CELLS +
            ((slz & 7) * SUB_SCALE + (sly & 7)) * SUB_SCALE + (slx & 7)] = m;
        if (m == MAT_EMPTY) {
            const uint8_t* g = &sub[size_t(subdiv[ci]) * SUB_CELLS];
            bool any = false;
            for (int i = 0; i < SUB_CELLS; ++i)
                if (g[i] != MAT_EMPTY) { any = true; break; }
            if (!any) { subdiv[ci] = -1; cells[ci] = MAT_EMPTY; }
        }
        return true;
    }
    void setLargeCell(int lx, int ly, int lz, uint8_t m) {
        int ci = (lz * CHUNK + ly) * CHUNK + lx;
        if (cells[ci] == MAT_SUBDIV && subdiv[ci] >= 0) subdiv[ci] = -1;
        cells[ci] = m;
    }
    void setSubdivCell(int lx, int ly, int lz, const uint8_t* data) {
        int ci = (lz * CHUNK + ly) * CHUNK + lx;
        if (cells[ci] == MAT_SUBDIV && subdiv[ci] >= 0) subdiv[ci] = -1;
        bool any = false;
        for (int i = 0; i < SUB_CELLS; ++i)
            if (data[i] != MAT_EMPTY) { any = true; break; }
        if (!any) { cells[ci] = MAT_EMPTY; subdiv[ci] = -1; return; }
        int slot = allocSlot();
        cells[ci] = MAT_SUBDIV;
        subdiv[ci] = slot;
        std::memcpy(&sub[size_t(slot) * SUB_CELLS], data, SUB_CELLS);
    }
};

typedef std::tuple<int64_t, int64_t, int64_t> Key;
struct KeyLess {
    bool operator()(const Key& a, const Key& b) const {
        if (std::get<0>(a) != std::get<0>(b)) return std::get<0>(a) < std::get<0>(b);
        if (std::get<1>(a) != std::get<1>(b)) return std::get<1>(a) < std::get<1>(b);
        return std::get<2>(a) < std::get<2>(b);
    }
};

std::map<Key, Chunk, KeyLess> g_cache;

// ------------------------------------------------------------- set reader
// Straight from savegame.cpp:readSetFile, but without the world cache.
bool readSetFile(const std::string& path, int64_t sx, int64_t sy, int64_t sz) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    uint32_t magic = 0;
    int64_t hx = 0, hy = 0, hz = 0;
    bool ok = fread(&magic, 4, 1, f) == 1 && magic == SET_MAGIC &&
              fread(&hx, 8, 1, f) == 1 && fread(&hy, 8, 1, f) == 1 &&
              fread(&hz, 8, 1, f) == 1 && hx == sx && hy == sy && hz == sz;
    uint8_t present[64] = {};
    if (ok) ok = fread(present, 1, 64, f) == 64;
    if (ok) {
        for (int idx = 0; idx < 512 && ok; ++idx) {
            if (!(present[idx >> 3] & (1 << (idx & 7)))) continue;
            uint8_t buf[SUB_CELLS];
            if (fread(buf, 1, CHUNK_CELLS, f) != CHUNK_CELLS) break;
            int lx = idx % SET_CHUNKS, ly = (idx / SET_CHUNKS) % SET_CHUNKS,
                lz = idx / (SET_CHUNKS * SET_CHUNKS);
            Key key(sx * SET_CHUNKS + lx, sy * SET_CHUNKS + ly, sz * SET_CHUNKS + lz);
            Chunk& c = g_cache[key];
            std::memcpy(c.cells, buf, CHUNK_CELLS);
            c.saved = true;
            for (int i = 0; i < CHUNK_CELLS; ++i)
                if (c.cells[i] == MAT_SUBDIV) c.subdiv[i] = c.allocSlot();
            for (int i = 0; i < CHUNK_CELLS; ++i) {
                if (c.cells[i] != MAT_SUBDIV) continue;
                uint8_t* p = &c.sub[size_t(c.subdiv[i]) * SUB_CELLS];
                if (fread(p, 1, SUB_CELLS, f) != SUB_CELLS) { ok = false; break; }
            }
        }
    }
    fclose(f);
    return true;
}

// ----------------------------------------------------------- journal
void applyRecord(uint8_t type, const uint8_t* p) {
    if (type == REC_LARGE || type == REC_SMALL || type == REC_MEDIUM) {
        int64_t x, y, z; uint8_t m;
        std::memcpy(&x, p, 8); p += 8;
        std::memcpy(&y, p, 8); p += 8;
        std::memcpy(&z, p, 8); p += 8;
        m = *p;
        if (type == REC_LARGE) {
            Key key(floorDivS(x, CHUNK), floorDivS(y, CHUNK), floorDivS(z, CHUNK));
            Chunk& c = g_cache[key];
            c.setLargeCell(floorModS(x, CHUNK), floorModS(y, CHUNK),
                           floorModS(z, CHUNK), m);
        } else if (type == REC_MEDIUM) {
            for (int dz = 0; dz < 4; ++dz)
                for (int dy = 0; dy < 4; ++dy)
                    for (int dx = 0; dx < 4; ++dx) {
                        int64_t sx = x + dx, sy = y + dy, sz = z + dz;
                        Key key(floorDivS(sx, CHUNK * SUB_SCALE),
                                floorDivS(sy, CHUNK * SUB_SCALE),
                                floorDivS(sz, CHUNK * SUB_SCALE));
                        Chunk& c = g_cache[key];
                        c.setSmall(floorModS(sx, CHUNK * SUB_SCALE),
                                   floorModS(sy, CHUNK * SUB_SCALE),
                                   floorModS(sz, CHUNK * SUB_SCALE), m);
                    }
        } else {
            Key key(floorDivS(x, CHUNK * SUB_SCALE), floorDivS(y, CHUNK * SUB_SCALE),
                    floorDivS(z, CHUNK * SUB_SCALE));
            Chunk& c = g_cache[key];
            c.setSmall(floorModS(x, CHUNK * SUB_SCALE),
                       floorModS(y, CHUNK * SUB_SCALE),
                       floorModS(z, CHUNK * SUB_SCALE), m);
        }
        return;
    }
    if (type == REC_SUBDIV_CELL) {
        int64_t x, y, z;
        std::memcpy(&x, p, 8); p += 8;
        std::memcpy(&y, p, 8); p += 8;
        std::memcpy(&z, p, 8); p += 8;
        Key key(floorDivS(x, CHUNK), floorDivS(y, CHUNK), floorDivS(z, CHUNK));
        Chunk& c = g_cache[key];
        c.setSubdivCell(floorModS(x, CHUNK), floorModS(y, CHUNK),
                        floorModS(z, CHUNK), p);
        return;
    }
    // spheres and water sources do not affect the voxel grid
}

size_t payloadSize(uint8_t type) {
    switch (type) {
        case REC_LARGE: case REC_SMALL: case REC_MEDIUM: case REC_WATER_SOURCE:
            return 25;
        case REC_SPH_ADD: case REC_SPH_DEL:
            return 32;
        case REC_SUBDIV_CELL:
            return 536;
        case REC_ATMO_ADD:
            return 88;
        case REC_ATMO_DEL:
            return 4;
        default:
            return 0;
    }
}

void loadJournal(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return;
    std::vector<uint8_t> data;
    uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) data.insert(data.end(), buf, buf + n);
    fclose(f);
    size_t pos = 0;
    if (data.size() >= 4) {
        uint32_t magic = 0;
        std::memcpy(&magic, data.data(), 4);
        if (magic == JRN_MAGIC) pos = 4;
    }
    while (pos < data.size()) {
        uint8_t type = data[pos++];
        size_t sz = payloadSize(type);
        if (!sz || pos + sz > data.size()) break;
        applyRecord(type, data.data() + pos);
        pos += sz;
    }
}

// ------------------------------------------------------------- querying
int largeAt(int64_t x, int64_t y, int64_t z) {
    Key key(floorDivS(x, CHUNK), floorDivS(y, CHUNK), floorDivS(z, CHUNK));
    auto it = g_cache.find(key);
    if (it == g_cache.end() || !it->second.saved) return -1;   // not stored
    Chunk& c = it->second;
    int ci = (floorModS(z, CHUNK) * CHUNK + floorModS(y, CHUNK)) * CHUNK +
             floorModS(x, CHUNK);
    return c.cells[ci];
}

int smallAt(int64_t sx, int64_t sy, int64_t sz) {
    Key key(floorDivS(sx, CHUNK * SUB_SCALE), floorDivS(sy, CHUNK * SUB_SCALE),
            floorDivS(sz, CHUNK * SUB_SCALE));
    auto it = g_cache.find(key);
    if (it == g_cache.end() || !it->second.saved) return -1;
    Chunk& c = it->second;
    return c.smallAt(floorModS(sx, CHUNK * SUB_SCALE),
                     floorModS(sy, CHUNK * SUB_SCALE),
                     floorModS(sz, CHUNK * SUB_SCALE));
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <scene-dir> [large|small|count] [coords...]\n", argv[0]);
        return 2;
    }
    std::string dir = argv[1];
    // load every set file
    //
    // std::filesystem instead of dirent: this tool is compiled with MSVC on
    // Windows as well, and dirent.h does not exist there.
    std::error_code ec;
    std::filesystem::path dirPath(dir);
    if (!std::filesystem::is_directory(dirPath, ec)) {
        std::fprintf(stderr, "cannot open %s\n", dir.c_str());
        return 2;
    }
    std::vector<std::tuple<int64_t,int64_t,int64_t>> sets;
    for (const auto& entry : std::filesystem::directory_iterator(dirPath, ec)) {
        long long sx, sy, sz; char suffix;
        if (std::sscanf(entry.path().filename().string().c_str(),
                        "set_%lld_%lld_%lld.bin%c", &sx, &sy, &sz, &suffix) != 3)
            continue;
        sets.push_back({sx, sy, sz});
    }
    for (auto& k : sets) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/set_%lld_%lld_%lld.bin", dir.c_str(),
                      (long long)std::get<0>(k), (long long)std::get<1>(k),
                      (long long)std::get<2>(k));
        readSetFile(path, std::get<0>(k), std::get<1>(k), std::get<2>(k));
    }
    loadJournal(dir + "/journal.bin");

    std::string mode = argc > 2 ? argv[2] : "count";
    if (mode == "count") {
        int chunks = 0, saved = 0;
        long long hist[256] = {};
        for (auto& kv : g_cache) {
            ++chunks;
            if (!kv.second.saved) continue;
            ++saved;
            for (int i = 0; i < CHUNK_CELLS; ++i) ++hist[kv.second.cells[i]];
        }
        std::printf("chunks %d saved %d\n", chunks, saved);
        for (int i = 0; i < 256; ++i)
            if (hist[i]) std::printf("hist %d %lld\n", i, hist[i]);
        return 0;
    }
    bool small = (mode == "small");
    if (argc > 3) {
        for (int i = 3; i + 2 < argc; i += 3) {
            int64_t x = std::strtoll(argv[i], nullptr, 10);
            int64_t y = std::strtoll(argv[i + 1], nullptr, 10);
            int64_t z = std::strtoll(argv[i + 2], nullptr, 10);
            int v = small ? smallAt(x, y, z) : largeAt(x, y, z);
            std::printf("%lld %lld %lld %d\n", (long long)x, (long long)y, (long long)z, v);
        }
        return 0;
    }
    // no coordinates on the command line: read "x y z" triples from stdin
    long long x, y, z;
    while (std::scanf("%lld %lld %lld", &x, &y, &z) == 3) {
        int v = small ? smallAt(x, y, z) : largeAt(x, y, z);
        std::printf("%lld %lld %lld %d\n", x, y, z, v);
    }
    return 0;
}

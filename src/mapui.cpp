// The maps (see mapui.h). Sampler + GL textures + the two draw passes.

#include "mapui.h"
#include "world.h"
#include "terrain.h"         // terrainLODColumn, biomeAtColumn
#include "water.h"           // WATER_SEA_LEVEL
#include "materials.h"       // matIconColor
#include "ui_engine.h"       // rect/drawText/setCol, g_winW/g_winH

#include "platform/keycodes.h"
#include "platform/gl.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <vector>

namespace {

// window size comes from the UI engine (ui_engine.h: g_winW/g_winH)
bool g_fullOpen = false;
bool g_minimapOn = true;      // M toggles
float g_fullAnim = 0.f;       // fullscreen backdrop fade
float g_miniAnim = 0.f;
bool g_needCenter = false;    // (re)center + resample on the next mapTick
World* s_world = nullptr;     // registered by mapTick (game frames only)

// ---------------------------------------------------------- material colours
// Cached once on the main thread: matIconColor lazily builds the built-in
// table, and the sampler threads must only ever read finished data.
float g_matCol[256][3];
bool g_matColReady = false;
void buildMatColors() {
    for (int m = 0; m < 256; ++m)
        matIconColor((uint8_t)m, g_matCol[m][0], g_matCol[m][1], g_matCol[m][2]);
    g_matColReady = true;
}

// ------------------------------------------------------------ edit overlay
// One column of the cached-chunk snapshot (see mapui.h): the topmost
// non-empty block, or found=0 when the cache had nothing for it.
struct OvCol {
    int32_t  top = 0;
    uint8_t  mat = 0;
    uint8_t  water = 0;
    uint8_t  found = 0;
};
struct Overlay {
    std::vector<OvCol> cols;  // row-major from (x0, z0)
    int64_t x0 = 0, z0 = 0;   // absolute block origin (min X / min Z)
    int     w = 0, h = 0;     // in blocks
    bool    empty() const { return w <= 0 || h <= 0; }
    const OvCol* at(int64_t bx, int64_t bz) const {
        int64_t dx = bx - x0, dz = bz - z0;
        if (dx < 0 || dz < 0 || dx >= w || dz >= h) return nullptr;
        return &cols[(size_t)(dz * w + dx)];
    }
};

int64_t floorDiv64(int64_t v, int64_t d) {
    int64_t q = v / d;
    if ((v % d != 0) && ((v < 0) != (d < 0))) --q;
    return q;
}

// The topmost material of one subdivided cell (small-grid scan, top-down),
// or 0 when the sub-grid is empty.
uint8_t subTopMat(const Chunk& ch, int lx, int ly, int lz) {
    int ci = (lz * CHUNK + ly) * CHUNK + lx;
    int slot = ch.subdiv[ci];
    if (slot < 0) return 0;
    const uint8_t* g = &ch.sub[(size_t)slot * SUB_CELLS];
    // top-down over the cell's small grid: sy high to low, then z, then x
    for (int sy = SUB_SCALE - 1; sy >= 0; --sy)
        for (int sz = 0; sz < SUB_SCALE; ++sz)
            for (int sx = 0; sx < SUB_SCALE; ++sx) {
                uint8_t m = g[(sz * SUB_SCALE + sy) * SUB_SCALE + sx];
                if (m != MAT_EMPTY) return m;
            }
    return 0;
}

// Snapshot the cached chunks over the requested block rectangle (clipped to
// the fine render window, which is where cached chunks live anyway).
// Main thread only: it walks the world's chunk cache.
void buildOverlay(World& w, int64_t fx0, int64_t fz0, int fw, int fh,
                  Overlay& ov) {
    int64_t wx0 = w.winCX * CHUNK, wz0 = w.winCZ * CHUNK;
    int64_t wx1 = wx0 + (int64_t)w.winChunksX * CHUNK;
    int64_t wz1 = wz0 + (int64_t)w.winChunksZ * CHUNK;
    ov.x0 = std::max(fx0, wx0);
    ov.z0 = std::max(fz0, wz0);
    int64_t x1 = std::min(fx0 + fw, wx1);
    int64_t z1 = std::min(fz0 + fh, wz1);
    ov.w = (int)(x1 - ov.x0);
    ov.h = (int)(z1 - ov.z0);
    if (ov.w <= 0 || ov.h <= 0) { ov.w = ov.h = 0; return; }
    ov.cols.assign((size_t)ov.w * ov.h, OvCol{});
    // the chunk-Y range to scan: the whole window height, top-down
    const int64_t cyTop = w.winCY + w.winChunksY - 1;
    const int64_t cyBot = w.winCY;
    int64_t cx0 = floorDiv64(ov.x0, CHUNK);
    int64_t cz0 = floorDiv64(ov.z0, CHUNK);
    int64_t cx1 = floorDiv64(x1 - 1, CHUNK);
    int64_t cz1 = floorDiv64(z1 - 1, CHUNK);
    for (int64_t cz = cz0; cz <= cz1; ++cz)
        for (int64_t cx = cx0; cx <= cx1; ++cx) {
            // the in-overlay rectangle this chunk covers
            int bx0 = (int)(cx * CHUNK - ov.x0), bz0 = (int)(cz * CHUNK - ov.z0);
            int lx0 = std::max(0, -bx0), lz0 = std::max(0, -bz0);
            int lx1 = std::min(CHUNK, ov.w - bx0), lz1 = std::min(CHUNK, ov.h - bz0);
            if (lx0 >= lx1 || lz0 >= lz1) continue;
            for (int64_t cy = cyTop; cy >= cyBot; --cy) {
                const Chunk* ch = w.findChunk(cx, cy, cz);
                if (!ch) continue;
                bool anyNew = false;
                for (int lz = lz0; lz < lz1; ++lz)
                    for (int lx = lx0; lx < lx1; ++lx) {
                        OvCol& o = ov.cols[(size_t)((bz0 + lz) * ov.w + bx0 + lx)];
                        if (o.found) continue;
                        for (int ly = CHUNK - 1; ly >= 0; --ly) {
                            int ci = (lz * CHUNK + ly) * CHUNK + lx;
                            uint8_t m = ch->cells[ci];
                            if (m == MAT_EMPTY) continue;
                            if (m == MAT_SUBDIV) {
                                uint8_t sm = subTopMat(*ch, lx, ly, lz);
                                if (!sm) continue;
                                m = sm;
                            }
                            o.top = (int32_t)(cy * CHUNK + ly);
                            o.mat = m;
                            o.water = (m == MAT_WATER ||
                                       o.top < WATER_SEA_LEVEL - 1) ? 1 : 0;
                            o.found = 1;
                            anyNew = true;
                            break;
                        }
                    }
                if (!anyNew) {
                    // nothing new in this chunk layer and everything below
                    // only thickens the terrain: a fully-found chunk is done
                    bool all = true;
                    for (int lz = lz0; lz < lz1 && all; ++lz)
                        for (int lx = lx0; lx < lx1; ++lx)
                            if (!ov.cols[(size_t)((bz0 + lz) * ov.w + bx0 + lx)].found) {
                                all = false; break;
                            }
                    if (all) break;
                }
            }
        }
}

// ------------------------------------------------------------ image + colors
struct MapImg {
    int w = 0, h = 0, bpp = 1;       // bpp = blocks per pixel
    int64_t cx = 0, cz = 0;          // the centre block of the sampled field
    std::vector<uint8_t> rgba;       // GL-ready (row 0 = bottom)
    bool valid = false;
};

struct MapReq {
    int64_t cx = 0, cz = 0;          // centre block of the field
    int bpp = 1, w = 0, h = 0;
};

// the worker-side sample of one request (pure: overlay copy + generator)
MapImg sampleMap(MapReq r, Overlay ov, std::atomic<int>* prog) {
    MapImg img;
    img.w = r.w; img.h = r.h; img.bpp = r.bpp;
    img.cx = r.cx; img.cz = r.cz;
    const int n = r.w * r.h;
    std::vector<int32_t> top((size_t)n);
    std::vector<uint8_t> mat((size_t)n);
    std::vector<uint8_t> water((size_t)n);
    const int64_t wx0 = r.cx - (int64_t)r.w * r.bpp / 2;
    const int64_t wz0 = r.cz - (int64_t)r.h * r.bpp / 2;
    for (int j = 0; j < r.h; ++j) {
        for (int i = 0; i < r.w; ++i) {
            // pixel centre in block coords; row 0 = bottom = +Z (south)
            int64_t bx = wx0 + ((int64_t)i * r.bpp + r.bpp / 2);
            int64_t bz = wz0 + ((int64_t)j * r.bpp + r.bpp / 2);
            int idx = j * r.w + i;
            const OvCol* oc = ov.at(bx, bz);
            if (oc && oc->found) {
                top[idx] = oc->top;
                mat[idx] = oc->mat;
                water[idx] = oc->water;
            } else {
                int t; uint8_t s; bool wtr;
                terrainLODColumn(bx, bz, t, s, wtr);
                top[idx] = t;
                mat[idx] = s;
                water[idx] = wtr ? 1 : 0;
            }
        }
        if (prog) prog->store((j + 1) * 64 / r.h, std::memory_order_relaxed);
    }
    // hillshade + water tint -> RGBA (row 0 = bottom, GL convention)
    img.rgba.assign((size_t)n * 4, 0);
    auto topAt = [&](int i, int j) -> int {
        if (i < 0 || j < 0 || i >= r.w || j >= r.h) {
            // beyond the edge: sample the generator so the border shading
            // has real neighbours
            int64_t bx = wx0 + ((int64_t)i * r.bpp + r.bpp / 2);
            int64_t bz = wz0 + ((int64_t)j * r.bpp + r.bpp / 2);
            int t; uint8_t s; bool wtr;
            terrainLODColumn(bx, bz, t, s, wtr);
            return wtr ? (WATER_SEA_LEVEL - 1) : t;
        }
        int idx = j * r.w + i;
        return water[idx] ? (WATER_SEA_LEVEL - 1) : top[idx];
    };
    for (int j = 0; j < r.h; ++j)
        for (int i = 0; i < r.w; ++i) {
            int idx = j * r.w + i;
            float rC, gC, bC;
            if (water[idx]) {
                // flat sea with a depth tint (Beer-Lambert-ish, by eye)
                int depth = (WATER_SEA_LEVEL - 1) - top[idx];
                if (depth < 0) depth = 0;
                float k = std::min(1.f, depth / 24.f);
                rC = 0.30f - 0.22f * k;
                gC = 0.58f - 0.34f * k;
                bC = 0.66f - 0.24f * k;
            } else {
                int m = mat[idx];
                if (m < 0 || m > 255) m = 0;
                rC = g_matCol[m][0]; gC = g_matCol[m][1]; bC = g_matCol[m][2];
                // relief: light from the north-west (screen top-left)
                float dN = (float)(topAt(i, j + 1) - top[idx]);
                float dW = (float)(topAt(i - 1, j) - top[idx]);
                float sh = 0.78f + 0.045f * dN + 0.045f * dW;
                if (sh < 0.55f) sh = 0.55f;
                if (sh > 1.25f) sh = 1.25f;
                // altitude lift: high ground reads brighter
                float alt = std::min(1.f, std::max(0.f,
                            (top[idx] - (float)WATER_SEA_LEVEL) / 90.f));
                sh *= 0.92f + 0.16f * alt;
                rC *= sh; gC *= sh; bC *= sh;
            }
            uint8_t* px = &img.rgba[(size_t)idx * 4];
            px[0] = (uint8_t)(std::min(1.f, std::max(0.f, rC)) * 255.f + 0.5f);
            px[1] = (uint8_t)(std::min(1.f, std::max(0.f, gC)) * 255.f + 0.5f);
            px[2] = (uint8_t)(std::min(1.f, std::max(0.f, bC)) * 255.f + 0.5f);
            px[3] = 255;
        }
    img.valid = true;
    if (prog) prog->store(100, std::memory_order_relaxed);
    return img;
}

// ------------------------------------------------------------ sampler
struct Sampler {
    std::future<MapImg> fut;
    std::atomic<int> prog{100};
    MapReq pending;
    bool pendingSet = false;
    MapImg cur;
    bool fresh = false;         // cur swapped in since the last upload

    bool busy() const { return fut.valid(); }

    void clear() {
        if (fut.valid()) { fut.wait(); fut = {}; }
        pendingSet = false;
        cur = MapImg{};
    }

    void spawn(MapReq r, Overlay ov) {
        prog.store(0, std::memory_order_relaxed);
        std::atomic<int>* p = &prog;
        fut = std::async(std::launch::async,
                         [r, ov = std::move(ov), p]() { return sampleMap(r, ov, p); });
    }
    void request(MapReq r, World& w) {
        if (fut.valid()) { pending = r; pendingSet = true; return; }
        Overlay ov;
        int64_t fx0 = r.cx - (int64_t)r.w * r.bpp / 2;
        int64_t fz0 = r.cz - (int64_t)r.h * r.bpp / 2;
        buildOverlay(w, fx0, fz0, r.w * r.bpp, r.h * r.bpp, ov);
        spawn(r, std::move(ov));
    }
    void tick(World& w) {
        if (!fut.valid()) return;
        if (fut.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return;
        cur = fut.get();
        fresh = true;
        if (pendingSet) {
            pendingSet = false;
            MapReq r = pending;
            request(r, w);
        }
    }
    void shutdown() {
        if (fut.valid()) { fut.wait(); fut = {}; }
    }
    void upload(GLuint& tex, const char* cachePath = nullptr) {
        if (!fresh || !cur.valid || !g_matColReady) return;
        fresh = false;
        if (!tex) {
            glGenTextures(1, &tex);
            glBindTexture(GL_TEXTURE_2D, tex);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        }
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, cur.w, cur.h, 0, GL_RGBA,
                     GL_UNSIGNED_BYTE, cur.rgba.data());
        if (cachePath && *cachePath) {
            if (FILE* f = fopen(cachePath, "wb")) {
                uint32_t magic = 0x50414D56u; // 'VMAP'
                fwrite(&magic, 4, 1, f);
                fwrite(&cur.cx, sizeof(cur.cx), 1, f);
                fwrite(&cur.cz, sizeof(cur.cz), 1, f);
                fwrite(&cur.bpp, sizeof(cur.bpp), 1, f);
                fwrite(&cur.w, sizeof(cur.w), 1, f);
                fwrite(&cur.h, sizeof(cur.h), 1, f);
                fwrite(cur.rgba.data(), 1, cur.rgba.size(), f);
                fclose(f);
            }
        }
    }
    bool loadCache(const char* cachePath) {
        if (!cachePath || !*cachePath) return false;
        FILE* f = fopen(cachePath, "rb");
        if (!f) return false;
        uint32_t magic = 0;
        int64_t cx = 0, cz = 0;
        int bpp = 0, w = 0, h = 0;
        bool ok = fread(&magic, 4, 1, f) == 1 && magic == 0x50414D56u &&
                  fread(&cx, sizeof(cx), 1, f) == 1 &&
                  fread(&cz, sizeof(cz), 1, f) == 1 &&
                  fread(&bpp, sizeof(bpp), 1, f) == 1 &&
                  fread(&w, sizeof(w), 1, f) == 1 &&
                  fread(&h, sizeof(h), 1, f) == 1 &&
                  bpp >= 1 && bpp <= 128 &&   // 128 = the widest FULL_BPPS step
                  w > 0 && h > 0 && w <= 4096 && h <= 4096;
        if (ok) {
            cur.cx = cx; cur.cz = cz; cur.bpp = bpp; cur.w = w; cur.h = h;
            cur.rgba.resize((size_t)w * h * 4);
            ok = fread(cur.rgba.data(), 1, cur.rgba.size(), f) == cur.rgba.size();
        }
        fclose(f);
        if (ok) { cur.valid = true; fresh = true; }
        else cur.valid = false;
        return ok;
    }
};

// ------------------------------------------------------------ minimap state
constexpr int MINI_PX = 176;        // image size (1 block / px)
Sampler g_mini;
GLuint g_miniTex = 0;
double g_miniLastX = 1e30, g_miniLastZ = 1e30;   // last sampled centre
double g_miniTimer = 1.0;
// the player the markers track (set every frame by mapTick)
double g_pX = 0, g_pY = 0, g_pZ = 0, g_pYaw = 0;

// ------------------------------------------------------------ fullscreen state
constexpr int FULL_PX = 512;        // image size (fast sampling, scaled to fullscreen)
constexpr int FULL_BPPS[] = { 1, 2, 4, 8, 16, 32, 64, 128 };
constexpr int FULL_BPP_N = (int)(sizeof(FULL_BPPS) / sizeof(FULL_BPPS[0]));
Sampler g_full;
GLuint g_fullTex = 0;
double g_fullCx = 0, g_fullCz = 0;  // requested view centre (blocks, exact)
int g_fullBppIdx = 1;               // default 2 blocks/px
bool g_dragging = false;
int g_dragX = 0, g_dragY = 0;
double g_dragCx = 0, g_dragCz = 0;

int fullBpp() { return FULL_BPPS[g_fullBppIdx]; }

void fullRefresh() {
    if (!s_world) return;
    MapReq r;
    r.cx = (int64_t)std::floor(g_fullCx);
    r.cz = (int64_t)std::floor(g_fullCz);
    r.bpp = fullBpp();
    r.w = r.h = FULL_PX;
    g_full.request(r, *s_world);
}

// one textured quad in the UI ortho space (y up from the bottom edge)
void drawTexQuadUV(GLuint tex, float x, float y, float w, float h,
                   float u0, float v0, float u1, float v1, float alpha) {
    if (!tex) return;
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, tex);
    setCol(1.f, 1.f, 1.f, alpha);
    glBegin(GL_QUADS);
    glTexCoord2f(u0, v0); glVertex2f(x, y);
    glTexCoord2f(u1, v0); glVertex2f(x + w, y);
    glTexCoord2f(u1, v1); glVertex2f(x + w, y + h);
    glTexCoord2f(u0, v1); glVertex2f(x, y + h);
    glEnd();
    glDisable(GL_TEXTURE_2D);
}

void drawTexQuad(GLuint tex, float x, float y, float w, float h, float alpha) {
    drawTexQuadUV(tex, x, y, w, h, 0.f, 0.f, 1.f, 1.f, alpha);
}

// the player heading marker: an arrow pointing along the view direction.
// Screen up is north (-Z) and screen right is east (+X), so a look vector
// (sin yaw, -cos yaw) maps to the screen vector (sin yaw, cos yaw).
void drawPlayerArrow(float cx, float cy, float scale, float alpha) {
    const float dx = sinf(g_pYaw);
    const float dy = cosf(g_pYaw);          // screen direction, normalised
    const float px = -dy, py = dx;          // its right perpendicular
    const float L = 11.f * scale, W2 = 6.f * scale, B = 7.f * scale;
    setCol(0.05f, 0.25f, 0.22f, alpha * 0.85f);
    glBegin(GL_TRIANGLES);   // dark outline first, slightly larger
    glVertex2f(cx + dx * (L + 2.f), cy + dy * (L + 2.f));
    glVertex2f(cx - dx * (B + 2.f) + px * (W2 + 2.f), cy - dy * (B + 2.f) + py * (W2 + 2.f));
    glVertex2f(cx - dx * (B + 2.f) - px * (W2 + 2.f), cy - dy * (B + 2.f) - py * (W2 + 2.f));
    glEnd();
    setCol(0.55f, 1.f, 0.9f, alpha);
    glBegin(GL_TRIANGLES);
    glVertex2f(cx + dx * L, cy + dy * L);
    glVertex2f(cx - dx * B + px * W2, cy - dy * B + py * W2);
    glVertex2f(cx - dx * B - px * W2, cy - dy * B - py * W2);
    glEnd();
}

const char* biomeName(int b) {
    switch (b) {
        case BIOME_ICE_SHEET: return "ice sheet";
        case BIOME_TUNDRA:    return "tundra";
        case BIOME_TAIGA:     return "taiga";
        case BIOME_TEMPERATE_GRASSLAND: return "grassland";
        case BIOME_TEMPERATE_FOREST:    return "forest";
        case BIOME_TEMPERATE_RAINFOREST:return "rainforest";
        case BIOME_DESERT:    return "desert";
        case BIOME_SAVANNA:   return "savanna";
        case BIOME_TROPICAL_SEASONAL_FOREST: return "tropical forest";
        case BIOME_TROPICAL_RAINFOREST: return "jungle";
        case BIOME_BEACH:     return "beach";
        case BIOME_MOUNTAIN:  return "mountain";
        case BIOME_PEAK:      return "peak";
        default:              return "";
    }
}

} // namespace

// ------------------------------------------------------------ public API
void mapInit(int winW, int winH) {
    (void)winW; (void)winH;   // the engine owns g_winW/g_winH
    buildMatColors();
    g_fullOpen = false;
    g_minimapOn = true;
    g_fullAnim = g_miniAnim = 0.f;
    g_needCenter = false;
    g_miniLastX = g_miniLastZ = 1e30;
    g_miniTimer = 1.0;
}

void mapShutdown() {
    g_mini.shutdown();
    g_full.shutdown();
    if (g_miniTex) { glDeleteTextures(1, &g_miniTex); g_miniTex = 0; }
    if (g_fullTex) { glDeleteTextures(1, &g_fullTex); g_fullTex = 0; }
}

// a new scene was opened: drop the sampled images (they show the old world)
void mapReset() {
    g_mini.clear();
    g_full.clear();
    g_miniLastX = g_miniLastZ = 1e30;
    g_miniTimer = 1.0;
    if (g_fullOpen) g_needCenter = true;
}

bool mapFullscreenOpen() { return g_fullOpen; }

void mapSetFullscreen(bool open) {
    if (open == g_fullOpen) return;
    g_fullOpen = open;
    if (open) g_needCenter = true;   // (re)centre + resample on the next tick
    else      g_dragging = false;
}

bool mapMinimapEnabled() { return g_minimapOn; }
void mapToggleMinimap() { g_minimapOn = !g_minimapOn; }

bool mapSamplingBusy() { return g_full.busy() || g_mini.busy(); }

void mapTick(World& w, double absX, double absY, double absZ, float yaw, float dt) {
    s_world = &w;
    g_pX = absX; g_pY = absY; g_pZ = absZ; g_pYaw = yaw;
    if (dt <= 0.f || dt > 0.5f) dt = 1.f / 60.f;
    // fade animations
    {
        float k = 1.f - expf(-dt / 0.08f);
        g_miniAnim += ((g_minimapOn && !g_fullOpen ? 1.f : 0.f) - g_miniAnim) * k;
        g_fullAnim += ((g_fullOpen ? 1.f : 0.f) - g_fullAnim) * k;
    }
    // poll finished samples (also starts any coalesced follow-up request)
    g_mini.tick(w);
    g_full.tick(w);
    if (g_needCenter) {
        g_needCenter = false;
        g_fullCx = g_pX;
        g_fullCz = g_pZ;
        fullRefresh();
    }
    // the minimap follows the player: refresh while moving (once a second,
    // and only when the view actually drifted)
    g_miniTimer += dt;
    double drift = std::max(fabs(absX - g_miniLastX), fabs(absZ - g_miniLastZ));
    if (!g_mini.busy() && g_miniTimer > 1.0 && drift > 2.0 && g_miniAnim > 0.2f) {
        g_miniTimer = 0;
        g_miniLastX = absX;
        g_miniLastZ = absZ;
        MapReq r;
        r.cx = (int64_t)std::floor(absX);
        r.cz = (int64_t)std::floor(absZ);
        r.bpp = 1; r.w = r.h = MINI_PX;
        g_mini.request(r, w);
    }
}

void mapKey(int keysym) {
    switch (keysym) {
        case KEY_ESCAPE:
        case KEY_RETURN: case KEY_KP_ENTER:
            mapSetFullscreen(false);
            return;
        case KEY_r: case KEY_R:
            g_fullCx = g_pX;
            g_fullCz = g_pZ;
            fullRefresh();
            return;
        case KEY_PLUS: case KEY_EQUAL: case KEY_KP_ADD:
            if (g_fullBppIdx > 0) { --g_fullBppIdx; fullRefresh(); }
            return;
        case KEY_MINUS: case KEY_UNDERSCORE: case KEY_KP_SUBTRACT:
            if (g_fullBppIdx < FULL_BPP_N - 1) { ++g_fullBppIdx; fullRefresh(); }
            return;
        default: break;
    }
    // WASD / arrows pan (a quarter of the visible field)
    const double step = FULL_PX * fullBpp() * 0.25;
    double dx = 0, dz = 0;
    switch (keysym) {
        case KEY_w: case KEY_W: case KEY_UP:    dz = -step; break;
        case KEY_s: case KEY_S: case KEY_DOWN:  dz = +step; break;
        case KEY_a: case KEY_A: case KEY_LEFT:  dx = -step; break;
        case KEY_d: case KEY_D: case KEY_RIGHT: dx = +step; break;
        default: return;
    }
    g_fullCx += dx;
    g_fullCz += dz;
    fullRefresh();
}

void mapClick(int x, int y) {
    g_dragging = true;
    g_dragX = x; g_dragY = y;
    g_dragCx = g_fullCx; g_dragCz = g_fullCz;
}

void mapMotion(int x, int y) {
    if (!g_dragging) return;
    // grab-and-drag: the paper follows the pointer, so the view centre
    // (what sits under the middle of the screen) moves against it
    g_fullCx = g_dragCx - (double)(x - g_dragX) * fullBpp();
    g_fullCz = g_dragCz + (double)(y - g_dragY) * fullBpp();
    // live resample while dragging, throttled (~12x/s) and never while a
    // sample is in flight; the release always lands the exact final view
    static double last = 0;
    double now = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    if (!g_full.busy() && now - last > 0.08) { last = now; fullRefresh(); }
}

void mapRelease(int x, int y) {
    if (!g_dragging) return;
    g_dragging = false;
    g_fullCx = g_dragCx - (double)(x - g_dragX) * fullBpp();
    g_fullCz = g_dragCz + (double)(y - g_dragY) * fullBpp();
    fullRefresh();
}

void mapFocusOut() { g_dragging = false; }

void mapWheel(int dir) {
    if (dir > 0) { if (g_fullBppIdx > 0) { --g_fullBppIdx; fullRefresh(); } }
    else         { if (g_fullBppIdx < FULL_BPP_N - 1) { ++g_fullBppIdx; fullRefresh(); } }
}

// ------------------------------------------------------------ minimap draw
void mapDrawMinimap() {
    if (g_miniAnim <= 0.002f) return;
    g_mini.upload(g_miniTex);
    const float a = g_miniAnim;
    const float pad = 8.f;
    const float size = (float)MINI_PX;
    const float slide = (1.f - a) * 20.f;   // eases in from the top-right
    const float x = (float)g_winW - size - 18.f - slide;
    const float y = (float)g_winH - size - 26.f;

    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    glOrtho(0, g_winW, 0, g_winH, -1, 1);
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    glDisable(GL_TEXTURE_2D);

    // frame + backdrop
    rect(x - pad, y - pad, size + pad * 2, size + pad * 2,
         0.02f, 0.03f, 0.04f, 0.62f * a);
    if (g_miniTex)
        drawTexQuad(g_miniTex, x, y, size, size, a);
    else {
        rect(x, y, size, size, 0.08f, 0.10f, 0.12f, 0.5f * a);
        setCol(0.6f, 0.7f, 0.75f, a);
        drawTextCentered(x + size * 0.5f, y + size * 0.5f, 1.3f, "scanning...");
    }
    borderRect(x, y, size, size, 1.5f, 0.55f, 0.65f, 0.68f, 0.9f * a);

    // the player marker sits at the exact position inside the sampled field
    if (g_miniTex && g_mini.cur.valid) {
        double fx = g_pX - (double)g_mini.cur.cx;
        double fz = g_pZ - (double)g_mini.cur.cz;
        float mx = (float)(fx / g_mini.cur.bpp) + size * 0.5f + x;
        float mz = (float)(fz / g_mini.cur.bpp) + size * 0.5f + y;
        // clip inside the frame so a fast drift keeps the arrow visible
        mx = std::min(x + size - 8.f, std::max(x + 8.f, mx));
        mz = std::min(y + size - 8.f, std::max(y + 8.f, mz));
        drawPlayerArrow(mx, mz, 1.f, a);
    }
    // compass ticks: N (top), E (right), S, W
    setCol(0.95f, 0.95f, 0.98f, 0.9f * a);
    drawTextCentered(x + size * 0.5f, y + size - 14.f, 1.2f, "N");
    drawTextCentered(x + size - 10.f, y + size * 0.5f, 1.2f, "E");
    drawTextCentered(x + size * 0.5f, y + 12.f, 1.2f, "S");
    drawTextCentered(x + 10.f, y + size * 0.5f, 1.2f, "W");
}

// ------------------------------------------------------------ fullscreen draw
void mapDrawFullscreen() {
    if (g_fullAnim <= 0.002f) return;
    std::string cachePath;
    if (s_world && !s_world->sceneDirectory().empty())
        cachePath = s_world->sceneDirectory() + "/mapcache.bin";
    if (!g_full.cur.valid && !cachePath.empty())
        g_full.loadCache(cachePath.c_str());
    g_full.upload(g_fullTex, cachePath.empty() ? nullptr : cachePath.c_str());
    const float a = g_fullAnim;

    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    glOrtho(0, g_winW, 0, g_winH, -1, 1);
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    glDisable(GL_TEXTURE_2D);

    // backdrop over the whole window
    rect(0.f, 0.f, (float)g_winW, (float)g_winH, 0.03f, 0.04f, 0.05f, 0.94f * a);

    const float x = 0.f;
    const float y = 0.f;
    const float w = (float)g_winW;
    const float h = (float)g_winH;

    if (g_fullTex) {
        float u0 = 0.f, v0 = 0.f, u1 = 1.f, v1 = 1.f;
        if (w >= h && w > 0.f) {
            float asp = h / w;
            v0 = 0.5f - 0.5f * asp;
            v1 = 0.5f + 0.5f * asp;
        } else if (h > w && h > 0.f) {
            float asp = w / h;
            u0 = 0.5f - 0.5f * asp;
            u1 = 0.5f + 0.5f * asp;
        }
        drawTexQuadUV(g_fullTex, x, y, w, h, u0, v0, u1, v1, a);
    } else {
        rect(x, y, w, h, 0.08f, 0.10f, 0.12f, a);
        setCol(0.6f, 0.7f, 0.75f, a);
        drawTextCentered(x + w * 0.5f, y + h * 0.5f, 1.6f,
                         "scanning terrain...");
    }
    borderRect(x, y, w, h, 2.f, 0.55f, 0.65f, 0.68f, 0.95f * a);

    // scale bar: a round number of blocks that stays a sane pixel length
    {
        int barBlocks = 64;
        while (barBlocks / fullBpp() < 40 && barBlocks < 65536) barBlocks *= 2;
        float barPx = (float)(barBlocks / fullBpp());
        float bx0 = x + 24.f, by0 = y + 18.f;
        rect(bx0, by0, barPx, 4.f, 1.f, 1.f, 1.f, 0.85f * a);
        char sb[48];
        snprintf(sb, sizeof(sb), "%d blocks", barBlocks);
        setCol(0.9f, 0.93f, 0.95f, a);
        drawText(bx0, by0 + 8.f, 1.2f, sb);
    }

    // the player marker (or an edge pointer when panned away)
    if (g_fullTex && g_full.cur.valid) {
        double fx = g_pX - (double)g_full.cur.cx;
        double fz = g_pZ - (double)g_full.cur.cz;
        float pxScale = std::max(w, h) / (float)FULL_PX;
        float mx = (float)(fx / g_full.cur.bpp) * pxScale + w * 0.5f + x;
        float mz = (float)(fz / g_full.cur.bpp) * pxScale + h * 0.5f + y;
        bool inside = mx >= x + 6.f && mx < x + w - 6.f &&
                      mz >= y + 6.f && mz < y + h - 6.f;
        if (inside) {
            drawPlayerArrow(mx, mz, 1.5f, a);
        } else {
            // clamp to the border and point the way
            float cx = std::min(x + w - 14.f, std::max(x + 14.f, mx));
            float cz = std::min(y + h - 14.f, std::max(y + 14.f, mz));
            float dx = mx - cx, dz = mz - cz;
            float dl = std::sqrt(dx * dx + dz * dz);
            if (dl > 0.001f) { dx /= dl; dz /= dl; }
            setCol(0.95f, 0.85f, 0.4f, 0.95f * a);
            glBegin(GL_TRIANGLES);
            glVertex2f(cx + dx * 12.f, cz + dz * 12.f);
            glVertex2f(cx - dx * 5.f - dz * 7.f, cz - dz * 5.f + dx * 7.f);
            glVertex2f(cx - dx * 5.f + dz * 7.f, cz - dz * 5.f - dx * 7.f);
            glEnd();
        }
    }

    // header: position, biome, controls + sampling progress, drawn INSIDE
    // the map's top edge (a 720p window leaves no room above a 600px map)
    {
        char l1[128], l2[160];
        int64_t bx = (int64_t)std::floor(g_pX);
        int64_t by = (int64_t)std::floor(g_pY);
        int64_t bz = (int64_t)std::floor(g_pZ);
        const char* bio = biomeName(biomeAtColumn(bx, bz));
        snprintf(l1, sizeof(l1), "YOU  %lld  %lld  %lld%s%s%s",
                 (long long)bx, (long long)by, (long long)bz,
                 *bio ? "   biome " : "", bio, g_dragging ? "   panning" : "");
        snprintf(l2, sizeof(l2),
                 "Enter close   wheel zoom (%d blocks/px)   WASD / drag pan   R recenter",
                 fullBpp());
        const float s1 = 1.3f, s2 = 1.15f;
        const float barH = (float)LP_EM * (s1 + s2) + 22.f;
        rect(x, y + h - barH, w, barH, 0.03f, 0.04f, 0.05f, 0.62f * a);
        setCol(0.92f, 0.96f, 0.98f, a);
        drawText(x + 24.f, y + h - barH + 8.f, s1, l1);
        setCol(0.62f, 0.70f, 0.74f, a);
        drawText(x + 24.f, y + h - (float)LP_EM * s2 - 4.f, s2, l2);
        if (g_full.busy()) {
            char pb[64];
            snprintf(pb, sizeof(pb), "scanning %d%%",
                     g_full.prog.load(std::memory_order_relaxed));
            setCol(0.55f, 0.9f, 0.8f, a);
            drawText(x + w - (float)textW(pb, s2) - 24.f,
                     y + h - (float)LP_EM * s2 - 4.f, s2, pb);
        }
    }
}

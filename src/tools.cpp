#include "tools.h"
#include "savegame.h"
#include "materials.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

int g_tool = TOOL_SINGLE;
int g_brushKind = BRUSH_FREE;
int g_defineKind = DEFINE_CURSOR;
int g_brushSize = 3;
BoxSel g_sel;
bool g_selDragging = false;

const char* toolName(int t) {
    switch (t) {
        case TOOL_SINGLE: return "SINGLE";
        case TOOL_BRUSH:  return "BRUSH";
        default:          return "DEFINE";
    }
}
const char* brushKindName(int k) {
    return k == BRUSH_FREE ? "FREE" : "SPHERE";
}
const char* defineKindName(int k) {
    return k == DEFINE_HAND ? "HAND" : "CURSOR";
}

void BoxSel::set(int ax, int ay, int az, int bx, int by, int bz) {
    x0 = std::min(ax, bx); y0 = std::min(ay, by); z0 = std::min(az, bz);
    x1 = std::max(ax, bx); y1 = std::max(ay, by); z1 = std::max(az, bz);
    // the anchor follows the box (the parameters shadow the members, so the
    // members are named explicitly)
    this->ax = x0; this->ay = y0; this->az = z0;
    active = true;
}

// The drag starts here: the anchor is the cell under the crosshair at the
// moment of the press, so the box always grows from that corner.
void BoxSel::beginDrag(int x, int y, int z) {
    ax = x; ay = y; az = z;
    x0 = x1 = x; y0 = y1 = y; z0 = z1 = z;
    active = true;
}

// Grow the box towards the cursor cell, keeping the anchor where it is.
void BoxSel::dragTo(int x, int y, int z) {
    x0 = std::min(ax, x); x1 = std::max(ax, x);
    y0 = std::min(ay, y); y1 = std::max(ay, y);
    z0 = std::min(az, z); z1 = std::max(az, z);
    active = true;
}

// The large cell the pick refers to: the hit cell for a hit, else the cell
// the ray ended in (so a brush can paint on air too).
bool pickLargeCell(World& w, const Pick& pk, int& cx, int& cy, int& cz) {
    (void)w;
    if (pk.hit) { cx = pk.cx; cy = pk.cy; cz = pk.cz; return true; }
    // pk.px/py/pz are already window-local block coordinates. Dividing by
    // CHUNK moved an air selection eight times closer to the origin.
    cx = (int)floorf(pk.px);
    cy = (int)floorf(pk.py);
    cz = (int)floorf(pk.pz);
    return true;
}

// ---- one brush dab ---------------------------------------------------------
// The free brush is a cube of g_brushSize large blocks centred on the picked
// cell; the shape brush is the inscribed sphere. Erasing writes MAT_EMPTY.
bool brushDab(World& w, const Pick& pk, uint8_t mat) {
    if (!pk.hit) return false;
    int cx, cy, cz;
    pickLargeCell(w, pk, cx, cy, cz);
    const int lo = -(g_brushSize / 2);
    const int hi = lo + g_brushSize - 1;
    bool changed = false;
    for (int dz = lo; dz <= hi; ++dz)
        for (int dy = lo; dy <= hi; ++dy)
            for (int dx = lo; dx <= hi; ++dx) {
                if (g_brushKind == BRUSH_SHAPE) {
                    float fx = (float)dx, fy = (float)dy, fz = (float)dz;
                    float rad = (float)g_brushSize * 0.5f - 0.01f;
                    if (fx * fx + fy * fy + fz * fz > rad * rad) continue;
                }
                int x = cx + dx, y = cy + dy, z = cz + dz;
                if (x < 0 || y < 0 || z < 0 || x >= w.winChunksX * CHUNK ||
                    y >= w.winChunksY * CHUNK || z >= w.winChunksZ * CHUNK)
                    continue;
                if (w.setLargeLocal(x, y, z, mat)) {
                    changed = true;
                    save_journal_large(w.originBlockX() + x, w.originBlockY() + y,
                                       w.originBlockZ() + z, mat);
                }
            }
    return changed;
}

// ---- selection transforms --------------------------------------------------
namespace {

// Read the box's small cells (SUB_SCALE per large cell, x-fastest layout
// idx = (z*sy8 + y)*sx8 + x). False when the box leaves the window.
bool readBox(World& w, const BoxSel& s, std::vector<uint8_t>& cells,
             int& sx8, int& sy8, int& sz8) {
    sx8 = s.sx() * SUB_SCALE; sy8 = s.sy() * SUB_SCALE; sz8 = s.sz() * SUB_SCALE;
    if ((size_t)sx8 * sy8 * sz8 > 64u * 1024 * 1024) return false;
    cells.assign((size_t)sx8 * sy8 * sz8, MAT_EMPTY);
    const int limx = w.winChunksX * CHUNK * SUB_SCALE,
              limy = w.winChunksY * CHUNK * SUB_SCALE,
              limz = w.winChunksZ * CHUNK * SUB_SCALE;
    if (s.x0 * SUB_SCALE < 0 || s.y0 * SUB_SCALE < 0 || s.z0 * SUB_SCALE < 0 ||
        s.x1 * SUB_SCALE + SUB_SCALE > limx ||
        s.y1 * SUB_SCALE + SUB_SCALE > limy ||
        s.z1 * SUB_SCALE + SUB_SCALE > limz)
        return false;
    for (int z = 0; z < sz8; ++z)
        for (int y = 0; y < sy8; ++y)
            for (int x = 0; x < sx8; ++x)
                cells[((size_t)z * sy8 + y) * sx8 + x] =
                    w.voxelAtSmall(s.x0 * SUB_SCALE + x, s.y0 * SUB_SCALE + y,
                                   s.z0 * SUB_SCALE + z);
    return true;
}

inline uint8_t at(const std::vector<uint8_t>& c, int sx8, int sy8, int x, int y, int z) {
    return c[((size_t)z * sy8 + y) * sx8 + x];
}

// Write a small-cell buffer into the world, journalling the coarsest record
// per region (large cell / medium group / small cell), like the SDK does.
bool writeBox(World& w, int lx0, int ly0, int lz0, const std::vector<uint8_t>& cells,
              int sx8, int sy8, int sz8) {
    const int64_t obx = w.originBlockX(), oby = w.originBlockY(),
                  obz = w.originBlockZ();
    const int limx = w.winChunksX * CHUNK * SUB_SCALE,
              limy = w.winChunksY * CHUNK * SUB_SCALE,
              limz = w.winChunksZ * CHUNK * SUB_SCALE;
    if (lx0 < 0 || ly0 < 0 || lz0 < 0 || lx0 + sx8 > limx || ly0 + sy8 > limy ||
        lz0 + sz8 > limz)
        return false;
    bool changed = false;
    for (int bz = 0; bz < sz8; bz += SUB_SCALE)
        for (int by = 0; by < sy8; by += SUB_SCALE)
            for (int bx = 0; bx < sx8; bx += SUB_SCALE) {
                // whole large cell one material (no holes)?
                int um = -1; bool any = false, uniform = true;
                for (int i = 0; i < SUB_CELLS; ++i) {
                    uint8_t m = at(cells, sx8, sy8, bx + i % SUB_SCALE,
                                   by + (i / SUB_SCALE) % SUB_SCALE,
                                   bz + i / (SUB_SCALE * SUB_SCALE));
                    if (m == MAT_EMPTY) { uniform = false; continue; }
                    any = true;
                    if (um == -1) um = m;
                    else if (m != (uint8_t)um) uniform = false;
                }
                int lx = lx0 + bx, ly = ly0 + by, lz = lz0 + bz;
                if (!any) continue;
                if (uniform) {
                    changed |= w.setLargeLocal(lx / SUB_SCALE, ly / SUB_SCALE,
                                               lz / SUB_SCALE, (uint8_t)um);
                    save_journal_large(obx + lx / SUB_SCALE, oby + ly / SUB_SCALE,
                                       obz + lz / SUB_SCALE, (uint8_t)um);
                    continue;
                }
                // mixed cell: medium records for uniform 4x4x4 groups,
                // small records for the rest
                for (int mz = 0; mz < SUB_SCALE; mz += 4)
                    for (int my = 0; my < SUB_SCALE; my += 4)
                        for (int mx = 0; mx < SUB_SCALE; mx += 4) {
                            int gm = -1; bool gany = false, guniform = true;
                            for (int i = 0; i < 64; ++i) {
                                uint8_t m = at(cells, sx8, sy8, bx + mx + i % 4,
                                               by + my + (i / 4) % 4,
                                               bz + mz + i / 16);
                                if (m == MAT_EMPTY) { guniform = false; continue; }
                                gany = true;
                                if (gm == -1) gm = m;
                                else if (m != (uint8_t)gm) guniform = false;
                            }
                            if (!gany) continue;
                            int ax = lx + mx, ay = ly + my, az = lz + mz;
                            if (guniform) {
                                for (int i = 0; i < 64; ++i)
                                    changed |= w.setSmallLocal(ax + i % 4,
                                                               ay + (i / 4) % 4,
                                                               az + i / 16, (uint8_t)gm);
                                save_journal_medium(obx * SUB_SCALE + ax,
                                                    oby * SUB_SCALE + ay,
                                                    obz * SUB_SCALE + az, (uint8_t)gm);
                            } else {
                                for (int i = 0; i < 64; ++i) {
                                    uint8_t m = at(cells, sx8, sy8, bx + mx + i % 4,
                                                   by + my + (i / 4) % 4,
                                                   bz + mz + i / 16);
                                    if (m == MAT_EMPTY) continue;
                                    changed |= w.setSmallLocal(ax + i % 4,
                                                               ay + (i / 4) % 4,
                                                               az + i / 16, m);
                                    save_journal_small(obx * SUB_SCALE + ax + i % 4,
                                                       oby * SUB_SCALE + ay + (i / 4) % 4,
                                                       obz * SUB_SCALE + az + i / 16, m);
                                }
                            }
                        }
            }
    return changed;
}

// clear a box of large cells (mirror + journal); a move leaves no residue
void clearBox(World& w, const BoxSel& s) {
    for (int z = s.z0; z <= s.z1; ++z)
        for (int y = s.y0; y <= s.y1; ++y)
            for (int x = s.x0; x <= s.x1; ++x)
                if (w.setLargeLocal(x, y, z, MAT_EMPTY))
                    save_journal_large(w.originBlockX() + x, w.originBlockY() + y,
                                       w.originBlockZ() + z, MAT_EMPTY);
}

// rotate a small-cell buffer by quarter turns about a principal axis
// (right-hand rule); the in-plane dims swap each turn.
void rotateBuf(std::vector<uint8_t>& cells, int& sx8, int& sy8, int& sz8,
               int axis, int turns) {
    turns = ((turns % 4) + 4) % 4;
    for (int t = 0; t < turns; ++t) {
        int nx8 = sx8, ny8 = sy8, nz8 = sz8;
        if (axis == 0) std::swap(ny8, nz8);
        if (axis == 1) std::swap(nx8, nz8);
        if (axis == 2) std::swap(nx8, ny8);
        std::vector<uint8_t> out((size_t)nx8 * ny8 * nz8, MAT_EMPTY);
        for (int z = 0; z < sz8; ++z)
            for (int y = 0; y < sy8; ++y)
                for (int x = 0; x < sx8; ++x) {
                    uint8_t m = at(cells, sx8, sy8, x, y, z);
                    int ox = x, oy = y, oz = z;
                    if (axis == 0)      { oy = sz8 - 1 - z; oz = y; }
                    else if (axis == 1) { ox = z;             oz = sx8 - 1 - x; }
                    else                { ox = sy8 - 1 - y;   oy = x; }
                    out[((size_t)oz * ny8 + oy) * nx8 + ox] = m;
                }
        cells.swap(out);
        sx8 = nx8; sy8 = ny8; sz8 = nz8;
    }
}

void centreBox(const BoxSel& s, int nsx, int nsy, int nsz, World& w,
               int& nx0, int& ny0, int& nz0) {
    int cx = s.x0 + s.sx() / 2, cy = s.y0 + s.sy() / 2, cz = s.z0 + s.sz() / 2;
    nx0 = std::max(0, std::min(cx - nsx / 2, w.winChunksX * CHUNK - nsx));
    ny0 = std::max(0, std::min(cy - nsy / 2, w.winChunksY * CHUNK - nsy));
    nz0 = std::max(0, std::min(cz - nsz / 2, w.winChunksZ * CHUNK - nsz));
}

} // namespace

bool selectionTransform(World& w, SelOp op, int a, int b, int c, int value) {
    if (!g_sel.active) return false;
    BoxSel s = g_sel;
    constexpr int maxLarge = 32; // transforms stay snappy and in-window
    if (s.sx() > maxLarge || s.sy() > maxLarge || s.sz() > maxLarge) return false;

    std::vector<uint8_t> cells;
    int sx8, sy8, sz8;
    switch (op) {
        case SEL_FILL:
            for (int z = s.z0; z <= s.z1; ++z)
                for (int y = s.y0; y <= s.y1; ++y)
                    for (int x = s.x0; x <= s.x1; ++x)
                        if (w.setLargeLocal(x, y, z, (uint8_t)value))
                            save_journal_large(w.originBlockX() + x,
                                               w.originBlockY() + y,
                                               w.originBlockZ() + z, (uint8_t)value);
            return true;
        case SEL_TRANSLATE:
        case SEL_STAMP: {
            if (!readBox(w, s, cells, sx8, sy8, sz8)) return false;
            int nx0 = s.x0 + a, ny0 = s.y0 + b, nz0 = s.z0 + c;
            if (nx0 < 0 || ny0 < 0 || nz0 < 0 ||
                nx0 + s.sx() > w.winChunksX * CHUNK ||
                ny0 + s.sy() > w.winChunksY * CHUNK ||
                nz0 + s.sz() > w.winChunksZ * CHUNK)
                return false;
            if (op == SEL_TRANSLATE) {
                clearBox(w, s);
                g_sel.set(nx0, ny0, nz0, nx0 + s.sx() - 1, ny0 + s.sy() - 1,
                          nz0 + s.sz() - 1);
            }
            writeBox(w, nx0 * SUB_SCALE, ny0 * SUB_SCALE, nz0 * SUB_SCALE,
                     cells, sx8, sy8, sz8);
            return true;
        }
        case SEL_ROTATE: {
            if (!readBox(w, s, cells, sx8, sy8, sz8)) return false;
            clearBox(w, s);
            rotateBuf(cells, sx8, sy8, sz8, a, b);
            int nx0, ny0, nz0;
            centreBox(s, sx8 / SUB_SCALE, sy8 / SUB_SCALE, sz8 / SUB_SCALE, w,
                      nx0, ny0, nz0);
            writeBox(w, nx0 * SUB_SCALE, ny0 * SUB_SCALE, nz0 * SUB_SCALE,
                     cells, sx8, sy8, sz8);
            g_sel.set(nx0, ny0, nz0, nx0 + sx8 / SUB_SCALE - 1,
                      ny0 + sy8 / SUB_SCALE - 1, nz0 + sz8 / SUB_SCALE - 1);
            return true;
        }
        case SEL_MIRROR: {
            if (!readBox(w, s, cells, sx8, sy8, sz8)) return false;
            clearBox(w, s);
            std::vector<uint8_t> out(cells.size());
            for (int z = 0; z < sz8; ++z)
                for (int y = 0; y < sy8; ++y)
                    for (int x = 0; x < sx8; ++x) {
                        int ox = x, oy = y, oz = z;
                        if (a == 0) ox = sx8 - 1 - x;
                        if (a == 1) oy = sy8 - 1 - y;
                        if (a == 2) oz = sz8 - 1 - z;
                        out[((size_t)oz * sy8 + oy) * sx8 + ox] =
                            at(cells, sx8, sy8, x, y, z);
                    }
            writeBox(w, s.x0 * SUB_SCALE, s.y0 * SUB_SCALE, s.z0 * SUB_SCALE,
                     out, sx8, sy8, sz8);
            return true;
        }
        case SEL_SCALE: {
            if (!readBox(w, s, cells, sx8, sy8, sz8)) return false;
            if (value <= 1) return false;
            int nsx = s.sx() * value, nsy = s.sy() * value, nsz = s.sz() * value;
            if (nsx > maxLarge || nsy > maxLarge || nsz > maxLarge) return false;
            clearBox(w, s);
            int nsx8 = nsx * SUB_SCALE, nsy8 = nsy * SUB_SCALE, nsz8 = nsz * SUB_SCALE;
            std::vector<uint8_t> out((size_t)nsx8 * nsy8 * nsz8, MAT_EMPTY);
            for (int z = 0; z < sz8; ++z)
                for (int y = 0; y < sy8; ++y)
                    for (int x = 0; x < sx8; ++x) {
                        uint8_t m = at(cells, sx8, sy8, x, y, z);
                        if (m == MAT_EMPTY) continue;
                        for (int dz = 0; dz < value; ++dz)
                            for (int dy = 0; dy < value; ++dy)
                                for (int dx = 0; dx < value; ++dx)
                                    out[((size_t)(z * value + dz) * nsy8 +
                                         y * value + dy) * nsx8 + x * value + dx] = m;
                    }
            int nx0, ny0, nz0;
            centreBox(s, nsx, nsy, nsz, w, nx0, ny0, nz0);
            writeBox(w, nx0 * SUB_SCALE, ny0 * SUB_SCALE, nz0 * SUB_SCALE,
                     out, nsx8, nsy8, nsz8);
            g_sel.set(nx0, ny0, nz0, nx0 + nsx - 1, ny0 + nsy - 1, nz0 + nsz - 1);
            return true;
        }
    }
    return false;
}

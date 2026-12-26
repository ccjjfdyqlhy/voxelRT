#include "ui.h"
#include "ui_engine.h"
#include "materials.h"
#include "textures.h"
#include "platform/gl.h"
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------- catalog
struct CatEntry { uint8_t mat; int shape; std::string label; std::string name; };

std::vector<CatEntry> g_catEntries;   // built once in uiInit (builtins + textures)

// One block item per material (placement size is a mode: Shift+wheel), plus a
// sphere item for the decorative materials. Blocks of different sizes mix
// freely inside a large cell, each snapped to its own grid.
const CatEntry CATALOG_BUILTIN[] = {
    { MAT_QUARTZ,  SHAPE_BLOCK,  "Quartz",      "QUARTZ BLOCK" },
    { MAT_MIRROR,  SHAPE_BLOCK,  "Mirror",      "MIRROR BLOCK" },
    { MAT_GOLD,    SHAPE_BLOCK,  "Gold",        "GOLD BLOCK" },
    { MAT_GLASS,   SHAPE_BLOCK,  "Glass",       "GLASS BLOCK" },
    { MAT_ACRYLIC, SHAPE_BLOCK,  "Acrylic",     "ACRYLIC BLOCK" },
    { MAT_LIGHT,   SHAPE_BLOCK,  "Light",       "LIGHT BLOCK" },
    { MAT_STONE,   SHAPE_BLOCK,  "Stone",       "STONE BLOCK" },
    { MAT_DIRT,    SHAPE_BLOCK,  "Dirt",        "DIRT BLOCK" },
    { MAT_PLANT,   SHAPE_BLOCK,  "Plant",       "PLANT BLOCK" },
    { MAT_GRASS,   SHAPE_BLOCK,  "Grass",       "GRASS BLOCK" },
    { MAT_SAND,    SHAPE_BLOCK,  "Sand",        "SAND BLOCK" },
    { MAT_SNOW,    SHAPE_BLOCK,  "Snow",        "SNOW BLOCK" },
    { MAT_WATER,   SHAPE_BLOCK,  "Water",       "WATER BLOCK" },
    { MAT_CLOUD,   SHAPE_BLOCK,  "Cloud",       "CLOUD BLOCK" },
    { MAT_QUARTZ,  SHAPE_SPHERE, "Quartz Ball", "QUARTZ SPHERE" },
    { MAT_MIRROR,  SHAPE_SPHERE, "Mirror Ball", "MIRROR SPHERE" },
    { MAT_GOLD,    SHAPE_SPHERE, "Gold Ball",   "GOLD SPHERE" },
    { MAT_GLASS,   SHAPE_SPHERE, "Glass Ball",  "GLASS SPHERE" },
    { MAT_ACRYLIC, SHAPE_SPHERE, "Acrylic Ball","ACRYLIC SPHERE" },
    { MAT_LIGHT,   SHAPE_SPHERE, "Light Ball",  "LIGHT SPHERE" },
};
const int CATALOG_BUILTIN_N = sizeof(CATALOG_BUILTIN) / sizeof(CATALOG_BUILTIN[0]);

void catRefilter(); // defined with the catalog layout below

// the natural series of the material table (materials.cfg) contributes one
// block item per material; built-in naturals are already listed above
void buildCatalog() {
    g_catEntries.clear();
    for (int i = 0; i < CATALOG_BUILTIN_N; ++i) g_catEntries.push_back(CATALOG_BUILTIN[i]);
    for (int i = 0; i < materialCount(); ++i) {
        const MaterialDef* d = materialAt(i);
        if (!d || !d->natural || d->id < MAT_TREE_BASE) continue;
        if (d->id < 246 && d->id >= MAT_TREE_BASE + 9) continue; // gaps in the series
        std::string n = d->name;
        g_catEntries.push_back({ d->id, SHAPE_BLOCK, n, n + " BLOCK" });
    }
    // each texture material contributes one block item and one sphere item
    for (int i = 0; i < tex_count(); ++i) {
        const VoxelTexture* t = tex_get(i);
        std::string n = t->name.empty() ? "Tex" : t->name;
        g_catEntries.push_back({ tex_mat(i), SHAPE_BLOCK,  n,           n + " TEXTURE" });
        g_catEntries.push_back({ tex_mat(i), SHAPE_SPHERE, n + " Ball", n + " TEXTURE SPHERE" });
    }
    catRefilter();
}

int catalogN() { return (int)g_catEntries.size(); }

// ------------------------------------------------------------ game state
Item g_slots[9] = {};
// the backpack: 4 rows x 9 cols stacked on the hotbar, aligned to its
// columns. Index r*9+c; row 0 sits directly above the hotbar.
Item g_inv[36] = {};
int  g_sel = 0;
bool g_catalog = false;
// ---- animated state
// The item catalog eases open and closed (g_catAnim); the panel slides with
// it (g_catShiftY, whole pixels).
float g_catAnim = 0.f;
int   g_catShiftY = 0;
// The hotbar: the selection frame glides to the selected slot and the item
// pops when the selection or the content of a slot changes.
float   g_hotSelX = 0.f, g_hotSelY = 0.f;
float   g_hotPop = 0.f;
int     g_hotPrevSel = -1;
uint32_t g_hotSig = 0;
// The Alt column: hold Alt to lift the inventory column above the selected
// hotbar slot (the cells slide up out of it, staggered from the bottom);
// the wheel walks the cursor and releasing Alt collapses the column,
// swapping the cell under the cursor with the hotbar slot.
bool  g_invOpen = false;
float g_invAnim = 0.f;
int   g_invCursor = 0;         // 0 = the hotbar slot itself; 1..4 = inv rows
// Drag & drop (catalog open): the item held under the cursor. src: 0 = a
// catalog entry (an endless source), 1 = an inventory cell, 2 = a hotbar
// slot; the last two swap into the drop target.
struct DragItem {
    bool active = false;
    int  src = 0;
    int  idx = -1;
    Item it{};
};
DragItem g_drag;
// The options screen: the sidebar bar slides between the tabs, the content
// of a tab fades in again after a switch, the dropdown unfolds and the hint
// line fades when its text changes.

// ---------------------------------------------------------------- layout
// The item screen is ONE window in the middle of the screen holding the
// catalog and the backpack. While it is open the hotbar shrinks and rides up
// to dock against the window's bottom edge, so the whole inventory reads as
// a single object instead of three separate strips.
constexpr int SLOT = 52, SGAP = 6;        // hotbar slot, at full size
constexpr int BSLOT = 38, BGAP = 5;       // backpack cells, inside the window
constexpr int DOCK_GAP = 10;              // gap between window and hotbar
constexpr float HOT_SCALE = 0.62f;        // the hotbar's size while docked

// 0 = the item window is closed, 1 = fully open. g_catAnim is the existing
// eased open/close clock, so every docked piece rides the same curve.
float gearAnim() { return easeOutCubic(clamp01(g_catAnim)); }

int slotPx()  { return (int)lroundf((float)SLOT * (1.f + (HOT_SCALE - 1.f) * gearAnim())); }
int slotGapPx(){ return (int)lroundf((float)SGAP * (1.f + (HOT_SCALE - 1.f) * gearAnim())); }
int hotbarW() { return 9 * (slotPx() + slotGapPx()) - slotGapPx(); }
int hotbarX() { return (g_winW - hotbarW()) / 2; }

// The catalog is a compact, scrollable grid with category tabs. Entries are
// filtered by tab; the grid indexes the FILTERED list.
constexpr int CELL_W = 72, CELL_H = 58, COLS = 9;
// The panel is a stack of bands, measured from its BOTTOM edge (the UI
// works bottom-up): the hint line, the 4x9 backpack, the BACKPACK divider,
// the scrollable catalog grid, the category tabs and the title. Every band
// is placed on top of the one below it, so two of them can never overlap.
constexpr int PAD = 14;         // the panel's inner margin
constexpr int TITLE_H = 26;     // the title line
constexpr int TAB_H = 24;       // the category tabs
constexpr int SECT_H = 26;      // the BACKPACK divider
constexpr int FOOT_H = 26;      // the hint line
constexpr int SCROLL_W = 8;     // the scrollbar, in the grid's gutter
constexpr int SCROLL_GAP = 6;
enum CatTab { CT_ALL = 0, CT_BLOCKS, CT_NATURAL, CT_TREES, CT_TEXTURES, CT_SPHERES, CT_COUNT };
const char* catTabName(int t) {
    switch (t) {
        case CT_ALL:      return "ALL";
        case CT_BLOCKS:   return "BLOCKS";
        case CT_NATURAL:  return "NATURAL";
        case CT_TREES:    return "TREES";
        case CT_TEXTURES: return "TEXTURES";
        case CT_SPHERES:  return "SPHERES";
    }
    return "?";
}
int g_catTab = CT_ALL;
std::vector<int> g_catFiltered;   // indexes into g_catEntries, built by catRefilter
int g_catScroll = 0;              // scroll offset (in rows, of the filtered grid)

int catTabOf(const CatEntry& e) {
    if (e.shape == SHAPE_SPHERE) return CT_SPHERES;
    if (e.mat >= MAT_TEX_BASE && e.mat <= MAT_TEX_MAX) return CT_TEXTURES;
    if (e.mat >= MAT_TREE_BASE && e.mat < MAT_NAT_BASE) return CT_TREES;
    if (e.mat >= MAT_NAT_BASE) return CT_NATURAL;
    return CT_BLOCKS;
}
void catRefilter() {
    g_catFiltered.clear();
    for (int i = 0; i < (int)g_catEntries.size(); ++i)
        if (g_catTab == CT_ALL || catTabOf(g_catEntries[i]) == g_catTab)
            g_catFiltered.push_back(i);
    g_catScroll = 0;
}
int catN() { return (int)g_catFiltered.size(); }
int catRows() { return (catN() + COLS - 1) / COLS; }
// vertical budget for the whole window: the screen minus the docked hotbar
// (which sits under the window) and a margin at the top and bottom
int panelBudget() {
    const int hot = slotPx() + DOCK_GAP * 3;
    return g_winH - hot - 24;
}
// The backpack rows that fit into the window. A small window shows fewer of
// them - the catalog grid gets the rest, and a tiny window shows neither.
int invRows() {
    const int other = PAD * 2 + TITLE_H + TAB_H + FOOT_H + SECT_H;
    int rows = (panelBudget() - other - CELL_H) / (BSLOT + BGAP);
    if (rows > 4) rows = 4;
    if (rows < 0) rows = 0;
    return rows;
}
// the backpack block inside the window (the rows that fit)
int invGridH() { return invRows() ? invRows() * (BSLOT + BGAP) - BGAP : 0; }
void invCellRect(int row, int col, int& x, int& y);
int catVisibleRows() {
    // everything the window holds besides the grid itself
    const int fixed = PAD * 2 + TITLE_H + TAB_H + FOOT_H + SECT_H + invGridH();
    int maxVisible = (panelBudget() - fixed) / CELL_H;
    if (maxVisible < 0) maxVisible = 0;
    const int total = catRows();
    return total < maxVisible ? total : maxVisible;
}
int catMaxScroll() { int m = catRows() - catVisibleRows(); return m < 0 ? 0 : m; }
int gridW()  { return COLS * CELL_W; }
int panelW()  { return PAD * 2 + gridW() + SCROLL_GAP + SCROLL_W; }
int panelH()  {
    return PAD + FOOT_H + invGridH() + SECT_H + catVisibleRows() * CELL_H +
           TAB_H + TITLE_H + PAD;
}
int panelX()  { return (g_winW - panelW()) / 2 + (int)g_uiShiftX; }
// truly centred in the screen: the hotbar docks under it and nothing else
// competes for the space
int panelY()  {
    int y = (g_winH - panelH()) / 2 + (int)g_uiShiftY + g_catShiftY;
    // the docked hotbar needs its room under the panel: the window must
    // never show the two of them on top of each other
    const int minY = slotPx() + DOCK_GAP + 4;
    if (y < minY) y = minY;
    return y;
}
// ---- the panel's bands (bottom-origin, absolute)
// the hint line at the very bottom
int bandFootTop()    { return panelY() + PAD + FOOT_H; }
// the backpack above it (as many rows as fit)
int bandInvBottom()  { return bandFootTop(); }
int bandInvTop()     { return bandInvBottom() + invGridH(); }
// the BACKPACK divider above the backpack
int bandSectBottom() { return bandInvTop(); }
// the catalog grid above the divider
int bandGridBottom() { return bandSectBottom() + SECT_H; }
int bandGridTop()    { return bandGridBottom() + catVisibleRows() * CELL_H; }
// the category tabs above the grid
int bandTabBottom()  { return bandGridTop(); }
// the title above the tabs
int bandTitleBottom(){ return bandTabBottom() + TAB_H; }
// the backpack rows, low in the window's content area
void invCellRect(int row, int col, int& x, int& y) {
    const int gw = 9 * (BSLOT + BGAP) - BGAP;
    x = (g_winW - gw) / 2 + col * (BSLOT + BGAP);
    y = bandInvBottom() + row * (BSLOT + BGAP);
}
// The hotbar rides up to sit against the window's bottom edge while the
// window is open, shrinking as it goes.
int hotbarY() {
    const int rest = 24;
    const int dock = panelY() - slotPx() - DOCK_GAP;
    return (int)lroundf((float)rest + ((float)dock - (float)rest) * gearAnim());
}
void slotRect(int i, int& x, int& y) {
    x = hotbarX() + i * (slotPx() + slotGapPx());
    y = hotbarY();
}
int catTabRect(int t, int& x, int& y, int& w) {
    w = (panelW() - PAD * 2 - (CT_COUNT - 1) * 6) / CT_COUNT;
    x = panelX() + PAD + t * (w + 6);
    y = bandTabBottom();
    return w;
}
// returns false when the cell is scrolled out of view (i indexes the
// FILTERED list)
bool cellRect(int i, int& x, int& y) {
    int col = i % COLS, row = i / COLS;
    int vrow = row - g_catScroll;
    if (vrow < 0 || vrow >= catVisibleRows()) return false;
    x = panelX() + PAD + col * CELL_W;
    // the first entry of the list sits in the topmost row
    y = bandGridBottom() + (catVisibleRows() - 1 - vrow) * CELL_H;
    return true;
}

} // namespace

// ------------------------------------------------------------ public API
int uiSlotCount() { return 9; }
int uiSelectedSlot() { return g_sel; }
void uiSelectSlot(int i) {
    if (i >= 0 && i < 9) {
        g_sel = i;
        if (g_invOpen) g_invCursor = 0;  // the column follows the selection
    }
}
void uiCycleSlot(int dir) { g_sel = (g_sel + dir + 9) % 9; }
void uiClearSlot() { g_slots[g_sel] = Item{ MAT_EMPTY, SHAPE_BLOCK }; }
void uiGetSlots(Item* out) { for (int i = 0; i < 9; ++i) out[i] = g_slots[i]; }
void uiSetSlots(const Item* in) { for (int i = 0; i < 9; ++i) g_slots[i] = in[i]; }

const Item* uiSelectedItem() {
    return g_slots[g_sel].mat == MAT_EMPTY ? nullptr : &g_slots[g_sel];
}

// the full name of any item (the hotbar label and the drag ghost use it)
static const char* itemLabel(const Item& it) {
    if (it.mat == MAT_EMPTY) return "EMPTY";
    for (int i = 0; i < catalogN(); ++i)
        if (g_catEntries[i].mat == it.mat &&
            g_catEntries[i].shape == it.shape)
            return g_catEntries[i].name.c_str();
    return "?";
}

const char* uiSelectedLabel() { return itemLabel(g_slots[g_sel]); }

// A label that does not fit its cell is cut short: two neighbouring labels
// must never run into each other.
static std::string fitCellLabel(const char* s, int maxW, float scale) {
    if (textW(s, scale) <= maxW) return s;
    std::string out;
    int w = 0;
    for (const char* p = s; *p; ++p) {
        const int gw = textW(std::string(1, *p).c_str(), scale);
        if (w + gw > maxW - 8) break;      // room for the ellipsis
        out += *p;
        w += gw;
    }
    out += "~";
    return out;
}

// ------------------------------------------------------------ drag & drop
// A press on a catalog entry or a filled slot picks the item up; the release
// decides: a slot cell receives it (the catalog is an endless source,
// slot-to-slot swaps), anywhere else cancels. A click on a catalog entry
// therefore does NOTHING - the item only lands where it is dropped.
static void dragStart(int src, int idx, const Item& it) {
    g_drag.active = true;
    g_drag.src = src;              // 0 catalog entry, 1 inventory cell, 2 hotbar
    g_drag.idx = idx;
    g_drag.it = it;
}
// which slot is under the point: kind 0 = hotbar index, 1 = inventory index
static int dropTarget(int x, int y, int& kind) {
    for (int i = 0; i < 9; ++i) {
        int sx, sy; slotRect(i, sx, sy);
        if (inRect(x, y, sx, sy, slotPx(), slotPx())) { kind = 0; return i; }
    }
    for (int r = 0; r < invRows(); ++r)
        for (int c = 0; c < 9; ++c) {
            int cx, cy; invCellRect(r, c, cx, cy);
            if (inRect(x, y, cx, cy, BSLOT, BSLOT)) { kind = 1; return r * 9 + c; }
        }
    return -1;
}
static void dragResolve(int x, int y) {
    DragItem d = g_drag;
    g_drag = DragItem{};
    int kind = 0;
    int idx = dropTarget(x, y, kind);
    if (idx < 0) return;              // dropped outside every slot: cancel
    Item& dst = kind == 0 ? g_slots[idx] : g_inv[idx];
    if (d.src == 0) dst = d.it;       // the catalog is an endless source
    else {                            // slot to slot: swap
        Item& from = d.src == 1 ? g_inv[d.idx] : g_slots[d.idx];
        Item t = dst; dst = from; from = t;
    }
}

// ------------------------------------------------------------ inventory
void uiGetInventory(Item* out) { for (int i = 0; i < 36; ++i) out[i] = g_inv[i]; }
void uiSetInventory(const Item* in) { for (int i = 0; i < 36; ++i) g_inv[i] = in[i]; }

bool uiInvPeek() { return g_invOpen; }

void uiAltHold(bool down) {
    if (down) {
        if (g_screen != SCR_GAME || uiAnyOverlayOpen()) return;
        // The cursor is only reset when the column OPENS: the key repeat
        // sends a press every few dozen milliseconds, and resetting on each
        // of them would throw away the row the wheel had walked to.
        if (!g_invOpen) g_invCursor = 0;   // the cursor starts on the hotbar slot
        g_invOpen = true;
        return;
    }
    if (!g_invOpen) return;
    g_invOpen = false;
    // the cursor sits on an inventory row: swap that cell with the hotbar slot
    if (g_invCursor >= 1 && g_invCursor <= 4 && g_screen == SCR_GAME) {
        Item& a = g_slots[g_sel];
        Item& b = g_inv[(g_invCursor - 1) * 9 + g_sel];
        Item t = a; a = b; b = t;
    }
    g_invCursor = 0;
}

void uiInvNav(int dir) {
    if (!g_invOpen) return;
    g_invCursor += dir;               // +1 = one row up
    if (g_invCursor < 0) g_invCursor = 0;
    if (g_invCursor > 4) g_invCursor = 4;
}

bool uiMenuOpen() { return g_catalog; }
void uiSetMenuOpen(bool open) {
    if (open) { g_invOpen = false; g_invCursor = 0; }  // the catalog takes over
    g_catalog = open;
    g_catScroll = 0;
    if (!open) g_drag = DragItem{};   // closing mid-drag cancels it
}
void uiCatalogScroll(int dir) {
    g_catScroll += dir;
    int m = catMaxScroll();
    if (g_catScroll < 0) g_catScroll = 0;
    if (g_catScroll > m) g_catScroll = m;
}

// ------------------------------------------------------------ screen hooks
void uiGameInit()   { buildCatalog(); }
void uiGameReset() {
    g_catalog = false;
    g_invOpen = false;
    g_invCursor = 0;
    g_drag = DragItem{};
}
bool uiGameCatalogOpen() { return g_catalog; }

// The rectangles of the item window, for the smoke checks (the item drag is
// driven from the outside: press a catalog entry, release over a slot).
bool uiGameCatalogCellRect(int index, int& x, int& y) {
    if (index < 0 || index >= catN()) return false;
    return cellRect(index, x, y);
}
bool uiGameHotbarSlotRect(int index, int& x, int& y) {
    if (index < 0 || index >= 9) return false;
    slotRect(index, x, y);
    return true;
}
bool uiGameBackpackCellRect(int index, int& x, int& y) {
    if (index < 0 || index >= 36) return false;
    invCellRect(index / 9, index % 9, x, y);
    return true;
}

// The item window's layout check: the bands (the hint line, the backpack,
// the divider, the catalog grid, the tabs and the title) must follow each
// other without a gap and without an overlap, and they must fill the panel
// exactly. The smoke check prints the result.
bool uiGameLayoutOk() {
    const int lo[6] = { panelY() + PAD, bandInvBottom(), bandSectBottom(),
                        bandGridBottom(), bandTabBottom(), bandTitleBottom() };
    const int hi[6] = { bandFootTop(), bandInvTop(), bandSectBottom() + SECT_H,
                        bandGridTop(), bandTabBottom() + TAB_H,
                        bandTitleBottom() + TITLE_H };
    for (int i = 0; i < 6; ++i)
        if (hi[i] < lo[i]) return false;          // a band is inverted
    for (int i = 1; i < 6; ++i)
        if (lo[i] != hi[i - 1]) return false;     // a gap or an overlap
    // the top margin closes the panel
    if (panelY() + panelH() - PAD != hi[5]) return false;
    return true;
}

void uiGameClick(int x, int y) {
    // the hotbar: a click selects the slot; with the catalog open a filled
    // slot is also a drag source
    for (int i = 0; i < 9; ++i) {
        int sx, sy; slotRect(i, sx, sy);
        if (inRect(x, y, sx, sy, slotPx(), slotPx())) {
            g_sel = i;
            if (g_catalog && g_slots[i].mat != MAT_EMPTY)
                dragStart(2, i, g_slots[i]);
            return;
        }
    }
    if (!g_catalog) return;
    // category tabs
    for (int t = 0; t < CT_COUNT; ++t) {
        int tx, ty, tw;
        catTabRect(t, tx, ty, tw);
        if (inRect(x, y, tx, ty, tw, TAB_H)) {
            if (g_catTab != t) { g_catTab = t; catRefilter(); }
            return;
        }
    }
    // catalog cells: the press picks the item up, the release decides where
    // it lands (a click without movement assigns to the selected slot)
    for (int i = 0; i < catN(); ++i) {
        int cx, cy;
        if (!cellRect(i, cx, cy)) continue;
        if (inRect(x, y, cx, cy, CELL_W, CELL_H)) {
            const CatEntry& e = g_catEntries[g_catFiltered[i]];
            dragStart(0, g_catFiltered[i], Item{ e.mat, e.shape });
            return;
        }
    }
    // backpack cells: a filled cell is a drag source, any cell a drop target
    for (int r = 0; r < invRows(); ++r)
        for (int c = 0; c < 9; ++c) {
            int cx, cy; invCellRect(r, c, cx, cy);
            if (!inRect(x, y, cx, cy, BSLOT, BSLOT)) continue;
            if (g_inv[r * 9 + c].mat != MAT_EMPTY)
                dragStart(1, r * 9 + c, g_inv[r * 9 + c]);
            return;
        }
}

void uiGameMouseUp(int x, int y) {
    if (g_drag.active) dragResolve(x, y);
}

// ---- the game screen: the hotbar and the item catalog
void uiGameDraw() {
    // The hotbar. The selection frame slides from slot to slot instead of
    // jumping, and the item of the selected slot pops when the selection
    // changes. F1 hides it (main.cpp sets g_gameUiHidden); the catalog
    // below still draws so an open catalog is never blanked out.
    if (!g_gameUiHidden || uiGameCatalogOpen())
    for (int i = 0; i < 9; ++i) {
        int x, y; slotRect(i, x, y);
        rect((float)x, (float)y, slotPx(), slotPx(), 0.02f, 0.02f, 0.03f, 0.55f);
        borderRect((float)x, (float)y, slotPx(), slotPx(), 1.5f,
                   0.55f, 0.55f, 0.60f, 0.8f);
        char num[2] = { (char)('1' + i), 0 };
        setCol(0.80f, 0.80f, 0.85f, 0.9f);
        drawText(x + 3.f, y + slotPx() - LP_EM - 3.f, 1.0f, num);
        if (g_slots[i].mat != MAT_EMPTY) {
            const float pop = (i == g_sel) ? (1.f + 0.18f * g_hotPop) : 1.f;
            drawIcon(g_slots[i].mat, g_slots[i].shape,
                     x + slotPx() * 0.5f, y + slotPx() * 0.5f - 2.f, 30.f * pop);
        }
    }
    // the sliding selection frame
    if (!g_gameUiHidden || uiGameCatalogOpen()) {
        const float fx = (float)lroundf(g_hotSelX);
        const float fy = (float)lroundf(g_hotSelY);
        borderRect(fx, fy, slotPx(), slotPx(), 3.f, 1.f, 1.f, 1.f, 0.95f);
        // a soft glow under the frame
        rect(fx + 3.f, fy + 3.f, slotPx() - 6.f, slotPx() - 6.f,
             1.f, 1.f, 1.f, 0.05f);
    }

    // ---- the Alt column: the four inventory cells above the selected slot
    // lift out of it, staggered from the bottom; the cursor rides the wheel
    // and releasing Alt swaps the cell under it with the hotbar slot
    if (g_invAnim > 0.002f && !g_gameUiHidden) {
        int colX, colY;
        slotRect(g_sel, colX, colY);
        for (int k = 0; k < 4; ++k) {
            const float p = easeOutCubic(clamp01(g_invAnim * 1.7f - k * 0.13f));
            if (p <= 0.015f) break;   // the stagger fills bottom-up
            const float saveFade = g_fade;
            g_fade = saveFade * p;
            const float cy = (float)(colY + (k + 1) * (slotPx() + SGAP))
                           - (1.f - p) * 30.f;   // rises out of the hotbar
            rect((float)colX, cy, slotPx(), slotPx(), 0.03f, 0.03f, 0.05f, 0.80f);
            borderRect((float)colX, cy, slotPx(), slotPx(), 1.5f,
                       0.55f, 0.55f, 0.60f, 0.8f);
            const Item& it = g_inv[k * 9 + g_sel];
            if (it.mat != MAT_EMPTY)
                drawIcon(it.mat, it.shape,
                         colX + slotPx() * 0.5f, cy + slotPx() * 0.5f - 2.f, 30.f);
            if (g_invCursor == k + 1) {   // the cell under the cursor
                borderRect((float)colX, cy, slotPx(), slotPx(), 3.f,
                           0.55f, 0.95f, 1.f, 0.95f);
                rect((float)colX + 3.f, cy + 3.f, slotPx() - 6.f, slotPx() - 6.f,
                     0.55f, 0.95f, 1.f, 0.08f);
            }
            g_fade = saveFade;
        }
        // the name of the cell under the cursor rides beside the column
        const Item& cu = g_invCursor == 0 ? g_slots[g_sel]
                                          : g_inv[(g_invCursor - 1) * 9 + g_sel];
        const char* nm = itemLabel(cu);
        const float la = easeOutCubic(clamp01(g_invAnim * 1.4f - 0.2f));
        if (la > 0.01f && nm[0]) {
            int nw = textW(nm, 0.9f);
            float nx = (float)colX + slotPx() + 10.f;
            if (nx + (float)nw > (float)g_winW - 8.f)   // right edge: flip left
                nx = (float)colX - 10.f - (float)nw;
            float ny = (float)(colY + 4 * (slotPx() + SGAP)) + 6.f;
            const float saveFade = g_fade;
            g_fade = saveFade * la;
            rect(nx - 6.f, ny - 4.f, (float)nw + 12.f, (float)(LP_EM + 8),
                 0.f, 0.f, 0.f, 0.45f);
            setCol(0.85f, 0.95f, 1.f, 1.f);
            drawText(nx, ny, 0.9f, nm);
            g_fade = saveFade;
        }
    }

    // ---- catalog overlay
    if (g_catAnim <= 0.002f) return;
    const float ca = easeOutCubic(g_catAnim);
    // the whole panel (background, icons and labels) fades as one
    const float saveFade = g_fade;
    g_fade = saveFade * ca;
    rect((float)panelX(), (float)panelY(), (float)panelW(), (float)panelH(),
         0.05f, 0.05f, 0.08f, 0.88f);
    borderRect((float)panelX(), (float)panelY(), (float)panelW(), (float)panelH(),
               2.f, 0.7f, 0.7f, 0.75f, 1.f);
    // the title: the panel's top band
    setCol(1.f, 1.f, 1.f, 1.f);
    drawText((float)panelX() + PAD,
             (float)(bandTitleBottom() + (TITLE_H - LP_EM) / 2), 1.0f,
             "Items - drag into a hotbar or backpack slot");

    // category tabs
    for (int t = 0; t < CT_COUNT; ++t) {
        int tx, ty, tw;
        catTabRect(t, tx, ty, tw);
        bool active = g_catTab == t;
        bool hover = inRect(g_mx, g_my, tx, ty, tw, TAB_H);
        const float hv = hoverAnim(widgetKey(catTabName(t), widgetX(tx), widgetY(ty)), hover);
        float a = active ? 0.30f : (0.06f + 0.08f * hv);
        rect((float)tx, (float)ty, (float)tw, (float)TAB_H, 1.f, 1.f, 1.f, a);
        int lw = textW(catTabName(t), 0.8f);
        setCol(active ? 1.f : 0.72f, active ? 1.f : 0.72f,
               active ? 1.f : 0.78f, 1.f);
        drawText((float)tx + ((float)tw - lw) * 0.5f, (float)ty + (TAB_H - LP_EM * 0.8f) * 0.5f,
                 0.8f, catTabName(t));
    }

    // the grid: the hovered entry is picked up here, so the footer below
    // does not have to walk the list a second time
    const char* hoverName = nullptr;
    for (int i = 0; i < catN(); ++i) {
        int x, y;
        if (!cellRect(i, x, y)) continue;
        const CatEntry& e = g_catEntries[g_catFiltered[i]];
        if (inRect(g_mx, g_my, x, y, CELL_W, CELL_H)) {
            rect((float)x, (float)y, CELL_W, CELL_H, 1.f, 1.f, 1.f, 0.12f);
            hoverName = e.name.c_str();
        }
        drawIcon(e.mat, e.shape, x + CELL_W * 0.5f, y + CELL_H - 22.f, 24.f);
        // a label that does not fit its cell is cut short: two neighbouring
        // labels must never run into each other
        const std::string lab = fitCellLabel(e.label.c_str(), CELL_W - 8, 0.7f);
        int tw = textW(lab.c_str(), 0.7f);
        setCol(0.90f, 0.90f, 0.92f, 1.f);
        drawText(x + ((float)CELL_W - tw) * 0.5f, y + 4.f, 0.7f, lab.c_str());
    }

    // the scrollbar, in the gutter right of the grid (inside the panel)
    if (catMaxScroll() > 0) {
        const float gx = (float)(panelX() + PAD + gridW() + SCROLL_GAP);
        const float gh = (float)(catVisibleRows() * CELL_H);
        const float gy0 = (float)bandGridBottom();
        rect(gx, gy0, (float)SCROLL_W, gh, 1.f, 1.f, 1.f, 0.08f);
        float frac = (float)catVisibleRows() / (float)catRows();
        float h = gh * frac;
        float maxScroll = (float)catMaxScroll();
        float ty = (maxScroll > 0.f)
                     ? (gh - h) * ((float)g_catScroll / maxScroll) : 0.f;
        rect(gx, gy0 + ty, (float)SCROLL_W, h, 0.62f, 0.68f, 0.78f, 0.95f);
    }

    // ---- the backpack, inside the same window as the catalog: a labelled
    // divider separates the two halves of the item screen
    {
        const int iw = 9 * (BSLOT + BGAP) - BGAP;
        const int ix = (g_winW - iw) / 2;
        const int base = bandSectBottom();
        rect((float)ix, (float)base + 4.f, (float)iw, 1.f, 1.f, 1.f, 1.f, 0.10f);
        setCol(0.62f, 0.66f, 0.74f, 1.f);
        drawText((float)ix, (float)base + 9.f, 0.8f, "BACKPACK");
    }
    // Items drag in from the catalog (or move between slots)
    for (int r = 0; r < invRows(); ++r)
        for (int c = 0; c < 9; ++c) {
            int bx, by; invCellRect(r, c, bx, by);
            rect((float)bx, (float)by, BSLOT, BSLOT, 0.02f, 0.02f, 0.03f, 0.55f);
            if (inRect(g_mx, g_my, bx, by, BSLOT, BSLOT))
                rect((float)bx, (float)by, BSLOT, BSLOT, 1.f, 1.f, 1.f, 0.10f);
            borderRect((float)bx, (float)by, BSLOT, BSLOT, 1.5f,
                       0.55f, 0.55f, 0.60f, 0.8f);
            const Item& it = g_inv[r * 9 + c];
            if (it.mat != MAT_EMPTY)
                drawIcon(it.mat, it.shape,
                         bx + BSLOT * 0.5f, by + BSLOT * 0.5f - 2.f, 30.f);
        }
    // the drop target glows while an item is held over it
    if (g_drag.active) {
        int kind = 0;
        int idx = dropTarget(g_mx, g_my, kind);
        if (idx >= 0) {
            int dx, dy;
            const int zz = (kind == 0) ? slotPx() : BSLOT;
            if (kind == 0) slotRect(idx, dx, dy);
            else           invCellRect(idx / 9, idx % 9, dx, dy);
            borderRect((float)dx, (float)dy, (float)zz, (float)zz, 3.f,
                       0.55f, 0.95f, 1.f, 0.9f);
        }
    }

    // the hint line, in the panel's bottom band
    const char* foot = "E/Esc close   X clear slot   drag into a slot";
    if (catMaxScroll() > 0)
        foot = "wheel scroll   E/Esc close   drag into a slot";
    if (hoverName) foot = hoverName;
    setCol(0.85f, 0.85f, 0.60f, 1.f);
    drawText((float)panelX() + PAD, (float)panelY() + PAD + 4.f, 1.0f, foot);
    g_fade = saveFade;

    // the dragged item rides the cursor, above everything else
    if (g_drag.active) {
        const float bob = 2.f * sinf((float)g_uiTick * 0.22f);  // gentle bob
        drawIcon(g_drag.it.mat, g_drag.it.shape,
                 (float)g_mx, (float)g_my + 24.f + bob, 40.f);
        // the name rides beside the icon, but never off the screen
        const char* nm = itemLabel(g_drag.it);
        const int nw = textW(nm, 0.8f);
        float nx = (float)g_mx + 26.f;
        if (nx + (float)nw > (float)g_winW - 8.f)
            nx = (float)g_mx - 26.f - (float)nw;
        if (nx < 4.f) nx = 4.f;
        setCol(0.90f, 0.95f, 1.f, 0.9f);
        drawText(nx, (float)g_my + 20.f + bob, 0.8f, nm);
    }
}

void uiGameAnimStep() {
// the item catalog eases open and closed
{
    const float want = g_catalog ? 1.f : 0.f;
    g_catAnim = smoothTo(g_catAnim, want, 0.075f, g_dt);
    if (g_catAnim < 0.002f) g_catAnim = 0.f;
    if (g_catAnim > 0.998f) g_catAnim = 1.f;
    g_catShiftY = -(int)lroundf((1.f - easeOutCubic(g_catAnim)) * 18.f);
}
// the hotbar: the selection frame glides to the selected slot and the
// item pops when the selection or the content changes
{
    int x, y;
    slotRect(g_sel, x, y);
    const float tx = (float)x, ty = (float)y;
    if (g_hotPrevSel < 0) {      // the first frame: no slide, just there
        g_hotSelX = tx; g_hotSelY = ty;
    } else {
        g_hotSelX = smoothTo(g_hotSelX, tx, 0.055f, g_dt);
        g_hotSelY = smoothTo(g_hotSelY, ty, 0.055f, g_dt);
    }
    if (g_hotPrevSel != g_sel) { g_hotPrevSel = g_sel; g_hotPop = 1.f; }
    // the content of the slots: a new item pops as well
    uint32_t sig = 0;
    for (int i = 0; i < 9; ++i) {
        sig = sig * 131u + (uint32_t)g_slots[i].mat * 4u +
              (uint32_t)g_slots[i].shape;
    }
        if (sig != g_hotSig) { g_hotSig = sig; g_hotPop = 1.f; }
        g_hotPop = smoothTo(g_hotPop, 0.f, 0.085f, g_dt);
        if (g_hotPop < 0.002f) g_hotPop = 0.f;
    }
    // the Alt column lifts out of the hotbar and collapses back into it
    {
        g_invAnim = smoothTo(g_invAnim, g_invOpen ? 1.f : 0.f, 0.07f, g_dt);
        if (g_invAnim < 0.002f) g_invAnim = 0.f;
        if (g_invAnim > 0.998f) g_invAnim = 1.f;
    }
}

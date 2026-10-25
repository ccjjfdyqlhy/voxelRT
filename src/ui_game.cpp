#include "ui.h"
#include "ui_engine.h"
#include "materials.h"
#include "textures.h"
#include <GL/gl.h>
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
    int  pressX = 0, pressY = 0;   // press point (click vs drag decision)
    Item it{};
};
DragItem g_drag;
// The options screen: the sidebar bar slides between the tabs, the content
// of a tab fades in again after a switch, the dropdown unfolds and the hint
// line fades when its text changes.

// ---------------------------------------------------------------- layout
constexpr int SLOT = 52, SGAP = 6;
int hotbarW() { return 9 * (SLOT + SGAP) - SGAP; }
int hotbarX() { return (g_winW - hotbarW()) / 2; }
int hotbarY() { return 24; }
void slotRect(int i, int& x, int& y) { x = hotbarX() + i * (SLOT + SGAP); y = hotbarY(); }
// the four backpack rows sit directly on the hotbar, sharing its pitch, so
// the Alt column and the catalog's inventory grid line up with the slots
void invCellRect(int row, int col, int& x, int& y) {
    x = hotbarX() + col * (SLOT + SGAP);
    y = hotbarY() + (row + 1) * (SLOT + SGAP);
}
// the bottom band the catalog must leave for the backpack grid + hotbar
int invReserve() { return hotbarY() + 4 * (SLOT + SGAP) + 14; }
// The catalog is a compact, scrollable grid with category tabs. Entries are
// filtered by tab; the grid indexes the FILTERED list.
constexpr int CELL_W = 72, CELL_H = 58, COLS = 9, PAD = 14, HEADER = 36, FOOTER = 26;
constexpr int TAB_H = 24;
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
int catVisibleRows() {
    int total = catRows();
    int maxVisible = (g_winH - invReserve() - PAD * 2 - HEADER - FOOTER - TAB_H) / CELL_H;
    if (maxVisible < 1) maxVisible = 1;
    return total < maxVisible ? total : maxVisible;
}
int catMaxScroll() { int m = catRows() - catVisibleRows(); return m < 0 ? 0 : m; }
int panelW()  { return PAD * 2 + COLS * CELL_W; }
int panelH()  { return PAD + HEADER + catVisibleRows() * CELL_H + FOOTER + TAB_H + PAD; }
int panelX()  { return (g_winW - panelW()) / 2 + (int)g_uiShiftX; }
// centred in the band above the backpack grid, not behind it
int panelY()  {
    return invReserve() + (g_winH - invReserve() - panelH()) / 2 +
           (int)g_uiShiftY + g_catShiftY;
}
int catTabRect(int t, int& x, int& y, int& w) {
    w = (panelW() - PAD * 2 - (CT_COUNT - 1) * 6) / CT_COUNT;
    x = panelX() + PAD + t * (w + 6);
    y = panelY() + PAD + FOOTER;
    return w;
}
// returns false when the cell is scrolled out of view (i indexes the
// FILTERED list)
bool cellRect(int i, int& x, int& y) {
    int col = i % COLS, row = i / COLS;
    int vrow = row - g_catScroll;
    if (vrow < 0 || vrow >= catVisibleRows()) return false;
    x = panelX() + PAD + col * CELL_W;
    y = panelY() + PAD + FOOTER + TAB_H + (catVisibleRows() - 1 - vrow) * CELL_H;
    return true;
}

} // namespace

// ------------------------------------------------------------ public API
int uiSlotCount() { return 9; }
int uiSelectedSlot() { return g_sel; }
void uiSelectSlot(int i) { if (i >= 0 && i < 9) g_sel = i; }
void uiCycleSlot(int dir) { g_sel = (g_sel + dir + 9) % 9; }
void uiClearSlot() { g_slots[g_sel] = Item{ MAT_EMPTY, SHAPE_BLOCK }; }
void uiGetSlots(Item* out) { for (int i = 0; i < 9; ++i) out[i] = g_slots[i]; }
void uiSetSlots(const Item* in) { for (int i = 0; i < 9; ++i) g_slots[i] = in[i]; }

const Item* uiSelectedItem() {
    return g_slots[g_sel].mat == MAT_EMPTY ? nullptr : &g_slots[g_sel];
}

const char* uiSelectedLabel() {
    if (g_slots[g_sel].mat == MAT_EMPTY) return "EMPTY";
    for (int i = 0; i < catalogN(); ++i)
        if (g_catEntries[i].mat == g_slots[g_sel].mat &&
            g_catEntries[i].shape == g_slots[g_sel].shape)
            return g_catEntries[i].name.c_str();
    return "?";
}
bool uiMenuOpen() { return g_catalog; }
void uiSetMenuOpen(bool open) { g_catalog = open; g_catScroll = 0; }
void uiCatalogScroll(int dir) {
    g_catScroll += dir;
    int m = catMaxScroll();
    if (g_catScroll < 0) g_catScroll = 0;
    if (g_catScroll > m) g_catScroll = m;
}

// ------------------------------------------------------------ screen hooks
void uiGameInit()   { buildCatalog(); }
void uiGameReset() { g_catalog = false; }
bool uiGameCatalogOpen() { return g_catalog; }

void uiGameClick(int x, int y) {
    // game screen: hotbar + catalog
    for (int i = 0; i < 9; ++i) {
        int sx, sy; slotRect(i, sx, sy);
        if (inRect(x, y, sx, sy, SLOT, SLOT)) { g_sel = i; return; }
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
    for (int i = 0; i < catN(); ++i) {
        int cx, cy;
        if (!cellRect(i, cx, cy)) continue;
        if (inRect(x, y, cx, cy, CELL_W, CELL_H)) {
            const CatEntry& e = g_catEntries[g_catFiltered[i]];
            g_slots[g_sel] = Item{ e.mat, e.shape };
            return;
        }
    }
}

// ---- the game screen: the hotbar and the item catalog
void uiGameDraw() {
    // The hotbar. The selection frame slides from slot to slot instead of
    // jumping, and the item of the selected slot pops when the selection
    // changes.
    for (int i = 0; i < 9; ++i) {
        int x, y; slotRect(i, x, y);
        rect((float)x, (float)y, SLOT, SLOT, 0.02f, 0.02f, 0.03f, 0.55f);
        borderRect((float)x, (float)y, SLOT, SLOT, 1.5f,
                   0.55f, 0.55f, 0.60f, 0.8f);
        char num[2] = { (char)('1' + i), 0 };
        setCol(0.80f, 0.80f, 0.85f, 0.9f);
        drawText(x + 3.f, y + SLOT - LP_EM - 3.f, 1.0f, num);
        if (g_slots[i].mat != MAT_EMPTY) {
            const float pop = (i == g_sel) ? (1.f + 0.18f * g_hotPop) : 1.f;
            drawIcon(g_slots[i].mat, g_slots[i].shape,
                     x + SLOT * 0.5f, y + SLOT * 0.5f - 2.f, 30.f * pop);
        }
    }
    // the sliding selection frame
    {
        const float fx = (float)lroundf(g_hotSelX);
        const float fy = (float)lroundf(g_hotSelY);
        borderRect(fx, fy, SLOT, SLOT, 3.f, 1.f, 1.f, 1.f, 0.95f);
        // a soft glow under the frame
        rect(fx + 3.f, fy + 3.f, SLOT - 6.f, SLOT - 6.f,
             1.f, 1.f, 1.f, 0.05f);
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
    char hdr[64];
    snprintf(hdr, sizeof(hdr), "Items - click to add to slot %d", g_sel + 1);
    setCol(1.f, 1.f, 1.f, 1.f);
    drawText(panelX() + PAD + 0.f, panelY() + panelH() - PAD - LP_EM, 1.0f, hdr);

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
        int tw = textW(e.label.c_str(), 0.7f);
        setCol(0.90f, 0.90f, 0.92f, 1.f);
        drawText(x + ((float)CELL_W - tw) * 0.5f, y + 4.f, 0.7f, e.label.c_str());
    }

    // scrollbar (right edge of the grid area)
    if (catMaxScroll() > 0) {
        float gx = (float)(panelX() + panelW() - PAD + 4);
        float gy0 = (float)(panelY() + PAD + FOOTER + TAB_H);
        float gh = (float)(catVisibleRows() * CELL_H);
        rect(gx, gy0, 4.f, gh, 1.f, 1.f, 1.f, 0.08f);
        float frac = (float)catVisibleRows() / (float)catRows();
        float h = gh * frac;
        float maxScroll = (float)catMaxScroll();
        float ty = (maxScroll > 0.f)
                     ? (gh - h) * ((float)g_catScroll / maxScroll) : 0.f;
        rect(gx, gy0 + ty, 4.f, h, 0.62f, 0.68f, 0.78f, 0.95f);
    }

    const char* foot = "E/Esc close   X clear slot   wheel select slot   Shift+wheel block size";
    if (catMaxScroll() > 0)
        foot = "wheel scroll   E/Esc close   X clear slot   Shift+wheel block size";
    if (hoverName) foot = hoverName;
    setCol(0.85f, 0.85f, 0.60f, 1.f);
    drawText(panelX() + PAD + 0.f, panelY() + PAD + 4.f, 1.0f, foot);
    g_fade = saveFade;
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
    for (int i = 0; i < 9; ++i)
        sig = sig * 131u + (uint32_t)g_slots[i].mat * 4u +
              (uint32_t)g_slots[i].shape;
    if (sig != g_hotSig) { g_hotSig = sig; g_hotPop = 1.f; }
    g_hotPop = smoothTo(g_hotPop, 0.f, 0.085f, g_dt);
    if (g_hotPop < 0.002f) g_hotPop = 0.f;
}
}

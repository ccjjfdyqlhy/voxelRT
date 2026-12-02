#pragma once
// The three player tools.
//
//   TOOL_SINGLE  the classic crosshair: LMB breaks, RMB places, one item
//                (large / medium / small) at a time
//   TOOL_BRUSH   holds paint: a blob of voxels (free) or a sphere (shape).
//                LMB held paints continuously, RMB held erases continuously;
//                Shift+wheel changes the brush size
//   TOOL_DEFINE  region work. CURSOR: drag a box selection with LMB, then
//                transform it with the shortcut keys (translate / rotate /
//                mirror / scale / stamp, the same ops the Python SDK offers).
//                HAND: right-click a selection to physicalize it into a
//                rigid body (see entities.h), hold LMB to grab and drag a
//                body, tap LMB to give it a shove at the hit point.

#include "core_types.h"
#include "world.h"

#include <vector>

inline int64_t floorDivL(int64_t v, int64_t d) {
    int64_t q = v / d;
    return (v % d != 0 && ((v < 0) != (d < 0))) ? q - 1 : q;
}

enum ToolId { TOOL_SINGLE = 0, TOOL_BRUSH, TOOL_DEFINE, TOOL_COUNT };
enum BrushKind { BRUSH_FREE = 0, BRUSH_SHAPE };   // free = voxel blob, shape = sphere
enum DefineKind { DEFINE_CURSOR = 0, DEFINE_HAND };

extern int g_tool;
extern int g_brushKind;
extern int g_defineKind;
extern int g_brushSize;      // across, in large blocks (1..8); free brush cube
                             // edge, shape brush sphere diameter

// inclusive window-local LARGE-cell box (x0<=x1 etc). An inactive selection
// still keeps its last box so the hand tool can re-physicalize.
struct BoxSel {
    bool active = false;
    int x0 = 0, y0 = 0, z0 = 0, x1 = 0, y1 = 0, z1 = 0;
    // The drag anchor: the corner the box grows from. It is kept apart from
    // the bounds, because the bounds are the AABB of anchor + cursor and
    // would otherwise slide to whichever corner happens to be the smaller
    // one - the start point of a drag would then wander.
    int  ax = 0, ay = 0, az = 0;
    int sx() const { return x1 - x0 + 1; }
    int sy() const { return y1 - y0 + 1; }
    int sz() const { return z1 - z0 + 1; }
    void set(int ax, int ay, int az, int bx, int by, int bz);
    void beginDrag(int x, int y, int z);  // the anchor is the press point
    void dragTo(int x, int y, int z);     // grow the box from the anchor
};
extern BoxSel g_sel;         // the define-tool selection
extern bool g_selDragging;   // LMB is held, box follows the crosshair

const char* toolName(int t);
const char* brushKindName(int k);
const char* defineKindName(int k);

// one brush dab at the picked cell. mat=MAT_EMPTY erases. Returns true when
// the world changed (caller journals; brush strokes journal per large cell).
bool brushDab(World& w, const Pick& pk, uint8_t mat);

// ---- selection transforms (the Python SDK's ops, on the window's grid).
// All of them journal the result, so they survive save/load. They fail
// (return false) when the box or its result leaves the render window.
enum SelOp {
    SEL_TRANSLATE,   // dx,dy,dz in large blocks
    SEL_ROTATE,      // axis 0=x 1=y 2=z, quarter turns (sign matters)
    SEL_MIRROR,      // axis 0=x 1=y 2=z
    SEL_SCALE,       // factor 2 doubles (smaller scales would lose voxels)
    SEL_STAMP,       // copy the box to (dx,dy,dz) large blocks away
    SEL_FILL,        // value: MAT_EMPTY clears the box, else fills
};
bool selectionTransform(World& w, SelOp op, int a = 0, int b = 0, int c = 0,
                        int value = 0);

// the large cell the crosshair points at (window-local), even when it
// points at empty air along the ray (clamped to PICK range); returns false
// when the ray leaves the window entirely
bool pickLargeCell(World& w, const Pick& pk, int& cx, int& cy, int& cz);

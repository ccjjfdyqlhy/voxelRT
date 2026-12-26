#pragma once
// Screen-space UI: 9-slot hotbar + 36-slot backpack (Alt lifts the column
// above the selected slot), item catalog (E, drag into slots), pause menu
// (ESC), main menu + scene-select screens, and an options screen (graphics
// sliders with tooltips + the render/interface/hardware tabs +
// key bindings). The main menu and pause screen are docked to the LEFT
// screen edge with borderless translucent "glass" buttons (the Continue /
// Resume entries are teal, everything else colourless; hover adds white).
// Drawn with legacy OpenGL on top of the ray-traced frame.
//
// Implementation: one file per screen (ui_game / ui_main / ui_scenes /
// ui_pause / ui_options) on top of a shared engine (ui_engine.h/.cpp -
// animation kernel, primitives, screen manager, input dispatch).

#include "core_types.h"
#include <cstddef>

// Item shapes. All block materials are ONE item (SHAPE_BLOCK); the placement
// size (large / medium / small) is a mode toggled with Shift+wheel, not part
// of the item. Spheres stay separate items. Old saves used SHAPE_LARGE = 0 and
// SHAPE_SMALL = 1 for blocks: both load as SHAPE_BLOCK (see applyState).
enum BlockShape { SHAPE_BLOCK = 0, SHAPE_SPHERE = 2 };

// block placement sizes (Shift+wheel): the medium block fills an aligned
// 4x4x4 group of small slots (0.5 units); each size snaps to its own grid
enum BlockSize { BSIZE_SMALL = 0, BSIZE_MEDIUM = 1, BSIZE_LARGE = 2 };

struct Item {
    uint8_t mat;    // MAT_EMPTY = empty slot
    int     shape;  // BlockShape
};

void uiInit(int winW, int winH);
void uiShutdown();

// ------------------------------------------------------------- hotbar
int          uiSlotCount();          // always 9
int          uiSelectedSlot();
void         uiSelectSlot(int i);
void         uiCycleSlot(int dir);   // +1 / -1 with wraparound
void         uiClearSlot();
const Item*  uiSelectedItem();       // nullptr when the slot is empty
const char*  uiSelectedLabel();      // full name or "EMPTY"
void         uiGetSlots(Item* out);  // copy out all 9 slots (for saving)
void         uiSetSlots(const Item* in); // restore all 9 slots (loading)

// ------------------------------------------------------------- inventory
// 45 slots in total: the 9 hotbar slots plus a 4x9 backpack aligned on the
// hotbar columns. Hold Alt in the game to lift the column above the
// selected hotbar slot (staggered slide-up); the wheel walks a cursor up
// and down it, and releasing Alt swaps the cell under the cursor with the
// hotbar slot (cursor row 0 = the hotbar slot itself: no swap).
void         uiGetInventory(Item* out);       // 36 items, row 0 = just above the hotbar
void         uiSetInventory(const Item* in);
void         uiAltHold(bool down);            // Alt pressed / released
bool         uiInvPeek();                     // the Alt column is open (input routes to it)
void         uiInvNav(int dir);               // walk the cursor, +1 = up a row

// ------------------------------------------------------------- catalog (E)
bool uiMenuOpen();
void uiSetMenuOpen(bool open);
void uiCatalogScroll(int dir);   // scroll the catalog (wheel while open)

// ------------------------------------------------------------- pause / options
void uiOptionsScroll(int dir); // wheel over the options content (+1 up, -1 down)
bool uiPauseOpen();        // pause screen visible
bool uiOptionsOpen();      // options screen visible
void uiOpenPause();        // show pause screen
void uiResume();           // back to the game
void uiShowOptions();      // pause/main -> options
void uiOptionsTab(int tab); // select a tab (0 Render, 1 World .. 5 Legal)
void uiBackToPause();      // options -> where it was opened from
bool uiAnyOverlayOpen();   // any screen != game (pointer should be free)

// ------------------------------------------------------------- main menu / scenes
bool uiMenuMode();         // main menu, scene select or options-from-menu shown
bool uiMainOpen();         // main menu screen visible
bool uiScenesOpen();       // scene-select screen visible
void uiScenesScroll(int dir); // wheel over the scene list (+1 up, -1 down)
void uiEnterMenu();        // show the main menu (main saves before calling)

// one-shot events polled by the main loop:
bool uiTakeOpenScene(char* out, size_t n); // CONTINUE / OPEN / CREATE & PLAY
bool uiTakeQuitApp();                      // QUIT on the main menu
bool uiTakeBackToMenu();                   // "Save & Menu" on the pause screen

// ------------------------------------------------------------- text input
// Feed key presses here (XLookupString output). Returns true when consumed
// by an active text field (scene names on the scenes screen).
bool uiTextKey(int keysym, const char* text);

// ------------------------------------------------------------- key binding
bool uiWaitingForKey();    // options screen is capturing the next key press
void uiBindKeySym(int ks); // assign (KEY_ESCAPE cancels)

// ------------------------------------------------------------- input (X11 coords)
void uiSetMouse(int x, int yTop);
void uiClick(int x, int yTop);  // left button pressed
void uiMouseUp(int x = -1, int yTop = -1); // left button released (ends drags);
                                           // pass the X11 point to resolve item drops

// ------------------------------------------------------------- draw
void uiDraw();               // after frame blit, before swap

// ------------------------------------------------------------- HUD helpers
// Raw text/rect drawing in uiDraw's screen space (x right, y UP from the
// bottom edge, text y = em box bottom). Used by the top-left info HUD.
void uiHudText(float x, float y, float scale, const char* s);
int  uiHudTextW(const char* s, float scale);
void uiHudRect(float x, float y, float w, float h,
               float r, float g, float b, float a);
int  uiHudLineH();           // pixel step between HUD lines at scale 1

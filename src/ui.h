#pragma once
// Screen-space UI: 9-slot hotbar, item catalog (E), pause menu (ESC),
// main menu + scene-select screens, and an options screen (graphics
// sliders with tooltips + renderer tab + infra hardware/multi-GPU tab +
// key bindings). The main menu and pause screen are docked to the LEFT
// screen edge with borderless translucent "glass" buttons (the Continue /
// Resume entries are teal, everything else colourless; hover adds white).
// Drawn with legacy OpenGL on top of the ray-traced frame.

#include "renderer.h"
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
void uiOptionsTab(int tab); // select a tab (0 Graphics .. 4 Keybind)
void uiBackToPause();      // options -> where it was opened from
bool uiAnyOverlayOpen();   // any screen != game (pointer should be free)

// ------------------------------------------------------------- main menu / scenes
bool uiMenuMode();         // main menu, scene select or options-from-menu shown
bool uiMainOpen();         // main menu screen visible
bool uiScenesOpen();       // scene-select screen visible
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
void uiBindKeySym(int ks); // assign (XK_Escape cancels)

// ------------------------------------------------------------- input (X11 coords)
void uiSetMouse(int x, int y);
void uiClick(int x, int y);  // left button pressed
void uiMouseUp();            // left button released (ends slider drags)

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

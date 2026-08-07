#pragma once
// Screen-space UI: 9-slot hotbar, item catalog (E), pause menu (ESC),
// and an options screen (graphics sliders + key bindings).
// Drawn with legacy OpenGL on top of the ray-traced frame.

#include "renderer.h"

enum BlockShape { SHAPE_LARGE = 0, SHAPE_SMALL = 1, SHAPE_SPHERE = 2 };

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

// ------------------------------------------------------------- pause / options
bool uiPauseOpen();        // pause screen visible
bool uiOptionsOpen();      // options screen visible
void uiOpenPause();        // show pause screen
void uiResume();           // back to the game
void uiShowOptions();      // pause -> options
void uiBackToPause();      // options -> pause
bool uiAnyOverlayOpen();   // catalog || pause || options (pointer should be free)
bool uiTakeQuitRequest();  // true once after SAVE + QUIT is pressed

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

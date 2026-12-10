#pragma once
// The shared UI engine. Every screen lives in its own translation unit
// (ui_game.cpp, ui_main.cpp, ui_scenes.cpp, ui_pause.cpp, ui_options.cpp)
// and depends only on this header: the animation kernel, the drawing
// primitives, the screen manager and the state every screen sees. The
// public game-facing API stays in ui.h and is implemented across the
// engine (screen management, input dispatch, HUD helpers) and the screen
// files (the hotbar / catalog in ui_game.cpp).

#include "core_types.h"       // int64 world types + shared math
#include "lanapixel_font.h" // LP_EM / LP_ADV (every screen lays out text)
#include <cstdint>

// ------------------------------------------------------------- screens
enum UiScreen { SCR_GAME = 0, SCR_PAUSE, SCR_OPTIONS, SCR_MAIN, SCR_SCENES };

// ------------------------------------------------------------ shared state
// window / input (uiClick flips the X11 point once; screens see bottom-origin)
extern int  g_winW, g_winH;
extern int  g_mx, g_my;          // bottom-origin mouse position
extern bool g_lmbDown;           // the left mouse button is held down
extern unsigned g_uiTick;        // frame counter (text caret blink)
// F1 hides the gameplay UI: the game screen draws no hotbar / Alt column.
// Set by main.cpp every frame; menus keep working (screens other than game).
extern bool g_gameUiHidden;

// animation kernel (the engine writes g_dt / g_fade, screens read them)
extern float g_fade;             // global alpha multiplier (screen cross-fade)
extern float g_dt;               // seconds since the previous frame
float clamp01(float v);
float smoothTo(float cur, float target, float tau, float dt);
float easeOutCubic(float t);
void  setCol(float r, float g, float b, float a);   // alpha scaled by g_fade

// eased hover / press feedback, keyed by a stable widget id
unsigned widgetKey(const char* label, int x, int y);
unsigned widgetKeyId(int id, int x, int y);
float hoverAnim(unsigned key, bool hovered);
float pressAnim(unsigned key, bool down);
int  widgetX(float x);           // widget position without the transition shift
int  widgetY(float y);

// ---------------------------------------------------------- primitives
void rect(float x, float y, float w, float h, float r, float g, float b, float a);
// a darkening scrim that fades out towards the right: ONE quad with a ramp
// texture. Overlapping translucent strips are blended twice and leave a dark
// line on every boundary, which cuts the scene behind them into stripes.
void scrimGradient(float x, float y, float w, float h, float alpha);
void borderRect(float x, float y, float w, float h, float t,
                float r, float g, float b, float a);
void circle(float cx, float cy, float rad, float r, float g, float b, float a);
void drawText(float x, float y, float scale, const char* s);
void drawTextCentered(float cx, float cy, float scale, const char* s);
int  textW(const char* s, float scale);
int  glyphFor(char c);           // font atlas index of a character
void matColor(uint8_t m, float& r, float& g, float& b);
void drawIcon(uint8_t mat, int shape, float cx, float cy, float size);

bool button(float x, float y, float w, float h, const char* label,
            int mx, int my, float scale = 1.5f);
void buttonDisabled(float x, float y, float w, float h, const char* label,
                    float scale = 1.5f);
// borderless translucent "glass" button (the left-docked menus)
extern const float GLASS_TEAL[4];   // the Continue / Resume tint
extern const float GLASS_CLEAR[4];
bool glassButton(float x, float y, float w, float h, const char* label,
                 int mx, int my, const float* tint, float scale, float alpha);
void glassButtonDisabled(float x, float y, float w, float h, const char* label,
                         float scale, float alpha);

bool inRect(int px, int py, int x, int y, int w, int h);

// ------------------------------------------- left-docked menu column (main + pause)
constexpr int PBTN_W = 320, PBTN_H = 46, PBTN_GAP = 60;
constexpr int MENU_LEFT = 72;   // left margin of the docked menu column
int pauseBtnX();
int pauseBtnY(int i);

// -------------------------------------------------------- screen manager
extern int  g_screen;            // the showing Screen
extern int  g_optionsFrom;       // where options was opened from (pause or main)
void setScreen(int s);           // switch the screen and start the cross-fade

// the offset the incoming screen slides by during the transition (whole
// pixels); layout helpers add it so the drawn position and the hit test
// always agree
extern float g_uiShiftX, g_uiShiftY;

// the entrance stagger of the screen being drawn (the outgoing screen keeps
// its items whole): the incoming one lets them join one after the other
float staggerAlpha(int i);

// one-shot intents: buttons set them, the uiTake* API consumes them
extern bool g_quitApp, g_backToMenu, g_openPending;
extern char g_openScene[64];
extern char g_lastScene[64];     // cached CONTINUE target

// ------------------------------------------ per-screen entry points
// ui_game.cpp - the hotbar, the inventory column and the item catalog
void uiGameInit();
void uiGameAnimStep();
void uiGameDraw();
void uiGameClick(int x, int y);
void uiGameMouseUp(int x, int y);   // resolves an item drag
bool uiGameCatalogOpen();        // the item catalog (E) is showing
// the item window's cells (the smoke checks drive the item drag through
// them: press a catalog entry, release over a hotbar slot)
bool uiGameCatalogCellRect(int index, int& x, int& y);
bool uiGameHotbarSlotRect(int index, int& x, int& y);
bool uiGameBackpackCellRect(int index, int& x, int& y);
bool uiGameLayoutOk();       // the item window's bands do not overlap
void uiGameReset();              // leaving the game for the menu
// ui_main.cpp - the main menu and the startup title sequence
void uiMainDraw();
void uiMainClick(int x, int y);
// ui_scenes.cpp - the scene selection
void uiScenesDraw();
void uiScenesClick(int x, int y);
bool uiScenesTextKey(int keysym, const char* text); // false when not consumed
void uiScenesReset();            // clear the text fields / confirms
void uiScenesRefresh();          // re-read the scene list
// ui_pause.cpp - the pause screen
void uiPauseDraw();
void uiPauseClick(int x, int y);
// ui_options.cpp - the options screen (six tabs)
void uiOptionsInit();
void uiOptionsAnimStep();
void uiOptionsDraw();
void uiOptionsClick(int x, int y);
void uiOptionsMouseDrag();       // a slider is being dragged (mouse moved)
void uiOptionsMouseUp();         // the button was released
void uiOptionsEndInteract();     // drop keybind capture / slider drags
void uiOptionsCloseOverlay();    // ... and close the open dropdown
void uiOptionsSetTab(int tab);
bool uiOptionsWaitingForKey();   // capturing the next key press
void uiOptionsBindKeySym(int ks);
void uiOptionsScrollBy(int dir); // wheel over the options content


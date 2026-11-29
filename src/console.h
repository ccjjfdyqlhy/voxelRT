#pragma once
// The in-game command console.
//
// Press T or / to open, type a command, Enter runs it, Escape closes.
// Up/Down walks the input history, Tab completes the command word, and the
// results scroll in a log above the input line.
//
// Commands (bare words, a leading '/' is tolerated):
//   help | ?                 list the commands
//   mv self <x> <y> <z>      teleport the player (also `mv <x> <y> <z>`,
//                            aliases: tp / teleport)
//   pos                      print the exact absolute block position
//   clear                    clear the log
//
// Coordinates accept plain integers/decimals (`128`, `-3.5`) and Minecraft
// style `~` offsets relative to the current position (`~`, `~10`, `~-4.5`).
// Integer blocks are kept in int64, so a teleport stays exact at any
// distance from the origin (same philosophy as the window origin itself).
//
// The console is a game overlay: while it is open the movement, mouse-look
// and edit inputs are suspended and the world freezes (like the pause menu)
// - the last frame stays on screen behind the console.
//
// The command handlers act on the game through the two hooks below, both
// implemented in main.cpp where the player and the world live.

#include <cstddef>
#include <cstdint>

void consoleInit();
void consoleShutdown();

bool consoleIsOpen();
void consoleSetOpen(bool open);       // open (clears the input) / close

// Feed a key press (keysym + XLookupString text, like uiTextKey). Returns
// true when the console consumed it; main then skips the game key handling.
bool consoleTextKey(int keysym, const char* text);

// Draw the console (bottom strip: log lines above the input line) in the
// UI's screen space. No-op when closed.
void consoleDraw();

// Append one line to the log (command feedback). Line kind: 0 = normal,
// 1 = error, 2 = echoed input.
void consoleLog(const char* line, int kind = 0);

// ---- hooks implemented by the game (main.cpp) ---------------------------
// Exact absolute BLOCK position of the player's feet (floor of it).
void gameAbsBlock(int64_t& bx, int64_t& by, int64_t& bz);
// Teleport to an absolute position: integer block (bx,by,bz) plus the
// fractional offset inside that block (0..1). Returns false when the target
// was rejected (out of the generated Y range after clamping is applied
// inside, so in practice always true - feedback goes through consoleLog).
bool gameTeleportAbs(int64_t bx, int64_t by, int64_t bz,
                     double fx, double fy, double fz);

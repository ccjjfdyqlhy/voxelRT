#pragma once
// The in-game command console.
//
// Press T or / to open, type a command, Enter runs it, Escape closes.
// Up/Down walks the input history, Tab completes the command word AND the
// argument under the caret (materials, weather names, ...), the wheel or
// PageUp/PageDown scrolls the log, and a hint line above the input shows the
// usage of the command being typed.
//
// The command set is a REGISTRY: console.cpp owns the engine (input, history,
// log, drawing, help/clear built-ins) and the game registers its commands at
// startup with consoleAddCommand(), each with an optional argument
// completer. See main.cpp's registerConsoleCommands() for the game's set.
//
// Commands are bare words matched ASCII case-insensitively; a leading '/'
// is tolerated (and is kept by Tab completion). Arguments are
// whitespace-separated; coordinates accept plain integers/decimals (`128`,
// `-3.5`) and Minecraft-style `~` offsets relative to the player (`~`,
// `~10`, `~-4.5`) where a command says so. Integer blocks stay in int64, so
// a teleport is exact at any distance from the origin.
//
// Log kinds: 0 normal, 1 error (red), 2 echoed input (teal), 3 highlight
// (teal, for success lines). consoleLogf formats like printf.
//
// The console is a game overlay: while it is open the movement, mouse-look
// and edit inputs are suspended and the world freezes (like the pause menu)
// - the last frame stays on screen behind the console.

#include <cstddef>
#include <cstdint>

// A command handler receives the tokenized arguments (argv[0] is the word
// the user typed - the name or an alias - then the arguments). Feedback goes
// through consoleLog / consoleLogf.
typedef void (*ConsoleCmdFn)(int argc, char** argv);

// An argument completer: `word` is the token being completed (not NUL-padded
// beyond its length). Copy up to maxOut candidate strings (NUL-terminated,
// may point at static storage) into out and return how many were written.
typedef int (*ConsoleArgFn)(const char* word, const char** out, int maxOut);

void consoleInit();
void consoleShutdown();

// Register a command (after consoleInit; main.cpp does it once at startup).
// The strings are copied; alias and completer may be null. Registering a
// name that already exists replaces that entry.
void consoleAddCommand(const char* name, const char* alias, const char* args,
                       const char* help, ConsoleCmdFn run,
                       ConsoleArgFn completeArgs = nullptr);

bool consoleIsOpen();
void consoleSetOpen(bool open);       // open (clears the input) / close

// Feed a key press (keysym + XLookupString text, like uiTextKey). Returns
// true when the console consumed it; main then skips the game key handling.
bool consoleTextKey(int keysym, const char* text);

// Scroll the log without moving the caret: +1 shows one older line, -1 one
// newer. Input, Enter and executed commands snap back to the newest line.
void consoleWheel(int dir);

// Draw the console (bottom strip: hint + log lines above the input line) in
// the UI's screen space. No-op when closed.
void consoleDraw();

// Append one line to the log. Line kind: 0 = normal, 1 = error,
// 2 = echoed input, 3 = highlight.
void consoleLog(const char* line, int kind = 0);
void consoleLogf(int kind, const char* fmt, ...);
// Write the whole log to stderr (headless smoke runs read command output).
void consoleDumpLogStderr();

// One coordinate token: [~][+-]digits[.digits]. `~` makes it relative to
// `cur` (the player's current block). Splits the value into an exact
// integer block and a fraction in [0,1). False on junk.
bool consoleParseCoord(const char* tok, int64_t cur, int64_t& outB, double& outF);

// ---- hooks implemented by the game (main.cpp) ---------------------------
// Exact absolute BLOCK position of the player's feet (floor of it).
void gameAbsBlock(int64_t& bx, int64_t& by, int64_t& bz);
// Teleport to an absolute position: integer block (bx,by,bz) plus the
// fractional offset inside that block (0..1). Returns false when the target
// was rejected (out of the generated Y range after clamping is applied
// inside, so in practice always true - feedback goes through consoleLog).
bool gameTeleportAbs(int64_t bx, int64_t by, int64_t bz,
                     double fx, double fy, double fz);

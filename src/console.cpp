// The in-game command console (see console.h). This file owns the state,
// the key handling, the parsing and the drawing; the actual game actions
// live in main.cpp behind the gameAbsBlock / gameTeleportAbs hooks.

#include "console.h"
#include "ui_engine.h"        // g_winW/g_winH, g_uiTick/g_dt, rect/drawText/setCol
#include "renderer.h"         // CHUNK / SET_CHUNKS (the `pos` output)

#include <X11/keysym.h>
#include <GL/gl.h>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

// ------------------------------------------------------------ input state
constexpr int IN_CAP = 200;   // input line capacity
char    g_in[IN_CAP + 1];
int     g_len = 0;
int     g_caret = 0;          // insertion index (0..g_len)
bool    g_open = false;

// ------------------------------------------------------------ history
constexpr int HIST_CAP = 32;
char    g_hist[HIST_CAP][IN_CAP + 1];
int     g_histCount = 0;
int     g_histView = -1;      // -1 = the live input (not walking history)
char    g_draft[IN_CAP + 1];  // the input as it was when Up was first pressed
int     g_draftLen = 0;

// ------------------------------------------------------------ log
constexpr int LOG_CAP = 96;
struct LogLine { char s[168]; unsigned char kind; };
LogLine g_log[LOG_CAP];
int     g_logCount = 0;       // lines in the ring (<= LOG_CAP)
int     g_logNext = 0;        // next write index

// open animation: 0 = closed, eases to 1 while open
float   g_anim = 0.f;

int64_t floorDivI64(int64_t v, int64_t d) {
    int64_t q = v / d;
    if ((v % d != 0) && ((v < 0) != (d < 0))) --q;
    return q;
}

void logPush(const char* s, int kind) {
    LogLine& l = g_log[g_logNext];
    snprintf(l.s, sizeof(l.s), "%s", s);
    l.kind = (unsigned char)kind;
    g_logNext = (g_logNext + 1) % LOG_CAP;
    if (g_logCount < LOG_CAP) ++g_logCount;
}

void historyPush(const char* line) {
    if (!line[0]) return;
    int newest = g_histCount - 1;                       // ring slot of the newest
    if (g_histCount > 0 && !strcmp(g_hist[newest % HIST_CAP], line))
        return;                                         // no immediate duplicates
    if (g_histCount < HIST_CAP) {
        snprintf(g_hist[g_histCount % HIST_CAP], IN_CAP + 1, "%s", line);
        ++g_histCount;
    } else {
        // full ring: drop the oldest by shifting everything down one slot
        memmove(g_hist[0], g_hist[1], sizeof(g_hist[0]) * (HIST_CAP - 1));
        snprintf(g_hist[HIST_CAP - 1], IN_CAP + 1, "%s", line);
    }
}

// ------------------------------------------------------------ tokenizer
int tokenize(char* line, char** argv, int maxArgv) {
    int argc = 0;
    char* p = line;
    while (*p && argc < maxArgv) {
        while (*p == ' ' || *p == '\t') ++p;
        if (!*p) break;
        argv[argc++] = p;
        while (*p && *p != ' ' && *p != '\t') ++p;
        if (*p) *p++ = 0;
    }
    return argc;
}

// One coordinate: [~][+-]digits[.digits]. `~` makes it relative to the
// player's current BLOCK (the sub-block fraction is not part of the base).
// Splits the result into an integer block (int64, exact) and a fraction in
// [0,1) so a teleport keeps arbitrary-precision coordinates all the way.
bool parseCoord(const char* tok, int64_t cur, int64_t& outB, double& outF) {
    const char* p = tok;
    bool rel = *p == '~';
    if (rel) ++p;
    bool neg = false;
    if (*p == '+') ++p;
    else if (*p == '-') { neg = true; ++p; }
    bool any = false;
    int64_t ip = 0;
    while (*p >= '0' && *p <= '9') {
        if (ip < (int64_t)9e17) ip = ip * 10 + (*p - '0');  // saturate, no wrap
        ++p; any = true;
    }
    double fp = 0.0;
    if (*p == '.') {
        ++p;
        double scale = 0.1;
        while (*p >= '0' && *p <= '9') { fp += (*p - '0') * scale; scale *= 0.1; ++p; any = true; }
    }
    if (*p) return false;        // trailing junk
    if (!any && !rel) return false;  // no digits (bare `~` = current position)
    double total = neg ? -(double)ip - fp : (double)ip + fp;
    if (total > 9.0e15) total = 9.0e15;      // keep floor() exact in double
    if (total < -9.0e15) total = -9.0e15;
    double v = rel ? (double)cur + total : total;
    double fl = floor(v);
    outB = (int64_t)fl;
    outF = v - fl;
    return true;
}

// ------------------------------------------------------------ commands
void cmdHelp(int argc, char** argv);

void cmdPos(int argc, char** argv) {
    (void)argc; (void)argv;
    int64_t bx, by, bz;
    gameAbsBlock(bx, by, bz);
    char buf[168];
    snprintf(buf, sizeof(buf), "position %lld %lld %lld   chunk %lld %lld %lld",
             (long long)bx, (long long)by, (long long)bz,
             (long long)floorDivI64(bx, CHUNK),
             (long long)floorDivI64(by, CHUNK),
             (long long)floorDivI64(bz, CHUNK));
    logPush(buf, 0);
}

void cmdClear(int argc, char** argv) {
    (void)argc; (void)argv;
    g_logCount = 0;
    g_logNext = 0;
}

void cmdMv(int argc, char** argv) {
    // mv self X Y Z  |  mv X Y Z  (self is the only target for now)
    char** a = argv + 1;
    int n = argc - 1;
    if (n >= 1 && (!strcmp(a[0], "self") || !strcmp(a[0], "player"))) {
        ++a; --n;
    }
    if (n != 3) {
        logPush("usage: mv self <x> <y> <z>   (~ = relative, e.g. ~ ~10 ~)", 1);
        return;
    }
    int64_t cbx, cby, cbz;
    gameAbsBlock(cbx, cby, cbz);
    int64_t bx, by, bz;
    double fx, fy, fz;
    if (!parseCoord(a[0], cbx, bx, fx) || !parseCoord(a[1], cby, by, fy) ||
        !parseCoord(a[2], cbz, bz, fz)) {
        logPush("mv: bad coordinate (expected 128, -3.5, ~, ~10, ~-4.5)", 1);
        return;
    }
    if (gameTeleportAbs(bx, by, bz, fx, fy, fz)) {
        auto blk = [](char* o, size_t n, int64_t b, double f) {
            if (f > 1e-9) snprintf(o, n, "%lld%+.2f", (long long)b, f);
            else          snprintf(o, n, "%lld", (long long)b);
        };
        char xs[40], ys[40], zs[40], buf[168];
        blk(xs, sizeof(xs), bx, fx);
        blk(ys, sizeof(ys), by, fy);
        blk(zs, sizeof(zs), bz, fz);
        snprintf(buf, sizeof(buf), "moved to %s %s %s", xs, ys, zs);
        logPush(buf, 0);
    }
}

struct Cmd {
    const char* name;
    const char* alias;     // or nullptr
    const char* args;
    const char* help;
    void (*run)(int, char**);
};
const Cmd CMDS[] = {
    { "help",  "?",     "",                 "list the commands",              cmdHelp },
    { "mv",    "tp",    "self <x> <y> <z>", "teleport (self is optional; ~ = relative)", cmdMv },
    { "pos",   nullptr, "",                 "print the exact absolute block position", cmdPos },
    { "clear", nullptr, "",                 "clear the console log",          cmdClear },
};
constexpr int CMD_COUNT = (int)(sizeof(CMDS) / sizeof(CMDS[0]));

void cmdHelp(int argc, char** argv) {
    (void)argc; (void)argv;
    logPush("commands:", 0);
    for (int i = 0; i < CMD_COUNT; ++i) {
        char buf[168];
        if (CMDS[i].alias)
            snprintf(buf, sizeof(buf), "  %s (%s) %s - %s",
                     CMDS[i].name, CMDS[i].alias, CMDS[i].args, CMDS[i].help);
        else
            snprintf(buf, sizeof(buf), "  %s %s - %s",
                     CMDS[i].name, CMDS[i].args, CMDS[i].help);
        logPush(buf, 0);
    }
}

void execute(char* line) {
    logPush(line, 2);
    while (*line == '/') ++line;   // tolerate a leading slash
    char* argv[8];
    int argc = tokenize(line, argv, 8);
    if (argc == 0) return;
    for (int i = 0; i < CMD_COUNT; ++i)
        if (!strcmp(argv[0], CMDS[i].name) ||
            (CMDS[i].alias && !strcmp(argv[0], CMDS[i].alias))) {
            CMDS[i].run(argc, argv);
            return;
        }
    char buf[168];
    snprintf(buf, sizeof(buf), "unknown command: %s (try help)", argv[0]);
    logPush(buf, 1);
}

// Tab completion over the command words (first token only)
void tabComplete() {
    if (g_caret == 0) return;
    int start = 0;   // where the word being completed starts
    for (int i = 0; i < g_caret; ++i)
        if (g_in[i] == ' ') start = i + 1;
    if (start != 0) return;   // only complete the command word itself
    char word[IN_CAP + 1];
    int wlen = g_caret - start;
    memcpy(word, g_in + start, (size_t)wlen);
    word[wlen] = 0;
    if (wlen == 0) return;
    const char* match[CMD_COUNT * 2];
    int n = 0;
    for (int i = 0; i < CMD_COUNT; ++i) {
        if (!strncmp(CMDS[i].name, word, wlen)) match[n++] = CMDS[i].name;
        if (CMDS[i].alias && !strncmp(CMDS[i].alias, word, wlen)) match[n++] = CMDS[i].alias;
    }
    if (n == 0) return;
    if (n == 1) {
        int repl = (int)strlen(match[0]);
        for (int i = 0; i < repl; ++i) g_in[start + i] = match[0][i];
        g_len = start + repl;
        g_in[g_len++] = ' ';
        g_in[g_len] = 0;
        g_caret = g_len;
        return;
    }
    // several: extend by the common prefix, then list the candidates
    int common = (int)strlen(match[0]);
    for (int i = 1; i < n; ++i) {
        int c = 0;
        while (c < common && match[i][c] == match[0][c]) ++c;
        common = c;
    }
    if (common > wlen) {
        for (int i = wlen; i < common; ++i) g_in[start + i] = match[0][i];
        g_len = g_caret = start + common;
        g_in[g_len] = 0;
    }
    char buf[168] = "";
    size_t used = 0;
    for (int i = 0; i < n && used < sizeof(buf) - 2; ++i)
        used += (size_t)snprintf(buf + used, sizeof(buf) - used, "%s%s",
                                 i ? "  " : "", match[i]);
    logPush(buf, 0);
}

} // namespace

void consoleInit() {
    g_len = g_caret = 0;
    g_in[0] = 0;
    g_open = false;
    g_anim = 0.f;
    g_histCount = 0;
    g_histView = -1;
    g_logCount = 0;
    g_logNext = 0;
    logPush("V2 console - T or / opens, Enter runs, Escape closes. Try: help", 0);
}

void consoleShutdown() {}

bool consoleIsOpen() { return g_open; }

void consoleSetOpen(bool open) {
    if (open == g_open) return;
    g_open = open;
    if (open) {
        g_len = g_caret = 0;
        g_in[0] = 0;
        g_histView = -1;
    }
}

void consoleLog(const char* line, int kind) { logPush(line, kind); }

bool consoleTextKey(int keysym, const char* text) {
    if (!g_open) return false;
    switch (keysym) {
        case XK_Escape:
            consoleSetOpen(false);
            return true;
        case XK_Return: case XK_KP_Enter: {
            char line[IN_CAP + 1];
            memcpy(line, g_in, (size_t)g_len + 1);
            historyPush(line);
            g_len = g_caret = 0;
            g_in[0] = 0;
            g_histView = -1;
            if (line[0]) execute(line);
            return true;
        }
        case XK_BackSpace:
            if (g_caret > 0) {
                memmove(g_in + g_caret - 1, g_in + g_caret, (size_t)(g_len - g_caret) + 1);
                --g_len; --g_caret;
            }
            return true;
        case XK_Delete:
            if (g_caret < g_len) {
                memmove(g_in + g_caret, g_in + g_caret + 1, (size_t)(g_len - g_caret - 1) + 1);
                --g_len;
            }
            return true;
        case XK_Left:
            if (g_caret > 0) --g_caret;
            return true;
        case XK_Right:
            if (g_caret < g_len) ++g_caret;
            return true;
        case XK_Home:
            g_caret = 0;
            return true;
        case XK_End:
            g_caret = g_len;
            return true;
        case XK_Tab:
            tabComplete();
            return true;
        case XK_Up: {
            if (g_histCount == 0) return true;
            if (g_histView < 0) {           // stash the draft
                memcpy(g_draft, g_in, (size_t)g_len + 1);
                g_draftLen = g_len;
                g_histView = g_histCount;   // one past the newest entry
            }
            if (g_histView > 0) {
                --g_histView;
                snprintf(g_in, sizeof(g_in), "%s", g_hist[g_histView % HIST_CAP]);
                g_len = g_caret = (int)strlen(g_in);
            }
            return true;
        }
        case XK_Down: {
            if (g_histView < 0) return true;
            ++g_histView;
            if (g_histView >= g_histCount) {    // back to the draft
                g_histView = -1;
                memcpy(g_in, g_draft, (size_t)g_draftLen + 1);
                g_len = g_caret = g_draftLen;
            } else {
                snprintf(g_in, sizeof(g_in), "%s", g_hist[g_histView % HIST_CAP]);
                g_len = g_caret = (int)strlen(g_in);
            }
            return true;
        }
        default: break;
    }
    if (text && text[0]) {
        for (const char* p = text; *p; ++p) {
            unsigned char c = (unsigned char)*p;
            if (c < 32 || c > 126) continue;    // the font atlas is ASCII
            if (g_len >= IN_CAP) break;
            memmove(g_in + g_caret + 1, g_in + g_caret, (size_t)(g_len - g_caret) + 1);
            g_in[g_caret++] = c;
            ++g_len;
        }
        return true;
    }
    // non-printable, non-editing keys are swallowed while typing
    return true;
}

void consoleDraw() {
    if (!g_open && g_anim <= 0.002f) return;
    // ease the open/close animation with the shared kernel, one step per
    // drawn frame (g_uiTick advances in uiDraw, which runs before this)
    {
        static unsigned lastTick = 0;
        if (lastTick != g_uiTick) {
            lastTick = g_uiTick;
            float dt = g_dt > 0.f && g_dt < 0.25f ? g_dt : 1.f / 60.f;
            float target = g_open ? 1.f : 0.f;
            float k = 1.f - expf(-dt / 0.05f);
            g_anim += (target - g_anim) * k;
        }
    }
    const float a = g_anim;
    const int em = LP_EM;
    const float scale = 1.3f;
    const int lineH = (int)(em * scale) + 5;
    constexpr int maxLines = 9;
    const int shown = g_logCount < maxLines ? g_logCount : maxLines;
    const int inH = lineH + 12;
    const int logH = shown > 0 ? shown * lineH + 6 : 0;
    const float x = 10.f;
    const float w = (float)g_winW - 20.f;
    const float yIn = 10.f + (1.f - a) * 12.f;  // slides up while opening
    const float yLog = yIn + inH;

    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    glOrtho(0, g_winW, 0, g_winH, -1, 1);
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    glDisable(GL_TEXTURE_2D);

    // backdrop: one panel behind the log + the input line
    rect(x, yIn, w, (float)(inH + logH), 0.02f, 0.03f, 0.04f, 0.78f * a);
    rect(x, yIn, 2.f, (float)(inH + logH), 0.10f, 0.72f, 0.62f, 0.90f * a);

    // the log, newest at the bottom, right above the input
    for (int i = 0; i < shown; ++i) {
        int idx = (g_logNext - 1 - i + LOG_CAP * 4) % LOG_CAP;
        const LogLine& l = g_log[idx];
        float r = 0.86f, g = 0.90f, b = 0.92f;
        if (l.kind == 1) { r = 1.f; g = 0.45f; b = 0.42f; }
        else if (l.kind == 2) { r = 0.55f; g = 0.85f; b = 0.78f; }
        setCol(r, g, b, a);
        drawText(x + 14.f, yLog + (float)(shown - 1 - i) * lineH + 3.f,
                 scale, l.s);
    }

    // the input line: prompt + text + blinking caret
    setCol(0.35f, 0.90f, 0.80f, a);
    drawText(x + 10.f, yIn + 6.f, scale, ">");
    setCol(1.f, 1.f, 1.f, a);
    drawText(x + 34.f, yIn + 6.f, scale, g_in);
    if ((g_uiTick >> 5) & 1) {                 // blink ~3x per second at 60fps
        char pre[IN_CAP + 1];
        int n = g_caret < g_len ? g_caret : g_len;
        memcpy(pre, g_in, (size_t)n);
        pre[n] = 0;
        float cx = x + 34.f + (float)textW(pre, scale);
        rect(cx, yIn + 6.f, 7.f, (float)(em * scale), 0.35f, 0.90f, 0.80f, a);
    }
}

// The in-game command console (see console.h). This file owns the engine:
// state, key handling, parsing, completion, scrolling and drawing. The
// command REGISTRY is filled by the game (main.cpp registers its handlers at
// startup); only help and clear are built in here.

#include "console.h"
#include "ui_engine.h"        // g_winW/g_winH, g_uiTick/g_dt, rect/drawText/setCol
#include "renderer.h"         // CHUNK / SET_CHUNKS (the `pos` output)

#include "platform/keycodes.h"
#include "platform/gl.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdarg>
#include <vector>

namespace {

// ------------------------------------------------------------ input state
constexpr int IN_CAP = 200;   // input line capacity
char    g_in[IN_CAP + 1];
int     g_len = 0;
int     g_caret = 0;          // insertion index (0..g_len)
bool    g_open = false;

// ------------------------------------------------------------ history
constexpr int HIST_CAP = 64;
char    g_hist[HIST_CAP][IN_CAP + 1];
int     g_histCount = 0;
int     g_histView = -1;      // -1 = the live input (not walking history)
char    g_draft[IN_CAP + 1];  // the input as it was when Up was first pressed
int     g_draftLen = 0;

// ------------------------------------------------------------ log
constexpr int LOG_CAP = 160;
constexpr int LOG_LINE = 200;
struct LogLine { char s[LOG_LINE]; unsigned char kind; };
LogLine g_log[LOG_CAP];
int     g_logCount = 0;       // lines in the ring (<= LOG_CAP)
int     g_logNext = 0;        // next write index
int     g_logScroll = 0;      // newest lines hidden (0 = stick to the bottom)

// open animation: 0 = closed, eases to 1 while open
float   g_anim = 0.f;

[[maybe_unused]] int64_t floorDivI64(int64_t v, int64_t d) {
    int64_t q = v / d;
    if ((v % d != 0) && ((v < 0) != (d < 0))) --q;
    return q;
}

unsigned char asciiLower(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? (unsigned char)(c - 'A' + 'a') : c;
}

bool asciiCaseEqual(const char* a, const char* b) {
    while (*a && *b) {
        if (asciiLower((unsigned char)*a) != asciiLower((unsigned char)*b))
            return false;
        ++a; ++b;
    }
    return *a == *b;
}

bool asciiCaseStarts(const char* s, const char* prefix, int prefixLen) {
    for (int i = 0; i < prefixLen; ++i) {
        if (!s[i]) return false;
        if (asciiLower((unsigned char)s[i]) !=
            asciiLower((unsigned char)prefix[i]))
            return false;
    }
    return true;
}

void logPush(const char* s, int kind) {
    LogLine& l = g_log[g_logNext];
    size_t n = strlen(s);
    if (n >= sizeof l.s) n = sizeof l.s - 1;
    memcpy(l.s, s, n);
    l.s[n] = 0;
    l.kind = (unsigned char)kind;
    g_logNext = (g_logNext + 1) % LOG_CAP;
    if (g_logCount < LOG_CAP) ++g_logCount;
    // A scrolled-back view follows the same lines: hide the newly arrived
    // line as well so the content under the reader does not jump.
    if (g_logScroll > 0) ++g_logScroll;
}

// ------------------------------------------------------------ registry
struct Cmd {
    char name[24];
    char alias[24];        // empty = none
    char args[48];
    char help[96];
    ConsoleCmdFn run;
    ConsoleArgFn completeArgs;
};
std::vector<Cmd> g_cmds;

int findCmd(const char* word) {
    while (*word == '/') ++word;   // tolerate a leading slash here too
    for (int i = 0; i < (int)g_cmds.size(); ++i)
        if (asciiCaseEqual(g_cmds[i].name, word) ||
            (g_cmds[i].alias[0] && asciiCaseEqual(g_cmds[i].alias, word)))
            return i;
    return -1;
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

// ------------------------------------------------------------ built-ins

void cmdHelp(int argc, char** argv) {
    if (argc >= 2) {
        int idx = findCmd(argv[1]);
        if (idx < 0) {
            char buf[LOG_LINE];
            snprintf(buf, sizeof(buf), "help: no such command: %s", argv[1]);
            logPush(buf, 1);
            return;
        }
        const Cmd& c = g_cmds[(size_t)idx];
        char buf[LOG_LINE];
        if (c.alias[0])
            snprintf(buf, sizeof(buf), "%s (%s) %s", c.name, c.alias,
                     c.args);
        else
            snprintf(buf, sizeof(buf), "%s %s", c.name, c.args);
        logPush(buf, 3);
        logPush(c.help, 0);
        return;
    }
    char buf[LOG_LINE];
    snprintf(buf, sizeof(buf), "commands (%d):", (int)g_cmds.size());
    logPush(buf, 0);
    for (int i = 0; i < (int)g_cmds.size(); ++i) {
        const Cmd& c = g_cmds[(size_t)i];
        if (c.alias[0])
            snprintf(buf, sizeof(buf), "  %s (%s) %s - %s",
                     c.name, c.alias, c.args, c.help);
        else
            snprintf(buf, sizeof(buf), "  %s %s - %s",
                     c.name, c.args, c.help);
        logPush(buf, 0);
    }
}

void cmdClear(int argc, char** argv) {
    (void)argc; (void)argv;
    g_logCount = 0;
    g_logNext = 0;
    g_logScroll = 0;
}

void cmdEcho(int argc, char** argv) {
    // reconstructed with single spaces (the tokenizer's spacing is lost)
    char buf[LOG_LINE];
    size_t used = 0;
    for (int i = 1; i < argc && used < sizeof(buf) - 2; ++i)
        used += (size_t)snprintf(buf + used, sizeof(buf) - used, "%s%s",
                                 i > 1 ? " " : "", argv[i]);
    logPush(buf, 0);
}

// ------------------------------------------------------------ execution
void execute(char* line) {
    g_logScroll = 0;               // Enter always snaps back to the newest
    logPush(line, 2);
    char* cmdline = line;
    while (*cmdline == ' ' || *cmdline == '\t') ++cmdline;
    while (*cmdline == '/') ++cmdline;   // tolerate a leading slash
    char* argv[16];
    int argc = tokenize(cmdline, argv, 16);
    if (argc == 0) return;
    int idx = findCmd(argv[0]);
    if (idx >= 0) {
        g_cmds[(size_t)idx].run(argc, argv);
        return;
    }
    char buf[LOG_LINE];
    snprintf(buf, sizeof(buf), "unknown command: %s (try help)", argv[0]);
    logPush(buf, 1);
}

// The hint line: what the input is about to run. One command word ->
// its usage (+help, truncated); a prefix -> the matching command names.
void hintForInput(char* out, size_t n) {
    out[0] = 0;
    // Find the command word, ignoring leading whitespace and the optional
    // leading slash (execute() accepts both, so the hint has to as well).
    const char* p = g_in;
    while (*p == ' ' || *p == '\t') ++p;
    while (*p == '/') ++p;
    char word[24];
    int wlen = 0;
    while (*p && *p != ' ' && *p != '\t' &&
           wlen < (int)sizeof(word) - 1)
        word[wlen++] = *p++;
    word[wlen] = 0;
    if (wlen == 0) return;
    if (*p == ' ' || *p == '\t') {
        // arguments are being typed: show the matched command's usage
        int idx = findCmd(word);
        if (idx < 0) return;
        const Cmd& c = g_cmds[(size_t)idx];
        if (c.alias[0])
            snprintf(out, n, "%s (%s) %s - %s", c.name, c.alias, c.args,
                     c.help);
        else
            snprintf(out, n, "%s %s - %s", c.name, c.args, c.help);
        return;
    }
    // still typing the command word: prefix matches
    const char* match[12];
    int nm = 0;
    for (int i = 0; i < (int)g_cmds.size() && nm < 12; ++i) {
        if (asciiCaseStarts(g_cmds[(size_t)i].name, word, wlen))
            match[nm++] = g_cmds[(size_t)i].name;
        else if (g_cmds[(size_t)i].alias[0] &&
                 asciiCaseStarts(g_cmds[(size_t)i].alias, word, wlen))
            match[nm++] = g_cmds[(size_t)i].alias;
    }
    if (nm == 0 || nm > 8) return;   // no hint for nothing or for everything
    size_t used = 0;
    for (int i = 0; i < nm && used < n - 2; ++i)
        used += (size_t)snprintf(out + used, n - used, "%s%s",
                                 i ? "  " : "", match[i]);
}
// ------------------------------------------------------------ completion
// Tab completes the token the caret sits in: the first word completes from
// the command registry, later tokens from the matched command's argument
// completer.
void tabComplete() {
    if (g_caret == 0) return;
    // the word under the caret
    int start = 0;
    for (int i = 0; i < g_caret; ++i)
        if (g_in[i] == ' ' || g_in[i] == '\t') start = i + 1;
    // The command word can be preceded by leading whitespace; anything else
    // before the token means the caret is in an argument.
    bool firstWord = true;
    for (int i = 0; i < start; ++i)
        if (g_in[i] != ' ' && g_in[i] != '\t') { firstWord = false; break; }
    char word[IN_CAP + 1];
    int wlen = g_caret - start;
    if (wlen < 0) wlen = 0;
    if (wlen > IN_CAP) wlen = IN_CAP; // the input buffer caps the caret
    memcpy(word, g_in + start, (size_t)wlen);
    word[wlen] = 0;

    const char* match[16];
    int n = 0;
    int slashLen = 0;
    if (firstWord) {
        // execute() accepts "/cmd"; completion should complete "cmd" while
        // keeping the slash the player already typed.
        while (slashLen < wlen && word[slashLen] == '/') ++slashLen;
        const char* typed = word + slashLen;
        const int typedLen = wlen - slashLen;
        for (int i = 0; i < (int)g_cmds.size() && n < 16; ++i) {
            if (asciiCaseStarts(g_cmds[(size_t)i].name, typed, typedLen))
                match[n++] = g_cmds[(size_t)i].name;
            if (g_cmds[(size_t)i].alias[0] &&
                asciiCaseStarts(g_cmds[(size_t)i].alias, typed, typedLen) &&
                n < 16)
                match[n++] = g_cmds[(size_t)i].alias;
        }
    } else {
        // arguments: the COMMAND word (the input's first token) decides who
        // completes, whatever token sits before the one being completed
        const char* p = g_in;
        while (*p == ' ' || *p == '\t') ++p;
        while (*p == '/') ++p;
        char cmd[24];
        int clen = 0;
        while (*p && *p != ' ' && *p != '\t' &&
               clen < (int)sizeof(cmd) - 1)
            cmd[clen++] = *p++;
        cmd[clen] = 0;
        int idx = findCmd(cmd);
        if (idx < 0 || !g_cmds[(size_t)idx].completeArgs) return;
        n = g_cmds[(size_t)idx].completeArgs(word, match, 16);
    }
    if (n == 0) return;
    if (n == 1) {
        int repl = (int)strlen(match[0]);
        const int prefix = firstWord ? slashLen : 0;
        if (start + prefix + repl + 1 > IN_CAP) return;
        for (int i = 0; i < prefix; ++i) g_in[start + i] = '/';
        memcpy(g_in + start + prefix, match[0], (size_t)repl);
        g_len = start + prefix + repl;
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
    const int typedLen = firstWord ? (wlen - slashLen) : wlen;
    const int insertAt = start + (firstWord ? slashLen : 0);
    if (common > typedLen) {
        if (insertAt + common > IN_CAP) common = IN_CAP - insertAt;
        for (int i = typedLen; i < common; ++i)
            g_in[insertAt + i] = match[0][i];
        g_len = g_caret = insertAt + common;
        g_in[g_len] = 0;
    }
    char buf[LOG_LINE] = "";
    size_t used = 0;
    for (int i = 0; i < n && used < sizeof(buf) - 2; ++i)
        used += (size_t)snprintf(buf + used, sizeof(buf) - used, "%s%s",
                                 i ? "  " : "", match[i]);
    logPush(buf, 0);
}
} // namespace

// One coordinate: exported for the game's own commands (main.cpp).
// One coordinate: [~][+-]digits[.digits]. `~` makes it relative to the
// player's current BLOCK (the sub-block fraction is not part of the base).
// Splits the result into an integer block (int64, exact) and a fraction in
// [0,1) so a teleport keeps arbitrary-precision coordinates all the way.
bool consoleParseCoord(const char* tok, int64_t cur, int64_t& outB, double& outF) {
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


// ---------------------------------------------------------------- public
void consoleAddCommand(const char* name, const char* alias, const char* args,
                       const char* help, ConsoleCmdFn run,
                       ConsoleArgFn completeArgs) {
    Cmd c{};
    snprintf(c.name, sizeof(c.name), "%s", name);
    snprintf(c.alias, sizeof(c.alias), "%s", alias ? alias : "");
    snprintf(c.args, sizeof(c.args), "%s", args ? args : "");
    snprintf(c.help, sizeof(c.help), "%s", help ? help : "");
    c.run = run;
    c.completeArgs = completeArgs;
    for (int i = 0; i < (int)g_cmds.size(); ++i)
        if (!strcmp(g_cmds[(size_t)i].name, c.name)) {
            g_cmds[(size_t)i] = c;     // replace an existing registration
            return;
        }
    g_cmds.push_back(c);
}

void consoleLogf(int kind, const char* fmt, ...) {
    char buf[LOG_LINE];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    logPush(buf, kind);
}

void consoleInit() {
    g_len = g_caret = 0;
    g_in[0] = 0;
    g_open = false;
    g_anim = 0.f;
    g_histCount = 0;
    g_histView = -1;
    g_logCount = 0;
    g_logNext = 0;
    g_logScroll = 0;
    g_cmds.clear();
    consoleAddCommand("help", "?", "[command]",
                      "list the commands (or one command's usage)", cmdHelp,
                      nullptr);
    consoleAddCommand("clear", nullptr, "", "clear the console log", cmdClear,
                      nullptr);
    consoleAddCommand("echo", nullptr, "<text...>", "print the text back",
                      cmdEcho, nullptr);
    logPush("V2 console - T or / opens, Enter runs, Escape closes. Try: help",
            0);
}

void consoleShutdown() { g_cmds.clear(); }

bool consoleIsOpen() { return g_open; }

void consoleSetOpen(bool open) {
    if (open == g_open) return;
    g_open = open;
    if (open) {
        g_len = g_caret = 0;
        g_in[0] = 0;
        g_histView = -1;
        g_logScroll = 0;
    }
}

void consoleLog(const char* line, int kind) { logPush(line, kind); }

void consoleDumpLogStderr() {
    for (int i = 0; i < g_logCount; ++i) {
        int idx = (g_logNext - g_logCount + i + LOG_CAP * 4) % LOG_CAP;
        fprintf(stderr, "console: %s\n", g_log[idx].s);
    }
}

void consoleWheel(int dir) {
    const int em = LP_EM;
    const float scale = 1.3f;
    const int lineH = (int)(em * scale) + 5;
    int maxShown = (int)(((float)g_winH * 0.52f) / (float)lineH);
    if (maxShown < 4) maxShown = 4;
    if (maxShown > 18) maxShown = 18;
    g_logScroll += dir;
    int maxScroll = g_logCount - maxShown;
    if (maxScroll < 0) maxScroll = 0;
    if (g_logScroll > maxScroll) g_logScroll = maxScroll;
    if (g_logScroll < 0) g_logScroll = 0;
}

bool consoleTextKey(int keysym, const char* text) {
    if (!g_open) return false;
    switch (keysym) {
        case KEY_ESCAPE:
            consoleSetOpen(false);
            return true;
        case KEY_RETURN: case KEY_KP_ENTER: {
            char line[IN_CAP + 1];
            memcpy(line, g_in, (size_t)g_len + 1);
            historyPush(line);
            g_len = g_caret = 0;
            g_in[0] = 0;
            g_histView = -1;
            if (line[0]) execute(line);
            return true;
        }
        case KEY_BACKSPACE:
            if (g_caret > 0) {
                memmove(g_in + g_caret - 1, g_in + g_caret, (size_t)(g_len - g_caret) + 1);
                --g_len; --g_caret;
            }
            return true;
        case KEY_DELETE:
            if (g_caret < g_len) {
                memmove(g_in + g_caret, g_in + g_caret + 1, (size_t)(g_len - g_caret - 1) + 1);
                --g_len;
            }
            return true;
        case KEY_LEFT:
            if (g_caret > 0) --g_caret;
            return true;
        case KEY_RIGHT:
            if (g_caret < g_len) ++g_caret;
            return true;
        case KEY_HOME:
            g_caret = 0;
            return true;
        case KEY_END:
            g_caret = g_len;
            return true;
        case KEY_TAB:
            tabComplete();
            return true;
        case KEY_PAGE_UP:
            consoleWheel(6);
            return true;
        case KEY_PAGE_DOWN:
            consoleWheel(-6);
            return true;
        case KEY_UP: {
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
        case KEY_DOWN: {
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
        g_logScroll = 0;                // typing: back to the newest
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
    int maxLines = (int)(((float)g_winH * 0.52f) / (float)lineH);
    if (maxLines < 4) maxLines = 4;
    if (maxLines > 18) maxLines = 18;
    int maxScroll = g_logCount - maxLines;
    if (maxScroll < 0) maxScroll = 0;
    if (g_logScroll > maxScroll) g_logScroll = maxScroll;
    if (g_logScroll < 0) g_logScroll = 0;
    const int hintH = lineH;
    const int inH = lineH + 12;
    // visible log lines: scrolled-back view shows a shorter window from an
    // older slice of the ring
    int avail = g_logCount - g_logScroll;
    if (avail < 0) avail = 0;
    const int shown = avail < maxLines ? avail : maxLines;
    const int logH = shown > 0 ? shown * lineH + 6 : 0;
    const float x = 10.f;
    const float w = (float)g_winW - 20.f;
    const float yIn = 10.f + (1.f - a) * 12.f;  // slides up while opening
    const float yHint = yIn + inH - 2.f;
    const float yLog = yIn + inH + hintH;

    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    glOrtho(0, g_winW, 0, g_winH, -1, 1);
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    glDisable(GL_TEXTURE_2D);

    // backdrop: one panel behind the hint + log + the input line
    rect(x, yIn, w, (float)(inH + hintH + logH), 0.02f, 0.03f, 0.04f,
         0.78f * a);
    rect(x, yIn, 2.f, (float)(inH + hintH + logH), 0.10f, 0.72f, 0.62f,
         0.90f * a);

    // the log, newest at the bottom, right above the hint line
    for (int i = 0; i < shown; ++i) {
        int idx = (g_logNext - 1 - g_logScroll - i + LOG_CAP * 4) % LOG_CAP;
        const LogLine& l = g_log[idx];
        float r = 0.86f, g = 0.90f, b = 0.92f;
        if (l.kind == 1) { r = 1.f; g = 0.45f; b = 0.42f; }
        else if (l.kind == 2) { r = 0.55f; g = 0.85f; b = 0.78f; }
        else if (l.kind == 3) { r = 0.35f; g = 0.92f; b = 0.80f; }
        setCol(r, g, b, a);
        // i = 0 is the newest line and belongs at the bottom, just above
        // the hint/input; older lines stack upward (GL y grows upward).
        drawText(x + 14.f, yLog + (float)i * lineH + 3.f,
                 scale, l.s);
    }

    // the hint line: usage of the command being typed (dim, no backdrop)
    char hint[240];
    hintForInput(hint, sizeof(hint));
    if (hint[0]) {
        setCol(0.52f, 0.58f, 0.62f, 0.85f * a);
        drawText(x + 14.f, yHint + 3.f, 1.0f, hint);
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

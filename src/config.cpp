#include "config.h"
#include <cstdio>
#include <cstring>
#include <X11/keysym.h>

Config g_cfg;

namespace {

const char* CONFIG_FILE = "config.cfg";

const char* ACTION_NAMES[ACT_COUNT] = {
    "MOVE FORWARD", "MOVE BACK", "MOVE LEFT", "MOVE RIGHT",
    "JUMP", "SPRINT", "FLY UP", "FLY DOWN",
    "TOGGLE FLY", "ITEM CATALOG", "CLEAR SLOT", "ZOOM (HOLD)",
};

// config file keys for bindings (same order as Action)
const char* BIND_KEYS[ACT_COUNT] = {
    "bind_forward", "bind_back", "bind_left", "bind_right",
    "bind_jump", "bind_sprint", "bind_flyup", "bind_flydown",
    "bind_fly", "bind_catalog", "bind_clearslot", "bind_zoom",
};

void setDefaults() {
    g_cfg.fov = 70.f;
    g_cfg.brightness = 1.0f;
    g_cfg.renderScale = 1.0f;
    g_cfg.cursorThickness = 2.0f;
    g_cfg.timeSpeed = 4.0f;
    g_cfg.bind[ACT_FORWARD]   = XK_w;
    g_cfg.bind[ACT_BACK]      = XK_s;
    g_cfg.bind[ACT_LEFT]      = XK_a;
    g_cfg.bind[ACT_RIGHT]     = XK_d;
    g_cfg.bind[ACT_JUMP]      = XK_space;
    g_cfg.bind[ACT_SPRINT]    = XK_Shift_L;
    g_cfg.bind[ACT_FLYUP]     = XK_space;
    g_cfg.bind[ACT_FLYDOWN]   = XK_c;
    g_cfg.bind[ACT_FLY]       = XK_f;
    g_cfg.bind[ACT_CATALOG]   = XK_e;
    g_cfg.bind[ACT_CLEARSLOT] = XK_x;
    g_cfg.bind[ACT_ZOOM]      = XK_v;
}

void applyPair(const char* k, double v) {
    if (!strcmp(k, "fov"))               g_cfg.fov = (float)v;
    else if (!strcmp(k, "brightness"))   g_cfg.brightness = (float)v;
    else if (!strcmp(k, "render_scale")) g_cfg.renderScale = (float)v;
    else if (!strcmp(k, "cursor_thickness")) g_cfg.cursorThickness = (float)v;
    else if (!strcmp(k, "time_speed"))   g_cfg.timeSpeed = (float)v;
    else {
        for (int i = 0; i < ACT_COUNT; ++i)
            if (!strcmp(k, BIND_KEYS[i])) { g_cfg.bind[i] = (int)v; return; }
    }
}

} // namespace

const char* actionName(int a) {
    return (a >= 0 && a < ACT_COUNT) ? ACTION_NAMES[a] : "?";
}

void config_load() {
    setDefaults();
    FILE* f = fopen(CONFIG_FILE, "r");
    if (!f) return;
    char k[64];
    double v;
    while (fscanf(f, "%63s %lf", k, &v) == 2) applyPair(k, v);
    fclose(f);
}

void config_save() {
    FILE* f = fopen(CONFIG_FILE, "w");
    if (!f) return;
    fprintf(f, "fov %.2f\n", g_cfg.fov);
    fprintf(f, "brightness %.3f\n", g_cfg.brightness);
    fprintf(f, "render_scale %.3f\n", g_cfg.renderScale);
    fprintf(f, "cursor_thickness %.2f\n", g_cfg.cursorThickness);
    fprintf(f, "time_speed %.2f\n", g_cfg.timeSpeed);
    for (int i = 0; i < ACT_COUNT; ++i)
        fprintf(f, "%s %d\n", BIND_KEYS[i], g_cfg.bind[i]);
    fclose(f);
}

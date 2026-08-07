#pragma once
// Persistent configuration (config.cfg): graphics options + key bindings.
// Saved immediately whenever an option is changed.

// bindable actions (order is stable; used in config file)
enum Action {
    ACT_FORWARD = 0,
    ACT_BACK,
    ACT_LEFT,
    ACT_RIGHT,
    ACT_JUMP,
    ACT_SPRINT,
    ACT_FLYUP,
    ACT_FLYDOWN,
    ACT_FLY,
    ACT_CATALOG,
    ACT_CLEARSLOT,
    ACT_ZOOM,
    ACT_COUNT
};

struct Config {
    float fov;              // degrees
    float brightness;       // exposure multiplier
    float renderScale;      // internal render resolution scale
    float cursorThickness;  // voxel outline line width (px)
    float timeSpeed;        // day/night cycle speed multiplier
    int   bind[ACT_COUNT];  // X11 keysyms
};

extern Config g_cfg;

void config_load();    // load config.cfg (defaults when missing)
void config_save();    // rewrite config.cfg with current values
const char* actionName(int a);

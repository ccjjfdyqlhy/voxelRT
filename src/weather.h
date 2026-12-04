#pragma once
// Biome-driven weather: a slow state machine picks the next weather from the
// local climate's weight table, then eases the render parameters (cloud
// density / tower development / fog / overcast / wind) towards it. Every
// value the renderer consumes is blended, so a storm rolling in darkens the
// sky and stacks cumulonimbus towers over ~10 seconds instead of popping.

#include "core_types.h"

enum WeatherId {
    W_CLEAR = 0,   // scattered fair-weather cumulus
    W_CLOUDY,      // building cumulus, blue still dominant
    W_OVERCAST,    // flat grey layer, sun diffused away
    W_RAIN,        // dark deck, rain showers
    W_STORM,       // cumulonimbus towers, downpour, gale
    W_SNOW,        // cold overcast with snowfall
    W_FOG,         // still air, visibility collapses
    W_COUNT
};

struct WeatherSystem {
    int   cur = W_CLEAR, next = W_CLEAR;
    float blend = 1.f;        // 1 = settled at cur; blends towards next
    float hold = 90.f;        // seconds until the next re-roll

    // blended output (what the renderer / particles consume)
    float cloudMul = 1.f;     // cloud density multiplier
    float cloudTowers = 0.f;  // cumulonimbus vertical development 0..1
    float fog = 0.004f;       // aerial fog density (1/m at sea level)
    float overcast = 0.f;     // sky desaturation + sun dimming 0..1
    float windMul = 1.f;      // wind speed multiplier
    int   precip = 0;         // 0 none, 1 rain, 2 snow
    float precipRate = 0.f;   // drops per second

    void update(int biome, float dt);
    const char* name() const;
    const char* name(int id) const;
};

const char* weatherName(int id);

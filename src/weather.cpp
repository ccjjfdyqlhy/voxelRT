#include "weather.h"
#include "terrain.h"
#include <cmath>
#include <cstdlib>

namespace {

// per-weather render parameters: cloud density multiplier, tower
// development, fog, overcast, wind multiplier
struct WeatherParams {
    float cloudMul, towers, fog, overcast, wind;
    int   precip;       // 0 none, 1 rain, 2 snow
    float precipRate;   // drops per second
};
const WeatherParams WP[W_COUNT] = {
    // cloudMul towers  fog    overc  wind  precip  rate
    { 1.00f,   0.00f, 0.0004f, 0.00f, 1.0f, 0, 0.f   },  // CLEAR
    { 1.30f,   0.15f, 0.0006f, 0.12f, 1.3f, 0, 0.f   },  // CLOUDY
    { 2.20f,   0.05f, 0.0010f, 0.50f, 1.6f, 0, 0.f   },  // OVERCAST
    { 2.80f,   0.40f, 0.0022f, 0.68f, 2.2f, 1, 90.f  },  // RAIN
    { 3.40f,   1.00f, 0.0035f, 0.85f, 4.5f, 1, 170.f },  // STORM
    { 2.00f,   0.08f, 0.0030f, 0.55f, 1.2f, 2, 60.f  },  // SNOW
    { 1.20f,   0.00f, 0.010f, 0.45f, 0.4f, 0, 0.f   },  // FOG
};

// per-biome re-roll weights (rows sum to 1; order = WeatherId)
struct BiomeWeather { float w[W_COUNT]; };
const BiomeWeather& biomeWeights(int biome) {
    static const BiomeWeather desert      = {{0.60f,0.20f,0.10f,0.f,0.f,0.f,0.10f}};
    static const BiomeWeather savanna     = {{0.45f,0.25f,0.15f,0.10f,0.05f,0.f,0.f}};
    static const BiomeWeather temperate   = {{0.40f,0.25f,0.10f,0.15f,0.05f,0.f,0.05f}};
    static const BiomeWeather rainforest  = {{0.12f,0.22f,0.18f,0.30f,0.15f,0.f,0.03f}};
    static const BiomeWeather tropSeason  = {{0.30f,0.25f,0.15f,0.20f,0.08f,0.f,0.02f}};
    static const BiomeWeather polar       = {{0.25f,0.20f,0.15f,0.f,0.f,0.30f,0.10f}};
    static const BiomeWeather taiga       = {{0.28f,0.22f,0.15f,0.15f,0.f,0.18f,0.02f}};
    static const BiomeWeather mountain    = {{0.35f,0.28f,0.12f,0.05f,0.02f,0.10f,0.08f}};
    static const BiomeWeather fallback    = {{0.40f,0.25f,0.12f,0.10f,0.05f,0.03f,0.05f}};
    switch (biome) {
        case BIOME_DESERT:            return desert;
        case BIOME_SAVANNA:           return savanna;
        case BIOME_TROPICAL_SEASONAL_FOREST: return tropSeason;
        case BIOME_TROPICAL_RAINFOREST:
        case BIOME_TEMPERATE_RAINFOREST:     return rainforest;
        case BIOME_ICE_SHEET: case BIOME_TUNDRA: case BIOME_PEAK:
                                      return polar;
        case BIOME_TAIGA:             return taiga;
        case BIOME_MOUNTAIN:          return mountain;
        default:                      return temperate; // grass/forest/beach
    }
}

float rnd01() { return (float)rand() / (float)RAND_MAX; }

} // namespace

const char* weatherName(int id) {
    switch (id) {
        case W_CLEAR:   return "CLEAR";
        case W_CLOUDY:  return "CLOUDY";
        case W_OVERCAST:return "OVERCAST";
        case W_RAIN:    return "RAIN";
        case W_STORM:   return "STORM";
        case W_SNOW:    return "SNOW";
        case W_FOG:     return "FOG";
        default:        return "?";
    }
}
const char* WeatherSystem::name() const { return weatherName(cur); }
const char* WeatherSystem::name(int id) const { return weatherName(id); }

void WeatherSystem::update(int biome, float dt) {
    // ---- state machine: hold, re-roll by biome weights, ease across
    if (blend < 1.f) {
        blend = fminf(1.f, blend + dt / 10.f); // ~10 s transition
        if (blend >= 1.f) { cur = next; hold = 50.f + rnd01() * 90.f; }
    } else {
        hold -= dt;
        if (hold <= 0.f) {
            const BiomeWeather& bw = biomeWeights(biome);
            float r = rnd01(), acc = 0.f;
            int pick = W_CLEAR;
            for (int i = 0; i < W_COUNT; ++i) {
                acc += bw.w[i];
                if (r <= acc) { pick = i; break; }
            }
            if (pick != cur) { next = pick; blend = 0.f; }
            else hold = 40.f + rnd01() * 60.f;
        }
    }
    // ---- blend the render parameters between the two states
    const WeatherParams& a = WP[cur];
    const WeatherParams& b = WP[next];
    float t = blend < 1.f ? blend * blend * (3.f - 2.f * blend) : 1.f;
    cloudMul    = a.cloudMul    + (b.cloudMul    - a.cloudMul)    * t;
    cloudTowers = a.towers      + (b.towers      - a.towers)      * t;
    fog         = a.fog         + (b.fog         - a.fog)         * t;
    overcast    = a.overcast    + (b.overcast    - a.overcast)    * t;
    windMul     = a.wind        + (b.wind        - a.wind)        * t;
    precip      = t > 0.5f ? b.precip : a.precip;
    precipRate  = a.precipRate  + (b.precipRate  - a.precipRate)  * t;
}

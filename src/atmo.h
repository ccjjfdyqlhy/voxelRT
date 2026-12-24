#pragma once
// Eclipse atmosphere parameters. Shared by the host (config -> CamParams)
// and the device (sky, clouds, stars, aurora).
//
// Nothing here depends on CUDA types, so CPU-only code can include it
// without pulling the renderer.

// ---- Eclipse atmosphere parameters (ported from tempate_shader/)
//      + Revelation Shaders (temp/shaders) atmosphere/cloud/fog parameters.
enum AtmoModel {
    ATMO_CLASSIC = 0, // original VoxelRT analytic sky + clouds
    ATMO_ECLIPSE,     // Eclipse physical atmosphere (Rayleigh + Mie + Ozone)
    ATMO_REVELATION,  // Revelation physical atmosphere, clouds, fog & light
    ATMO_COUNT
};
enum StarMode {
    STAR_OFF = 0,
    STAR_CLASSIC,     // Eclipse OLD_STARS (stable grid)
    STAR_BLACKBODY,   // Eclipse starbox with blackbody star temperatures
    STAR_COUNT
};
enum AuroraMode {
    AURORA_OFF = 0,
    AURORA_BIOME,     // cold biomes (polar / tundra / taiga / mountain)
    AURORA_ALWAYS,    // any biome at night
    AURORA_COUNT
};
enum CloudPhaseMode {
    CP_HG = 0,        // Henyey-Greenstein
    CP_CS,            // Cornette-Shanks
    CP_HGDRAINE,      // HG-Draine (Eclipse default)
    CP_COUNT
};
enum CumulonimbusMode {
    CB_OFF = 0,
    CB_WEATHER,       // storm / thunder weather
    CB_ALWAYS,        // always present
    CB_COUNT
};
enum RainbowMode {
    RB_OFF = 0,
    RB_RAIN,          // appears after rain clears
    RB_ALWAYS,        // always visible when sun is above horizon
    RB_COUNT
};

struct AtmoParams {
    // ---- physical sky scattering (lib/ROBOBO_sky.glsl)
    int   model         = ATMO_REVELATION;
    float skyBrightness = 1.0f;
    float rayleighR     = 5.8f;
    float rayleighG     = 1.35f;
    float rayleighB     = 3.31f;
    float mieR          = 3.0f;
    float mieG          = 3.0f;
    float mieB          = 3.0f;
    float mieAnisotropy = 0.80f;
    int   skyGround     = 1;
    int   skySteps      = 10;

    // ---- sun & moon (lib/sky_gradient.glsl, lib/settings.glsl)
    float sunTemp       = 6300.f;
    float sunSize       = 1.0f;
    float moonTemp      = 8000.f;
    float moonSize      = 1.0f;
    int   customMoon    = 1;
    float moonTilt      = 14.0f;
    float moonLatitude  = 40.0f;
    float moonOffset    = 0.042f;
    int   realMoon      = 1;

    // ---- stars (lib/stars.glsl)
    int   starMode        = STAR_BLACKBODY;
    float starsAmount     = 1.0f;
    float starsBrightness = 1.0f;

    // ---- aurora (lib/aurora.glsl)
    int   auroraMode       = AURORA_BIOME;
    float auroraBrightness = 1.0f;
    float auroraR          = 2.25f;
    float auroraG          = -0.5f;
    float auroraB          = 1.2f;
    int   auroraMoonFade   = 1;
    int   auroraSamples    = 14;

    // ---- multi-layer clouds (lib/volumetricClouds.glsl)
    int   cloudPhase          = CP_HGDRAINE;
    float cloudShadowAmount   = 1.0f;
    int   cloudL0Enabled      = 1;
    float cloudL0Coverage     = 0.55f;
    float cloudL0Height       = 140.0f;
    float cloudL0Tallness     = 50.0f;
    float cloudL0Scale        = 1.0f;
    int   cloudL1Enabled      = 1;
    float cloudL1Coverage     = 0.30f;
    float cloudL1Height       = 230.0f;
    float cloudL1Tallness     = 65.0f;
    int   cloudL2Enabled      = 1;
    float cloudL2Coverage     = 0.25f;
    float cloudL2Height       = 380.0f;
    int   cloudL3Enabled      = 1;
    float cloudL3Coverage     = 0.40f;
    float cloudL3Height       = 560.0f;
    int   cumulonimbusMode    = CB_WEATHER;
    int   lightningEnabled    = 1;
    float lightningBrightness = 1.0f;

    // ---- volumetric fog & atmospheric haze (lib/overworld_fog.glsl)
    int   vlFogEnabled   = 1;
    float hazeAmount     = 1.0f;
    int   todFogEnabled  = 1;
    float todFogMult     = 1.0f;
    float fogStartHeight = 16.0f;
    float fogMorning     = 0.05f;
    float fogNoon        = 0.01f;
    float fogEvening     = 0.05f;
    float fogNight       = 0.20f;
    float fogRainAmount  = 0.15f;
    float fogMieR        = 3.0f;
    float fogMieG        = 3.0f;
    float fogMieB        = 3.0f;

    // ---- rainbow (dimensions/composite4.fsh)
    int   rainbowMode       = RB_RAIN;
    float rainbowBrightness = 1.0f;
    float rainbowDistance   = 220.0f;

    // ---- Revelation atmosphere / cloud / fog parameters (temp/shaders)
    float revTurbidity   = 1.0f;    // ATMOSPHERE_TURBIDITY (Preetham aerosol)
    float revThickness   = 100000.f;// ATMOSPHERE_THICKNESS (m)
    float revFogMie      = 0.35f;   // VF_MIE_DENSITY (calibrated for V2RT exposure)
    float revFogRayleigh = 0.40f;   // VF_RAYLEIGH_DENSITY
    float revFogRainMult = 2.0f;    // VF_MIE_DENSITY_RAIN_MULT
    int   revFogSteps    = 8;       // VF_MAX_SAMPLES (adaptive cap)

    // ---- per-frame climate/weather state (driven by host WeatherSystem)
    float rainStrength    = 0.0f;
    float thunderStrength = 0.0f;
    float sandStorm       = 0.0f;
    float snowStorm       = 0.0f;
    float biomeAurora     = 0.0f;
    float rainbowAmount   = 0.0f;
};

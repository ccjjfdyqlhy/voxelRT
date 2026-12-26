#pragma once
// Single source of truth for the scalar config keys.
//
// Every key lives in exactly one row here. The row drives the defaults, the
// parser, the writer, the post-load clamp and the round-trip test, so adding
// a setting means adding one row instead of editing four functions.
//
// Column layout:
//   CONFIG_FLOATS(X): X(field, key, default, lo, hi, fmt)
//   CONFIG_INTS(X):   X(field, key, default, lo, hi, fmt)
//   CONFIG_UINTS(X):  X(field, key, default, fmt)
//
// `field` is the Config member, `key` the config.cfg token, `fmt` the printf
// format used both to write the file and to round-trip in the test. A row
// with lo == CFG_NO_F (floats) or lo == CFG_NO_I (ints) is not clamped; this
// mirrors the limits config_load already enforced, it does not add new ones.

#define CFG_NO_F (-3.402823466e+38f)
#define CFG_NO_I (-2147483647 - 1)

// ---- Graphics: display and appearance
#define CONFIG_FLOATS(X)                                                       \
    X(fov,                  "fov",                   70.f,   CFG_NO_F, CFG_NO_F, "%.2f") \
    X(lensZoom,             "lens_zoom",              1.f,   0.25f,    16.f,    "%.2f") \
    X(dofAperture,          "dof_aperture",           0.15f, 0.005f,   1.f,     "%.3f") \
    X(dofFocus,             "dof_focus",              0.f,   0.f,      500.f,   "%.2f") \
    X(motionBlurShutter,    "motion_blur_shutter",    0.5f,  0.f,      1.f,     "%.3f") \
    X(brightness,           "brightness",             1.f,   CFG_NO_F, CFG_NO_F, "%.3f") \
    X(contrast,             "contrast",               1.f,   CFG_NO_F, CFG_NO_F, "%.3f") \
    X(renderScale,          "render_scale",           1.f,   0.35f,    1.5f,    "%.3f") \
    X(resMultiplier,        "resolution_multiplier",  1.f,   0.5f,     1.0f,    "%.3f") \
    X(renderDistChunks,     "render_distance",       32.f,   8.f,      128.f,   "%.1f") \
    X(windowChunksX,        "window_chunks_x",        0.f,   0.f,      512.f,   "%.0f") \
    X(windowChunksY,        "window_chunks_y",        0.f,   0.f,      512.f,   "%.0f") \
    X(windowChunksZ,        "window_chunks_z",        0.f,   0.f,      512.f,   "%.0f") \
    X(weatherLock,          "weather_lock",          -1.f,   -1.f,      6.f,    "%.0f") \
    X(lodStartChunks,       "lod_start_chunks",      12.f,   2.f,      128.f,   "%.0f") \
    X(farDistChunks,        "far_lod_radius",        96.f,   0.f,      1024.f,  "%.0f") \
    X(subdivPoolSlots,      "subdiv_pool_slots",  262144.f,  CFG_NO_F, CFG_NO_F, "%.0f") \
    X(timeSpeed,            "time_speed",             4.f,   CFG_NO_F, CFG_NO_F, "%.2f") \
    /* Overlay: screen-space crosshair and world-space outlines */             \
    X(crosshairSize,        "crosshair_size",        14.f,   CFG_NO_F, CFG_NO_F, "%.0f") \
    X(crosshairBrightness,  "crosshair_brightness",   1.f,   CFG_NO_F, CFG_NO_F, "%.2f") \
    X(crosshairOpacity,     "crosshair_opacity",      1.f,   CFG_NO_F, CFG_NO_F, "%.2f") \
    X(outlineThickness,     "outline_thickness",      2.f,   CFG_NO_F, CFG_NO_F, "%.2f") \
    X(outlineBrightness,    "outline_brightness",     1.f,   CFG_NO_F, CFG_NO_F, "%.2f") \
    X(outlineOpacity,       "outline_opacity",        1.f,   CFG_NO_F, CFG_NO_F, "%.2f") \
    X(previewThickness,     "preview_thickness",      2.f,   CFG_NO_F, CFG_NO_F, "%.2f") \
    X(previewBrightness,    "preview_brightness",     1.f,   CFG_NO_F, CFG_NO_F, "%.2f") \
    X(previewOpacity,       "preview_opacity",      0.25f,   CFG_NO_F, CFG_NO_F, "%.2f") \
    X(slideshowSeconds,     "slideshow_seconds",    8.f,     1.f,      60.f,    "%.1f") \
    /* Renderer: path-tracing pipeline */                                      \
    X(traceDist,            "trace_distance",       256.f,   CFG_NO_F, CFG_NO_F, "%.1f") \
    X(cloudDensity,         "cloud_density",          1.f,   CFG_NO_F, CFG_NO_F, "%.2f") \
    X(windSpeed,            "wind_speed",             1.f,   CFG_NO_F, CFG_NO_F, "%.2f") \
    X(denoiseStrength,      "denoise_strength",       1.f,   CFG_NO_F, CFG_NO_F, "%.2f") \
    /* The filter weakens as the accumulator converges, so the picture hands \
       back to the raw accumulation instead of stopping at the filter bias. */ \
    X(denoiseFalloff,       "denoise_falloff",       16.f,   CFG_NO_F, CFG_NO_F, "%.0f") \
    X(denoiseMinStrength,   "denoise_min_strength",   0.f,   CFG_NO_F, CFG_NO_F, "%.2f") \
    X(denoiseVarianceGain,  "denoise_variance_gain",  1.f,   CFG_NO_F, CFG_NO_F, "%.2f") \
    X(denoiseVarianceMax,   "denoise_variance_max",   2.f,   CFG_NO_F, CFG_NO_F, "%.2f") \
    X(maxAccumFrames,       "max_accum_frames",     230.f,   CFG_NO_F, CFG_NO_F, "%.0f") \
    /* Atmosphere: the Eclipse physical sky and its cloud layers */           \
    X(atmoSkyBrightness,    "atmo_sky_brightness",    1.f,   0.2f,     4.0f,    "%.2f") \
    X(atmoRayleighR,        "atmo_rayleigh_r",        5.8f,  0.f,      12.f,    "%.2f") \
    X(atmoRayleighG,        "atmo_rayleigh_g",        1.35f, 0.f,      12.f,    "%.2f") \
    X(atmoRayleighB,        "atmo_rayleigh_b",        3.31f, 0.f,      12.f,    "%.2f") \
    X(atmoMieR,             "atmo_mie_r",             3.f,   0.f,      12.f,    "%.2f") \
    X(atmoMieG,             "atmo_mie_g",             3.f,   0.f,      12.f,    "%.2f") \
    X(atmoMieB,             "atmo_mie_b",             3.f,   0.f,      12.f,    "%.2f") \
    X(atmoMieGPhase,        "atmo_mie_g_phase",       0.8f,  0.f,      0.98f,   "%.2f") \
    X(atmoSunTemp,          "atmo_sun_temp",       6300.f,   1500.f,   12000.f, "%.0f") \
    X(atmoSunSize,          "atmo_sun_size",          1.f,   0.2f,     5.f,     "%.2f") \
    X(atmoMoonTemp,         "atmo_moon_temp",      8000.f,   2000.f,   15000.f, "%.0f") \
    X(atmoMoonSize,         "atmo_moon_size",         1.f,   0.2f,     5.f,     "%.2f") \
    X(atmoMoonTilt,         "atmo_moon_tilt",        14.f,   -45.f,    45.f,    "%.1f") \
    X(atmoMoonLat,          "atmo_moon_lat",         40.f,   -89.f,    89.f,    "%.1f") \
    X(atmoMoonOffset,       "atmo_moon_offset",     0.042f,  0.f,     1.f,     "%.3f") \
    X(atmoStarsAmount,      "atmo_stars_amount",      1.f,   0.2f,     3.f,     "%.2f") \
    X(atmoStarsBrightness,  "atmo_stars_brightness",  1.f,   0.f,      5.f,     "%.2f") \
    X(atmoAuroraBrightness, "atmo_aurora_brightness", 1.f,   0.f,      5.f,     "%.2f") \
    X(atmoAuroraR,          "atmo_aurora_r",         2.25f,  -3.f,     5.f,     "%.2f") \
    X(atmoAuroraG,          "atmo_aurora_g",         -0.5f,  -3.f,     5.f,     "%.2f") \
    X(atmoAuroraB,          "atmo_aurora_b",          1.2f,  -3.f,     5.f,     "%.2f") \
    X(atmoCloudShadows,     "atmo_cloud_shadows",     1.f,   0.f,      1.f,     "%.2f") \
    X(atmoCloudL0Cov,        "atmo_cloud_l0_cov",      0.55f,   0.f,      2.f,     "%.2f") \
    X(atmoCloudL0Height,     "atmo_cloud_l0_height", 140.f,   80.f,     500.f,   "%.0f") \
    X(atmoCloudL0Tall,       "atmo_cloud_l0_tall",    50.f,   10.f,     200.f,   "%.0f") \
    X(atmoCloudL0Scale,     "atmo_cloud_l0_scale",    1.f,   0.2f,     3.f,     "%.2f") \
    X(atmoCloudL1Cov,        "atmo_cloud_l1_cov",     0.30f,  0.f,      2.f,     "%.2f") \
    X(atmoCloudL1Height,     "atmo_cloud_l1_height", 230.f,   120.f,    800.f,   "%.0f") \
    X(atmoCloudL1Tall,       "atmo_cloud_l1_tall",    65.f,   20.f,     300.f,   "%.0f") \
    X(atmoCloudL2Cov,        "atmo_cloud_l2_cov",     0.25f,   0.f,      2.f,     "%.2f") \
    X(atmoCloudL2Height,    "atmo_cloud_l2_height", 380.f,   200.f,    1200.f,  "%.0f") \
    X(atmoCloudL3Cov,        "atmo_cloud_l3_cov",     0.40f,  0.f,      1.f,     "%.2f") \
    X(atmoCloudL3Height,    "atmo_cloud_l3_height", 560.f,   300.f,    2000.f,  "%.0f") \
    X(atmoLightningBright,  "atmo_lightning_bright",  1.f,   0.f,      3.f,     "%.2f") \
    X(atmoHaze,             "atmo_haze",              1.f,   0.f,      5.f,     "%.2f") \
    X(atmoTodFogMult,       "atmo_tod_fog_mult",      1.f,   0.f,      5.f,     "%.2f") \
    X(atmoFogHeight,        "atmo_fog_height",       16.f,   -64.f,    200.f,   "%.0f") \
    X(atmoFogMorning,       "atmo_fog_morning",      0.05f,  0.f,      1.f,     "%.2f") \
    X(atmoFogNoon,          "atmo_fog_noon",         0.01f,  0.f,      1.f,     "%.2f") \
    X(atmoFogEvening,       "atmo_fog_evening",      0.05f,  0.f,      1.f,     "%.2f") \
    X(atmoFogNight,         "atmo_fog_night",        0.2f,   0.f,      1.f,     "%.2f") \
    X(atmoFogRain,          "atmo_fog_rain",         0.15f,  0.f,      1.f,     "%.2f") \
    X(atmoFogMieR,          "atmo_fog_mie_r",         3.f,   0.f,      12.f,    "%.2f") \
    X(atmoFogMieG,          "atmo_fog_mie_g",         3.f,   0.f,      12.f,    "%.2f") \
    X(atmoFogMieB,          "atmo_fog_mie_b",         3.f,   0.f,      12.f,    "%.2f") \
    X(atmoRainbowBright,    "atmo_rainbow_bright",    1.f,   0.f,      3.f,     "%.2f") \
    X(atmoRainbowDist,      "atmo_rainbow_dist",    220.f,   50.f,     1000.f,  "%.0f") \
    /* Revelation Shaders atmosphere / clouds / volumetric fog */              \
    X(atmoRevTurbidity,     "atmo_rev_turbidity",      1.f,   0.f,      5.f,     "%.2f") \
    X(atmoRevThickness,     "atmo_rev_thickness", 100000.f, 10000.f, 200000.f,   "%.0f") \
    X(atmoRevFogMie,         "atmo_rev_fog_mie",        0.35f,   0.f,      10.f,    "%.2f") \
    X(atmoRevFogRayleigh,    "atmo_rev_fog_rayleigh",   0.40f,   0.f,      10.f,    "%.2f") \
    X(atmoRevFogRainMult,   "atmo_rev_fog_rain_mult",  2.f,   0.f,      10.f,    "%.2f") \
    /* Infra */                                                               \
    X(gpuSplit,             "gpu_split",             0.5f,   CFG_NO_F, CFG_NO_F, "%.2f")

// ---- Integer keys. All of these are 0/1 toggles or small enum indices.
#define CONFIG_INTS(X)                                                         \
    X(dofEnabled,           "dof_enabled",            0,    0,        1,       "%d") \
    X(motionBlurEnabled,    "motion_blur_enabled",    0,    0,        1,       "%d") \
    X(lodEnabled,           "lod_enabled",            1,    0,        1,       "%d") \
    X(historyReprojection,  "history_reprojection",   1,    CFG_NO_I, CFG_NO_I, "%d") \
    X(cloudCache,           "cloud_cache",            0,    CFG_NO_I, CFG_NO_I, "%d") \
    X(lightCache,           "light_cache",            1,    CFG_NO_I, CFG_NO_I, "%d") \
    X(maxFps,               "max_fps",                0,    0,        300,     "%d") \
    X(vsync,                "vsync",                  0,    0,        1,       "%d") \
    X(renderBackend,        "render_backend",         0,    0,        1,       "%d") \
    X(adaptiveRes,          "adaptive_res",           1,    0,        1,       "%d") \
    X(crosshairEnabled,     "crosshair_enabled",      1,    CFG_NO_I, CFG_NO_I, "%d") \
    X(outlineEnabled,       "outline_enabled",        1,    CFG_NO_I, CFG_NO_I, "%d") \
    X(previewEnabled,       "preview_enabled",        1,    CFG_NO_I, CFG_NO_I, "%d") \
    X(menuMode,             "menu_mode",              0,    CFG_NO_I, CFG_NO_I, "%d") \
    X(slideshowRandom,      "slideshow_random",       0,    CFG_NO_I, CFG_NO_I, "%d") \
    X(renderPreset,         "render_preset",          2,    CFG_NO_I, CFG_NO_I, "%d") \
    X(lowSpec,              "low_spec",               0,    CFG_NO_I, CFG_NO_I, "%d") \
    X(renderSamples,        "render_samples",         4,    CFG_NO_I, CFG_NO_I, "%d") \
    X(renderBounces,        "render_bounces",         6,    CFG_NO_I, CFG_NO_I, "%d") \
    X(shadowsEnabled,       "shadows_enabled",        1,    CFG_NO_I, CFG_NO_I, "%d") \
    X(giEnabled,            "gi_enabled",             1,    CFG_NO_I, CFG_NO_I, "%d") \
    X(aoEnabled,            "ao_enabled",             0,    CFG_NO_I, CFG_NO_I, "%d") \
    X(cloudQuality,         "cloud_quality",          2,    CFG_NO_I, CFG_NO_I, "%d") \
    X(tonemapCurve,         "tonemap_curve",          0,    CFG_NO_I, CFG_NO_I, "%d") \
    X(denoiseRadius,        "denoise_radius",         4,    CFG_NO_I, CFG_NO_I, "%d") \
    X(renderTemporal,       "render_temporal",        1,    CFG_NO_I, CFG_NO_I, "%d") \
    X(renderDenoise,        "render_denoise",         1,    CFG_NO_I, CFG_NO_I, "%d") \
    X(renderBurst,          "render_burst",         256,    CFG_NO_I, CFG_NO_I, "%d") \
    X(renderFreeze,         "render_freeze",          1,    CFG_NO_I, CFG_NO_I, "%d") \
    X(cleanMode,            "clean_mode",           1,    CFG_NO_I, CFG_NO_I, "%d") \
    X(atmoModel,            "atmo_model",             2,    0,        2,       "%d") \
    X(atmoSkyGround,        "atmo_sky_ground",        1,    0,        1,       "%d") \
    X(atmoSkySteps,         "atmo_sky_steps",        10,    4,        24,      "%d") \
    X(atmoCustomMoon,       "atmo_custom_moon",       1,    0,        1,       "%d") \
    X(atmoRealMoon,         "atmo_real_moon",         1,    0,        1,       "%d") \
    X(atmoStarMode,         "atmo_star_mode",         2,    0,        2,       "%d") \
    X(atmoAuroraMode,       "atmo_aurora",            1,    0,        2,       "%d") \
    X(atmoAuroraMoonFade,   "atmo_aurora_moon_fade",  1,    0,        1,       "%d") \
    X(atmoAuroraSamples,    "atmo_aurora_samples",   14,    6,        24,      "%d") \
    X(atmoCloudPhase,       "atmo_cloud_phase",       2,    0,        2,       "%d") \
    X(atmoCloudL0,          "atmo_cloud_l0",          1,    0,        1,       "%d") \
    X(atmoCloudL1,          "atmo_cloud_l1",          1,    0,        1,       "%d") \
    X(atmoCloudL2,          "atmo_cloud_l2",          1,    0,        1,       "%d") \
    X(atmoCloudL3,          "atmo_cloud_l3",          1,    0,        1,       "%d") \
    X(atmoCumulonimbus,     "atmo_cumulonimbus",      1,    0,        2,       "%d") \
    X(atmoLightning,        "atmo_cloud_lightning",   1,    0,        1,       "%d") \
    X(atmoVlFog,            "atmo_vl_fog",            1,    0,        1,       "%d") \
    X(atmoTodFog,           "atmo_tod_fog",           1,    0,        1,       "%d") \
    X(atmoRainbowMode,      "atmo_rainbow",           1,    0,        2,       "%d") \
    X(atmoRevFogSteps,      "atmo_rev_fog_steps",     8,    2,        32,      "%d") \
    X(gpuMode,              "gpu_mode",               0,    CFG_NO_I, CFG_NO_I, "%d")

// ---- Unsigned keys
#define CONFIG_UINTS(X)                                                        \
    X(rngSeed,              "rng_seed",               0,    "%u")

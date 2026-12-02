// Round-trip test for the config table.
//
// Sets every key to a value that survives the printf format, writes the file,
// loads it back and compares each field. This is what catches the classic
// "added a setting but forgot to save it" bug: with config_fields.h as the
// single source, a missing row cannot hide, and a bad format shows up here.

#include "config.h"
#include "config_fields.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
int g_checks = 0;

void fail(const char* key, double want, double got) {
    if (g_failures < 20)
        fprintf(stderr, "config round-trip: %s want %.6f got %.6f\n",
                key, want, got);
    ++g_failures;
}

float roundToFmt(float v, const char* fmt) {
    // Use the writer's own format, so the expected value is exactly what the
    // file can represent.
    char buf[64];
    snprintf(buf, sizeof buf, fmt, v);
    return strtof(buf, nullptr);
}

float testFloat(float lo, float hi, const char* fmt) {
    float v = (lo == CFG_NO_F) ? 3.25f : 0.5f * (lo + hi);
    return roundToFmt(v, fmt);
}

int testInt(int lo, int hi) {
    return (lo == CFG_NO_I) ? 7 : (lo + hi) / 2;
}

} // namespace

int main() {
    const char* path = "config_roundtrip.cfg";
    config_set_path(path);

    // Missing file: defaults, no crash.
    config_load();

    // Every scalar key gets a value inside its range, rounded to the format
    // the writer uses.
#define SET_F(field, key, def, lo, hi, fmt) \
    g_cfg.field = testFloat((lo), (hi), fmt);
    CONFIG_FLOATS(SET_F)
#undef SET_F
#define SET_I(field, key, def, lo, hi, fmt) \
    g_cfg.field = testInt((lo), (hi));
    CONFIG_INTS(SET_I)
#undef SET_I
#define SET_U(field, key, def, fmt) g_cfg.field = 12345u;
    CONFIG_UINTS(SET_U)
#undef SET_U
    // Fixups that are not a plain value: the pool snaps to a ladder and the
    // preset must stay in range so config_load applies it.
    g_cfg.subdivPoolSlots = 131072.f;
    g_cfg.renderPreset = RP_XHIGH;
    for (int i = 0; i < ACT_COUNT; ++i)
        g_cfg.bind[i] = 1000 + i;

    const Config want = g_cfg;
    config_save();

    // Count the written keys: one per table row plus the bindings.
    int expectedKeys = 0;
#define COUNT_F(field, key, def, lo, hi, fmt) ++expectedKeys;
#define COUNT_I(field, key, def, lo, hi, fmt) ++expectedKeys;
#define COUNT_U(field, key, def, fmt) ++expectedKeys;
    CONFIG_FLOATS(COUNT_F)
    CONFIG_INTS(COUNT_I)
    CONFIG_UINTS(COUNT_U)
#undef COUNT_F
#undef COUNT_I
#undef COUNT_U
    expectedKeys += ACT_COUNT;

    int lines = 0;
    if (FILE* f = fopen(path, "r")) {
        char line[256];
        while (fgets(line, sizeof line, f)) ++lines;
        fclose(f);
    } else {
        fprintf(stderr, "config round-trip: cannot read back %s\n", path);
        return 1;
    }
    if (lines != expectedKeys) {
        fprintf(stderr, "config round-trip: wrote %d keys, expected %d\n",
                lines, expectedKeys);
        ++g_failures;
    }
    ++g_checks;

    // Reset to defaults first, then read the file back.
    config_load();

    ++g_checks;
#define CHECK_F(field, key, def, lo, hi, fmt) \
    ++g_checks; \
    if (fabsf(g_cfg.field - want.field) > 1e-4f) \
        fail(key, want.field, g_cfg.field);
    CONFIG_FLOATS(CHECK_F)
#undef CHECK_F
#define CHECK_I(field, key, def, lo, hi, fmt) \
    ++g_checks; \
    if (g_cfg.field != want.field) fail(key, want.field, g_cfg.field);
    CONFIG_INTS(CHECK_I)
#undef CHECK_I
#define CHECK_U(field, key, def, fmt) \
    ++g_checks; \
    if (g_cfg.field != want.field) fail(key, want.field, g_cfg.field);
    CONFIG_UINTS(CHECK_U)
#undef CHECK_U

    for (int i = 0; i < ACT_COUNT; ++i) {
        ++g_checks;
        if (g_cfg.bind[i] != want.bind[i])
            fail("bind[]", want.bind[i], g_cfg.bind[i]);
    }

    std::remove(path);

    if (g_failures) {
        fprintf(stderr, "config round-trip: %d of %d checks failed\n",
                g_failures, g_checks);
        return 1;
    }
    printf("config round-trip: %d checks passed (%d keys)\n",
           g_checks, expectedKeys);
    return 0;
}

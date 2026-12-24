#include "ui.h"
#include "ui_engine.h"
#include "savegame.h"
#include "platform/keycodes.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

// ------------------------------------------------------------ scenes state
// scenes screen state
std::vector<SceneMeta> g_sceneList;
char g_newName[64]  = "";
int  g_newPreset    = 0;
int  g_editField    = 0;   // 0 = none, 1 = new-name, 2 = rename
int  g_renameIdx    = -1;
char g_renameBuf[64] = "";
int  g_delConfirm   = -1;
int  g_sceneScroll  = 0;   // first visible scene row (wheel)

// scenes panel geometry
constexpr int SC_W = 780, SC_H = 560, SC_ROW_H = 38, SC_MAX_ROWS = 9;

const char* presetLabel(int p) {
    switch (p) {
        case SCENE_PRESET_RANDOM: return "RANDOM";
        case SCENE_PRESET_VOID:   return "VOID";
        default:                  return "DEMO";
    }
}
const char* presetHint(int p) {
    switch (p) {
        case SCENE_PRESET_RANDOM: return "infinite procedural terrain, no demo structures";
        case SCENE_PRESET_VOID:   return "only one Light block at 0,0,0";
        default:                  return "demo world with the test platform";
    }
}

void refreshScenes() {
    save_scene_list(g_sceneList);
    int maxScroll = (int)g_sceneList.size() - SC_MAX_ROWS;
    if (maxScroll < 0) maxScroll = 0;
    if (g_sceneScroll > maxScroll) g_sceneScroll = maxScroll;
    if (g_sceneScroll < 0) g_sceneScroll = 0;
}
int sceneMaxScroll() {
    int m = (int)g_sceneList.size() - SC_MAX_ROWS;
    return m > 0 ? m : 0;
}

int scX() { return (g_winW - SC_W) / 2 + (int)g_uiShiftX; }
int scY() { return (g_winH - SC_H) / 2 + (int)g_uiShiftY; }
int scNewY()  { return scY() + SC_H - 108; }              // new-scene row
int scRowY(int i) { return scY() + SC_H - 168 - i * SC_ROW_H; }
// displayed rows stay anchored; g_sceneScroll picks the first list entry
int scVisibleIndex(int row) { return g_sceneScroll + row; }
void scFieldRect(int& x, int& y, int& w, int& h) {
    x = scX() + 90; y = scNewY(); w = 280; h = 32;
}
void scPresetRect(int& x, int& y, int& w, int& h) {
    x = scX() + 385; y = scNewY(); w = 175; h = 32;
}
void scCreateRect(int& x, int& y, int& w, int& h) {
    x = scX() + 575; y = scNewY(); w = 140; h = 32;
}

void textFieldDraw(float x, float y, float w, float h, const char* buf,
                   bool focused) {
    rect(x, y, w, h, 0.06f, 0.06f, 0.09f, 0.95f);
    if (focused) borderRect(x, y, w, h, 1.5f, 0.85f, 0.60f, 0.20f, 1.f);
    else         borderRect(x, y, w, h, 1.5f, 0.5f, 0.5f, 0.55f, 0.9f);
    char shown[80];
    bool caret = focused && ((g_uiTick / 30) % 2 == 0);
    snprintf(shown, sizeof(shown), "%s%s", buf, caret ? "_" : "");
    setCol(1.f, 1.f, 1.f, 1.f);
    drawText(x + 8.f, y + (h - LP_EM) * 0.5f, 1.0f, shown);
}

void confirmTextField() {
    if (g_editField == 1) {
        if (save_scene_name_valid(g_newName) && !save_scene_exists(g_newName) &&
            save_scene_create(g_newName, g_newPreset)) {
            // create & play
            snprintf(g_openScene, sizeof(g_openScene), "%s", g_newName);
            g_openPending = true;
            g_newName[0] = 0;
        }
    } else if (g_editField == 2 && g_renameIdx >= 0 &&
               g_renameIdx < (int)g_sceneList.size()) {
        const char* oldName = g_sceneList[g_renameIdx].name;
        if (save_scene_name_valid(g_renameBuf) &&
            strcmp(g_renameBuf, oldName) != 0 &&
            !save_scene_exists(g_renameBuf))
            save_scene_rename(oldName, g_renameBuf);
        refreshScenes();
    }
    g_editField = 0;
    g_renameIdx = -1;
}

// ---------------------------------------------------------------- scenes clicks
void scenesClick(int x, int y) {
    int prevConfirm = g_delConfirm; // any click other than the same DEL resets
    g_delConfirm = -1;
    // back button
    if (inRect(x, y, scX() + 12, scY() + 12, 120, 34)) {
        uiEnterMenu();
        return;
    }
    // new-scene field + create button
    int fx, fy, fw, fh;
    scFieldRect(fx, fy, fw, fh);
    if (inRect(x, y, fx, fy, fw, fh)) {
        g_editField = 1; g_renameIdx = -1;
        return;
    }
    int px, py, pw, ph;
    scPresetRect(px, py, pw, ph);
    if (inRect(x, y, px, py, pw, ph)) {
        g_newPreset = (g_newPreset + 1) % SCENE_PRESET_COUNT;
        return;
    }
    int cx, cy, cw, ch;
    scCreateRect(cx, cy, cw, ch);
    if (inRect(x, y, cx, cy, cw, ch)) {
        g_editField = 1;
        confirmTextField();
        return;
    }
    // scene rows (visible window; wheel scrolls over the full list)
    int n = (int)g_sceneList.size();
    int rows = n - g_sceneScroll;
    if (rows > SC_MAX_ROWS) rows = SC_MAX_ROWS;
    for (int row = 0; row < rows; ++row) {
        int i = scVisibleIndex(row);
        if (i < 0 || i >= n) continue;
        int ry = scRowY(row);
        if (!inRect(x, y, scX() + 12, ry, SC_W - 24, SC_ROW_H - 4)) continue;
        // buttons: OPEN / REN / DEL (right-aligned)
        int bx = scX() + SC_W - 12 - 70; // OPEN
        if (inRect(x, y, bx, ry + 4, 70, 26)) {
            snprintf(g_openScene, sizeof(g_openScene), "%s",
                     g_sceneList[i].name);
            g_openPending = true;
            return;
        }
        bx -= 66; // REN
        if (inRect(x, y, bx, ry + 4, 60, 26)) {
            g_editField = 2;
            g_renameIdx = i;
            snprintf(g_renameBuf, sizeof(g_renameBuf), "%s",
                     g_sceneList[i].name);
            return;
        }
        bx -= 66; // DEL
        if (inRect(x, y, bx, ry + 4, 60, 26)) {
            if (prevConfirm == i) {
                save_scene_delete(g_sceneList[i].name);
                refreshScenes();
            } else {
                g_delConfirm = i; // second click confirms
            }
            return;
        }
        // row body click: cancel any rename edit
        g_editField = 0; g_renameIdx = -1;
        return;
    }
    // clicked empty space: unfocus
    g_editField = 0; g_renameIdx = -1;
}

} // namespace

// ---- scenes screen
void uiScenesDraw() {
    rect(0, 0, (float)g_winW, (float)g_winH, 0.f, 0.f, 0.f, 0.45f);
    rect((float)scX(), (float)scY(), SC_W, SC_H, 0.05f, 0.05f, 0.08f, 0.94f);
    borderRect((float)scX(), (float)scY(), SC_W, SC_H, 2.f,
               0.7f, 0.7f, 0.75f, 1.f);
    setCol(1.f, 1.f, 1.f, 1.f);
    drawText(scX() + 16.f, scY() + SC_H - 48.f, 1.5f, "Scenes");

    // new-scene row
    setCol(0.9f, 0.9f, 0.92f, 1.f);
    drawText(scX() + 16.f, scNewY() + 11.f, 1.0f, "NEW:");
    int fx, fy, fw, fh;
    scFieldRect(fx, fy, fw, fh);
    textFieldDraw((float)fx, (float)fy, (float)fw, (float)fh, g_newName,
                  g_editField == 1);
    int px, py, pw, ph;
    scPresetRect(px, py, pw, ph);
    button((float)px, (float)py, (float)pw, (float)ph,
           presetLabel(g_newPreset), g_mx, g_my, 1.0f);
    bool nameOk = save_scene_name_valid(g_newName) &&
                  !save_scene_exists(g_newName);
    int cx, cy, cw, ch;
    scCreateRect(cx, cy, cw, ch);
    if (nameOk) button((float)cx, (float)cy, (float)cw, (float)ch,
                       "CREATE & PLAY", g_mx, g_my, 1.0f);
    else        buttonDisabled((float)cx, (float)cy, (float)cw, (float)ch,
                               "CREATE & PLAY", 1.0f);
    setCol(0.55f, 0.55f, 0.60f, 1.f);
    char hint[160];
    snprintf(hint, sizeof(hint),
             "letters, digits, space, _ -    preset: %s", presetHint(g_newPreset));
    drawText(scX() + 16.f, scNewY() - 18.f, 1.0f, hint);

    // scene rows (visible window; clipped by construction)
    int n = (int)g_sceneList.size();
    int rows = n - g_sceneScroll;
    if (rows > SC_MAX_ROWS) rows = SC_MAX_ROWS;
    if (rows < 0) rows = 0;
    for (int row = 0; row < rows; ++row) {
        const int i = scVisibleIndex(row);
        if (i < 0 || i >= n) continue;
        const SceneMeta& m = g_sceneList[i];
        int ry = scRowY(row);
        const unsigned key = widgetKeyId(4000 + i, widgetX(scX() + 12), widgetY(ry));
        const float hv = hoverAnim(key, inRect(g_mx, g_my, scX() + 12, ry,
                                               SC_W - 24, SC_ROW_H - 4));
        rect((float)(scX() + 12), (float)ry, (float)(SC_W - 24),
             (float)(SC_ROW_H - 4),
             0.08f, 0.08f, 0.11f, 0.75f + 0.20f * hv);
        borderRect((float)(scX() + 12), (float)ry, (float)(SC_W - 24),
                   (float)(SC_ROW_H - 4), 1.f,
                   0.4f + 0.25f * hv, 0.4f + 0.25f * hv,
                   0.45f + 0.25f * hv, 0.8f);
        if (g_editField == 2 && g_renameIdx == i) {
            textFieldDraw((float)(scX() + 20), (float)(ry + 2), 300.f, 30.f,
                          g_renameBuf, true);
        } else {
            setCol(1.f, 1.f, 1.f, 1.f);
            drawText(scX() + 24.f, ry + 12.f, 1.2f, m.name);
        }
        char info[96];
        int pm = (int)(m.playSeconds / 60.0);
        snprintf(info, sizeof(info), "%-6s played %dh%02dm",
                 presetLabel(m.preset), pm / 60, pm % 60);
        setCol(0.70f, 0.70f, 0.75f, 1.f);
        drawText(scX() + 330.f, ry + 13.f, 1.0f, info);
        int bx = scX() + SC_W - 12 - 70;
        button((float)bx, (float)(ry + 4), 70, 26, "OPEN", g_mx, g_my, 1.0f);
        bx -= 66;
        button((float)bx, (float)(ry + 4), 60, 26, "REN", g_mx, g_my, 1.0f);
        bx -= 66;
        button((float)bx, (float)(ry + 4), 60, 26,
               g_delConfirm == i ? "SURE?" : "DEL", g_mx, g_my, 1.0f);
    }
    if (g_sceneList.empty()) {
        setCol(0.65f, 0.65f, 0.70f, 1.f);
        drawText(scX() + 24.f, (float)scRowY(0) + 12.f, 1.0f,
                 "no scenes yet - create one above");
    } else if (n > SC_MAX_ROWS) {
        // slim scroll indicator: the wheel moves the visible window
        const int trackX = scX() + SC_W - 6;
        const int trackY = scRowY(SC_MAX_ROWS - 1);
        const int trackH = scRowY(0) + SC_ROW_H - trackY - 4;
        rect((float)trackX, (float)trackY, 3.f, (float)trackH,
             0.18f, 0.18f, 0.22f, 0.9f);
        const int maxScroll = sceneMaxScroll();
        const int thumbH = std::max(18, trackH * SC_MAX_ROWS / n);
        const int thumbY = trackY + (trackH - thumbH) * (maxScroll - g_sceneScroll) / maxScroll;
        rect((float)trackX, (float)thumbY, 3.f, (float)thumbH,
             0.72f, 0.72f, 0.80f, 0.95f);
    }
    button(scX() + 12.f, scY() + 12.f, 120, 34, "Back", g_mx, g_my, 1.0f);
}

void uiScenesClick(int x, int y) { scenesClick(x, y); }
void uiScenesScroll(int dir) {
    if (dir == 0) return;
    // wheel up (+1) moves towards the top of the list
    g_sceneScroll += dir > 0 ? -1 : 1;
    if (g_sceneScroll < 0) g_sceneScroll = 0;
    const int maxScroll = sceneMaxScroll();
    if (g_sceneScroll > maxScroll) g_sceneScroll = maxScroll;
}
void uiScenesReset() { g_editField = 0; g_renameIdx = -1; g_delConfirm = -1; g_newPreset = 0; g_sceneScroll = 0; }
void uiScenesRefresh() { refreshScenes(); }

bool uiScenesTextKey(int keysym, const char* text) {
if (g_screen != SCR_SCENES || g_editField == 0) return false;
if (keysym == KEY_ESCAPE) { g_editField = 0; g_renameIdx = -1; return true; }
if (keysym == KEY_RETURN || keysym == KEY_KP_ENTER) {
    confirmTextField();
    return true;
}
char* buf = (g_editField == 1) ? g_newName : g_renameBuf;
size_t cap = 40;
size_t len = strlen(buf);
if (keysym == KEY_BACKSPACE) {
    if (len > 0) buf[len - 1] = 0;
    return true;
}
if (text) {
    for (const char* p = text; *p; ++p) {
        unsigned char c = (unsigned char)*p;
        if (c < 32 || c > 126) continue;
        if (len >= cap) break;
        // keep only scene-name characters
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == ' ' || c == '_' || c == '-'))
            continue;
        buf[len++] = (char)c;
    }
    buf[len] = 0;
}
return true; // while editing, swallow all keys
}

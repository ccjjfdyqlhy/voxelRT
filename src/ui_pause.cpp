#include "ui.h"
#include "ui_engine.h"

// ---- pause screen (left-docked column, glass buttons)
void uiPauseDraw() {
    rect(0, 0, (float)g_winW, (float)g_winH, 0.f, 0.f, 0.f, 0.55f);
    setCol(1.f, 1.f, 1.f, 1.f);
    drawText((float)pauseBtnX(),
             pauseBtnY(0) + PBTN_GAP + 24.f - LP_EM * 1.5f, 3.f, "PAUSED");
    const char* labels[3] = { "Resume", "Options", "Save & Menu" };
    for (int i = 0; i < 3; ++i)
        glassButton((float)pauseBtnX(), (float)pauseBtnY(i), PBTN_W, PBTN_H,
                    labels[i], g_mx, g_my,
                    (i == 0) ? GLASS_TEAL : GLASS_CLEAR, 1.5f, staggerAlpha(i));
}

void uiPauseClick(int x, int y) {
    for (int i = 0; i < 3; ++i) {
        if (!inRect(x, y, pauseBtnX(), pauseBtnY(i), PBTN_W, PBTN_H)) continue;
        if (i == 0)      uiResume();
        else if (i == 1) { g_optionsFrom = SCR_PAUSE; uiShowOptions(); }
        else             g_backToMenu = true; // SAVE & MENU
        return;
    }
    return;
}

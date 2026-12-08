// The tests of the platform layer.
//
// The most important one: the neutral key ids (src/platform/keycodes.h) must
// keep the values of the X11 keysyms, because config.cfg stores the key of
// every binding as a raw integer. If a value drifts, a config written on
// Linux would break on Windows (and the other way round).

#include "platform.h"       // VOXELRT_OS_WINDOWS: which reference is available
#include "platform/keycodes.h"
#include "platform/coords.h"

#include <cstdio>
#include <cstring>
#include <string>

#if !defined(VOXELRT_OS_WINDOWS)
    #include <X11/keysym.h>   // the reference values
#endif

static int g_failed = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        printf("FAIL: %s\n", what);
        g_failed++;
    }
}

static void checkKey(KeyId ours, KeyId reference, const char* name) {
    if (ours != reference) {
        printf("FAIL: %s: 0x%04X != 0x%04X\n", name, (unsigned)ours, (unsigned)reference);
        g_failed++;
    }
}

#if !defined(VOXELRT_OS_WINDOWS)
// The ids have to be the X11 keysyms, bit for bit.
static void testKeysymCompatibility() {
    checkKey(KEY_SPACE,       XK_space,       "KEY_SPACE");
    checkKey(KEY_PLUS,        XK_plus,        "KEY_PLUS");
    checkKey(KEY_MINUS,       XK_minus,       "KEY_MINUS");
    checkKey(KEY_SLASH,       XK_slash,       "KEY_SLASH");
    checkKey(KEY_EQUAL,       XK_equal,       "KEY_EQUAL");
    checkKey(KEY_UNDERSCORE,  XK_underscore,  "KEY_UNDERSCORE");
    checkKey(KEY_BACKSPACE,   XK_BackSpace,   "KEY_BACKSPACE");
    checkKey(KEY_TAB,         XK_Tab,         "KEY_TAB");
    checkKey(KEY_RETURN,      XK_Return,      "KEY_RETURN");
    checkKey(KEY_ESCAPE,      XK_Escape,      "KEY_ESCAPE");
    checkKey(KEY_DELETE,      XK_Delete,      "KEY_DELETE");
    checkKey(KEY_LEFT,        XK_Left,        "KEY_LEFT");
    checkKey(KEY_UP,          XK_Up,          "KEY_UP");
    checkKey(KEY_RIGHT,       XK_Right,       "KEY_RIGHT");
    checkKey(KEY_DOWN,        XK_Down,        "KEY_DOWN");
    checkKey(KEY_HOME,        XK_Home,        "KEY_HOME");
    checkKey(KEY_END,         XK_End,         "KEY_END");
    checkKey(KEY_PAGE_UP,     XK_Page_Up,     "KEY_PAGE_UP");
    checkKey(KEY_PAGE_DOWN,   XK_Page_Down,   "KEY_PAGE_DOWN");
    checkKey(KEY_KP_ENTER,    XK_KP_Enter,    "KEY_KP_ENTER");
    checkKey(KEY_KP_ADD,      XK_KP_Add,      "KEY_KP_ADD");
    checkKey(KEY_KP_SUBTRACT, XK_KP_Subtract, "KEY_KP_SUBTRACT");
    checkKey(KEY_SHIFT_L,     XK_Shift_L,     "KEY_SHIFT_L");
    checkKey(KEY_SHIFT_R,     XK_Shift_R,     "KEY_SHIFT_R");
    checkKey(KEY_CTRL_L,      XK_Control_L,   "KEY_CTRL_L");
    checkKey(KEY_CTRL_R,      XK_Control_R,   "KEY_CTRL_R");
    checkKey(KEY_ALT_L,       XK_Alt_L,       "KEY_ALT_L");
    checkKey(KEY_ALT_R,       XK_Alt_R,       "KEY_ALT_R");
    checkKey(KEY_F1,          XK_F1,          "KEY_F1");
    checkKey(KEY_F2,          XK_F2,          "KEY_F2");
    checkKey(KEY_F3,          XK_F3,          "KEY_F3");
    checkKey(KEY_F11,         XK_F11,         "KEY_F11");
    checkKey(KEY_F12,         XK_F12,         "KEY_F12");
    checkKey(KEY_a,           XK_a,           "KEY_a");
    checkKey(KEY_z,           XK_z,           "KEY_z");
    checkKey(KEY_A,           XK_A,           "KEY_A");
    checkKey(KEY_Z,           XK_Z,           "KEY_Z");
    checkKey(KEY_0,           XK_0,           "KEY_0");
    checkKey(KEY_9,           XK_9,           "KEY_9");
}
#endif

// The Win32 virtual key -> the neutral id.
static void testWin32Mapping() {
    using namespace win32vk;
    check(keyFromWin32Vk(kA) == KEY_a, "VK_A -> KEY_a");
    check(keyFromWin32Vk(kZ) == KEY_z, "VK_Z -> KEY_z");
    check(keyFromWin32Vk(kDigit0) == KEY_0, "VK_0 -> KEY_0");
    check(keyFromWin32Vk(kDigit9) == KEY_9, "VK_9 -> KEY_9");
    check(keyFromWin32Vk(kSpace) == KEY_SPACE, "VK_SPACE -> KEY_SPACE");
    check(keyFromWin32Vk(kReturn) == KEY_RETURN, "VK_RETURN -> KEY_RETURN");
    check(keyFromWin32Vk(kEscape) == KEY_ESCAPE, "VK_ESCAPE -> KEY_ESCAPE");
    check(keyFromWin32Vk(kTab) == KEY_TAB, "VK_TAB -> KEY_TAB");
    check(keyFromWin32Vk(kBack) == KEY_BACKSPACE, "VK_BACK -> KEY_BACKSPACE");
    check(keyFromWin32Vk(kDelete) == KEY_DELETE, "VK_DELETE -> KEY_DELETE");
    check(keyFromWin32Vk(kLeft) == KEY_LEFT, "VK_LEFT -> KEY_LEFT");
    check(keyFromWin32Vk(kRight) == KEY_RIGHT, "VK_RIGHT -> KEY_RIGHT");
    check(keyFromWin32Vk(kUp) == KEY_UP, "VK_UP -> KEY_UP");
    check(keyFromWin32Vk(kDown) == KEY_DOWN, "VK_DOWN -> KEY_DOWN");
    check(keyFromWin32Vk(kPrior) == KEY_PAGE_UP, "VK_PRIOR -> KEY_PAGE_UP");
    check(keyFromWin32Vk(kNext) == KEY_PAGE_DOWN, "VK_NEXT -> KEY_PAGE_DOWN");
    check(keyFromWin32Vk(kF1) == KEY_F1, "VK_F1 -> KEY_F1");
    check(keyFromWin32Vk(kF1 + 10) == KEY_F11, "VK_F11 -> KEY_F11");
    check(keyFromWin32Vk(kF1 + 11) == KEY_F12, "VK_F12 -> KEY_F12");
    check(keyFromWin32Vk(kLShift) == KEY_SHIFT_L, "VK_LSHIFT -> KEY_SHIFT_L");
    check(keyFromWin32Vk(kRShift) == KEY_SHIFT_R, "VK_RSHIFT -> KEY_SHIFT_R");
    check(keyFromWin32Vk(kOemPlus) == KEY_EQUAL, "VK_OEM_PLUS -> KEY_EQUAL");
    check(keyFromWin32Vk(kOemMinus) == KEY_MINUS, "VK_OEM_MINUS -> KEY_MINUS");
    check(keyFromWin32Vk(kOem2) == KEY_SLASH, "VK_OEM_2 -> KEY_SLASH");
    check(keyFromWin32Vk(kAdd) == KEY_KP_ADD, "VK_ADD -> KEY_KP_ADD");
    check(keyFromWin32Vk(kSubtract) == KEY_KP_SUBTRACT, "VK_SUBTRACT -> KEY_KP_SUBTRACT");
    check(keyFromWin32Vk(0xFF) == 0, "an unbound key maps to 0");
}

// The names in the key-bind UI.
static void testKeyNames() {
    check(!strcmp(keyName(KEY_SPACE), "space"), "the name of KEY_SPACE");
    check(!strcmp(keyName(KEY_RETURN), "Return"), "the name of KEY_RETURN");
    check(!strcmp(keyName(KEY_ESCAPE), "Escape"), "the name of KEY_ESCAPE");
    check(!strcmp(keyName(KEY_F11), "F11"), "the name of KEY_F11");
    check(!strcmp(keyName(KEY_a), "a"), "the name of KEY_a");
    check(!strcmp(keyName(KEY_A), "A"), "the name of KEY_A");
    check(!strcmp(keyName(KEY_1), "1"), "the name of KEY_1");
}

// The HUD coordinate readout: exact in the integer part, two decimals.
static void testCoords() {
    char buf[64];
    formatAbsCoord(buf, sizeof(buf), 0, 0.0);
    check(!strcmp(buf, "0.00"), "the origin");
    formatAbsCoord(buf, sizeof(buf), 12, 0.5);
    check(!strcmp(buf, "12.50"), "a positive coordinate");
    formatAbsCoord(buf, sizeof(buf), 12, -0.5);
    check(!strcmp(buf, "11.50"), "a negative fraction");
    formatAbsCoord(buf, sizeof(buf), -3, -0.5);
    check(!strcmp(buf, "-3.50"), "a negative coordinate");
    formatAbsCoord(buf, sizeof(buf), 0, -0.5);
    check(!strcmp(buf, "-0.50"), "a small negative coordinate");
    formatAbsCoord(buf, sizeof(buf), -1, 0.0);
    check(!strcmp(buf, "-1.00"), "a negative block");
    formatAbsCoord(buf, sizeof(buf), 1000000000000LL, 0.25);
    check(!strcmp(buf, "1000000000000.25"), "a far away coordinate");
    formatAbsCoord(buf, sizeof(buf), 5, 0.999);
    check(!strcmp(buf, "6.00"), "the rounding carries over");
}

int main() {
#if !defined(VOXELRT_OS_WINDOWS)
    testKeysymCompatibility();
#else
    printf("note: the X11 reference is not available here, "
           "the keysym compatibility was checked on Linux\n");
#endif
    testWin32Mapping();
    testKeyNames();
    testCoords();
    if (g_failed) {
        printf("PLATFORM TEST FAILED (%d)\n", g_failed);
        return 1;
    }
    printf("PLATFORM TEST PASSED\n");
    return 0;
}

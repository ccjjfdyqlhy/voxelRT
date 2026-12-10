// test_wheel.cpp - the wheel counts one notch per notch.
//
// X11 sends a press AND a release for the virtual wheel buttons (4 and 5).
// Only the press is a notch: counting the release as well made every wheel
// click move the hotbar two slots and the Alt column two rows.
//
// The test fakes a wheel click with XTEST and counts the wheel events the
// platform layer delivers. It needs an X display (Xvfb is enough); without
// one it skips.

#include "platform/window.h"

#include <cstdio>
#include <vector>

#if defined(_WIN32)

int main() {
    printf("the wheel test is X11 only, skipping\n");
    return 77;
}

#else

#include <X11/Xlib.h>
#include <X11/extensions/XTest.h>
#include <unistd.h>

static int g_failed = 0;
static void check(bool ok, const char* what) {
    printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failed;
}

// The window is mapped at 100,100 (see window_x11.cpp): the pointer has to
// be inside it, or the click belongs to another window.
static void fakeWheelClick(Display* dpy, unsigned button) {
    XTestFakeMotionEvent(dpy, -1, 100 + 160, 100 + 120, 0);
    XFlush(dpy);
    XTestFakeButtonEvent(dpy, button, True, 0);
    XTestFakeButtonEvent(dpy, button, False, 0);
    XFlush(dpy);
    XSync(dpy, False);
}

// One click -> how many wheel events? (-1 = the display is gone)
static int countNotches(unsigned button, int& dir) {
    Display* dpy = XOpenDisplay(nullptr);
    if (!dpy) return -1;
    fakeWheelClick(dpy, button);
    int notches = 0;
    for (int tries = 0; tries < 25 && notches == 0; ++tries) {
        std::vector<WindowEvent> events;
        windowPollEvents(events);
        for (const WindowEvent& e : events)
            if (e.type == WindowEventType::Wheel) { ++notches; dir = e.wheel; }
        if (!notches) usleep(20000);
    }
    XCloseDisplay(dpy);
    return notches;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (!windowCreate("wheel test", 320, 240)) {
        printf("no X display, skipping\n");
        return 77;
    }
    int dir = 0;
    const int up = countNotches(4, dir);
    printf("  a wheel click up produced %d notches (dir %d)\n", up, dir);
    check(up == 1, "one wheel click up is one notch");
    check(dir > 0, "the wheel up is +1");
    const int down = countNotches(5, dir);
    printf("  a wheel click down produced %d notches (dir %d)\n", down, dir);
    check(down == 1, "one wheel click down is one notch");
    check(dir < 0, "the wheel down is -1");
    printf(g_failed ? "WHEEL TEST FAILED (%d)\n" : "WHEEL TEST PASSED\n",
           g_failed);
    return g_failed ? 1 : 0;
}

#endif

// The tests of the Win32 event translation.
//
// The Win32 backend (src/platform/window_win32.cpp) is the part of the port
// that cannot be checked on Linux, because there is no Windows here. The
// translation itself - the auto-repeat, the text, the wheel, the resize -
// is pure logic though, so it is tested against a mock of the Windows API
// (tools/win32_mock). The real backend still talks to the real API; this
// only pins the behaviour down.
//
// The test only exists where there is no real <windows.h>: on Windows the
// same checks run against the real thing (the CMake only builds it on
// Linux).

#include "platform/window.h"

#include <cstdio>
#include <string>
#include <vector>

#include <windows.h>   // the mock

static int g_failed = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        printf("FAIL: %s\n", what);
        g_failed++;
    }
}

static void push(UINT message, WPARAM wp = 0, LPARAM lp = 0) {
    MSG msg{};
    msg.hwnd = win32Mock().hwnd;
    msg.message = message;
    msg.wParam = wp;
    msg.lParam = lp;
    win32Mock().queue.push_back(msg);
}

static std::vector<WindowEvent> poll() {
    std::vector<WindowEvent> events;
    windowPollEvents(events);
    return events;
}

static const WindowEvent* find(const std::vector<WindowEvent>& events,
                               WindowEventType type) {
    for (const WindowEvent& e : events)
        if (e.type == type) return &e;
    return nullptr;
}

int main() {
    win32Mock() = Win32MockState();
    if (!windowCreate("V2RT", 1280, 720)) {
        printf("FAIL: windowCreate failed\n");
        return 1;
    }
    check(win32Mock().registered, "the window class is registered");
    check(win32Mock().pixelFormatSet, "the pixel format is set");
    check(win32Mock().contextCreated, "the GL context is created");

    // --- a key press ------------------------------------------------------
    push(WM_KEYDOWN, 'W');
    push(WM_CHAR, 'W');
    std::vector<WindowEvent> ev = poll();
    const WindowEvent* down = find(ev, WindowEventType::KeyDown);
    check(down != nullptr, "a key press arrives");
    if (down) {
        check(down->key == KEY_w, "the key id of 'W' is KEY_w");
        check(down->text == "W", "the text of 'W' is W");
    }
    check(find(ev, WindowEventType::KeyUp) == nullptr, "a press is no release");

    // --- the release ------------------------------------------------------
    push(WM_KEYUP, 'W');
    ev = poll();
    const WindowEvent* up = find(ev, WindowEventType::KeyUp);
    check(up != nullptr, "the release arrives");
    if (up) check(up->key == KEY_w, "the release carries the same key id");

    // --- the auto-repeat --------------------------------------------------
    // Windows repeats the key down while it is held; the game must see one
    // press (the X11 backend swallows the repeat pairs the same way).
    push(WM_KEYDOWN, 'A');
    push(WM_KEYDOWN, 'A');
    push(WM_KEYDOWN, 'A');
    ev = poll();
    int downs = 0;
    for (const WindowEvent& e : ev) if (e.type == WindowEventType::KeyDown) downs++;
    check(downs == 1, "the auto-repeat produces a single press");
    push(WM_KEYUP, 'A');
    ev = poll();
    check(find(ev, WindowEventType::KeyUp) != nullptr, "the release arrives");

    // --- the shifted text -------------------------------------------------
    win32Mock().shiftDown = true;
    push(WM_KEYDOWN, 'S');
    ev = poll();
    down = find(ev, WindowEventType::KeyDown);
    if (down) {
        check(down->key == KEY_s, "shift+s is still KEY_s (like the X11 keysym)");
        check(down->text == "S", "shift+s produces the capital S");
    }
    push(WM_KEYUP, 'S');
    poll();
    win32Mock().shiftDown = false;

    // --- the wheel --------------------------------------------------------
    push(WM_MOUSEWHEEL, MAKEWPARAM(0, 120));
    ev = poll();
    const WindowEvent* wheel = find(ev, WindowEventType::Wheel);
    check(wheel != nullptr, "the wheel arrives");
    if (wheel) check(wheel->wheel == 1, "the wheel up is +1");
    push(WM_MOUSEWHEEL, MAKEWPARAM(0, (WORD)-120));
    ev = poll();
    wheel = find(ev, WindowEventType::Wheel);
    if (wheel) check(wheel->wheel == -1, "the wheel down is -1");

    // --- the mouse --------------------------------------------------------
    push(WM_MOUSEMOVE, 0, MAKELPARAM(120, 45));
    ev = poll();
    const WindowEvent* move = find(ev, WindowEventType::MouseMove);
    check(move != nullptr, "the mouse move arrives");
    if (move) {
        check(move->mouseX == 120 && move->mouseY == 45, "the mouse position");
    }
    push(WM_LBUTTONDOWN, 0, MAKELPARAM(10, 20));
    ev = poll();
    const WindowEvent* press = find(ev, WindowEventType::MouseDown);
    check(press != nullptr, "the mouse press arrives");
    if (press) check(press->button == 0, "the left button is 0");
    push(WM_RBUTTONDOWN, 0, MAKELPARAM(10, 20));
    ev = poll();
    press = find(ev, WindowEventType::MouseDown);
    if (press) check(press->button == 2, "the right button is 2");
    push(WM_MBUTTONUP, 0, MAKELPARAM(10, 20));
    ev = poll();
    const WindowEvent* release = find(ev, WindowEventType::MouseUp);
    check(release != nullptr, "the mouse release arrives");
    if (release) check(release->button == 1, "the middle button is 1");

    // --- the resize -------------------------------------------------------
    push(WM_SIZE, SIZE_RESTORED, MAKELPARAM(800, 600));
    ev = poll();
    const WindowEvent* resize = find(ev, WindowEventType::Resize);
    check(resize != nullptr, "the resize arrives");
    if (resize) {
        check(resize->width == 800 && resize->height == 600, "the new size");
        check(windowWidth() == 800 && windowHeight() == 600, "the window size");
    }

    // --- the focus --------------------------------------------------------
    push(WM_KILLFOCUS);
    ev = poll();
    check(find(ev, WindowEventType::FocusLost) != nullptr, "the focus loss arrives");

    // --- the close --------------------------------------------------------
    push(WM_CLOSE);
    ev = poll();
    check(find(ev, WindowEventType::Close) != nullptr, "the close arrives");
    check(windowShouldClose(), "the window wants to close");

    // --- the pointer ------------------------------------------------------
    windowGrabPointer(true);
    check(win32Mock().cursorClipped, "the pointer is clipped when grabbed");
    check(win32Mock().cursorHidden, "the cursor is hidden when grabbed");
    windowGrabPointer(false);
    check(!win32Mock().cursorHidden, "the cursor comes back");

    // --- the frame --------------------------------------------------------
    const int swaps = win32Mock().swapCount;
    windowPresent();
    check(win32Mock().swapCount == swaps + 1, "the frame is presented");

    windowDestroy();
    if (g_failed) {
        printf("WIN32 EVENT TEST FAILED (%d)\n", g_failed);
        return 1;
    }
    printf("WIN32 EVENT TEST PASSED\n");
    return 0;
}

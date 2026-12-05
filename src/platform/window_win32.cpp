// ---------------------------------------------------------------- window
// The Windows backend of the window layer: Win32 + WGL.
//
// The counterpart of window_x11.cpp: the same interface, the same events,
// the same neutral key ids - so the game behaves the same on both
// platforms.
//
// Notes on the Win32 side:
//   * the GL context needs the compatibility profile: the UI draws with the
//     fixed function pipeline (glBegin/glOrtho/glMatrixMode), which the
//     core profile removed.
//   * opengl32.dll exports the OpenGL 1.1 functions only, so the newer
//     entry points (the buffer objects of the CUDA/GL interop) are resolved
//     through wglGetProcAddress.
//   * fullscreen is the borderless mode (WS_POPUP on the monitor): a mode
//     switch would break alt-tab and the multi-monitor setups.

#include "window.h"
#include "platform.h"   // <windows.h> (NOMINMAX / WIN32_LEAN_AND_MEAN)
#include "gl.h"         // the OpenGL entry points beyond 1.1 (see below)

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifndef GLsizeiptr
typedef ptrdiff_t GLsizeiptr;
#endif
#ifndef GLintptr
typedef ptrdiff_t GLintptr;
#endif

// The OpenGL entry points the game uses beyond OpenGL 1.1 (see
// src/platform/gl.h): opengl32.dll does not export them, so they are
// resolved through wglGetProcAddress.
PFNGLGENBUFFERSPROC    plGlGenBuffers = nullptr;
PFNGLBINDBUFFERPROC    plGlBindBuffer = nullptr;
PFNGLBUFFERDATAPROC    plGlBufferData = nullptr;
PFNGLBUFFERSUBDATAPROC plGlBufferSubData = nullptr;

namespace {

// The WGL extensions the backend uses. The Windows SDK ships no wglext.h,
// so the few constants we need are spelled out here.
constexpr int WGL_CONTEXT_MAJOR_VERSION_ARB       = 0x2091;
constexpr int WGL_CONTEXT_MINOR_VERSION_ARB       = 0x2092;
constexpr int WGL_CONTEXT_PROFILE_MASK_ARB        = 0x9126;
constexpr int WGL_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB = 0x00000002;
constexpr int WGL_EXT_swap_control                = 0x20F1;

typedef HGLRC (WINAPI *PFNWGLCREATECONTEXTATTRIBSARBPROC)(HDC, HGLRC, const int*);
typedef BOOL  (WINAPI *PFNWGLSWAPINTERVALEXTPROC)(int);
typedef BOOL  (WINAPI *PFNWGLSWAPINTERVALMESAPROC)(unsigned int);
typedef int   (WINAPI *PFNWGLSWAPINTERVALSGIPROC)(int);

HWND      g_hwnd = nullptr;
HDC       g_hdc = nullptr;      // the device context of the window (CS_OWNDC)
HGLRC     g_glrc = nullptr;
bool      g_shouldClose = false;
// The grab state starts as "grabbed", like the game had it before the port:
// the pointer is only really captured when the first overlay closes.
bool      g_grabbed = true;
bool      g_fullscreen = false;
int       g_width = 0, g_height = 0;
RECT      g_windowedRect{};       // the windowed rectangle, for leaving fullscreen
std::vector<WindowEvent> g_events; // the events the message loop produced
bool      g_keyDown[256] = {};    // the keys that are currently down (auto-repeat)
int       g_lastKeyDown = -1;     // the event a WM_CHAR may still refine
bool      g_cursorHidden = false;

PFNWGLSWAPINTERVALEXTPROC g_swapIntervalEXT = nullptr;

// --- the OpenGL entry points beyond 1.1 ----------------------------------
// They live in platform/gl.h (the game calls them by their normal names);
// the window backend fills them in once the context exists.
void loadGlEntryPoints();
void upgradeContext(HDC hdc);

// --- helpers --------------------------------------------------------------
int eventButton(UINT msg) {
    switch (msg) {
        case WM_LBUTTONDOWN: case WM_LBUTTONUP: return 0;
        case WM_MBUTTONDOWN: case WM_MBUTTONUP: return 1;
        case WM_RBUTTONDOWN: case WM_RBUTTONUP: return 2;
        default: break;
    }
    return 0;
}

// The character a key produces (ASCII only - the text fields of the game
// take ASCII). The shift/caps state decides the case, exactly like the
// X11 keysym of the produced character.
std::string asciiTextFor(int vk, bool shift, bool caps) {
    char c = 0;
    if (vk >= 'A' && vk <= 'Z') {
        const bool upper = shift ^ caps;
        c = (char)(upper ? vk : (vk - 'A' + 'a'));
    } else if (vk >= '0' && vk <= '9') {
        c = (char)vk;
    } else {
        switch (vk) {
            case win32vk::kSpace:     c = ' '; break;
            case win32vk::kOemPlus:   c = shift ? '+' : '='; break;
            case win32vk::kOemMinus:  c = shift ? '_' : '-'; break;
            case win32vk::kOemComma:  c = shift ? '<' : ','; break;
            case win32vk::kOemPeriod: c = shift ? '>' : '.'; break;
            case win32vk::kOem2:      c = shift ? '?' : '/'; break;
            case win32vk::kOem1:      c = shift ? ':' : ';'; break;
            case win32vk::kOem3:      c = shift ? '~' : '`'; break;
            case win32vk::kOem4:      c = shift ? '{' : '['; break;
            case win32vk::kOem6:      c = shift ? '}' : ']'; break;
            case win32vk::kOem7:      c = shift ? '"' : '\''; break;
            case win32vk::kOem5:      c = shift ? '|' : '\\'; break;
            default: break;
        }
    }
    return c ? std::string(1, c) : std::string();
}

bool shiftDown()  { return (GetKeyState(VK_SHIFT)   & 0x8000) != 0; }
bool capsDown()   { return (GetKeyState(VK_CAPITAL) & 0x0001) != 0; }
bool controlDown(){ return (GetKeyState(VK_CONTROL) & 0x8000) != 0; }
bool altDown()    { return (GetKeyState(VK_MENU)    & 0x8000) != 0; }

void queueKey(WPARAM wp, bool down) {
    const int vk = (int)wp;
    if (vk < 0 || vk >= 256) return;
    if (down) {
        if (g_keyDown[vk]) return;   // the auto-repeat of Windows
        g_keyDown[vk] = true;
    } else {
        if (!g_keyDown[vk]) return;
        g_keyDown[vk] = false;
    }
    const KeyId id = keyFromWin32Vk(vk);
    if (!id) return;                // a key the game does not bind
    WindowEvent e;
    e.type = down ? WindowEventType::KeyDown : WindowEventType::KeyUp;
    e.key = id;
    if (down) e.text = asciiTextFor(vk, shiftDown(), capsDown());
    g_events.push_back(e);
    g_lastKeyDown = down ? (int)g_events.size() - 1 : -1;
}

void queueChar(WPARAM wp) {
    const UINT ch = (UINT)wp;
    if (ch < 32 || ch > 0x10FFFF) return;
    // The WM_CHAR refines the text of the key press that just happened
    // (it knows the layout and the dead keys).
    if (g_lastKeyDown >= 0 && g_lastKeyDown == (int)g_events.size() - 1) {
        std::string utf8;
        if (ch < 0x80) {
            utf8.assign(1, (char)ch);
        } else if (ch < 0x800) {
            utf8.push_back((char)(0xC0 | (ch >> 6)));
            utf8.push_back((char)(0x80 | (ch & 0x3F)));
        } else {
            utf8.push_back((char)(0xE0 | (ch >> 12)));
            utf8.push_back((char)(0x80 | ((ch >> 6) & 0x3F)));
            utf8.push_back((char)(0x80 | (ch & 0x3F)));
        }
        g_events[g_lastKeyDown].text = utf8;
        g_lastKeyDown = -1;
    }
}

void queueMouseMove(LPARAM lp) {
    WindowEvent e;
    e.type = WindowEventType::MouseMove;
    e.mouseX = (int)(short)LOWORD(lp);
    e.mouseY = (int)(short)HIWORD(lp);
    g_events.push_back(e);
}

void queueMouseButton(UINT msg, LPARAM lp, bool down) {
    WindowEvent e;
    e.type = down ? WindowEventType::MouseDown : WindowEventType::MouseUp;
    e.button = eventButton(msg);
    e.mouseX = (int)(short)LOWORD(lp);
    e.mouseY = (int)(short)HIWORD(lp);
    g_events.push_back(e);
}

void queueWheel(WPARAM wp) {
    const int delta = GET_WHEEL_DELTA_WPARAM(wp);
    if (!delta) return;
    WindowEvent e;
    e.type = WindowEventType::Wheel;
    e.wheel = delta > 0 ? 1 : -1;
    g_events.push_back(e);
}

LRESULT CALLBACK windowProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_SIZE: {
            if (wp == SIZE_MINIMIZED) return 0;
            const int w = (int)(short)LOWORD(lp);
            const int h = (int)(short)HIWORD(lp);
            if (w <= 0 || h <= 0) return 0;
            g_width = w; g_height = h;
            WindowEvent e;
            e.type = WindowEventType::Resize;
            e.width = w; e.height = h;
            g_events.push_back(e);
            return 0;
        }
        case WM_CLOSE: {
            g_shouldClose = true;
            WindowEvent e;
            e.type = WindowEventType::Close;
            g_events.push_back(e);
            return 0;
        }
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
        case WM_ERASEBKGND:
            return 1;   // the game paints every pixel itself
        case WM_KEYDOWN:
        case WM_SYSKEYDOWN:
            queueKey(wp, true);
            return 0;
        case WM_KEYUP:
        case WM_SYSKEYUP:
            queueKey(wp, false);
            return 0;
        case WM_CHAR:
        case WM_SYSCHAR:
            queueChar(wp);
            return 0;
        case WM_MOUSEMOVE:
            queueMouseMove(lp);
            return 0;
        case WM_LBUTTONDOWN: case WM_RBUTTONDOWN: case WM_MBUTTONDOWN:
            queueMouseButton(msg, lp, true);
            return 0;
        case WM_LBUTTONUP: case WM_RBUTTONUP: case WM_MBUTTONUP:
            queueMouseButton(msg, lp, false);
            return 0;
        case WM_MOUSEWHEEL:
            queueWheel(wp);
            return 0;
        case WM_KILLFOCUS: {
            // Windows sends no key release for the keys that were held, so
            // they are released by hand (same as the X11 FocusOut).
            for (int i = 0; i < 256; ++i) g_keyDown[i] = false;
            WindowEvent e;
            e.type = WindowEventType::FocusLost;
            g_events.push_back(e);
            return 0;
        }
        case WM_SETCURSOR:
            if (g_cursorHidden) { SetCursor(nullptr); return 1; }
            break;
        default: break;
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

void centerOfWindow(POINT& out) {
    RECT rc{};
    GetClientRect(g_hwnd, &rc);
    out.x = (rc.right - rc.left) / 2;
    out.y = (rc.bottom - rc.top) / 2;
}

void loadGlEntryPoints() {
    plGlGenBuffers = (PFNGLGENBUFFERSPROC)wglGetProcAddress("glGenBuffers");
    plGlBindBuffer = (PFNGLBINDBUFFERPROC)wglGetProcAddress("glBindBuffer");
    plGlBufferData = (PFNGLBUFFERDATAPROC)wglGetProcAddress("glBufferData");
    plGlBufferSubData = (PFNGLBUFFERSUBDATAPROC)wglGetProcAddress("glBufferSubData");
}

// A 4.1 compatibility context: modern enough for the buffer objects, old
// enough for the fixed function pipeline the UI draws with.
void upgradeContext(HDC hdc) {
    auto createAttribs = (PFNWGLCREATECONTEXTATTRIBSARBPROC)
        wglGetProcAddress("wglCreateContextAttribsARB");
    if (!createAttribs) return;   // the 1.1 context stays
    const int attribs[] = {
        WGL_CONTEXT_MAJOR_VERSION_ARB, 4,
        WGL_CONTEXT_MINOR_VERSION_ARB, 1,
        WGL_CONTEXT_PROFILE_MASK_ARB,  WGL_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB,
        0
    };
    HGLRC modern = createAttribs(hdc, nullptr, attribs);
    if (!modern) return;
    wglMakeCurrent(g_hdc, modern);
    wglDeleteContext(g_glrc);
    g_glrc = modern;
    // the vsync control of the extension
    g_swapIntervalEXT = (PFNWGLSWAPINTERVALEXTPROC)
        wglGetProcAddress("wglSwapIntervalEXT");
}

} // namespace

bool windowCreate(const char* title, int width, int height) {
    const HINSTANCE instance = GetModuleHandleA(nullptr);
    WNDCLASSA wc{};
    wc.style = CS_OWNDC | CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = windowProc;
    wc.hInstance = instance;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = "V2RTWindow";
    if (!RegisterClassA(&wc)) {
        fprintf(stderr, "RegisterClass failed (%lu)\n", (unsigned long)GetLastError());
        return false;
    }

    RECT r{0, 0, width, height};
    AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
    g_hwnd = CreateWindowExA(0, "V2RTWindow", title ? title : "V2RT",
                             WS_OVERLAPPEDWINDOW,
                             CW_USEDEFAULT, CW_USEDEFAULT,
                             r.right - r.left, r.bottom - r.top,
                             nullptr, nullptr, instance, nullptr);
    if (!g_hwnd) {
        fprintf(stderr, "CreateWindow failed (%lu)\n", (unsigned long)GetLastError());
        return false;
    }
    GetWindowRect(g_hwnd, &g_windowedRect);

    // --- the GL context ---------------------------------------------------
    g_hdc = GetDC(g_hwnd);
    HDC hdc = g_hdc;
    PIXELFORMATDESCRIPTOR pfd{};
    pfd.nSize = sizeof(pfd);
    pfd.nVersion = 1;
    pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    pfd.iPixelType = PFD_TYPE_RGBA;
    pfd.cColorBits = 32;
    pfd.cDepthBits = 24;
    pfd.iLayerType = PFD_MAIN_PLANE;
    const int pf = ChoosePixelFormat(hdc, &pfd);
    if (!pf || !SetPixelFormat(hdc, pf, &pfd)) {
        fprintf(stderr, "no OpenGL pixel format (%lu)\n", (unsigned long)GetLastError());
        ReleaseDC(g_hwnd, hdc);
        return false;
    }
    g_glrc = wglCreateContext(hdc);
    ReleaseDC(g_hwnd, hdc);
    if (!g_glrc) {
        fprintf(stderr, "wglCreateContext failed\n");
        return false;
    }
    if (!wglMakeCurrent(g_hdc, g_glrc)) {
        fprintf(stderr, "wglMakeCurrent failed\n");
        return false;
    }
    upgradeContext(hdc);
    loadGlEntryPoints();

    g_width = width;
    g_height = height;
    if (!std::getenv("VOXELRT_HIDDEN_WINDOW")) {
        ShowWindow(g_hwnd, SW_SHOW);
        UpdateWindow(g_hwnd);
    }
    return true;
}

void windowDestroy() {
    if (g_hwnd) {
        if (g_grabbed) {
            ClipCursor(nullptr);
            if (g_cursorHidden) { ShowCursor(TRUE); g_cursorHidden = false; }
        }
        wglMakeCurrent(nullptr, nullptr);
        if (g_glrc) wglDeleteContext(g_glrc);
        g_glrc = nullptr;
        if (g_hdc) { ReleaseDC(g_hwnd, g_hdc); g_hdc = nullptr; }
        DestroyWindow(g_hwnd);
        g_hwnd = nullptr;
    }
    g_events.clear();
}

bool windowShouldClose() { return g_shouldClose; }

void windowPollEvents(std::vector<WindowEvent>& out) {
    MSG msg;
    while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
        if (msg.message == WM_QUIT) { g_shouldClose = true; break; }
        TranslateMessage(&msg);
        DispatchMessageA(&msg);
    }
    for (const WindowEvent& e : g_events) out.push_back(e);
    g_events.clear();
}

void windowPresent() {
    if (g_hdc && g_glrc) SwapBuffers(g_hdc);
}

void windowSetSwapInterval(int interval) {
    if (interval < 0) interval = 0;
    if (g_swapIntervalEXT) { g_swapIntervalEXT(interval); return; }
    // the old Mesa-style extensions, as a fallback
    auto mesa = (PFNWGLSWAPINTERVALMESAPROC)wglGetProcAddress("wglSwapIntervalMESA");
    if (mesa) { mesa((unsigned int)interval); return; }
    auto sgi = (PFNWGLSWAPINTERVALSGIPROC)wglGetProcAddress("wglSwapIntervalSGI");
    if (sgi) { sgi(interval); return; }
}

int  windowWidth()  { return g_width; }
int  windowHeight() { return g_height; }
bool windowIsFullscreen() { return g_fullscreen; }

void windowSetFullscreen(bool on) {
    if (on == g_fullscreen || !g_hwnd) return;
    if (on) {
        GetWindowRect(g_hwnd, &g_windowedRect);
        MONITORINFO mi{};
        mi.cbSize = sizeof(mi);
        // the monitor the window is on (not always the primary one)
        if (!GetMonitorInfo(MonitorFromWindow(g_hwnd, MONITOR_DEFAULTTONEAREST), &mi))
            return;
        SetWindowLongA(g_hwnd, GWL_STYLE, WS_POPUP | WS_VISIBLE);
        SetWindowPos(g_hwnd, HWND_TOP,
                     mi.rcMonitor.left, mi.rcMonitor.top,
                     mi.rcMonitor.right - mi.rcMonitor.left,
                     mi.rcMonitor.bottom - mi.rcMonitor.top,
                     SWP_FRAMECHANGED | SWP_SHOWWINDOW);
    } else {
        SetWindowLongA(g_hwnd, GWL_STYLE, WS_OVERLAPPEDWINDOW | WS_VISIBLE);
        SetWindowPos(g_hwnd, HWND_TOP,
                     g_windowedRect.left, g_windowedRect.top,
                     g_windowedRect.right - g_windowedRect.left,
                     g_windowedRect.bottom - g_windowedRect.top,
                     SWP_FRAMECHANGED | SWP_SHOWWINDOW);
    }
    g_fullscreen = on;
}

void windowGrabPointer(bool grab) {
    if (!g_hwnd || grab == g_grabbed) return;
    if (grab) {
        RECT rc{};
        GetClientRect(g_hwnd, &rc);
        POINT tl{rc.left, rc.top};
        POINT br{rc.right, rc.bottom};
        ClientToScreen(g_hwnd, &tl);
        ClientToScreen(g_hwnd, &br);
        RECT screen{ tl.x, tl.y, br.x, br.y };
        ClipCursor(&screen);
        if (!g_cursorHidden) { ShowCursor(FALSE); g_cursorHidden = true; }
        POINT center{};
        centerOfWindow(center);
        ClientToScreen(g_hwnd, &center);
        SetCursorPos(center.x, center.y);
        g_grabbed = true;
    } else {
        ClipCursor(nullptr);
        if (g_cursorHidden) { ShowCursor(TRUE); g_cursorHidden = false; }
        g_grabbed = false;
    }
}

bool windowPointerGrabbed() { return g_grabbed; }

void windowPointerDelta(float& dxOut, float& dyOut) {
    dxOut = dyOut = 0.f;
    if (!g_hwnd) return;
    POINT p{};
    if (!GetCursorPos(&p)) return;
    ScreenToClient(g_hwnd, &p);
    dxOut = (float)(p.x - g_width / 2);
    dyOut = (float)(p.y - g_height / 2);
    if (p.x != g_width / 2 || p.y != g_height / 2) {
        POINT center{};
        centerOfWindow(center);
        ClientToScreen(g_hwnd, &center);
        SetCursorPos(center.x, center.y);
    }
}

void windowPointerPosition(int& x, int& y) {
    x = y = -1;
    if (!g_hwnd) return;
    POINT p{};
    if (!GetCursorPos(&p)) return;
    ScreenToClient(g_hwnd, &p);
    x = p.x; y = p.y;
}

void windowRecenterPointer() {
    if (!g_hwnd) return;
    POINT center{};
    centerOfWindow(center);
    ClientToScreen(g_hwnd, &center);
    SetCursorPos(center.x, center.y);
}

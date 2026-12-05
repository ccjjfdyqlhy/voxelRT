#pragma once
// A mock of the parts of <windows.h> that src/platform/window_win32.cpp
// uses. It lets the Win32 event translation be tested on any platform (see
// src/test_win32_events.cpp): the real API is still the real API, but the
// logic (auto-repeat, text, wheel, resize) gets checked.
//
// The mock records what the backend does, so a test can look at it.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <strings.h>
#include <string>
#include <vector>

// ---------------------------------------------------------------- types
typedef int             BOOL;
typedef unsigned long   DWORD;
typedef unsigned int    UINT;
typedef uintptr_t       WPARAM;
typedef intptr_t        LPARAM;
typedef long            LRESULT;
typedef void*           HANDLE;
typedef void*           HWND;
typedef void*           HDC;
typedef void*           HGLRC;
typedef void*           HINSTANCE;
typedef void*           HMODULE;
typedef void*           HICON;
typedef void*           HCURSOR;
typedef void*           HBRUSH;
typedef void*           HMENU;
typedef void*           HMONITOR;
typedef void*           FARPROC;
typedef const char*     LPCSTR;
typedef char*           LPSTR;
typedef unsigned short  WORD;
typedef float           FLOAT;
typedef long            LONG;

#define TRUE  1
#define FALSE 0

#define APIENTRY
#define CALLBACK
#define WINAPI

struct RECT  { int left, top, right, bottom; };
struct POINT { int x, y; };

typedef struct _WNDCLASSA {
    UINT  style;
    LRESULT (CALLBACK *lpfnWndProc)(HWND, UINT, WPARAM, LPARAM);
    int   cbClsExtra;
    int   cbWndExtra;
    HINSTANCE hInstance;
    HICON hIcon;
    HCURSOR hCursor;
    HBRUSH hbrBackground;
    LPCSTR lpszMenuName;
    LPCSTR lpszClassName;
} WNDCLASSA;

typedef struct _PIXELFORMATDESCRIPTOR {
    WORD  nSize, nVersion;
    DWORD dwFlags;
    WORD  iPixelType, cColorBits, cRedBits, cRedShift, cGreenBits, cGreenShift;
    WORD  cBlueBits, cBlueShift, cAlphaBits, cAlphaShift, cAccumBits, cAccumRedBits;
    WORD  cAccumGreenBits, cAccumBlueBits, cAccumAlphaBits, cDepthBits, cStencilBits;
    WORD  cAuxBuffers;
    WORD  iLayerType, iReserved;
} PIXELFORMATDESCRIPTOR;

typedef struct _MONITORINFO {
    DWORD cbSize;
    RECT  rcMonitor;
    RECT  rcWork;
    DWORD dwFlags;
} MONITORINFO;

typedef struct _MSG {
    HWND   hwnd;
    UINT   message;
    WPARAM wParam;
    LPARAM lParam;
    DWORD  time;
} MSG;

// ---------------------------------------------------------------- constants
#define CS_OWNDC            0x0020
#define CS_HREDRAW          0x0002
#define CS_VREDRAW          0x0001
#define WS_OVERLAPPEDWINDOW 0x00CF0000
#define WS_POPUP            0x80000000
#define WS_VISIBLE          0x10000000
#define CW_USEDEFAULT       ((int)0x80000000)
#define SW_SHOW             5
#define SWP_FRAMECHANGED    0x0020
#define SWP_SHOWWINDOW      0x0040
#define GWL_STYLE           (-16)
#define WM_SIZE             0x0005
#define WM_CLOSE            0x0010
#define WM_DESTROY          0x0002
#define WM_ERASEBKGND       0x0014
#define WM_KEYDOWN          0x0100
#define WM_SYSKEYDOWN       0x0104
#define WM_KEYUP            0x0101
#define WM_SYSKEYUP         0x0105
#define WM_CHAR             0x0102
#define WM_SYSCHAR          0x0106
#define WM_MOUSEMOVE        0x0200
#define WM_LBUTTONDOWN      0x0201
#define WM_LBUTTONUP        0x0202
#define WM_RBUTTONDOWN      0x0204
#define WM_RBUTTONUP        0x0205
#define WM_MBUTTONDOWN      0x0207
#define WM_MBUTTONUP        0x0208
#define WM_MOUSEWHEEL       0x020A
#define WM_KILLFOCUS        0x0008
#define WM_SETCURSOR        0x0020
#define WM_QUIT             0x0012
#define SIZE_MINIMIZED      1
#define IDC_ARROW           ((LPSTR)32512)
#define PFD_DRAW_TO_WINDOW  0x00000004
#define PFD_SUPPORT_OPENGL  0x00000020
#define PFD_DOUBLEBUFFER    0x00000001
#define PFD_TYPE_RGBA       0
#define PFD_MAIN_PLANE      0
#define MONITOR_DEFAULTTONEAREST 2
#define VK_BACK             0x08
#define VK_TAB              0x09
#define VK_RETURN           0x0D
#define VK_SHIFT            0x10
#define VK_CONTROL          0x11
#define VK_MENU             0x12
#define VK_ESCAPE           0x1B
#define VK_SPACE            0x20
#define VK_CAPITAL          0x14

#define MAKELPARAM(l, h) ((LPARAM)((WORD)(l) | ((WORD)(h) << 16)))
#define MAKEWPARAM(l, h) ((WPARAM)((WORD)(l) | ((WORD)(h) << 16)))
#define SIZE_RESTORED 0
#define MAX_PATH      260
#define PM_REMOVE     0x0001
#define HWND_TOP      ((HWND)0)
#define LOWORD(w) ((WORD)(((WPARAM)(w)) & 0xFFFF))
#define HIWORD(w) ((WORD)((((WPARAM)(w)) >> 16) & 0xFFFF))
#define GET_WHEEL_DELTA_WPARAM(w) ((short)HIWORD(w))

// ---------------------------------------------------------------- the mock
// What the test can look at.
struct Win32MockState {
    bool  registered = false;
    HWND  hwnd = nullptr;
    HDC   hdc = nullptr;
    bool  pixelFormatSet = false;
    bool  contextCreated = false;
    bool  contextCurrent = false;
    int   swapCount = 0;
    bool  cursorHidden = false;
    bool  cursorClipped = false;
    POINT cursor{0, 0};
    POINT window{100, 50};
    bool  shiftDown = false;
    bool  capsOn = false;
    // the messages the test pushes (the queue)
    std::vector<MSG> queue;
    // the window procedure the backend registered
    LRESULT (CALLBACK *proc)(HWND, UINT, WPARAM, LPARAM) = nullptr;
};

inline Win32MockState& win32Mock() {
    static Win32MockState state;
    return state;
}

// --- the API ---------------------------------------------------------------
inline HINSTANCE GetModuleHandleA(LPCSTR) { return (HINSTANCE)0x1000; }
inline HCURSOR LoadCursor(HINSTANCE, LPCSTR) { return (HCURSOR)0x2000; }
inline BOOL RegisterClassA(const WNDCLASSA* wc) {
    win32Mock().registered = true;
    win32Mock().proc = wc->lpfnWndProc;
    return TRUE;
}
inline BOOL AdjustWindowRect(RECT* r, DWORD, BOOL) {
    r->right += 16;   // the border
    r->bottom += 39;  // the title bar
    return TRUE;
}
inline HWND CreateWindowExA(DWORD, LPCSTR, LPCSTR, DWORD, int, int, int, int,
                            HWND, HMENU, HINSTANCE, void*) {
    win32Mock().hwnd = (HWND)0x3000;
    return win32Mock().hwnd;
}
inline BOOL GetWindowRect(HWND, RECT* r) {
    r->left = 100; r->top = 100; r->right = 1116; r->bottom = 659;
    return TRUE;
}
inline HMONITOR MonitorFromWindow(HWND, DWORD) { return (HMONITOR)0x4000; }
inline BOOL GetMonitorInfo(HMONITOR, MONITORINFO* mi) {
    mi->rcMonitor = {0, 0, 1920, 1080};
    mi->rcWork = {0, 0, 1920, 1040};
    return TRUE;
}
inline HDC GetDC(HWND) { win32Mock().hdc = (HDC)0x5000; return win32Mock().hdc; }
inline int ReleaseDC(HWND, HDC) { return 1; }
inline int ChoosePixelFormat(HDC, const PIXELFORMATDESCRIPTOR*) { return 8; }
inline BOOL SetPixelFormat(HDC, int, const PIXELFORMATDESCRIPTOR*) {
    win32Mock().pixelFormatSet = true;
    return TRUE;
}
inline HGLRC wglCreateContext(HDC) {
    win32Mock().contextCreated = true;
    return (HGLRC)0x6000;
}
inline BOOL wglMakeCurrent(HDC, HGLRC) {
    win32Mock().contextCurrent = (win32Mock().contextCreated);
    return TRUE;
}
inline BOOL wglDeleteContext(HGLRC) { return TRUE; }
inline void* wglGetProcAddress(LPCSTR) { return nullptr; }
inline FARPROC GetProcAddress(HMODULE, LPCSTR) { return nullptr; }
inline HMODULE LoadLibraryA(LPCSTR) { return (HMODULE)0x7000; }
inline BOOL FreeLibrary(HMODULE) { return TRUE; }
inline BOOL SwapBuffers(HDC) { win32Mock().swapCount++; return TRUE; }
inline BOOL GetClientRect(HWND, RECT* r) {
    r->left = 0; r->top = 0; r->right = 1280; r->bottom = 720;
    return TRUE;
}
inline BOOL ClientToScreen(HWND, POINT* p) { return TRUE; }
inline BOOL ScreenToClient(HWND, POINT* p) { return TRUE; }
inline BOOL ClipCursor(const RECT*) { win32Mock().cursorClipped = true; return TRUE; }
inline BOOL GetCursorPos(POINT* p) { *p = win32Mock().cursor; return TRUE; }
inline BOOL SetCursorPos(int x, int y) {
    win32Mock().cursor.x = x;
    win32Mock().cursor.y = y;
    return TRUE;
}
// ShowCursor(TRUE) shows the cursor, ShowCursor(FALSE) hides it (the real
// one keeps a counter, the mock only remembers the state).
inline int ShowCursor(BOOL show) {
    win32Mock().cursorHidden = (show == FALSE);
    return 0;
}
inline HCURSOR SetCursor(HCURSOR) { return nullptr; }
inline LONG SetWindowLongA(HWND, int, LONG) { return 0; }
inline BOOL SetWindowPos(HWND, HWND, int, int, int, int, UINT) { return TRUE; }
inline LRESULT DefWindowProcA(HWND, UINT, WPARAM, LPARAM) { return 0; }
inline BOOL PeekMessageA(MSG* msg, HWND, UINT, UINT, UINT) {
    auto& q = win32Mock().queue;
    if (q.empty()) return FALSE;
    *msg = q.front();
    q.erase(q.begin());
    return TRUE;
}
inline BOOL TranslateMessage(const MSG*) { return TRUE; }
inline LRESULT DispatchMessageA(const MSG* msg) {
    auto proc = win32Mock().proc;
    if (!proc) return 0;
    return proc(msg->hwnd, msg->message, msg->wParam, msg->lParam);
}
inline BOOL PostQuitMessage(int) { return TRUE; }
inline short GetKeyState(int key) {
    if (key == VK_SHIFT)   return win32Mock().shiftDown ? (short)0x8000 : 0;
    if (key == VK_CONTROL) return 0;
    if (key == VK_MENU)    return 0;
    if (key == VK_CAPITAL) return win32Mock().capsOn ? (short)0x0001 : 0;
    return 0;
}
inline DWORD GetLastError() { return 0; }
inline BOOL ShowWindow(HWND, int) { return TRUE; }
inline BOOL UpdateWindow(HWND) { return TRUE; }
inline BOOL DestroyWindow(HWND) { return TRUE; }
// MSVC has localtime_s, the C library of the mock does not (it is hidden in
// the strict ANSI mode the test compiles with).
inline int localtime_s(struct tm* out, const time_t* t) {
    return localtime_r(t, out) ? 0 : 1;
}

// --- what src/platform.h needs ------------------------------------------------
inline DWORD GetModuleFileNameA(HMODULE, LPSTR path, DWORD size) {
    const char* exe = "C:\\game\\voxelrt.exe";
    const DWORD n = (DWORD)strlen(exe);
    if (size < n + 1) return n;
    memcpy(path, exe, n + 1);
    return n;
}
inline DWORD GetTempPathA(DWORD size, LPSTR path) {
    const char* tmp = "C:\\Users\\ccjjf\\AppData\\Local\\Temp\\";
    const DWORD n = (DWORD)strlen(tmp);
    if (size < n + 1) return n + 1;
    memcpy(path, tmp, n + 1);
    return n;
}
inline int _putenv_s(const char* name, const char* value) {
    (void)name; (void)value;
    return 0;
}
inline int _stricmp(const char* a, const char* b) { return strcasecmp(a, b); }
inline void Sleep(DWORD) {}

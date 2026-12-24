// ---------------------------------------------------------------- window
// The Linux backend of the window layer: Xlib + GLX.
//
// The code moved out of main.cpp unchanged in behaviour: the same window
// (RGBA, 24 bit depth, double buffered), the same EWMH fullscreen, the
// same pointer grab (invisible cursor, locked to the centre) and the same
// auto-repeat handling.

#include "window.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <X11/Xlib.h>
#include <X11/XKBlib.h>
#include <X11/keysym.h>
#include <X11/extensions/Xrandr.h>
#include <GL/gl.h>
#include <GL/glx.h>

namespace {

Display*   g_dpy = nullptr;
Window     g_win = 0;
GLXContext g_ctx = nullptr;
Cursor     g_invisCursor = 0;
Atom       g_wmDelete = 0;
// The pointer is not grabbed yet: the game grabs it on the first frame (and
// releases it while an overlay is open).
bool       g_grabbed = false;
bool       g_fullscreen = false;
int        g_swapInterval = -1;   // -1 = unknown / unsupported
int        g_width = 0, g_height = 0;
bool       g_shouldClose = false;
// X11 auto-repeat: with detectable auto-repeat enabled the server sends a
// KeyPress (and no KeyRelease) for every repeat. Track the physical key state
// ourselves so one press yields one KeyDown, exactly like the Win32 backend;
// the old peek-and-swallow hack could race and insert a character twice.
bool       g_detectableRepeat = false;
bool       g_keyDown[256] = {};
bool       g_lastReleaseValid = false;
unsigned char g_lastReleaseKey = 0;
Time       g_lastReleaseTime = 0;

using SwapIntervalEXT_t  = void (*)(Display*, GLXDrawable, int);
using SwapIntervalMESA_t = int (*)(unsigned int);
using SwapIntervalSGI_t  = int (*)(int);

int buttonIndex(unsigned int x11Button) {
    switch (x11Button) {
        case Button1: return 0;   // left
        case Button2: return 1;   // middle
        case Button3: return 2;   // right
        default: break;
    }
    return 0;
}

} // namespace

bool windowCreate(const char* title, int width, int height) {
    g_dpy = XOpenDisplay(nullptr);
    if (!g_dpy) { fprintf(stderr, "cannot open X display\n"); return false; }
    Bool xkbSupported = False;
    XkbSetDetectableAutoRepeat(g_dpy, True, &xkbSupported);
    g_detectableRepeat = xkbSupported ? true : false;
    memset(g_keyDown, 0, sizeof g_keyDown);
    g_lastReleaseValid = false;
    const int screen = DefaultScreen(g_dpy);

    int attribs[] = { GLX_RGBA, GLX_DEPTH_SIZE, 24, GLX_DOUBLEBUFFER, None };
    XVisualInfo* vi = glXChooseVisual(g_dpy, screen, attribs);
    if (!vi) { fprintf(stderr, "glXChooseVisual failed\n"); return false; }

    Colormap cmap = XCreateColormap(g_dpy, RootWindow(g_dpy, vi->screen),
                                    vi->visual, AllocNone);
    XSetWindowAttributes swa{};
    swa.colormap = cmap;
    swa.event_mask = ExposureMask | KeyPressMask | KeyReleaseMask |
                     ButtonPressMask | ButtonReleaseMask | PointerMotionMask |
                     StructureNotifyMask | FocusChangeMask;
    g_win = XCreateWindow(g_dpy, RootWindow(g_dpy, vi->screen), 100, 100,
                          (unsigned)width, (unsigned)height, 0, vi->depth,
                          InputOutput, vi->visual,
                          CWColormap | CWEventMask, &swa);
    XStoreName(g_dpy, g_win, title ? title : "V2RT");
    g_width = width; g_height = height;

    // No PMinSize/PMaxSize lock: the window manager has to be able to resize
    // the window when F11 asks for fullscreen (the render target follows).

    g_wmDelete = XInternAtom(g_dpy, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(g_dpy, g_win, &g_wmDelete, 1);

    g_ctx = glXCreateContext(g_dpy, vi, nullptr, GL_TRUE);
    if (!g_ctx) { fprintf(stderr, "glXCreateContext failed\n"); return false; }
    glXMakeCurrent(g_dpy, g_win, g_ctx);
    windowSetSwapInterval(0);   // start with vsync off: the frame loop owns pacing
    if (!std::getenv("VOXELRT_HIDDEN_WINDOW")) XMapWindow(g_dpy, g_win);

    Pixmap empty = XCreatePixmap(g_dpy, g_win, 1, 1, 1);
    XColor black{};
    g_invisCursor = XCreatePixmapCursor(g_dpy, empty, empty, &black, &black, 0, 0);
    XFreePixmap(g_dpy, empty);
    XFlush(g_dpy);
    return true;
}

void windowDestroy() {
    if (g_dpy) {
        XUngrabPointer(g_dpy, CurrentTime);
        if (g_ctx) { glXMakeCurrent(g_dpy, None, nullptr); glXDestroyContext(g_dpy, g_ctx); }
        if (g_win) XDestroyWindow(g_dpy, g_win);
        XCloseDisplay(g_dpy);
        g_dpy = nullptr; g_win = 0; g_ctx = nullptr;
    }
}

bool windowShouldClose() { return g_shouldClose; }

void windowPollEvents(std::vector<WindowEvent>& out) {
    if (!g_dpy) return;
    while (XPending(g_dpy)) {
        XEvent ev;
        XNextEvent(g_dpy, &ev);
        switch (ev.type) {
            case KeyPress: {
                const unsigned kc = ev.xkey.keycode;
                if (g_detectableRepeat) {
                    // Repeated presses arrive while the key is already down.
                    // Skip them so one physical press produces one character
                    // (and no duplicate game action on a held hotkey).
                    if (kc < 256 && g_keyDown[kc]) break;
                    if (kc < 256) g_keyDown[kc] = true;
                } else if (g_lastReleaseValid && g_lastReleaseKey == kc &&
                           g_lastReleaseTime == ev.xkey.time) {
                    // Fallback when detectable auto-repeat is unavailable:
                    // drop a synthetic repeat press whose matching release
                    // was processed in an earlier poll.
                    g_lastReleaseValid = false;
                    break;
                }
                WindowEvent e;
                e.type = WindowEventType::KeyDown;
                e.key = (KeyId)XLookupKeysym(&ev.xkey, 0);
                char buf[32];
                KeySym ks2;
                const int len = XLookupString(&ev.xkey, buf, (int)sizeof(buf) - 1,
                                              &ks2, nullptr);
                if (len > 0) { buf[len] = 0; e.text.assign(buf, (size_t)len); }
                out.push_back(e);
                break;
            }
            case KeyRelease: {
                const unsigned kc = ev.xkey.keycode;
                if (g_detectableRepeat) {
                    if (kc < 256) {
                        if (!g_keyDown[kc]) break;   // stray release
                        g_keyDown[kc] = false;
                    }
                } else {
                    // Fallback: the synthetic auto-repeat release arrives
                    // right before a press with the same timestamp. Swallow
                    // both so the key stays down until it is really released.
                    if (XPending(g_dpy)) {
                        XEvent next;
                        XPeekEvent(g_dpy, &next);
                        if (next.type == KeyPress &&
                            next.xkey.time == ev.xkey.time &&
                            next.xkey.keycode == ev.xkey.keycode) {
                            XNextEvent(g_dpy, &next);
                            break;
                        }
                    }
                    g_lastReleaseValid = true;
                    g_lastReleaseKey = (unsigned char)kc;
                    g_lastReleaseTime = ev.xkey.time;
                }
                WindowEvent e;
                e.type = WindowEventType::KeyUp;
                e.key = (KeyId)XLookupKeysym(&ev.xkey, 0);
                out.push_back(e);
                break;
            }
            case ButtonPress:
            case ButtonRelease: {
                const bool down = ev.type == ButtonPress;
                if (ev.xbutton.button == Button4 || ev.xbutton.button == Button5) {
                    // The virtual wheel buttons send a press AND a release.
                    // Only the press is a notch: counting the release as well
                    // made every wheel click move the hotbar two slots and
                    // the Alt column two rows.
                    if (down) {
                        WindowEvent e;
                        e.type = WindowEventType::Wheel;
                        e.wheel = (ev.xbutton.button == Button4) ? 1 : -1;
                        e.mouseX = ev.xbutton.x;
                        e.mouseY = ev.xbutton.y;
                        out.push_back(e);
                    }
                    break;
                }
                WindowEvent e;
                e.type = down ? WindowEventType::MouseDown : WindowEventType::MouseUp;
                e.button = buttonIndex(ev.xbutton.button);
                e.mouseX = ev.xbutton.x;
                e.mouseY = ev.xbutton.y;
                out.push_back(e);
                break;
            }
            case MotionNotify: {
                WindowEvent e;
                e.type = WindowEventType::MouseMove;
                e.mouseX = ev.xmotion.x;
                e.mouseY = ev.xmotion.y;
                out.push_back(e);
                break;
            }
            case ConfigureNotify: {
                if (ev.xconfigure.window != g_win) break;
                const int w = ev.xconfigure.width;
                const int h = ev.xconfigure.height;
                if (w <= 0 || h <= 0) break;
                g_width = w; g_height = h;
                WindowEvent e;
                e.type = WindowEventType::Resize;
                e.width = w; e.height = h;
                out.push_back(e);
                break;
            }
            case FocusOut: {
                memset(g_keyDown, 0, sizeof g_keyDown);
                g_lastReleaseValid = false;
                WindowEvent e;
                e.type = WindowEventType::FocusLost;
                out.push_back(e);
                break;
            }
            case ClientMessage: {
                if ((Atom)ev.xclient.data.l[0] == g_wmDelete) {
                    g_shouldClose = true;
                    WindowEvent e;
                    e.type = WindowEventType::Close;
                    out.push_back(e);
                }
                break;
            }
            default: break;
        }
    }
}

void windowPresent() {
    if (g_dpy && g_win) glXSwapBuffers(g_dpy, g_win);
}

void windowSetSwapInterval(int interval) {
    if (interval < 0) interval = 0;
    if (g_dpy) {
        if (auto fn = (SwapIntervalEXT_t)glXGetProcAddressARB(
                (const GLubyte*)"glXSwapIntervalEXT")) {
            fn(g_dpy, g_win, interval);
            g_swapInterval = interval;
            return;
        }
        if (auto fn = (SwapIntervalMESA_t)glXGetProcAddressARB(
                (const GLubyte*)"glXSwapIntervalMESA")) {
            fn((unsigned int)interval);
            g_swapInterval = interval;
            return;
        }
        if (auto fn = (SwapIntervalSGI_t)glXGetProcAddressARB(
                (const GLubyte*)"glXSwapIntervalSGI")) {
            fn(interval);
            g_swapInterval = interval;
            return;
        }
    }
    // No swap control available: fall back to the driver default (often
    // vblank synced) and let the frame pacer do its best.
    g_swapInterval = -1;
}

int  windowWidth()  { return g_width; }
int  windowHeight() { return g_height; }
bool windowIsFullscreen() { return g_fullscreen; }

// F11: ask the window manager for fullscreen through EWMH. The WM resizes
// the window and the ConfigureNotify handler turns that into a render
// target resize, so nothing here has to know the screen geometry.
void windowSetFullscreen(bool on) {
    if (g_fullscreen == on || !g_dpy || !g_win) return;
    g_fullscreen = on;
    const Atom wmState = XInternAtom(g_dpy, "_NET_WM_STATE", False);
    const Atom fs      = XInternAtom(g_dpy, "_NET_WM_STATE_FULLSCREEN", False);
    XEvent ev{};
    ev.type = ClientMessage;
    ev.xclient.window = g_win;
    ev.xclient.message_type = wmState;
    ev.xclient.format = 32;
    ev.xclient.data.l[0] = on ? 1 : 0;   // _NET_WM_STATE_ADD / _NET_WM_STATE_REMOVE
    ev.xclient.data.l[1] = (long)fs;
    ev.xclient.data.l[2] = 0;
    ev.xclient.data.l[3] = 1;            // source indication: application
    XSendEvent(g_dpy, DefaultRootWindow(g_dpy), False,
               SubstructureNotifyMask | SubstructureRedirectMask, &ev);
    XFlush(g_dpy);
}

void windowGrabPointer(bool grab) {
    if (!g_dpy || !g_win) return;
    if (grab == g_grabbed) return;
    if (!grab) {
        XUngrabPointer(g_dpy, CurrentTime);
        XUndefineCursor(g_dpy, g_win);
        g_grabbed = false;
        return;
    }
    XDefineCursor(g_dpy, g_win, g_invisCursor);
    XGrabPointer(g_dpy, g_win, True,
                 PointerMotionMask | ButtonPressMask | ButtonReleaseMask,
                 GrabModeAsync, GrabModeAsync, g_win, g_invisCursor, CurrentTime);
    XWarpPointer(g_dpy, None, g_win, 0, 0, 0, 0, g_width / 2, g_height / 2);
    g_grabbed = true;
    XFlush(g_dpy);
}

bool windowPointerGrabbed() { return g_grabbed; }

void windowPointerDelta(float& dxOut, float& dyOut) {
    if (!g_dpy || !g_win) { dxOut = dyOut = 0.f; return; }
    Window root, child;
    int rx, ry, wx, wy;
    unsigned mask;
    XQueryPointer(g_dpy, g_win, &root, &child, &rx, &ry, &wx, &wy, &mask);
    dxOut = (float)(wx - g_width / 2);
    dyOut = (float)(wy - g_height / 2);
    if (wx != g_width / 2 || wy != g_height / 2)
        XWarpPointer(g_dpy, None, g_win, 0, 0, 0, 0, g_width / 2, g_height / 2);
}

void windowRecenterPointer() {
    if (!g_dpy || !g_win) return;
    XWarpPointer(g_dpy, None, g_win, 0, 0, 0, 0, g_width / 2, g_height / 2);
    XFlush(g_dpy);
}

void windowPointerPosition(int& x, int& y) {
    if (!g_dpy || !g_win) { x = y = -1; return; }
    Window root, child;
    int rx, ry, wx, wy;
    unsigned mask;
    XQueryPointer(g_dpy, g_win, &root, &child, &rx, &ry, &wx, &wy, &mask);
    x = wx; y = wy;
}

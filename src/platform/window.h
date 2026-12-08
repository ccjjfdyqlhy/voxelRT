#pragma once
// ---------------------------------------------------------------- window
// The window, the OpenGL context and the input.
//
// One interface, two backends:
//   src/platform/window_x11.cpp    Linux   (Xlib + GLX)
//   src/platform/window_win32.cpp  Windows (Win32 + WGL)
//
// The game loop only talks to this interface, it never sees X11 or Win32.
// The key events carry the neutral key ids (src/platform/keycodes.h), whose
// values are the X11 keysyms, so a binding means the same key on both
// platforms and config.cfg stays portable.

#include <string>
#include <vector>

#include "keycodes.h"

enum class WindowEventType {
    None,
    KeyDown,    // a key was pressed: key + the text it produced
    KeyUp,
    MouseMove,  // mouseX/mouseY are the position in the window
    MouseDown,  // button: 0 left, 1 middle, 2 right
    MouseUp,
    Wheel,      // +1 up, -1 down
    Resize,     // width/height
    Close,      // the user asked to close the window
    FocusLost,  // the window lost the focus: the held keys have to be released
};

struct WindowEvent {
    WindowEventType type = WindowEventType::None;
    KeyId         key  = 0;     // KeyDown / KeyUp
    std::string   text;         // KeyDown: the characters it produced (UTF-8)
    int mouseX = 0, mouseY = 0; // MouseMove / MouseDown / MouseUp
    int button  = 0;            // MouseDown / MouseUp
    int wheel   = 0;            // Wheel
    int width = 0, height = 0;  // Resize
};

// --- lifecycle -----------------------------------------------------------
// Creates the window and the GL context. Returns false when that fails (no
// display, no GL driver); the game then quits with a message.
bool windowCreate(const char* title, int width, int height);
void windowDestroy();
// True after the user closed the window.
bool windowShouldClose();

// --- per frame -----------------------------------------------------------
// Appends the events that happened since the last call.
void windowPollEvents(std::vector<WindowEvent>& out);
// Shows the frame that was rendered.
void windowPresent();
// 0 = no vsync, 1 = vsync on. The game paces itself, so this is off by
// default; the adaptive resolution asks for the display refresh rate.
void windowSetSwapInterval(int interval);

// --- geometry ------------------------------------------------------------
int  windowWidth();
int  windowHeight();
// F11: the borderless fullscreen mode. The window manager (Linux) or the
// monitor rectangle (Windows) decides the new size; the game follows with
// a Resize event.
void windowSetFullscreen(bool on);
bool windowIsFullscreen();

// --- pointer -------------------------------------------------------------
// Grabs the pointer: it is hidden and locked to the window centre, so the
// game can read a relative movement. Releasing gives it back to the user.
void windowGrabPointer(bool grab);
bool windowPointerGrabbed();
// The movement of the pointer since the last call, in pixels, relative to
// the window centre. The pointer is moved back to the centre, so every
// call measures a fresh delta.
void windowPointerDelta(float& dx, float& dy);
// The pointer position in window coordinates (the UI needs it).
void windowPointerPosition(int& x, int& y);
// Moves the pointer back to the centre of the window (after a resize the
// captured pointer would otherwise report a huge phantom movement).
void windowRecenterPointer();

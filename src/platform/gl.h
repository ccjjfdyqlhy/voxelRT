#pragma once
// The OpenGL headers.
//
// On Linux <GL/gl.h> is self-contained (Mesa). On Windows the SDK header is
// not: it declares the entry points with WINGDIAPI/APIENTRY, so <windows.h>
// has to come first - and with NOMINMAX, or the min/max macros break
// std::max in the vendored OptiX headers.

#include "platform.h"   // <windows.h> on Windows

#include <GL/gl.h>

#if defined(VOXELRT_OS_WINDOWS)
    // The Windows SDK ships OpenGL 1.1 only. The game needs three constants
    // from the newer core (1.2 / 1.4 / 1.5); the entry points themselves
    // (glGenBuffers and friends) are resolved by the window backend, because
    // opengl32.dll exports the 1.1 functions only.
    #ifndef GL_CLAMP_TO_EDGE
    #define GL_CLAMP_TO_EDGE 0x812F
    #endif
    #ifndef GL_STREAM_DRAW
    #define GL_STREAM_DRAW 0x88E0
    #endif
    #ifndef GL_PIXEL_UNPACK_BUFFER
    #define GL_PIXEL_UNPACK_BUFFER 0x88EC
    #endif
#endif

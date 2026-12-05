#pragma once
// The OpenGL headers.
//
// On Linux <GL/gl.h> is self-contained (Mesa). On Windows the SDK header is
// not: it declares the entry points with WINGDIAPI/APIENTRY, so <windows.h>
// has to come first - and with NOMINMAX, or the min/max macros break
// std::max in the vendored OptiX headers.

#include "platform.h"   // <windows.h> on Windows

#if defined(VOXELRT_OS_WINDOWS)

    // The extension prototypes are not wanted here: the window backend
    // resolves the entry points itself (see below), and a prototype of
    // <GL/glext.h> would clash with the wrappers.
    #ifdef GL_GLEXT_PROTOTYPES
    #undef GL_GLEXT_PROTOTYPES
    #endif
    #include <GL/gl.h>

    // The Windows SDK ships OpenGL 1.1 only. The game needs three constants
    // from the newer core (1.2 / 1.4 / 1.5) and the buffer objects of
    // OpenGL 1.5 - and opengl32.dll exports the 1.1 functions only, so the
    // window backend resolves the entry points through wglGetProcAddress
    // (see src/platform/window_win32.cpp).
    #ifndef GL_CLAMP_TO_EDGE
    #define GL_CLAMP_TO_EDGE 0x812F
    #endif
    #ifndef GL_STREAM_DRAW
    #define GL_STREAM_DRAW 0x88E0
    #endif
    #ifndef GL_PIXEL_UNPACK_BUFFER
    #define GL_PIXEL_UNPACK_BUFFER 0x88EC
    #endif
    #ifndef GLsizeiptr
    typedef ptrdiff_t GLsizeiptr;
    #endif
    #ifndef GLintptr
    typedef ptrdiff_t GLintptr;
    #endif

    // The buffer object types (OpenGL 1.5). A header that already knows
    // them (GL_VERSION_1_5) has its own typedefs.
    //
    // The form with the star is the one MSVC, clang and gcc all read as a
    // pointer; the Khronos spelling (APIENTRYP without the star) is an
    // MSVC extension and would declare a function type elsewhere.
    #if !defined(GL_VERSION_1_5)
    typedef void (APIENTRY *PFNGLGENBUFFERSPROC)(GLsizei n, GLuint* buffers);
    typedef void (APIENTRY *PFNGLBINDBUFFERPROC)(GLenum target, GLuint buffer);
    typedef void (APIENTRY *PFNGLBUFFERDATAPROC)(GLenum target, GLsizeiptr size,
                                                  const void* data, GLenum usage);
    typedef void (APIENTRY *PFNGLBUFFERSUBDATAPROC)(GLenum target, GLintptr offset,
                                                     GLsizeiptr size, const void* data);
    #endif

    // The resolved entry points; they stay null until the GL context exists.
    extern PFNGLGENBUFFERSPROC    plGlGenBuffers;
    extern PFNGLBINDBUFFERPROC    plGlBindBuffer;
    extern PFNGLBUFFERDATAPROC    plGlBufferData;
    extern PFNGLBUFFERSUBDATAPROC plGlBufferSubData;

    // The game calls them by their usual names, so the wrappers keep the
    // call sites free of platform code. A missing entry point (a driver
    // without the extension) simply does nothing.
    inline void glGenBuffers(GLsizei n, GLuint* buffers) {
        if (plGlGenBuffers) plGlGenBuffers(n, buffers);
    }
    inline void glBindBuffer(GLenum target, GLuint buffer) {
        if (plGlBindBuffer) plGlBindBuffer(target, buffer);
    }
    inline void glBufferData(GLenum target, GLsizeiptr size, const void* data, GLenum usage) {
        if (plGlBufferData) plGlBufferData(target, size, data, usage);
    }
    inline void glBufferSubData(GLenum target, GLintptr offset, GLsizeiptr size, const void* data) {
        if (plGlBufferSubData) plGlBufferSubData(target, offset, size, data);
    }

#else

    #include <GL/gl.h>

#endif

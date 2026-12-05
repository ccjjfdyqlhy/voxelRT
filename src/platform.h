#pragma once
// ---------------------------------------------------------------- platform
// The first slice of the cross-platform layer (see docs/windows-port.md).
//
// This header only holds OS detection and the small primitives that the
// game code needs everywhere. The window / GL / input interface lives in
// src/platform/ once the Win32 backend lands; keeping these helpers inline
// means no extra translation unit and every existing target keeps its
// source list.
//
// Rules for this file:
//   * header-only, no global state;
//   * both branches must stay warning-clean (POSIX and Win32);
//   * it must be safe to include from CUDA host code (.cu) - NOMINMAX and
//     WIN32_LEAN_AND_MEAN are set before <windows.h>.

#if defined(_WIN32)
    #define VOXELRT_OS_WINDOWS 1
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <direct.h>
    #include <process.h>
#else
    #define VOXELRT_OS_POSIX 1
    #include <unistd.h>
    #include <sys/stat.h>
    #include <strings.h>     // strcasecmp
#endif

#include <cerrno>
#include <cstdlib>  // setenv (POSIX) / _putenv_s (Win32)
#include <cstring>   // _stricmp (Win32) / strcasecmp's C declarations
#include <ctime>
#include <string>

// Directory separator of the host OS. Code may keep using '/' (Win32
// accepts it); this is for code that has to build a path from parts.
#if defined(VOXELRT_OS_WINDOWS)
    constexpr char PLAT_PATH_SEP = '\\';
#else
    constexpr char PLAT_PATH_SEP = '/';
#endif

// Absolute path of the running executable. Empty when it cannot be queried.
inline std::string platExecutablePath() {
#if defined(VOXELRT_OS_WINDOWS)
    char buf[4096];
    const DWORD n = GetModuleFileNameA(nullptr, buf, (DWORD)sizeof(buf));
    if (n == 0 || n >= sizeof(buf)) return std::string();
    return std::string(buf, (size_t)n);
#else
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return std::string();
    return std::string(buf, (size_t)n);
#endif
}

// Directory that contains the executable ("." when unknown). The PTX next
// to the binary is found relative to this.
inline std::string platExecutableDir() {
    const std::string exe = platExecutablePath();
    if (exe.empty()) return std::string(".");
    const size_t s = exe.find_last_of("/\\");
    return s == std::string::npos ? std::string(".") : exe.substr(0, s);
}

// localtime_r / localtime_s wrapper.
inline bool platLocalTime(std::time_t t, std::tm& out) {
#if defined(VOXELRT_OS_WINDOWS)
    return localtime_s(&out, &t) == 0;
#else
    return localtime_r(&t, &out) != nullptr;
#endif
}

// Case-insensitive ASCII compare (file extensions, config keys).
inline bool platCaseInsensitiveEqual(const char* a, const char* b) {
#if defined(VOXELRT_OS_WINDOWS)
    return _stricmp(a, b) == 0;
#else
    return strcasecmp(a, b) == 0;
#endif
}

// Current process id (used in the save-file temp names).
inline long platPid() {
#if defined(VOXELRT_OS_WINDOWS)
    return (long)_getpid();
#else
    return (long)getpid();
#endif
}

// Create one directory. True when it exists afterwards.
inline bool platMkdir(const char* path) {
#if defined(VOXELRT_OS_WINDOWS)
    return _mkdir(path) == 0 || errno == EEXIST;
#else
    return mkdir(path, 0755) == 0 || errno == EEXIST;
#endif
}

// Set an environment variable for this process (setenv semantics: the value
// replaces an existing one).
inline bool platSetEnv(const char* name, const char* value) {
#if defined(VOXELRT_OS_WINDOWS)
    return _putenv_s(name, value ? value : "") == 0;
#else
    return setenv(name, value ? value : "", 1) == 0;
#endif
}

// The directory for temporary files ("/tmp" on POSIX, %TEMP% on Windows).
inline std::string platTempDir() {
#if defined(VOXELRT_OS_WINDOWS)
    char buf[MAX_PATH + 1] = {};
    const DWORD n = GetTempPathA((DWORD)sizeof(buf) - 1, buf);
    if (n == 0 || n >= sizeof(buf)) return std::string("C:\\Windows\\Temp");
    std::string dir(buf, (size_t)n);
    while (!dir.empty() && (dir.back() == '\\' || dir.back() == '/')) dir.pop_back();
    return dir;
#else
    return std::string("/tmp");
#endif
}

// Create a fresh temporary directory and return its path (empty when it
// could not be created). The name carries the process id and a counter, so
// two processes never pick the same one.
inline std::string platMakeTempDir(const char* prefix) {
    static int counter = 0;
    for (int attempt = 0; attempt < 64; ++attempt) {
        const std::string dir = platTempDir() + "/" + prefix + "-" +
                                std::to_string(platPid()) + "-" +
                                std::to_string(counter++);
        if (platMkdir(dir.c_str())) return dir;
    }
    return std::string();
}

inline void platSleepMs(int ms) {
#if defined(VOXELRT_OS_WINDOWS)
    Sleep((DWORD)(ms < 0 ? 0 : ms));
#else
    usleep((useconds_t)(ms < 0 ? 0 : ms) * 1000);
#endif
}

#pragma once
// The mock of <direct.h>: only _mkdir and _getpid are used by the project.
#include <cerrno>
#include <sys/stat.h>
inline int _mkdir(const char* path) { return mkdir(path, 0755); }

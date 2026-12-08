#pragma once
// The mock of <process.h>: the project only needs _getpid (in platform.h).
inline int _getpid() { return 42; }

# Windows / NVIDIA port

Branch: `windows-port`. Target: the same game, built with MSVC (or clang-cl)
+ CUDA + OptiX on Windows 10/11 with an NVIDIA GPU. The renderer is already
CUDA/OptiX; the port is mostly the **platform shell** around it (window,
input, files, GPU info) and the build system.

Linux must stay green on every commit in this branch. Everything below is
ordered so the headless tools can be ported and tested before the window
layer exists.

## What is platform-specific today

| area | where | Linux mechanism | Windows plan |
|---|---|---|---|
| window + GL context | `src/main.cpp` (`createWindowGL`, `processEvents`, `pollMouse`) | Xlib + GLX | Win32 + WGL (`wglCreateContextAttribsARB`) |
| fullscreen / resize | `src/main.cpp` | EWMH `_NET_WM_STATE_FULLSCREEN`, `ConfigureNotify` | borderless `WS_POPUP` over the monitor, `WM_SIZE` |
| pointer capture / hide / recentre | `src/main.cpp` | `XGrabPointer`, invisible cursor pixmap, `XWarpPointer` | `ClipCursor`, `ShowCursor(FALSE)` / `SetCursor(nullptr)`, `SetCursorPos` |
| display refresh (UNLIMITED frame budget) | `src/main.cpp` | XRandR | `EnumDisplaySettings` / DXGI |
| keysyms + key bindings | `src/config.cpp`, `src/console.cpp`, `src/mapui.cpp`, `src/ui_options.cpp`, `src/ui_scenes.cpp` | X11 keysyms, `XKeysymToString` | neutral `KEY_*` ids (values kept equal to X11 keysyms), Win32 VK → id table |
| text input | `XLookupString` in `processEvents` | X11 | `WM_CHAR` (UTF-16 → UTF-8), later IME |
| clipboard / drag-drop | not used | – | – |
| files + dirs | `src/savegame.cpp`, `src/textures.cpp`, `src/voxelshot.cpp` | `dirent.h`, `stat`, `mkdir`, `rename`, `unlink` | `std::filesystem` + `std::error_code` |
| process id | `src/savegame.cpp` | `getpid` | `GetCurrentProcessId` |
| executable path (PTX lookup) | `src/rt_optix.cpp`, `src/rt3/rt3_backend.cu`, `src/rt3/rt3_bench.cpp` | `readlink("/proc/self/exe")` | `GetModuleFileNameA` |
| NVML (Infra tab) | `src/hwinfo.cpp` | `dlopen("libnvidia-ml.so.1")` | `LoadLibraryA("nvml.dll")` |
| RAM info | `src/hwinfo.cpp` | `/proc/meminfo`, `/proc/self/status` | `GlobalMemoryStatusEx`, NVML process query |
| `localtime_r` | `src/main.cpp` (screenshot names) | POSIX | `localtime_s` |
| `strcasecmp` | `src/textures.cpp` | POSIX | `_stricmp` |
| `system("mkdir -p screenshots")` | `src/main.cpp` | shell | `std::filesystem::create_directories` |
| fork/wait tests | `src/rt3/rt3_*_test.cpp` | `fork` + `waitpid` | POSIX-only tests (skip on Windows) or `CreateProcess` |
| build | `CMakeLists.txt`, `tools/build.sh` | g++-11, `-march=native`, X11/GL/dl/Xrandr, `libnvoptix.so.1`, vendored `libgmp.a` | MSVC/clang-cl, `/O2` + `/arch:AVX2`, `opengl32`, no `nvoptix` import lib (loaded by `optix_stubs.h`), GMP decision below |

CUDA kernels themselves (`src/renderer.cu`, `src/rt3/*.cu`, `*.cuh`) use no
POSIX API except the host-side `readlink` in `rt3_backend.cu`; they should
compile with nvcc on Windows unchanged.

## Target architecture

Introduce a thin platform layer rather than sprinkling `#ifdef _WIN32`
through the game:

    src/platform.h              // OS detect + small portable helpers (this commit)
    src/platform/window.h       // window/GL/input interface (M2)
    src/platform/window_x11.cpp
    src/platform/window_win32.cpp
    src/platform/keycodes.h     // neutral key ids + VK mapping (M2)

`main.cpp` keeps owning the game loop, but calls `windowPollEvents()`,
`windowPresent()`, `windowSetFullscreen()`, etc. The event struct carries
the neutral key id, UTF-8 text, mouse delta/buttons/wheel, resize and close.

### Key ids

`config.cfg` already stores raw X11 keysym integers (`bind[...]`). To avoid a
save/config migration, define `KEY_*` constants with the **same values** as
the X11 keysyms and keep them as the storage format. The X11 backend passes
keysyms through; the Win32 backend maps `WM_KEYDOWN`/`WM_KEYUP` VK codes to
those ids (letters, digits, arrows, F1..F12, Shift/Ctrl/Alt, Space, Enter,
Backspace, Delete, Tab, Escape, ...). `XKeysymToString` in the keybind UI is
replaced by a platform `keyName(id)` table.

## Milestones

### M0 - groundwork (this commit)

* `src/platform.h`: OS macros + portable helpers (`platExecutablePath`,
  `platExecutableDir`, `platLocalTime`, `platCaseInsensitiveEqual`,
  `platPid`, `platMkdir`, `platSleepMs`). Implemented for POSIX and Win32.
* Migrate the low-risk call sites: PTX lookup, screenshot time, PPM
  extension compare, save file temp names.
* CMake: platform-aware OptiX/GMP/link/flags branches; Windows configure no
  longer trips over `-march=native`, `libnvoptix.so.1`, X11 or Xrandr.
* This document.

Linux build and headless tests must pass unchanged.

### M1 - headless Windows build

Goal: `voxeltest`, `voxelshot`, `voxelregress`, `voxelbench` build and run
with MSVC + CUDA, no window.

* Replace `dirent`/`stat`/`mkdir`/`rename`/`unlink` with `std::filesystem`.
* `hwinfo.cpp`: `LoadLibrary`/`GetProcAddress` for `nvml.dll`; RAM via
  `GlobalMemoryStatusEx`.
* Decide GMP (see below) so `main.cpp` links; or gate the HUD coordinate
  readout behind a portable 128-bit fallback for the headless tools.
* Add `tools/build-win.ps1` / a CMake preset; `/utf-8`, `NOMINMAX`,
  `WIN32_LEAN_AND_MEAN`.
* Verify OptiX PTX is found next to the .exe (`platExecutableDir`).

### M2 - window, input, GL (playable)

* `platform/window.h` + Win32/WGL backend:
  * register window class, `WS_OVERLAPPEDWINDOW`, OpenGL pixel format,
    `wglCreateContextAttribsARB` (3.3 core or compatibility as needed),
    `wglSwapIntervalEXT` for vsync.
  * `WM_KEYDOWN/UP` → key ids, `WM_CHAR` → UTF-8 text, `WM_MOUSEMOVE` with
    `ClipCursor` recentre, buttons + wheel, `WM_SIZE`, `WM_CLOSE`.
  * fullscreen: borderless `WS_POPUP` on the monitor rect; remember the
    windowed rect for F11. Avoid exclusive display-mode switches for v1
    (alt-tab and multi-monitor are safer).
  * display refresh via `EnumDisplaySettings` for the adaptive controller.
* Move the X11 code from `main.cpp` into `window_x11.cpp` behind the same
  interface, so both platforms share one game loop.
* Replace `XKeysymToString` and XK constants in UI/console/map/config.
* Port the screenshot path (`glReadPixels` + file writing is portable).

### M3 - OptiX/CUDA verification

* Build the OptiX PTX with nvcc on Windows; confirm `optix_stubs.h` loads
  `nvoptix_7.dll` from the driver (no link-time dependency).
* Validate DDA/OptiX backends, GPU split mode, interop (`cudaGraphicsGLRegisterBuffer`)
  with WGL.
* Re-tune `-march`/`/arch` and CUDA arch list; add `86`/`89` as needed.

### M4 - polish / packaging

* Per-monitor DPI awareness; decide whether UI is DPI-scaled or 1:1.
* IME text input for scene names.
* Save location: keep portable `saves/` next to the exe for v1, optional
  `%LOCALAPPDATA%\voxelRT2` later.
* Crash/error dialogs, driver-version check, VC++ runtime, zip layout.

## Build decisions

### GMP

`main.cpp` uses GMP (`mpf_t`) for the exact absolute-coordinate HUD. The
vendored `third_party/gmp/lib/libgmp.a` is a Linux archive and cannot be
linked by MSVC. Options, in order of preference:

1. Ship a Windows `gmp.lib` import library + `gmp-10.dll` (MSYS2/vcpkg
   build), keeping the existing code.
2. Replace the HUD path with a header-only bignum (Boost.Multiprecision) or
   a small custom fixed-point formatter; removes the LGPL dependency too.
3. Compile the HUD readout only for Linux and use double formatting on
   Windows (loses exactness at extreme coordinates).

M1 must pick one before `main.cpp` can link.

### OptiX

On Linux CMake links `libnvoptix.so.1`. On Windows the vendored
`optix_stubs.h` loads `nvoptix_7.dll` at runtime, so nothing is linked;
CMake skips the library search on `WIN32`.

### Toolchain

* MSVC 2022 + CUDA 12.x, or clang-cl with the same CUDA toolkit.
* `CMAKE_CUDA_ARCHITECTURES` default 75 (RTX 20 series) is kept; add newer
  architectures for release builds.
* The Linux script `tools/build.sh` stays POSIX; Windows gets a PowerShell
  script or CMake preset instead.

## Risks / open questions

* **Keybinds in config.cfg** are X11 keysyms. The neutral-id plan preserves
  them, but every `XK_*` use must be audited (config defaults, console,
  map, scenes, options labels).
* **HiDPI**: the renderer and UI work in framebuffer pixels; per-monitor DPI
  changes at runtime need a resize + UI re-layout pass (already supported by
  the F11 work).
* **Pointer capture**: `ClipCursor` + `SetCursorPos` must not fight the
  UI overlays (pause/options/map/console release the capture).
* **Fullscreen**: borderless is not exclusive; some users expect a mode
  switch. Start borderless, add exclusive later if needed.
* **Path handling**: the code uses `/` in paths, which Win32 accepts; keep
  it, but use `std::filesystem` for joins where practical. Non-ASCII install
  paths require the `W` APIs eventually.
* **Tests**: `rt3_*_test.cpp` use `fork`/`waitpid`; skip them on Windows
  until ported, and keep the headless render/water/entity tests in CI.

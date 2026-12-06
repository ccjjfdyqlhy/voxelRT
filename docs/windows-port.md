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

### M0 - groundwork (done)

* `src/platform.h`: OS macros + portable helpers (`platExecutablePath`,
  `platExecutableDir`, `platLocalTime`, `platCaseInsensitiveEqual`,
  `platPid`, `platMkdir`, `platSleepMs`). Implemented for POSIX and Win32.
* Migrate the low-risk call sites: PTX lookup, screenshot time, PPM
  extension compare, save file temp names.
* CMake: platform-aware OptiX/GMP/link/flags branches; Windows configure no
  longer trips over `-march=native`, `libnvoptix.so.1`, X11 or Xrandr.
* This document.

Linux build and headless tests must pass unchanged.

### M1 - headless Windows build (done)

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

What landed:

* `src/savegame.cpp`, `src/textures.cpp`, `src/voxelshot.cpp` use
  `std::filesystem` (with `std::error_code`, never exceptions).
* `src/hwinfo.cpp` loads `nvml.dll` with `LoadLibrary`/`GetProcAddress`,
  reads the RAM with `GlobalMemoryStatusEx` and the process' own resident
  set with `GetProcessMemoryInfo`.
* **GMP is gone**: the HUD readout formats the int64 block coordinate and
  the fractional offset itself (`formatAbsCoord` in `src/main.cpp`), which is
  exact and needs no bignum library. That also drops the LGPL-3.0 obligation
  from the binary and removes the missing-Windows-build problem.
* `tools/build-win.ps1` drives the build (VS dev shell + CMake + Ninja),
  `tools/win-sync.sh` pushes the working tree to the Windows box.
* The CUDA runtime DLL is copied next to the executables, otherwise the
  loader does not find `cudart64_*.dll` and the programs do not start.

### M1.5 - the platform layer (window, GL, input) (done, verified on Windows)

The X11 code moved out of `src/main.cpp` into the platform layer, so the
game loop talks to one interface on both platforms:

    src/platform/window.h          the interface (events, pointer, fullscreen)
    src/platform/window_x11.cpp    the Linux backend (Xlib + GLX)
    src/platform/window_win32.cpp  the Windows backend (Win32 + WGL)
    src/platform/keycodes.h        neutral key ids (values == X11 keysyms)
    src/platform/gl.h              the OpenGL headers + the entry points
                                   beyond OpenGL 1.1 (Windows resolves them
                                   through wglGetProcAddress)

The key ids keep the X11 keysym values, so `config.cfg` needs no migration.
The Win32 backend now runs on real hardware: the window opens, the game
renders into it and the HUD, the minimap and the hotbar all come up. What
the first run on a Windows box showed is in M3 below.

### M2 - window, input, GL (playable) - done on a real Windows machine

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

### M2.5 - the v2sl save library on Windows (done)

`python3 -m v2sl.selftest` runs on Windows. Two things were needed:

* `verify_format.cpp` used `dirent.h`, which MSVC does not have. It now
  walks the scene directory with `std::filesystem`, the same way
  `src/savegame.cpp` does.
* The self-test copies a scene into a temp directory and deletes it again.
  On Windows an open file cannot be deleted, so the `Scene` has to release
  its set-file handles first - that is what `Scene.close()` is for.
  `reload()` closes them too, because the game replaces the set files.

The save format itself is platform independent. A save written by the
Windows build reads back identically under the Linux Python reader and the
Linux C++ verifier (thousands of voxels compared, no mismatch), and an
edit appended on Linux is seen by the game's own reader on Windows.

### M3 - OptiX/CUDA verification (the DDA path is verified)

* Build the OptiX PTX with nvcc on Windows; confirm `optix_stubs.h` loads
  `nvoptix_7.dll` from the driver (no link-time dependency).
* Validate DDA/OptiX backends, GPU split mode, interop (`cudaGraphicsGLRegisterBuffer`)
  with WGL.
* Re-tune `-march`/`/arch` and CUDA arch list; add `86`/`89` as needed.

What a real Windows box showed (MSVC 14.44, CUDA 13.0, RTX 5070 Laptop):

* The whole tree builds: `voxelrt`, `voxelshot` and every test binary.
* The game starts and renders. The startup log reports
  `renderer: backend CUDA DDA, 1 GPU(s)`,
  `display: GL renderer NVIDIA GeForce RTX 5070 Laptop GPU/PCIe/SSE2` and
  `display: CUDA/GL interop enabled` - so the WGL context and the CUDA/GL
  interop both work on the Win32 backend.
* No link-time dependency on the driver: neither `voxelrt.exe` nor
  `voxelshot.exe` imports `nvoptix_7.dll` or `cudart`; both are resolved
  at run time. `rt_optix_kernels.ptx` is built by the `voxelrt_optix_ptx`
  target and lands next to the executables.
* The CUDA arch list was `89` for this machine. The RTX 5070 is `sm_120`,
  so the shipped `89` runs the kernels through the PTX JIT - it works, but
  the native arch should be added for release builds.

Still to verify on real hardware:

* The OptiX backend itself (the DDA path is the one that ran).
* Fullscreen (F11) on the real monitor, and the multi-monitor behaviour.
* Pointer capture while an overlay is open.

### M4 - polish / packaging

* Per-monitor DPI awareness; decide whether UI is DPI-scaled or 1:1.
* IME text input for scene names.
* Save location: keep portable `saves/` next to the exe for v1, optional
  `%LOCALAPPDATA%\voxelRT2` later.
* Crash/error dialogs, driver-version check, VC++ runtime, zip layout.

## Build decisions

### GMP - settled: not used any more

`main.cpp` used GMP (`mpf_t`) for the exact absolute-coordinate HUD. The
vendored `third_party/gmp/lib/libgmp.a` was a Linux archive and could not be
linked by MSVC.

The HUD now formats the coordinate itself: the block coordinate stays an
exact int64 and only the fractional part is rounded (two decimals). That is
option 2 above - a small custom formatter - and it removes the LGPL
dependency from the binary as well. `third_party/gmp/` is gone.

### OptiX

On Linux CMake links `libnvoptix.so.1`. On Windows there is no link-time
dependency at all: the runtime comes from the driver and is loaded at
runtime.

The vendored `optix_stubs.h` (OptiX 9.0.0) still looks for the **old**
`nvoptix.dll`; the drivers of the last years ship the OptiX 7 runtime as
`nvoptix_7.dll`. `src/rt_optix.cpp` therefore loads the DLL itself on
Windows (`nvoptix_7.dll`, with `nvoptix.dll` as the fallback) and fills the
function table the way the stub does. Without that the OptiX backend would
report "driver too old" on every current driver.

### Toolchain

* MSVC 2022 + CUDA 12.x, or clang-cl with the same CUDA toolkit.
* `CMAKE_CUDA_ARCHITECTURES` default 75 (RTX 20 series) is kept; add newer
  architectures for release builds.
* The Linux script `tools/build.sh` stays POSIX; Windows gets a PowerShell
  script or CMake preset instead.

## Risks / open questions

* **Keybinds in config.cfg** are X11 keysyms. The neutral-id plan preserves
  them: `src/platform/keycodes.h` defines the `KEY_*` ids with the same
  values, and every `XK_*` use outside `src/main.cpp` was replaced. The
  remaining `XK_*` uses are in `src/main.cpp` only (the X11 event loop is
  gone; the file uses `KEY_*` now as well).
* **HiDPI**: the renderer and UI work in framebuffer pixels; per-monitor DPI
  changes at runtime need a resize + UI re-layout pass (already supported by
  the F11 work).
* **Pointer capture**: `ClipCursor` + `SetCursorPos` must not fight the
  UI overlays (pause/options/map/console release the capture). The game
  grabs the pointer on the first frame now - before the port the state said
  "grabbed" while nothing was grabbed, so the cursor stayed visible until
  the first overlay was closed. Both platforms behave the same now.
* **Fullscreen**: borderless is not exclusive; some users expect a mode
  switch. Start borderless, add exclusive later if needed.
* **Path handling**: the code uses `/` in paths, which Win32 accepts; keep
  it, but use `std::filesystem` for joins where practical. Non-ASCII install
  paths require the `W` APIs eventually.
* **Tests**: `rt3_*_test.cpp` use `fork`/`waitpid`; they are skipped on
  Windows until ported (the CMake guards them). The headless
  render/water/entity tests run there.
* **The Win32 window backend has run on real hardware**: it was written
  against a cross compiler (`zig c++ -target x86_64-windows-gnu`), which
  caught the API mistakes, and it has since been built with MSVC and run on
  a Windows box (see M3). The parts that still need a real monitor are the
  fullscreen switch and the pointer capture with an overlay open.

cmake_minimum_required(VERSION 3.18)
# Set the default before project(): CUDA compiler detection otherwise caches
# nvcc's legacy sm_52 default and the old post-project fallback never runs.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "CUDA architectures")
endif()
project(voxelRT2 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# ------------------------------------------------------------- platform
# Linux is the reference platform. The Windows/NVIDIA port is in progress;
# see docs/windows-port.md for the inventory and the milestone plan.
if(WIN32)
    set(VOXELRT_PLATFORM "windows")
    add_compile_definitions(VOXELRT_PLATFORM_WINDOWS=1)
    message(STATUS "Windows target: port in progress (see docs/windows-port.md)")
elseif(APPLE)
    set(VOXELRT_PLATFORM "macos")
    add_compile_definitions(VOXELRT_PLATFORM_MACOS=1)
else()
    set(VOXELRT_PLATFORM "linux")
    add_compile_definitions(VOXELRT_PLATFORM_LINUX=1)
endif()

# Extra defines for the standalone nvcc calls (the PTX builds). They do not
# go through a target, so they need the Windows hygiene macros explicitly.
set(VOXELRT_WIN32_DEFINES "")
if(WIN32)
    set(VOXELRT_WIN32_DEFINES -DNOMINMAX -DWIN32_LEAN_AND_MEAN)
endif()

# Optimisation flags. MSVC rejects the GNU flags; nvcc keeps its own set.
if(MSVC)
    set(VOXELRT_CXX_O3     $<$<COMPILE_LANGUAGE:CXX>:/O2>)
    set(VOXELRT_CXX_O2     $<$<COMPILE_LANGUAGE:CXX>:/O2>)
    set(VOXELRT_CXX_NATIVE $<$<COMPILE_LANGUAGE:CXX>:/O2 /arch:AVX2>)
else()
    set(VOXELRT_CXX_O3     $<$<COMPILE_LANGUAGE:CXX>:-O3>)
    set(VOXELRT_CXX_O2     $<$<COMPILE_LANGUAGE:CXX>:-O2>)
    set(VOXELRT_CXX_NATIVE $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native>)
endif()
set(VOXELRT_CUDA_OPT $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)

# Compiler warnings. The project's own code is expected to stay clean; the
# third-party OptiX/GMP headers are included as normal headers, so a warning
# coming from them is a signal to wrap that include in -isystem rather than to
# silence the whole target.
if(MSVC)
    # NOMINMAX: <windows.h> would otherwise define min/max as macros, which
    # breaks std::max in the vendored OptiX headers.
    # WIN32_LEAN_AND_MEAN: keeps the huge winsock/ole headers out.
    # _CRT_SECURE_NO_WARNINGS: the code uses the portable fopen/sscanf.
    # /utf-8: the source files are UTF-8 (the UI text is Chinese).
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W3>)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
else()
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
endif()

if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# PNG decoding for the main-menu slideshow. libpng is a system dependency
# (zlib comes with it). On Windows it is optional: without it the slideshow
# degrades to a no-op and the headless tools still build.
if(WIN32)
    find_package(PNG QUIET)
    if(PNG_FOUND)
        message(STATUS "PNG: found - the main-menu slideshow works")
        set(VOXELRT_SLIDESHOW_SOURCES src/slideshow.cpp)
    else()
        message(WARNING "libpng not found - the PNG slideshow is disabled (VOXELRT_NO_SLIDESHOW)")
        set(VOXELRT_SLIDESHOW_SOURCES "")
    endif()
else()
    find_package(PNG REQUIRED)
    set(VOXELRT_SLIDESHOW_SOURCES src/slideshow.cpp)
endif()

# ------------------------------------------------------------- OptiX (HW RT)
# RT Cores path: the OptiX headers are vendored in third_party/optix/include
# (official NVIDIA/optix-dev), and the runtime is the NVIDIA driver's
# libnvoptix.so (dlopen'd by optix_stubs.h, nothing else to install).
set(OPTIX_INCLUDE_DIR ${CMAKE_SOURCE_DIR}/third_party/optix/include)
if(NOT EXISTS "${OPTIX_INCLUDE_DIR}/optix.h")
    message(FATAL_ERROR
        "OptiX headers not found in ${OPTIX_INCLUDE_DIR}.\n"
        "Initialize the vendored submodule: git submodule update --init --recursive third_party/optix")
endif()
if(WIN32)
    # optix_stubs.h loads nvoptix_7.dll from the driver at runtime; there is
    # no import library to link on Windows.
    set(NVOPTIX_LIBRARY "")
else()
    find_library(NVOPTIX_LIBRARY NAMES nvoptix.so.1 libnvoptix.so.1
        PATHS /usr/lib/x86_64-linux-gnu /usr/lib /usr/lib64 /usr/local/lib)
    if(NOT NVOPTIX_LIBRARY)
        message(WARNING "libnvoptix not found - hardware ray tracing (OptiX) disabled")
    endif()
endif()

# ------------------------------------------------- third-party notices header
# src/third_party_notices.h is generated from THIRD_PARTY_NOTICES.md so the
# in-game LEGAL tab cannot drift from the file that ships with the source.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_custom_command(
        OUTPUT ${CMAKE_SOURCE_DIR}/src/third_party_notices.h
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/gen_notices.py
        DEPENDS ${CMAKE_SOURCE_DIR}/THIRD_PARTY_NOTICES.md
                ${CMAKE_SOURCE_DIR}/tools/gen_notices.py
        COMMENT "Generating src/third_party_notices.h from THIRD_PARTY_NOTICES.md"
        VERBATIM)
    add_custom_target(notices_header ALL
        DEPENDS ${CMAKE_SOURCE_DIR}/src/third_party_notices.h)
endif()

# ------------------------------------------------------------- GMP
# The game does not use GMP any more: the absolute coordinate readout in the
# HUD (src/main.cpp) formats the int64 block coordinate and the fractional
# offset itself, which is exact and needs no bignum library. That also drops
# the LGPL-3.0 obligation (and the missing Windows build of libgmp) from
# the binary - see THIRD_PARTY_NOTICES.md.
set(GMP_INCLUDE_DIR "")
set(GMP_LIBS "")

# PTX for the OptiX device programs. Must be compiled standalone (the main
# renderer.cu is built as a CUDA runtime object; OptiX loads its kernels from
# PTX through optixModuleCreateFromPTX). The first requested arch is used.
list(GET CMAKE_CUDA_ARCHITECTURES 0 OPTIX_ARCH)
string(REGEX REPLACE "-(real|virtual)$" "" OPTIX_ARCH "${OPTIX_ARCH}")
if(OPTIX_ARCH STREQUAL "native")
    set(OPTIX_ARCH 75) # portable RT-program PTX; CUDA objects still use native
endif()
if(CMAKE_CUDA_HOST_COMPILER)
    set(OPTIX_HOST_ARG -ccbin=${CMAKE_CUDA_HOST_COMPILER})
endif()
set(OPTIX_PTX ${CMAKE_CURRENT_BINARY_DIR}/rt_optix_kernels.ptx)
add_custom_command(
    OUTPUT ${OPTIX_PTX}
    COMMAND ${CMAKE_CUDA_COMPILER} -ptx -O3 --use_fast_math
        -arch=compute_${OPTIX_ARCH}
        ${OPTIX_HOST_ARG}
        ${VOXELRT_WIN32_DEFINES}
        -I${CMAKE_SOURCE_DIR}/src -I${OPTIX_INCLUDE_DIR}
        ${CMAKE_SOURCE_DIR}/src/rt_optix_kernels.cu -o ${OPTIX_PTX}
    # The PTX embeds sizeof(RtParams) (and the CamParams layout inside it),
    # so ANY header that changes those layouts has to rebuild it: a stale PTX
    # launches with a launch-parameter size the device does not expect and
    # OptiX fails with 7001 (Invalid value). rt_api.h defines RtParams,
    # core_types.h defines the float3/vector types it embeds, atmo.h and
    # water.h define the parameter structs CamParams carries.
    DEPENDS ${CMAKE_SOURCE_DIR}/src/rt_optix_kernels.cu
            ${CMAKE_SOURCE_DIR}/src/render_device.cuh
            ${CMAKE_SOURCE_DIR}/src/renderer.h
            ${CMAKE_SOURCE_DIR}/src/rt_api.h
            ${CMAKE_SOURCE_DIR}/src/core_types.h
            ${CMAKE_SOURCE_DIR}/src/atmo.h
            ${CMAKE_SOURCE_DIR}/src/water.h
            ${CMAKE_SOURCE_DIR}/src/backend.h
    COMMENT "Compiling OptiX device kernels to PTX"
    VERBATIM)
add_custom_target(voxelrt_optix_ptx ALL DEPENDS ${OPTIX_PTX})

# The shared CPU world core. Every renderer and test target links this
# instead of listing the same six sources: adding a file to the core means
# editing exactly one place.
add_library(voxel_core STATIC
    src/materials.cpp
    src/world.cpp
    src/terrain_pool.cpp
    src/vol_entities.cpp
    src/terrain.cpp
    src/savegame.cpp
    src/textures.cpp
    src/mesh.cpp
    src/physics/solver.cpp)
target_include_directories(voxel_core PUBLIC src ${OPTIX_INCLUDE_DIR})
target_link_libraries(voxel_core PUBLIC CUDA::cudart Threads::Threads)
target_compile_options(voxel_core PRIVATE ${VOXELRT_CXX_O3})

# The window / OpenGL / input backend of the platform layer: the X11 one on
# Linux, the Win32 one on Windows.
if(WIN32)
    set(VOXELRT_WINDOW_BACKEND src/platform/window_win32.cpp)
else()
    set(VOXELRT_WINDOW_BACKEND src/platform/window_x11.cpp)
endif()

# The game code without main(), as a library. The game executable links it,
# and the Windows build compiles it as well - even before the Win32 window
# layer exists - so the platform-neutral parts (UI, config, console, map,
# hardware info) keep compiling there too.
add_library(voxel_game STATIC
    src/adaptive.cpp
    src/app_state.cpp
    src/rt3/rt3_backend.cu
    src/rt3/rt3_mesh.cu
    src/physics/player.cpp
    src/physics/physics_world.cpp
    src/tools.cpp
    src/physics/rigid.cpp
    src/weather.cpp
    src/ui_engine.cpp
    src/ui_game.cpp
    src/ui_main.cpp
    src/ui_scenes.cpp
    src/ui_pause.cpp
    src/ui_options.cpp
    src/console.cpp
    src/mapui.cpp
    src/title_intro.cpp
    src/splash.cpp
    src/config.cpp
    src/physics/debris.cpp
    src/physics/fluid.cpp
    src/hwinfo.cpp
    src/rt_optix.cpp
    src/renderer.cu
    ${VOXELRT_SLIDESHOW_SOURCES}
)
target_link_libraries(voxel_game PUBLIC voxel_core)
target_include_directories(voxel_game PUBLIC src ${OPTIX_INCLUDE_DIR})
target_link_libraries(voxel_game PUBLIC CUDA::cudart)
target_compile_options(voxel_game PRIVATE ${VOXELRT_CXX_NATIVE} ${VOXELRT_CUDA_OPT})
add_dependencies(voxel_game voxelrt_optix_ptx)
if(PNG_FOUND)
    target_link_libraries(voxel_game PUBLIC PNG::PNG)
else()
    # no libpng: the slideshow becomes a no-op (src/slideshow.h)
    target_compile_definitions(voxel_game PUBLIC VOXELRT_NO_SLIDESHOW=1)
endif()
if(WIN32)
    # GetProcessMemoryInfo (the process' own resident set) lives in psapi
    target_link_libraries(voxel_game PUBLIC psapi)
endif()

# ---------------------------------------------------------- embedding engine
# The renderer half of the game as a reusable library, independent of the
# window/UI/physics/config executable. Both the game-only tools above and the
# embeddable engine below compile these once into voxel_render.
set_target_properties(voxel_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(voxel_render STATIC
    src/renderer.cu
    src/rt_optix.cpp
    src/rt3/rt3_backend.cu
    src/rt3/rt3_mesh.cu)
target_include_directories(voxel_render PUBLIC src ${OPTIX_INCLUDE_DIR})
target_link_libraries(voxel_render PUBLIC voxel_core CUDA::cudart ${CMAKE_DL_LIBS})
if(NVOPTIX_LIBRARY)
    target_link_libraries(voxel_render PUBLIC ${NVOPTIX_LIBRARY})
endif()
add_dependencies(voxel_render voxelrt_optix_ptx)
target_compile_options(voxel_render PRIVATE ${VOXELRT_CXX_O3} ${VOXELRT_CUDA_OPT})
set_target_properties(voxel_render PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Stable C ABI + C++ wrapper + async frame stream for embedding in a host
# demo window (C++/Python/...): headless, no game loop, visible-set streaming.
add_library(voxel_engine SHARED
    src/engine/voxel_engine.cpp)
target_include_directories(voxel_engine PUBLIC src)
target_link_libraries(voxel_engine PRIVATE voxel_render)
target_compile_definitions(voxel_engine PRIVATE VOXEL_ENGINE_BUILD=1)
target_compile_options(voxel_engine PRIVATE
    ${VOXELRT_CXX_O3}
    -fvisibility=hidden)
set_target_properties(voxel_engine PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME voxel_engine
    VERSION 1.0.0
    SOVERSION 1)

add_executable(voxel_engine_smoke src/engine/test_voxel_engine.cpp)
target_link_libraries(voxel_engine_smoke PRIVATE voxel_engine)
target_compile_options(voxel_engine_smoke PRIVATE ${VOXELRT_CXX_O2})
add_test(NAME voxel_engine_smoke COMMAND voxel_engine_smoke)
set_tests_properties(voxel_engine_smoke PROPERTIES
    TIMEOUT 180 SKIP_RETURN_CODE 77
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

# Minimal embeddable-window example: X11/GL host window presenting the live
# RGBA frame stream (Linux/GLX; the engine library itself is window-agnostic).
if(NOT WIN32)
    add_executable(voxel_engine_demo examples/engine_demo.cpp ${VOXELRT_WINDOW_BACKEND})
    target_include_directories(voxel_engine_demo PRIVATE src)
    target_link_libraries(voxel_engine_demo PRIVATE
        voxel_engine X11 GL ${CMAKE_DL_LIBS})
    target_compile_options(voxel_engine_demo PRIVATE ${VOXELRT_CXX_O2})
endif()

# The game executable. The window layer is behind the platform interface
# (src/platform/window.h), so the same sources build on Linux and Windows.
add_executable(voxelrt src/main.cpp ${VOXELRT_WINDOW_BACKEND})
target_link_libraries(voxelrt PRIVATE voxel_game)
if(PNG_FOUND)
    target_link_libraries(voxelrt PRIVATE PNG::PNG)
endif()


target_include_directories(voxelrt PRIVATE src ${OPTIX_INCLUDE_DIR})
# dl: NVML is dlopened at runtime for the Infra hardware monitor
# nvoptix: OptiX runtime stub (the real driver implementation is loaded by it)
# Xrandr: the adaptive resolution reads the display refresh rate when MAX FPS
# is UNLIMITED (the refresh is the frame budget in that case)
if(WIN32)
    set(XRANDR_LIBRARY "")
    target_link_libraries(voxelrt PRIVATE CUDA::cudart opengl32)
else()
    find_library(XRANDR_LIBRARY NAMES Xrandr
        PATHS /usr/lib/x86_64-linux-gnu /usr/lib /usr/lib64 /usr/local/lib)
    if(XRANDR_LIBRARY)
        target_compile_definitions(voxelrt PRIVATE VOXELRT_HAVE_XRANDR=1)
        target_link_libraries(voxelrt PRIVATE ${XRANDR_LIBRARY})
    else()
        message(WARNING "libXrandr not found - the adaptive resolution assumes 60 Hz")
    endif()
    target_link_libraries(voxelrt PRIVATE CUDA::cudart X11 GL ${CMAKE_DL_LIBS})
endif()
if(NVOPTIX_LIBRARY)
    target_link_libraries(voxelrt PRIVATE ${NVOPTIX_LIBRARY})
endif()
add_dependencies(voxelrt voxelrt_optix_ptx)

# offline render test (no X11 needed)
add_executable(voxeltest src/test_render.cpp src/rt_optix.cpp src/renderer.cu
    src/rt3/rt3_backend.cu src/rt3/rt3_mesh.cu)
target_link_libraries(voxeltest PRIVATE voxel_core)

target_include_directories(voxeltest PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(voxeltest PRIVATE CUDA::cudart)
if(NVOPTIX_LIBRARY)
    target_link_libraries(voxeltest PRIVATE ${NVOPTIX_LIBRARY})
endif()
add_dependencies(voxeltest voxelrt_optix_ptx)
target_compile_options(voxeltest PRIVATE
    ${VOXELRT_CXX_O3}
    ${VOXELRT_CUDA_OPT}
)

target_compile_options(voxelrt PRIVATE
    ${VOXELRT_CXX_NATIVE}
    ${VOXELRT_CUDA_OPT}
)

# offline renderer for a save scene (no X11): agent-facing camera control.
# Loads saves/<scene>/ and renders one or more views to PPM.
add_executable(voxelshot src/voxelshot.cpp src/rt_optix.cpp src/renderer.cu
    src/rt3/rt3_backend.cu src/rt3/rt3_mesh.cu)
target_link_libraries(voxelshot PRIVATE voxel_core)

target_include_directories(voxelshot PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(voxelshot PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
if(NVOPTIX_LIBRARY)
    target_link_libraries(voxelshot PRIVATE ${NVOPTIX_LIBRARY})
endif()
add_dependencies(voxelshot voxelrt_optix_ptx)
target_compile_options(voxelshot PRIVATE
    ${VOXELRT_CXX_O3}
    ${VOXELRT_CUDA_OPT}
)

# window-slide equivalence probe: sliding the fine window must show the same
# scene as building the destination window from scratch
add_executable(slideprobe src/test_slide.cpp src/rt_optix.cpp src/renderer.cu
    src/rt3/rt3_backend.cu src/rt3/rt3_mesh.cu)
target_link_libraries(slideprobe PRIVATE voxel_core)

target_include_directories(slideprobe PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(slideprobe PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
add_dependencies(slideprobe voxelrt_optix_ptx)
target_compile_options(slideprobe PRIVATE
    ${VOXELRT_CXX_O3}
    ${VOXELRT_CUDA_OPT})
add_test(NAME slide_equivalence COMMAND slideprobe 4 0
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
set_tests_properties(slide_equivalence PROPERTIES RUN_SERIAL TRUE TIMEOUT 600)
add_test(NAME slide_equivalence_rt3 COMMAND slideprobe 4 2
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
set_tests_properties(slide_equivalence_rt3 PROPERTIES RUN_SERIAL TRUE TIMEOUT 600
    SKIP_RETURN_CODE 77)

# GPU regression suite: uses synthetic worlds, never the player's saves.
add_executable(voxelregress src/test_optimizations.cpp src/rt_optix.cpp src/renderer.cu
    src/rt3/rt3_backend.cu src/rt3/rt3_mesh.cu)
target_link_libraries(voxelregress PRIVATE voxel_core)

target_include_directories(voxelregress PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(voxelregress PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
add_dependencies(voxelregress voxelrt_optix_ptx)
target_compile_options(voxelregress PRIVATE
    ${VOXELRT_CXX_O3}
    ${VOXELRT_CUDA_OPT})
enable_testing()
add_test(NAME render_regression COMMAND voxelregress)

# Water model and swimming physics (headless, CPU only).
add_executable(voxelwatertest src/test_water.cpp src/physics/player.cpp src/tools.cpp src/physics/rigid.cpp
    src/weather.cpp src/renderer.cu src/physics/fluid.cpp src/physics/debris.cpp
    src/physics/physics_world.cpp src/rt_optix.cpp src/rt3/rt3_backend.cu src/rt3/rt3_mesh.cu)
target_link_libraries(voxelwatertest PRIVATE voxel_core)

target_include_directories(voxelwatertest PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(voxelwatertest PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
add_dependencies(voxelwatertest voxelrt_optix_ptx)
target_compile_options(voxelwatertest PRIVATE
    ${VOXELRT_CXX_O3}
    ${VOXELRT_CUDA_OPT})
add_test(NAME water_physics COMMAND voxelwatertest)
set_tests_properties(water_physics PROPERTIES TIMEOUT 120)

# Voxel rigid-body physics (entities): physicalize, fall, impulse, bake.
add_executable(entitytest src/test_entities.cpp src/physics/player.cpp src/tools.cpp src/physics/rigid.cpp
    src/weather.cpp src/renderer.cu src/physics/fluid.cpp src/physics/debris.cpp
    src/physics/physics_world.cpp src/rt_optix.cpp src/rt3/rt3_backend.cu src/rt3/rt3_mesh.cu)
target_link_libraries(entitytest PRIVATE voxel_core)

target_include_directories(entitytest PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(entitytest PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
add_dependencies(entitytest voxelrt_optix_ptx)
target_compile_options(entitytest PRIVATE
    ${VOXELRT_CXX_O3}
    ${VOXELRT_CUDA_OPT})
add_test(NAME entity_physics COMMAND entitytest)
set_tests_properties(entity_physics PROPERTIES TIMEOUT 120)

# Unified particle physics: shared impulse solver, debris voxel collision,
# fixed-step world and the fluid particle view.
add_executable(particletest src/physics/test_particle_physics.cpp
    src/physics/player.cpp src/physics/rigid.cpp src/physics/debris.cpp
    src/physics/fluid.cpp src/physics/physics_world.cpp src/tools.cpp
    src/weather.cpp src/renderer.cu src/rt_optix.cpp
    src/rt3/rt3_backend.cu src/rt3/rt3_mesh.cu)
target_link_libraries(particletest PRIVATE voxel_core)
target_include_directories(particletest PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(particletest PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
add_dependencies(particletest voxelrt_optix_ptx)
target_compile_options(particletest PRIVATE ${VOXELRT_CXX_O3} ${VOXELRT_CUDA_OPT})
add_test(NAME particle_physics COMMAND particletest)
set_tests_properties(particle_physics PROPERTIES TIMEOUT 120)

# Config table round trip: every key written and read back (CPU only).
add_executable(configtest src/test_config.cpp src/config.cpp)
target_link_libraries(configtest PRIVATE voxel_core)

target_include_directories(configtest PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(configtest PRIVATE CUDA::cudart)
target_compile_options(configtest PRIVATE ${VOXELRT_CXX_O2})
add_test(NAME config_roundtrip COMMAND configtest
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
set_tests_properties(config_roundtrip PROPERTIES TIMEOUT 60)
# The Win32 event translation, tested against a mock of the Windows API
# (tools/win32_mock). The backend itself is the real one - the mock only
# lets the logic (auto-repeat, text, wheel, resize) be checked where there
# is no Windows.
if(NOT WIN32)
    add_executable(win32eventtest
        src/test_win32_events.cpp
        src/platform/window_win32.cpp)
    target_include_directories(win32eventtest BEFORE PRIVATE tools/win32_mock src)
    target_compile_definitions(win32eventtest PRIVATE _WIN32=1)
    target_compile_options(win32eventtest PRIVATE ${VOXELRT_CXX_O2})
    add_test(NAME win32_events COMMAND win32eventtest)
    set_tests_properties(win32_events PROPERTIES TIMEOUT 60)
endif()

# The platform layer: the key ids have to stay the X11 keysyms (the config
# file stores them), and the Win32 mapping and the coordinate readout have to
# behave.
add_executable(platformtest src/test_platform.cpp)
target_include_directories(platformtest PRIVATE src)
target_compile_options(platformtest PRIVATE ${VOXELRT_CXX_O2})
add_test(NAME platform_layer COMMAND platformtest)
set_tests_properties(platform_layer PROPERTIES TIMEOUT 60)

# The wheel counts one notch per notch. The X11 wheel buttons send a press
# AND a release, and counting both made every wheel click move the hotbar
# two slots. The test fakes a wheel click with XTEST, so it needs an X
# display (Xvfb is enough); without one it skips.
if(NOT WIN32)
    find_library(X11_XTEST_LIBRARY Xtst)
    if(X11_XTEST_LIBRARY)
        add_executable(wheeltest src/test_wheel.cpp ${VOXELRT_WINDOW_BACKEND})
        target_include_directories(wheeltest PRIVATE src ${OPTIX_INCLUDE_DIR})
        target_link_libraries(wheeltest PRIVATE X11 GL ${X11_XTEST_LIBRARY}
                              ${CMAKE_DL_LIBS})
        target_compile_options(wheeltest PRIVATE ${VOXELRT_CXX_O2})
        add_test(NAME wheel_notch COMMAND wheeltest)
        # 77 = "no X display, skipping" (the test needs a display; Xvfb is
        # enough)
        set_tests_properties(wheel_notch PROPERTIES TIMEOUT 60
                            SKIP_RETURN_CODE 77)
    endif()
endif()

# Adaptive-resolution controller state machine (CPU only). The controller
# lives in adaptive.cpp now, so the test links it directly instead of a
# private copy of main.cpp.
add_executable(adaptivetest src/test_adaptive.cpp src/adaptive.cpp src/app_state.cpp
    src/config.cpp)
target_link_libraries(adaptivetest PRIVATE voxel_core)
target_include_directories(adaptivetest PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(adaptivetest PRIVATE CUDA::cudart)
target_compile_options(adaptivetest PRIVATE ${VOXELRT_CXX_O2})
add_test(NAME adaptive_controller COMMAND adaptivetest)
set_tests_properties(adaptive_controller PROPERTIES TIMEOUT 60)

add_test(NAME render_dual_regression COMMAND voxelregress --dual)
add_test(NAME render_optix_regression COMMAND voxelregress --optix)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/regression-scratch")
set_tests_properties(render_regression render_dual_regression render_optix_regression
    PROPERTIES RUN_SERIAL TRUE TIMEOUT 180 SKIP_RETURN_CODE 77
               WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/regression-scratch")

# Pure CPU terrain generation throughput/hash probe (see tools/bench_terrain.cpp).
add_executable(bench_terrain tools/bench_terrain.cpp)
# The World/Chunk symbols live in voxel_core, which needs the rt_* archive
# members from voxel_game; put voxel_core first so the linker sees them.
target_link_libraries(bench_terrain PRIVATE voxel_core voxel_game)
target_compile_options(bench_terrain PRIVATE ${VOXELRT_CXX_O3})

add_executable(voxelbench src/bench_render.cpp src/rt_optix.cpp src/renderer.cu
    src/rt3/rt3_backend.cu src/rt3/rt3_mesh.cu)
target_link_libraries(voxelbench PRIVATE voxel_core)

target_include_directories(voxelbench PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(voxelbench PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
add_dependencies(voxelbench voxelrt_optix_ptx)

# The convergence harness: reproduces the game's paused accumulation and
# dumps the frame at chosen checkpoints, so the convergence curve can be
# measured. It shares the scene setup with voxelbench (src/bench_scene.h) so
# the two tools always look at the same world.
add_executable(conv_bench src/conv_bench.cpp src/rt_optix.cpp src/renderer.cu
    src/rt3/rt3_backend.cu src/rt3/rt3_mesh.cu)
target_link_libraries(conv_bench PRIVATE voxel_core)
target_include_directories(conv_bench PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(conv_bench PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
add_dependencies(conv_bench voxelrt_optix_ptx)
target_compile_options(voxelbench PRIVATE
    ${VOXELRT_CXX_O3}
    ${VOXELRT_CUDA_OPT})

# ------------------------------------------------------------- RT3 (M0 spike)
# Device programs for the VoxelRT3 spike: a minimal camera-ray pipeline used
# to measure RT-core throughput and acceleration-structure build times on this
# GPU. Compiled to PTX like the main backend's kernels.
set(RT3_PTX ${CMAKE_CURRENT_BINARY_DIR}/rt3_kernels.ptx)
add_custom_command(
    OUTPUT ${RT3_PTX}
    COMMAND ${CMAKE_CUDA_COMPILER} -ptx -O3 --use_fast_math
        -arch=compute_${OPTIX_ARCH}
        ${OPTIX_HOST_ARG}
        ${VOXELRT_WIN32_DEFINES}
        -I${CMAKE_SOURCE_DIR}/src -I${OPTIX_INCLUDE_DIR}
        ${CMAKE_SOURCE_DIR}/src/rt3/rt3_kernels.cu -o ${RT3_PTX}
    # Same rule as the OptiX kernels: the PTX embeds the parameter layout,
    # so every header that defines it has to be a dependency.
    DEPENDS ${CMAKE_SOURCE_DIR}/src/rt3/rt3_kernels.cu
            ${CMAKE_SOURCE_DIR}/src/rt_api.h
            ${CMAKE_SOURCE_DIR}/src/core_types.h
            ${CMAKE_SOURCE_DIR}/src/atmo.h
            ${CMAKE_SOURCE_DIR}/src/water.h
            ${CMAKE_SOURCE_DIR}/src/renderer.h
            ${CMAKE_SOURCE_DIR}/src/backend.h
    COMMENT "Compiling RT3 spike kernels to PTX"
    VERBATIM)
add_custom_target(rt3_optix_ptx ALL DEPENDS ${RT3_PTX})

add_executable(rt3bench src/rt3/rt3_bench.cpp)
target_include_directories(rt3bench PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(rt3bench PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
if(NVOPTIX_LIBRARY)
    target_link_libraries(rt3bench PRIVATE ${NVOPTIX_LIBRARY})
endif()
add_dependencies(rt3bench rt3_optix_ptx)
target_compile_options(rt3bench PRIVATE
    ${VOXELRT_CXX_O3}
    ${VOXELRT_CUDA_OPT})
# GPU mesher: turns the device voxel mirror into triangle meshes. The bench
# compares it against the CPU mesher in src/mesh.cpp.
add_executable(rt3meshbench src/rt3/rt3_mesh_bench.cpp src/rt3/rt3_mesh.cu
    src/rt3/rt3_backend.cu
    src/rt_optix.cpp src/renderer.cu)
target_link_libraries(rt3meshbench PRIVATE voxel_core)

target_include_directories(rt3meshbench PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(rt3meshbench PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
if(NVOPTIX_LIBRARY)
    target_link_libraries(rt3meshbench PRIVATE ${NVOPTIX_LIBRARY})
endif()
add_dependencies(rt3meshbench voxelrt_optix_ptx)
target_compile_options(rt3meshbench PRIVATE
    ${VOXELRT_CXX_O3}
    ${VOXELRT_CUDA_OPT})

# Small-block (MAT_SUBDIV) regression: the RT3 backend meshes large blocks on
# the GPU and appends the small-block geometry on the CPU. This checks that
# the appended triangles are actually linked (index bias) and reach the GAS.
# These three compare two renderers by running each in a child process
# (fork/exec). That is POSIX only for now - see docs/windows-port.md.
if(NOT WIN32)
add_executable(rt3_subdiv_test src/rt3/rt3_subdiv_test.cpp
    src/rt_optix.cpp src/renderer.cu src/rt3/rt3_backend.cu src/rt3/rt3_mesh.cu)
target_link_libraries(rt3_subdiv_test PRIVATE voxel_core)

target_include_directories(rt3_subdiv_test PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(rt3_subdiv_test PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
if(NVOPTIX_LIBRARY)
    target_link_libraries(rt3_subdiv_test PRIVATE ${NVOPTIX_LIBRARY})
endif()
add_dependencies(rt3_subdiv_test voxelrt_optix_ptx)
target_compile_options(rt3_subdiv_test PRIVATE
    ${VOXELRT_CXX_O3}
    ${VOXELRT_CUDA_OPT})
add_test(NAME rt3_subdiv COMMAND rt3_subdiv_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/regression-scratch")
set_tests_properties(rt3_subdiv PROPERTIES RUN_SERIAL TRUE TIMEOUT 300
    SKIP_RETURN_CODE 77)
endif()

# RT3 backend regressions: the far-LOD proxies must not float above the
# ground (coordinate space) and a newly placed block must show its material.
if(NOT WIN32)
add_executable(rt3_regress_test src/rt3/rt3_regress_test.cpp
    src/rt_optix.cpp src/renderer.cu src/rt3/rt3_backend.cu src/rt3/rt3_mesh.cu)
target_link_libraries(rt3_regress_test PRIVATE voxel_core)

target_include_directories(rt3_regress_test PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(rt3_regress_test PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
if(NVOPTIX_LIBRARY)
    target_link_libraries(rt3_regress_test PRIVATE ${NVOPTIX_LIBRARY})
endif()
add_dependencies(rt3_regress_test voxelrt_optix_ptx)
target_compile_options(rt3_regress_test PRIVATE
    ${VOXELRT_CXX_O3}
    ${VOXELRT_CUDA_OPT})
add_test(NAME rt3_regress COMMAND rt3_regress_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/regression-scratch")
set_tests_properties(rt3_regress PROPERTIES RUN_SERIAL TRUE TIMEOUT 300
    SKIP_RETURN_CODE 77)
endif()

# M2 acceptance: every material (and every texture material) has to render
# the same in the RT3 backend as in the reference backends, with the full
# lighting path (sun + shadows + GI + sky).
if(NOT WIN32)
add_executable(rt3_material_test src/rt3/rt3_material_test.cpp
    src/rt_optix.cpp src/renderer.cu src/rt3/rt3_backend.cu src/rt3/rt3_mesh.cu)
target_link_libraries(rt3_material_test PRIVATE voxel_core)

target_include_directories(rt3_material_test PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(rt3_material_test PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
if(NVOPTIX_LIBRARY)
    target_link_libraries(rt3_material_test PRIVATE ${NVOPTIX_LIBRARY})
endif()
add_dependencies(rt3_material_test voxelrt_optix_ptx)
target_compile_options(rt3_material_test PRIVATE
    ${VOXELRT_CXX_O3}
    ${VOXELRT_CUDA_OPT})
add_test(NAME rt3_material COMMAND rt3_material_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
set_tests_properties(rt3_material PROPERTIES RUN_SERIAL TRUE TIMEOUT 600
    SKIP_RETURN_CODE 77)
else()
    message(STATUS "Windows: the rt3 fork-based regressions are skipped for now")
endif()

# Smoke test for the M0 spike: builds a small scene, checks that the three
# acceleration-structure topologies resolve the same geometry.
add_test(NAME rt3_spike COMMAND rt3bench --tris 1M --frames 3 --lod 1)
set_tests_properties(rt3_spike PROPERTIES RUN_SERIAL TRUE TIMEOUT 300
    SKIP_RETURN_CODE 77)

# The GPU mesher must produce the same triangles as the CPU mesher.
add_test(NAME rt3_mesh COMMAND rt3meshbench --chunks 8 --seed 7)
set_tests_properties(rt3_mesh PROPERTIES RUN_SERIAL TRUE TIMEOUT 300
    SKIP_RETURN_CODE 77)

# The RT3 backend (cell GAS -> cluster IAS -> TLAS) must render the demo
# scene and stay close to the OptiX backend's image.
add_test(NAME rt3_backend COMMAND voxelbench --scene demo --gi 1 --rt3 1 --frames 3)
set_tests_properties(rt3_backend PROPERTIES RUN_SERIAL TRUE TIMEOUT 300)

# ------------------------------------------------------- CUDA runtime DLL
# On Windows the loader does not find the CUDA runtime in the toolkit
# directory, so the DLL has to sit next to the executable - otherwise the
# programs do not even start ("cudart64_*.dll not found").
if(WIN32)
    set(VOXELRT_CUDA_RUNTIME_DLL
        "${CUDAToolkit_BIN_DIR}/cudart64_${CUDAToolkit_VERSION_MAJOR}.dll")
    if(EXISTS "${VOXELRT_CUDA_RUNTIME_DLL}")
        get_property(VOXELRT_ALL_TARGETS DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
        foreach(tgt ${VOXELRT_ALL_TARGETS})
            get_target_property(tgt_type ${tgt} TYPE)
            if(tgt_type STREQUAL "EXECUTABLE")
                add_custom_command(TARGET ${tgt} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "${VOXELRT_CUDA_RUNTIME_DLL}" "$<TARGET_FILE_DIR:${tgt}>")
            endif()
        endforeach()
    else()
        message(WARNING
            "the CUDA runtime DLL was not found (${VOXELRT_CUDA_RUNTIME_DLL}); "
            "the executables need it next to them to start")
    endif()
endif()

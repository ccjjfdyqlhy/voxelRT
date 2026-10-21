cmake_minimum_required(VERSION 3.18)
# Set the default before project(): CUDA compiler detection otherwise caches
# nvcc's legacy sm_52 default and the old post-project fallback never runs.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "CUDA architectures")
endif()
project(voxelRT2 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

find_package(CUDAToolkit REQUIRED)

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
find_library(NVOPTIX_LIBRARY NAMES nvoptix.so.1 libnvoptix.so.1
    PATHS /usr/lib/x86_64-linux-gnu /usr/lib /usr/lib64 /usr/local/lib)
if(NOT NVOPTIX_LIBRARY)
    message(WARNING "libnvoptix not found - hardware ray tracing (OptiX) disabled")
endif()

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
        -I${CMAKE_SOURCE_DIR}/src -I${OPTIX_INCLUDE_DIR}
        ${CMAKE_SOURCE_DIR}/src/rt_optix_kernels.cu -o ${OPTIX_PTX}
    DEPENDS ${CMAKE_SOURCE_DIR}/src/rt_optix_kernels.cu ${CMAKE_SOURCE_DIR}/src/render_device.cuh ${CMAKE_SOURCE_DIR}/src/renderer.h
    COMMENT "Compiling OptiX device kernels to PTX"
    VERBATIM)
add_custom_target(voxelrt_optix_ptx ALL DEPENDS ${OPTIX_PTX})

add_executable(voxelrt
    src/main.cpp
    src/rt3/rt3_backend.cu
    src/rt3/rt3_mesh.cu
    src/world.cpp
    src/terrain.cpp
    src/physics.cpp
    src/ui.cpp
    src/config.cpp
    src/savegame.cpp
    src/particles.cpp
    src/hwinfo.cpp
    src/textures.cpp
    src/mesh.cpp
    src/rt_optix.cpp
    src/renderer.cu
)

target_include_directories(voxelrt PRIVATE src third_party/gmp/include
    ${OPTIX_INCLUDE_DIR})
# GMP (vendored static libs): arbitrary-precision absolute coordinates
# dl: NVML is dlopened at runtime for the Infra hardware monitor
# nvoptix: OptiX runtime stub (the real driver implementation is loaded by it)
target_link_libraries(voxelrt PRIVATE CUDA::cudart X11 GL ${CMAKE_DL_LIBS}
    ${CMAKE_SOURCE_DIR}/third_party/gmp/lib/libgmpxx.a
    ${CMAKE_SOURCE_DIR}/third_party/gmp/lib/libgmp.a)
if(NVOPTIX_LIBRARY)
    target_link_libraries(voxelrt PRIVATE ${NVOPTIX_LIBRARY})
endif()
add_dependencies(voxelrt voxelrt_optix_ptx)

# offline render test (no X11 needed)
add_executable(voxeltest src/test_render.cpp src/world.cpp src/terrain.cpp src/savegame.cpp src/textures.cpp src/mesh.cpp src/rt_optix.cpp src/renderer.cu
    src/rt3/rt3_backend.cu src/rt3/rt3_mesh.cu)
target_include_directories(voxeltest PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(voxeltest PRIVATE CUDA::cudart)
if(NVOPTIX_LIBRARY)
    target_link_libraries(voxeltest PRIVATE ${NVOPTIX_LIBRARY})
endif()
add_dependencies(voxeltest voxelrt_optix_ptx)
target_compile_options(voxeltest PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
)

target_compile_options(voxelrt PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
)

# GPU regression suite: uses synthetic worlds, never the player's saves.
add_executable(voxelregress src/test_optimizations.cpp src/world.cpp src/terrain.cpp
    src/savegame.cpp src/textures.cpp src/mesh.cpp src/rt_optix.cpp src/renderer.cu
    src/rt3/rt3_backend.cu src/rt3/rt3_mesh.cu)
target_include_directories(voxelregress PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(voxelregress PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
add_dependencies(voxelregress voxelrt_optix_ptx)
target_compile_options(voxelregress PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)
enable_testing()
add_test(NAME render_regression COMMAND voxelregress)
add_test(NAME render_dual_regression COMMAND voxelregress --dual)
add_test(NAME render_optix_regression COMMAND voxelregress --optix)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/regression-scratch")
set_tests_properties(render_regression render_dual_regression render_optix_regression
    PROPERTIES RUN_SERIAL TRUE TIMEOUT 180 SKIP_RETURN_CODE 77
               WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/regression-scratch")

add_executable(voxelbench src/bench_render.cpp src/world.cpp src/terrain.cpp
    src/savegame.cpp src/textures.cpp src/mesh.cpp src/rt_optix.cpp src/renderer.cu
    src/rt3/rt3_backend.cu src/rt3/rt3_mesh.cu)
target_include_directories(voxelbench PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(voxelbench PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
add_dependencies(voxelbench voxelrt_optix_ptx)
target_compile_options(voxelbench PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)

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
        -I${CMAKE_SOURCE_DIR}/src -I${OPTIX_INCLUDE_DIR}
        ${CMAKE_SOURCE_DIR}/src/rt3/rt3_kernels.cu -o ${RT3_PTX}
    DEPENDS ${CMAKE_SOURCE_DIR}/src/rt3/rt3_kernels.cu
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
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)
# GPU mesher: turns the device voxel mirror into triangle meshes. The bench
# compares it against the CPU mesher in src/mesh.cpp.
add_executable(rt3meshbench src/rt3/rt3_mesh_bench.cpp src/rt3/rt3_mesh.cu
    src/rt3/rt3_backend.cu
    src/world.cpp src/terrain.cpp src/savegame.cpp src/textures.cpp src/mesh.cpp
    src/rt_optix.cpp src/renderer.cu)
target_include_directories(rt3meshbench PRIVATE src ${OPTIX_INCLUDE_DIR})
target_link_libraries(rt3meshbench PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
if(NVOPTIX_LIBRARY)
    target_link_libraries(rt3meshbench PRIVATE ${NVOPTIX_LIBRARY})
endif()
add_dependencies(rt3meshbench voxelrt_optix_ptx)
target_compile_options(rt3meshbench PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)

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

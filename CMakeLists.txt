cmake_minimum_required(VERSION 3.18)
project(voxelRT2 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

find_package(CUDAToolkit REQUIRED)

add_executable(voxelrt
    src/main.cpp
    src/world.cpp
    src/terrain.cpp
    src/physics.cpp
    src/ui.cpp
    src/config.cpp
    src/savegame.cpp
    src/particles.cpp
    src/hwinfo.cpp
    src/textures.cpp
    src/renderer.cu
)

target_include_directories(voxelrt PRIVATE src third_party/gmp/include)
# GMP (vendored static libs): arbitrary-precision absolute coordinates
# dl: NVML is dlopened at runtime for the Infra hardware monitor
target_link_libraries(voxelrt PRIVATE CUDA::cudart X11 GL ${CMAKE_DL_LIBS}
    ${CMAKE_SOURCE_DIR}/third_party/gmp/lib/libgmpxx.a
    ${CMAKE_SOURCE_DIR}/third_party/gmp/lib/libgmp.a)

# offline render test (no X11 needed)
add_executable(voxeltest src/test_render.cpp src/world.cpp src/terrain.cpp src/savegame.cpp src/textures.cpp src/renderer.cu)
target_include_directories(voxeltest PRIVATE src)
target_link_libraries(voxeltest PRIVATE CUDA::cudart)
target_compile_options(voxeltest PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
)

target_compile_options(voxelrt PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
)

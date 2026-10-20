#!/usr/bin/env bash
# Reproducible Linux CUDA build; avoids an activated conda compiler/sysroot.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build=${1:-"$root/build"}
cmake_bin=${CMAKE:-/usr/bin/cmake}
cxx=${CXX:-/usr/bin/g++-11}
if [[ ! -x "$cxx" ]]; then cxx=/usr/bin/g++; fi
nvcc=${CUDACXX:-/usr/local/cuda-12.8/bin/nvcc}
if [[ ! -x "$nvcc" ]]; then nvcc=$(command -v nvcc); fi
# OptiX headers live in the third_party/optix submodule (NVIDIA/optix-dev).
if [[ ! -f "$root/third_party/optix/include/optix.h" ]]; then
  git -C "$root" submodule update --init --recursive third_party/optix
fi
"$cmake_bin" -S "$root" -B "$build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$cxx" \
  -DCMAKE_CUDA_COMPILER="$nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER="${CUDAHOSTCXX:-$cxx}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-75}"
"$cmake_bin" --build "$build" --parallel "${JOBS:-4}"
printf '\nBuilt in %s\nRun regression tests: ctest --test-dir %q --output-on-failure\n' "$build" "$build"

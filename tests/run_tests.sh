#!/usr/bin/env bash
# Build and run the Tape operator/optimizer test suite (g++/MinGW, CPU-only).
#
# The same programs are registered with CTest for the CMake build, which is also
# the only way to get the real CUDA backend (nvcc compiles ops/*.cu; on Windows
# it drives MSVC's cl.exe):
#
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTAPE_ENABLE_CUDA=ON
#   cmake --build build -j && ctest --test-dir build --output-on-failure
#
#   tests/run_tests.sh                 # auto-detect BLAS, 8 OpenMP threads
#   CXX=clang++ tests/run_tests.sh
#   TAPE_BLAS="-L/path -lopenblas" tests/run_tests.sh
#
# Numerics knobs: TAPE_TF32=1 enables TF32 tensor-core GEMMs (default off, the
# parity thresholds here assume FP32); TAPE_BLAS_LOCK=0 drops the process-wide
# lock around cblas_sgemm for BLAS builds that are safe for concurrent use.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/tests/build"
mkdir -p "$OUT"

CXX="${CXX:-g++}"
FLAGS="${CXXFLAGS:--O2 -std=c++20 -fopenmp}"
INC=(-I"$ROOT")
LIBS=()
EXTRA_FLAGS=""

# This script is the CPU-only (g++) build: ops/cuda.hpp's real backend needs the
# kernels in ops/*.cu compiled by nvcc, which only the CMake build does
# (-DTAPE_ENABLE_CUDA=ON; on Windows nvcc drives MSVC's cl.exe).  Everything
# here therefore uses the inert ops/cuda_stub.hpp (-DTAPE_NO_CUDA) and the
# CUDA-only parity programs are left to `ctest`:
#
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTAPE_ENABLE_CUDA=ON
#   cmake --build build -j && ctest --test-dir build --output-on-failure
if [[ -n "${MSYSTEM_PREFIX:-}" ]]; then
    INC+=(-I"$MSYSTEM_PREFIX/include")
fi
EXTRA_FLAGS="$EXTRA_FLAGS -DTAPE_NO_CUDA"

if [[ -n "${TAPE_BLAS:-}" ]]; then
    # shellcheck disable=SC2206
    LIBS=($TAPE_BLAS)
elif command -v pkg-config >/dev/null 2>&1 && pkg-config --exists openblas 2>/dev/null; then
    # shellcheck disable=SC2207
    INC+=($(pkg-config --cflags openblas))
    # shellcheck disable=SC2207
    LIBS=($(pkg-config --libs openblas))
elif [[ -n "${MSYSTEM_PREFIX:-}" && -f "$MSYSTEM_PREFIX/lib/libopenblas.dll.a" ]]; then
    LIBS=(-L"$MSYSTEM_PREFIX/lib" -lopenblas)
elif command -v ldconfig >/dev/null 2>&1 && ldconfig -p 2>/dev/null | grep -q libopenblas; then
    LIBS=(-lopenblas)
else
    echo "OpenBLAS not found; building with the portable SIMD GEMM fallback"
    EXTRA_FLAGS="$EXTRA_FLAGS -DTAPE_HAS_OPENBLAS=0"
fi
if [[ "${OSTYPE:-}" == msys* || "${OSTYPE:-}" == cygwin* ]]; then
    LIBS+=(-lpsapi)
fi

build() {
    local name="$1"
    echo "  [build] $name"
    # shellcheck disable=SC2086
    $CXX $FLAGS "${INC[@]}" $EXTRA_FLAGS "$ROOT/tests/$name.cpp" "${LIBS[@]}" -o "$OUT/$name.exe"
}

echo "Tape tests: root=$ROOT"
echo "  CXX=$CXX"
echo "  flags=$FLAGS $EXTRA_FLAGS"
if (( ${#LIBS[@]} )); then echo "  libs=${LIBS[*]}"; else echo "  libs=none"; fi

for t in test test2 test3 test4 test5 test6 test7 test8 test9 model_package utilities linear_ce dp_threads text_multimodal fusion; do
    build "$t"
done

# The kernel-parity harness compiles ops/cuda_vision.cu as host C++ against the
# emulated CUDA subset in tests/emu, so it runs without nvcc or a GPU.
echo "  [build] vision_kernels (host-emulated CUDA kernels)"
# shellcheck disable=SC2086
$CXX $FLAGS "${INC[@]}" -I"$ROOT/tests/emu" $EXTRA_FLAGS "$ROOT/tests/vision_kernels.cpp" \
    "${LIBS[@]}" -o "$OUT/vision_kernels.exe"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
cd "$ROOT"
fail=0
for t in test test2 test3 test4 test5 test6 test7 test8 test9 model_package utilities linear_ce dp_threads text_multimodal vision_kernels fusion; do
    echo
    echo "== $t =="
    if ! "$OUT/$t.exe"; then
        echo "FAIL: $t"
        fail=1
    fi
done

echo
echo "== CUDA parity (ctest only) =="
echo "skipped: this build uses ops/cuda_stub.hpp (TAPE_NO_CUDA).  The CUDA"
echo "         kernels are built by CMake: cmake -DTAPE_ENABLE_CUDA=ON && ctest"

if [[ $fail -ne 0 ]]; then
    echo
    echo "SOME TESTS FAILED"
    exit 1
fi
echo
echo "ALL TESTS PASSED"

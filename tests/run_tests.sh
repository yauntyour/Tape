#!/usr/bin/env bash
# Build and run the Tape operator/optimizer test suite.
#
#   tests/run_tests.sh                 # auto-detect BLAS, 8 OpenMP threads
#   CXX=clang++ tests/run_tests.sh
#   TAPE_BLAS="-L/path -lopenblas" tests/run_tests.sh
#   TAPE_CUDA_DIR="/d/x64/CUDA Kit/CUDA134" tests/run_tests.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/tests/build"
mkdir -p "$OUT"

CXX="${CXX:-g++}"
FLAGS="${CXXFLAGS:--O2 -std=c++26 -fopenmp}"
INC=(-I"$ROOT")
LIBS=()
EXTRA_FLAGS=""

if [[ -n "${MSYSTEM_PREFIX:-}" ]]; then
    INC+=(-I"$MSYSTEM_PREFIX/include")
fi
if [[ -n "${TAPE_CUDA_DIR:-}" ]]; then
    export PATH="$TAPE_CUDA_DIR/bin/x64:$PATH"
fi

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

for t in test test2 test3 test4 test5 test6 test7 test8 test9 model_package utilities cuda_parity linear_ce dp_threads; do
    build "$t"
done

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
cd "$ROOT"
fail=0
for t in test test2 test3 test4 test5 test6 test7 test8 test9 model_package utilities linear_ce dp_threads; do
    echo
    echo "== $t =="
    if ! "$OUT/$t.exe"; then
        echo "FAIL: $t"
        fail=1
    fi
done

echo
echo "== cuda_parity =="
if command -v nvidia-smi >/dev/null 2>&1; then
    if ! "$OUT/cuda_parity.exe"; then
        echo "FAIL: cuda_parity (set TAPE_CUDA_DIR if NVRTC/cuBLAS are not on PATH)"
        fail=1
    fi
else
    echo "skipped: no NVIDIA GPU / nvidia-smi"
fi

if [[ $fail -ne 0 ]]; then
    echo
    echo "SOME TESTS FAILED"
    exit 1
fi
echo
echo "ALL TESTS PASSED"

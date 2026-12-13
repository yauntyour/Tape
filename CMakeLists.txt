cmake_minimum_required(VERSION 3.28 FATAL_ERROR)

project(Tape
    VERSION 0.1.0
    DESCRIPTION "A TensorN-based operator/dataflow engine with compile-time and asynchronous dynamic graphs"
    LANGUAGES CXX
)

# Header-only engine: Tape.hpp + ops/*.hpp on top of the bundled TensorN headers
# (only the tensor core is used; the JSON/cnpy-backed I/O headers are not pulled).
add_library(Tape INTERFACE)
add_library(Tape::Tape ALIAS Tape)

target_include_directories(Tape INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

# C++26 is used for fixed strings as template arguments, `consteval` compile-time
# graph validation and the modern span/semaphore/concepts vocabulary.
target_compile_features(Tape INTERFACE cxx_std_26)

find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(Tape INTERFACE OpenMP::OpenMP_CXX)
    target_compile_definitions(Tape INTERFACE TAPE_HAS_OPENMP=1)
endif()

# Optional CPU GEMM backend. ops/matmul.hpp auto-detects cblas.h and uses
# OpenBLAS when available; link the library so the header-only include resolves.
find_package(BLAS QUIET)
if(BLAS_FOUND)
    target_link_libraries(Tape INTERFACE ${BLAS_LIBRARIES})
    message(STATUS "Tape: BLAS found (${BLAS_LIBRARIES})")
else()
    find_library(TAPE_OPENBLAS openblas)
    if(TAPE_OPENBLAS)
        target_link_libraries(Tape INTERFACE ${TAPE_OPENBLAS})
        message(STATUS "Tape: OpenBLAS ${TAPE_OPENBLAS}")
    else()
        message(STATUS "Tape: no BLAS; portable blocked GEMM fallback")
    endif()
endif()

# The CUDA backend needs no build-time CUDA dependency: driver, NVRTC and cuBLAS
# are loaded at runtime (set TAPE_CUDA_DIR if they are not on PATH).
message(STATUS "Tape: CUDA backend loads nvcuda/NVRTC/cuBLAS at runtime")
message(STATUS "Tape: header-only; C++26; OpenMP ${OpenMP_CXX_FOUND}")

option(TAPE_BUILD_EXAMPLES "Build the example programs" OFF)
if(TAPE_BUILD_EXAMPLES)
    add_subdirectory(example)
endif()

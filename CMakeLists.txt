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
#
# GCC/Clang get -std=c++26 via the feature name.  CMake's MSVC feature table
# stops at cxx_std_23, so MSVC is asked for /std:c++latest (the only mode that
# enables the C++26 library/constexpr bits Tape relies on).
if(MSVC)
    target_compile_features(Tape INTERFACE cxx_std_23)
    target_compile_options(Tape INTERFACE $<$<COMPILE_LANGUAGE:CXX>:/std:c++latest>)
else()
    target_compile_features(Tape INTERFACE cxx_std_26)
endif()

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

# A BLAS library is only used if the headers are reachable too: ops/matmul.hpp
# and ops/loss.hpp select the cblas path with __has_include(<openblas/cblas.h>)
# or <cblas.h>.  Point the include path at the same prefix (vcpkg puts the
# header under include/openblas, system packages under include/).
find_path(TAPE_CBLAS_INCLUDE_DIR NAMES openblas/cblas.h cblas.h)
if(TAPE_CBLAS_INCLUDE_DIR)
    target_include_directories(Tape INTERFACE ${TAPE_CBLAS_INCLUDE_DIR})
    message(STATUS "Tape: cblas.h in ${TAPE_CBLAS_INCLUDE_DIR}")
endif()

# CUDA backend.  ops/cuda.hpp links cuda_runtime.h + cuBLAS and the kernels
# compiled from ops/*.cu, so enabling it needs CUDA at build time.  With the
# option OFF (the default) the inert ops/cuda_stub.hpp is used instead and
# every operator runs on the CPU path: Tape then builds with no CUDA SDK at all.
option(TAPE_ENABLE_CUDA "Compile the CUDA kernels in ops/*.cu and link cudart/cuBLAS" OFF)
if(TAPE_ENABLE_CUDA)
    # Fail with an actionable message instead of letting CMakeDetermineCompilerId
    # surface a raw "nvcc fatal : Cannot find compiler 'cl.exe' in PATH".
    find_program(TAPE_NVCC nvcc)
    if(NOT TAPE_NVCC)
        message(FATAL_ERROR
            "TAPE_ENABLE_CUDA=ON but nvcc was not found. Put the CUDA toolkit on "
            "PATH (or pass -DCMAKE_CUDA_COMPILER=<nvcc>), or configure with "
            "-DTAPE_ENABLE_CUDA=OFF to build the CPU-only configuration "
            "(ops/cuda_stub.hpp).")
    endif()
    if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        message(FATAL_ERROR
            "TAPE_ENABLE_CUDA=ON with a MinGW/GNU C++ toolchain: nvcc on Windows "
            "only drives a Microsoft host compiler (cl.exe), so it cannot use "
            "${CMAKE_CXX_COMPILER}. Either configure with the Visual Studio "
            "toolchain (-G \"Visual Studio 17 2022\"), or build CPU-only with "
            "-DTAPE_ENABLE_CUDA=OFF. The CUDA kernels can still be checked "
            "without nvcc: tests/run_tests.sh builds tests/vision_kernels.cpp "
            "against the host CUDA emulation in tests/emu.")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    # Default to the architecture of the GPU in this machine (sm_120 for
    # Blackwell, ...) unless the caller picks one explicitly.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    # A STATIC library (not OBJECT): its CUDA-language objects would be dropped
    # from the link line of a CXX-only consumer when passed as an object library.
    add_library(TapeCuda STATIC
        ops/cuda_kernels.cu
        ops/cuda_ops.cu
        ops/cuda_ops2.cu
        ops/cuda_vision.cu
    )
    set_target_properties(TapeCuda PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(TapeCuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(Tape INTERFACE TAPE_HAS_CUDA=1)
    target_link_libraries(Tape INTERFACE
        $<BUILD_INTERFACE:TapeCuda>
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
    )
    message(STATUS "Tape: CUDA backend enabled (ops/*.cu via nvcc)")
else()
    target_compile_definitions(Tape INTERFACE TAPE_NO_CUDA=1)
    message(STATUS "Tape: CUDA backend disabled (CPU-only, ops/cuda_stub.hpp)")
endif()

message(STATUS "Tape: header-only; C++26; OpenMP ${OpenMP_CXX_FOUND}")

option(TAPE_BUILD_EXAMPLES "Build the example programs" OFF)
if(TAPE_BUILD_EXAMPLES)
    add_subdirectory(example)
endif()

# ----------------------------------------------------------------------------
# Tests: every program under tests/ is a self-checking executable (exit code 0
# == pass) and is registered with CTest.
#
#   cmake -S . -B build -DTAPE_ENABLE_CUDA=ON
#   cmake --build build -j
#   ctest --test-dir build --output-on-failure
# ----------------------------------------------------------------------------
option(TAPE_BUILD_TESTS "Build the test programs under tests/ and register them with CTest" ON)
if(TAPE_BUILD_TESTS)
    enable_testing()
    find_package(Threads QUIET)

    set(TAPE_TEST_PROGRAMS
        test test2 test3 test4 test5 test6 test7 test8 test9
        model_package utilities linear_ce dp_threads text_multimodal)
    if(TAPE_ENABLE_CUDA)
        # Both need the nvcc-compiled kernels: cuda_parity for the forward
        # graph, cuda_vision_parity for the multimodal/text operators.
        list(APPEND TAPE_TEST_PROGRAMS cuda_parity cuda_vision_parity)
    endif()

    foreach(t IN LISTS TAPE_TEST_PROGRAMS)
        add_executable(tape_${t} tests/${t}.cpp)
        target_link_libraries(tape_${t} PRIVATE Tape::Tape)
        if(Threads_FOUND)
            target_link_libraries(tape_${t} PRIVATE Threads::Threads)
        endif()
        # Some tests touch files relative to the repository root.
        add_test(NAME ${t} COMMAND tape_${t}
                 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    endforeach()

    # tests/vision_kernels.cpp compiles ops/cuda_vision.cu as *host* C++ against
    # the emulated CUDA subset in tests/emu, so it must not link the nvcc
    # objects (they define the same tape_launch_* symbols).  It defines
    # TAPE_NO_CUDA itself before including Tape.hpp.
    add_executable(tape_vision_kernels tests/vision_kernels.cpp)
    target_include_directories(tape_vision_kernels PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/emu)
    if(MSVC)
        # CMake's MSVC feature table stops at cxx_std_23; ask for /std:c++latest.
        target_compile_features(tape_vision_kernels PRIVATE cxx_std_23)
        target_compile_options(tape_vision_kernels PRIVATE /std:c++latest)
        target_compile_definitions(tape_vision_kernels PRIVATE _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_features(tape_vision_kernels PRIVATE cxx_std_26)
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(tape_vision_kernels PRIVATE OpenMP::OpenMP_CXX)
        target_compile_definitions(tape_vision_kernels PRIVATE TAPE_HAS_OPENMP=1)
    endif()
    if(Threads_FOUND)
        target_link_libraries(tape_vision_kernels PRIVATE Threads::Threads)
    endif()
    add_test(NAME vision_kernels COMMAND tape_vision_kernels
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

    # Tokenizer / chat-template / image-preprocessing micro-benchmark (not a test).
    add_executable(tape_bench_text tools/bench_text.cpp)
    target_link_libraries(tape_bench_text PRIVATE Tape::Tape)

    if(TAPE_ENABLE_CUDA)
        # Quantifies what TAPE_TF32=1 costs and where the error comes from
        # (diagnostic, not a test: run it with and without the env var).
        add_executable(tape_tf32_probe tools/tf32_probe.cpp)
        target_link_libraries(tape_tf32_probe PRIVATE Tape::Tape)
    endif()
endif()


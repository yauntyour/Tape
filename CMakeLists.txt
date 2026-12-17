cmake_minimum_required(VERSION 3.27 FATAL_ERROR)

# ----------------------------------------------------------------------------
# C++20 probe source + compiler auto-fallback.
#
# This block runs *before* project() on purpose: the C++ compiler is baked into
# the cache by the detection that project() triggers, so a compiler chosen later
# would never be used.
#
# Behaviour: run the probe below with the compiler CMake would pick anyway
# (`c++` / `g++` / `clang++`).  If it cannot build Tape's language subset, look
# for another compiler installed on the machine (g++-12 ... g++-16,
# clang++-14 ... clang++-20, and plain g++/clang++), take the first one that
# can, and tell the user.  An explicit -DCMAKE_CXX_COMPILER=... or a CXX
# environment variable always wins; -DTAPE_AUTO_COMPILER=OFF disables the
# fallback entirely.
# ----------------------------------------------------------------------------

# What the probe compiles: the language subset Tape.hpp and ops/*.hpp rely on.
# Deliberately no constexpr std::vector: Tape does not use one (the
# compile-time graph check in Tape.hpp is allocation-free), and GCC 11/12
# cannot evaluate it anyway.
set(TAPE_CXX_PROBE_SOURCE [=[
#include <concepts>
#include <cstddef>
#include <span>
#include <string_view>
#include <vector>

static consteval int tape_add(int a, int b) { return a + b; }
static_assert(tape_add(1, 2) == 3, "consteval");

// class-type NTTP with a consteval constructor (Tape's cstr)
struct tape_cstr
{
    char v[4]{};
    consteval tape_cstr(const char (&s)[4]) noexcept
    {
        for (int i = 0; i < 4; ++i) v[i] = s[i];
    }
};
template <tape_cstr> struct tape_sink {};

template <typename T> concept tape_num = std::integral<T>;
template <tape_num T> constexpr T tape_twice(T x) { return x + x; }

int main()
{
    constexpr int a[4] = {1, 2, 3, 4};
    std::span<const int> s{a};
    tape_sink<"abc"> sink;
    std::string_view sv = "xyz";
    (void)sink;
    (void)sv;
    return static_cast<int>(s.size()) + tape_twice(1) - 6;
}
]=])

option(TAPE_AUTO_COMPILER
    "Switch to another installed C++ compiler when the default one cannot build Tape" ON)

if(TAPE_AUTO_COMPILER AND UNIX
   AND NOT DEFINED CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX})
    set(_tape_probe_file "${CMAKE_BINARY_DIR}/tape_cxx_probe.cpp")
    file(WRITE "${_tape_probe_file}" "${TAPE_CXX_PROBE_SOURCE}")

    # true when <compiler> can build the probe (no CMake compiler detection
    # involved: this runs before project(), so the compiler is just an exe)
    function(_tape_compiler_builds_probe compiler out_var)
        execute_process(COMMAND "${compiler}" -std=c++20 -fsyntax-only "${_tape_probe_file}"
                        RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
        if(_rc EQUAL 0)
            set(${out_var} TRUE PARENT_SCOPE)
        else()
            set(${out_var} FALSE PARENT_SCOPE)
        endif()
    endfunction()

    find_program(TAPE_DEFAULT_CXX NAMES c++ g++ clang++)
    mark_as_advanced(TAPE_DEFAULT_CXX)
    set(_tape_default_ok FALSE)
    if(TAPE_DEFAULT_CXX)
        _tape_compiler_builds_probe("${TAPE_DEFAULT_CXX}" _tape_default_ok)
    endif()

    if(NOT _tape_default_ok)
        # Ascending versions: the oldest compiler that works is the closest to
        # what the machine ships, so prefer g++-12 over g++-16 when both exist.
        set(_tape_pick "")
        foreach(_cand g++-12 g++-13 g++-14 g++-15 g++-16
                      clang++-14 clang++-15 clang++-16 clang++-17
                      clang++-18 clang++-19 clang++-20
                      g++ clang++)
            if(NOT _tape_pick)
                string(MAKE_C_IDENTIFIER "${_cand}" _cid)
                find_program(TAPE_AUTO_${_cid} NAMES "${_cand}")
                mark_as_advanced(TAPE_AUTO_${_cid})
                if(TAPE_AUTO_${_cid})
                    set(_ok FALSE)
                    _tape_compiler_builds_probe("${TAPE_AUTO_${_cid}}" _ok)
                    if(_ok)
                        set(_tape_pick "${TAPE_AUTO_${_cid}}")
                    endif()
                endif()
            endif()
        endforeach()
        if(_tape_pick)
            message(STATUS
                "Tape: default C++ compiler '${TAPE_DEFAULT_CXX}' cannot build Tape's "
                "C++20 subset; using '${_tape_pick}' instead "
                "(-DTAPE_AUTO_COMPILER=OFF disables this, "
                "-DCMAKE_CXX_COMPILER=<path> overrides)")
            set(CMAKE_CXX_COMPILER "${_tape_pick}" CACHE FILEPATH "C++ compiler" FORCE)
        else()
            message(STATUS
                "Tape: default C++ compiler '${TAPE_DEFAULT_CXX}' cannot build Tape's "
                "C++20 subset and no alternative compiler was found on PATH")
        endif()
    endif()
endif()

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

# ----------------------------------------------------------------------------
# C++20 — the minimum standard that compiles Tape, applied as an explicit flag.
#
# Measured, not assumed (GCC 16.2, whole tree: 15 test programs + 5 examples):
#   * -std=c++20 : builds clean, ctest 15/15 green;
#   * -std=c++23 / -std=c++26 : build too;
#   * -std=c++17 : fails hard - std::span, `consteval`, requires-clauses,
#     std::ranges, class-type NTTP, std::rotl, std::countr_zero, std::jthread.
# So C++20 is the floor, and asking for exactly that keeps older toolchains
# building (GCC 11+, Clang 14+, MSVC 19.29+; Ubuntu 22.04 ships GCC 11).
# Note GCC 11/12 cannot evaluate a consteval function returning std::vector
# (no constexpr destructor in libstdc++ 11, transient allocation rejected in
# 12), so Tape.hpp validates its static_graph without allocating.
# Opt into a newer mode when you want it:
#   -DTAPE_CXX_FLAG=-std=c++23       (or -std=c++26 / -std=c++2c)
#
# The flag is probed with check_cxx_source_compiles rather than requested via
# target_compile_features(cxx_std_20):
#   * the probe compiles the language subset Tape.hpp / ops/*.hpp actually use
#     (concepts, span, a consteval function, a consteval-constructed class-type
#     NTTP), so a compiler that takes the flag but whose standard library is too
#     old is caught here instead of a wall of template errors later;
#   * an unsupported compiler gets one actionable message instead of CMake's raw
#     "The compiler feature ... is not known to CXX compiler";
#   * `cxx_std_26` (what this file asked for before) only exists from CMake 3.28
#     on, and Ubuntu 22.04 ships CMake 3.27 - there the configure step died
#     before the compiler was ever consulted.
# ----------------------------------------------------------------------------
include(CheckCXXSourceCompiles)

set(TAPE_CXX_FLAG "" CACHE STRING
    "C++ standard flag for Tape (empty = probe -std=c++20 / -std=c++2a, MSVC /std:c++20)")

# The probe source itself is TAPE_CXX_PROBE_SOURCE at the top of this file,
# because the compiler auto-fallback needs it before project().

set(_tape_cxx_flag "")
if(TAPE_CXX_FLAG)
    # Explicit override wins untouched (-DTAPE_CXX_FLAG=-std=c++23 / -std=c++26):
    # nothing is probed and nothing is silently changed.
    set(_tape_cxx_flag "${TAPE_CXX_FLAG}")
    message(STATUS "Tape: C++ standard flag from TAPE_CXX_FLAG: '${_tape_cxx_flag}'")
else()
    # "-std=c++20" is the current spelling, "-std=c++2a" is what older GCC/Clang
    # accept (and what they supported first).  MSVC: /std:c++20.
    if(MSVC)
        set(_tape_cxx_candidates /std:c++20 /std:c++latest)
    else()
        set(_tape_cxx_candidates -std=c++20 -std=c++2a)
    endif()
    foreach(_cand IN LISTS _tape_cxx_candidates)
        if(NOT _tape_cxx_flag)
            string(MAKE_C_IDENTIFIER "${_cand}" _id)
            set(CMAKE_REQUIRED_FLAGS "${_cand}")
            check_cxx_source_compiles("${TAPE_CXX_PROBE_SOURCE}" TAPE_CXX_OK_${_id})
            if(TAPE_CXX_OK_${_id})
                set(_tape_cxx_flag "${_cand}")
            endif()
        endif()
    endforeach()
    unset(CMAKE_REQUIRED_FLAGS)
endif()

if(NOT _tape_cxx_flag)
    # No usable flag at all: look for a newer compiler on PATH so the error can
    # name the exact command instead of just "not supported".
    file(WRITE "${CMAKE_BINARY_DIR}/tape_cxx_probe.cpp" "${TAPE_CXX_PROBE_SOURCE}")
    set(_tape_alt "")
    foreach(_cand g++-16 g++-15 g++-14 g++-13 g++-12 g++-10
                  clang++-20 clang++-19 clang++-18 clang++-16 clang++-15 clang++-14)
        string(MAKE_C_IDENTIFIER "${_cand}" _alt_id)
        find_program(TAPE_CXX_ALT_${_alt_id} NAMES ${_cand})
        mark_as_advanced(TAPE_CXX_ALT_${_alt_id})
        if(TAPE_CXX_ALT_${_alt_id} AND NOT _tape_alt)
            execute_process(
                COMMAND "${TAPE_CXX_ALT_${_alt_id}}" -std=c++20 -fsyntax-only
                        "${CMAKE_BINARY_DIR}/tape_cxx_probe.cpp"
                RESULT_VARIABLE _alt_rc OUTPUT_QUIET ERROR_QUIET)
            if(_alt_rc EQUAL 0)
                set(_tape_alt "${TAPE_CXX_ALT_${_alt_id}}")
            endif()
        endif()
    endforeach()

    set(_tape_alt_hint "")
    if(_tape_alt)
        set(_tape_alt_hint
            "\n  A C++20-capable compiler is already installed: ${_tape_alt}\n"
            "  Point CMake at it (delete the cache first, the compiler is baked in):\n"
            "    rm -rf ${CMAKE_BINARY_DIR}\n"
            "    cmake -S ${CMAKE_CURRENT_SOURCE_DIR} -B ${CMAKE_BINARY_DIR} \\\n"
            "          -DCMAKE_CXX_COMPILER=${_tape_alt} <your other options>\n")
    endif()

    message(FATAL_ERROR
        "Tape requires C++20, but ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\n"
        "(${CMAKE_CXX_COMPILER}) cannot compile it: none of\n"
        "  ${_tape_cxx_candidates}\n"
        "built the configure-time probe (concepts / std::span / consteval).\n"
        "  The automatic compiler fallback (TAPE_AUTO_COMPILER=ON, default on Unix)\n"
        "  runs before project(), so it either found nothing on PATH or was turned\n"
        "  off / overridden by -DCMAKE_CXX_COMPILER.\n"
        "  Minimum toolchains: GCC 11+, Clang 14+, MSVC 19.29+ (VS2019 16.11+).\n"
        "  CMake 3.27+ is enough: the flag is probed by this project, it is not\n"
        "  taken from CMake's feature table.\n"
        "  Ubuntu 22.04: its default GCC 11 is fine; g++-12 also works:\n"
        "    sudo apt install g++-12  &&  cmake -S . -B build -DCMAKE_CXX_COMPILER=g++-12 ...\n"
        "${_tape_alt_hint}"
        "  Or pin the flag yourself: -DTAPE_CXX_FLAG=-std=c++20\n")
endif()

message(STATUS "Tape: C++ standard '${_tape_cxx_flag}' (${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION})")

target_compile_options(Tape INTERFACE $<$<COMPILE_LANGUAGE:CXX>:${_tape_cxx_flag}>)

find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(Tape INTERFACE OpenMP::OpenMP_CXX)
    target_compile_definitions(Tape INTERFACE TAPE_HAS_OPENMP=1)
endif()

# ----------------------------------------------------------------------------
# Optional CPU GEMM backend (OpenBLAS).
#
# ops/matmul.hpp, ops/loss.hpp and ops/vision.hpp take the cblas path when
# TAPE_HAS_OPENBLAS is 1.  That macro is decided here (section 4), never by
# __has_include in the translation unit, so the header view and the link line
# can never disagree.  Two things have to be found for it to be 1: the link
# library and the header directory.  A build can get only one of them (a vcpkg
# tree never populated for the triplet, a configure that forgot the toolchain,
# a system header tree with no library linked into one target) and then every
# FP32 GEMM silently falls back to the portable kernel, so TAPE_REQUIRE_BLAS=ON
# turns that downgrade into a configure error.
#
# Both searches also need guarding on MSVC.  CMake's Windows search uses the
# prefixes "" / "lib" and the suffixes ".dll.lib" / ".lib" / ".a", so with an
# MSYS2 ucrt64/bin on PATH (common on these dev machines) find_library()
# returns D:/x64/msys2/ucrt64/lib/libopenblas.a — a MinGW archive MSVC cannot
# link — and find_path() returns the matching MinGW include dir, which makes
# the headers compile the cblas path against a library that will never link.
# Guards: restrict the search to MSVC's own naming (no "lib" prefix, .lib
# only), reject candidates under a MinGW/MSYS2 root, and prefer explicit
# prefixes (CMAKE_PREFIX_PATH / vcpkg toolchain / -D) over PATH-derived ones.
# ----------------------------------------------------------------------------

# True when <path> lives under an MSYS2/MinGW root: MSVC cannot consume those
# headers or archives, while a genuine MSVC/MinGW build never needs them mixed.
function(tape_is_mingw_root path out_var)
    string(TOLOWER "${path}" _low)
    string(REPLACE "\\" "/" _low "${_low}")
    set(_hit FALSE)
    foreach(_p "/msys2/" "/msys64/" "/msys32/" "/mingw32/" "/mingw64/" "/ucrt64/"
               "/clang32/" "/clang64/" "/clangarm64/" "/usr/")
        string(FIND "${_low}" "${_p}" _i)
        if(NOT _i EQUAL -1)
            set(_hit TRUE)
        endif()
    endforeach()
    set(${out_var} ${_hit} PARENT_SCOPE)
endfunction()

# True when <path> is a BLAS library the active toolchain can link.
function(tape_blas_linkable path out_var)
    set(_ok FALSE)
    if(EXISTS "${path}")
        set(_ok TRUE)
        if(MSVC)
            get_filename_component(_ext "${path}" EXT)
            string(TOLOWER "${_ext}" _ext)
            if(NOT _ext STREQUAL ".lib")
                set(_ok FALSE)          # .a / .dll.a is MinGW-only
            endif()
            tape_is_mingw_root("${path}" _mingw)
            if(_mingw)
                set(_ok FALSE)
            endif()
        endif()
    endif()
    set(${out_var} ${_ok} PARENT_SCOPE)
endfunction()

option(TAPE_REQUIRE_BLAS "Fail configure when no linkable BLAS library + cblas.h is found" OFF)

set(TAPE_BLAS_LIB "")

# 1) find_package(BLAS), trusted only if every absolute entry it reports is
#    linkable by this toolchain.
find_package(BLAS QUIET)
set(_tape_blas_pkg_ok FALSE)
if(BLAS_FOUND)
    set(_tape_blas_pkg_ok TRUE)
    foreach(_l IN LISTS BLAS_LIBRARIES)
        if(IS_ABSOLUTE "${_l}")
            tape_blas_linkable("${_l}" _l_ok)
            if(NOT _l_ok)
                set(_tape_blas_pkg_ok FALSE)
            endif()
        endif()
    endforeach()
endif()
if(_tape_blas_pkg_ok)
    set(TAPE_BLAS_LIB ${BLAS_LIBRARIES})
    message(STATUS "Tape: BLAS found (${BLAS_LIBRARIES})")
else()
    if(BLAS_FOUND)
        message(STATUS "Tape: ignoring find_package(BLAS) result (${BLAS_LIBRARIES}): "
                       "not linkable by ${CMAKE_CXX_COMPILER_ID}")
    endif()

    # 2) our own search.
    set(_tape_saved_lib_prefixes "${CMAKE_FIND_LIBRARY_PREFIXES}")
    set(_tape_saved_lib_suffixes "${CMAKE_FIND_LIBRARY_SUFFIXES}")
    if(MSVC)
        set(CMAKE_FIND_LIBRARY_PREFIXES "")
        set(CMAKE_FIND_LIBRARY_SUFFIXES ".lib")
        # A stale cache entry from an earlier (un-toolchained) configure can
        # still point at the MinGW archive.
        if(TAPE_OPENBLAS)
            tape_blas_linkable("${TAPE_OPENBLAS}" _cached_ok)
            if(NOT _cached_ok)
                message(STATUS "Tape: discarding cached TAPE_OPENBLAS=${TAPE_OPENBLAS} "
                               "(not linkable by MSVC)")
                unset(TAPE_OPENBLAS CACHE)
            endif()
        endif()
    endif()
    find_library(TAPE_OPENBLAS NAMES openblas)
    set(CMAKE_FIND_LIBRARY_PREFIXES "${_tape_saved_lib_prefixes}")
    set(CMAKE_FIND_LIBRARY_SUFFIXES "${_tape_saved_lib_suffixes}")
    if(TAPE_OPENBLAS AND MSVC)
        tape_blas_linkable("${TAPE_OPENBLAS}" _found_ok)
        if(NOT _found_ok)
            message(STATUS "Tape: ignoring OpenBLAS candidate ${TAPE_OPENBLAS}: "
                           "not linkable by MSVC")
            unset(TAPE_OPENBLAS CACHE)
            find_library(TAPE_OPENBLAS NAMES openblas NO_DEFAULT_PATH)
        endif()
    endif()
    if(TAPE_OPENBLAS)
        set(TAPE_BLAS_LIB ${TAPE_OPENBLAS})
        message(STATUS "Tape: OpenBLAS ${TAPE_OPENBLAS}")
    else()
        message(STATUS "Tape: no BLAS; portable blocked GEMM fallback")
    endif()
endif()
# The library half is attached to Tape further down, once the header half is
# known too: both halves go out through the Tape::Blas interface target so that
# no consumer can end up compiling the cblas path without the link library.

# 3) Header half: the same guards.  vcpkg puts the header under
#    include/openblas, system packages under include/.
if(MSVC AND TAPE_CBLAS_INCLUDE_DIR)
    tape_is_mingw_root("${TAPE_CBLAS_INCLUDE_DIR}" _inc_stale)
    if(_inc_stale)
        message(STATUS "Tape: discarding cached TAPE_CBLAS_INCLUDE_DIR=${TAPE_CBLAS_INCLUDE_DIR}")
        unset(TAPE_CBLAS_INCLUDE_DIR CACHE)
    endif()
endif()
if(MSVC)
    # Explicit prefixes first (CMAKE_PREFIX_PATH, vcpkg toolchain, -D).
    find_path(TAPE_CBLAS_INCLUDE_DIR NAMES openblas/cblas.h cblas.h NO_DEFAULT_PATH)
endif()
if(NOT TAPE_CBLAS_INCLUDE_DIR)
    find_path(TAPE_CBLAS_INCLUDE_DIR NAMES openblas/cblas.h cblas.h)
endif()
if(TAPE_CBLAS_INCLUDE_DIR AND MSVC)
    tape_is_mingw_root("${TAPE_CBLAS_INCLUDE_DIR}" _inc_mingw)
    if(_inc_mingw)
        message(STATUS "Tape: ignoring cblas.h in ${TAPE_CBLAS_INCLUDE_DIR}: "
                       "MinGW/MSYS2 headers cannot be paired with MSVC")
        unset(TAPE_CBLAS_INCLUDE_DIR CACHE)
        find_path(TAPE_CBLAS_INCLUDE_DIR NAMES openblas/cblas.h cblas.h NO_DEFAULT_PATH)
    endif()
endif()
if(TAPE_CBLAS_INCLUDE_DIR)
    message(STATUS "Tape: cblas.h in ${TAPE_CBLAS_INCLUDE_DIR}")
else()
    message(STATUS "Tape: no cblas.h on the include path; ops/*.hpp keep the portable GEMM kernel")
endif()

# 4) Bundle both halves into one INTERFACE target.
#
#    ops/*.hpp used to pick the cblas path with __has_include(<openblas/cblas.h>)
#    alone, which is a *per-translation-unit* answer while the link library is a
#    *per-target* property.  A system header tree is on the compiler's default
#    include path, so any target that forgot to link the library (tape_vision_kernels,
#    which deliberately does not link Tape::Tape because it must not pull the
#    nvcc objects) compiled cblas_sgemm / openblas_* calls and then failed with
#    "undefined reference to `cblas_sgemm'" at link time.
#
#    So CMake now decides once, from what it actually found, and every consumer
#    inherits the same answer: TAPE_HAS_OPENBLAS=1 plus the library and the
#    include dir, or TAPE_HAS_OPENBLAS=0 and the portable blocked SIMD kernel.
#    ops/matmul.hpp, ops/loss.hpp and ops/vision.hpp honour a predefined
#    TAPE_HAS_OPENBLAS, so the header and the link line can no longer disagree.
add_library(TapeBlas INTERFACE)
add_library(Tape::Blas ALIAS TapeBlas)
if(TAPE_BLAS_LIB AND TAPE_CBLAS_INCLUDE_DIR)
    set(TAPE_BLAS_ENABLED TRUE)
    target_link_libraries(TapeBlas INTERFACE ${TAPE_BLAS_LIB})
    target_include_directories(TapeBlas INTERFACE ${TAPE_CBLAS_INCLUDE_DIR})
    target_compile_definitions(TapeBlas INTERFACE TAPE_HAS_OPENBLAS=1)
    message(STATUS "Tape: CPU BLAS backend enabled (${TAPE_BLAS_LIB}, TAPE_HAS_OPENBLAS=1)")
else()
    set(TAPE_BLAS_ENABLED FALSE)
    target_compile_definitions(TapeBlas INTERFACE TAPE_HAS_OPENBLAS=0)
    message(STATUS "Tape: CPU BLAS backend disabled (TAPE_HAS_OPENBLAS=0, portable GEMM)")
endif()
target_link_libraries(Tape INTERFACE TapeBlas)

if(TAPE_REQUIRE_BLAS AND NOT TAPE_BLAS_ENABLED)
    message(FATAL_ERROR
        "TAPE_REQUIRE_BLAS=ON but the CPU BLAS backend is incomplete "
        "(library: '${TAPE_BLAS_LIB}', cblas.h dir: '${TAPE_CBLAS_INCLUDE_DIR}').\n"
        "  vcpkg: install openblas:x64-windows and configure with\n"
        "    -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake\n"
        "    (or -DCMAKE_PREFIX_PATH=<vcpkg>/installed/x64-windows)\n"
        "  MinGW/MSYS2 candidates are ignored on MSVC: a MinGW archive or header\n"
        "  tree cannot be linked into an MSVC binary (and Windows CUDA needs the\n"
        "  MSVC host compiler anyway).\n"
        "  Otherwise drop TAPE_REQUIRE_BLAS to accept the portable GEMM fallback.")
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
    # CUDA architectures, chosen *before* enable_language(CUDA).
    #
    # CMake's own default during CUDA compiler detection is 52 (Maxwell), and
    # the guard below only fires when the caller did not pick something, which
    # is exactly the case CMake's default hides: ops/cuda_kernels.cu uses
    # atomicAdd(double *, double), available from sm_60 on, so arch=52 fails
    # the build on any modern GPU.  Ask nvidia-smi for the compute capabilities
    # of the GPUs in this machine and target those (deduplicated); with no GPU
    # visible fall back to 60 (the lowest arch these kernels support).
    # Override any time with -DCMAKE_CUDA_ARCHITECTURES=80;120 ...
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(_tape_cuda_arches "")
        find_program(TAPE_NVIDIA_SMI nvidia-smi)
        if(TAPE_NVIDIA_SMI)
            execute_process(
                COMMAND "${TAPE_NVIDIA_SMI}" --query-gpu=compute_cap --format=csv,noheader
                OUTPUT_VARIABLE _tape_caps ERROR_QUIET RESULT_VARIABLE _tape_rc)
            if(_tape_rc EQUAL 0)
                string(REGEX MATCHALL "[0-9]+\\.[0-9]+" _tape_caps "${_tape_caps}")
                foreach(_c IN LISTS _tape_caps)
                    string(REPLACE "." "" _c "${_c}")
                    list(APPEND _tape_cuda_arches "${_c}")
                endforeach()
                list(REMOVE_DUPLICATES _tape_cuda_arches)
            endif()
        endif()
        if(NOT _tape_cuda_arches)
            set(_tape_cuda_arches "60")
        endif()
        set(CMAKE_CUDA_ARCHITECTURES "${_tape_cuda_arches}" CACHE STRING
            "CUDA architectures (default: the GPUs in this machine, else 60)")
        message(STATUS "Tape: CUDA architectures ${CMAKE_CUDA_ARCHITECTURES}")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    # A STATIC library (not OBJECT): its CUDA-language objects would be dropped
    # from the link line of a CXX-only consumer when passed as an object library.
    add_library(TapeCuda STATIC
        ops/cuda_kernels.cu
        ops/cuda_ops.cu
        ops/cuda_ops2.cu
        ops/cuda_vision.cu
        ops/cuda_meta.cu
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

message(STATUS "Tape: header-only; C++ standard '${_tape_cxx_flag}'; OpenMP ${OpenMP_CXX_FOUND}")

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
        model_package utilities linear_ce dp_threads text_multimodal fusion)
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
    # Same probed C++ standard flag as Tape: this target links Tape::Blas (not
    # Tape::Tape), so it does not inherit Tape's INTERFACE compile options.
    target_compile_options(tape_vision_kernels PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${_tape_cxx_flag}>)
    if(MSVC)
        target_compile_definitions(tape_vision_kernels PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    # BLAS only, never Tape::Tape: this target must not pull the nvcc objects,
    # but it does include ops/vision.hpp, so it needs the same
    # library/include/define bundle as Tape (otherwise the cblas fast path is
    # compiled against a link line that has no -lopenblas).
    target_link_libraries(tape_vision_kernels PRIVATE Tape::Blas)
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

    # Fusion on/off A/B benchmark for the three meta-operator families.
    add_executable(tape_bench_fusion tools/bench_fusion.cpp)
    target_link_libraries(tape_bench_fusion PRIVATE Tape::Tape)

    if(TAPE_ENABLE_CUDA)
        # Quantifies what TAPE_TF32=1 costs and where the error comes from
        # (diagnostic, not a test: run it with and without the env var).
        add_executable(tape_tf32_probe tools/tf32_probe.cpp)
        target_link_libraries(tape_tf32_probe PRIVATE Tape::Tape)
    endif()
endif()


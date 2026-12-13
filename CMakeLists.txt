cmake_minimum_required(VERSION 3.20)
project(vecengine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------------------
# Dependencies via FetchContent
# ---------------------------------------------------------------------------
include(FetchContent)

# Off for Python wheel builds (pyproject.toml) so they skip fetching and
# compiling Catch2 and Google Benchmark.
option(VECENGINE_BUILD_TESTS "Build C++ tests and microbenchmarks" ON)
# Per-section query timers (src/profile.hpp) and the profile_query tool.
# Adds timer calls to the query path, so keep it off for normal builds.
option(VECENGINE_PROFILE "Build with query section timers and profile_query" OFF)
# Compile for the build machine's CPU (-march=native), which turns on the
# AVX-512 kernels where the CPU has them. The result may not run on other CPUs,
# so wheels keep it off.
option(VECENGINE_NATIVE "Compile for the build machine's CPU (-march=native)" OFF)

FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG        v3.5.3
)

FetchContent_Declare(
  benchmark
  GIT_REPOSITORY https://github.com/google/benchmark.git
  GIT_TAG        v1.8.3
)

# Must be set before FetchContent_MakeAvailable to suppress GoogleTest download
set(BENCHMARK_ENABLE_TESTING    OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
set(BENCHMARK_INSTALL_DOCS      OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
  nanobind
  GIT_REPOSITORY https://github.com/wjakob/nanobind.git
  GIT_TAG        v3.1.0
)

if(VECENGINE_BUILD_TESTS)
  FetchContent_MakeAvailable(Catch2 benchmark nanobind)
else()
  FetchContent_MakeAvailable(nanobind)
endif()

# ---------------------------------------------------------------------------
# Compiler flags
# ---------------------------------------------------------------------------
# clang-cl (Windows) takes MSVC-style options: its Release flags already optimize, and
# its -Wall means every warning, so the GCC-style flags are for the GCC-style drivers only.
if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  add_compile_options(/EHsc)
else()
  add_compile_options(
    $<$<CONFIG:Release>:-O3>
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall>
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wextra>
  )
endif()

# AVX2+FMA are x86-only; skip silently on arm64 (Apple Silicon uses NEON).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i686")
  add_compile_options(
    $<$<CONFIG:Release>:-mavx2>
    $<$<CONFIG:Release>:-mfma>
  )
endif()

if(VECENGINE_NATIVE)
  add_compile_options($<$<CONFIG:Release>:-march=native>)
endif()

# ---------------------------------------------------------------------------
# Core static library
# ---------------------------------------------------------------------------
add_library(vecengine_core STATIC
  src/distance.cpp
  src/index.cpp
  src/threads.cpp
  src/flat_index.cpp
  src/ivf_index.cpp
  src/rotation.cpp
  src/metadata.cpp
  src/pq.cpp
  src/kmeans.cpp
  src/refine_index.cpp
  src/index_factory.cpp
  src/id_map.cpp
  src/fast_scan.cpp
  src/hnsw_index.cpp
  src/sq.cpp
  src/sparse_index.cpp
  src/inverted_index.cpp
  src/sparse_approx_index.cpp
  src/fusion.cpp
  src/hybrid_index.cpp
  src/multi_vector_index.cpp
  src/metrics.cpp
  src/vector_store.cpp
  src/bm25.cpp
  src/journal.cpp
)

target_include_directories(vecengine_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_compile_features(vecengine_core PUBLIC cxx_std_20)

# The static lib is linked into the Python shared module, which Linux requires
# to be position-independent code (macOS builds PIC by default).
set_target_properties(vecengine_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(VECENGINE_PROFILE)
  target_compile_definitions(vecengine_core PUBLIC VECENGINE_PROFILE)
  add_executable(profile_query benchmarks/profile_query.cpp)
  target_include_directories(profile_query PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(profile_query PRIVATE vecengine_core)
  add_executable(profile_fastscan benchmarks/profile_fastscan.cpp)
  target_include_directories(profile_fastscan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(profile_fastscan PRIVATE vecengine_core)
endif()

# k-means assignment uses cblas_sgemm when available: Accelerate on Apple (runs
# on the matrix unit), otherwise any BLAS that ships cblas.h (e.g. OpenBLAS).
# Without one it falls back to a scalar scan. PUBLIC link: anything linking the
# static lib needs it too.
if(APPLE)
  target_link_libraries(vecengine_core PUBLIC "-framework Accelerate")
  target_compile_definitions(vecengine_core PRIVATE VECENGINE_USE_BLAS ACCELERATE_NEW_LAPACK)
else()
  find_package(BLAS)
  find_path(CBLAS_INCLUDE_DIR cblas.h PATH_SUFFIXES openblas)
  if(BLAS_FOUND AND CBLAS_INCLUDE_DIR)
    message(STATUS "vecengine: using BLAS (${BLAS_LIBRARIES}) with ${CBLAS_INCLUDE_DIR}/cblas.h")
    target_link_libraries(vecengine_core PUBLIC BLAS::BLAS)
    target_include_directories(vecengine_core PRIVATE ${CBLAS_INCLUDE_DIR})
    target_compile_definitions(vecengine_core PRIVATE VECENGINE_USE_BLAS)
    if(WIN32)
      # Python looks for an extension's DLLs next to it, not on PATH: copy the BLAS DLL
      # beside the module and tests so they (and the stub step, which imports qann) load.
      list(GET BLAS_LIBRARIES 0 _blas_lib)
      get_filename_component(_blas_dir "${_blas_lib}" DIRECTORY)
      find_file(BLAS_DLL NAMES libopenblas.dll openblas.dll HINTS "${_blas_dir}/../bin" "${_blas_dir}")
      file(COPY "${BLAS_DLL}" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")
    endif()
  else()
    message(STATUS "vecengine: no BLAS with cblas.h found; k-means assignment uses the scalar fallback")
  endif()
endif()

if(VECENGINE_BUILD_TESTS)
# ---------------------------------------------------------------------------
# Unit tests (Catch2 v3)
# ---------------------------------------------------------------------------
add_executable(test_vecengine
  tests/test_distance.cpp
  tests/test_serialize.cpp
  tests/test_id_map.cpp
  tests/test_fast_scan.cpp
  tests/test_hnsw.cpp
  tests/test_metric.cpp
  tests/test_ivf_sq.cpp
  tests/test_filter.cpp
  tests/test_rotation.cpp
  tests/test_metadata.cpp
  tests/test_inner_product.cpp
  tests/test_sparse.cpp
  tests/test_fusion.cpp
  tests/test_hybrid.cpp
  tests/test_metrics.cpp
  tests/test_mmap.cpp
  tests/test_multi_vector.cpp
)

target_link_libraries(test_vecengine PRIVATE
  vecengine_core
  Catch2::Catch2WithMain
)

# Lets tests reach internal headers like parallel.hpp.
target_include_directories(test_vecengine PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
# Index files saved by older releases, for format compatibility tests.
target_compile_definitions(test_vecengine PRIVATE QANN_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")

include(CTest)
include(Catch)
catch_discover_tests(test_vecengine)

# ---------------------------------------------------------------------------
# Microbenchmarks (Google Benchmark)
# ---------------------------------------------------------------------------
add_executable(bench_vecengine
  benchmarks/bench_distance.cpp
)

target_link_libraries(bench_vecengine PRIVATE
  vecengine_core
  benchmark::benchmark
)
endif()

# ---------------------------------------------------------------------------
# Python bindings (nanobind)
# ---------------------------------------------------------------------------
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)

nanobind_add_module(vecengine_py
  bindings/python_bindings.cpp
)

target_link_libraries(vecengine_py PRIVATE vecengine_core)

set_target_properties(vecengine_py PROPERTIES
  OUTPUT_NAME "qann"
)

# Type stubs (qann.pyi) for editors and type checkers, generated by importing
# the freshly built module, so they always match the bindings.
nanobind_add_stub(qann_stub
  MODULE qann
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/qann.pyi
  PYTHON_PATH $<TARGET_FILE_DIR:vecengine_py>
  DEPENDS vecengine_py
)

# scikit-build-core sets SKBUILD; the module goes at the wheel root so
# `import qann` finds it. Type checkers only read installed stubs from a
# package, so the stubs ship as the PEP 561 stub package qann-stubs.
if(SKBUILD)
  install(TARGETS vecengine_py LIBRARY DESTINATION .)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/qann.pyi DESTINATION qann-stubs RENAME __init__.pyi)
  target_compile_definitions(vecengine_py PRIVATE QANN_VERSION="${SKBUILD_PROJECT_VERSION_FULL}")
else()
  target_compile_definitions(vecengine_py PRIVATE QANN_VERSION="dev")
endif()

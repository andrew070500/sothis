# Builds the Python module of BeAR (https://github.com/NewStrangeWorlds/BeAR)
# from a pinned, unmodified BeAR commit. Differences from BeAR's own CMakeLists:
#   - all sources are pinned, so a new version cannot change results unnoticed
#   - nvcc comes from NVIDIA's pip packages if the machine has none
#   - MultiNest (Fortran) is not built: SOTHIS samples from Python
#   - the adding-doubling scheme is left out ON THE GPU ONLY (it would need the
#     500 MB cuBLAS library); it works on the CPU, all other schemes on both
cmake_minimum_required(VERSION 3.18)

# nvcc: $SOTHIS_NVCC, else NVIDIA's pip package, else what CMake finds
find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
if(NOT CMAKE_CUDA_COMPILER)
  if(DEFINED ENV{SOTHIS_NVCC})
    set(CMAKE_CUDA_COMPILER "$ENV{SOTHIS_NVCC}")
  else()
    execute_process(
      COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/find_nvcc.py"
      OUTPUT_VARIABLE PIP_NVCC OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(PIP_NVCC)
      set(CMAKE_CUDA_COMPILER "${PIP_NVCC}")
    endif()
  endif()
endif()
message(STATUS "nvcc: ${CMAKE_CUDA_COMPILER}")

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# sm_75 (Turing, e.g. T400) also runs on every newer NVIDIA GPU
set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "oldest GPU generation to build for")

project(sothis_bear LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_CXX_VISIBILITY_PRESET hidden)

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(pybind11 CONFIG REQUIRED)

include(FetchContent)
if(POLICY CMP0169)
  cmake_policy(SET CMP0169 OLD)  # sources are fetched without running their CMakeLists
endif()
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

# Fetch the sources of <name> into <dir>. For work on BeAR itself:
# -DFETCHCONTENT_SOURCE_DIR_BEAR_SRC=/path/to/BeAR
function(fetch name url dir)
  FetchContent_Declare(${name} URL "${url}" SOURCE_DIR "${dir}")
  FetchContent_GetProperties(${name})
  if(NOT ${name}_POPULATED)
    FetchContent_Populate(${name})
  endif()
  string(TOLOWER ${name} lower)
  set(${name}_DIR "${${lower}_SOURCE_DIR}" PARENT_SCOPE)
endfunction()

set(GH https://codeload.github.com)
set(SRC ${CMAKE_BINARY_DIR}/bear)
fetch(bear_src ${GH}/NewStrangeWorlds/BeAR/tar.gz/2ca46442fa6e74882b8ad43ca838c2c471ded895 ${SRC})
# BeAR includes two of its dependencies by their path inside its own folder
fetch(boost_math ${GH}/boostorg/math/tar.gz/ed01dae24893bb69c02c6d599acc74bdb8f46bda ${bear_src_DIR}/_deps/boost_math-src)
fetch(fastchem ${GH}/NewStrangeWorlds/FastChem/tar.gz/0c4b448166e1d0a0f01e3416bf7da0082ef0546e ${bear_src_DIR}/_deps/fastchem-src)
fetch(tomlplusplus ${GH}/marzer/tomlplusplus/tar.gz/refs/tags/v3.4.0 ${CMAKE_BINARY_DIR}/tomlplusplus)
fetch(eigen https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz ${CMAKE_BINARY_DIR}/eigen)
fetch(disort ${GH}/NewStrangeWorlds/DisORT/tar.gz/9d4cef123b2221aec3513ee02b1e6e75809e8ba3 ${CMAKE_BINARY_DIR}/disort)
fetch(adrt ${GH}/NewStrangeWorlds/AddingDoublingRT/tar.gz/01a67a00e969e9fef9268e282477174c4bd75ba7 ${CMAKE_BINARY_DIR}/adrt)

file(GLOB_RECURSE BEAR_CXX ${bear_src_DIR}/src/*.cpp)
file(GLOB_RECURSE BEAR_CUDA ${bear_src_DIR}/src/*.cu)
list(FILTER BEAR_CUDA EXCLUDE REGEX "adding_doubling/adding_doubling_kernels\\.cu$")
file(GLOB_RECURSE FASTCHEM_CXX ${fastchem_DIR}/fastchem_src/*.cpp)
file(GLOB DISORT_CXX ${disort_DIR}/src/*.cpp)
list(FILTER DISORT_CXX EXCLUDE REGEX "python_bindings\\.cpp$")
set(ADRT_CXX)
foreach(f solver planck quadrature phase_matrix)
  list(APPEND ADRT_CXX ${adrt_DIR}/src/${f}.cpp)
endforeach()

set(INCLUDES
  ${boost_math_DIR}/include ${tomlplusplus_DIR}/include ${eigen_DIR}
  ${disort_DIR}/src ${adrt_DIR}/src)

add_library(bear_kernels STATIC ${BEAR_CUDA})
target_include_directories(bear_kernels PRIVATE ${INCLUDES})

pybind11_add_module(_bear MODULE
  ${bear_src_DIR}/python/src/bear_python_wrapper.cpp
  ${CMAKE_CURRENT_LIST_DIR}/no_gpu_adding_doubling.cpp
  ${BEAR_CXX} ${FASTCHEM_CXX} ${DISORT_CXX} ${ADRT_CXX})
set_target_properties(_bear PROPERTIES OUTPUT_NAME bear)  # the name BeAR gives its module
target_compile_definitions(_bear PRIVATE _SETUP_PY EIGEN_NO_DEBUG)  # _SETUP_PY: use the installed pybind11
target_include_directories(_bear PRIVATE ${INCLUDES} ${bear_src_DIR}/src)
target_link_libraries(_bear PRIVATE bear_kernels OpenMP::OpenMP_CXX)

install(TARGETS _bear DESTINATION sothis_bear COMPONENT python)
install(FILES ${bear_src_DIR}/LICENSE DESTINATION sothis_bear RENAME LICENSE.BeAR COMPONENT python)

cmake_minimum_required(VERSION 3.18)
project(gigl_core CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# CMP0104: CMake 3.18+ warns when enable_language(CUDA) is called without
# CMAKE_CUDA_ARCHITECTURES being set. Set it to OFF so CMake does not inject
# any -gencode flags (torch provides its own arch list via TORCH_LIBRARIES).
cmake_policy(SET CMP0104 NEW)
set(CMAKE_CUDA_ARCHITECTURES OFF)

# Enable CUDA only when the toolkit is present; allows the same CMakeLists.txt
# to build on CPU-only machines without requiring nvcc.
include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
  find_program(CMAKE_CUDA_COMPILER nvcc HINTS /usr/local/cuda/bin)
endif()
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

# ---------------------------------------------------------------------------
# Asio: standalone (no Boost), header-only networking, from the system:
# libasio-dev on Ubuntu/Debian, asio on Homebrew. Set ASIO_INCLUDE_DIR to use
# another copy. Targets that use it link the gigl_asio interface library.
# ---------------------------------------------------------------------------
find_path(ASIO_INCLUDE_DIR NAMES asio.hpp)
if(NOT ASIO_INCLUDE_DIR)
  message(
    FATAL_ERROR
      "Cannot find the standalone Asio headers (asio.hpp). Install them with "
      "`sudo apt-get install libasio-dev` on Ubuntu or Debian (or run "
      "`bash gigl-core/requirements/install_cpp_deps.sh`), or "
      "`brew install asio` on macOS. To use another copy, pass "
      "-DASIO_INCLUDE_DIR=<directory that holds asio.hpp>.")
endif()
message(STATUS "Found Asio in ${ASIO_INCLUDE_DIR}")
add_library(gigl_asio INTERFACE)
target_include_directories(gigl_asio SYSTEM INTERFACE "${ASIO_INCLUDE_DIR}")
target_compile_definitions(
  gigl_asio
  INTERFACE ASIO_STANDALONE ASIO_NO_DEPRECATED)

# ---------------------------------------------------------------------------
# FlatBuffers: header-only runtime and the flatc code generator, from the
# system: flatbuffers-compiler and libflatbuffers-dev on Ubuntu/Debian. The
# generated header must come from the same version as the headers. Set
# FLATC_EXECUTABLE and FLATBUFFERS_INCLUDE_DIR to use another copy.
# ---------------------------------------------------------------------------
find_program(FLATC_EXECUTABLE NAMES flatc)
find_path(FLATBUFFERS_INCLUDE_DIR NAMES flatbuffers/flatbuffers.h)
if(NOT FLATC_EXECUTABLE OR NOT FLATBUFFERS_INCLUDE_DIR)
  message(
    FATAL_ERROR
      "Cannot find flatc or the FlatBuffers headers. Install them with "
      "`sudo apt-get install flatbuffers-compiler libflatbuffers-dev`, or pass "
      "-DFLATC_EXECUTABLE=<flatc> -DFLATBUFFERS_INCLUDE_DIR=<directory that holds flatbuffers/>.")
endif()
set(GIGL_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(GIGL_WIRE_SCHEMA "${CMAKE_CURRENT_SOURCE_DIR}/core/networking/wire_format.fbs")
set(GIGL_WIRE_HEADER "${GIGL_GENERATED_DIR}/networking/wire_format_generated.h")
add_custom_command(
  OUTPUT "${GIGL_WIRE_HEADER}"
  COMMAND "${FLATC_EXECUTABLE}" --cpp --scoped-enums -o "${GIGL_GENERATED_DIR}/networking" "${GIGL_WIRE_SCHEMA}"
  DEPENDS "${GIGL_WIRE_SCHEMA}"
  COMMENT "Generating the wire format from wire_format.fbs")
add_custom_target(gigl_wire_format_generated DEPENDS "${GIGL_WIRE_HEADER}")
add_library(gigl_flatbuffers INTERFACE)
target_include_directories(gigl_flatbuffers SYSTEM INTERFACE "${FLATBUFFERS_INCLUDE_DIR}")
target_include_directories(gigl_flatbuffers INTERFACE "${GIGL_GENERATED_DIR}")
add_dependencies(gigl_flatbuffers gigl_wire_format_generated)

# ---------------------------------------------------------------------------
# Torch, threads, and the kernel library shared by every module and test.
# ---------------------------------------------------------------------------
# Locate the torch cmake config by scanning CMAKE_PREFIX_PATH, which
# scikit-build-core sets to the active environment's site-packages.
foreach(_prefix IN LISTS CMAKE_PREFIX_PATH)
  if(NOT TORCH_CMAKE_PREFIX AND EXISTS "${_prefix}/torch/share/cmake")
    set(TORCH_CMAKE_PREFIX "${_prefix}/torch/share/cmake")
  endif()
endforeach()
if(NOT TORCH_CMAKE_PREFIX)
  message(
    FATAL_ERROR
      "Cannot find torch cmake config in CMAKE_PREFIX_PATH: ${CMAKE_PREFIX_PATH}. Run: make install_dev_deps")
endif()
find_package(Torch REQUIRED PATHS "${TORCH_CMAKE_PREFIX}")
find_package(Threads REQUIRED)

set(GIGL_COMPILE_FLAGS -O3 -g -Wall -Wextra -Wno-unused-parameter)
# nvcc does not accept bare -Wall/-Wextra; wrap with -Xcompiler for CUDA.
set(GIGL_COMPILE_FLAGS_CUDA -O3
    -Xcompiler=-g,-Wall,-Wextra,-Wno-unused-parameter)

# Every core/**/*.cpp except the python_* entry points. Each extension module
# links this library, so each gets its own copy of the kernels and their
# registries (hidden visibility keeps the symbols out of the module's exports).
if(CMAKE_CUDA_COMPILER)
  file(
    GLOB_RECURSE _KERNEL_SRCS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/core/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/*.cu")
else()
  file(GLOB_RECURSE _KERNEL_SRCS CONFIGURE_DEPENDS
       "${CMAKE_CURRENT_SOURCE_DIR}/core/*.cpp")
endif()
list(FILTER _KERNEL_SRCS EXCLUDE REGEX ".*/python_[^/]*$")

add_library(gigl_core_kernels STATIC ${_KERNEL_SRCS})
set_target_properties(
  gigl_core_kernels
  PROPERTIES
    POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
target_include_directories(
  gigl_core_kernels
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/core")
target_link_libraries(
  gigl_core_kernels
  PUBLIC "${TORCH_LIBRARIES}" Threads::Threads gigl_asio gigl_flatbuffers)
target_compile_options(
  gigl_core_kernels
  PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${GIGL_COMPILE_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${GIGL_COMPILE_FLAGS_CUDA}>)

# ---------------------------------------------------------------------------
# Extension modules — auto-discovered.
# Files named python_*.cpp under core/ are compiled as pybind11 extension
# modules. Every module links the gigl_core_kernels static library, which holds
# every other core/**/*.cpp. Add a new extension by dropping source files
# here; no changes to this CMakeLists.txt are needed.
# ---------------------------------------------------------------------------
if(CMAKE_CUDA_COMPILER)
  file(
    GLOB_RECURSE _PYTHON_SRCS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/core/python_*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/python_*.cu")
else()
  file(GLOB_RECURSE _PYTHON_SRCS CONFIGURE_DEPENDS
       "${CMAKE_CURRENT_SOURCE_DIR}/core/python_*.cpp")
endif()

if(_PYTHON_SRCS)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

  # Locate the pybind11 cmake config by scanning CMAKE_PREFIX_PATH,
  # which scikit-build-core sets to the active environment's site-packages.
  foreach(_prefix IN LISTS CMAKE_PREFIX_PATH)
    if(NOT pybind11_DIR AND EXISTS "${_prefix}/pybind11/share/cmake/pybind11")
      set(pybind11_DIR "${_prefix}/pybind11/share/cmake/pybind11")
    endif()
  endforeach()

  # pybind11 is provided by the scikit-build-core isolated build env when
  # building a
  # wheel. For direct cmake invocations (make unit_test_cpp), fall back to
  # FetchContent
  # so pybind11 does not need to be pre-installed in the dev venv.
  if(pybind11_DIR)
    find_package(pybind11 CONFIG REQUIRED)
  else()
    include(FetchContent)
    fetchcontent_declare(
      pybind11
      GIT_REPOSITORY https://github.com/pybind/pybind11.git
      GIT_TAG v2.13.6
      GIT_SHALLOW TRUE)
    fetchcontent_makeavailable(pybind11)
  endif()

  # torch_python provides the pybind11 type casters for at::Tensor. It is not
  # included in TORCH_LIBRARIES but is required for extensions that pass
  # tensors across the Python/C++ boundary.
  find_library(
    TORCH_PYTHON_LIBRARY torch_python
    PATHS "${TORCH_INSTALL_PREFIX}/lib"
    REQUIRED)

  foreach(_py_src IN LISTS _PYTHON_SRCS)
    get_filename_component(_stem "${_py_src}" NAME_WE)
    string(REGEX REPLACE "^python_" "" _name "${_stem}")

    pybind11_add_module("${_name}" "${_py_src}")
    target_link_libraries(
      "${_name}"
      PRIVATE gigl_core_kernels "${TORCH_PYTHON_LIBRARY}")
    target_compile_options(
      "${_name}"
      PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${GIGL_COMPILE_FLAGS}>
        $<$<COMPILE_LANGUAGE:CUDA>:${GIGL_COMPILE_FLAGS_CUDA}>)
    # TORCH_EXTENSION_NAME is used in PYBIND11_MODULE() to name the module.
    # PyTorch's own build system sets this; we must define it explicitly here.
    target_compile_definitions(
      "${_name}"
      PRIVATE "TORCH_EXTENSION_NAME=${_name}")
    # Install into gigl_core/ so the .so is importable as gigl_core.<name>.
    install(TARGETS "${_name}" DESTINATION gigl_core)
  endforeach()
endif()

option(GIGL_CORE_BUILD_TESTS "Build C++ unit tests (used by make unit_test_cpp)"
       OFF)
if(GIGL_CORE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

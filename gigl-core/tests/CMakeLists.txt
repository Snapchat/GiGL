include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

# ---------------------------------------------------------------------------
# GoogleTest via FetchContent
# ---------------------------------------------------------------------------
include(FetchContent)
fetchcontent_declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG 58d77fa8070e8cec2dc1ed015d66b454c8d78850 # v1.14.0
  GIT_SHALLOW TRUE)
# Prevent GoogleTest from overriding the compiler's runtime on Windows
# (no-op on Linux/Mac, but required for portable CMake config).
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
fetchcontent_makeavailable(googletest)

# Required for add_test() to register tests with CTest.
enable_testing()

# ---------------------------------------------------------------------------
# Auto-discover test targets
# ---------------------------------------------------------------------------
# Any file named *_test.cpp in this directory (or subdirectories) is
# automatically compiled into its own test binary and registered with CTest.
# To add a new test suite, drop a *_test.cpp file here — no changes to this
# file required.  This matches the *_test.py convention used for Python tests.
if(CMAKE_CUDA_COMPILER)
  file(GLOB_RECURSE TEST_SOURCES "*_test.cpp" "*_test.cu")
else()
  file(GLOB_RECURSE TEST_SOURCES "*_test.cpp")
endif()

# wire_format_test is built below with only the torch-free codec, under
# AddressSanitizer and UBSan; keep it out of the generic loop.
list(FILTER TEST_SOURCES EXCLUDE REGEX ".*/wire_format_test\\.cpp$")

foreach(test_source ${TEST_SOURCES})
  # Derive a unique binary name from the path relative to this directory, e.g.:
  #   foo_test.cpp         → foo_test
  #   sampling/foo_test.cpp → sampling_foo_test
  file(RELATIVE_PATH _rel "${CMAKE_CURRENT_SOURCE_DIR}" "${test_source}")
  string(REPLACE "/" "_" test_name "${_rel}")
  string(REGEX REPLACE "\\.[^.]+$" "" test_name "${test_name}")
  add_executable(${test_name} ${test_source})
  target_link_libraries(${test_name} GTest::gtest_main gigl_core_kernels)
  # add_test registers the binary with CTest. Each *_test binary is one
  # CTest entry; GoogleTest itself reports individual TEST() results inside it.
  add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()

# ---------------------------------------------------------------------------
# wire_format_test: the codec alone (standard library and FlatBuffers only), built with
# AddressSanitizer and UBSan so a decoder over-read or undefined behavior fails
# the test. It links neither gigl_core_kernels nor torch.
# ---------------------------------------------------------------------------
add_executable(wire_format_test wire_format_test.cpp
               ../core/networking/wire_format.cpp)
target_include_directories(
  wire_format_test
  PRIVATE "${CMAKE_SOURCE_DIR}/core" "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(
  wire_format_test
  PRIVATE
    -fsanitize=address,undefined -fno-omit-frame-pointer
    -fno-sanitize-recover=undefined)
target_link_options(
  wire_format_test
  PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
target_link_libraries(wire_format_test PRIVATE GTest::gtest_main gigl_flatbuffers)
add_test(NAME wire_format_test COMMAND wire_format_test)

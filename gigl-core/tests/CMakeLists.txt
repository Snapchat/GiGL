include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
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

# The torch-free tests are built below, under sanitizers; keep them out of the
# generic loop.
set(SANITIZED_TEST_REGEX
    ".*/tests/(networking/[^/]*_test|distributed/[^/]*_messages_test)\\.cpp$")
set(SANITIZED_TEST_SOURCES ${TEST_SOURCES})
list(FILTER SANITIZED_TEST_SOURCES INCLUDE REGEX "${SANITIZED_TEST_REGEX}")
list(FILTER TEST_SOURCES EXCLUDE REGEX "${SANITIZED_TEST_REGEX}")

# Derive a unique binary name from the path relative to this directory, e.g.:
#   foo_test.cpp          -> foo_test
#   sampling/foo_test.cpp -> sampling_foo_test
function(gigl_test_name test_source out_name)
  file(RELATIVE_PATH _rel "${CMAKE_CURRENT_SOURCE_DIR}" "${test_source}")
  string(REPLACE "/" "_" _name "${_rel}")
  string(REGEX REPLACE "\\.[^.]+$" "" _name "${_name}")
  set(${out_name} "${_name}" PARENT_SCOPE)
endfunction()

foreach(test_source ${TEST_SOURCES})
  gigl_test_name("${test_source}" test_name)
  add_executable(${test_name} ${test_source})
  target_link_libraries(${test_name} GTest::gtest_main gigl_core_kernels)
  # add_test registers the binary with CTest. Each *_test binary is one
  # CTest entry; GoogleTest itself reports individual TEST() results inside it.
  add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()

# ---------------------------------------------------------------------------
# The transport and the task messages alone, built with AddressSanitizer and
# UBSan so a decoder over-read or undefined behavior fails the test. Neither the
# library nor its tests link gigl_core_kernels or torch, which keeps these
# sources free of torch.
# ---------------------------------------------------------------------------
file(
  GLOB _SANITIZED_SRCS CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/core/networking/*.cpp"
  "${PROJECT_SOURCE_DIR}/core/distributed/neighbor_messages.cpp"
  "${PROJECT_SOURCE_DIR}/core/distributed/feature_messages.cpp")
set(_SANITIZER_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer)
add_library(gigl_networking_sanitized STATIC ${_SANITIZED_SRCS})
target_include_directories(
  gigl_networking_sanitized
  PUBLIC "${PROJECT_SOURCE_DIR}/core" "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(
  gigl_networking_sanitized
  PUBLIC
    -g -O1 -Wall -Wextra ${_SANITIZER_FLAGS} -fno-sanitize-recover=undefined)
target_link_options(gigl_networking_sanitized PUBLIC ${_SANITIZER_FLAGS})
target_link_libraries(
  gigl_networking_sanitized
  PUBLIC gigl_asio Threads::Threads)

foreach(test_source ${SANITIZED_TEST_SOURCES})
  gigl_test_name("${test_source}" test_name)
  add_executable(${test_name} ${test_source})
  target_link_libraries(
    ${test_name}
    PRIVATE gigl_networking_sanitized GTest::gtest_main)
  add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()

# The layering test reads the #include lines of the sources.
target_compile_definitions(
  networking_layering_test
  PRIVATE GIGL_CORE_SOURCE_DIR="${PROJECT_SOURCE_DIR}/core")

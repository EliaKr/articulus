cmake_minimum_required(VERSION 3.24)

project(articulus VERSION 0.1.0 LANGUAGES CXX)

option(ARTICULUS_BUILD_TESTS "Build Articulus tests" ON)
option(ARTICULUS_BUILD_URDF "Build the optional TinyXML2 URDF loader" ON)
option(ARTICULUS_BUILD_PYTHON "Build the nanobind Python bindings (module articulus._core)" OFF)
option(ARTICULUS_BUILD_PINOCCHIO_TESTS "Build optional Pinocchio comparison tests" OFF)
option(ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS
    "Add optional single-robot Pinocchio rows and simulation comparison benchmark" OFF)
option(ARTICULUS_BUILD_CUDA "Build the native CUDA backend" OFF)
option(ARTICULUS_BUILD_SIMD_TESTS "Build CPU SIMD batch tests" ON)
option(ARTICULUS_ENABLE_SLEEF
    "Use the privately linked SLEEF backend for CPU SIMD transcendental math" ON)
option(ARTICULUS_ENABLE_RUNTIME_VALIDATION
    "Validate public API inputs and workspace state at runtime (enable for development/debugging)"
    OFF)
set(ARTICULUS_CUDA_ARCHITECTURES "native" CACHE STRING
    "CUDA architectures to compile for (native, all, all-major, or a semicolon-separated list)")
option(ARTICULUS_BUILD_BENCHMARKS "Build Articulus CPU/SIMD/CUDA benchmarks" OFF)
option(ARTICULUS_BUILD_EXAMPLES "Build Articulus usage examples" OFF)
option(ARTICULUS_BUILD_DOCS "Build the Doxygen API reference target" OFF)
option(ARTICULUS_BUILD_VIEWER
    "Build the optional web-based visualizer (WebSocket/HTTP server + Three.js frontend). \
Requires the URDF loader's TinyXML2 dependency and POSIX sockets (Linux/macOS)." OFF)
set(ARTICULUS_ASSET_DIR "${CMAKE_CURRENT_SOURCE_DIR}/assets" CACHE PATH
    "Project-local examples, tests, and benchmark assets")
set(ARTICULUS_URDF_ASSET_DIR "${ARTICULUS_ASSET_DIR}/urdf" CACHE PATH
    "Directory containing the project-local URDF assets")
option(ARTICULUS_HIDE_URDF_DEPENDENCIES
    "Embed TinyXML2 in the static Articulus URDF archive when its sources are available" ON)
set(ARTICULUS_DEPENDENCY_MODE "AUTO" CACHE STRING
    "Dependency provider: AUTO, SYSTEM, PREBUILT, or FETCH")
set_property(CACHE ARTICULUS_DEPENDENCY_MODE PROPERTY STRINGS AUTO SYSTEM PREBUILT FETCH)
option(ARTICULUS_FETCH_MISSING_DEPENDENCIES
    "Fetch dependencies missing from an AUTO build" OFF)
option(ARTICULUS_REQUIRE_STATIC_DEPENDENCIES
    "Reject shared TinyXML2, Boost, and Pinocchio targets" ON)
set(ARTICULUS_PREBUILT_PREFIX "" CACHE PATH
    "Prefix containing pre-built dependency CMake packages")
set(ARTICULUS_EIGEN_DIR "" CACHE PATH "Eigen3 package directory")
set(ARTICULUS_TINYXML2_DIR "" CACHE PATH "TinyXML2 package directory")
set(ARTICULUS_PINOCCHIO_DIR "" CACHE PATH "Pinocchio package directory")
set(ARTICULUS_BOOST_DIR "" CACHE PATH "Boost package directory")
set(ARTICULUS_TINYXML2_INCLUDE_DIR "" CACHE PATH "Raw pre-built TinyXML2 include directory")
set(ARTICULUS_TINYXML2_LIBRARY "" CACHE FILEPATH "Raw pre-built TinyXML2 static library")
set(ARTICULUS_TINYXML2_SOURCE_DIR "" CACHE PATH
    "Private TinyXML2 source tree used to embed TinyXML2 in articulus_urdf")

set(ARTICULUS_TINYXML2_GIT_REPOSITORY
    "https://github.com/leethomason/tinyxml2.git" CACHE STRING "TinyXML2 repository")
set(ARTICULUS_TINYXML2_GIT_TAG "11.0.0" CACHE STRING "TinyXML2 git tag")
set(ARTICULUS_EIGEN_GIT_REPOSITORY
    "https://gitlab.com/libeigen/eigen.git" CACHE STRING "Eigen repository")
set(ARTICULUS_EIGEN_GIT_TAG "3.4.0" CACHE STRING "Eigen git tag")
set(ARTICULUS_BOOST_GIT_REPOSITORY
    "https://github.com/boostorg/boost.git" CACHE STRING "Boost repository")
set(ARTICULUS_BOOST_GIT_TAG "boost-1.86.0" CACHE STRING "Boost git tag")
set(ARTICULUS_BOOST_VERSION "1.86.0" CACHE STRING "Boost version used by FETCH mode")
set(ARTICULUS_URDFDOM_HEADERS_GIT_REPOSITORY
    "https://github.com/ros/urdfdom_headers.git" CACHE STRING "urdfdom_headers repository")
set(ARTICULUS_URDFDOM_HEADERS_GIT_TAG "2.1.0" CACHE STRING "urdfdom_headers git tag")
set(ARTICULUS_CONSOLE_BRIDGE_GIT_REPOSITORY
    "https://github.com/ros/console_bridge.git" CACHE STRING "console_bridge repository")
set(ARTICULUS_CONSOLE_BRIDGE_GIT_TAG "1.0.2" CACHE STRING "console_bridge git tag")
set(ARTICULUS_URDFDOM_GIT_REPOSITORY
    "https://github.com/ros/urdfdom.git" CACHE STRING "urdfdom repository")
set(ARTICULUS_URDFDOM_GIT_TAG "5.1.2" CACHE STRING "urdfdom git tag")
set(ARTICULUS_PINOCCHIO_GIT_REPOSITORY
    "https://github.com/stack-of-tasks/pinocchio.git" CACHE STRING "Pinocchio repository")
set(ARTICULUS_PINOCCHIO_GIT_TAG "v4.1.0" CACHE STRING "Pinocchio git tag")
set(ARTICULUS_SLEEF_DIR "" CACHE PATH "SLEEF package directory")
set(ARTICULUS_SLEEF_INCLUDE_DIR "" CACHE PATH
    "Raw pre-built SLEEF include directory")
set(ARTICULUS_SLEEF_LIBRARY "" CACHE FILEPATH
    "Raw pre-built SLEEF static library")
set(ARTICULUS_SLEEF_GIT_REPOSITORY
    "https://github.com/shibatch/sleef.git" CACHE STRING "SLEEF repository")
set(ARTICULUS_SLEEF_GIT_TAG "3.7" CACHE STRING "SLEEF git tag")

if(ARTICULUS_BUILD_PYTHON)
    # The extension module links the static URDF and SIMD-math archives.
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ArticulusOptimization.cmake")
articulus_configure_release_optimization_flags()

if(ARTICULUS_BUILD_DOCS)
    find_package(Doxygen REQUIRED)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_custom_target(articulus_docs
        COMMAND "${DOXYGEN_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/docs/Doxyfile"
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/doxygen/build_search_index.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/docs/api/xml" "${CMAKE_CURRENT_SOURCE_DIR}/docs/api/html"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Generating the Articulus Doxygen API reference and its ranked search index")
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ArticulusDependencies.cmake")
articulus_setup_dependencies()
find_package(Threads REQUIRED)

add_library(articulus INTERFACE)
add_library(articulus::articulus ALIAS articulus)

target_compile_features(articulus INTERFACE cxx_std_17)
target_link_libraries(articulus INTERFACE Threads::Threads)
if(ARTICULUS_ENABLE_RUNTIME_VALIDATION)
    target_compile_definitions(articulus INTERFACE ARTICULUS_ENABLE_RUNTIME_VALIDATION=1)
endif()
articulus_apply_release_optimization_flags(articulus INTERFACE)
target_include_directories(articulus INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Keep the header-only target public interface visible to the build graph.
# Compiler-generated dependency files still provide the precise dependencies
# for included headers; this file set additionally covers headers that are not
# included by every translation unit and newly added headers.
file(GLOB_RECURSE _articulus_public_headers CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/include/articulus/*.hpp")
target_sources(articulus INTERFACE
    FILE_SET articulus_public_headers
    TYPE HEADERS
    BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/include"
    FILES ${_articulus_public_headers}
)

# Interface/header-only targets do not create object rules of their own, and
# some generators do not turn an INTERFACE HEADERS file set into prerequisites
# of every consuming object. Attach the public headers explicitly to each
# Articulus-owned translation unit so any library-header edit rebuilds it.
function(articulus_track_public_headers target)
    if(NOT TARGET "${target}")
        return()
    endif()

    get_target_property(_articulus_sources "${target}" SOURCES)
    if(NOT _articulus_sources OR _articulus_sources MATCHES "-NOTFOUND$")
        return()
    endif()

    foreach(_articulus_source IN LISTS _articulus_sources)
        if(_articulus_source MATCHES "\\$<")
            continue()
        endif()
        if(NOT IS_ABSOLUTE "${_articulus_source}")
            get_filename_component(_articulus_source "${_articulus_source}" ABSOLUTE
                BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
        endif()
        if(EXISTS "${_articulus_source}")
            set_property(SOURCE "${_articulus_source}" APPEND PROPERTY OBJECT_DEPENDS
                "${_articulus_public_headers}")
        endif()
    endforeach()
endfunction()

# Tests exercise the documented invalid-input behavior. Keep that behavior
# enabled for test translation units even though the library's default build
# is optimized for trusted, validated inputs.
function(articulus_enable_test_validation target)
    target_compile_definitions(${target} PRIVATE ARTICULUS_ENABLE_RUNTIME_VALIDATION=1)
endfunction()

if(ARTICULUS_SLEEF_TARGET)
    add_library(articulus_private_simd_math STATIC src/simd/math.cpp)
    articulus_track_public_headers(articulus_private_simd_math)
    target_compile_features(articulus_private_simd_math PRIVATE cxx_std_17)
    target_include_directories(articulus_private_simd_math PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(ARTICULUS_SLEEF_INCLUDE_DIR)
        target_include_directories(articulus_private_simd_math PRIVATE
            "${ARTICULUS_SLEEF_INCLUDE_DIR}")
    endif()
    target_compile_definitions(articulus_private_simd_math PRIVATE ARTICULUS_USE_SLEEF=1)
    articulus_apply_release_optimization_flags(articulus_private_simd_math PRIVATE)

    # The current Pack implementation uses AVX2 as its native x86 storage
    # type. Compile the wrapper with AVX2 explicitly so it also works in a
    # Debug build where Articulus' Release-only -march setting is absent.
    if(MSVC AND CMAKE_SIZEOF_VOID_P EQUAL 8)
        target_compile_options(articulus_private_simd_math PRIVATE /arch:AVX2)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang|IntelLLVM|Intel|NVHPC"
        AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|i.86)$")
        target_compile_options(articulus_private_simd_math PRIVATE -mavx2)
    endif()

    # SLEEF remains an implementation dependency: no SLEEF headers or types
    # are present in Articulus' public API. It is linked as a static target so
    # consumers never need to discover or link a shared SLEEF library.
    target_link_libraries(articulus_private_simd_math PRIVATE ${ARTICULUS_SLEEF_TARGET})
    target_link_libraries(articulus INTERFACE articulus_private_simd_math)
    target_link_libraries(articulus INTERFACE
        "$<LINK_ONLY:${ARTICULUS_SLEEF_TARGET}>")
    target_compile_definitions(articulus INTERFACE ARTICULUS_USE_SLEEF=1)
endif()

if(ARTICULUS_BUILD_URDF OR ARTICULUS_BUILD_PINOCCHIO_TESTS
    OR ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS)
    if(ARTICULUS_TINYXML2_TARGET)
        set(_articulus_urdf_sources src/urdf.cpp)
        set(_articulus_tinyxml2_embedded OFF)
        if(ARTICULUS_HIDE_URDF_DEPENDENCIES
            AND ARTICULUS_TINYXML2_SOURCE_DIR
            AND EXISTS "${ARTICULUS_TINYXML2_SOURCE_DIR}/tinyxml2.cpp")
            add_library(articulus_private_tinyxml2 OBJECT
                "${ARTICULUS_TINYXML2_SOURCE_DIR}/tinyxml2.cpp")
            target_compile_features(articulus_private_tinyxml2 PRIVATE cxx_std_11)
            target_compile_definitions(articulus_private_tinyxml2 PRIVATE _FILE_OFFSET_BITS=64)
            target_include_directories(articulus_private_tinyxml2 PRIVATE
                "${ARTICULUS_TINYXML2_SOURCE_DIR}")
            list(APPEND _articulus_urdf_sources
                $<TARGET_OBJECTS:articulus_private_tinyxml2>)
            set(_articulus_tinyxml2_embedded ON)
            message(STATUS "Embedding TinyXML2 in the static articulus_urdf archive")
        elseif(ARTICULUS_HIDE_URDF_DEPENDENCIES)
            message(WARNING
                "TinyXML2 sources were not provided; articulus_urdf will retain a private "
                "static link to the TinyXML2 archive. Set ARTICULUS_TINYXML2_SOURCE_DIR "
                "to make the parser archive self-contained.")
        endif()

        add_library(articulus_urdf STATIC ${_articulus_urdf_sources})
        add_library(articulus::urdf ALIAS articulus_urdf)
        articulus_track_public_headers(articulus_urdf)
        target_compile_features(articulus_urdf PUBLIC cxx_std_17)
        target_link_libraries(articulus_urdf PUBLIC articulus)
        if(_articulus_tinyxml2_embedded)
            target_include_directories(articulus_urdf PRIVATE
                "${ARTICULUS_TINYXML2_SOURCE_DIR}")
        endif()
        if(NOT _articulus_tinyxml2_embedded)
            target_link_libraries(articulus_urdf PRIVATE ${ARTICULUS_TINYXML2_TARGET})
        endif()
        target_include_directories(articulus_urdf PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>
        )
    else()
        message(WARNING "A suitable TinyXML2 target was not found; the URDF loader will not be built")
    endif()
endif()

if(ARTICULUS_BUILD_VIEWER)
    if(ARTICULUS_TINYXML2_TARGET)
        add_library(articulus_viewer STATIC
            src/viz/geometry.cpp
            src/viz/net/ws_server.cpp
            src/viz/viewer.cpp)
        add_library(articulus::viewer ALIAS articulus_viewer)
        articulus_track_public_headers(articulus_viewer)
        target_compile_features(articulus_viewer PUBLIC cxx_std_17)
        target_link_libraries(articulus_viewer PUBLIC articulus)
        target_link_libraries(articulus_viewer PRIVATE
            ${ARTICULUS_TINYXML2_TARGET} Threads::Threads)
        target_compile_definitions(articulus_viewer PRIVATE
            ARTICULUS_VIEWER_FRONTEND_DIR="${CMAKE_CURRENT_SOURCE_DIR}/src/viz/frontend")
    else()
        message(WARNING
            "A suitable TinyXML2 target was not found; the optional viewer will not be built")
    endif()
endif()

if(ARTICULUS_BUILD_CUDA)
    # Let CMake detect the local GPU by default. An explicit
    # CMAKE_CUDA_ARCHITECTURES value still takes precedence, which is useful
    # for cross-compilation, CI, and builds targeting multiple GPU families.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES "${ARTICULUS_CUDA_ARCHITECTURES}")
    endif()
    message(STATUS "Articulus CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(_articulus_cuda_sources
        src/cuda/batch.cu
        src/cuda/aba.cu
        src/cuda/center_of_mass.cu
        src/cuda/configuration.cu
        src/cuda/crba.cu
        src/cuda/derivatives.cu
        src/cuda/jacobian.cu
        src/cuda/jacobian_time_derivative.cu
        src/cuda/kinematics.cu
        src/cuda/rnea.cu
    )
    add_library(articulus_cuda STATIC ${_articulus_cuda_sources})
    add_library(articulus::cuda ALIAS articulus_cuda)
    articulus_track_public_headers(articulus_cuda)
    target_compile_features(articulus_cuda PUBLIC cxx_std_17)
    set_target_properties(articulus_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_compile_options(articulus_cuda PUBLIC
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    target_link_libraries(articulus_cuda PUBLIC articulus CUDA::cudart)
endif()

if(ARTICULUS_BUILD_PYTHON)
    add_subdirectory(python)
endif()

if(ARTICULUS_BUILD_BENCHMARKS)
    function(articulus_configure_host_benchmark target source)
        add_executable(${target} ${source})
        articulus_track_public_headers(${target})
        target_include_directories(${target} PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks")
        target_link_libraries(${target} PRIVATE articulus)

        if(TARGET articulus_urdf AND EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
            target_compile_definitions(${target} PRIVATE
                ARTICULUS_BENCHMARK_HAS_URDF=1
                ARTICULUS_BENCHMARK_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
            target_link_libraries(${target} PRIVATE articulus::urdf)
        endif()

        if(ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS AND ARTICULUS_PINOCCHIO_TARGET)
            target_compile_definitions(${target} PRIVATE
                ARTICULUS_BENCHMARK_HAS_PINOCCHIO=1)
            target_link_libraries(${target} PRIVATE
                ${ARTICULUS_PINOCCHIO_TARGET})
        elseif(ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS)
            message(STATUS
                "Pinocchio benchmark rows require a suitable static Pinocchio target")
        endif()
    endfunction()

    articulus_configure_host_benchmark(
        articulus_rnea_benchmark benchmarks/rnea_benchmark.cpp)
    articulus_configure_host_benchmark(
        articulus_aba_benchmark benchmarks/aba_benchmark.cpp)
    articulus_configure_host_benchmark(
        articulus_crba_benchmark benchmarks/crba_benchmark.cpp)
    articulus_configure_host_benchmark(
        articulus_kinematics_benchmark benchmarks/kinematics_benchmark.cpp)
    articulus_configure_host_benchmark(
        articulus_derivatives_benchmark benchmarks/derivatives_benchmark.cpp)
    articulus_configure_host_benchmark(
        articulus_com_benchmark benchmarks/center_of_mass_benchmark.cpp)

    if(ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS AND ARTICULUS_PINOCCHIO_TARGET)
        articulus_configure_host_benchmark(
            articulus_simulation_benchmark benchmarks/simulation_benchmark.cpp)
    endif()

    if(TARGET articulus_cuda)
        add_executable(articulus_cuda_benchmark benchmarks/cuda_benchmark.cu)
        articulus_track_public_headers(articulus_cuda_benchmark)
        target_include_directories(articulus_cuda_benchmark PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks")
        target_link_libraries(articulus_cuda_benchmark PRIVATE articulus::cuda)
        set_target_properties(articulus_cuda_benchmark PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        if(TARGET articulus_urdf AND EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
            target_compile_definitions(articulus_cuda_benchmark PRIVATE
                ARTICULUS_BENCHMARK_HAS_URDF=1
                ARTICULUS_BENCHMARK_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
            target_link_libraries(articulus_cuda_benchmark PRIVATE articulus::urdf)
        endif()
    endif()
endif()

if(ARTICULUS_BUILD_EXAMPLES)
    add_executable(articulus_cpu_example examples/cpu_single_robot.cpp)
    articulus_track_public_headers(articulus_cpu_example)
    target_include_directories(articulus_cpu_example PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/examples")
    target_link_libraries(articulus_cpu_example PRIVATE articulus)

    add_executable(articulus_simd_example examples/simd_batch.cpp)
    articulus_track_public_headers(articulus_simd_example)
    target_include_directories(articulus_simd_example PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/examples")
    target_link_libraries(articulus_simd_example PRIVATE articulus)

    if(TARGET articulus_urdf AND EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
        add_executable(articulus_urdf_example examples/urdf_robots.cpp)
        articulus_track_public_headers(articulus_urdf_example)
        target_include_directories(articulus_urdf_example PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/examples")
        target_compile_definitions(articulus_urdf_example PRIVATE
            ARTICULUS_EXAMPLE_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
        target_link_libraries(articulus_urdf_example PRIVATE articulus::urdf)
    endif()

    if(TARGET articulus_cuda)
        add_executable(articulus_cuda_example examples/cuda_batch.cu)
        articulus_track_public_headers(articulus_cuda_example)
        target_include_directories(articulus_cuda_example PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/examples")
        target_link_libraries(articulus_cuda_example PRIVATE articulus::cuda)
        set_target_properties(articulus_cuda_example PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    endif()

    if(TARGET articulus_viewer AND TARGET articulus_urdf AND EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
        add_executable(articulus_viewer_example examples/viewer_demo.cpp)
        articulus_track_public_headers(articulus_viewer_example)
        target_include_directories(articulus_viewer_example PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/examples")
        target_compile_definitions(articulus_viewer_example PRIVATE
            ARTICULUS_EXAMPLE_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
        target_link_libraries(articulus_viewer_example PRIVATE
            articulus::viewer articulus::urdf)
    endif()
endif()

# The guided examples in examples/cpp (mirrored in examples/python): each one runs headless by default,
# checks its own results, and takes --viewer to watch it in a browser when the viewer is built.
if(ARTICULUS_BUILD_EXAMPLES AND TARGET articulus_urdf AND EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
    file(GLOB _articulus_guided_examples "${CMAKE_CURRENT_SOURCE_DIR}/examples/cpp/[0-9][0-9]_*.cpp")
    list(SORT _articulus_guided_examples)
    foreach(_source IN LISTS _articulus_guided_examples)
        get_filename_component(_name "${_source}" NAME_WE)
        add_executable(articulus_example_${_name} "${_source}")
        articulus_track_public_headers(articulus_example_${_name})
        target_include_directories(articulus_example_${_name} PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/examples")
        target_compile_definitions(articulus_example_${_name} PRIVATE
            ARTICULUS_EXAMPLE_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
        target_link_libraries(articulus_example_${_name} PRIVATE articulus::urdf)
        if(TARGET articulus_viewer)
            target_compile_definitions(articulus_example_${_name} PRIVATE ARTICULUS_EXAMPLE_HAS_VIEWER=1)
            target_link_libraries(articulus_example_${_name} PRIVATE articulus::viewer)
        endif()
        if(ARTICULUS_BUILD_TESTS)
            add_test(NAME articulus_example_${_name} COMMAND articulus_example_${_name})
        endif()
    endforeach()
    if(ARTICULUS_BUILD_TESTS)
        # The variants of the examples that the default run does not exercise.
        if(TARGET articulus_example_03_floating_base_simulation)
            add_test(NAME articulus_example_03_floating_base_simulation_ground
                COMMAND articulus_example_03_floating_base_simulation --support ground)
        endif()
        if(TARGET articulus_example_04_inverse_kinematics)
            add_test(NAME articulus_example_04_inverse_kinematics_position_only
                COMMAND articulus_example_04_inverse_kinematics --position-only --targets 3)
        endif()
    endif()
endif()

if(ARTICULUS_BUILD_TESTS)
    enable_testing()

    add_executable(articulus_core_tests
        tests/core/main.cpp
        tests/core/spatial_tests.cpp
        tests/core/model_tests.cpp
        tests/core/rnea_tests.cpp
        tests/core/kinematics_tests.cpp
        tests/core/jacobian_tests.cpp
        tests/core/center_of_mass_tests.cpp
        tests/core/mimic_tests.cpp
        tests/core/aba_tests.cpp
        tests/core/crba_tests.cpp
        tests/core/configuration_tests.cpp
        tests/core/allocation_tests.cpp
        tests/core/error_tests.cpp)
    articulus_enable_test_validation(articulus_core_tests)
    articulus_track_public_headers(articulus_core_tests)
    target_link_libraries(articulus_core_tests PRIVATE articulus)
    add_test(NAME articulus_core_tests COMMAND articulus_core_tests)
    set_tests_properties(articulus_core_tests PROPERTIES LABELS "cpu")

    # Structural errors (topology, names, limits, sizes) must be reported in
    # every build. Unlike the other test targets, these deliberately do not
    # force runtime validation on, so they exercise the shipped default.
    add_executable(articulus_structural_tests tests/structural/core_tests.cpp)
    articulus_track_public_headers(articulus_structural_tests)
    target_link_libraries(articulus_structural_tests PRIVATE articulus)
    add_test(NAME articulus_structural_tests COMMAND articulus_structural_tests)
    set_tests_properties(articulus_structural_tests PROPERTIES LABELS "cpu;structural")

    add_executable(articulus_core_property_tests
        tests/core/property/main.cpp
        tests/core/property/manifold_tests.cpp
        tests/core/property/algorithm_tests.cpp)
    articulus_enable_test_validation(articulus_core_property_tests)
    articulus_track_public_headers(articulus_core_property_tests)
    target_link_libraries(articulus_core_property_tests PRIVATE articulus)
    add_test(NAME articulus_core_property_tests COMMAND articulus_core_property_tests)
    set_tests_properties(articulus_core_property_tests PROPERTIES LABELS "cpu;property")

    if(ARTICULUS_BUILD_SIMD_TESTS)
        add_executable(articulus_simd_tests
            tests/simd/main.cpp
            tests/simd/pack_tests.cpp
            tests/simd/configuration_tests.cpp
            tests/simd/kinematics_tests.cpp
            tests/simd/axis_specialization_tests.cpp
            tests/simd/jacobian_tests.cpp
            tests/simd/center_of_mass_tests.cpp
            tests/simd/rnea_tests.cpp
            tests/simd/aba_tests.cpp
            tests/simd/crba_tests.cpp
            tests/simd/derivatives_tests.cpp
            tests/simd/mimic_tests.cpp
            tests/simd/batch_tests.cpp
            tests/simd/batch_size_tests.cpp
            tests/simd/allocation_tests.cpp
            tests/simd/error_tests.cpp)
        articulus_enable_test_validation(articulus_simd_tests)
        target_link_libraries(articulus_simd_tests PRIVATE articulus)
        if(TARGET articulus_urdf AND EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
            target_sources(articulus_simd_tests PRIVATE tests/simd/asset_tests.cpp)
            target_compile_definitions(articulus_simd_tests PRIVATE
                ARTICULUS_SIMD_HAS_URDF_ASSETS=1
                ARTICULUS_ASSET_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
            target_link_libraries(articulus_simd_tests PRIVATE articulus::urdf)
        endif()
        articulus_track_public_headers(articulus_simd_tests)
        add_test(NAME articulus_simd_tests COMMAND articulus_simd_tests)
        set_tests_properties(articulus_simd_tests PROPERTIES LABELS "simd")

        add_executable(articulus_simd_structural_tests tests/structural/simd_tests.cpp)
        articulus_track_public_headers(articulus_simd_structural_tests)
        target_link_libraries(articulus_simd_structural_tests PRIVATE articulus)
        add_test(NAME articulus_simd_structural_tests COMMAND articulus_simd_structural_tests)
        set_tests_properties(articulus_simd_structural_tests PROPERTIES LABELS "simd;structural")
    endif()

    if(TARGET articulus_cuda)
        set(_articulus_cuda_test_target articulus::cuda)
        if(NOT ARTICULUS_ENABLE_RUNTIME_VALIDATION)
            # Keep the production CUDA target on the fast unchecked path. The
            # CUDA error tests need a separate checked backend because the
            # validation code is compiled into the .cu entry points.
            add_library(articulus_cuda_test_backend STATIC ${_articulus_cuda_sources})
            articulus_track_public_headers(articulus_cuda_test_backend)
            target_compile_features(articulus_cuda_test_backend PUBLIC cxx_std_17)
            set_target_properties(articulus_cuda_test_backend PROPERTIES
                CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            target_compile_options(articulus_cuda_test_backend PUBLIC
                $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
            target_compile_definitions(articulus_cuda_test_backend PRIVATE
                ARTICULUS_ENABLE_RUNTIME_VALIDATION=1)
            target_link_libraries(articulus_cuda_test_backend PUBLIC articulus CUDA::cudart)
            set(_articulus_cuda_test_target articulus_cuda_test_backend)
        endif()

        add_executable(articulus_cuda_tests
            tests/cuda/main.cu
            tests/cuda/center_of_mass_tests.cu
            tests/cuda/jacobian_tests.cu
            tests/cuda/configuration_tests.cu
            tests/cuda/aba_tests.cu
            tests/cuda/crba_tests.cu
            tests/cuda/derivatives_tests.cu
            tests/cuda/mimic_tests.cu
            tests/cuda/model_tests.cu
            tests/cuda/kinematics_tests.cu
            tests/cuda/axis_specialization_tests.cu
            tests/cuda/rnea_tests.cu
            tests/cuda/batch_size_tests.cu
            tests/cuda/error_tests.cu)
        articulus_enable_test_validation(articulus_cuda_tests)
        target_link_libraries(articulus_cuda_tests PRIVATE ${_articulus_cuda_test_target})
        set_target_properties(articulus_cuda_tests PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        if(TARGET articulus_urdf AND EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
            target_sources(articulus_cuda_tests PRIVATE tests/cuda/asset_tests.cu)
            target_compile_definitions(articulus_cuda_tests PRIVATE
                ARTICULUS_CUDA_HAS_URDF_ASSETS=1
                ARTICULUS_ASSET_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
            target_link_libraries(articulus_cuda_tests PRIVATE articulus::urdf)
        endif()
        articulus_track_public_headers(articulus_cuda_tests)
        add_test(NAME articulus_cuda_tests COMMAND articulus_cuda_tests)
        set_tests_properties(articulus_cuda_tests PROPERTIES SKIP_RETURN_CODE 77 LABELS "cuda")

        # The production backend (validation off by default), not the checked
        # test backend: structural checks must hold there.
        add_executable(articulus_cuda_structural_tests tests/structural/cuda_tests.cu)
        target_link_libraries(articulus_cuda_structural_tests PRIVATE articulus::cuda)
        set_target_properties(articulus_cuda_structural_tests PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        articulus_track_public_headers(articulus_cuda_structural_tests)
        add_test(NAME articulus_cuda_structural_tests COMMAND articulus_cuda_structural_tests)
        set_tests_properties(articulus_cuda_structural_tests PROPERTIES
            SKIP_RETURN_CODE 77 LABELS "cuda;structural")
    endif()

    if(TARGET articulus_urdf)
        add_executable(articulus_urdf_tests
            tests/urdf/main.cpp
            tests/urdf/parser_tests.cpp
            tests/urdf/model_tests.cpp
            tests/urdf/kinematics_tests.cpp)
        articulus_enable_test_validation(articulus_urdf_tests)
        articulus_track_public_headers(articulus_urdf_tests)
        target_compile_definitions(articulus_urdf_tests PRIVATE
            ARTICULUS_ASSET_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
        target_link_libraries(articulus_urdf_tests PRIVATE articulus::urdf)
        add_test(NAME articulus_urdf_tests COMMAND articulus_urdf_tests)
        set_tests_properties(articulus_urdf_tests PROPERTIES LABELS "urdf")

        if(EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
            add_executable(articulus_asset_tests
                tests/assets/main.cpp
                tests/assets/algorithm_tests.cpp)
            articulus_enable_test_validation(articulus_asset_tests)
            articulus_track_public_headers(articulus_asset_tests)
            target_compile_definitions(articulus_asset_tests PRIVATE
                ARTICULUS_ASSET_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
            target_link_libraries(articulus_asset_tests PRIVATE articulus::urdf)
            add_test(NAME articulus_asset_tests COMMAND articulus_asset_tests)
            set_tests_properties(articulus_asset_tests PROPERTIES LABELS "urdf;assets")
        endif()

        if(ARTICULUS_BUILD_PINOCCHIO_TESTS)
            if(ARTICULUS_PINOCCHIO_TARGET)
                add_executable(articulus_pinocchio_tests
                    tests/pinocchio/main.cpp
                    tests/pinocchio/center_of_mass_tests.cpp
                    tests/pinocchio/configuration_tests.cpp
                    tests/pinocchio/dynamics_tests.cpp
                    tests/pinocchio/kinematics_tests.cpp
                    tests/pinocchio/manifold_tests.cpp)
                articulus_enable_test_validation(articulus_pinocchio_tests)
                articulus_track_public_headers(articulus_pinocchio_tests)
                target_compile_definitions(articulus_pinocchio_tests PRIVATE
                    ARTICULUS_ASSET_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
                target_link_libraries(articulus_pinocchio_tests PRIVATE
                    articulus::urdf ${ARTICULUS_PINOCCHIO_TARGET}
                )
                add_test(NAME articulus_pinocchio_tests COMMAND articulus_pinocchio_tests)
                set_tests_properties(articulus_pinocchio_tests PROPERTIES LABELS "pinocchio")

                if(EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
                    add_executable(
                        articulus_asset_pinocchio_tests
                        tests/assets/pinocchio_main.cpp
                        tests/assets/pinocchio_algorithm_tests.cpp)
                    articulus_enable_test_validation(articulus_asset_pinocchio_tests)
                    articulus_track_public_headers(articulus_asset_pinocchio_tests)
                    target_compile_definitions(articulus_asset_pinocchio_tests PRIVATE
                        ARTICULUS_ASSET_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
                    target_link_libraries(articulus_asset_pinocchio_tests PRIVATE
                        articulus::urdf ${ARTICULUS_PINOCCHIO_TARGET})
                    add_test(NAME articulus_asset_pinocchio_tests
                        COMMAND articulus_asset_pinocchio_tests)
                    set_tests_properties(articulus_asset_pinocchio_tests
                        PROPERTIES LABELS "pinocchio;assets")
                endif()
            else()
                message(STATUS "Pinocchio was not found; comparison tests will not be built")
            endif()
        endif()
    endif()
endif()

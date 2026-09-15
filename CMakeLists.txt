cmake_minimum_required(VERSION 3.24)

project(articulus VERSION 0.1.0 LANGUAGES CXX)

option(ARTICULUS_BUILD_TESTS "Build Articulus tests" ON)
option(ARTICULUS_BUILD_URDF "Build the optional TinyXML2 URDF loader" ON)
option(ARTICULUS_BUILD_PINOCCHIO_TESTS "Build optional Pinocchio comparison tests" OFF)
option(ARTICULUS_BUILD_CUDA "Build the native CUDA backend" OFF)
option(ARTICULUS_BUILD_BENCHMARKS "Build dependency-free microbenchmarks" OFF)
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

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ArticulusOptimization.cmake")
articulus_configure_release_optimization_flags()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ArticulusDependencies.cmake")
articulus_setup_dependencies()

add_library(articulus INTERFACE)
add_library(articulus::articulus ALIAS articulus)

target_compile_features(articulus INTERFACE cxx_std_17)
articulus_apply_release_optimization_flags(articulus INTERFACE)
target_include_directories(articulus INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(ARTICULUS_BUILD_URDF OR ARTICULUS_BUILD_PINOCCHIO_TESTS)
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

if(ARTICULUS_BUILD_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(articulus_cuda STATIC src/cuda/batch.cu)
    add_library(articulus::cuda ALIAS articulus_cuda)
    target_compile_features(articulus_cuda PUBLIC cxx_std_17)
    set_target_properties(articulus_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_compile_options(articulus_cuda PUBLIC
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    target_link_libraries(articulus_cuda PUBLIC articulus CUDA::cudart)
endif()

if(ARTICULUS_BUILD_BENCHMARKS)
    add_executable(articulus_rnea_benchmark benchmarks/rnea_benchmark.cpp)
    target_link_libraries(articulus_rnea_benchmark PRIVATE articulus)
endif()

if(ARTICULUS_BUILD_TESTS)
    enable_testing()

    add_executable(articulus_core_tests tests/core_tests.cpp)
    target_link_libraries(articulus_core_tests PRIVATE articulus)
    add_test(NAME articulus_core_tests COMMAND articulus_core_tests)

    add_executable(articulus_core_property_tests tests/core_property_tests.cpp)
    target_link_libraries(articulus_core_property_tests PRIVATE articulus)
    add_test(NAME articulus_core_property_tests COMMAND articulus_core_property_tests)

    if(TARGET articulus_cuda)
        add_executable(articulus_cuda_tests tests/cuda_tests.cu)
        target_link_libraries(articulus_cuda_tests PRIVATE articulus::cuda)
        set_target_properties(articulus_cuda_tests PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME articulus_cuda_tests COMMAND articulus_cuda_tests)
        set_tests_properties(articulus_cuda_tests PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    if(TARGET articulus_urdf)
        add_executable(articulus_urdf_tests tests/urdf_tests.cpp)
        target_link_libraries(articulus_urdf_tests PRIVATE articulus::urdf)
        add_test(NAME articulus_urdf_tests COMMAND articulus_urdf_tests)

        if(ARTICULUS_BUILD_PINOCCHIO_TESTS)
            if(ARTICULUS_PINOCCHIO_TARGET)
                add_executable(articulus_pinocchio_tests tests/pinocchio_tests.cpp)
                target_link_libraries(articulus_pinocchio_tests PRIVATE
                    articulus::urdf ${ARTICULUS_PINOCCHIO_TARGET}
                )
                add_test(NAME articulus_pinocchio_tests COMMAND articulus_pinocchio_tests)
            else()
                message(STATUS "Pinocchio was not found; comparison tests will not be built")
            endif()
        endif()
    endif()
endif()

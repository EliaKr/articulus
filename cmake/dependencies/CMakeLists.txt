cmake_minimum_required(VERSION 3.24)

# This is deliberately a separate CMake project. Its install prefix is a
# private artifact cache and is never the Articulus install prefix.
if(NOT CMAKE_INSTALL_PREFIX)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_BINARY_DIR}/prefix" CACHE PATH
        "Private dependency-cache prefix" FORCE)
endif()

project(articulus_dependency_cache LANGUAGES C CXX)

if(POLICY CMP0167)
    cmake_policy(SET CMP0167 OLD)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../ArticulusOptimization.cmake")
articulus_configure_release_optimization_flags()

include(ExternalProject)
include(GNUInstallDirs)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Dependency-cache build type" FORCE)
endif()

set(ARTICULUS_DEPENDENCY_CACHE_PREFIX "${CMAKE_INSTALL_PREFIX}" CACHE PATH
    "Private prefix for locally built dependency artifacts")
get_filename_component(ARTICULUS_DEPENDENCY_CACHE_PREFIX
    "${ARTICULUS_DEPENDENCY_CACHE_PREFIX}" ABSOLUTE)
if(ARTICULUS_DEPENDENCY_CACHE_PREFIX STREQUAL "/"
    OR ARTICULUS_DEPENDENCY_CACHE_PREFIX STREQUAL "/usr"
    OR ARTICULUS_DEPENDENCY_CACHE_PREFIX STREQUAL "/usr/local")
    message(FATAL_ERROR
        "ARTICULUS_DEPENDENCY_CACHE_PREFIX must be a private project/cache directory")
endif()

option(ARTICULUS_CACHE_BUILD_TINYXML2 "Build TinyXML2 into the private cache" ON)
option(ARTICULUS_CACHE_BUILD_EIGEN "Build/install Eigen into the private cache" ON)
option(ARTICULUS_CACHE_BUILD_URDF "Build urdfdom dependencies into the private cache" ON)
option(ARTICULUS_CACHE_BUILD_PINOCCHIO "Build Pinocchio into the private cache" ON)
option(ARTICULUS_CACHE_PINOCCHIO_TEMPLATE_INSTANTIATION
    "Pre-instantiate Pinocchio algorithm templates in libpinocchio" ON)
option(ARTICULUS_CACHE_BUILD_SLEEF "Build SLEEF into the private cache" ON)
option(ARTICULUS_CACHE_USE_SYSTEM_BOOST
    "Reuse static system Boost when available" ON)
option(ARTICULUS_CACHE_BUILD_BOOST
    "Build static Boost filesystem and serialization when needed" ON)
option(ARTICULUS_CACHE_UPDATE_DISCONNECTED
    "Do not update existing dependency checkouts" ON)

if((ARTICULUS_CACHE_BUILD_URDF OR ARTICULUS_CACHE_BUILD_PINOCCHIO)
    AND NOT ARTICULUS_CACHE_BUILD_TINYXML2)
    message(FATAL_ERROR
        "The private URDF/Pinocchio dependency set requires ARTICULUS_CACHE_BUILD_TINYXML2=ON")
endif()

set(ARTICULUS_CACHE_TINYXML2_SOURCE_DIR "" CACHE PATH
    "Use an existing TinyXML2 source tree instead of cloning it")
set(ARTICULUS_CACHE_EIGEN_SOURCE_DIR "" CACHE PATH
    "Use an existing Eigen source tree instead of cloning it")
set(ARTICULUS_CACHE_URDFDOM_HEADERS_SOURCE_DIR "" CACHE PATH
    "Use an existing urdfdom_headers source tree instead of cloning it")
set(ARTICULUS_CACHE_CONSOLE_BRIDGE_SOURCE_DIR "" CACHE PATH
    "Use an existing console_bridge source tree instead of cloning it")
set(ARTICULUS_CACHE_URDFDOM_SOURCE_DIR "" CACHE PATH
    "Use an existing urdfdom source tree instead of cloning it")
set(ARTICULUS_CACHE_PINOCCHIO_SOURCE_DIR "" CACHE PATH
    "Use an existing Pinocchio source tree instead of cloning it")
set(ARTICULUS_CACHE_SLEEF_SOURCE_DIR "" CACHE PATH
    "Use an existing SLEEF source tree instead of cloning it")

set(ARTICULUS_CACHE_TINYXML2_GIT_REPOSITORY
    "https://github.com/leethomason/tinyxml2.git" CACHE STRING "TinyXML2 repository")
set(ARTICULUS_CACHE_TINYXML2_GIT_TAG "11.0.0" CACHE STRING "TinyXML2 git tag")
set(ARTICULUS_CACHE_EIGEN_GIT_REPOSITORY
    "https://gitlab.com/libeigen/eigen.git" CACHE STRING "Eigen repository")
set(ARTICULUS_CACHE_EIGEN_GIT_TAG "3.4.0" CACHE STRING "Eigen git tag")
set(ARTICULUS_CACHE_BOOST_GIT_REPOSITORY
    "https://github.com/boostorg/boost.git" CACHE STRING "Boost repository")
set(ARTICULUS_CACHE_BOOST_GIT_TAG "boost-1.86.0" CACHE STRING "Boost git tag")
set(ARTICULUS_CACHE_URDFDOM_HEADERS_GIT_REPOSITORY
    "https://github.com/ros/urdfdom_headers.git" CACHE STRING "urdfdom_headers repository")
set(ARTICULUS_CACHE_URDFDOM_HEADERS_GIT_TAG "2.1.0" CACHE STRING "urdfdom_headers git tag")
set(ARTICULUS_CACHE_CONSOLE_BRIDGE_GIT_REPOSITORY
    "https://github.com/ros/console_bridge.git" CACHE STRING "console_bridge repository")
set(ARTICULUS_CACHE_CONSOLE_BRIDGE_GIT_TAG "1.0.2" CACHE STRING "console_bridge git tag")
set(ARTICULUS_CACHE_URDFDOM_GIT_REPOSITORY
    "https://github.com/ros/urdfdom.git" CACHE STRING "urdfdom repository")
set(ARTICULUS_CACHE_URDFDOM_GIT_TAG "5.1.2" CACHE STRING "urdfdom git tag")
set(ARTICULUS_CACHE_PINOCCHIO_GIT_REPOSITORY
    "https://github.com/stack-of-tasks/pinocchio.git" CACHE STRING "Pinocchio repository")
set(ARTICULUS_CACHE_PINOCCHIO_GIT_TAG "v4.1.0" CACHE STRING "Pinocchio git tag")
set(ARTICULUS_CACHE_SLEEF_GIT_REPOSITORY
    "https://github.com/shibatch/sleef.git" CACHE STRING "SLEEF repository")
set(ARTICULUS_CACHE_SLEEF_GIT_TAG "3.7" CACHE STRING "SLEEF git tag")

set(_articulus_cache_common_cmake_args
    -DCMAKE_INSTALL_PREFIX:PATH=${ARTICULUS_DEPENDENCY_CACHE_PREFIX}
    -DCMAKE_PREFIX_PATH:PATH=${ARTICULUS_DEPENDENCY_CACHE_PREFIX}
    -DCMAKE_BUILD_TYPE:STRING=${CMAKE_BUILD_TYPE}
    -DCMAKE_POLICY_VERSION_MINIMUM:STRING=3.5
    -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
    -DBUILD_SHARED_LIBS:BOOL=OFF
    -DBUILD_TESTING:BOOL=OFF)
if(CMAKE_C_COMPILER)
    list(APPEND _articulus_cache_common_cmake_args
        -DCMAKE_C_COMPILER:FILEPATH=${CMAKE_C_COMPILER})
endif()
if(CMAKE_CXX_COMPILER)
    list(APPEND _articulus_cache_common_cmake_args
        -DCMAKE_CXX_COMPILER:FILEPATH=${CMAKE_CXX_COMPILER})
endif()
if(DEFINED CMAKE_CXX_FLAGS_RELEASE)
    list(APPEND _articulus_cache_common_cmake_args
        -DCMAKE_CXX_FLAGS_RELEASE:STRING=${CMAKE_CXX_FLAGS_RELEASE})
endif()
if(DEFINED CMAKE_C_FLAGS_RELEASE)
    list(APPEND _articulus_cache_common_cmake_args
        -DCMAKE_C_FLAGS_RELEASE:STRING=${CMAKE_C_FLAGS_RELEASE})
endif()

function(_articulus_cache_stage_source name source_dir output_var)
    if(NOT source_dir)
        set(${output_var} "" PARENT_SCOPE)
        return()
    endif()
    if(NOT IS_DIRECTORY "${source_dir}")
        message(FATAL_ERROR "${name} source directory does not exist: ${source_dir}")
    endif()
    # Keep the source location stable whether it came from a local checkout
    # or from ExternalProject's git downloader. This is useful for the
    # optional self-contained Articulus URDF archive.
    set(_staged_dir "${CMAKE_BINARY_DIR}/external/${name}/src/${name}")
    file(MAKE_DIRECTORY "${_staged_dir}")
    file(COPY "${source_dir}/" DESTINATION "${_staged_dir}")
    set(${output_var} "${_staged_dir}" PARENT_SCOPE)
endfunction()

function(_articulus_cache_target_is_static target output_var)
    if(NOT TARGET "${target}")
        set(${output_var} OFF PARENT_SCOPE)
        return()
    endif()
    get_target_property(_target_type "${target}" TYPE)
    if(_target_type STREQUAL STATIC_LIBRARY)
        set(${output_var} ON PARENT_SCOPE)
        return()
    endif()
    foreach(_location_property
            IMPORTED_LOCATION_RELEASE
            IMPORTED_LOCATION_RELWITHDEBINFO
            IMPORTED_LOCATION_MINSIZEREL
            IMPORTED_LOCATION_DEBUG
            IMPORTED_LOCATION_NOCONFIG
            IMPORTED_LOCATION)
        get_target_property(_location "${target}" "${_location_property}")
        if(_location AND NOT _location MATCHES "NOTFOUND")
            if(_location MATCHES "\\.(a|lib)$")
                set(${output_var} ON PARENT_SCOPE)
            else()
                set(${output_var} OFF PARENT_SCOPE)
            endif()
            return()
        endif()
    endforeach()
    set(${output_var} OFF PARENT_SCOPE)
endfunction()

function(_articulus_cache_add_project name)
    set(options PATCH)
    set(oneValueArgs SOURCE_DIR GIT_REPOSITORY GIT_TAG)
    set(multiValueArgs CMAKE_ARGS GIT_SUBMODULES)
    cmake_parse_arguments(ARG "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(_source_args)
    if(ARG_SOURCE_DIR)
        _articulus_cache_stage_source("${name}" "${ARG_SOURCE_DIR}" _staged_source)
        list(APPEND _source_args SOURCE_DIR "${_staged_source}" DOWNLOAD_COMMAND "")
    else()
        list(APPEND _source_args
            GIT_REPOSITORY "${ARG_GIT_REPOSITORY}"
            GIT_TAG "${ARG_GIT_TAG}"
            GIT_SHALLOW TRUE
            GIT_SUBMODULES_RECURSE TRUE)
        if(ARG_GIT_SUBMODULES)
            list(APPEND _source_args
                GIT_SUBMODULES ${ARG_GIT_SUBMODULES}
                GIT_SUBMODULES_RECURSE TRUE)
        endif()
    endif()

    set(_patch_args)
    if(ARG_PATCH)
        list(APPEND _patch_args
            PATCH_COMMAND "${CMAKE_COMMAND}"
                -DARTICULUS_PATCH_SOURCE_DIR=<SOURCE_DIR>
                -DARTICULUS_PATCH_UNINSTALL_TARGET=articulus_${name}_uninstall
                -P "${CMAKE_CURRENT_LIST_DIR}/../ArticulusPatchDependency.cmake")
    endif()

    ExternalProject_Add("articulus_dep_${name}"
        ${_source_args}
        ${_patch_args}
        PREFIX "${CMAKE_BINARY_DIR}/external/${name}"
        INSTALL_DIR "${ARTICULUS_DEPENDENCY_CACHE_PREFIX}"
        # A semicolon would not survive this function's argument forwarding: list values use "|".
        LIST_SEPARATOR "|"
        CMAKE_ARGS ${_articulus_cache_common_cmake_args} ${ARG_CMAKE_ARGS}
        UPDATE_DISCONNECTED ${ARTICULUS_CACHE_UPDATE_DISCONNECTED}
        LOG_DOWNLOAD ON
        LOG_CONFIGURE ON
        LOG_BUILD ON
        LOG_INSTALL ON)
endfunction()

set(_articulus_cache_targets)

if(ARTICULUS_CACHE_BUILD_SLEEF)
    _articulus_cache_add_project(sleef
        SOURCE_DIR "${ARTICULUS_CACHE_SLEEF_SOURCE_DIR}"
        GIT_REPOSITORY "${ARTICULUS_CACHE_SLEEF_GIT_REPOSITORY}"
        GIT_TAG "${ARTICULUS_CACHE_SLEEF_GIT_TAG}"
        CMAKE_ARGS
            -DSLEEF_BUILD_LIBM:BOOL=ON
            -DSLEEF_BUILD_DFT:BOOL=OFF
            -DSLEEF_BUILD_QUAD:BOOL=OFF
            -DSLEEF_BUILD_TESTS:BOOL=OFF
            -DSLEEF_ENABLE_TESTER:BOOL=OFF
            -DSLEEF_ENABLE_TESTER4:BOOL=OFF
            -DSLEEF_ENABLE_MPFR:BOOL=OFF
            -DSLEEF_ENABLE_TLFLOAT:BOOL=OFF
            -DSLEEF_ENABLE_OPENMP:BOOL=OFF
            -DSLEEF_ENABLE_SSL:BOOL=OFF
            -DSLEEF_ENABLE_FFTW:BOOL=OFF
            -DSLEEF_ENABLE_AVX2:BOOL=ON
            -DSLEEF_ENABLE_AVX512F:BOOL=OFF
            -DSLEEF_ENABLE_SSE2:BOOL=OFF
            -DSLEEF_SHOW_CONFIG:BOOL=OFF)
    list(APPEND _articulus_cache_targets articulus_dep_sleef)
endif()

if(ARTICULUS_CACHE_BUILD_TINYXML2)
    _articulus_cache_add_project(tinyxml2
        SOURCE_DIR "${ARTICULUS_CACHE_TINYXML2_SOURCE_DIR}"
        GIT_REPOSITORY "${ARTICULUS_CACHE_TINYXML2_GIT_REPOSITORY}"
        GIT_TAG "${ARTICULUS_CACHE_TINYXML2_GIT_TAG}"
        CMAKE_ARGS
            -Dtinyxml2_BUILD_TESTING:BOOL=OFF
            -Dtinyxml2_SHARED_LIBS:BOOL=OFF)
    list(APPEND _articulus_cache_targets articulus_dep_tinyxml2)
endif()

if(ARTICULUS_CACHE_BUILD_EIGEN)
    _articulus_cache_add_project(eigen
        SOURCE_DIR "${ARTICULUS_CACHE_EIGEN_SOURCE_DIR}"
        GIT_REPOSITORY "${ARTICULUS_CACHE_EIGEN_GIT_REPOSITORY}"
        GIT_TAG "${ARTICULUS_CACHE_EIGEN_GIT_TAG}"
        CMAKE_ARGS
            -DEIGEN_BUILD_DOC:BOOL=OFF
            -DEIGEN_BUILD_TESTING:BOOL=OFF)
    list(APPEND _articulus_cache_targets articulus_dep_eigen)
endif()

set(_articulus_cache_boost_target)
if(ARTICULUS_CACHE_BUILD_PINOCCHIO AND ARTICULUS_CACHE_USE_SYSTEM_BOOST)
    set(Boost_USE_STATIC_LIBS ON)
    set(Boost_USE_STATIC_RUNTIME OFF)
    find_package(Boost QUIET COMPONENTS filesystem serialization)
    if(NOT TARGET Boost::filesystem OR NOT TARGET Boost::serialization)
        find_package(Boost CONFIG QUIET COMPONENTS filesystem serialization)
    endif()
    if(TARGET Boost::filesystem AND TARGET Boost::serialization)
        _articulus_cache_target_is_static(Boost::filesystem _filesystem_static)
        _articulus_cache_target_is_static(Boost::serialization _serialization_static)
        if(_filesystem_static AND _serialization_static)
            set(_articulus_cache_boost_target system)
            message(STATUS "Using static system Boost for the private dependency cache")
        endif()
    endif()
endif()
if(ARTICULUS_CACHE_BUILD_PINOCCHIO
    AND NOT _articulus_cache_boost_target
    AND ARTICULUS_CACHE_BUILD_BOOST)
    _articulus_cache_add_project(boost
        GIT_REPOSITORY "${ARTICULUS_CACHE_BOOST_GIT_REPOSITORY}"
        GIT_TAG "${ARTICULUS_CACHE_BOOST_GIT_TAG}"
        CMAKE_ARGS
            -DBOOST_ENABLE_CMAKE:BOOL=ON
            # Pinocchio's headers use these beyond the two libraries it links; only those two need to be
            # compiled for it, so the iostreams compression backends stay off.
            -DBOOST_INCLUDE_LIBRARIES:STRING=asio|filesystem|foreach|graph|iostreams|logic|math|property_tree|serialization
            -DBOOST_IOSTREAMS_ENABLE_BZIP2:BOOL=OFF
            -DBOOST_IOSTREAMS_ENABLE_LZMA:BOOL=OFF
            -DBOOST_IOSTREAMS_ENABLE_ZLIB:BOOL=OFF
            -DBOOST_IOSTREAMS_ENABLE_ZSTD:BOOL=OFF
            -DBOOST_ENABLE_MPI:BOOL=OFF
            -DBOOST_ENABLE_PYTHON:BOOL=OFF)
    list(APPEND _articulus_cache_targets articulus_dep_boost)
    set(_articulus_cache_boost_target built)
endif()
if(NOT _articulus_cache_boost_target AND ARTICULUS_CACHE_BUILD_PINOCCHIO)
    message(FATAL_ERROR
        "Pinocchio requires static Boost filesystem and serialization; enable "
        "ARTICULUS_CACHE_BUILD_BOOST or provide a static system Boost")
endif()

if(ARTICULUS_CACHE_BUILD_URDF OR ARTICULUS_CACHE_BUILD_PINOCCHIO)
    _articulus_cache_add_project(urdfdom_headers
        SOURCE_DIR "${ARTICULUS_CACHE_URDFDOM_HEADERS_SOURCE_DIR}"
        GIT_REPOSITORY "${ARTICULUS_CACHE_URDFDOM_HEADERS_GIT_REPOSITORY}"
        GIT_TAG "${ARTICULUS_CACHE_URDFDOM_HEADERS_GIT_TAG}")
    _articulus_cache_add_project(console_bridge
        SOURCE_DIR "${ARTICULUS_CACHE_CONSOLE_BRIDGE_SOURCE_DIR}"
        GIT_REPOSITORY "${ARTICULUS_CACHE_CONSOLE_BRIDGE_GIT_REPOSITORY}"
        GIT_TAG "${ARTICULUS_CACHE_CONSOLE_BRIDGE_GIT_TAG}")
    _articulus_cache_add_project(urdfdom
        SOURCE_DIR "${ARTICULUS_CACHE_URDFDOM_SOURCE_DIR}"
        GIT_REPOSITORY "${ARTICULUS_CACHE_URDFDOM_GIT_REPOSITORY}"
        GIT_TAG "${ARTICULUS_CACHE_URDFDOM_GIT_TAG}"
        PATCH
        CMAKE_ARGS
            -DTinyXML2_DIR:PATH=${ARTICULUS_DEPENDENCY_CACHE_PREFIX}/${CMAKE_INSTALL_LIBDIR}/cmake/tinyxml2
            -Durdfdom_headers_DIR:PATH=${ARTICULUS_DEPENDENCY_CACHE_PREFIX}/${CMAKE_INSTALL_LIBDIR}/urdfdom_headers/cmake
            -Dconsole_bridge_DIR:PATH=${ARTICULUS_DEPENDENCY_CACHE_PREFIX}/${CMAKE_INSTALL_LIBDIR}/console_bridge/cmake)
    add_dependencies(articulus_dep_urdfdom
        articulus_dep_urdfdom_headers articulus_dep_console_bridge)
    if(TARGET articulus_dep_tinyxml2)
        add_dependencies(articulus_dep_urdfdom articulus_dep_tinyxml2)
    endif()
    list(APPEND _articulus_cache_targets
        articulus_dep_urdfdom_headers articulus_dep_console_bridge articulus_dep_urdfdom)
endif()

if(ARTICULUS_CACHE_BUILD_PINOCCHIO)
    _articulus_cache_add_project(pinocchio
        SOURCE_DIR "${ARTICULUS_CACHE_PINOCCHIO_SOURCE_DIR}"
        GIT_REPOSITORY "${ARTICULUS_CACHE_PINOCCHIO_GIT_REPOSITORY}"
        GIT_TAG "${ARTICULUS_CACHE_PINOCCHIO_GIT_TAG}"
        PATCH
        GIT_SUBMODULES cmake
        CMAKE_ARGS
            -Durdfdom_headers_DIR:PATH=${ARTICULUS_DEPENDENCY_CACHE_PREFIX}/${CMAKE_INSTALL_LIBDIR}/urdfdom_headers/cmake
            -Durdfdom_DIR:PATH=${ARTICULUS_DEPENDENCY_CACHE_PREFIX}/${CMAKE_INSTALL_LIBDIR}/urdfdom/cmake
            -Dconsole_bridge_DIR:PATH=${ARTICULUS_DEPENDENCY_CACHE_PREFIX}/${CMAKE_INSTALL_LIBDIR}/console_bridge/cmake
            -DBUILD_EXAMPLES:BOOL=OFF
            -DBUILD_UTILS:BOOL=OFF
            -DBUILD_BENCHMARK:BOOL=OFF
            -DBUILD_PYTHON_INTERFACE:BOOL=OFF
            -DBUILD_WITH_URDF_SUPPORT:BOOL=ON
            -DBUILD_WITH_SDF_SUPPORT:BOOL=OFF
            -DBUILD_WITH_COLLISION_SUPPORT:BOOL=OFF
            -DBUILD_WITH_AUTODIFF_SUPPORT:BOOL=OFF
            -DBUILD_WITH_CASADI_SUPPORT:BOOL=OFF
            -DBUILD_WITH_OPENMP_SUPPORT:BOOL=OFF
            -DPINOCCHIO_BUILD_VISUALIZERS:BOOL=OFF
            -DINSTALL_DOCUMENTATION:BOOL=OFF
            -DPINOCCHIO_INSTALL_DEPRECATED_HEADERS:BOOL=OFF
            -DENABLE_TEMPLATE_INSTANTIATION:BOOL=${ARTICULUS_CACHE_PINOCCHIO_TEMPLATE_INSTANTIATION})
    if(_articulus_cache_boost_target STREQUAL built)
        add_dependencies(articulus_dep_pinocchio articulus_dep_boost)
    endif()
    if(TARGET articulus_dep_eigen)
        add_dependencies(articulus_dep_pinocchio articulus_dep_eigen)
    endif()
    add_dependencies(articulus_dep_pinocchio articulus_dep_urdfdom)
    list(APPEND _articulus_cache_targets articulus_dep_pinocchio)
endif()

add_custom_target(articulus_dependency_cache ALL DEPENDS ${_articulus_cache_targets})

message(STATUS "Private dependency artifacts will be placed in:")
message(STATUS "  ${ARTICULUS_DEPENDENCY_CACHE_PREFIX}")

cmake_minimum_required(VERSION 3.24)

project(articulus VERSION 0.1.0 LANGUAGES CXX)

option(ARTICULUS_BUILD_TESTS "Build Articulus tests" ON)
option(ARTICULUS_BUILD_IO "Build the optional TinyXML2 URDF/MJCF loader" ON)
option(ARTICULUS_BUILD_PYTHON "Build the nanobind Python bindings (module articulus._core)" OFF)
option(ARTICULUS_BUILD_PINOCCHIO_TESTS "Build optional Pinocchio comparison tests" OFF)
option(ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS
    "Add optional single-robot Pinocchio rows and simulation comparison benchmark" OFF)
option(ARTICULUS_BUILD_CUDA "Build the native CUDA backend" OFF)
option(ARTICULUS_BUILD_SIMD_TESTS "Build CPU SIMD batch tests" ON)
option(ARTICULUS_ENABLE_SLEEF
    "Use the privately linked SLEEF backend for CPU SIMD transcendental math" ON)
option(ARTICULUS_ENABLE_WARNINGS
    "Compile Articulus's own targets with -Wall -Wextra" ${PROJECT_IS_TOP_LEVEL})
option(ARTICULUS_WARNINGS_AS_ERRORS "Treat the warnings of Articulus's own targets as errors" OFF)
option(ARTICULUS_ENABLE_RUNTIME_VALIDATION
    "Validate public API inputs and workspace state at runtime (enable for development/debugging)"
    OFF)
set(ARTICULUS_CUDA_ARCHITECTURES "native" CACHE STRING
    "CUDA architectures to compile for (native, all, all-major, or a semicolon-separated list)")
option(ARTICULUS_CUDA_STATIC_RUNTIME
    "Link the CUDA runtime statically (Python wheels: only the driver is needed at run time)" OFF)
option(ARTICULUS_BUILD_BENCHMARKS "Build Articulus CPU/SIMD/CUDA benchmarks" OFF)
option(ARTICULUS_BUILD_EXAMPLES "Build Articulus usage examples" OFF)
option(ARTICULUS_BUILD_DOCS "Build the documentation targets (PDF documents, Doxygen API reference)" OFF)
option(ARTICULUS_BUILD_VIEWER
    "Build the optional web-based visualizer (WebSocket/HTTP server + Three.js frontend). \
Requires the URDF loader's TinyXML2 dependency and POSIX sockets (Linux/macOS)." OFF)
set(ARTICULUS_ASSET_DIR "${CMAKE_CURRENT_SOURCE_DIR}/assets" CACHE PATH
    "Project-local examples, tests, and benchmark assets")
set(ARTICULUS_URDF_ASSET_DIR "${ARTICULUS_ASSET_DIR}/urdf" CACHE PATH
    "Directory containing the project-local URDF assets")
set(ARTICULUS_MJCF_ASSET_DIR "${ARTICULUS_ASSET_DIR}/mjcf" CACHE PATH
    "Directory containing the project-local MJCF assets")
option(ARTICULUS_HIDE_IO_DEPENDENCIES
    "Embed TinyXML2 in the static Articulus I/O archive when its sources are available" ON)
set(ARTICULUS_DEPENDENCY_MODE "AUTO" CACHE STRING
    "Dependency provider: AUTO, SYSTEM, PREBUILT, or FETCH")
set_property(CACHE ARTICULUS_DEPENDENCY_MODE PROPERTY STRINGS AUTO SYSTEM PREBUILT FETCH)
option(ARTICULUS_FETCH_SIMD_URDF_DEPENDENCIES
    "Fetch SLEEF and TinyXML2 when an AUTO build does not find them" ON)
option(ARTICULUS_FETCH_MISSING_DEPENDENCIES
    "Fetch every dependency missing from an AUTO build, also Eigen, Boost and Pinocchio" OFF)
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
    "Private TinyXML2 source tree used to embed TinyXML2 in articulus_io")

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

if(PROJECT_IS_TOP_LEVEL AND NOT ARTICULUS_BUILD_PYTHON)
    set(_articulus_install_default ON)
else()
    set(_articulus_install_default OFF)
endif()
option(ARTICULUS_INSTALL "Generate the install rules and the CMake package"
    ${_articulus_install_default})

if(ARTICULUS_BUILD_PYTHON OR ARTICULUS_INSTALL)
    # The extension module and shared libraries of consumers link the static helper archives.
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

include(GNUInstallDirs)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ArticulusOptimization.cmake")
# The global release flags belong to the top-level project: as a subproject only Articulus's own
# targets get the optimization flags (articulus_apply_release_optimization_flags).
if(PROJECT_IS_TOP_LEVEL)
    articulus_configure_release_optimization_flags()
endif()

if(ARTICULUS_BUILD_DOCS)
    find_package(Doxygen REQUIRED)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)

    # The PDF documents are built next to their sources, in docs/. The implementation guide reads
    # the math document's .aux file for its references, so it is built second.
    add_custom_target(articulus_docs_check
        COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_docs.py"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Checking the code names and citations in the LaTeX documents")
    find_program(ARTICULUS_LATEXMK latexmk)
    if(ARTICULUS_LATEXMK)
        set(_articulus_docs_dir "${CMAKE_CURRENT_SOURCE_DIR}/docs")
        set(_articulus_latexmk "${ARTICULUS_LATEXMK}" -pdf -interaction=nonstopmode -halt-on-error)
        file(GLOB _articulus_common_sources CONFIGURE_DEPENDS "${_articulus_docs_dir}/common/*.tex")
        file(GLOB _articulus_math_sources CONFIGURE_DEPENDS "${_articulus_docs_dir}/math/*.tex")
        file(GLOB _articulus_implementation_sources CONFIGURE_DEPENDS
            "${_articulus_docs_dir}/implementation/*.tex")
        add_custom_command(
            OUTPUT "${_articulus_docs_dir}/articulus_math.pdf"
            COMMAND ${_articulus_latexmk} articulus_math.tex
            COMMAND "${CMAKE_COMMAND}" -E touch "${_articulus_docs_dir}/articulus_math.pdf"
            DEPENDS "${_articulus_docs_dir}/articulus_math.tex" "${_articulus_docs_dir}/references.bib"
                ${_articulus_common_sources} ${_articulus_math_sources}
            WORKING_DIRECTORY "${_articulus_docs_dir}"
            COMMENT "Building docs/articulus_math.pdf")
        add_custom_command(
            OUTPUT "${_articulus_docs_dir}/articulus_implementation.pdf"
            COMMAND ${_articulus_latexmk} -g articulus_implementation.tex
            COMMAND "${CMAKE_COMMAND}" -E touch "${_articulus_docs_dir}/articulus_implementation.pdf"
            DEPENDS "${_articulus_docs_dir}/articulus_implementation.tex"
                "${_articulus_docs_dir}/articulus_math.pdf" "${_articulus_docs_dir}/references.bib"
                ${_articulus_common_sources} ${_articulus_implementation_sources}
            WORKING_DIRECTORY "${_articulus_docs_dir}"
            COMMENT "Building docs/articulus_implementation.pdf")
        add_custom_target(articulus_pdfs
            DEPENDS "${_articulus_docs_dir}/articulus_math.pdf"
                "${_articulus_docs_dir}/articulus_implementation.pdf")
    else()
        message(STATUS "latexmk not found: the articulus_pdfs target is not available, "
            "and articulus_docs uses the PDF documents in docs/ as they are")
    endif()

    add_custom_target(articulus_docs
        COMMAND "${DOXYGEN_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/docs/Doxyfile"
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/doxygen/cpp_reference.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/docs/api/xml"
            "${CMAKE_CURRENT_SOURCE_DIR}/docs/reference/cpp"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Generating the Articulus C++ API reference pages from Doxygen XML")
    add_dependencies(articulus_docs articulus_docs_check)
    if(TARGET articulus_pdfs)
        add_dependencies(articulus_docs articulus_pdfs)
    endif()

    # The documentation site (zensical.toml): includes the generated C++ reference pages in
    # docs/reference/cpp/ and Python reference pages in docs/reference/python/. None of site/,
    # docs/api/, or docs/reference/cpp/ is tracked.
    find_program(ARTICULUS_ZENSICAL zensical)
    if(ARTICULUS_ZENSICAL AND ARTICULUS_BUILD_PYTHON)
        add_custom_target(articulus_site
            COMMAND "${ARTICULUS_ZENSICAL}" build --clean --strict
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            COMMENT "Building the documentation site into site/")
        add_dependencies(articulus_site articulus_docs)
    elseif(ARTICULUS_ZENSICAL)
        message(STATUS
            "ARTICULUS_BUILD_PYTHON is OFF: the articulus_site target requires Python API stubs")
    else()
        message(STATUS "zensical not found (pip install zensical): the articulus_site target is not available")
    endif()
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ArticulusDependencies.cmake")
articulus_setup_dependencies()
find_package(Threads REQUIRED)

# After the dependencies, so that only Articulus's own targets get these. Not on the INTERFACE
# library: they are not for the projects that include the headers.
if(ARTICULUS_ENABLE_WARNINGS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    add_compile_options(-Wall -Wextra)
    if(ARTICULUS_WARNINGS_AS_ERRORS)
        # nvcc's own --Werror takes a value; -Xcompiler reaches the host compiler behind it.
        add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Werror>"
            "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:--Werror all-warnings>"
            "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler -Werror>")
    endif()
endif()

add_library(articulus INTERFACE)
add_library(articulus::articulus ALIAS articulus)

target_compile_features(articulus INTERFACE cxx_std_17)
target_link_libraries(articulus INTERFACE Threads::Threads)
if(ARTICULUS_ENABLE_RUNTIME_VALIDATION)
    target_compile_definitions(articulus INTERFACE ARTICULUS_ENABLE_RUNTIME_VALIDATION=1)
endif()
articulus_apply_release_optimization_flags(articulus INTERFACE)
# The SIMD path is selected by the compiler flags of whoever includes the headers, so the package
# carries the architecture its libraries were built for.
if(ARTICULUS_ENABLE_NATIVE_ARCHITECTURE AND ARTICULUS_NATIVE_ARCHITECTURE
    AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang|IntelLLVM|Intel|NVHPC")
    target_compile_options(articulus INTERFACE
        "$<INSTALL_INTERFACE:$<$<COMPILE_LANGUAGE:CXX>:-march=${ARTICULUS_NATIVE_ARCHITECTURE}>>")
endif()
target_include_directories(articulus INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

# Keep the header-only target public interface visible to the build graph and
# installation machinery. Compiler-generated dependency files remain the
# source of truth for which translation units include which headers. Headers
# of a backend that is not built would install without a library to link.
file(GLOB_RECURSE _articulus_public_headers CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/include/articulus/*.hpp")
# CUDA headers belong to the articulus_cuda target (component `cuda`) so the CPU package
# (libarticulus-dev) and CUDA add-on package (libarticulus-cuda<N>-dev) never overlap.
list(FILTER _articulus_public_headers EXCLUDE REGEX "/cuda(/|\\.hpp$)")
if(NOT ARTICULUS_BUILD_VIEWER)
    list(FILTER _articulus_public_headers EXCLUDE REGEX "/include/articulus/viz/")
endif()
target_sources(articulus INTERFACE
    FILE_SET articulus_public_headers
    TYPE HEADERS
    BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/include"
    FILES ${_articulus_public_headers}
)

# Tests exercise the documented invalid-input behavior. Keep that behavior
# enabled for test translation units even though the library's default build
# is optimized for trusted, validated inputs.
function(articulus_enable_test_validation target)
    target_compile_definitions(${target} PRIVATE ARTICULUS_ENABLE_RUNTIME_VALIDATION=1)
endfunction()

# Links a static dependency that stays private to a helper library. The build tree links the
# dependency's own target; the package links a copy of its archive, installed under a private name
# so that it cannot overwrite another installation of that dependency.
function(articulus_link_private_archive target dependency name)
    target_link_libraries(${target} PRIVATE "$<BUILD_INTERFACE:${dependency}>")
    if(NOT ARTICULUS_INSTALL)
        return()
    endif()
    _articulus_target_is_static("${dependency}" _static)
    if(NOT _static)
        message(WARNING "${dependency} is not a static library, which the Articulus package "
            "cannot carry: disabling the install rules")
        set(ARTICULUS_INSTALL OFF PARENT_SCOPE)
        return()
    endif()
    set(_archive
        "${CMAKE_STATIC_LIBRARY_PREFIX}articulus_private_${name}${CMAKE_STATIC_LIBRARY_SUFFIX}")
    install(FILES "$<TARGET_FILE:${dependency}>"
        COMPONENT dev
        DESTINATION "${CMAKE_INSTALL_LIBDIR}" RENAME "${_archive}")
    target_link_libraries(${target} INTERFACE
        "$<INSTALL_INTERFACE:$<INSTALL_PREFIX>/${CMAKE_INSTALL_LIBDIR}/${_archive}>")
    if(UNIX AND NOT APPLE)
        target_link_libraries(${target} INTERFACE "$<INSTALL_INTERFACE:m>")
    endif()
endfunction()

if(ARTICULUS_SLEEF_TARGET)
    add_library(articulus_private_simd_math STATIC src/simd/math.cpp)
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
    # type. Compile the wrapper with AVX2 explicitly so it also works when
    # Articulus adds no -march (ARTICULUS_ENABLE_NATIVE_ARCHITECTURE=OFF).
    if(MSVC AND CMAKE_SIZEOF_VOID_P EQUAL 8)
        target_compile_options(articulus_private_simd_math PRIVATE /arch:AVX2)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang|IntelLLVM|Intel|NVHPC"
        AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|i.86)$")
        target_compile_options(articulus_private_simd_math PRIVATE -mavx2 -mfma)
    endif()

    # SLEEF remains an implementation dependency: no SLEEF headers or types
    # are present in Articulus' public API. It is linked as a static target so
    # consumers never need to discover or link a shared SLEEF library.
    articulus_link_private_archive(articulus_private_simd_math "${ARTICULUS_SLEEF_TARGET}" sleef)
    target_link_libraries(articulus INTERFACE articulus_private_simd_math)
    target_compile_definitions(articulus INTERFACE ARTICULUS_USE_SLEEF=1)
endif()

if(ARTICULUS_BUILD_IO OR ARTICULUS_BUILD_PINOCCHIO_TESTS
    OR ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS)
    if(ARTICULUS_TINYXML2_TARGET)
        set(_articulus_io_sources src/urdf.cpp src/mjcf.cpp)
        set(_articulus_tinyxml2_embedded OFF)
        if(ARTICULUS_HIDE_IO_DEPENDENCIES
            AND ARTICULUS_TINYXML2_SOURCE_DIR
            AND EXISTS "${ARTICULUS_TINYXML2_SOURCE_DIR}/tinyxml2.cpp")
            add_library(articulus_private_tinyxml2 OBJECT
                "${ARTICULUS_TINYXML2_SOURCE_DIR}/tinyxml2.cpp")
            target_compile_features(articulus_private_tinyxml2 PRIVATE cxx_std_11)
            target_compile_definitions(articulus_private_tinyxml2 PRIVATE _FILE_OFFSET_BITS=64)
            target_include_directories(articulus_private_tinyxml2 PRIVATE
                "${ARTICULUS_TINYXML2_SOURCE_DIR}")
            list(APPEND _articulus_io_sources
                $<TARGET_OBJECTS:articulus_private_tinyxml2>)
            set(_articulus_tinyxml2_embedded ON)
            message(STATUS "Embedding TinyXML2 in the static articulus_io archive")
        elseif(ARTICULUS_HIDE_IO_DEPENDENCIES)
            message(WARNING
                "TinyXML2 sources were not provided; articulus_io will retain a private "
                "static link to the TinyXML2 archive. Set ARTICULUS_TINYXML2_SOURCE_DIR "
                "to make the parser archive self-contained.")
        endif()

        add_library(articulus_io STATIC ${_articulus_io_sources})
        add_library(articulus::io ALIAS articulus_io)
        target_compile_features(articulus_io PUBLIC cxx_std_17)
        target_link_libraries(articulus_io PUBLIC articulus)
        if(_articulus_tinyxml2_embedded)
            target_include_directories(articulus_io PRIVATE
                "${ARTICULUS_TINYXML2_SOURCE_DIR}")
        endif()
        if(NOT _articulus_tinyxml2_embedded)
            articulus_link_private_archive(articulus_io "${ARTICULUS_TINYXML2_TARGET}" tinyxml2)
        endif()
        target_include_directories(articulus_io PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        )
    else()
        message(WARNING "A suitable TinyXML2 target was not found; the URDF/MJCF loader will not be built")
    endif()
endif()

if(ARTICULUS_BUILD_VIEWER)
    if(ARTICULUS_TINYXML2_TARGET)
        include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ArticulusEmbedFrontend.cmake")
        set(_articulus_viewer_assets "${CMAKE_CURRENT_BINARY_DIR}/articulus_viewer_assets.cpp")
        articulus_embed_viewer_frontend(
            "${CMAKE_CURRENT_SOURCE_DIR}/src/viz/frontend" "${_articulus_viewer_assets}")
        add_library(articulus_viewer STATIC
            src/viz/geometry.cpp
            src/viz/net/ws_server.cpp
            src/viz/viewer.cpp
            "${_articulus_viewer_assets}")
        add_library(articulus::viewer ALIAS articulus_viewer)
        target_compile_features(articulus_viewer PUBLIC cxx_std_17)
        target_link_libraries(articulus_viewer PUBLIC articulus)
        target_link_libraries(articulus_viewer PRIVATE Threads::Threads)
        # The generated assets source includes src/viz/frontend_assets.hpp.
        target_include_directories(articulus_viewer PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src/viz")
        # Both archives may embed the same TinyXML2 object: a link pulls it from the first one only.
        if(TARGET articulus_private_tinyxml2)
            target_sources(articulus_viewer PRIVATE $<TARGET_OBJECTS:articulus_private_tinyxml2>)
            target_include_directories(articulus_viewer PRIVATE "${ARTICULUS_TINYXML2_SOURCE_DIR}")
        else()
            articulus_link_private_archive(articulus_viewer "${ARTICULUS_TINYXML2_TARGET}" tinyxml2)
        endif()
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
        src/cuda/aba_factors.cu
        src/cuda/rnea_state.cu
        src/cuda/center_of_mass.cu
        src/cuda/centroidal.cu
        src/cuda/configuration.cu
        src/cuda/step.cu
        src/cuda/contacts.cu
        src/cuda/constrained_dynamics.cu
        src/cuda/constrained_derivatives.cu
        src/cuda/constrained_recursive_dynamics.cu
        src/cuda/constrained_recursive_dynamics_vjp.cu
        src/cuda/constrained_recursive_impulses.cu
        src/cuda/constrained_recursive_impulses_vjp.cu
        src/cuda/constrained_direct_dynamics.cu
        src/cuda/constrained_direct_dynamics_vjp.cu
        src/cuda/constrained_direct_impulses.cu
        src/cuda/constrained_direct_impulses_vjp.cu
        src/cuda/coriolis.cu
        src/cuda/dense_derivatives.cu
        src/cuda/energy.cu
        src/cuda/crba.cu
        src/cuda/mass_matvec_vjp.cu
        src/cuda/derivatives.cu
        src/cuda/jacobian.cu
        src/cuda/jacobian_time_derivative.cu
        src/cuda/jvp.cu
        src/cuda/jvp_group.cu
        src/cuda/kinematics.cu
        src/cuda/frame_kinematics.cu
        src/cuda/manifold.cu
        src/cuda/nonlinear_effects.cu
        src/cuda/parameter_regressor.cu
        src/cuda/rnea.cu
        src/cuda/vjp.cu
    )
    add_library(articulus_cuda STATIC ${_articulus_cuda_sources})
    add_library(articulus::cuda ALIAS articulus_cuda)
    # Exact complement of the EXCLUDE filter on _articulus_public_headers above.
    file(GLOB_RECURSE _articulus_cuda_headers CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/include/articulus/*.hpp")
    list(FILTER _articulus_cuda_headers INCLUDE REGEX "/cuda(/|\\.hpp$)")
    target_sources(articulus_cuda PUBLIC
        FILE_SET articulus_cuda_headers
        TYPE HEADERS
        BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/include"
        FILES ${_articulus_cuda_headers}
    )
    target_compile_features(articulus_cuda PUBLIC cxx_std_17)
    set_target_properties(articulus_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_compile_options(articulus_cuda PUBLIC
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    if(ARTICULUS_CUDA_STATIC_RUNTIME)
        target_link_libraries(articulus_cuda PUBLIC articulus CUDA::cudart_static)
    else()
        target_link_libraries(articulus_cuda PUBLIC articulus CUDA::cudart)
    endif()
endif()

if(ARTICULUS_BUILD_PYTHON)
    add_subdirectory(python)
    if(ARTICULUS_BUILD_DOCS AND TARGET _core_stub)
        set(_articulus_python_stub_targets _core_stub)
        if(TARGET _viz_stub)
            list(APPEND _articulus_python_stub_targets _viz_stub)
        endif()
        if(TARGET _cuda_stub)
            list(APPEND _articulus_python_stub_targets _cuda_stub)
        endif()
        add_custom_target(articulus_python_docs
            COMMAND "${Python3_EXECUTABLE}" -I
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/prepare_python_docs.py"
                "${CMAKE_BINARY_DIR}/python"
                "${CMAKE_CURRENT_SOURCE_DIR}/docs/api/python"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            DEPENDS ${_articulus_python_stub_targets}
            COMMENT "Preparing the Articulus Python API reference stubs for mkdocstrings")
        add_dependencies(articulus_docs articulus_python_docs)
    endif()
endif()

if(ARTICULUS_INSTALL)
    include(CMakePackageConfigHelpers)
    set(_articulus_install_targets articulus)
    if(TARGET articulus_private_simd_math)
        set_target_properties(articulus_private_simd_math PROPERTIES
            EXPORT_NAME private_simd_math)
        list(APPEND _articulus_install_targets articulus_private_simd_math)
    endif()
    foreach(_component IN ITEMS io viewer)
        if(TARGET articulus_${_component})
            set_target_properties(articulus_${_component} PROPERTIES EXPORT_NAME ${_component})
            list(APPEND _articulus_install_targets articulus_${_component})
        endif()
    endforeach()

    install(TARGETS ${_articulus_install_targets}
        EXPORT articulusTargets
        COMPONENT dev
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        FILE_SET articulus_public_headers DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")

    set(_articulus_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/articulus")
    install(EXPORT articulusTargets
        NAMESPACE articulus::
        COMPONENT dev
        DESTINATION "${_articulus_package_dir}")

    if(TARGET articulus_cuda)
        set_target_properties(articulus_cuda PROPERTIES EXPORT_NAME cuda)
        install(TARGETS articulus_cuda
            EXPORT articulusCudaTargets
            COMPONENT cuda
            ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
            FILE_SET articulus_cuda_headers DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
        install(EXPORT articulusCudaTargets
            NAMESPACE articulus::
            COMPONENT cuda
            DESTINATION "${_articulus_package_dir}")
    endif()

    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/articulusConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/articulusConfig.cmake"
        INSTALL_DESTINATION "${_articulus_package_dir}")
    # Until 1.0 a minor version may change the API.
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/articulusConfigVersion.cmake"
        COMPATIBILITY SameMinorVersion)
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/articulusConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/articulusConfigVersion.cmake"
        COMPONENT dev
        DESTINATION "${_articulus_package_dir}")
    install(FILES LICENSE
        COMPONENT dev
        DESTINATION "${CMAKE_INSTALL_DOCDIR}")
    if(TARGET articulus_viewer)
        # The viewer library embeds three.js (MIT).
        install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/src/viz/frontend/vendor/three-0.160.0/LICENSE"
            COMPONENT dev
            DESTINATION "${CMAKE_INSTALL_DOCDIR}" RENAME LICENSE.three.js)
    endif()

    if(PROJECT_IS_TOP_LEVEL)
        set(CPACK_PACKAGE_NAME "articulus")
        set(CPACK_PACKAGE_VENDOR "Laboratory of Automation and Robotics (LAR), University of Patras")
        set(CPACK_PACKAGE_CONTACT "Konstantinos Chatzilygeroudis <costashatz@upatras.gr>")
        set(CPACK_PACKAGE_HOMEPAGE_URL "https://lar.upatras.gr/articulus/")
        set(CPACK_PACKAGE_DESCRIPTION_SUMMARY
            "Dependency-light C++17 rigid-body dynamics and kinematics library (scalar CPU, AVX2 SIMD, URDF/MJCF, viewer)")
        set(CPACK_PACKAGE_DESCRIPTION
            "Articulus Dynamics provides forward kinematics, Jacobians and time derivatives, RNEA, ABA, CRBA, contacts, constrained dynamics, centroidal quantities, and closed-form analytical derivatives (dense, JVP, VJP, including model/inertial/placement parameters) for scalar CPU and AVX2 SIMD batches, together with optional URDF/MJCF loading and a browser viewer.")
        set(CPACK_PACKAGE_VERSION_MAJOR "${PROJECT_VERSION_MAJOR}")
        set(CPACK_PACKAGE_VERSION_MINOR "${PROJECT_VERSION_MINOR}")
        set(CPACK_PACKAGE_VERSION_PATCH "${PROJECT_VERSION_PATCH}")
        set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")

        set(CPACK_DEBIAN_PACKAGE_NAME "libarticulus-dev")
        set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)
        set(CPACK_DEBIAN_PACKAGE_SECTION "libdevel")
        set(CPACK_DEBIAN_PACKAGE_PRIORITY "optional")
        set(CPACK_DEBIAN_PACKAGE_HOMEPAGE "https://lar.upatras.gr/articulus/")
        set(CPACK_DEBIAN_PACKAGE_DEPENDS "libc6-dev")
        set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS OFF)

        if(TARGET articulus_cuda)
            string(REGEX MATCH "^[0-9]+" _articulus_cuda_major "${CMAKE_CUDA_COMPILER_VERSION}")
            set(CPACK_DEBIAN_CUDA_PACKAGE_NAME "libarticulus-cuda${_articulus_cuda_major}-dev")
            set(CPACK_DEBIAN_CUDA_FILE_NAME DEB-DEFAULT)
            set(CPACK_DEBIAN_CUDA_PACKAGE_SECTION "libdevel")
            set(CPACK_DEBIAN_CUDA_PACKAGE_PRIORITY "optional")
            set(CPACK_DEBIAN_CUDA_PACKAGE_HOMEPAGE "https://lar.upatras.gr/articulus/")
            set(CPACK_DEBIAN_CUDA_PACKAGE_DEPENDS "libarticulus-dev (= ${PROJECT_VERSION}-1)")
            if(_articulus_cuda_major)
                set(CPACK_DEBIAN_CUDA_PACKAGE_SUGGESTS "cuda-toolkit-${_articulus_cuda_major}")
            endif()
            set(CPACK_DEBIAN_CUDA_PACKAGE_CONFLICTS "libarticulus-cuda-dev")
            set(CPACK_DEBIAN_CUDA_PACKAGE_PROVIDES "libarticulus-cuda-dev")
            set(CPACK_DEBIAN_CUDA_PACKAGE_SHLIBDEPS OFF)
            set(CPACK_DEBIAN_CUDA_DESCRIPTION
                "CUDA ${_articulus_cuda_major} GPU backend add-on for libarticulus-dev\n Articulus Dynamics CUDA ${_articulus_cuda_major} development package providing the CUDA headers, libarticulus_cuda.a static library, and CMake target articulus::cuda for batched GPU kinematics, dynamics, contacts, constrained dynamics, and analytical derivatives.")
        endif()

        include(CPack)
    endif()
endif()

if(ARTICULUS_BUILD_BENCHMARKS)
    # The benchmark families (benchmarks/README.md): articulus_benchmarks (host: scalar CPU,
    # SIMD, and Pinocchio rows when available) and, with CUDA,
    # articulus_cuda_benchmarks. Each family is also registered as a quick CTest smoke run
    # (label "benchmark") so a broken benchmark fails the test suite instead of the next
    # published run.
    set(ARTICULUS_BENCHMARK_FAMILIES
        dynamics derivatives jvp vjp kinematics jacobian center_of_mass centroidal contacts simulation)
    enable_testing()

    function(articulus_configure_benchmark target)
        cmake_parse_arguments(ARG "CUDA" "" "SOURCES" ${ARGN})
        add_executable(${target} ${ARG_SOURCES})
        if(ARG_CUDA)
            target_link_libraries(${target} PRIVATE articulus::cuda)
            set_target_properties(${target} PROPERTIES
                CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        else()
            target_link_libraries(${target} PRIVATE articulus)
        endif()

        set(_urdf FALSE)
        if(TARGET articulus_io AND EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
            set(_urdf TRUE)
            target_compile_definitions(${target} PRIVATE
                ARTICULUS_BENCHMARK_HAS_URDF=1
                ARTICULUS_BENCHMARK_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
            target_link_libraries(${target} PRIVATE articulus::io)
        endif()

        # Pinocchio rows are host-only.
        if(NOT ARG_CUDA)
            if(ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS AND ARTICULUS_PINOCCHIO_TARGET)
                target_compile_definitions(${target} PRIVATE
                    ARTICULUS_BENCHMARK_HAS_PINOCCHIO=1)
                target_link_libraries(${target} PRIVATE ${ARTICULUS_PINOCCHIO_TARGET})
            elseif(ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS)
                message(STATUS
                    "Pinocchio benchmark rows require a suitable static Pinocchio target")
            endif()
        endif()

        foreach(_family IN LISTS ARTICULUS_BENCHMARK_FAMILIES)
            # The simulation scenarios use the URDF robots only; Panda is the smallest.
            if(_family STREQUAL "simulation")
                if(NOT _urdf)
                    continue()
                endif()
                set(_model panda)
            else()
                set(_model arm)
            endif()
            add_test(NAME ${target}.${_family}
                COMMAND ${target} --family ${_family} --model ${_model} --precision both
                    --robots 5 --samples 1 --sample-ms 0 --warmup-ms 0 --simulation-steps 3)
            set_tests_properties(${target}.${_family} PROPERTIES
                LABELS "benchmark;benchmark_${_family}")
            if(ARG_CUDA)
                set_tests_properties(${target}.${_family} PROPERTIES SKIP_RETURN_CODE 77)
            endif()
            if(NOT _family STREQUAL "simulation")
                add_test(NAME ${target}.${_family}_joint_dynamics
                    COMMAND ${target} --family ${_family} --model ${_model} --precision both
                        --robots 5 --samples 1 --sample-ms 0 --warmup-ms 0 --joint-dynamics on
                        --parameters per-robot)
                set_tests_properties(${target}.${_family}_joint_dynamics PROPERTIES
                    LABELS "benchmark;benchmark_${_family}")
                if(ARG_CUDA)
                    set_tests_properties(${target}.${_family}_joint_dynamics PROPERTIES
                        SKIP_RETURN_CODE 77)
                endif()
            endif()
            # The model variants (enforced mimic joints, where Pinocchio runs only the algorithms
            # that support them; a free-flyer base) and both poses.
            if(_urdf)
                add_test(NAME ${target}.${_family}_variants
                    COMMAND ${target} --family ${_family} --model panda-mimic,go2-floating
                        --pose all --precision both --robots 5 --samples 1 --sample-ms 0
                        --warmup-ms 0 --simulation-steps 3)
                set_tests_properties(${target}.${_family}_variants PROPERTIES
                    LABELS "benchmark;benchmark_${_family}")
                if(ARG_CUDA)
                    set_tests_properties(${target}.${_family}_variants PROPERTIES
                        SKIP_RETURN_CODE 77)
                endif()
            endif()
            # Multi-threaded host rows (SIMD-<N>T, CPU-<N>T, Pinocchio-<N>T).
            if(NOT ARG_CUDA)
                add_test(NAME ${target}.${_family}_threads
                    COMMAND ${target} --family ${_family} --model ${_model} --precision both
                        --robots 5 --samples 1 --sample-ms 0 --warmup-ms 0 --simulation-steps 3
                        --threads 2)
                set_tests_properties(${target}.${_family}_threads PROPERTIES
                    LABELS "benchmark;benchmark_${_family}")
            endif()
        endforeach()
    endfunction()

    articulus_configure_benchmark(articulus_benchmarks
        SOURCES
            benchmarks/host/main.cpp
            benchmarks/host/dynamics.cpp
            benchmarks/host/derivatives.cpp
            benchmarks/host/jvp.cpp
            benchmarks/host/vjp.cpp
            benchmarks/host/kinematics.cpp
            benchmarks/host/jacobian.cpp
            benchmarks/host/center_of_mass.cpp
            benchmarks/host/centroidal.cpp
            benchmarks/host/contacts.cpp
            benchmarks/host/simulation.cpp)

    # Pure C++ host whole-problem benchmarks (Articulus scalar CPU, Articulus SIMD, and Pinocchio).
    if(TARGET articulus_io)
        add_executable(articulus_problem_benchmarks benchmarks/problems/host_problems.cpp)
        target_link_libraries(articulus_problem_benchmarks PRIVATE articulus articulus::io)
        target_compile_definitions(articulus_problem_benchmarks PRIVATE
            ARTICULUS_BENCHMARK_HAS_URDF=1)
        if(ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS AND ARTICULUS_PINOCCHIO_TARGET)
            target_compile_definitions(articulus_problem_benchmarks PRIVATE
                ARTICULUS_BENCHMARK_HAS_PINOCCHIO=1)
            target_link_libraries(articulus_problem_benchmarks PRIVATE ${ARTICULUS_PINOCCHIO_TARGET})
        endif()
    endif()

    # Pure C++/CUDA whole-problem benchmark for Articulus.
    if(TARGET articulus_cuda AND TARGET articulus_io)
        add_executable(articulus_cuda_problem_benchmarks benchmarks/problems/cuda_problems.cu)
        target_link_libraries(articulus_cuda_problem_benchmarks PRIVATE
            articulus::cuda articulus::io)
        set_target_properties(articulus_cuda_problem_benchmarks PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        target_compile_definitions(articulus_cuda_problem_benchmarks PRIVATE
            ARTICULUS_BENCHMARK_HAS_URDF=1)
    endif()

    # Memory and upload cost of per-robot parameters (docs/benchmarks/parameters.md); glibc's mallinfo2 and,
    # on the device, cudaMemGetInfo measure the memory. Not smoke-tested: they are not rows.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(articulus_parameter_cost benchmarks/host/parameter_cost.cpp)
        target_link_libraries(articulus_parameter_cost PRIVATE articulus)
        if(TARGET articulus_io AND EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
            target_compile_definitions(articulus_parameter_cost PRIVATE
                ARTICULUS_BENCHMARK_HAS_URDF=1
                ARTICULUS_BENCHMARK_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
            target_link_libraries(articulus_parameter_cost PRIVATE articulus::io)
        endif()
    endif()
    if(TARGET articulus_cuda)
        add_executable(articulus_cuda_parameter_cost benchmarks/cuda/parameter_cost.cu)
        target_link_libraries(articulus_cuda_parameter_cost PRIVATE articulus::cuda)
        set_target_properties(articulus_cuda_parameter_cost PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        if(TARGET articulus_io AND EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
            target_compile_definitions(articulus_cuda_parameter_cost PRIVATE
                ARTICULUS_BENCHMARK_HAS_URDF=1
                ARTICULUS_BENCHMARK_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
            target_link_libraries(articulus_cuda_parameter_cost PRIVATE articulus::io)
        endif()
    endif()

    if(TARGET articulus_cuda)
        articulus_configure_benchmark(articulus_cuda_benchmarks CUDA
            SOURCES
                benchmarks/cuda/main.cu
                benchmarks/cuda/dynamics.cu
                benchmarks/cuda/derivatives.cu
                benchmarks/cuda/jvp.cu
                benchmarks/cuda/vjp.cu
                benchmarks/cuda/kinematics.cu
                benchmarks/cuda/jacobian.cu
                benchmarks/cuda/center_of_mass.cu
                benchmarks/cuda/centroidal.cu
                benchmarks/cuda/contacts.cu
                benchmarks/cuda/simulation.cu)
    endif()
endif()

# The guided examples in examples/cpp (mirrored in examples/python; see docs/examples/index.md): each one runs
# headless by default, checks its own results, and takes --viewer to watch it in a browser when the viewer is
# built. The SIMD example is always built, the CUDA one when the CUDA backend is.
if(ARTICULUS_BUILD_EXAMPLES AND TARGET articulus_io AND EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
    file(GLOB _articulus_guided_examples CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/cpp/[0-9][0-9]_*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/cpp/[0-9][0-9]_*.cu")
    list(SORT _articulus_guided_examples)
    foreach(_source IN LISTS _articulus_guided_examples)
        get_filename_component(_name "${_source}" NAME_WE)
        get_filename_component(_extension "${_source}" LAST_EXT)
        if(_extension STREQUAL ".cu" AND NOT TARGET articulus_cuda)
            continue()
        endif()
        add_executable(articulus_example_${_name} "${_source}")
        target_include_directories(articulus_example_${_name} PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/examples/cpp")
        target_compile_definitions(articulus_example_${_name} PRIVATE
            ARTICULUS_EXAMPLE_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
        target_link_libraries(articulus_example_${_name} PRIVATE articulus::io)
        if(_extension STREQUAL ".cu")
            target_link_libraries(articulus_example_${_name} PRIVATE articulus::cuda)
            set_target_properties(articulus_example_${_name} PROPERTIES
                CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        endif()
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
        if(TARGET articulus_example_01_inverse_kinematics)
            add_test(NAME articulus_example_01_inverse_kinematics_position_only
                COMMAND articulus_example_01_inverse_kinematics --position-only --targets 3)
        endif()
        if(TARGET articulus_example_03_contact_simulation)
            add_test(NAME articulus_example_03_contact_simulation_recursive
                COMMAND articulus_example_03_contact_simulation --solver recursive)
        endif()
    endif()
endif()

if(ARTICULUS_BUILD_TESTS)
    enable_testing()

    # A test executable: add_executable, runtime-validation (unless NO_VALIDATION), public-header
    # tracking, links, and ctest registration (labels, and SKIP_RETURN_CODE when given), in one
    # call. CUDA sets the CUDA_STANDARD properties, mirroring articulus_configure_benchmark
    # above.
    #
    # An executable with a `*main.cpp`/`*main.cu` runner registers one CTest test per family,
    # `<target>.<family>`, where every other source `<family>_tests.<ext>` is a family; the
    # family name is also added as a label, so `ctest -L aba` runs ABA on every backend. The
    # runner rejects an unknown family, so a source without a matching family in its main fails.
    # A single-source executable (no runner file) is one CTest test.
    function(articulus_configure_test target)
        cmake_parse_arguments(ARG "NO_VALIDATION;CUDA" "SKIP_RETURN_CODE"
            "SOURCES;LINK_LIBRARIES;COMPILE_DEFINITIONS;LABELS" ${ARGN})
        add_executable(${target} ${ARG_SOURCES})
        if(NOT ARG_NO_VALIDATION)
            articulus_enable_test_validation(${target})
        endif()
        if(ARG_LINK_LIBRARIES)
            target_link_libraries(${target} PRIVATE ${ARG_LINK_LIBRARIES})
        endif()
        if(ARG_COMPILE_DEFINITIONS)
            target_compile_definitions(${target} PRIVATE ${ARG_COMPILE_DEFINITIONS})
        endif()
        if(ARG_CUDA)
            set_target_properties(${target} PROPERTIES
                CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        endif()
        set(_families)
        set(_has_runner FALSE)
        foreach(_source IN LISTS ARG_SOURCES)
            get_filename_component(_name "${_source}" NAME_WE)
            if(_name MATCHES "main$")
                set(_has_runner TRUE)
            elseif(_name MATCHES "^(.+)_tests$")
                list(APPEND _families "${CMAKE_MATCH_1}")
            endif()
        endforeach()
        if(NOT _has_runner)
            set(_tests ${target})
            add_test(NAME ${target} COMMAND ${target})
            set_tests_properties(${target} PROPERTIES LABELS "${ARG_LABELS}")
        else()
            set(_tests)
            foreach(_family IN LISTS _families)
                add_test(NAME ${target}.${_family} COMMAND ${target} ${_family})
                set_tests_properties(${target}.${_family} PROPERTIES
                    LABELS "${ARG_LABELS};${_family}")
                list(APPEND _tests ${target}.${_family})
            endforeach()
        endif()
        if(ARG_SKIP_RETURN_CODE)
            set_tests_properties(${_tests} PROPERTIES SKIP_RETURN_CODE ${ARG_SKIP_RETURN_CODE})
        endif()
    endfunction()

    articulus_configure_test(articulus_core_tests
        SOURCES
            tests/core/main.cpp
            tests/core/math_tests.cpp
            tests/core/lie_tests.cpp
            tests/core/model_tests.cpp
            tests/core/joint_dynamics_tests.cpp
            tests/core/frame_kinematics_tests.cpp
            tests/core/configuration_tests.cpp
            tests/core/kinematics_tests.cpp
            tests/core/jacobian_tests.cpp
            tests/core/center_of_mass_tests.cpp
            tests/core/coriolis_tests.cpp
            tests/core/energy_tests.cpp
            tests/core/contacts_tests.cpp
            tests/core/constrained_dynamics_tests.cpp
            tests/core/centroidal_tests.cpp
            tests/core/rnea_tests.cpp
            tests/core/aba_tests.cpp
            tests/core/crba_tests.cpp
            tests/core/derivatives_tests.cpp
            tests/core/jvp_tests.cpp
            tests/core/vjp_tests.cpp
            tests/core/mimic_tests.cpp
            tests/core/allocation_tests.cpp
            tests/core/error_tests.cpp
            tests/core/parameter_derivatives_tests.cpp
            tests/core/all_joints_tests.cpp
            tests/core/physics_tests.cpp
            tests/core/degenerate_models_tests.cpp
        LINK_LIBRARIES articulus
        LABELS "cpu")

    # Structural errors (topology, names, limits, sizes) must be reported in
    # every build. Unlike the other test targets, these deliberately do not
    # force runtime validation on, so they exercise the shipped default.
    articulus_configure_test(articulus_structural_tests
        NO_VALIDATION
        SOURCES tests/structural/core_tests.cpp
        LINK_LIBRARIES articulus
        LABELS "cpu;structural")

    if(ARTICULUS_BUILD_SIMD_TESTS)
        set(_articulus_simd_test_sources
            tests/simd/main.cpp
            tests/simd/pack_tests.cpp
            tests/simd/configuration_tests.cpp
            tests/simd/kinematics_tests.cpp
            tests/simd/jacobian_tests.cpp
            tests/simd/center_of_mass_tests.cpp
            tests/simd/contacts_tests.cpp
            tests/simd/constrained_dynamics_tests.cpp
            tests/simd/coriolis_centroidal_tests.cpp
            tests/simd/rnea_tests.cpp
            tests/simd/aba_tests.cpp
            tests/simd/crba_tests.cpp
            tests/simd/derivatives_tests.cpp
            tests/simd/jvp_tests.cpp
            tests/simd/vjp_tests.cpp
            tests/simd/parameters_tests.cpp
            tests/simd/step_tests.cpp
            tests/simd/thread_team_tests.cpp
            tests/simd/frame_kinematics_tests.cpp
            tests/simd/batch_tests.cpp
            tests/simd/allocation_tests.cpp
            tests/simd/error_tests.cpp
            tests/simd/umbrella_header_tests.cpp
            tests/simd/all_joints_tests.cpp
            tests/simd/physics_tests.cpp
            tests/simd/degenerate_models_tests.cpp)
        set(_articulus_simd_test_libs articulus)
        set(_articulus_simd_test_defs)
        if(TARGET articulus_io AND EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
            list(APPEND _articulus_simd_test_sources tests/simd/asset_tests.cpp)
            list(APPEND _articulus_simd_test_defs
                ARTICULUS_SIMD_HAS_URDF_ASSETS=1
                ARTICULUS_ASSET_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
            list(APPEND _articulus_simd_test_libs articulus::io)
        endif()
        articulus_configure_test(articulus_simd_tests
            SOURCES ${_articulus_simd_test_sources}
            LINK_LIBRARIES ${_articulus_simd_test_libs}
            COMPILE_DEFINITIONS ${_articulus_simd_test_defs}
            LABELS "simd")

        articulus_configure_test(articulus_simd_structural_tests
            NO_VALIDATION
            SOURCES tests/structural/simd_tests.cpp
            LINK_LIBRARIES articulus
            LABELS "simd;structural")
    endif()

    if(TARGET articulus_cuda)
        set(_articulus_cuda_test_target articulus::cuda)
        if(NOT ARTICULUS_ENABLE_RUNTIME_VALIDATION)
            # Keep the production CUDA target on the fast unchecked path. The
            # CUDA error tests need a separate checked backend because the
            # validation code is compiled into the .cu entry points.
            add_library(articulus_cuda_test_backend STATIC ${_articulus_cuda_sources})
            target_compile_features(articulus_cuda_test_backend PUBLIC cxx_std_17)
            set_target_properties(articulus_cuda_test_backend PROPERTIES
                CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            target_compile_options(articulus_cuda_test_backend PUBLIC
                $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
            target_compile_definitions(articulus_cuda_test_backend PRIVATE
                ARTICULUS_ENABLE_RUNTIME_VALIDATION=1)
            if(ARTICULUS_CUDA_STATIC_RUNTIME)
                target_link_libraries(
                    articulus_cuda_test_backend PUBLIC articulus CUDA::cudart_static)
            else()
                target_link_libraries(articulus_cuda_test_backend PUBLIC articulus CUDA::cudart)
            endif()
            set(_articulus_cuda_test_target articulus_cuda_test_backend)
        endif()

        set(_articulus_cuda_test_sources
            tests/cuda/main.cu
            tests/cuda/lie_tests.cu
            tests/cuda/model_tests.cu
            tests/cuda/configuration_tests.cu
            tests/cuda/kinematics_tests.cu
            tests/cuda/jacobian_tests.cu
            tests/cuda/center_of_mass_tests.cu
            tests/cuda/contacts_tests.cu
            tests/cuda/constrained_dynamics_tests.cu
            tests/cuda/coriolis_centroidal_tests.cu
            tests/cuda/rnea_tests.cu
            tests/cuda/aba_tests.cu
            tests/cuda/crba_tests.cu
            tests/cuda/derivatives_tests.cu
            tests/cuda/jvp_tests.cu
            tests/cuda/vjp_tests.cu
            tests/cuda/parameters_tests.cu
            tests/cuda/frame_kinematics_tests.cu
            tests/cuda/batch_tests.cu
            tests/cuda/error_tests.cu
            tests/cuda/regime_tests.cu
            tests/cuda/physics_tests.cu
            tests/cuda/degenerate_models_tests.cu
            tests/cuda/all_joints_tests.cu)
        # Its reference is long double on the host; the HD templates instantiated with it never run
        # on the device.
        set_source_files_properties(tests/cuda/configuration_tests.cu PROPERTIES
            COMPILE_OPTIONS "--diag-suppress=20208")
        set(_articulus_cuda_test_libs ${_articulus_cuda_test_target})
        set(_articulus_cuda_test_defs)
        if(TARGET articulus_io AND EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
            list(APPEND _articulus_cuda_test_sources tests/cuda/asset_tests.cu)
            list(APPEND _articulus_cuda_test_defs
                ARTICULUS_CUDA_HAS_URDF_ASSETS=1
                ARTICULUS_ASSET_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
            list(APPEND _articulus_cuda_test_libs articulus::io)
        endif()
        articulus_configure_test(articulus_cuda_tests
            CUDA
            SOURCES ${_articulus_cuda_test_sources}
            LINK_LIBRARIES ${_articulus_cuda_test_libs}
            COMPILE_DEFINITIONS ${_articulus_cuda_test_defs}
            SKIP_RETURN_CODE 77
            LABELS "cuda")

        # The production backend (validation off by default), not the checked
        # test backend: structural checks must hold there.
        articulus_configure_test(articulus_cuda_structural_tests
            NO_VALIDATION
            CUDA
            SOURCES tests/structural/cuda_tests.cu
            LINK_LIBRARIES articulus::cuda
            SKIP_RETURN_CODE 77
            LABELS "cuda;structural")

        articulus_configure_test(articulus_cuda_prod_smoke_tests
            NO_VALIDATION
            CUDA
            SOURCES tests/cuda/prod_smoke_tests.cu
            LINK_LIBRARIES articulus::cuda
            SKIP_RETURN_CODE 77
            LABELS "cuda;smoke")
    endif()

    # Installs this build tree to a temporary prefix and builds a separate project against it.
    if(ARTICULUS_INSTALL)
        add_test(NAME articulus_install
            COMMAND "${CMAKE_COMMAND}"
                "-DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
                "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/tests/install"
                "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/articulus_install_test"
                "-DCONFIG=$<CONFIG>"
                "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
                "-DCUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/install/run.cmake")
        set_tests_properties(articulus_install PROPERTIES LABELS "install" RUN_SERIAL TRUE)
    endif()

    if(TARGET articulus_io)
        articulus_configure_test(articulus_io_tests
            SOURCES
                tests/io/main.cpp
                tests/io/parser_tests.cpp
                tests/io/model_tests.cpp
                tests/io/mjcf_tests.cpp
            LINK_LIBRARIES articulus::io
            COMPILE_DEFINITIONS
                ARTICULUS_ASSET_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}"
                ARTICULUS_ASSET_MJCF_DIR="${ARTICULUS_MJCF_ASSET_DIR}"
            LABELS "io")

        if(EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
            articulus_configure_test(articulus_asset_tests
                SOURCES tests/assets/main.cpp tests/assets/asset_tests.cpp
                LINK_LIBRARIES articulus::io
                COMPILE_DEFINITIONS ARTICULUS_ASSET_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}"
                LABELS "cpu;urdf")
        endif()

        if(ARTICULUS_BUILD_PINOCCHIO_TESTS)
            if(ARTICULUS_PINOCCHIO_TARGET)
                set(_articulus_pinocchio_test_sources
                    tests/pinocchio/main.cpp
                    tests/pinocchio/lie_tests.cpp
                    tests/pinocchio/configuration_tests.cpp
                    tests/pinocchio/kinematics_tests.cpp
                    tests/pinocchio/center_of_mass_tests.cpp
                    tests/pinocchio/contacts_tests.cpp
                    tests/pinocchio/constrained_dynamics_tests.cpp
                    tests/pinocchio/coriolis_centroidal_tests.cpp
                    tests/pinocchio/dynamics_tests.cpp)
                set(_articulus_pinocchio_test_defs
                    ARTICULUS_ASSET_URDF_DIR="${ARTICULUS_URDF_ASSET_DIR}")
                if(EXISTS "${ARTICULUS_URDF_ASSET_DIR}")
                    list(APPEND _articulus_pinocchio_test_sources tests/pinocchio/asset_tests.cpp)
                    list(APPEND _articulus_pinocchio_test_defs ARTICULUS_PINOCCHIO_HAS_URDF_ASSETS=1)
                endif()
                articulus_configure_test(articulus_pinocchio_tests
                    SOURCES ${_articulus_pinocchio_test_sources}
                    LINK_LIBRARIES articulus::io ${ARTICULUS_PINOCCHIO_TARGET}
                    COMPILE_DEFINITIONS ${_articulus_pinocchio_test_defs}
                    LABELS "pinocchio")
            else()
                message(STATUS "Pinocchio was not found; comparison tests will not be built")
            endif()
        endif()
    endif()

    if(TARGET articulus_viewer)
        articulus_configure_test(articulus_viz_tests
            SOURCES
                tests/viz/main.cpp
                tests/viz/viewer_tests.cpp
            LINK_LIBRARIES articulus::viewer
            LABELS "viz")
    endif()
endif()

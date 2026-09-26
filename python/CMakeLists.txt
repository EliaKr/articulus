# nanobind Python bindings (module `articulus._core`). Built when ARTICULUS_BUILD_PYTHON=ON, either
# directly or through scikit-build-core (pyproject.toml at the repository root).
find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)

if(NOT nanobind_DIR)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_VARIABLE _articulus_nanobind_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _articulus_nanobind_status)
    if(_articulus_nanobind_status EQUAL 0)
        list(APPEND CMAKE_PREFIX_PATH "${_articulus_nanobind_dir}")
    endif()
endif()
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_core
    NB_STATIC
    src/module.cpp
    src/model.cpp
    src/urdf.cpp
    src/scalar.cpp
    src/simd.cpp)
target_link_libraries(_core PRIVATE articulus)
# Python callers pass arbitrary data: keep the library's input validation on.
target_compile_definitions(_core PRIVATE ARTICULUS_ENABLE_RUNTIME_VALIDATION=1)
if(TARGET articulus_urdf)
    target_link_libraries(_core PRIVATE articulus_urdf)
    target_compile_definitions(_core PRIVATE ARTICULUS_PYTHON_HAS_URDF=1)
endif()
set_target_properties(_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/articulus")

# The pure-Python package next to the extension so the build tree is importable.
file(GLOB _articulus_python_files "${CMAKE_CURRENT_SOURCE_DIR}/articulus/*")
foreach(_file IN LISTS _articulus_python_files)
    get_filename_component(_name "${_file}" NAME)
    configure_file("${_file}" "${CMAKE_CURRENT_BINARY_DIR}/articulus/${_name}" COPYONLY)
endforeach()

# The CUDA extension (`articulus._cuda`): built when the CUDA backend is enabled. It links a copy of the
# CUDA backend compiled with runtime validation (Python callers pass arbitrary data) and shares the Model
# type with `_core` through nanobind's type registry.
if(ARTICULUS_BUILD_CUDA AND TARGET articulus_cuda)
    set(_python_cuda_sources ${_articulus_cuda_sources})
    list(TRANSFORM _python_cuda_sources PREPEND "${PROJECT_SOURCE_DIR}/")
    add_library(articulus_python_cuda_backend STATIC ${_python_cuda_sources})
    target_compile_features(articulus_python_cuda_backend PUBLIC cxx_std_17)
    set_target_properties(articulus_python_cuda_backend PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
    target_compile_options(articulus_python_cuda_backend PUBLIC
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    target_compile_definitions(articulus_python_cuda_backend PRIVATE
        ARTICULUS_ENABLE_RUNTIME_VALIDATION=1)
    target_link_libraries(articulus_python_cuda_backend PUBLIC articulus CUDA::cudart)

    nanobind_add_module(_cuda NB_STATIC src/cuda.cpp)
    target_link_libraries(_cuda PRIVATE articulus_python_cuda_backend)
    target_compile_definitions(_cuda PRIVATE ARTICULUS_ENABLE_RUNTIME_VALIDATION=1)
    set_target_properties(_cuda PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/articulus")
    install(TARGETS _cuda LIBRARY DESTINATION articulus)
    set(_articulus_python_cuda_built ON)
endif()

# The browser viewer (`articulus._viz`, exposed as `articulus.viz`): built when the viewer library is.
if(TARGET articulus_viewer)
    nanobind_add_module(_viz NB_STATIC src/viz.cpp)
    target_link_libraries(_viz PRIVATE articulus_viewer)
    target_compile_definitions(_viz PRIVATE ARTICULUS_ENABLE_RUNTIME_VALIDATION=1)
    set_target_properties(_viz PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/articulus")
    configure_file("${PROJECT_SOURCE_DIR}/src/viz/frontend/viewer.html"
        "${CMAKE_CURRENT_BINARY_DIR}/articulus/viewer.html" COPYONLY)
    configure_file("${PROJECT_SOURCE_DIR}/src/viz/frontend/logo.png"
        "${CMAKE_CURRENT_BINARY_DIR}/articulus/logo.png" COPYONLY)
    install(TARGETS _viz LIBRARY DESTINATION articulus)
    install(FILES "${PROJECT_SOURCE_DIR}/src/viz/frontend/viewer.html"
        "${PROJECT_SOURCE_DIR}/src/viz/frontend/logo.png" DESTINATION articulus)
endif()

# Type stubs (`_core.pyi`, and `batch`'s) for IDEs and type checkers.
option(ARTICULUS_PYTHON_STUBS "Generate type stubs for the Python module" ON)
if(ARTICULUS_PYTHON_STUBS)
    nanobind_add_stub(_core_stub
        MODULE articulus._core
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/articulus/_core.pyi"
        PYTHON_PATH "${CMAKE_CURRENT_BINARY_DIR}"
        DEPENDS _core
        MARKER_FILE "${CMAKE_CURRENT_BINARY_DIR}/articulus/py.typed")
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/articulus/_core.pyi" DESTINATION articulus)
    if(_articulus_python_cuda_built)
        nanobind_add_stub(_cuda_stub
            MODULE articulus._cuda
            OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/articulus/_cuda.pyi"
            PYTHON_PATH "${CMAKE_CURRENT_BINARY_DIR}"
            DEPENDS _cuda _core_stub)
        install(FILES "${CMAKE_CURRENT_BINARY_DIR}/articulus/_cuda.pyi" DESTINATION articulus)
    endif()
endif()

install(TARGETS _core LIBRARY DESTINATION articulus)

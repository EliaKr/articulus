# nanobind Python bindings (module `articulus._core`). Built when ARTICULUS_BUILD_PYTHON=ON, either
# directly or through scikit-build-core (pyproject.toml at the repository root).
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)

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

option(ARTICULUS_PYTHON_STUBS "Generate type stubs for the Python module" ON)
option(ARTICULUS_BUILD_JAX_FFI "Build XLA FFI targets into _core and _cuda" ON)

set(_articulus_cuda_python_sources
    src/cuda_batch.cpp
    src/cuda_dynamics.cpp
    src/cuda_contacts.cpp
    src/cuda_kinematics.cpp
    src/cuda_manifold.cpp)
if(ARTICULUS_BUILD_JAX_FFI)
    list(APPEND _articulus_cuda_python_sources
        src/jax_ffi_cuda.cpp
        src/jax_ffi_cuda_manifold.cpp
        src/jax_ffi_cuda_dynamics.cpp
        src/jax_ffi_cuda_kinematics.cpp
        src/jax_ffi_cuda_contacts.cpp
        src/jax_ffi_cuda_params.cpp)
endif()

# The CUDA plugin wheels (`articulus-cuda12`, `articulus-cuda13`, python/cuda*/pyproject.toml) set this to
# their import package: only `_cuda` is built, and installed there; `articulus` finds it at import time.
set(ARTICULUS_PYTHON_CUDA_PACKAGE "" CACHE STRING
    "Build only the CUDA extension, as the plugin package of this name")
if(ARTICULUS_PYTHON_CUDA_PACKAGE)
    if(NOT TARGET articulus_cuda)
        message(FATAL_ERROR "ARTICULUS_PYTHON_CUDA_PACKAGE needs ARTICULUS_BUILD_CUDA=ON")
    endif()
    nanobind_add_module(_cuda NB_STATIC NOMINSIZE ${_articulus_cuda_python_sources})
    target_link_libraries(_cuda PRIVATE articulus_cuda)
    if(ARTICULUS_BUILD_JAX_FFI)
        target_include_directories(_cuda SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/third_party/xla_ffi")
        target_compile_definitions(_cuda PRIVATE ARTICULUS_PYTHON_HAS_JAX_FFI=1)
    endif()
    set_target_properties(_cuda PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${ARTICULUS_PYTHON_CUDA_PACKAGE}")
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/cuda_plugin/__init__.py"
        "${CMAKE_CURRENT_BINARY_DIR}/${ARTICULUS_PYTHON_CUDA_PACKAGE}/__init__.py" COPYONLY)
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/articulus/py.typed"
        "${CMAKE_CURRENT_BINARY_DIR}/${ARTICULUS_PYTHON_CUDA_PACKAGE}/py.typed" COPYONLY)
    install(TARGETS _cuda LIBRARY DESTINATION "${ARTICULUS_PYTHON_CUDA_PACKAGE}")
    install(FILES cuda_plugin/__init__.py articulus/py.typed
        DESTINATION "${ARTICULUS_PYTHON_CUDA_PACKAGE}")
    if(ARTICULUS_PYTHON_STUBS)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -c "import articulus"
            RESULT_VARIABLE _articulus_base_importable
            OUTPUT_QUIET ERROR_QUIET)
        if(_articulus_base_importable EQUAL 0)
            nanobind_add_stub(_cuda_stub
                MODULE "${ARTICULUS_PYTHON_CUDA_PACKAGE}._cuda"
                OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${ARTICULUS_PYTHON_CUDA_PACKAGE}/_cuda.pyi"
                PYTHON_PATH "${CMAKE_CURRENT_BINARY_DIR}"
                DEPENDS _cuda)
            install(FILES "${CMAKE_CURRENT_BINARY_DIR}/${ARTICULUS_PYTHON_CUDA_PACKAGE}/_cuda.pyi"
                DESTINATION "${ARTICULUS_PYTHON_CUDA_PACKAGE}")
        else()
            message(STATUS
                "Skipping _cuda.pyi stub generation for ${ARTICULUS_PYTHON_CUDA_PACKAGE} "
                "(base `articulus` package is not installed in ${Python_EXECUTABLE})")
        endif()
    endif()
    return()
endif()

# NOMINSIZE: nanobind otherwise appends -Os to Release builds, which made the algorithms run 1.5-3x slower
# than the same code compiled by C++ (-O3); the library is the point of this module, not a small binary.
set(_articulus_core_python_sources
    src/module.cpp
    src/model.cpp
    src/urdf.cpp
    src/scalar.cpp
    src/simd.cpp
    src/manifold.cpp)
if(ARTICULUS_BUILD_JAX_FFI)
    list(APPEND _articulus_core_python_sources
        src/jax_ffi_cpu.cpp
        src/jax_ffi_cpu_manifold.cpp
        src/jax_ffi_cpu_dynamics.cpp
        src/jax_ffi_cpu_kinematics.cpp
        src/jax_ffi_cpu_contacts.cpp
        src/jax_ffi_cpu_params.cpp)
endif()

nanobind_add_module(_core
    NB_STATIC
    NOMINSIZE
    ${_articulus_core_python_sources})
target_link_libraries(_core PRIVATE articulus)
if(ARTICULUS_BUILD_JAX_FFI)
    target_include_directories(_core SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/third_party/xla_ffi")
    target_compile_definitions(_core PRIVATE ARTICULUS_PYTHON_HAS_JAX_FFI=1)
endif()
# No extra checking: the bindings behave like the C++ API (the library's runtime validation follows the
# project option ARTICULUS_ENABLE_RUNTIME_VALIDATION, off by default, exactly as in C++ builds).
if(TARGET articulus_io)
    target_link_libraries(_core PRIVATE articulus_io)
    target_compile_definitions(_core PRIVATE ARTICULUS_PYTHON_HAS_URDF=1)
endif()
set_target_properties(_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/articulus")

# The pure-Python package next to the extension so the build tree is importable.
file(GLOB _articulus_python_files "${CMAKE_CURRENT_SOURCE_DIR}/articulus/*.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/articulus/py.typed")
foreach(_file IN LISTS _articulus_python_files)
    get_filename_component(_name "${_file}" NAME)
    configure_file("${_file}" "${CMAKE_CURRENT_BINARY_DIR}/articulus/${_name}" COPYONLY)
endforeach()
file(GLOB _articulus_torch_files "${CMAKE_CURRENT_SOURCE_DIR}/articulus/torch/*.py")
foreach(_file IN LISTS _articulus_torch_files)
    get_filename_component(_name "${_file}" NAME)
    configure_file("${_file}" "${CMAKE_CURRENT_BINARY_DIR}/articulus/torch/${_name}" COPYONLY)
endforeach()
file(GLOB _articulus_jax_files "${CMAKE_CURRENT_SOURCE_DIR}/articulus/jax/*.py")
foreach(_file IN LISTS _articulus_jax_files)
    get_filename_component(_name "${_file}" NAME)
    configure_file("${_file}" "${CMAKE_CURRENT_BINARY_DIR}/articulus/jax/${_name}" COPYONLY)
endforeach()

# The CUDA extension (`articulus._cuda`): built when the CUDA backend is enabled; it links that backend and
# shares the Model type with `_core` through nanobind's type registry.
if(ARTICULUS_BUILD_CUDA AND TARGET articulus_cuda)
    nanobind_add_module(_cuda NB_STATIC NOMINSIZE ${_articulus_cuda_python_sources})
    target_link_libraries(_cuda PRIVATE articulus_cuda)
    if(ARTICULUS_BUILD_JAX_FFI)
        target_include_directories(_cuda SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/third_party/xla_ffi")
        target_compile_definitions(_cuda PRIVATE ARTICULUS_PYTHON_HAS_JAX_FFI=1)
    endif()
    set_target_properties(_cuda PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/articulus")
    install(TARGETS _cuda LIBRARY DESTINATION articulus)
    set(_articulus_python_cuda_built ON)
endif()

# The browser viewer (`articulus._viz`, exposed as `articulus.viz`): built when the viewer library is.
if(TARGET articulus_viewer)
    nanobind_add_module(_viz NB_STATIC src/viz.cpp)
    target_link_libraries(_viz PRIVATE articulus_viewer)
    set_target_properties(_viz PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/articulus")
    configure_file("${PROJECT_SOURCE_DIR}/src/viz/frontend/viewer.html"
        "${CMAKE_CURRENT_BINARY_DIR}/articulus/viewer.html" COPYONLY)
    configure_file("${PROJECT_SOURCE_DIR}/src/viz/frontend/logo.png"
        "${CMAKE_CURRENT_BINARY_DIR}/articulus/logo.png" COPYONLY)
    install(TARGETS _viz LIBRARY DESTINATION articulus)
    install(FILES "${PROJECT_SOURCE_DIR}/src/viz/frontend/viewer.html"
        "${PROJECT_SOURCE_DIR}/src/viz/frontend/logo.png" DESTINATION articulus)
    # _viz embeds three.js (MIT).
    install(FILES "${PROJECT_SOURCE_DIR}/src/viz/frontend/vendor/three-0.160.0/LICENSE"
        DESTINATION articulus RENAME LICENSE.three.js)
endif()

# The benchmarks' private module (`_articulus_loops`, benchmarks/python/loops.cpp): the CPU-<N>T scalar
# loops for the Python problem benchmarks, next to the package in the build tree and never installed.
if(ARTICULUS_BUILD_BENCHMARKS)
    nanobind_add_module(_articulus_loops NB_STATIC NOMINSIZE
        "${PROJECT_SOURCE_DIR}/benchmarks/python/loops.cpp")
    target_link_libraries(_articulus_loops PRIVATE articulus)
    set_target_properties(_articulus_loops PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
endif()

# Type stubs (`_core/` including `batch` and `manifold`, plus `_viz.pyi` and `_cuda.pyi`) for IDEs,
# type checkers, and the Python API reference.
if(ARTICULUS_PYTHON_STUBS)
    nanobind_add_stub(_core_stub
        MODULE articulus._core
        OUTPUT
            "${CMAKE_CURRENT_BINARY_DIR}/articulus/_core/__init__.pyi"
            "${CMAKE_CURRENT_BINARY_DIR}/articulus/_core/batch.pyi"
            "${CMAKE_CURRENT_BINARY_DIR}/articulus/_core/manifold.pyi"
        OUTPUT_PATH "${CMAKE_CURRENT_BINARY_DIR}/articulus"
        RECURSIVE
        PYTHON_PATH "${CMAKE_CURRENT_BINARY_DIR}"
        DEPENDS _core
        MARKER_FILE "${CMAKE_CURRENT_BINARY_DIR}/articulus/py.typed")
    install(DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/articulus/_core" DESTINATION articulus)
    if(TARGET _viz)
        nanobind_add_stub(_viz_stub
            MODULE articulus._viz
            OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/articulus/_viz.pyi"
            PYTHON_PATH "${CMAKE_CURRENT_BINARY_DIR}"
            DEPENDS _viz _core_stub)
        install(FILES "${CMAKE_CURRENT_BINARY_DIR}/articulus/_viz.pyi" DESTINATION articulus)
    endif()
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

# Run by the articulus_install CTest test (see the top-level CMakeLists.txt).
function(run_step)
    execute_process(COMMAND ${ARGN} RESULT_VARIABLE _result)
    if(NOT _result EQUAL 0)
        message(FATAL_ERROR "Failed (${_result}): ${ARGN}")
    endif()
endfunction()

set(_prefix "${WORK_DIR}/prefix")
set(_build "${WORK_DIR}/build")
file(REMOVE_RECURSE "${WORK_DIR}")

set(_config_args)
if(CONFIG)
    set(_config_args --config "${CONFIG}")
endif()
run_step("${CMAKE_COMMAND}" --install "${BUILD_DIR}" --prefix "${_prefix}" ${_config_args})

# The private dependencies must not leak into the package, or the package could shadow, or be
# broken by, another installation of them.
foreach(_private_header IN ITEMS sleef.h tinyxml2.h)
    file(GLOB_RECURSE _leaked "${_prefix}/${_private_header}")
    if(_leaked)
        message(FATAL_ERROR "A private dependency was installed: ${_leaked}")
    endif()
endforeach()

set(_configure_args)
if(CUDA_ARCHITECTURES)
    list(APPEND _configure_args "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES}")
endif()
run_step("${CMAKE_COMMAND}" -S "${SOURCE_DIR}" -B "${_build}"
    "-DCMAKE_PREFIX_PATH=${_prefix}"
    "-DCMAKE_BUILD_TYPE=${CONFIG}"
    "-DCMAKE_CXX_COMPILER=${CXX_COMPILER}"
    ${_configure_args})
run_step("${CMAKE_COMMAND}" --build "${_build}" ${_config_args})
set(_ctest_config_args)
if(CONFIG)
    set(_ctest_config_args -C "${CONFIG}")
endif()
run_step("${CMAKE_CTEST_COMMAND}" --test-dir "${_build}" --output-on-failure ${_ctest_config_args})

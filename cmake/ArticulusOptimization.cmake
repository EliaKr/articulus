include_guard(GLOBAL)

if(MSVC)
    set(_articulus_default_release_optimization_flags "/O2")
else()
    set(_articulus_default_release_optimization_flags "-O3")
endif()

set(ARTICULUS_RELEASE_OPTIMIZATION_FLAGS
    "${_articulus_default_release_optimization_flags}" CACHE STRING
    "Release optimization flags applied to Articulus and its private dependencies")
option(ARTICULUS_ENABLE_NATIVE_ARCHITECTURE
    "Enable host-native CPU instructions for Release builds" ON)
set(ARTICULUS_NATIVE_ARCHITECTURE "native" CACHE STRING
    "Architecture passed to the compiler, for example native or x86-64-v3")

function(articulus_get_release_optimization_flags output_variable)
    separate_arguments(_release_flags NATIVE_COMMAND
        "${ARTICULUS_RELEASE_OPTIMIZATION_FLAGS}")

    if(ARTICULUS_ENABLE_NATIVE_ARCHITECTURE
        AND ARTICULUS_NATIVE_ARCHITECTURE)
        if(MSVC)
            # MSVC has no -march=native equivalent. Permit an explicit /arch
            # value, but leave the default native setting to the compiler.
            if(NOT ARTICULUS_NATIVE_ARCHITECTURE STREQUAL "native")
                list(APPEND _release_flags
                    "/arch:${ARTICULUS_NATIVE_ARCHITECTURE}")
            endif()
        elseif(CMAKE_CXX_COMPILER_ID MATCHES
            "GNU|Clang|AppleClang|IntelLLVM|Intel|NVHPC")
            list(APPEND _release_flags
                "-march=${ARTICULUS_NATIVE_ARCHITECTURE}")
        endif()
    endif()

    set(${output_variable} "${_release_flags}" PARENT_SCOPE)
endfunction()

function(_articulus_append_unique_release_flags cache_variable)
    set(_current_flags "${${cache_variable}}")
    foreach(_flag IN LISTS ARGN)
        if(NOT _flag)
            continue()
        endif()

        # Do not add a second optimization level or architecture selection if
        # the caller/toolchain already supplied one. The explicit Articulus
        # defaults remain available when the toolchain did not set them.
        if(_flag MATCHES "^-O[0-9sfastz]+$" OR _flag MATCHES "^/O[0-9]")
            string(FIND " ${_current_flags} " " ${_flag} "
                _existing_optimization_flag)
            if(NOT _existing_optimization_flag EQUAL -1)
                continue()
            endif()
        elseif(_flag MATCHES "^-march=" OR _flag MATCHES "^-mcpu=")
            string(REGEX MATCH "(^|[ \t])-(march|mcpu)=[^ \t]+([ \t]|$)"
                _existing_architecture_flag "${_current_flags}")
            if(_existing_architecture_flag)
                continue()
            endif()
        elseif(_flag MATCHES "^/arch:")
            string(REGEX MATCH "(^|[ \t])/arch:[^ \t]+([ \t]|$)"
                _existing_msvc_architecture_flag "${_current_flags}")
            if(_existing_msvc_architecture_flag)
                continue()
            endif()
        else()
            string(FIND " ${_current_flags} " " ${_flag} " _existing_flag)
            if(NOT _existing_flag EQUAL -1)
                continue()
            endif()
        endif()

        if(_current_flags)
            string(APPEND _current_flags " ")
        endif()
        string(APPEND _current_flags "${_flag}")
    endforeach()
    set(${cache_variable} "${_current_flags}" CACHE STRING
        "Release flags with Articulus optimizations" FORCE)
endfunction()

function(articulus_configure_release_optimization_flags)
    articulus_get_release_optimization_flags(_release_flags)
    if(CMAKE_CXX_COMPILER)
        _articulus_append_unique_release_flags(CMAKE_CXX_FLAGS_RELEASE
            ${_release_flags})
    endif()
    if(CMAKE_C_COMPILER)
        _articulus_append_unique_release_flags(CMAKE_C_FLAGS_RELEASE
            ${_release_flags})
    endif()

    string(JOIN " " _release_flags_text ${_release_flags})
    message(STATUS "Articulus Release optimization flags: ${_release_flags_text}")
endfunction()

# The optimization level applies to Release only. The architecture applies to every configuration,
# so Debug and RelWithDebInfo builds compile the same SIMD path (Pack width) as Release.
function(articulus_apply_release_optimization_flags target visibility)
    articulus_get_release_optimization_flags(_release_flags)
    foreach(_flag IN LISTS _release_flags)
        if(_flag MATCHES "^-O[0-9sfastz]+$" OR _flag MATCHES "^/O[0-9]")
            string(FIND " ${CMAKE_CXX_FLAGS_RELEASE} " " ${_flag} "
                _existing_optimization_flag)
            if(NOT _existing_optimization_flag EQUAL -1)
                continue()
            endif()
            target_compile_options("${target}" ${visibility}
                "$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:${_flag}>")
            continue()
        endif()

        if(_flag MATCHES "^-march=" OR _flag MATCHES "^-mcpu=")
            set(_architecture_pattern "(^|[ \t])-(march|mcpu)=[^ \t]+([ \t]|$)")
        elseif(_flag MATCHES "^/arch:")
            set(_architecture_pattern "(^|[ \t])/arch:[^ \t]+([ \t]|$)")
        else()
            target_compile_options("${target}" ${visibility}
                "$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:${_flag}>")
            continue()
        endif()
        # An architecture the caller/toolchain already supplied wins: for every configuration when
        # it is in CMAKE_CXX_FLAGS, for Release when it is in CMAKE_CXX_FLAGS_RELEASE. Installed
        # packages carry their architecture separately (INSTALL_INTERFACE in CMakeLists.txt).
        string(REGEX MATCH "${_architecture_pattern}" _existing_architecture_flag
            "${CMAKE_CXX_FLAGS}")
        if(_existing_architecture_flag)
            continue()
        endif()
        string(REGEX MATCH "${_architecture_pattern}" _existing_release_architecture_flag
            "${CMAKE_CXX_FLAGS_RELEASE}")
        if(_existing_release_architecture_flag)
            target_compile_options("${target}" ${visibility}
                "$<BUILD_INTERFACE:$<$<AND:$<NOT:$<CONFIG:Release>>,$<COMPILE_LANGUAGE:CXX>>:${_flag}>>")
        else()
            target_compile_options("${target}" ${visibility}
                "$<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:CXX>:${_flag}>>")
        endif()
    endforeach()
endfunction()

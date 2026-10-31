if(NOT DEFINED ARTICULUS_PATCH_SOURCE_DIR OR NOT IS_DIRECTORY "${ARTICULUS_PATCH_SOURCE_DIR}")
    message(FATAL_ERROR "ARTICULUS_PATCH_SOURCE_DIR must name a dependency source tree")
endif()

if(NOT DEFINED ARTICULUS_PATCH_UNINSTALL_TARGET)
    set(ARTICULUS_PATCH_UNINSTALL_TARGET articulus_dependency_uninstall)
endif()

file(GLOB_RECURSE _articulus_cmake_files
    "${ARTICULUS_PATCH_SOURCE_DIR}/*CMakeLists.txt")
foreach(_cmake_file IN LISTS _articulus_cmake_files)
    file(READ "${_cmake_file}" _cmake_text)
    set(_patched_text "${_cmake_text}")
    string(REPLACE
        "add_custom_target(uninstall"
        "add_custom_target(${ARTICULUS_PATCH_UNINSTALL_TARGET}"
        _patched_text "${_patched_text}")
    string(REPLACE
        "add_custom_target ( uninstall"
        "add_custom_target ( ${ARTICULUS_PATCH_UNINSTALL_TARGET}"
        _patched_text "${_patched_text}")
    string(REGEX REPLACE
        "add_custom_target[ \\t\\r\\n]*\\([ \\t\\r\\n]*uninstall([ \\t\\r\\n])"
        "add_custom_target(${ARTICULUS_PATCH_UNINSTALL_TARGET}\\1"
        _patched_text "${_patched_text}")
    string(REGEX REPLACE
        "add_library\\(([^\\r\\n]*[ \\t])SHARED([ \\t\\r\\n])"
        "add_library(\\1STATIC\\2"
        _patched_text "${_patched_text}")
    if(NOT _patched_text STREQUAL _cmake_text)
        file(WRITE "${_cmake_file}" "${_patched_text}")
    endif()
endforeach()

# Pinocchio v4 explicitly selects a shared library in src/CMakeLists.txt.
set(_pinocchio_cmake "${ARTICULUS_PATCH_SOURCE_DIR}/src/CMakeLists.txt")
if(EXISTS "${_pinocchio_cmake}")
    file(READ "${_pinocchio_cmake}" _pinocchio_text)
    string(REPLACE
        "set(LIBRARY_TYPE SHARED)"
        "set(LIBRARY_TYPE STATIC)"
        _pinocchio_text "${_pinocchio_text}")
    file(WRITE "${_pinocchio_cmake}" "${_pinocchio_text}")
endif()

# jrl-cmakemodules forces Boost_USE_STATIC_LIBS off, here and in the package config it exports, and
# a static-only Boost's package config rejects such a search. A -D option cannot override it.
set(_jrl_boost_cmake "${ARTICULUS_PATCH_SOURCE_DIR}/cmake/boost.cmake")
if(EXISTS "${_jrl_boost_cmake}")
    file(READ "${_jrl_boost_cmake}" _jrl_boost_text)
    string(REGEX REPLACE
        "([Ss][Ee][Tt]\\(Boost_USE_STATIC_LIBS) OFF\\)"
        "\\1 ON)"
        _jrl_boost_text "${_jrl_boost_text}")
    file(WRITE "${_jrl_boost_cmake}" "${_jrl_boost_text}")
endif()

# urdfdom 5.1.2's parser header uses world types without including them.
set(_urdf_parser_header
    "${ARTICULUS_PATCH_SOURCE_DIR}/urdf_parser/include/urdf_parser/urdf_parser.h")
if(EXISTS "${_urdf_parser_header}")
    file(READ "${_urdf_parser_header}" _urdf_parser_header_text)
    string(FIND "${_urdf_parser_header_text}" "#include <urdf_world/types.h>"
        _urdf_world_types_pos)
    if(_urdf_world_types_pos EQUAL -1)
        string(REPLACE
            "#include <urdf_model/types.h>"
            "#include <urdf_model/types.h>\n#include <urdf_world/types.h>"
            _urdf_parser_header_text "${_urdf_parser_header_text}")
        file(WRITE "${_urdf_parser_header}" "${_urdf_parser_header_text}")
    endif()
endif()

# urdfdom's installed export refers to console_bridge but its generated
# package config does not load that target. Make the private cache package
# self-contained when it is consumed by Pinocchio.
set(_urdfdom_config_template
    "${ARTICULUS_PATCH_SOURCE_DIR}/cmake/urdfdom-config.cmake.in")
if(EXISTS "${_urdfdom_config_template}")
    file(READ "${_urdfdom_config_template}" _urdfdom_config_text)
    string(FIND "${_urdfdom_config_text}" "find_package(console_bridge"
        _console_bridge_find_pos)
    if(_console_bridge_find_pos EQUAL -1)
        string(REPLACE
            "@PACKAGE_INIT@"
            "@PACKAGE_INIT@\n\nfind_package(console_bridge CONFIG REQUIRED)\nfind_package(tinyxml2 CONFIG REQUIRED)"
            _urdfdom_config_text "${_urdfdom_config_text}")
        file(WRITE "${_urdfdom_config_template}" "${_urdfdom_config_text}")
    endif()
endif()

# Keep Pinocchio's unit-test project out of the dependency cache.
set(_pinocchio_root_cmake "${ARTICULUS_PATCH_SOURCE_DIR}/CMakeLists.txt")
if(EXISTS "${_pinocchio_root_cmake}")
    file(READ "${_pinocchio_root_cmake}" _pinocchio_root_text)
    string(REPLACE
        "add_subdirectory(unittest)"
        "if(BUILD_TESTING)\n    add_subdirectory(unittest)\nendif()"
        _pinocchio_root_text "${_pinocchio_root_text}")
    file(WRITE "${_pinocchio_root_cmake}" "${_pinocchio_root_text}")
endif()

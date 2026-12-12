include(FetchContent)
set(_ARTICULUS_DEPENDENCIES_MODULE_DIR "${CMAKE_CURRENT_LIST_DIR}")

if(POLICY CMP0169)
    cmake_policy(SET CMP0169 OLD)
endif()
if(POLICY CMP0167)
    # We intentionally use FindBoost here because it honors
    # Boost_USE_STATIC_LIBS and can select archive-only installations.
    cmake_policy(SET CMP0167 OLD)
endif()

set(_ARTICULUS_DEPENDENCY_MODES AUTO SYSTEM PREBUILT FETCH)
if(NOT ARTICULUS_DEPENDENCY_MODE IN_LIST _ARTICULUS_DEPENDENCY_MODES)
    message(FATAL_ERROR
        "ARTICULUS_DEPENDENCY_MODE must be one of: AUTO, SYSTEM, PREBUILT, FETCH")
endif()

function(_articulus_target_is_static target result)
    if(NOT TARGET "${target}")
        set(${result} FALSE PARENT_SCOPE)
        return()
    endif()

    get_target_property(_type "${target}" TYPE)
    if(_type STREQUAL "STATIC_LIBRARY")
        set(${result} TRUE PARENT_SCOPE)
        return()
    endif()

    if(_type STREQUAL "SHARED_LIBRARY" OR _type STREQUAL "MODULE_LIBRARY")
        set(${result} FALSE PARENT_SCOPE)
        return()
    endif()

    get_target_property(_imported "${target}" IMPORTED)
    if(_imported)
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
                    set(${result} TRUE PARENT_SCOPE)
                else()
                    set(${result} FALSE PARENT_SCOPE)
                endif()
                return()
            endif()
        endforeach()
    endif()

    # Interface targets such as pinocchio::pinocchio forward to concrete
    # scalar/parser libraries. Inspect their direct target dependencies.
    get_target_property(_links "${target}" INTERFACE_LINK_LIBRARIES)
    if(_links AND NOT _links MATCHES "_links-NOTFOUND")
        set(_saw_library FALSE)
        foreach(_link IN LISTS _links)
            string(REGEX REPLACE "^\\$<[^:>]+:(.*)>$" "\\1" _link "${_link}")
            if(TARGET "${_link}")
                set(_saw_library TRUE)
                get_target_property(_link_type "${_link}" TYPE)
                if(_link_type STREQUAL "SHARED_LIBRARY" OR _link_type STREQUAL "MODULE_LIBRARY")
                    set(${result} FALSE PARENT_SCOPE)
                    return()
                endif()
            elseif(_link MATCHES "\\.(so|dylib|dll)(\\.[0-9]+)?$")
                set(${result} FALSE PARENT_SCOPE)
                return()
            endif()
        endforeach()
        if(_saw_library)
            set(${result} TRUE PARENT_SCOPE)
            return()
        endif()
    endif()

    set(${result} FALSE PARENT_SCOPE)
endfunction()

function(_articulus_write_wrapper package_name template_name)
    set(_wrapper_dir "${CMAKE_BINARY_DIR}/articulus-dependencies/${package_name}")
    file(MAKE_DIRECTORY "${_wrapper_dir}")
    configure_file(
        "${_ARTICULUS_DEPENDENCIES_MODULE_DIR}/${template_name}"
        "${_wrapper_dir}/${package_name}Config.cmake"
        @ONLY
    )
    if(ARGC GREATER 2)
        set(ARTICULUS_WRAPPER_VERSION "${ARGV2}")
        configure_file(
            "${_ARTICULUS_DEPENDENCIES_MODULE_DIR}/ArticulusPackageConfigVersion.cmake.in"
            "${_wrapper_dir}/${package_name}ConfigVersion.cmake"
            @ONLY
        )
    endif()
    set(${package_name}_DIR "${_wrapper_dir}" PARENT_SCOPE)
endfunction()

function(_articulus_patch_fetched_project source_dir uninstall_target)
    # Several small ROS dependencies install an identically named `uninstall`
    # target. Since FetchContent puts them in one build, give each project its
    # own name. Also normalize explicit SHARED declarations: BUILD_SHARED_LIBS
    # cannot override those declarations.
    file(GLOB_RECURSE _cmake_files "${source_dir}/*")
    list(FILTER _cmake_files INCLUDE REGEX "CMakeLists\\.txt$")
    foreach(_cmake_file IN LISTS _cmake_files)
        file(READ "${_cmake_file}" _cmake_text)
        set(_patched_text "${_cmake_text}")
        string(REPLACE
            "add_custom_target(uninstall"
            "add_custom_target(${uninstall_target}"
            _patched_text "${_patched_text}")
        string(REPLACE
            "add_custom_target ( uninstall"
            "add_custom_target ( ${uninstall_target}"
            _patched_text "${_patched_text}")
        string(REGEX REPLACE
            "add_custom_target[ \\t\\r\\n]*\\([ \\t\\r\\n]*uninstall([ \\t\\r\\n])"
            "add_custom_target(${uninstall_target}\\1"
            _patched_text "${_patched_text}")
        string(REGEX REPLACE
            "add_library\\(([^\\r\\n]*[ \\t])SHARED([ \\t\\r\\n])"
            "add_library(\\1STATIC\\2"
            _patched_text "${_patched_text}")
        string(REGEX REPLACE
            "cmake_minimum_required\\(VERSION [0-9]+(\\.[0-9]+)+"
            "cmake_minimum_required(VERSION 3.10"
            _patched_text "${_patched_text}")
        if(NOT _patched_text STREQUAL _cmake_text)
            file(WRITE "${_cmake_file}" "${_patched_text}")
        endif()
    endforeach()
endfunction()

function(_articulus_find_tinyxml2)
    if(ARTICULUS_PREBUILT_PREFIX)
        foreach(_articulus_package_dir
                "${ARTICULUS_PREBUILT_PREFIX}/lib/cmake/tinyxml2"
                "${ARTICULUS_PREBUILT_PREFIX}/lib/tinyxml2/cmake"
                "${ARTICULUS_PREBUILT_PREFIX}/lib/TinyXML2/cmake")
            if(IS_DIRECTORY "${_articulus_package_dir}")
                list(PREPEND CMAKE_PREFIX_PATH "${_articulus_package_dir}")
            endif()
        endforeach()
    endif()
    if(ARTICULUS_TINYXML2_DIR)
        set(tinyxml2_DIR "${ARTICULUS_TINYXML2_DIR}")
        list(PREPEND CMAKE_PREFIX_PATH "${ARTICULUS_TINYXML2_DIR}")
    endif()
    if(ARTICULUS_PREBUILT_PREFIX)
        list(PREPEND CMAKE_PREFIX_PATH "${ARTICULUS_PREBUILT_PREFIX}")
    endif()

    find_package(tinyxml2 CONFIG QUIET)
    if(TARGET tinyxml2::tinyxml2)
        _articulus_target_is_static(tinyxml2::tinyxml2 _static)
        if(_static OR NOT ARTICULUS_REQUIRE_STATIC_DEPENDENCIES)
            set(ARTICULUS_TINYXML2_TARGET tinyxml2::tinyxml2 PARENT_SCOPE)
            if(NOT _static)
                message(WARNING "Using a shared system TinyXML2 target")
            endif()
            return()
        endif()
        message(STATUS "Ignoring non-static TinyXML2 target")

        # A package may ship both shared and static archives while exporting
        # only the shared target. Prefer the archive in that case so the URDF
        # library remains statically linked.
        set(_tinyxml2_library_dir)
        foreach(_location_property
                IMPORTED_LOCATION_RELEASE
                IMPORTED_LOCATION_RELWITHDEBINFO
                IMPORTED_LOCATION_MINSIZEREL
                IMPORTED_LOCATION_DEBUG
                IMPORTED_LOCATION_NOCONFIG
                IMPORTED_LOCATION)
            get_target_property(_location tinyxml2::tinyxml2 "${_location_property}")
            if(_location AND NOT _location MATCHES "NOTFOUND")
                get_filename_component(_tinyxml2_library_dir "${_location}" DIRECTORY)
                break()
            endif()
        endforeach()
        if(_tinyxml2_library_dir)
            find_file(_tinyxml2_static_library
                NAMES libtinyxml2.a tinyxml2.lib tinyxml2_static.lib
                PATHS "${_tinyxml2_library_dir}" NO_DEFAULT_PATH NO_CACHE)
            get_filename_component(_tinyxml2_prefix
                "${_tinyxml2_library_dir}/.." ABSOLUTE)
            find_path(_tinyxml2_include_dir
                NAMES tinyxml2.h
                PATHS "${_tinyxml2_prefix}/include"
                NO_DEFAULT_PATH NO_CACHE)
            if(_tinyxml2_static_library AND _tinyxml2_include_dir)
                if(NOT TARGET articulus_prebuilt_tinyxml2)
                    add_library(articulus_prebuilt_tinyxml2 STATIC IMPORTED GLOBAL)
                    add_library(articulus::prebuilt_tinyxml2 ALIAS articulus_prebuilt_tinyxml2)
                    set_target_properties(articulus_prebuilt_tinyxml2 PROPERTIES
                        IMPORTED_LOCATION "${_tinyxml2_static_library}"
                        INTERFACE_INCLUDE_DIRECTORIES "${_tinyxml2_include_dir}")
                endif()
                set(ARTICULUS_TINYXML2_TARGET
                    articulus::prebuilt_tinyxml2 PARENT_SCOPE)
                message(STATUS
                    "Using static TinyXML2 archive: ${_tinyxml2_static_library}")
                return()
            endif()
        endif()
    endif()

    if(ARTICULUS_TINYXML2_INCLUDE_DIR AND ARTICULUS_TINYXML2_LIBRARY)
        if(NOT TARGET articulus::prebuilt_tinyxml2)
            add_library(articulus_prebuilt_tinyxml2 STATIC IMPORTED GLOBAL)
            add_library(articulus::prebuilt_tinyxml2 ALIAS articulus_prebuilt_tinyxml2)
            set_target_properties(articulus_prebuilt_tinyxml2 PROPERTIES
                IMPORTED_LOCATION "${ARTICULUS_TINYXML2_LIBRARY}"
                INTERFACE_INCLUDE_DIRECTORIES "${ARTICULUS_TINYXML2_INCLUDE_DIR}"
            )
        endif()
        set(ARTICULUS_TINYXML2_TARGET articulus::prebuilt_tinyxml2 PARENT_SCOPE)
    endif()
endfunction()

function(_articulus_find_sleef)
    if(ARTICULUS_PREBUILT_PREFIX)
        foreach(_articulus_package_dir
                "${ARTICULUS_PREBUILT_PREFIX}/lib/cmake/sleef"
                "${ARTICULUS_PREBUILT_PREFIX}/lib64/cmake/sleef"
                "${ARTICULUS_PREBUILT_PREFIX}/lib/sleef/cmake")
            if(IS_DIRECTORY "${_articulus_package_dir}")
                list(PREPEND CMAKE_PREFIX_PATH "${_articulus_package_dir}")
            endif()
        endforeach()
    endif()
    if(ARTICULUS_SLEEF_DIR)
        set(sleef_DIR "${ARTICULUS_SLEEF_DIR}")
        list(PREPEND CMAKE_PREFIX_PATH "${ARTICULUS_SLEEF_DIR}")
    endif()
    if(ARTICULUS_PREBUILT_PREFIX)
        list(PREPEND CMAKE_PREFIX_PATH "${ARTICULUS_PREBUILT_PREFIX}")
    endif()

    find_package(sleef CONFIG QUIET)
    set(_sleef_target "")
    foreach(_candidate sleef::sleef SLEEF::sleef SLEEF::SLEEF)
        if(TARGET "${_candidate}")
            set(_sleef_target "${_candidate}")
            break()
        endif()
    endforeach()
    set(_sleef_include_dir "${ARTICULUS_SLEEF_INCLUDE_DIR}")
    if(NOT _sleef_include_dir AND ARTICULUS_PREBUILT_PREFIX)
        find_path(_sleef_include_dir
            NAMES sleef.h
            PATHS "${ARTICULUS_PREBUILT_PREFIX}/include"
            NO_DEFAULT_PATH NO_CACHE)
    endif()
    if(NOT _sleef_include_dir AND ARTICULUS_SLEEF_DIR)
        get_filename_component(_sleef_config_parent
            "${ARTICULUS_SLEEF_DIR}" DIRECTORY)
        get_filename_component(_sleef_config_prefix
            "${_sleef_config_parent}/../.." ABSOLUTE)
        find_path(_sleef_include_dir
            NAMES sleef.h
            PATHS "${_sleef_config_prefix}/include"
            NO_DEFAULT_PATH NO_CACHE)
    endif()
    set(_sleef_search_paths)
    if(_sleef_target)
        _articulus_target_is_static("${_sleef_target}" _sleef_static)
        if(_sleef_static OR NOT ARTICULUS_REQUIRE_STATIC_DEPENDENCIES)
            set(ARTICULUS_SLEEF_TARGET "${_sleef_target}" PARENT_SCOPE)
            if(_sleef_include_dir)
                set(ARTICULUS_SLEEF_INCLUDE_DIR
                    "${_sleef_include_dir}" PARENT_SCOPE)
            endif()
            if(NOT _sleef_static)
                message(WARNING "Using a non-static SLEEF target")
            endif()
            return()
        endif()
        message(STATUS "Ignoring non-static SLEEF target")

        # Some package configurations export the shared archive as the
        # default target even when a static archive is installed alongside it.
        # Keep its location as a hint for the archive-only search below.
        foreach(_location_property
                IMPORTED_LOCATION_RELEASE
                IMPORTED_LOCATION_RELWITHDEBINFO
                IMPORTED_LOCATION_MINSIZEREL
                IMPORTED_LOCATION_DEBUG
                IMPORTED_LOCATION_NOCONFIG
                IMPORTED_LOCATION)
            get_target_property(_location "${_sleef_target}" "${_location_property}")
            if(_location AND NOT _location MATCHES "NOTFOUND")
                get_filename_component(_sleef_target_library_dir
                    "${_location}" DIRECTORY)
                list(APPEND _sleef_search_paths "${_sleef_target_library_dir}")
                break()
            endif()
        endforeach()
    endif()

    # Support a pre-built archive without requiring a SLEEF package config.
    # Restrict the search suffixes so a shared system library can never be
    # selected when static dependencies are required.
    if(ARTICULUS_SLEEF_LIBRARY)
        get_filename_component(_sleef_library_dir
            "${ARTICULUS_SLEEF_LIBRARY}" DIRECTORY)
        list(APPEND _sleef_search_paths "${_sleef_library_dir}")
    endif()
    if(ARTICULUS_PREBUILT_PREFIX)
        list(APPEND _sleef_search_paths
            "${ARTICULUS_PREBUILT_PREFIX}/lib"
            "${ARTICULUS_PREBUILT_PREFIX}/lib64")
    endif()
    set(_sleef_saved_suffixes "${CMAKE_FIND_LIBRARY_SUFFIXES}")
    set(CMAKE_FIND_LIBRARY_SUFFIXES .a .lib)
    if(ARTICULUS_SLEEF_LIBRARY)
        set(_sleef_static_library "${ARTICULUS_SLEEF_LIBRARY}")
    else()
        find_library(_sleef_static_library
            NAMES sleef libsleef
            PATHS ${_sleef_search_paths}
            NO_DEFAULT_PATH NO_CACHE)
    endif()
    set(CMAKE_FIND_LIBRARY_SUFFIXES "${_sleef_saved_suffixes}")

    if(_sleef_static_library AND _sleef_include_dir)
        if(NOT TARGET articulus_prebuilt_sleef)
            add_library(articulus_prebuilt_sleef STATIC IMPORTED GLOBAL)
            add_library(articulus::prebuilt_sleef ALIAS articulus_prebuilt_sleef)
            set_target_properties(articulus_prebuilt_sleef PROPERTIES
                IMPORTED_LOCATION "${_sleef_static_library}"
                INTERFACE_INCLUDE_DIRECTORIES "${_sleef_include_dir}")
            if(UNIX AND NOT APPLE)
                set_property(TARGET articulus_prebuilt_sleef APPEND PROPERTY
                    INTERFACE_LINK_LIBRARIES m)
            endif()
        endif()
        set(ARTICULUS_SLEEF_TARGET articulus::prebuilt_sleef PARENT_SCOPE)
        set(ARTICULUS_SLEEF_INCLUDE_DIR "${_sleef_include_dir}" PARENT_SCOPE)
        message(STATUS "Using static SLEEF archive: ${_sleef_static_library}")
    endif()
endfunction()

function(_articulus_fetch_sleef)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(SLEEF_BUILD_LIBM ON CACHE BOOL "" FORCE)
    set(SLEEF_BUILD_DFT OFF CACHE BOOL "" FORCE)
    set(SLEEF_BUILD_QUAD OFF CACHE BOOL "" FORCE)
    set(SLEEF_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_TESTER OFF CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_TESTER4 OFF CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_MPFR OFF CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_TLFLOAT OFF CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_OPENMP OFF CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_SSL OFF CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_FFTW OFF CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_AVX2 ON CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_AVX512F OFF CACHE BOOL "" FORCE)
    set(SLEEF_ENABLE_SSE2 OFF CACHE BOOL "" FORCE)
    set(SLEEF_SHOW_CONFIG OFF CACHE BOOL "" FORCE)

    FetchContent_Declare(
        sleef
        GIT_REPOSITORY "${ARTICULUS_SLEEF_GIT_REPOSITORY}"
        GIT_TAG "${ARTICULUS_SLEEF_GIT_TAG}"
        GIT_SHALLOW TRUE
    )
    FetchContent_GetProperties(sleef)
    if(NOT sleef_POPULATED)
        FetchContent_Populate(sleef)
    endif()
    if(NOT TARGET sleef)
        add_subdirectory(
            "${sleef_SOURCE_DIR}" "${sleef_BINARY_DIR}" EXCLUDE_FROM_ALL)
    endif()
    if(NOT TARGET sleef)
        message(FATAL_ERROR "Fetched SLEEF did not define the expected sleef target")
    endif()
    _articulus_target_is_static(sleef _sleef_static)
    if(ARTICULUS_REQUIRE_STATIC_DEPENDENCIES AND NOT _sleef_static)
        message(FATAL_ERROR "Fetched SLEEF did not produce a static target")
    endif()
    set(ARTICULUS_SLEEF_TARGET sleef PARENT_SCOPE)
    set(ARTICULUS_SLEEF_INCLUDE_DIR
        "${sleef_BINARY_DIR}/include" PARENT_SCOPE)
    set(ARTICULUS_SLEEF_FETCHED TRUE PARENT_SCOPE)
    message(STATUS "Using fetched static SLEEF ${ARTICULUS_SLEEF_GIT_TAG}")
endfunction()

function(_articulus_fetch_tinyxml2)
    set(tinyxml2_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(tinyxml2_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        tinyxml2
        GIT_REPOSITORY "${ARTICULUS_TINYXML2_GIT_REPOSITORY}"
        GIT_TAG "${ARTICULUS_TINYXML2_GIT_TAG}"
        GIT_SHALLOW TRUE
    )
    FetchContent_GetProperties(tinyxml2)
    if(NOT tinyxml2_POPULATED)
        FetchContent_Populate(tinyxml2)
    endif()
    if(ARTICULUS_BUILD_PINOCCHIO_TESTS OR ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS)
        add_subdirectory(
            "${tinyxml2_SOURCE_DIR}" "${tinyxml2_BINARY_DIR}" EXCLUDE_FROM_ALL)
        if(NOT TARGET tinyxml2::tinyxml2)
            message(FATAL_ERROR "Fetched TinyXML2 did not define tinyxml2::tinyxml2")
        endif()
        _articulus_target_is_static(tinyxml2::tinyxml2 _tinyxml2_static)
        if(ARTICULUS_REQUIRE_STATIC_DEPENDENCIES AND NOT _tinyxml2_static)
            message(FATAL_ERROR "Fetched TinyXML2 did not produce a static target")
        endif()
        if(NOT TARGET TinyXML2::TinyXML2 AND TARGET tinyxml2)
            add_library(TinyXML2::TinyXML2 ALIAS tinyxml2)
        endif()
        set(ARTICULUS_TINYXML2_TARGET tinyxml2::tinyxml2 PARENT_SCOPE)
    else()
        # The parser embeds TinyXML2 below, so a linkable dependency target is
        # unnecessary when Pinocchio's test-only URDF stack is disabled.
        if(NOT TARGET articulus_fetched_tinyxml2)
            add_library(articulus_fetched_tinyxml2 INTERFACE IMPORTED GLOBAL)
            add_library(articulus::fetched_tinyxml2 ALIAS articulus_fetched_tinyxml2)
            set_target_properties(articulus_fetched_tinyxml2 PROPERTIES
                INTERFACE_INCLUDE_DIRECTORIES "${tinyxml2_SOURCE_DIR}")
        endif()
        set(ARTICULUS_TINYXML2_TARGET articulus::fetched_tinyxml2 PARENT_SCOPE)
    endif()
    _articulus_write_wrapper(
        TinyXML2 ArticulusTinyXML2Config.cmake.in "${ARTICULUS_TINYXML2_GIT_TAG}")
    set(TinyXML2_DIR "${TinyXML2_DIR}" CACHE PATH "" FORCE)
    set(tinyxml2_DIR "${TinyXML2_DIR}" CACHE PATH "" FORCE)
    set(ARTICULUS_TINYXML2_SOURCE_DIR
        "${tinyxml2_SOURCE_DIR}" PARENT_SCOPE)
    set(ARTICULUS_TINYXML2_FETCHED TRUE PARENT_SCOPE)
endfunction()

function(_articulus_fetch_eigen)
    FetchContent_Declare(
        eigen
        GIT_REPOSITORY "${ARTICULUS_EIGEN_GIT_REPOSITORY}"
        GIT_TAG "${ARTICULUS_EIGEN_GIT_TAG}"
        GIT_SHALLOW TRUE
    )
    FetchContent_GetProperties(eigen)
    if(NOT eigen_POPULATED)
        FetchContent_Populate(eigen)
    endif()
    # Eigen is header-only. Do not add its project: its standalone CMake
    # project creates global helper targets such as `uninstall`.
    if(NOT TARGET articulus_fetched_eigen)
        add_library(articulus_fetched_eigen INTERFACE IMPORTED GLOBAL)
        add_library(Eigen3::Eigen ALIAS articulus_fetched_eigen)
        set_target_properties(articulus_fetched_eigen PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${eigen_SOURCE_DIR}")
    endif()
    if(NOT TARGET Eigen3::Eigen)
        message(FATAL_ERROR "Fetched Eigen did not define Eigen3::Eigen")
    endif()
    set(ARTICULUS_EIGEN_INCLUDE_DIR "${eigen_SOURCE_DIR}")
    set(ARTICULUS_EIGEN_VERSION "${ARTICULUS_EIGEN_GIT_TAG}")
    _articulus_write_wrapper(
        Eigen3 ArticulusEigen3Config.cmake.in "${ARTICULUS_EIGEN_GIT_TAG}")
    set(Eigen3_DIR "${Eigen3_DIR}" CACHE PATH "" FORCE)
    set(ARTICULUS_EIGEN_INCLUDE_DIR "${ARTICULUS_EIGEN_INCLUDE_DIR}" PARENT_SCOPE)
    set(ARTICULUS_EIGEN_VERSION "${ARTICULUS_EIGEN_VERSION}" PARENT_SCOPE)
endfunction()

function(_articulus_find_or_fetch_boost)
    set(Boost_USE_STATIC_LIBS ON)
    set(Boost_USE_STATIC_RUNTIME OFF)
    if(ARTICULUS_BOOST_DIR)
        set(Boost_DIR "${ARTICULUS_BOOST_DIR}")
        list(PREPEND CMAKE_PREFIX_PATH "${ARTICULUS_BOOST_DIR}")
    endif()
    if(ARTICULUS_PREBUILT_PREFIX)
        list(PREPEND CMAKE_PREFIX_PATH "${ARTICULUS_PREBUILT_PREFIX}")
    endif()
    # Prefer an explicitly supplied private Boost config. This prevents the
    # module-mode fallback from accidentally selecting a different system
    # installation when the cache contains its own Boost build.
    set(_articulus_boost_config_dir)
    if(ARTICULUS_BOOST_DIR)
        set(_articulus_boost_config_dir "${ARTICULUS_BOOST_DIR}")
    elseif(ARTICULUS_PREBUILT_PREFIX)
        file(GLOB _articulus_boost_config_dirs
            "${ARTICULUS_PREBUILT_PREFIX}/lib/cmake/Boost-*")
        if(_articulus_boost_config_dirs)
            list(GET _articulus_boost_config_dirs 0 _articulus_boost_config_dir)
        endif()
    endif()
    if(_articulus_boost_config_dir)
        set(Boost_DIR "${_articulus_boost_config_dir}")
        find_package(Boost CONFIG QUIET COMPONENTS filesystem serialization)
    endif()
    # FindBoost honors Boost_USE_STATIC_LIBS and can select a static archive
    # even when a shared Boost CMake package is also installed.
    if(NOT TARGET Boost::filesystem OR NOT TARGET Boost::serialization)
        find_package(Boost QUIET COMPONENTS filesystem serialization)
    endif()
    if(NOT TARGET Boost::filesystem OR NOT TARGET Boost::serialization)
        find_package(Boost CONFIG QUIET COMPONENTS filesystem serialization)
    endif()
    if(TARGET Boost::filesystem AND TARGET Boost::serialization)
        _articulus_target_is_static(Boost::filesystem _filesystem_static)
        _articulus_target_is_static(Boost::serialization _serialization_static)
        if((_filesystem_static AND _serialization_static)
            OR NOT ARTICULUS_REQUIRE_STATIC_DEPENDENCIES)
            set(ARTICULUS_BOOST_READY TRUE PARENT_SCOPE)
            return()
        endif()
        message(STATUS "Ignoring non-static Boost components")
    endif()

    if(ARTICULUS_DEPENDENCY_MODE STREQUAL "AUTO"
        AND NOT ARTICULUS_FETCH_MISSING_DEPENDENCIES)
        set(ARTICULUS_BOOST_READY FALSE PARENT_SCOPE)
        return()
    endif()

    if(ARTICULUS_DEPENDENCY_MODE STREQUAL "SYSTEM"
        OR ARTICULUS_DEPENDENCY_MODE STREQUAL "PREBUILT")
        message(FATAL_ERROR "Static Boost filesystem and serialization libraries were not found")
    endif()

    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    # Pinocchio's headers use these beyond the two libraries it links; only those two need to be
    # compiled for it, so the iostreams compression backends stay off.
    set(BOOST_INCLUDE_LIBRARIES
        "asio;filesystem;foreach;graph;iostreams;logic;math;property_tree;serialization"
        CACHE STRING "" FORCE)
    set(BOOST_IOSTREAMS_ENABLE_BZIP2 OFF CACHE BOOL "" FORCE)
    set(BOOST_IOSTREAMS_ENABLE_LZMA OFF CACHE BOOL "" FORCE)
    set(BOOST_IOSTREAMS_ENABLE_ZLIB OFF CACHE BOOL "" FORCE)
    set(BOOST_IOSTREAMS_ENABLE_ZSTD OFF CACHE BOOL "" FORCE)
    set(BOOST_ENABLE_MPI OFF CACHE BOOL "" FORCE)
    set(BOOST_ENABLE_PYTHON OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        boost
        GIT_REPOSITORY "${ARTICULUS_BOOST_GIT_REPOSITORY}"
        GIT_TAG "${ARTICULUS_BOOST_GIT_TAG}"
        GIT_SHALLOW TRUE
        GIT_SUBMODULES_RECURSE TRUE
    )
    FetchContent_MakeAvailable(boost)
    if(NOT TARGET Boost::filesystem OR NOT TARGET Boost::serialization)
        message(FATAL_ERROR "Fetched Boost did not define the required CMake targets")
    endif()
    _articulus_target_is_static(Boost::filesystem _filesystem_static)
    _articulus_target_is_static(Boost::serialization _serialization_static)
    if(ARTICULUS_REQUIRE_STATIC_DEPENDENCIES
        AND (NOT _filesystem_static OR NOT _serialization_static))
        message(FATAL_ERROR "Fetched Boost did not produce static required components")
    endif()
    set(ARTICULUS_BOOST_INCLUDE_DIR "${boost_SOURCE_DIR}")
    set(ARTICULUS_BOOST_VERSION "${ARTICULUS_BOOST_VERSION}")
    _articulus_write_wrapper(
        Boost ArticulusBoostConfig.cmake.in "${ARTICULUS_BOOST_VERSION}")
    set(Boost_DIR "${Boost_DIR}" CACHE PATH "" FORCE)
    set(ARTICULUS_BOOST_READY TRUE PARENT_SCOPE)
    set(ARTICULUS_BOOST_FETCHED TRUE PARENT_SCOPE)
endfunction()

function(_articulus_fetch_urdf_dependencies)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

    FetchContent_Declare(
        urdfdom_headers
        GIT_REPOSITORY "${ARTICULUS_URDFDOM_HEADERS_GIT_REPOSITORY}"
        GIT_TAG "${ARTICULUS_URDFDOM_HEADERS_GIT_TAG}"
        GIT_SHALLOW TRUE
    )
    FetchContent_GetProperties(urdfdom_headers)
    if(NOT urdfdom_headers_POPULATED)
        FetchContent_Populate(urdfdom_headers)
    endif()
    _articulus_patch_fetched_project(
        "${urdfdom_headers_SOURCE_DIR}" articulus_urdfdom_headers)
    if(NOT TARGET urdfdom_headers::urdfdom_headers)
        add_subdirectory(
            "${urdfdom_headers_SOURCE_DIR}"
            "${urdfdom_headers_BINARY_DIR}"
            EXCLUDE_FROM_ALL)
    endif()
    if(NOT TARGET urdfdom_headers::urdfdom_headers
        AND TARGET urdfdom_headers)
        add_library(urdfdom_headers::urdfdom_headers ALIAS urdfdom_headers)
        target_include_directories(urdfdom_headers INTERFACE
            "$<BUILD_INTERFACE:${urdfdom_headers_SOURCE_DIR}/include>")
    endif()
    if(NOT TARGET urdfdom_headers::urdfdom_headers)
        message(FATAL_ERROR "Fetched urdfdom_headers did not define its expected target")
    endif()
    set(ARTICULUS_URDFDOM_HEADERS_INCLUDE_DIR "${urdfdom_headers_SOURCE_DIR}/include")
    _articulus_write_wrapper(
        urdfdom_headers ArticulusURDFDOMHeadersConfig.cmake.in
        "${ARTICULUS_URDFDOM_HEADERS_GIT_TAG}")
    set(urdfdom_headers_DIR "${urdfdom_headers_DIR}" CACHE PATH "" FORCE)
    set(ARTICULUS_URDFDOM_HEADERS_INCLUDE_DIR
        "${ARTICULUS_URDFDOM_HEADERS_INCLUDE_DIR}" PARENT_SCOPE)

    FetchContent_Declare(
        console_bridge
        GIT_REPOSITORY "${ARTICULUS_CONSOLE_BRIDGE_GIT_REPOSITORY}"
        GIT_TAG "${ARTICULUS_CONSOLE_BRIDGE_GIT_TAG}"
        GIT_SHALLOW TRUE
    )
    FetchContent_GetProperties(console_bridge)
    if(NOT console_bridge_POPULATED)
        FetchContent_Populate(console_bridge)
    endif()
    FetchContent_GetProperties(
        console_bridge
        SOURCE_DIR _console_bridge_source_dir
        BINARY_DIR _console_bridge_binary_dir)
    if(NOT _console_bridge_binary_dir
        AND DEFINED console_bridge_BINARY_DIR)
        set(_console_bridge_binary_dir "${console_bridge_BINARY_DIR}")
    endif()
    if(NOT _console_bridge_binary_dir
        AND EXISTS "${CMAKE_BINARY_DIR}/_deps/console_bridge-build")
        set(_console_bridge_binary_dir
            "${CMAKE_BINARY_DIR}/_deps/console_bridge-build")
    endif()
    _articulus_patch_fetched_project(
        "${console_bridge_SOURCE_DIR}" articulus_console_bridge)
    if(NOT TARGET console_bridge::console_bridge AND NOT TARGET console_bridge)
        add_subdirectory(
            "${console_bridge_SOURCE_DIR}"
            "${console_bridge_BINARY_DIR}"
            EXCLUDE_FROM_ALL)
    endif()
    if(NOT TARGET console_bridge::console_bridge
        AND TARGET console_bridge)
        add_library(console_bridge::console_bridge ALIAS console_bridge)
        target_include_directories(console_bridge INTERFACE
            "$<BUILD_INTERFACE:${console_bridge_SOURCE_DIR}/include>"
            "$<BUILD_INTERFACE:${_console_bridge_binary_dir}>")
    endif()
    if(TARGET console_bridge)
        target_include_directories(console_bridge PRIVATE
            "${_console_bridge_binary_dir}")
        set_property(TARGET console_bridge APPEND PROPERTY
            INTERFACE_INCLUDE_DIRECTORIES
            "$<BUILD_INTERFACE:${_console_bridge_binary_dir}>")
    endif()
    if(NOT TARGET console_bridge::console_bridge AND NOT TARGET console_bridge)
        message(FATAL_ERROR "Fetched console_bridge did not define its expected target")
    endif()
    if(TARGET console_bridge::console_bridge)
        set(ARTICULUS_CONSOLE_BRIDGE_TARGET console_bridge::console_bridge PARENT_SCOPE)
    else()
        set(ARTICULUS_CONSOLE_BRIDGE_TARGET console_bridge PARENT_SCOPE)
    endif()
    set(ARTICULUS_CONSOLE_BRIDGE_INCLUDE_DIR "${console_bridge_SOURCE_DIR}/include")
    _articulus_write_wrapper(
        console_bridge ArticulusConsoleBridgeConfig.cmake.in
        "${ARTICULUS_CONSOLE_BRIDGE_GIT_TAG}")
    set(console_bridge_DIR "${console_bridge_DIR}" CACHE PATH "" FORCE)
    set(ARTICULUS_CONSOLE_BRIDGE_INCLUDE_DIR
        "${ARTICULUS_CONSOLE_BRIDGE_INCLUDE_DIR}" PARENT_SCOPE)

    FetchContent_Declare(
        urdfdom
        GIT_REPOSITORY "${ARTICULUS_URDFDOM_GIT_REPOSITORY}"
        GIT_TAG "${ARTICULUS_URDFDOM_GIT_TAG}"
        GIT_SHALLOW TRUE
    )
    FetchContent_GetProperties(urdfdom)
    if(NOT urdfdom_POPULATED)
        FetchContent_Populate(urdfdom)
    endif()
    _articulus_patch_fetched_project(
        "${urdfdom_SOURCE_DIR}" articulus_urdfdom
    )
    file(READ
        "${urdfdom_SOURCE_DIR}/urdf_parser/CMakeLists.txt"
        _urdf_parser_cmake)
    string(REPLACE
        "add_library(\${add_urdfdom_library_LIBNAME} SHARED"
        "add_library(\${add_urdfdom_library_LIBNAME} STATIC"
        _urdf_parser_cmake
        "${_urdf_parser_cmake}")
    file(WRITE
        "${urdfdom_SOURCE_DIR}/urdf_parser/CMakeLists.txt"
        "${_urdf_parser_cmake}")
    set(_urdf_parser_header
        "${urdfdom_SOURCE_DIR}/urdf_parser/include/urdf_parser/urdf_parser.h")
    file(READ "${_urdf_parser_header}" _urdf_parser_header_text)
    string(FIND
        "${_urdf_parser_header_text}"
        "#include <urdf_world/types.h>"
        _urdf_world_types_pos)
    if(_urdf_world_types_pos EQUAL -1)
        string(REPLACE
            "#include <urdf_model/types.h>"
            "#include <urdf_model/types.h>\n#include <urdf_world/types.h>"
            _urdf_parser_header_text
            "${_urdf_parser_header_text}")
        file(WRITE "${_urdf_parser_header}" "${_urdf_parser_header_text}")
    endif()
    if(NOT TARGET urdfdom::urdf_parser)
        add_subdirectory(
            "${urdfdom_SOURCE_DIR}" "${urdfdom_BINARY_DIR}" EXCLUDE_FROM_ALL)
    endif()
    if(NOT TARGET urdfdom::urdf_parser AND TARGET urdf_parser)
        add_library(urdfdom::urdf_parser ALIAS urdf_parser)
    endif()
    if(NOT TARGET urdfdom::urdf_parser)
        message(FATAL_ERROR "Fetched urdfdom did not define urdfdom::urdf_parser")
    endif()
    set(ARTICULUS_URDFDOM_INCLUDE_DIR "${urdfdom_SOURCE_DIR}/urdf_parser/include")
    _articulus_write_wrapper(
        urdfdom ArticulusURDFDOMConfig.cmake.in "${ARTICULUS_URDFDOM_GIT_TAG}")
    set(urdfdom_DIR "${urdfdom_DIR}" CACHE PATH "" FORCE)
    set(ARTICULUS_URDFDOM_INCLUDE_DIR "${ARTICULUS_URDFDOM_INCLUDE_DIR}" PARENT_SCOPE)
endfunction()

function(_articulus_fetch_pinocchio)
    # Pinocchio's current CMake helper declares compiled scalar/parser targets
    # as SHARED explicitly. Patch only the fetched build-tree copy so the
    # development reference library remains statically linked.
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(BUILD_UTILS OFF CACHE BOOL "" FORCE)
    set(BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)
    set(BUILD_PYTHON_INTERFACE OFF CACHE BOOL "" FORCE)
    set(BUILD_WITH_URDF_SUPPORT ON CACHE BOOL "" FORCE)
    set(BUILD_WITH_SDF_SUPPORT OFF CACHE BOOL "" FORCE)
    set(BUILD_WITH_COLLISION_SUPPORT OFF CACHE BOOL "" FORCE)
    set(BUILD_WITH_AUTODIFF_SUPPORT OFF CACHE BOOL "" FORCE)
    set(BUILD_WITH_CASADI_SUPPORT OFF CACHE BOOL "" FORCE)
    set(BUILD_WITH_OPENMP_SUPPORT OFF CACHE BOOL "" FORCE)
    set(PINOCCHIO_BUILD_VISUALIZERS OFF CACHE BOOL "" FORCE)
    set(INSTALL_DOCUMENTATION OFF CACHE BOOL "" FORCE)
    set(PINOCCHIO_INSTALL_DEPRECATED_HEADERS OFF CACHE BOOL "" FORCE)
    set(ENABLE_TEMPLATE_INSTANTIATION ON CACHE BOOL "" FORCE)

    FetchContent_Declare(
        pinocchio
        GIT_REPOSITORY "${ARTICULUS_PINOCCHIO_GIT_REPOSITORY}"
        GIT_TAG "${ARTICULUS_PINOCCHIO_GIT_TAG}"
        GIT_SHALLOW TRUE
        GIT_SUBMODULES cmake
        GIT_SUBMODULES_RECURSE TRUE
    )
    FetchContent_GetProperties(pinocchio)
    if(NOT pinocchio_POPULATED)
        FetchContent_Populate(pinocchio)
    endif()
    file(READ "${pinocchio_SOURCE_DIR}/src/CMakeLists.txt" _pinocchio_cmake)
    string(REPLACE
        "set(LIBRARY_TYPE SHARED)"
        "set(LIBRARY_TYPE STATIC)"
        _pinocchio_cmake "${_pinocchio_cmake}")
    file(WRITE "${pinocchio_SOURCE_DIR}/src/CMakeLists.txt" "${_pinocchio_cmake}")
    # jrl-cmakemodules forces Boost_USE_STATIC_LIBS OFF, which fails against a static-only Boost.
    set(_pinocchio_boost_cmake "${pinocchio_SOURCE_DIR}/cmake/boost.cmake")
    if(EXISTS "${_pinocchio_boost_cmake}")
        file(READ "${_pinocchio_boost_cmake}" _pinocchio_boost_text)
        string(REGEX REPLACE
            "([Ss][Ee][Tt]\\(Boost_USE_STATIC_LIBS) OFF\\)"
            "\\1 ON)"
            _pinocchio_boost_text "${_pinocchio_boost_text}")
        file(WRITE "${_pinocchio_boost_cmake}" "${_pinocchio_boost_text}")
    endif()
    file(READ "${pinocchio_SOURCE_DIR}/CMakeLists.txt" _pinocchio_root_cmake)
    string(REPLACE
        "add_subdirectory(unittest)"
        "if(BUILD_TESTING)\n    add_subdirectory(unittest)\nendif()"
        _pinocchio_root_cmake "${_pinocchio_root_cmake}")
    file(WRITE
        "${pinocchio_SOURCE_DIR}/CMakeLists.txt"
        "${_pinocchio_root_cmake}")
    if(NOT TARGET pinocchio::pinocchio)
        add_subdirectory(
            "${pinocchio_SOURCE_DIR}" "${pinocchio_BINARY_DIR}" EXCLUDE_FROM_ALL)
    endif()
    if(TARGET pinocchio::pinocchio)
        set(ARTICULUS_PINOCCHIO_TARGET pinocchio::pinocchio)
    elseif(TARGET pinocchio::pinocchio_default)
        set(ARTICULUS_PINOCCHIO_TARGET pinocchio::pinocchio_default)
    else()
        message(FATAL_ERROR "Fetched Pinocchio did not define a usable CMake target")
    endif()
    _articulus_target_is_static(
        "${ARTICULUS_PINOCCHIO_TARGET}" _pinocchio_static)
    if(ARTICULUS_REQUIRE_STATIC_DEPENDENCIES AND NOT _pinocchio_static)
        message(FATAL_ERROR "Fetched Pinocchio did not produce static targets")
    endif()
    set(ARTICULUS_PINOCCHIO_TARGET
        "${ARTICULUS_PINOCCHIO_TARGET}" PARENT_SCOPE)
    set(ARTICULUS_PINOCCHIO_FETCHED TRUE PARENT_SCOPE)
endfunction()

function(_articulus_find_pinocchio)
    if(ARTICULUS_PREBUILT_PREFIX)
        foreach(_articulus_package_dir
                "${ARTICULUS_PREBUILT_PREFIX}/lib/cmake/tinyxml2"
                "${ARTICULUS_PREBUILT_PREFIX}/lib/urdfdom_headers/cmake"
                "${ARTICULUS_PREBUILT_PREFIX}/lib/console_bridge/cmake"
                "${ARTICULUS_PREBUILT_PREFIX}/lib/urdfdom/cmake"
                "${ARTICULUS_PREBUILT_PREFIX}/lib/pinocchio/cmake"
                "${ARTICULUS_PREBUILT_PREFIX}/share/eigen3/cmake")
            if(IS_DIRECTORY "${_articulus_package_dir}")
                list(PREPEND CMAKE_PREFIX_PATH "${_articulus_package_dir}")
            endif()
        endforeach()
    endif()
    if(ARTICULUS_PINOCCHIO_DIR)
        set(pinocchio_DIR "${ARTICULUS_PINOCCHIO_DIR}")
        list(PREPEND CMAKE_PREFIX_PATH "${ARTICULUS_PINOCCHIO_DIR}")
    endif()
    if(ARTICULUS_PREBUILT_PREFIX)
        list(PREPEND CMAKE_PREFIX_PATH "${ARTICULUS_PREBUILT_PREFIX}")
    endif()
    if(ARTICULUS_EIGEN_DIR)
        set(Eigen3_DIR "${ARTICULUS_EIGEN_DIR}")
        list(PREPEND CMAKE_PREFIX_PATH "${ARTICULUS_EIGEN_DIR}")
    endif()
    find_package(Eigen3 CONFIG QUIET)
    _articulus_find_or_fetch_boost()
    if(NOT ARTICULUS_BOOST_READY)
        return()
    endif()
    find_package(pinocchio CONFIG QUIET)

    set(_target "")
    if(TARGET pinocchio::pinocchio)
        set(_target pinocchio::pinocchio)
    elseif(TARGET pinocchio::pinocchio_default)
        set(_target pinocchio::pinocchio_default)
    endif()
    if(_target)
        _articulus_target_is_static("${_target}" _static)
        if(_static OR NOT ARTICULUS_REQUIRE_STATIC_DEPENDENCIES)
            set(ARTICULUS_PINOCCHIO_TARGET "${_target}" PARENT_SCOPE)
            if(NOT _static)
                message(WARNING "Using a non-static Pinocchio target")
            endif()
        else()
            message(STATUS "Ignoring non-static Pinocchio target")
        endif()
    endif()
endfunction()

function(articulus_setup_dependencies)
    if(ARTICULUS_ENABLE_SLEEF)
        if(ARTICULUS_DEPENDENCY_MODE STREQUAL "FETCH")
            _articulus_fetch_sleef()
        else()
            _articulus_find_sleef()
            if(NOT ARTICULUS_SLEEF_TARGET
                AND ARTICULUS_DEPENDENCY_MODE STREQUAL "AUTO"
                AND (ARTICULUS_FETCH_SIMD_URDF_DEPENDENCIES
                     OR ARTICULUS_FETCH_MISSING_DEPENDENCIES))
                _articulus_fetch_sleef()
            endif()
        endif()
        if(NOT ARTICULUS_SLEEF_TARGET)
            message(STATUS
                "SLEEF was not found; CPU SIMD transcendental math will use scalar fallback")
        endif()
    endif()

    if(ARTICULUS_BUILD_IO OR ARTICULUS_BUILD_VIEWER OR ARTICULUS_BUILD_PINOCCHIO_TESTS
        OR ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS)
        if(ARTICULUS_DEPENDENCY_MODE STREQUAL "FETCH")
            _articulus_fetch_tinyxml2()
        else()
            _articulus_find_tinyxml2()
        endif()

        if(NOT ARTICULUS_TINYXML2_TARGET
            AND ARTICULUS_DEPENDENCY_MODE STREQUAL "AUTO"
            AND (ARTICULUS_FETCH_SIMD_URDF_DEPENDENCIES
                 OR ARTICULUS_FETCH_MISSING_DEPENDENCIES))
            _articulus_fetch_tinyxml2()
        endif()

        if(NOT ARTICULUS_TINYXML2_TARGET
            AND (ARTICULUS_DEPENDENCY_MODE STREQUAL "SYSTEM"
                 OR ARTICULUS_DEPENDENCY_MODE STREQUAL "PREBUILT"))
            message(FATAL_ERROR "A suitable static TinyXML2 dependency was not found")
        endif()
    endif()

    if(ARTICULUS_BUILD_PINOCCHIO_TESTS OR ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS)
        if(ARTICULUS_DEPENDENCY_MODE STREQUAL "FETCH")
            _articulus_fetch_eigen()
            _articulus_find_or_fetch_boost()
            _articulus_fetch_urdf_dependencies()
            _articulus_fetch_pinocchio()
        else()
            _articulus_find_pinocchio()
            if(NOT ARTICULUS_PINOCCHIO_TARGET
                AND ARTICULUS_DEPENDENCY_MODE STREQUAL "AUTO"
                AND ARTICULUS_FETCH_MISSING_DEPENDENCIES)
                _articulus_fetch_eigen()
                _articulus_find_or_fetch_boost()
                _articulus_fetch_urdf_dependencies()
                _articulus_fetch_pinocchio()
            endif()
        endif()
        if(NOT ARTICULUS_PINOCCHIO_TARGET
            AND (ARTICULUS_DEPENDENCY_MODE STREQUAL "SYSTEM"
                 OR ARTICULUS_DEPENDENCY_MODE STREQUAL "PREBUILT"))
            message(FATAL_ERROR "A suitable static Pinocchio dependency was not found")
        endif()
    endif()

    set(ARTICULUS_TINYXML2_TARGET "${ARTICULUS_TINYXML2_TARGET}" PARENT_SCOPE)
    set(ARTICULUS_TINYXML2_SOURCE_DIR
        "${ARTICULUS_TINYXML2_SOURCE_DIR}" PARENT_SCOPE)
    set(ARTICULUS_PINOCCHIO_TARGET "${ARTICULUS_PINOCCHIO_TARGET}" PARENT_SCOPE)
    set(ARTICULUS_SLEEF_TARGET "${ARTICULUS_SLEEF_TARGET}" PARENT_SCOPE)
    set(ARTICULUS_SLEEF_INCLUDE_DIR
        "${ARTICULUS_SLEEF_INCLUDE_DIR}" PARENT_SCOPE)
endfunction()

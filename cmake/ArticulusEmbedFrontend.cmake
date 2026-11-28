include_guard(GLOBAL)

# Appends the definition of `${array}[]` holding the bytes of `file` to `definitions_variable`, sets
# `size_variable` to its size, and reconfigures when the file changes.
function(_articulus_embed_file file storage array definitions_variable size_variable)
    file(READ "${file}" _hex HEX)
    string(LENGTH "${_hex}" _hex_length)
    math(EXPR _size "${_hex_length} / 2")
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _bytes "${_hex}")
    set(${definitions_variable}
        "${${definitions_variable}}${storage}const unsigned char ${array}[] = { ${_bytes} };\n"
        PARENT_SCOPE)
    set(${size_variable} "${_size}" PARENT_SCOPE)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
endfunction()

# Generates a source file defining the byte arrays declared in src/viz/frontend_assets.hpp: the page,
# the logo, and every .js file under vendor/ (the bundled three.js), served at /vendor/<relative path>.
# Reconfigures when any of them changes.
function(articulus_embed_viewer_frontend frontend_dir output)
    set(_definitions "")
    foreach(_asset "viewer_html;viewer.html" "viewer_logo;logo.png")
        list(GET _asset 0 _symbol)
        list(GET _asset 1 _file)
        _articulus_embed_file("${frontend_dir}/${_file}" "extern " "${_symbol}_data"
            _definitions _size)
        string(APPEND _definitions "extern const std::size_t ${_symbol}_size = ${_size};\n")
    endforeach()

    file(GLOB_RECURSE _vendor_files CONFIGURE_DEPENDS RELATIVE "${frontend_dir}/vendor"
        "${frontend_dir}/vendor/*.js")
    list(SORT _vendor_files)
    set(_table "")
    set(_index 0)
    foreach(_file IN LISTS _vendor_files)
        _articulus_embed_file("${frontend_dir}/vendor/${_file}" "static " "vendor_${_index}"
            _definitions _size)
        string(APPEND _table "    { \"/vendor/${_file}\", vendor_${_index}, ${_size} },\n")
        math(EXPR _index "${_index} + 1")
    endforeach()
    string(APPEND _definitions
        "extern const FrontendFile vendor_files[] = {\n${_table}};\n"
        "extern const std::size_t vendor_file_count = ${_index};\n")

    file(CONFIGURE OUTPUT "${output}" CONTENT
        "#include \"frontend_assets.hpp\"\n\nnamespace articulus::viz::detail\n{\n@_definitions@}\n"
        @ONLY)
endfunction()

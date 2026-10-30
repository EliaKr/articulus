include_guard(GLOBAL)

# Generates a source file defining the byte arrays declared in src/viz/frontend_assets.hpp, and
# reconfigures when the page or the logo changes.
function(articulus_embed_viewer_frontend frontend_dir output)
    set(_definitions "")
    foreach(_asset "viewer_html;viewer.html" "viewer_logo;logo.png")
        list(GET _asset 0 _symbol)
        list(GET _asset 1 _file)
        file(READ "${frontend_dir}/${_file}" _hex HEX)
        string(LENGTH "${_hex}" _hex_length)
        math(EXPR _size "${_hex_length} / 2")
        string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _bytes "${_hex}")
        string(APPEND _definitions
            "extern const unsigned char ${_symbol}_data[] = { ${_bytes} };\n"
            "extern const std::size_t ${_symbol}_size = ${_size};\n")
        set_property(DIRECTORY APPEND PROPERTY
            CMAKE_CONFIGURE_DEPENDS "${frontend_dir}/${_file}")
    endforeach()
    file(CONFIGURE OUTPUT "${output}" CONTENT
        "#include <cstddef>\n\nnamespace articulus::viz::detail\n{\n@_definitions@}\n" @ONLY)
endfunction()

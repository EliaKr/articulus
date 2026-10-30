#pragma once

#include <cstddef>

// The viewer page, embedded in the library so that an installed viewer needs no data files. CMake
// generates the definitions from src/viz/frontend (articulus_embed_viewer_frontend).
namespace articulus::viz::detail
{

    extern const unsigned char viewer_html_data[];
    extern const std::size_t viewer_html_size;
    extern const unsigned char viewer_logo_data[];
    extern const std::size_t viewer_logo_size;

} // namespace articulus::viz::detail

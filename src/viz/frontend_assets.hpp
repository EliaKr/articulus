#pragma once

#include <cstddef>

// The viewer page and the three.js modules it imports, embedded in the library so that an installed
// viewer needs no data files and no network. CMake generates the definitions from src/viz/frontend
// (articulus_embed_viewer_frontend).
namespace articulus::viz::detail
{

    // One embedded JavaScript module and the request path it is served at.
    struct FrontendFile
    {
        const char* path;
        const unsigned char* data;
        std::size_t size;
    };

    extern const unsigned char viewer_html_data[];
    extern const std::size_t viewer_html_size;
    extern const unsigned char viewer_logo_data[];
    extern const std::size_t viewer_logo_size;
    extern const FrontendFile vendor_files[];
    extern const std::size_t vendor_file_count;

} // namespace articulus::viz::detail

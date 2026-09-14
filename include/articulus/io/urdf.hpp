#pragma once

#include <articulus/model/model.hpp>

#include <string>
#include <string_view>

namespace articulus::urdf
{

    // URDF loading is intentionally kept outside the dependency-free core. The
    // implementation is linked only when the optional TinyXML2 target is built.
    Model<double> parse(std::string_view xml);
    Model<double> load_file(const std::string& path);

} // namespace articulus::urdf

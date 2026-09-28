#pragma once

#include "common.hpp"

namespace articulus_py
{
    // Joints, inertia, Model and Workspace classes for scalar type T; `suffix` is "" (float64)
    // or "32" (float32).
    template <class T> nb::class_<PyModel<T>> bind_model(nb::module_& m, const char* suffix);
    // Model <-> other precision.
    void bind_conversions(
        nb::class_<PyModel<double>>& model64, nb::class_<PyModel<float>>& model32);
    // The URDF loader (float64 model); a no-op without the URDF library.
    void bind_urdf(nb::module_& m, nb::class_<PyModel<double>>& model64);
} // namespace articulus_py

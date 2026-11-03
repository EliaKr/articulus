#include "model.hpp"

namespace articulus_py
{
    void bind_scalar(nb::module_& m);
    void bind_simd(nb::module_& m);
    void bind_manifold(nb::module_& m);
} // namespace articulus_py

NB_MODULE(_core, m)
{
    using namespace articulus_py;
    m.doc() = "Articulus: rigid-body dynamics (kinematics, Jacobians, center of mass, RNEA, ABA, "
              "CRBA and analytical derivatives) with float64 and float32 models.";

    nb::enum_<articulus::ReferenceFrame>(m, "ReferenceFrame",
        "Axes and origin of a returned motion or Jacobian: LOCAL (target axes and origin), "
        "LOCAL_WORLD_ALIGNED (world axes, target origin) or WORLD (world axes and origin).")
        .value("LOCAL", articulus::ReferenceFrame::Local)
        .value("LOCAL_WORLD_ALIGNED", articulus::ReferenceFrame::LocalWorldAligned)
        .value("WORLD", articulus::ReferenceFrame::World);

    nb::enum_<articulus::ContactKind>(m, "ContactKind",
        "What a contact transmits: POINT (a 3D force at the frame origin) or WRENCH (a full "
        "wrench, torque first).")
        .value("POINT", articulus::ContactKind::Point)
        .value("WRENCH", articulus::ContactKind::Wrench);

    // Whether the library was built with its optional runtime input validation
    // (ARTICULUS_ENABLE_RUNTIME_VALIDATION).
    m.attr("has_runtime_validation") = static_cast<bool>(ARTICULUS_ENABLE_RUNTIME_VALIDATION);

    auto model64 = bind_model<double>(m, "");
    auto model32 = bind_model<float>(m, "32");
    bind_conversions(model64, model32);
    bind_urdf(m, model64);
    bind_scalar(m);
    bind_simd(m);
    bind_manifold(m);
}

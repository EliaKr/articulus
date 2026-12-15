#include "model.hpp"

namespace articulus_py
{
    void bind_scalar(nb::module_& m);
    void bind_simd(nb::module_& m);
    void bind_manifold(nb::module_& m);
#ifdef ARTICULUS_PYTHON_HAS_JAX_FFI
    namespace jax_ffi
    {
        void bind_jax_ffi_cpu(nb::module_& m);
    }
#endif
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

    nb::enum_<articulus::ConstraintSolver>(m, "ConstraintSolver",
        "How the constrained dynamics are solved: RECURSIVE (a proximal iteration on the forces, "
        "ABA on the penalized inertias, O(N) per refinement) or DIRECT (the dense Delassus "
        "system, exact when mu is 0, which needs contacts that are not redundant).")
        .value("RECURSIVE", articulus::ConstraintSolver::Recursive)
        .value("DIRECT", articulus::ConstraintSolver::Direct);

    nb::class_<PyConstraintSettings>(m, "ConstraintSettings",
        "Settings of the constrained dynamics (constrained_aba, impulse_dynamics and their "
        "derivatives), for float64 and float32 models. mu is the proximal parameter (the inverse "
        "of the penalty), adapted down to mu_min by mu_decrease when a refinement does not shrink "
        "the residual by mu_stall; the iteration stops when the residual is below tolerance or "
        "after max_iterations refinements. mu, tolerance and mu_min left as None take the "
        "precision's defaults (float64: 1e-4, 1e-10, 1e-9; float32: 1e-3, 1e-5, 1e-5). Kp and Kd "
        "are Baumgarte gains (Kp needs references=).")
        .def(
            "__init__",
            [](PyConstraintSettings* self, articulus::ConstraintSolver solver,
                std::optional<double> mu, int max_iterations, std::optional<double> tolerance,
                std::optional<double> mu_min, double mu_decrease, double mu_stall, double Kp,
                double Kd) {
                new (self) PyConstraintSettings { solver, mu, tolerance, mu_min, max_iterations,
                    mu_decrease, mu_stall, Kp, Kd };
            },
            nb::kw_only(), "solver"_a = articulus::ConstraintSolver::Recursive, "mu"_a = nb::none(),
            "max_iterations"_a = 50, "tolerance"_a = nb::none(), "mu_min"_a = nb::none(),
            "mu_decrease"_a = 0.1, "mu_stall"_a = 0.5, "Kp"_a = 0.0, "Kd"_a = 0.0)
        .def_rw("solver", &PyConstraintSettings::solver)
        .def_rw("mu", &PyConstraintSettings::mu)
        .def_rw("max_iterations", &PyConstraintSettings::max_iterations)
        .def_rw("tolerance", &PyConstraintSettings::tolerance)
        .def_rw("mu_min", &PyConstraintSettings::mu_min)
        .def_rw("mu_decrease", &PyConstraintSettings::mu_decrease)
        .def_rw("mu_stall", &PyConstraintSettings::mu_stall)
        .def_rw("Kp", &PyConstraintSettings::Kp)
        .def_rw("Kd", &PyConstraintSettings::Kd);

    nb::class_<PyConstraintResult>(m, "ConstraintResult",
        "What the iteration of the constrained dynamics did: the refinements taken, the final "
        "residual (the largest over a batch), whether the residual met the tolerance (converged), "
        "and whether the constraint RHS was compatible with the contact Jacobian range "
        "(compatible).")
        .def_ro("iterations", &PyConstraintResult::iterations)
        .def_ro("residual", &PyConstraintResult::residual)
        .def_ro("converged", &PyConstraintResult::converged)
        .def_ro("compatible", &PyConstraintResult::compatible)
        .def("__repr__", [](const PyConstraintResult& self) {
            return "<articulus.ConstraintResult iterations=" + std::to_string(self.iterations)
                + " residual=" + std::to_string(self.residual)
                + " converged=" + (self.converged ? "True" : "False")
                + " compatible=" + (self.compatible ? "True" : "False") + ">";
        });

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
#ifdef ARTICULUS_PYTHON_HAS_JAX_FFI
    jax_ffi::bind_jax_ffi_cpu(m);
#endif
}
